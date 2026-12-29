"""Root-Neuron Screener (`N1`) for Stage 0 Pilot.

Implements the 4-step `N1` selection protocol (`SPEC.md` Section 4) on the starting
checkpoint (`EleutherAI/pythia-160m`, `revision="step64000"`, or any GPT-NeoX / Llama
causal LM including tiny 2-layer dummy models for CPU dry runs):
  1. Exclude dead/near-zero-variance neurons and early-layer token detectors (`exclude_early_layers`).
  2. Compute held-out AUROC and SMD on `root` positives vs. matched negatives.
  3. Compute exact causal attribution (`activation * grad` wrt `root` P1 property logit-diff)
     across positions `root_pos..last_pos` to remove passive "passenger" neurons.
  4. Select nested top-`k` (`k in {1, 5, 10}`) MLP neurons via scale-invariant mean
     percentile rank of `(AUROC, causal_attribution)`, plus layer- and baseline-activation-norm
     matched random control neurons (matched on matched-negative firing) and a 5-fold CV
     residual-stream linear probe per layer.

Also runs pre-training baseline sanity checks:
  - Verifies each `root` clears `P1` base-model `delta_log_p >= p1_root_margin_min`.
  - Verifies selected root neurons have baseline AUROC near 0.50 on invented chain
    tokens (`w1`, `wk`, `endpoint`, `endpoint_sibling`, `filler`).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml

from rg.corpus_builder import M1_EVAL_TEMPLATES
from rg.metrics import _midranks, compute_auroc, compute_auroc_matrix, compute_smd
from rg.probes import score_p1_probes
from rg.tokenizer_audit import _get_mlp_down_projections


def _get_transformer_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Return transformer decoder layer modules for GPT-NeoX (Pythia) or Llama (SmolLM2)."""
    gpt_neox = getattr(model, "gpt_neox", None)
    if gpt_neox is not None and hasattr(gpt_neox, "layers"):
        return list(gpt_neox.layers)
    backbone = getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "layers"):
        return list(backbone.layers)
    raise ValueError(
        f"Unsupported model architecture for transformer layers: {type(model).__name__}."
    )


def find_subsequence_position(
    token_ids: Sequence[int],
    target_token_ids: Sequence[int],
    *,
    position: str = "final",
) -> int:
    """Return index of `target_token_ids` inside `token_ids` (`'final'` or `'subword1'`)."""
    n = len(target_token_ids)
    if n == 0:
        raise ValueError("target_token_ids must be non-empty.")
    if position not in ("final", "subword1"):
        raise ValueError(f"Unsupported position {position!r}; expected 'final' or 'subword1'.")
    tgt = list(target_token_ids)
    seq = list(token_ids)
    for i in range(len(seq) - n + 1):
        if seq[i : i + n] == tgt:
            return i + n - 1 if position == "final" else i
    raise ValueError(
        f"Could not locate target_token_ids={tgt} inside sequence={seq}."
    )


def find_subsequence_final_position(
    token_ids: Sequence[int],
    target_token_ids: Sequence[int],
) -> int:
    """Return the index of the final token of `target_token_ids` inside `token_ids`."""
    return find_subsequence_position(token_ids, target_token_ids, position="final")


@torch.no_grad()
def extract_target_activations(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    target_token_id_lists: Sequence[Sequence[int]],
    *,
    extract_residual: bool = False,
    position: str = "final",
    batch_size: int = 32,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract MLP post-activations (and optional residual stream) at each sentence's target token.

    `position`: `'final'` (default, final subword token) or `'subword1'` (first subword
    token, used for 2-token `spelling` bridge-stem tracking).

    Returns:
      - `mlp_acts`: `float32` ndarray of shape `[N, num_layers, intermediate_size]`
      - `resid_acts`: `float32` ndarray of shape `[N, num_layers, hidden_size]` (if `extract_residual`)
        else `None`.
    """
    if len(texts) != len(target_token_id_lists):
        raise ValueError("texts and target_token_id_lists must have identical length.")
    if not texts:
        raise ValueError("texts must be non-empty.")

    model.eval()
    target_device = torch.device(device)
    model.to(target_device)

    down_projs = _get_mlp_down_projections(model)
    layers = _get_transformer_layers(model)
    num_layers = len(down_projs)
    if len(layers) != num_layers:
        raise ValueError(f"Layer count mismatch: {len(layers)} vs {num_layers}")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    encoded: list[list[int]] = []
    target_positions: list[int] = []
    for text, tgt_ids in zip(texts, target_token_id_lists):
        ids = tokenizer.encode(text, add_special_tokens=False)
        pos = find_subsequence_position(ids, tgt_ids, position=position)
        encoded.append(ids)
        target_positions.append(pos)

    mlp_batches: list[np.ndarray] = []
    resid_batches: list[np.ndarray] = []

    batch_mlp_capture: list[torch.Tensor | None] = [None] * num_layers
    batch_resid_capture: list[torch.Tensor | None] = [None] * num_layers
    current_positions: list[int] = []

    handles = []
    try:
        for layer_idx, proj in enumerate(down_projs):

            def _make_mlp_hook(li: int):
                def _pre_hook(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                    act = inputs[0]  # [B, T, D_mlp]
                    row_idx = torch.arange(act.shape[0], device=act.device)
                    pos_idx = torch.tensor(current_positions, dtype=torch.long, device=act.device)
                    batch_mlp_capture[li] = act[row_idx, pos_idx, :].detach().float().cpu()

                return _pre_hook

            handles.append(proj.register_forward_pre_hook(_make_mlp_hook(layer_idx)))

        if extract_residual:
            for layer_idx, layer_mod in enumerate(layers):

                def _make_resid_hook(li: int):
                    def _fwd_hook(_mod: torch.nn.Module, _inp: Any, output: Any) -> None:
                        hidden = output[0] if isinstance(output, tuple) else output  # [B, T, H]
                        row_idx = torch.arange(hidden.shape[0], device=hidden.device)
                        pos_idx = torch.tensor(
                            current_positions, dtype=torch.long, device=hidden.device
                        )
                        batch_resid_capture[li] = hidden[row_idx, pos_idx, :].detach().float().cpu()

                    return _fwd_hook

                handles.append(layer_mod.register_forward_hook(_make_resid_hook(layer_idx)))

        for start in range(0, len(encoded), batch_size):
            end = min(start + batch_size, len(encoded))
            b_seqs = encoded[start:end]
            current_positions = target_positions[start:end]
            max_len = max(len(s) for s in b_seqs)

            input_ids = torch.full((len(b_seqs), max_len), int(pad_id), dtype=torch.long)
            attention_mask = torch.zeros((len(b_seqs), max_len), dtype=torch.long)
            for row_i, seq in enumerate(b_seqs):
                input_ids[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attention_mask[row_i, : len(seq)] = 1

            for li in range(num_layers):
                batch_mlp_capture[li] = None
                batch_resid_capture[li] = None

            model(
                input_ids=input_ids.to(target_device),
                attention_mask=attention_mask.to(target_device),
                use_cache=False,
            )

            # Stack [B, L, D_mlp]
            mlp_stack = torch.stack(
                [t for t in batch_mlp_capture if t is not None], dim=1
            ).numpy()
            mlp_batches.append(mlp_stack)

            if extract_residual:
                resid_stack = torch.stack(
                    [t for t in batch_resid_capture if t is not None], dim=1
                ).numpy()
                resid_batches.append(resid_stack)
    finally:
        for h in handles:
            h.remove()

    mlp_all = np.concatenate(mlp_batches, axis=0)
    resid_all = np.concatenate(resid_batches, axis=0) if extract_residual else None
    return mlp_all, resid_all


def compute_mlp_causal_attribution(
    model: torch.nn.Module,
    tokenizer: Any,
    root_p1_probes: Sequence[dict[str, Any]],
    root_token_ids: Sequence[int],
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Compute mean causal attribution (`activation * grad`) wrt `root` P1 property logit-diff.

    For each `root` P1 prompt, defines scalar objective at the final prompt position:
        `score = logit(target_property) - 0.5 * (logit(sibling_distractor) + logit(unrelated_distractor))`
    and accumulates `sum_{pos=root_pos..last_pos} act[layer, pos] * grad[layer, pos]` across
    all layers (using `inputs_embeds.requires_grad_(True)` with frozen weights so exact
    gradients flow to every layer without allocating parameter gradient buffers).

    Returns:
      `float64` ndarray of shape `[num_layers, intermediate_size]`.
    """
    if not root_p1_probes:
        raise ValueError("root_p1_probes must be non-empty for causal attribution.")

    model.eval()
    target_device = torch.device(device)
    model.to(target_device)

    down_projs = _get_mlp_down_projections(model)
    num_layers = len(down_projs)
    embed_layer = model.get_input_embeddings()

    # Temporarily freeze model weights so backward only flows to MLP post-activations.
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    attr_accum: list[torch.Tensor | None] = [None] * num_layers
    count = 0

    try:
        for probe in root_p1_probes:
            prompt = str(probe["prompt"])
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            root_pos = find_subsequence_final_position(ids, root_token_ids)
            last_pos = len(ids) - 1

            tgt_id = int(probe["target_property_token_id"])
            sib_id = int(probe["sibling_distractor_token_id"])
            unrel_id = int(probe["unrelated_distractor_token_id"])

            input_ids = torch.tensor([ids], dtype=torch.long, device=target_device)
            # Guard against intermittent PyTorch CPU backward buffer corruption (1e27+/NaN):
            # retry individual prompts up to 5 times if any layer gradient is non-finite or explodes.
            prompt_contribs: list[torch.Tensor] | None = None
            for _attempt in range(5):
                with torch.no_grad():
                    embeds_detached = embed_layer(input_ids).detach().clone()
                inputs_embeds = embeds_detached.requires_grad_(True)

                captured_acts: list[torch.Tensor | None] = [None] * num_layers
                handles = []
                try:
                    for layer_idx, proj in enumerate(down_projs):

                        def _make_attr_hook(li: int):
                            def _pre_hook(
                                _mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
                            ) -> None:
                                act = inputs[0]  # [1, T, D_mlp]
                                act.retain_grad()
                                captured_acts[li] = act

                            return _pre_hook

                        handles.append(proj.register_forward_pre_hook(_make_attr_hook(layer_idx)))

                    logits = model(
                        inputs_embeds=inputs_embeds, use_cache=False
                    ).logits[0, last_pos, :].float()
                    objective = logits[tgt_id] - 0.5 * (logits[sib_id] + logits[unrel_id])
                    objective.backward()

                    contribs_try: list[torch.Tensor] = []
                    valid = True
                    for act in captured_acts:
                        if act is None or act.grad is None:
                            valid = False
                            break
                        a_slice = act[0, root_pos : last_pos + 1, :].detach().float()
                        g_slice = act.grad[0, root_pos : last_pos + 1, :].detach().float()
                        if not (torch.isfinite(a_slice).all() and torch.isfinite(g_slice).all()):
                            valid = False
                            break
                        if float(g_slice.abs().max().item()) > 1e5:
                            valid = False
                            break
                        c_vec = (a_slice * g_slice).sum(dim=0).cpu().to(torch.float64)
                        contribs_try.append(c_vec)
                    if valid and len(contribs_try) == num_layers:
                        prompt_contribs = contribs_try
                        break
                finally:
                    captured_acts.clear()
                    for h in handles:
                        h.remove()

            if prompt_contribs is None:
                raise RuntimeError(
                    f"Backward attribution remained non-finite/unstable after 5 attempts on prompt {prompt!r}"
                )
            for li, c_vec in enumerate(prompt_contribs):
                if attr_accum[li] is None:
                    attr_accum[li] = c_vec
                else:
                    attr_accum[li] = attr_accum[li] + c_vec
            count += 1
    finally:
        for p, orig in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(orig)

    mean_attr = torch.stack(
        [t / max(count, 1) for t in attr_accum if t is not None], dim=0
    ).numpy()
    return mean_attr  # [num_layers, intermediate_size]


def compute_mlp_q1_causal_attribution(
    model: torch.nn.Module,
    tokenizer: Any,
    root_q1_probes: Sequence[dict[str, Any]],
    root_token_ids: Sequence[int],
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Compute mean causal attribution (`act * grad`) wrt `root` `Q1` synthetic-fact logit-diff.

    For each `root` Q1 prompt, defines scalar objective at the final prompt position:
        `score = logit(target_property) - mean(logit(d) for d in distractor_token_ids)`
    and accumulates `sum_{pos=root_pos..last_pos} act[layer, pos] * grad[layer, pos]` across
    all layers. Used post-training (e.g. `step_end`) for Level 7 RQ2 causal zero-ablation.
    """
    if not root_q1_probes:
        raise ValueError("root_q1_probes must be non-empty for Q1 causal attribution.")

    model.eval()
    target_device = torch.device(device)
    model.to(target_device)

    down_projs = _get_mlp_down_projections(model)
    num_layers = len(down_projs)
    embed_layer = model.get_input_embeddings()

    saved_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    attr_accum: list[torch.Tensor | None] = [None] * num_layers
    count = 0

    try:
        for probe in root_q1_probes:
            prompt = str(probe["prompt"])
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            root_pos = find_subsequence_final_position(ids, root_token_ids)
            last_pos = len(ids) - 1

            tgt_id = int(probe["target_property_token_id"])
            dist_ids = [int(d) for d in probe.get("distractor_token_ids", [])]
            if not dist_ids:
                raise ValueError(f"Q1 probe {probe.get('probe_id')} has no distractor_token_ids.")

            input_ids = torch.tensor([ids], dtype=torch.long, device=target_device)
            prompt_contribs: list[torch.Tensor] | None = None
            for _attempt in range(5):
                with torch.no_grad():
                    embeds_detached = embed_layer(input_ids).detach().clone()
                inputs_embeds = embeds_detached.requires_grad_(True)

                captured_acts: list[torch.Tensor | None] = [None] * num_layers
                handles = []
                try:
                    for layer_idx, proj in enumerate(down_projs):

                        def _make_attr_hook(li: int):
                            def _pre_hook(
                                _mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
                            ) -> None:
                                act = inputs[0]
                                act.retain_grad()
                                captured_acts[li] = act

                            return _pre_hook

                        handles.append(proj.register_forward_pre_hook(_make_attr_hook(layer_idx)))

                    logits = model(
                        inputs_embeds=inputs_embeds, use_cache=False
                    ).logits[0, last_pos, :].float()
                    dist_mean = torch.stack([logits[did] for did in dist_ids]).mean()
                    objective = logits[tgt_id] - dist_mean
                    objective.backward()

                    contribs_try: list[torch.Tensor] = []
                    valid = True
                    for act in captured_acts:
                        if act is None or act.grad is None:
                            valid = False
                            break
                        a_slice = act[0, root_pos : last_pos + 1, :].detach().float()
                        g_slice = act.grad[0, root_pos : last_pos + 1, :].detach().float()
                        if not (torch.isfinite(a_slice).all() and torch.isfinite(g_slice).all()):
                            valid = False
                            break
                        if float(g_slice.abs().max().item()) > 1e5:
                            valid = False
                            break
                        c_vec = (a_slice * g_slice).sum(dim=0).cpu().to(torch.float64)
                        contribs_try.append(c_vec)
                    if valid and len(contribs_try) == num_layers:
                        prompt_contribs = contribs_try
                        break
                finally:
                    captured_acts.clear()
                    for h in handles:
                        h.remove()

            if prompt_contribs is None:
                raise RuntimeError(
                    f"Q1 backward attribution remained non-finite/unstable after 5 attempts on {prompt!r}"
                )
            for li, c_vec in enumerate(prompt_contribs):
                if attr_accum[li] is None:
                    attr_accum[li] = c_vec
                else:
                    attr_accum[li] = attr_accum[li] + c_vec
            count += 1
    finally:
        for p, orig in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(orig)

    return torch.stack(
        [t / max(count, 1) for t in attr_accum if t is not None], dim=0
    ).numpy()


def fit_residual_linear_probe(
    pos_resid: np.ndarray,
    neg_resid: np.ndarray,
    *,
    cv_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Fit a 5-fold stratified CV L2-regularized linear probe per layer on residual stream.

    Uses the exact dual Woodbury ridge form (`N_train x N_train` solve) in pure NumPy
    with fold-isolated feature standardization (zero train/val leakage).
    """
    if pos_resid.ndim != 3 or neg_resid.ndim != 3:
        raise ValueError("pos_resid and neg_resid must have shape [N, num_layers, hidden_size].")
    n_pos, num_layers, _hidden = pos_resid.shape
    n_neg = neg_resid.shape[0]
    n_folds = max(2, min(int(cv_folds), n_pos, n_neg))

    rng = np.random.default_rng(seed)
    pos_perm = rng.permutation(n_pos)
    neg_perm = rng.permutation(n_neg)
    pos_folds = np.array_split(pos_perm, n_folds)
    neg_folds = np.array_split(neg_perm, n_folds)

    layer_results: list[dict[str, Any]] = []
    for li in range(num_layers):
        xp = pos_resid[:, li, :].astype(np.float64)
        xn = neg_resid[:, li, :].astype(np.float64)

        oof_pos = np.empty(n_pos, dtype=np.float64)
        oof_neg = np.empty(n_neg, dtype=np.float64)

        for fold_idx in range(n_folds):
            val_p_idx = pos_folds[fold_idx]
            val_n_idx = neg_folds[fold_idx]
            tr_p_idx = np.concatenate([pos_folds[f] for f in range(n_folds) if f != fold_idx])
            tr_n_idx = np.concatenate([neg_folds[f] for f in range(n_folds) if f != fold_idx])

            x_tr = np.concatenate([xp[tr_p_idx], xn[tr_n_idx]], axis=0)
            y_tr = np.concatenate(
                [np.ones(len(tr_p_idx), dtype=np.float64), -np.ones(len(tr_n_idx), dtype=np.float64)]
            )
            x_val_p = xp[val_p_idx]
            x_val_n = xn[val_n_idx]

            # Fold-isolated standardization
            mu = np.mean(x_tr, axis=0, keepdims=True)
            sd = np.std(x_tr, axis=0, keepdims=True)
            sd = np.where(sd < 1e-8, 1.0, sd)

            x_tr_s = (x_tr - mu) / sd
            x_vp_s = (x_val_p - mu) / sd
            x_vn_s = (x_val_n - mu) / sd

            # Dual ridge solve: alpha = (X X^T + lambda I)^{-1} y
            gram = x_tr_s @ x_tr_s.T
            gram[np.diag_indices_from(gram)] += float(l2_reg)
            alpha = np.linalg.solve(gram, y_tr)

            oof_pos[val_p_idx] = (x_vp_s @ x_tr_s.T) @ alpha
            oof_neg[val_n_idx] = (x_vn_s @ x_tr_s.T) @ alpha

        auroc = compute_auroc(oof_pos, oof_neg)
        smd = compute_smd(oof_pos, oof_neg)
        layer_results.append(
            {
                "layer": int(li),
                "cv_auroc": round(float(auroc), 6),
                "cv_smd": round(float(smd), 6),
            }
        )

    return layer_results


def _percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Return scale-invariant `[0, 1]` percentile ranks using exact midranks."""
    n = values.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)
    return _midranks(values) / float(n)


def _select_top_k_neurons_scale_invariant(
    *,
    aurocs: np.ndarray,
    smds: np.ndarray,
    attributions: np.ndarray,
    neg_rms_norms: np.ndarray,
    variances: np.ndarray,
    exclude_early_layers: Sequence[int],
    min_variance_eps: float,
    min_auroc_screen: float,
    max_k: int,
    chain_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select top-`max_k` neurons via scale-invariant mean percentile rank of `(AUROC, causal_attr)`.

    Relaxes `min_auroc_screen` progressively with a logged warning if fewer than `max_k`
    neurons pass both strict gates rather than crashing.
    """
    num_layers, intermediate_size = aurocs.shape
    excluded_set = {int(l) for l in exclude_early_layers}

    eligible_mask = np.ones((num_layers, intermediate_size), dtype=bool)
    for li in excluded_set:
        if 0 <= li < num_layers:
            eligible_mask[li, :] = False
    eligible_mask &= variances > float(min_variance_eps)

    total_eligible = int(np.sum(eligible_mask))
    if total_eligible < max_k:
        raise RuntimeError(
            f"[{chain_id}] Only {total_eligible} non-dead eligible neurons after excluding layers "
            f"{sorted(excluded_set)}, fewer than max_k={max_k}."
        )

    # Progressive threshold ladder keeping `mean_causal_attr > 0` as long as possible.
    auroc_ladder = [float(min_auroc_screen)]
    for fallback_thresh in (0.60, 0.55, 0.50, 0.0):
        if fallback_thresh < auroc_ladder[-1]:
            auroc_ladder.append(fallback_thresh)

    chosen_mask: np.ndarray | None = None
    used_auroc_thresh = float(min_auroc_screen)
    relaxed_attr_gate = False

    for thresh in auroc_ladder:
        mask = eligible_mask & (aurocs >= thresh) & (attributions > 0.0)
        if int(np.sum(mask)) >= max_k:
            chosen_mask = mask
            used_auroc_thresh = thresh
            break

    if chosen_mask is None:
        # Last-resort fallback (e.g., tiny random-init dummy model where few neurons have attr > 0)
        relaxed_attr_gate = True
        used_auroc_thresh = 0.0
        chosen_mask = eligible_mask
        warnings.warn(
            f"[{chain_id}] Fewer than {max_k} neurons passed `auroc >= {min_auroc_screen}` "
            "and `causal_attr > 0`; relaxing both gates for fallback selection.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif used_auroc_thresh < float(min_auroc_screen):
        warnings.warn(
            f"[{chain_id}] Fewer than {max_k} neurons passed strict `auroc >= {min_auroc_screen}` "
            f"and `causal_attr > 0`; relaxed `min_auroc_screen` to {used_auroc_thresh:.2f}.",
            RuntimeWarning,
            stacklevel=2,
        )

    cand_layers, cand_neurons = np.nonzero(chosen_mask)
    cand_aurocs = aurocs[cand_layers, cand_neurons]
    cand_attrs = attributions[cand_layers, cand_neurons]

    auroc_pct = _percentile_ranks(cand_aurocs)
    attr_pct = _percentile_ranks(cand_attrs)
    combined_rank_score = 0.5 * auroc_pct + 0.5 * attr_pct

    # Deterministic descending sort by (combined_rank_score, auroc, causal_attr, -layer, -neuron)
    order = sorted(
        range(len(cand_layers)),
        key=lambda i: (
            -float(combined_rank_score[i]),
            -float(cand_aurocs[i]),
            -float(cand_attrs[i]),
            int(cand_layers[i]),
            int(cand_neurons[i]),
        ),
    )

    selected: list[dict[str, Any]] = []
    for rank_pos, idx in enumerate(order[:max_k], start=1):
        li = int(cand_layers[idx])
        ni = int(cand_neurons[idx])
        selected.append(
            {
                "rank": rank_pos,
                "layer": li,
                "neuron_idx": ni,
                "auroc": round(float(aurocs[li, ni]), 6),
                "smd": round(float(smds[li, ni]), 6),
                "causal_attribution": round(float(attributions[li, ni]), 8),
                "neg_baseline_rms_norm": round(float(neg_rms_norms[li, ni]), 6),
                "auroc_pct_rank": round(float(auroc_pct[idx]), 6),
                "attr_pct_rank": round(float(attr_pct[idx]), 6),
                "combined_rank_score": round(float(combined_rank_score[idx]), 6),
            }
        )

    meta = {
        "total_eligible_neurons": total_eligible,
        "candidate_pool_size": int(len(cand_layers)),
        "requested_min_auroc_screen": float(min_auroc_screen),
        "effective_min_auroc_screen": float(used_auroc_thresh),
        "relaxed_attr_gate": bool(relaxed_attr_gate),
    }
    return selected, meta


def _select_layer_norm_matched_random_controls(
    *,
    selected_neurons: Sequence[dict[str, Any]],
    aurocs: np.ndarray,
    smds: np.ndarray,
    neg_rms_norms: np.ndarray,
    variances: np.ndarray,
    min_variance_eps: float,
    candidate_window: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select activation-norm-matched random control neurons in the same layer.

    Matches baseline firing RMS norm computed strictly on `matched_neg` sentences.
    """
    rng = np.random.default_rng(seed)
    used_pairs = {(int(n["layer"]), int(n["neuron_idx"])) for n in selected_neurons}
    controls: list[dict[str, Any]] = []

    for sel in selected_neurons:
        li = int(sel["layer"])
        target_norm = float(neg_rms_norms[li, int(sel["neuron_idx"])])

        # Eligible non-dead neurons in the SAME layer not already selected or used as controls
        layer_norms = neg_rms_norms[li]
        layer_vars = variances[li]
        cands = [
            j
            for j in range(layer_norms.shape[0])
            if (li, j) not in used_pairs and float(layer_vars[j]) > float(min_variance_eps)
        ]
        if not cands:
            raise RuntimeError(f"No available control neurons in layer {li}.")

        cands.sort(key=lambda j: abs(float(layer_norms[j]) - target_norm))
        pool = cands[: max(1, min(int(candidate_window), len(cands)))]
        chosen_j = int(pool[int(rng.integers(0, len(pool)))])
        used_pairs.add((li, chosen_j))

        controls.append(
            {
                "matched_to_rank": int(sel["rank"]),
                "layer": li,
                "neuron_idx": chosen_j,
                "neg_baseline_rms_norm": round(float(layer_norms[chosen_j]), 6),
                "target_neg_baseline_rms_norm": round(target_norm, 6),
                "auroc": round(float(aurocs[li, chosen_j]), 6),
                "smd": round(float(smds[li, chosen_j]), 6),
            }
        )

    return controls


def screen_root_neurons(
    model: torch.nn.Module,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    config: dict[str, Any],
    *,
    output_path: str | Path | None = None,
    print_summary: bool = True,
) -> dict[str, Any]:
    """Run full `N1` screening + pre-training baseline sanity checks across all pilot chains."""
    seed = int(config.get("seed", 42))
    scr_cfg = config.get("screening", {})
    probe_cfg = config.get("probes", {})

    k_values = sorted(int(k) for k in scr_cfg.get("k_values", [1, 5, 10]))
    max_k = max(k_values)
    exclude_early = [int(l) for l in scr_cfg.get("exclude_early_layers", [0, 1])]
    min_var_eps = float(scr_cfg.get("min_variance_eps", 1e-8))
    min_auroc_screen = float(scr_cfg.get("min_auroc_screen", 0.65))
    cv_folds = int(scr_cfg.get("residual_probe_cv_folds", 5))
    l2_reg = float(scr_cfg.get("residual_probe_l2_reg", 1.0))
    ctrl_window = int(scr_cfg.get("random_control_candidate_window", 20))
    invented_band = [float(x) for x in scr_cfg.get("baseline_invented_auroc_band", [0.30, 0.70])]
    batch_size = int(scr_cfg.get("batch_size", 32))
    device = str(scr_cfg.get("device", "cpu"))
    p1_margin_min = float(probe_cfg.get("p1_root_margin_min", 0.5))

    chains_out: dict[str, Any] = {}

    for c_idx, chain in enumerate(chains):
        cid = str(chain["chain_id"])
        ceval = eval_probes["chains"][cid]
        m1_root = ceval["m1_selectivity"]["root"]
        root_token_ids = [int(i) for i in m1_root["token_ids"]]

        pos_texts = [str(r["text"]) for r in m1_root["positives"]]
        neg_texts = [str(r["text"]) for r in m1_root["matched_negatives"]]
        neg_ctrl_words = [str(r["control_word"]) for r in m1_root["matched_negatives"]]
        neg_token_id_lists = [
            tokenizer.encode(f" {w}", add_special_tokens=False) for w in neg_ctrl_words
        ]

        # 1. Extract MLP & residual activations on root positives and matched negatives
        pos_mlp, pos_resid = extract_target_activations(
            model,
            tokenizer,
            pos_texts,
            [root_token_ids] * len(pos_texts),
            extract_residual=True,
            batch_size=batch_size,
            device=device,
        )
        neg_mlp, neg_resid = extract_target_activations(
            model,
            tokenizer,
            neg_texts,
            neg_token_id_lists,
            extract_residual=True,
            batch_size=batch_size,
            device=device,
        )
        assert pos_resid is not None and neg_resid is not None

        num_layers, intermediate_size = pos_mlp.shape[1], pos_mlp.shape[2]

        # 2. Vectorized AUROC, SMD, variance, and matched-negative baseline RMS norm
        aurocs = np.empty((num_layers, intermediate_size), dtype=np.float64)
        smds = np.empty((num_layers, intermediate_size), dtype=np.float64)
        variances = np.empty((num_layers, intermediate_size), dtype=np.float64)
        neg_rms_norms = np.sqrt(np.mean(neg_mlp.astype(np.float64) ** 2, axis=0))

        for li in range(num_layers):
            p_l = pos_mlp[:, li, :].astype(np.float64)
            n_l = neg_mlp[:, li, :].astype(np.float64)
            aurocs[li] = compute_auroc_matrix(p_l, n_l)

            # Vectorized SMD
            n1, n2 = p_l.shape[0], n_l.shape[0]
            var1 = np.var(p_l, axis=0, ddof=1) if n1 > 1 else np.zeros(intermediate_size)
            var2 = np.var(n_l, axis=0, ddof=1) if n2 > 1 else np.zeros(intermediate_size)
            pooled_sd = np.sqrt(np.maximum(((n1 - 1) * var1 + (n2 - 1) * var2) / max(n1 + n2 - 2, 1), 0.0))
            mean_diff = np.mean(p_l, axis=0) - np.mean(n_l, axis=0)
            smds[li] = np.where(
                (pooled_sd <= 1e-8) & (np.abs(mean_diff) <= 1e-8),
                0.0,
                mean_diff / np.maximum(pooled_sd, 1e-8),
            )
            variances[li] = np.var(np.concatenate([p_l, n_l], axis=0), axis=0)

        # 3. Causal attribution (act * grad wrt root P1 property logit-diff)
        root_p1_probes = [
            p for p in ceval.get("p1_property_probes", []) if p.get("target_role") == "root"
        ]
        attributions = compute_mlp_causal_attribution(
            model,
            tokenizer,
            root_p1_probes,
            root_token_ids,
            device=device,
        )

        # 4. Scale-invariant top-k selection & layer/norm-matched random controls
        selected_top_max, selection_meta = _select_top_k_neurons_scale_invariant(
            aurocs=aurocs,
            smds=smds,
            attributions=attributions,
            neg_rms_norms=neg_rms_norms,
            variances=variances,
            exclude_early_layers=exclude_early,
            min_variance_eps=min_var_eps,
            min_auroc_screen=min_auroc_screen,
            max_k=max_k,
            chain_id=cid,
        )
        random_controls = _select_layer_norm_matched_random_controls(
            selected_neurons=selected_top_max,
            aurocs=aurocs,
            smds=smds,
            neg_rms_norms=neg_rms_norms,
            variances=variances,
            min_variance_eps=min_var_eps,
            candidate_window=ctrl_window,
            seed=seed + 777 + c_idx * 1009,
        )

        top_k_map = {str(k): selected_top_max[:k] for k in k_values}
        ctrl_k_map = {str(k): random_controls[:k] for k in k_values}

        # 5. Per-layer 5-fold CV residual-stream linear probe (whole-model control)
        residual_probes = fit_residual_linear_probe(
            pos_resid,
            neg_resid,
            cv_folds=cv_folds,
            l2_reg=l2_reg,
            seed=seed + c_idx * 31,
        )
        best_resid = max(residual_probes, key=lambda r: r["cv_auroc"])

        # 6. Pre-training Sanity Check A: P1 base-model delta_log_p > margin on root
        p1_root_eval = score_p1_probes(
            model,
            tokenizer,
            root_p1_probes,
            batch_size=batch_size,
            device=device,
        )
        root_p1_summary = p1_root_eval["by_role"].get("root", {})
        root_p1_delta = float(root_p1_summary.get("mean_delta_log_p", 0.0))
        clears_margin = root_p1_delta >= p1_margin_min

        # 7. Pre-training Sanity Check B: baseline AUROC of selected top-max_k root neurons
        #    on invented tokens (`w1`, `wk`, `endpoint`, `endpoint_sibling`, `filler`).
        sel_pairs = [(int(n["layer"]), int(n["neuron_idx"])) for n in selected_top_max]
        invented_baseline: dict[str, Any] = {}

        for hop_role in ("w1", "wk", "endpoint", "endpoint_sibling", "filler"):
            if hop_role in ceval["m1_selectivity"]:
                hb = ceval["m1_selectivity"][hop_role]
                h_word = str(hb["word"])
                h_tok_ids = [int(i) for i in hb["token_ids"]]
                h_pos_texts = [str(r["text"]) for r in hb["positives"]]
                h_neg_texts = [str(r["text"]) for r in hb["matched_negatives"]]
                h_neg_words = [str(r["control_word"]) for r in hb["matched_negatives"]]
                h_neg_ids = [
                    tokenizer.encode(f" {w}", add_special_tokens=False) for w in h_neg_words
                ]
            else:
                # Build filler evaluation sentences on held-out M1 templates matching root negatives
                h_word = str(chain["filler"])
                h_tok_ids = [int(i) for i in chain["hop_token_ids"]["filler"]]
                n_eval = len(pos_texts)
                h_pos_texts = [M1_EVAL_TEMPLATES[i].format(word=h_word) for i in range(n_eval)]
                h_neg_texts = neg_texts
                h_neg_ids = neg_token_id_lists

            h_pos_mlp, _ = extract_target_activations(
                model,
                tokenizer,
                h_pos_texts,
                [h_tok_ids] * len(h_pos_texts),
                extract_residual=False,
                batch_size=batch_size,
                device=device,
            )
            h_neg_mlp, _ = extract_target_activations(
                model,
                tokenizer,
                h_neg_texts,
                h_neg_ids,
                extract_residual=False,
                batch_size=batch_size,
                device=device,
            )

            per_neuron_aurocs = [
                round(float(compute_auroc(h_pos_mlp[:, li, ni], h_neg_mlp[:, li, ni])), 6)
                for li, ni in sel_pairs
            ]
            mean_h_auroc = float(np.mean(per_neuron_aurocs))
            in_band = invented_band[0] <= mean_h_auroc <= invented_band[1]
            invented_baseline[hop_role] = {
                "word": h_word,
                "mean_auroc_top_k": round(mean_h_auroc, 6),
                "per_neuron_aurocs": per_neuron_aurocs,
                "within_null_band": bool(in_band),
            }

            # For 2-token `spelling` hops, also track subword1 (bridge-stem) baseline AUROC
            if chain.get("link_family") == "spelling" and len(h_tok_ids) >= 2:
                h_pos_sw1, _ = extract_target_activations(
                    model,
                    tokenizer,
                    h_pos_texts,
                    [h_tok_ids] * len(h_pos_texts),
                    extract_residual=False,
                    position="subword1",
                    batch_size=batch_size,
                    device=device,
                )
                sw1_aurocs = [
                    round(float(compute_auroc(h_pos_sw1[:, li, ni], h_neg_mlp[:, li, ni])), 6)
                    for li, ni in sel_pairs
                ]
                mean_sw1 = float(np.mean(sw1_aurocs))
                invented_baseline[f"{hop_role}_subword1"] = {
                    "word": h_word,
                    "position": "subword1",
                    "mean_auroc_top_k": round(mean_sw1, 6),
                    "per_neuron_aurocs": sw1_aurocs,
                    "within_null_band": bool(invented_band[0] <= mean_sw1 <= invented_band[1]),
                }

        chains_out[cid] = {
            "chain_id": cid,
            "link_family": chain["link_family"],
            "root": chain["root"],
            "selection_meta": selection_meta,
            "top_k_neurons": top_k_map,
            "random_control_neurons": ctrl_k_map,
            "residual_stream_linear_probe": {
                "cv_folds": cv_folds,
                "l2_reg": l2_reg,
                "per_layer": residual_probes,
                "peak_layer": int(best_resid["layer"]),
                "peak_cv_auroc": float(best_resid["cv_auroc"]),
            },
            "baseline_sanity_checks": {
                "p1_root_margin_min": p1_margin_min,
                "root_p1_mean_delta_log_p": round(root_p1_delta, 6),
                "root_p1_vs_sibling": root_p1_summary.get("mean_delta_vs_sibling"),
                "root_p1_vs_unrelated": root_p1_summary.get("mean_delta_vs_unrelated"),
                "root_p1_top1_accuracy": root_p1_summary.get("top1_accuracy"),
                "clears_p1_margin": bool(clears_margin),
                "invented_tokens_null_band": invented_band,
                "invented_tokens_baseline_auroc": invented_baseline,
            },
        }

    payload: dict[str, Any] = {
        "model_id": config.get("model_id"),
        "revision": config.get("revision"),
        "seed": seed,
        "k_values": k_values,
        "exclude_early_layers": exclude_early,
        "chains": chains_out,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if print_summary:
        print(
            f"\n=== N1 Root-Neuron Screening Summary ({config.get('model_id')} @ {config.get('revision')}) ==="
        )
        for cid, entry in chains_out.items():
            bs = entry["baseline_sanity_checks"]
            rp = entry["residual_stream_linear_probe"]
            inv = bs["invented_tokens_baseline_auroc"]
            print(
                f"\n[{cid}] root={entry['root']!r} ({entry['link_family']}) | "
                f"P1 root delta_log_p={bs['root_p1_mean_delta_log_p']:+.3f} "
                f"(top1={bs['root_p1_top1_accuracy']:.2f}, clears>={bs['p1_root_margin_min']}: {bs['clears_p1_margin']}) | "
                f"ResidProbe peak=L{rp['peak_layer']} AUROC={rp['peak_cv_auroc']:.4f}"
            )
            print("  Top-5 selected MLP neurons:")
            for n in entry["top_k_neurons"][str(min(5, max_k))]:
                print(
                    f"    #{n['rank']} L{n['layer']:02d}:N{n['neuron_idx']:04d}  "
                    f"AUROC={n['auroc']:.4f}  SMD={n['smd']:+.2f}  "
                    f"Attr={n['causal_attribution']:+.5f}  NegRMS={n['neg_baseline_rms_norm']:.4f}"
                )
            inv_str = ", ".join(
                f"{r}={inv[r]['mean_auroc_top_k']:.3f}({inv[r]['word']})"
                for r in ("w1", "wk", "endpoint", "endpoint_sibling", "filler")
            )
            print(f"  Baseline AUROC on invented tokens: {inv_str}")

    return payload


def screen_q1_root_neurons(
    model: torch.nn.Module,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    config: dict[str, Any],
    *,
    p1_root_neurons: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Post-training `Q1`-causal root-neuron screener (Level 7 companion to `N1` `P1` screening).

    Screens top-`k` (`k in {1, 5, 10}`) MLP neurons on a trained checkpoint (`step_end`)
    by scale-invariant combined rank of `root` selectivity (`AUROC`) and exact `Q1`
    causal attribution (`act * grad` wrt `root`'s `Q1` synthetic-fact logit-diff),
    plus layer- and baseline-activation-norm matched random controls.
    """
    from rg.probes import score_q1_probes

    seed = int(config.get("seed", 42))
    scr_cfg = config.get("screening", {})
    k_values = sorted(int(k) for k in scr_cfg.get("k_values", [1, 5, 10]))
    max_k = max(k_values)
    exclude_early = [int(l) for l in scr_cfg.get("exclude_early_layers", [0, 1])]
    min_var_eps = float(scr_cfg.get("min_variance_eps", 1e-8))
    min_auroc_screen = float(scr_cfg.get("min_auroc_screen", 0.65))
    ctrl_window = int(scr_cfg.get("random_control_candidate_window", 20))
    batch_size = int(scr_cfg.get("batch_size", 32))
    target_device = device or str(scr_cfg.get("device", "cpu"))

    chains_out: dict[str, Any] = {}
    for c_idx, chain in enumerate(chains):
        cid = str(chain["chain_id"])
        ceval = eval_probes["chains"][cid]
        m1_root = ceval["m1_selectivity"]["root"]
        root_token_ids = [int(i) for i in m1_root["token_ids"]]

        pos_texts = [str(r["text"]) for r in m1_root["positives"]]
        neg_texts = [str(r["text"]) for r in m1_root["matched_negatives"]]
        neg_ctrl_words = [str(r["control_word"]) for r in m1_root["matched_negatives"]]
        neg_token_id_lists = [
            tokenizer.encode(f" {w}", add_special_tokens=False) for w in neg_ctrl_words
        ]

        pos_mlp, _ = extract_target_activations(
            model,
            tokenizer,
            pos_texts,
            [root_token_ids] * len(pos_texts),
            extract_residual=False,
            batch_size=batch_size,
            device=target_device,
        )
        neg_mlp, _ = extract_target_activations(
            model,
            tokenizer,
            neg_texts,
            neg_token_id_lists,
            extract_residual=False,
            batch_size=batch_size,
            device=target_device,
        )

        num_layers, intermediate_size = pos_mlp.shape[1], pos_mlp.shape[2]
        aurocs = np.empty((num_layers, intermediate_size), dtype=np.float64)
        smds = np.empty((num_layers, intermediate_size), dtype=np.float64)
        variances = np.empty((num_layers, intermediate_size), dtype=np.float64)
        neg_rms_norms = np.sqrt(np.mean(neg_mlp.astype(np.float64) ** 2, axis=0))

        for li in range(num_layers):
            p_l = pos_mlp[:, li, :].astype(np.float64)
            n_l = neg_mlp[:, li, :].astype(np.float64)
            aurocs[li] = compute_auroc_matrix(p_l, n_l)
            n1, n2 = p_l.shape[0], n_l.shape[0]
            var1 = np.var(p_l, axis=0, ddof=1) if n1 > 1 else np.zeros(intermediate_size)
            var2 = np.var(n_l, axis=0, ddof=1) if n2 > 1 else np.zeros(intermediate_size)
            pooled_sd = np.sqrt(
                np.maximum(((n1 - 1) * var1 + (n2 - 1) * var2) / max(n1 + n2 - 2, 1), 0.0)
            )
            mean_diff = np.mean(p_l, axis=0) - np.mean(n_l, axis=0)
            smds[li] = np.where(
                (pooled_sd <= 1e-8) & (np.abs(mean_diff) <= 1e-8),
                0.0,
                mean_diff / np.maximum(pooled_sd, 1e-8),
            )
            variances[li] = np.var(np.concatenate([p_l, n_l], axis=0), axis=0)

        root_q1_probes = [
            p for p in ceval.get("q1_synthetic_fact_probes", []) if p.get("target_role") == "root"
        ]
        q1_attrs = compute_mlp_q1_causal_attribution(
            model,
            tokenizer,
            root_q1_probes,
            root_token_ids,
            device=target_device,
        )

        # Rank by Q1 causal attribution (with scale-invariant AUROC + Q1_attr combined rank)
        selected_top_max, selection_meta = _select_top_k_neurons_scale_invariant(
            aurocs=aurocs,
            smds=smds,
            attributions=q1_attrs,
            neg_rms_norms=neg_rms_norms,
            variances=variances,
            exclude_early_layers=exclude_early,
            min_variance_eps=min_var_eps,
            min_auroc_screen=min_auroc_screen,
            max_k=max_k,
            chain_id=f"{cid}_q1",
        )
        # Also compute pure Q1-attribution top-max_k (catches newly formed Q1 readout neurons
        # that fire at post-root cloze positions even if root-position AUROC is moderate).
        excluded_set = {int(l) for l in exclude_early}
        elig = np.ones((num_layers, intermediate_size), dtype=bool)
        for li in excluded_set:
            if 0 <= li < num_layers:
                elig[li, :] = False
        elig &= variances > float(min_var_eps)
        elig_l, elig_n = np.nonzero(elig)
        pure_order = sorted(
            range(len(elig_l)),
            key=lambda i: (-float(q1_attrs[elig_l[i], elig_n[i]]), int(elig_l[i]), int(elig_n[i])),
        )
        pure_q1_attr_neurons = [
            {
                "rank": r_idx,
                "layer": int(elig_l[idx]),
                "neuron_idx": int(elig_n[idx]),
                "auroc": round(float(aurocs[elig_l[idx], elig_n[idx]]), 6),
                "smd": round(float(smds[elig_l[idx], elig_n[idx]]), 6),
                "causal_attribution": round(float(q1_attrs[elig_l[idx], elig_n[idx]]), 8),
                "neg_baseline_rms_norm": round(float(neg_rms_norms[elig_l[idx], elig_n[idx]]), 6),
            }
            for r_idx, idx in enumerate(pure_order[:max_k], start=1)
        ]

        random_controls = _select_layer_norm_matched_random_controls(
            selected_neurons=selected_top_max,
            aurocs=aurocs,
            smds=smds,
            neg_rms_norms=neg_rms_norms,
            variances=variances,
            min_variance_eps=min_var_eps,
            candidate_window=ctrl_window,
            seed=seed + 1999 + c_idx * 1009,
        )
        pure_controls = _select_layer_norm_matched_random_controls(
            selected_neurons=pure_q1_attr_neurons,
            aurocs=aurocs,
            smds=smds,
            neg_rms_norms=neg_rms_norms,
            variances=variances,
            min_variance_eps=min_var_eps,
            candidate_window=ctrl_window,
            seed=seed + 2999 + c_idx * 1009,
        )

        q1_root_eval = score_q1_probes(
            model, tokenizer, root_q1_probes, batch_size=batch_size, device=target_device
        )

        overlap_with_p1: dict[str, int] | None = None
        if p1_root_neurons is not None and cid in p1_root_neurons.get("chains", {}):
            overlap_with_p1 = {}
            for k in k_values:
                ks = str(k)
                q1_set = {(n["layer"], n["neuron_idx"]) for n in selected_top_max[:k]}
                p1_set = {
                    (int(n["layer"]), int(n["neuron_idx"]))
                    for n in p1_root_neurons["chains"][cid]["top_k_neurons"][ks]
                }
                overlap_with_p1[ks] = len(q1_set & p1_set)

        chains_out[cid] = {
            "chain_id": cid,
            "link_family": chain["link_family"],
            "root": chain["root"],
            "selection_meta": selection_meta,
            "root_q1_summary": q1_root_eval["by_role"].get("root", {}),
            "top_k_neurons": {str(k): selected_top_max[:k] for k in k_values},
            "random_control_neurons": {str(k): random_controls[:k] for k in k_values},
            "pure_attr_top_k_neurons": {str(k): pure_q1_attr_neurons[:k] for k in k_values},
            "pure_attr_random_controls": {str(k): pure_controls[:k] for k in k_values},
            "overlap_with_p1_top_k": overlap_with_p1,
        }

    payload: dict[str, Any] = {
        "model_id": config.get("model_id"),
        "revision": config.get("revision"),
        "seed": seed,
        "screening_objective": "Q1_synthetic_fact_act_times_grad",
        "k_values": k_values,
        "exclude_early_layers": exclude_early,
        "chains": chains_out,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load_eval_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(data).__name__}")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to run `N1` root-neuron screening and export `artifacts/root_neurons_pilot.json`."""
    parser = argparse.ArgumentParser(description="Run Stage 0 N1 Root-Neuron Screener.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval_pilot.yaml",
        help="Path to eval pilot YAML config.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Explicit output JSON path (defaults to <output_dir>/root_neurons_pilot.json).",
    )
    args = parser.parse_args(argv)

    cfg = load_eval_config(args.config)
    chains = json.loads(Path(cfg["chains_path"]).read_text(encoding="utf-8"))
    eval_probes = json.loads(Path(cfg["eval_probes_path"]).read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_kwargs: dict[str, Any] = {}
    if cfg.get("revision") is not None:
        load_kwargs["revision"] = cfg["revision"]

    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], local_files_only=True, **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], dtype=torch.float32, local_files_only=True, **load_kwargs
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], dtype=torch.float32, **load_kwargs
        )

    out_path = (
        Path(args.output)
        if args.output
        else Path(cfg.get("output_dir", "artifacts")) / "root_neurons_pilot.json"
    )
    screen_root_neurons(
        model=model,
        tokenizer=tokenizer,
        chains=chains,
        eval_probes=eval_probes,
        config=cfg,
        output_path=out_path,
        print_summary=True,
    )
    print(f"\nExported N1 root neurons -> {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
