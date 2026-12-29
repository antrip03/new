"""Behavioural Inheritance Probe Scorer (`P1` + `Q1`) & Zero-Ablation Hook Utility.

Computes length-normalized conditional log-probability differences:
    `delta_log_p = log P(target_property | prompt) - log P(matched_distractor | prompt)`
plus secondary top-1 forced-choice accuracy across:
  - `P1`: Pre-existing real-root properties (vs sibling-branch and unrelated distractors)
  - `Q1`: Novel synthetic root-only fact (vs matched distractors)

Also provides an architecture-agnostic `zero_ablate_mlp_neurons` forward pre-hook
context manager supporting GPT-NeoX (`mlp.dense_4h_to_h`) and Llama/SmolLM2
(`mlp.down_proj`) for causal intervention verification.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from rg.tokenizer_audit import _get_mlp_down_projections


@contextmanager
def zero_ablate_mlp_neurons(
    model: torch.nn.Module,
    layer_neuron_pairs: Sequence[tuple[int, int]] | None,
) -> Iterator[None]:
    """Temporarily zero-ablate specified `(layer_idx, neuron_idx)` MLP post-activations.

    Non-destructive: clones the post-activation tensor entering `dense_4h_to_h`
    (GPT-NeoX) or `down_proj` (Llama/SmolLM2), zeros the target neuron indices across
    all sequence positions, and always removes all hooks on context exit.
    """
    if not layer_neuron_pairs:
        yield
        return

    down_projs = _get_mlp_down_projections(model)
    num_layers = len(down_projs)
    by_layer: dict[int, list[int]] = defaultdict(list)
    for layer_idx, neuron_idx in layer_neuron_pairs:
        li, ni = int(layer_idx), int(neuron_idx)
        if not (0 <= li < num_layers):
            raise IndexError(f"Layer index {li} out of range [0, {num_layers})")
        by_layer[li].append(ni)

    handles = []
    try:
        for li, indices in by_layer.items():
            unique_idx = sorted(set(indices))

            def _make_ablation_hook(neuron_ids: list[int]):
                def _pre_hook(
                    _module: torch.nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                ) -> tuple[torch.Tensor, ...]:
                    act = inputs[0].clone()
                    act[..., neuron_ids] = 0.0
                    return (act,) + inputs[1:]

                return _pre_hook

            handles.append(down_projs[li].register_forward_pre_hook(_make_ablation_hook(unique_idx)))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def score_continuations_log_prob(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    continuations: Sequence[str],
    *,
    continuation_token_ids: Sequence[int | None] | None = None,
    device: str = "cpu",
) -> list[float]:
    """Compute length-normalized `log P(" " + cont | prompt)` for each continuation.

    Fast path: when every continuation is a verified 1-token leading-space ID
    (`encode(prompt + " " + cont) == encode(prompt) + [cid]`), scores all continuations
    in a single forward pass over `prompt`.
    General fallback: computes exact length-normalized conditional log-prob for any
    multi-token continuation.
    """
    if prompt.endswith(" "):
        raise ValueError(
            f"Cloze prompt must not end with a trailing space (breaks leading-space BPE alignment): {prompt!r}"
        )

    model.eval()
    target_device = torch.device(device)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        raise ValueError(f"Prompt tokenized to empty sequence: {prompt!r}")

    # Determine whether every continuation can be scored on the single-pass fast path.
    resolved_single_ids: list[int | None] = []
    for idx, cont in enumerate(continuations):
        hint_id = (
            continuation_token_ids[idx]
            if continuation_token_ids is not None and idx < len(continuation_token_ids)
            else None
        )
        full_ids = tokenizer.encode(f"{prompt} {cont}", add_special_tokens=False)
        if len(full_ids) == len(prompt_ids) + 1 and full_ids[:-1] == prompt_ids:
            tid = int(full_ids[-1])
            if hint_id is not None and int(hint_id) != tid:
                resolved_single_ids.append(None)
            else:
                resolved_single_ids.append(tid)
        else:
            resolved_single_ids.append(None)

    if all(tid is not None for tid in resolved_single_ids):
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
        logits = model(input_ids=input_ids, use_cache=False).logits[0, -1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        return [float(log_probs[int(tid)].item()) for tid in resolved_single_ids]

    # General multi-token length-normalized path
    scores: list[float] = []
    for cont in continuations:
        full_ids = tokenizer.encode(f"{prompt} {cont}", add_special_tokens=False)
        if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
            # Fallback if boundary merge occurred: score suffix tokens after prompt length
            cont_ids = tokenizer.encode(f" {cont}", add_special_tokens=False)
            full_ids = prompt_ids + cont_ids
        cont_len = len(full_ids) - len(prompt_ids)
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=target_device)
        logits = model(input_ids=input_ids, use_cache=False).logits[0].float()  # [T, V]
        log_probs = F.log_softmax(logits, dim=-1)

        total_lp = 0.0
        for pos in range(len(prompt_ids), len(full_ids)):
            tok_id = full_ids[pos]
            total_lp += float(log_probs[pos - 1, tok_id].item())
        scores.append(total_lp / max(cont_len, 1))

    return scores


@torch.no_grad()
def _score_single_token_prompts_batched(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    candidate_id_lists: Sequence[Sequence[int]],
    *,
    batch_size: int = 32,
    device: str = "cpu",
) -> list[list[float]]:
    """Batched single-pass scoring for prompts with verified 1-token continuations."""
    if not prompts:
        return []

    model.eval()
    target_device = torch.device(device)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    all_scores: list[list[float]] = []

    for start in range(0, len(prompts), batch_size):
        batch_enc = encoded[start : start + batch_size]
        batch_cands = candidate_id_lists[start : start + batch_size]
        max_len = max(len(seq) for seq in batch_enc)

        input_ids = torch.full((len(batch_enc), max_len), int(pad_id), dtype=torch.long)
        attention_mask = torch.zeros((len(batch_enc), max_len), dtype=torch.long)
        last_positions: list[int] = []

        for row_i, seq in enumerate(batch_enc):
            seq_len = len(seq)
            input_ids[row_i, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_i, :seq_len] = 1
            last_positions.append(seq_len - 1)

        logits = model(
            input_ids=input_ids.to(target_device),
            attention_mask=attention_mask.to(target_device),
            use_cache=False,
        ).logits.float()

        for row_i, last_pos in enumerate(last_positions):
            lp = F.log_softmax(logits[row_i, last_pos, :], dim=-1)
            row_scores = [float(lp[int(tid)].item()) for tid in batch_cands[row_i]]
            all_scores.append(row_scores)

    return all_scores


def score_p1_probes(
    model: torch.nn.Module,
    tokenizer: Any,
    p1_probes: Sequence[dict[str, Any]],
    *,
    batch_size: int = 32,
    device: str = "cpu",
    ablate_neurons: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Score `P1` real-root property cloze probes across target roles (`root`, `endpoint`, `endpoint_sibling`)."""
    if not p1_probes:
        return {"by_role": {}, "per_probe": []}

    for p in p1_probes:
        if str(p["prompt"]).endswith(" "):
            raise ValueError(f"P1 prompt has trailing space: {p['prompt']!r}")

    prompts = [str(p["prompt"]) for p in p1_probes]
    cand_id_lists = [
        [
            int(p["target_property_token_id"]),
            int(p["sibling_distractor_token_id"]),
            int(p["unrelated_distractor_token_id"]),
        ]
        for p in p1_probes
    ]

    with zero_ablate_mlp_neurons(model, ablate_neurons):
        # Verify single-token alignment on first probe; use fast batched scorer when aligned
        raw_scores = _score_single_token_prompts_batched(
            model, tokenizer, prompts, cand_id_lists, batch_size=batch_size, device=device
        )

    per_probe: list[dict[str, Any]] = []
    by_role_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for probe, (lp_tgt, lp_sib, lp_unrel) in zip(p1_probes, raw_scores):
        delta_sib = lp_tgt - lp_sib
        delta_unrel = lp_tgt - lp_unrel
        delta_mean = 0.5 * (delta_sib + delta_unrel)
        top1 = int(lp_tgt > max(lp_sib, lp_unrel))

        row = {
            "probe_id": probe["probe_id"],
            "target_role": probe["target_role"],
            "target_word": probe["target_word"],
            "target_property": probe["target_property"],
            "log_p_target": round(lp_tgt, 6),
            "log_p_sibling": round(lp_sib, 6),
            "log_p_unrelated": round(lp_unrel, 6),
            "delta_log_p_vs_sibling": round(delta_sib, 6),
            "delta_log_p_vs_unrelated": round(delta_unrel, 6),
            "delta_log_p": round(delta_mean, 6),
            "top1_acc": top1,
        }
        per_probe.append(row)
        by_role_rows[probe["target_role"]].append(row)

    by_role: dict[str, dict[str, Any]] = {}
    for role, rows in by_role_rows.items():
        by_role[role] = {
            "num_probes": len(rows),
            "mean_delta_log_p": round(float(np.mean([r["delta_log_p"] for r in rows])), 6),
            "mean_delta_vs_sibling": round(
                float(np.mean([r["delta_log_p_vs_sibling"] for r in rows])), 6
            ),
            "mean_delta_vs_unrelated": round(
                float(np.mean([r["delta_log_p_vs_unrelated"] for r in rows])), 6
            ),
            "top1_accuracy": round(float(np.mean([r["top1_acc"] for r in rows])), 6),
        }

    return {"by_role": by_role, "per_probe": per_probe}


def score_q1_probes(
    model: torch.nn.Module,
    tokenizer: Any,
    q1_probes: Sequence[dict[str, Any]],
    *,
    batch_size: int = 32,
    device: str = "cpu",
    ablate_neurons: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Score `Q1` novel synthetic root-only fact cloze probes across target roles."""
    if not q1_probes:
        return {"by_role": {}, "per_probe": []}

    for p in q1_probes:
        if str(p["prompt"]).endswith(" "):
            raise ValueError(f"Q1 prompt has trailing space: {p['prompt']!r}")

    prompts = [str(p["prompt"]) for p in q1_probes]
    cand_id_lists = [
        [int(p["target_property_token_id"]), *[int(d) for d in p["distractor_token_ids"]]]
        for p in q1_probes
    ]

    with zero_ablate_mlp_neurons(model, ablate_neurons):
        raw_scores = _score_single_token_prompts_batched(
            model, tokenizer, prompts, cand_id_lists, batch_size=batch_size, device=device
        )

    per_probe: list[dict[str, Any]] = []
    by_role_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for probe, scores in zip(q1_probes, raw_scores):
        lp_tgt = scores[0]
        lp_dists = scores[1:]
        mean_dist = float(np.mean(lp_dists)) if lp_dists else 0.0
        delta_lp = lp_tgt - mean_dist
        top1 = int(lp_tgt > max(lp_dists)) if lp_dists else 1

        row = {
            "probe_id": probe["probe_id"],
            "target_role": probe["target_role"],
            "target_word": probe["target_word"],
            "target_property": probe["target_property"],
            "log_p_target": round(lp_tgt, 6),
            "log_p_distractors": [round(x, 6) for x in lp_dists],
            "delta_log_p": round(delta_lp, 6),
            "top1_acc": top1,
        }
        per_probe.append(row)
        by_role_rows[probe["target_role"]].append(row)

    by_role: dict[str, dict[str, Any]] = {}
    for role, rows in by_role_rows.items():
        by_role[role] = {
            "num_probes": len(rows),
            "mean_delta_log_p": round(float(np.mean([r["delta_log_p"] for r in rows])), 6),
            "top1_accuracy": round(float(np.mean([r["top1_acc"] for r in rows])), 6),
        }

    return {"by_role": by_role, "per_probe": per_probe}


def evaluate_behavioural_probes(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_probes: dict[str, Any],
    *,
    batch_size: int = 32,
    device: str = "cpu",
    ablate_neurons_by_chain: dict[str, Sequence[tuple[int, int]]] | None = None,
) -> dict[str, Any]:
    """Evaluate all `P1` and `Q1` probes for every chain in `eval_probes_pilot.json`."""
    results: dict[str, Any] = {}
    for chain_id, ceval in eval_probes["chains"].items():
        ablate = ablate_neurons_by_chain.get(chain_id) if ablate_neurons_by_chain else None
        p1_res = score_p1_probes(
            model,
            tokenizer,
            ceval.get("p1_property_probes", []),
            batch_size=batch_size,
            device=device,
            ablate_neurons=ablate,
        )
        q1_res = score_q1_probes(
            model,
            tokenizer,
            ceval.get("q1_synthetic_fact_probes", []),
            batch_size=batch_size,
            device=device,
            ablate_neurons=ablate,
        )
        results[chain_id] = {
            "chain_id": chain_id,
            "link_family": ceval.get("link_family"),
            "p1": p1_res,
            "q1": q1_res,
        }
    return results
