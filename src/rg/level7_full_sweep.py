"""Track 2: Full Level 7 Post-Training Mechanistic Interpretability Sweep.

Implements three ICML-critical mechanistic verification modules on both
GPT-NeoX (`Pythia-160M`) and Llama/SwiGLU (`SmolLM2-360M`):
  - Module 7A — Necessity Cross-Check: In-distribution matched-negative **mean-ablation**
    side-by-side with **zero-ablation** across `k in {1, 5, 10, 20}` for `P1`-pretrain,
    `Q1`-combined, and `Q1`-pure-attr root neurons vs. layer/norm-matched random controls.
  - Module 7B — Sufficiency Tests:
      1. Cross-condition **activation patching**: patch donor (`full_chain`) MLP activations
         on top-`k` (`k in {5, 10, 20}`) root neurons vs. random controls into recipient
         (`masked` or `base`/`gate_upstream`) during `endpoint` `Q1` and `P1` forward passes.
      2. **Directional steering**: add scaled root activation vectors (`alpha in {0.5, 1.0, 2.0}`)
         on top-`k` root neurons vs. matched-norm random controls into recipient during
         `endpoint` `Q1` and `P1` forward passes.
  - Module 7C — Full 18-Chain 5-Way `S1` Component Weight Swaps (`base_only`, `embed_only`,
    `mlp_only`, `upstream_only`, `full_trained`) computing Hop-1 / Hop-2 / Hop-3 `M1+`
    `ΔAUROC`, `ΔSMD`, and MLP-vs-upstream synergy.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from rg.neuron_screen import (
    extract_target_activations,
    find_subsequence_final_position,
    screen_q1_root_neurons,
)
from rg.pilot_diagnostics import run_check_b_component_swap
from rg.probes import score_p1_probes, score_q1_probes
from rg.tokenizer_audit import _get_mlp_down_projections


@contextmanager
def mean_ablate_mlp_neurons(
    model: torch.nn.Module,
    layer_neuron_means: dict[tuple[int, int], float] | None,
) -> Iterator[None]:
    """Replace specified `(layer_idx, neuron_idx)` MLP post-activations with baseline means."""
    if not layer_neuron_means:
        yield
        return

    down_projs = _get_mlp_down_projections(model)
    num_layers = len(down_projs)
    by_layer: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (li, ni), val in layer_neuron_means.items():
        li_i, ni_i = int(li), int(ni)
        if not (0 <= li_i < num_layers):
            raise IndexError(f"Layer index {li_i} out of range [0, {num_layers})")
        by_layer[li_i].append((ni_i, float(val)))

    handles = []
    try:
        for li, items in by_layer.items():
            idx_list = [i for i, _ in items]
            val_list = [v for _, v in items]

            def _make_hook(n_ids: list[int], means: list[float]):
                def _pre_hook(
                    _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
                ) -> tuple[torch.Tensor, ...]:
                    act = inputs[0].clone()
                    m_t = torch.tensor(means, dtype=act.dtype, device=act.device)
                    act[..., n_ids] = m_t
                    return (act,) + inputs[1:]

                return _pre_hook

            handles.append(down_projs[li].register_forward_pre_hook(_make_hook(idx_list, val_list)))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def steer_mlp_neurons(
    model: torch.nn.Module,
    layer_neuron_deltas: dict[tuple[int, int], float] | None,
    *,
    alpha: float = 1.0,
    start_positions: Sequence[int] | None = None,
) -> Iterator[None]:
    """Add `alpha * delta` to specified `(layer_idx, neuron_idx)` MLP post-activations.

    If `start_positions` is given (one per batch row), applies steering from `start_positions[b]:`
    through the final prompt position; otherwise applies across all sequence positions.
    """
    if not layer_neuron_deltas or abs(float(alpha)) < 1e-12:
        yield
        return

    down_projs = _get_mlp_down_projections(model)
    num_layers = len(down_projs)
    by_layer: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (li, ni), dv in layer_neuron_deltas.items():
        li_i, ni_i = int(li), int(ni)
        if not (0 <= li_i < num_layers):
            raise IndexError(f"Layer index {li_i} out of range [0, {num_layers})")
        by_layer[li_i].append((ni_i, float(alpha) * float(dv)))

    handles = []
    try:
        for li, items in by_layer.items():
            idx_list = [i for i, _ in items]
            delta_list = [v for _, v in items]

            def _make_steer_hook(n_ids: list[int], deltas: list[float]):
                def _pre_hook(
                    _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
                ) -> tuple[torch.Tensor, ...]:
                    act = inputs[0].clone()  # [B, T, D]
                    d_t = torch.tensor(deltas, dtype=act.dtype, device=act.device)
                    if start_positions is not None and len(start_positions) == act.shape[0]:
                        for b_i, sp in enumerate(start_positions):
                            sp_c = max(0, min(int(sp), act.shape[1] - 1))
                            act[b_i, sp_c:, n_ids] = act[b_i, sp_c:, n_ids] + d_t
                    else:
                        act[..., n_ids] = act[..., n_ids] + d_t
                    return (act,) + inputs[1:]

                return _pre_hook

            handles.append(
                down_projs[li].register_forward_pre_hook(_make_steer_hook(idx_list, delta_list))
            )
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def _score_probes_with_hook_ctx(
    model: torch.nn.Module,
    tokenizer: Any,
    probes: Sequence[dict[str, Any]],
    *,
    probe_kind: str,
    hook_ctx_fn: Any,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Score `p1` or `q1` probes inside an arbitrary hook context manager."""
    with hook_ctx_fn():
        if probe_kind == "p1":
            return score_p1_probes(model, tokenizer, probes, batch_size=batch_size, device=device)
        if probe_kind == "q1":
            return score_q1_probes(model, tokenizer, probes, batch_size=batch_size, device=device)
        raise ValueError(f"Unknown probe_kind={probe_kind!r}")


@torch.no_grad()
def compute_matched_negative_means_by_chain(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_probes: dict[str, Any],
    chain_ids: Sequence[str],
    *,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Compute per-chain matched-negative mean MLP activation `[num_layers, d_mlp]`."""
    means_by_chain: dict[str, np.ndarray] = {}
    for cid in chain_ids:
        root_b = eval_probes["chains"][cid]["m1_selectivity"]["root"]
        neg_texts = [r["text"] for r in root_b["matched_negatives"]]
        neg_tids = [
            tokenizer.encode(f" {r['control_word']}", add_special_tokens=False)
            for r in root_b["matched_negatives"]
        ]
        neg_mlp, _ = extract_target_activations(
            model, tokenizer, neg_texts, neg_tids, batch_size=batch_size, device=device
        )
        means_by_chain[cid] = np.mean(neg_mlp.astype(np.float64), axis=0)
    return means_by_chain


@torch.no_grad()
def compute_root_steering_vectors_by_chain(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_probes: dict[str, Any],
    chain_ids: Sequence[str],
    *,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Compute per-chain root directional vector `mean(pos_root) - mean(neg_root)` `[L, D]`."""
    vecs: dict[str, np.ndarray] = {}
    for cid in chain_ids:
        root_b = eval_probes["chains"][cid]["m1_selectivity"]["root"]
        pos_texts = [r["text"] for r in root_b["positives"]]
        pos_tids = [root_b["token_ids"]] * len(pos_texts)
        neg_texts = [r["text"] for r in root_b["matched_negatives"]]
        neg_tids = [
            tokenizer.encode(f" {r['control_word']}", add_special_tokens=False)
            for r in root_b["matched_negatives"]
        ]
        pos_mlp, _ = extract_target_activations(
            model, tokenizer, pos_texts, pos_tids, batch_size=batch_size, device=device
        )
        neg_mlp, _ = extract_target_activations(
            model, tokenizer, neg_texts, neg_tids, batch_size=batch_size, device=device
        )
        vecs[cid] = np.mean(pos_mlp.astype(np.float64), axis=0) - np.mean(
            neg_mlp.astype(np.float64), axis=0
        )
    return vecs


def _extract_neuron_pairs(
    rn_dict: dict[str, Any], cid: str, k: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    entry = rn_dict["chains"][cid]
    ks = str(int(k))
    rn = [(int(n["layer"]), int(n["neuron_idx"])) for n in entry["top_k_neurons"][ks]]
    ct = [(int(n["layer"]), int(n["neuron_idx"])) for n in entry["random_control_neurons"][ks]]
    return rn, ct


def run_module_7a_mean_vs_zero_ablation(
    *,
    models_by_condition: dict[str, torch.nn.Module],
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    neuron_sets: dict[str, dict[str, Any]],
    k_values: Sequence[int] = (1, 5, 10, 20),
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Module 7A: Side-by-side matched-negative mean-ablation vs. zero-ablation across neuron sets."""
    chain_ids = [str(c["chain_id"]) for c in chains]
    fam_of = {str(c["chain_id"]): str(c["link_family"]) for c in chains}

    # Precompute baseline scores and matched-negative activation means once per condition
    neg_means_by_cond: dict[str, dict[str, np.ndarray]] = {}
    base_scores: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    for cond, model in models_by_condition.items():
        model.eval()
        model.to(torch.device(device))
        neg_means_by_cond[cond] = compute_matched_negative_means_by_chain(
            model, tokenizer, eval_probes, chain_ids, batch_size=batch_size, device=device
        )
        base_scores[cond] = {}
        for cid in chain_ids:
            ceval = eval_probes["chains"][cid]
            p1 = score_p1_probes(
                model, tokenizer, ceval["p1_property_probes"], batch_size=batch_size, device=device
            )
            q1 = score_q1_probes(
                model, tokenizer, ceval["q1_synthetic_fact_probes"], batch_size=batch_size, device=device
            )
            base_scores[cond][cid] = {
                "p1": {r: float(v["mean_delta_log_p"]) for r, v in p1["by_role"].items()},
                "q1": {r: float(v["mean_delta_log_p"]) for r, v in q1["by_role"].items()},
            }

    results_by_set: dict[str, Any] = {}
    for set_name, rn_dict in neuron_sets.items():
        per_cond: dict[str, Any] = {}
        for cond, model in models_by_condition.items():
            model.eval()
            model.to(torch.device(device))
            per_chain: dict[str, Any] = {}
            for cid in chain_ids:
                ceval = eval_probes["chains"][cid]
                ep_p1_probes = [p for p in ceval["p1_property_probes"] if p["target_role"] in ("root", "endpoint")]
                ep_q1_probes = [p for p in ceval["q1_synthetic_fact_probes"] if p["target_role"] in ("root", "endpoint")]
                neg_m = neg_means_by_cond[cond][cid]

                by_k: dict[str, Any] = {}
                for k in k_values:
                    ks = str(int(k))
                    rn_pairs, ct_pairs = _extract_neuron_pairs(rn_dict, cid, k)
                    rn_means = {pair: float(neg_m[pair[0], pair[1]]) for pair in rn_pairs}
                    ct_means = {pair: float(neg_m[pair[0], pair[1]]) for pair in ct_pairs}

                    # Zero ablation
                    z_rn_p1 = score_p1_probes(model, tokenizer, ep_p1_probes, batch_size=batch_size, device=device, ablate_neurons=rn_pairs)
                    z_rn_q1 = score_q1_probes(model, tokenizer, ep_q1_probes, batch_size=batch_size, device=device, ablate_neurons=rn_pairs)
                    z_ct_p1 = score_p1_probes(model, tokenizer, ep_p1_probes, batch_size=batch_size, device=device, ablate_neurons=ct_pairs)
                    z_ct_q1 = score_q1_probes(model, tokenizer, ep_q1_probes, batch_size=batch_size, device=device, ablate_neurons=ct_pairs)

                    # Mean ablation
                    m_rn_p1 = _score_probes_with_hook_ctx(
                        model, tokenizer, ep_p1_probes, probe_kind="p1",
                        hook_ctx_fn=lambda rm=rn_means: mean_ablate_mlp_neurons(model, rm),
                        batch_size=batch_size, device=device,
                    )
                    m_rn_q1 = _score_probes_with_hook_ctx(
                        model, tokenizer, ep_q1_probes, probe_kind="q1",
                        hook_ctx_fn=lambda rm=rn_means: mean_ablate_mlp_neurons(model, rm),
                        batch_size=batch_size, device=device,
                    )
                    m_ct_p1 = _score_probes_with_hook_ctx(
                        model, tokenizer, ep_p1_probes, probe_kind="p1",
                        hook_ctx_fn=lambda cm=ct_means: mean_ablate_mlp_neurons(model, cm),
                        batch_size=batch_size, device=device,
                    )
                    m_ct_q1 = _score_probes_with_hook_ctx(
                        model, tokenizer, ep_q1_probes, probe_kind="q1",
                        hook_ctx_fn=lambda cm=ct_means: mean_ablate_mlp_neurons(model, cm),
                        batch_size=batch_size, device=device,
                    )

                    def _pack(probe_k: str, z_r: dict, z_c: dict, m_r: dict, m_c: dict) -> dict[str, Any]:
                        out_r: dict[str, Any] = {}
                        for role in ("root", "endpoint"):
                            if role not in base_scores[cond][cid][probe_k]:
                                continue
                            b = base_scores[cond][cid][probe_k][role]
                            zr = float(z_r["by_role"][role]["mean_delta_log_p"])
                            zc = float(z_c["by_role"][role]["mean_delta_log_p"])
                            mr = float(m_r["by_role"][role]["mean_delta_log_p"])
                            mc = float(m_c["by_role"][role]["mean_delta_log_p"])
                            out_r[role] = {
                                "unablated": round(b, 6),
                                "zero_root_delta": round(zr - b, 6),
                                "zero_ctrl_delta": round(zc - b, 6),
                                "zero_net": round((zr - b) - (zc - b), 6),
                                "mean_root_delta": round(mr - b, 6),
                                "mean_ctrl_delta": round(mc - b, 6),
                                "mean_net": round((mr - b) - (mc - b), 6),
                                "zero_root_val": round(zr, 6),
                                "zero_ctrl_val": round(zc, 6),
                                "mean_root_val": round(mr, 6),
                                "mean_ctrl_val": round(mc, 6),
                            }
                        return out_r

                    by_k[ks] = {
                        "q1": _pack("q1", z_rn_q1, z_ct_q1, m_rn_q1, m_ct_q1),
                        "p1": _pack("p1", z_rn_p1, z_ct_p1, m_rn_p1, m_ct_p1),
                    }
                per_chain[cid] = {"link_family": fam_of[cid], "by_k": by_k}
            per_cond[cond] = per_chain

        # Aggregate by family + FC-MK causal lift change if both conditions exist
        summary: dict[str, Any] = {}
        for fam in ("taxonomic", "spelling", "context", "all"):
            cids = chain_ids if fam == "all" else [c for c in chain_ids if fam_of[c] == fam]
            if not cids:
                continue
            summary[fam] = {}
            for k in k_values:
                ks = str(int(k))
                summary[fam][ks] = {}
                for pk in ("q1", "p1"):
                    entry_s: dict[str, Any] = {}
                    for cond in models_by_condition:
                        rows = [per_cond[cond][c]["by_k"][ks][pk]["endpoint"] for c in cids]
                        entry_s[cond] = {
                            fld: round(float(np.mean([r[fld] for r in rows])), 6)
                            for fld in (
                                "unablated",
                                "zero_root_delta",
                                "zero_ctrl_delta",
                                "zero_net",
                                "mean_root_delta",
                                "mean_ctrl_delta",
                                "mean_net",
                            )
                        }
                    if "full_chain" in models_by_condition and "masked" in models_by_condition:
                        fc_rows = [per_cond["full_chain"][c]["by_k"][ks][pk]["endpoint"] for c in cids]
                        mk_rows = [per_cond["masked"][c]["by_k"][ks][pk]["endpoint"] for c in cids]
                        unab_lift = float(np.mean([f["unablated"] - m["unablated"] for f, m in zip(fc_rows, mk_rows)]))
                        zr_lift = float(np.mean([f["zero_root_val"] - m["zero_root_val"] for f, m in zip(fc_rows, mk_rows)]))
                        zc_lift = float(np.mean([f["zero_ctrl_val"] - m["zero_ctrl_val"] for f, m in zip(fc_rows, mk_rows)]))
                        mr_lift = float(np.mean([f["mean_root_val"] - m["mean_root_val"] for f, m in zip(fc_rows, mk_rows)]))
                        mc_lift = float(np.mean([f["mean_ctrl_val"] - m["mean_ctrl_val"] for f, m in zip(fc_rows, mk_rows)]))
                        entry_s["fc_minus_mk"] = {
                            "unablated_lift": round(unab_lift, 6),
                            "zero_root_dlift": round(zr_lift - unab_lift, 6),
                            "zero_ctrl_dlift": round(zc_lift - unab_lift, 6),
                            "zero_net_dlift": round((zr_lift - unab_lift) - (zc_lift - unab_lift), 6),
                            "mean_root_dlift": round(mr_lift - unab_lift, 6),
                            "mean_ctrl_dlift": round(mc_lift - unab_lift, 6),
                            "mean_net_dlift": round((mr_lift - unab_lift) - (mc_lift - unab_lift), 6),
                        }
                    summary[fam][ks][pk] = entry_s

        results_by_set[set_name] = {"per_condition": per_cond, "summary_endpoint": summary}

    return {"k_values": [int(k) for k in k_values], "by_neuron_set": results_by_set}


@torch.no_grad()
def _score_patched_probes(
    *,
    donor_model: torch.nn.Module,
    recipient_model: torch.nn.Module,
    tokenizer: Any,
    probes: Sequence[dict[str, Any]],
    probe_kind: str,
    layer_neuron_pairs: Sequence[tuple[int, int]],
    batch_size: int = 32,
    device: str = "cpu",
) -> float:
    """Patch donor MLP activations on `layer_neuron_pairs` into recipient during `probes` forward pass."""
    if not probes:
        return 0.0

    donor_model.eval()
    recipient_model.eval()
    target_device = torch.device(device)

    donor_projs = _get_mlp_down_projections(donor_model)
    recip_projs = _get_mlp_down_projections(recipient_model)
    by_layer: dict[int, list[int]] = defaultdict(list)
    for li, ni in layer_neuron_pairs:
        by_layer[int(li)].append(int(ni))
    by_layer = {li: sorted(set(v)) for li, v in by_layer.items()}

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    prompts = [str(p["prompt"]) for p in probes]
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]

    deltas: list[float] = []
    for start in range(0, len(probes), batch_size):
        b_probes = probes[start : start + batch_size]
        b_enc = encoded[start : start + batch_size]
        max_len = max(len(s) for s in b_enc)

        input_ids = torch.full((len(b_enc), max_len), int(pad_id), dtype=torch.long, device=target_device)
        attention_mask = torch.zeros((len(b_enc), max_len), dtype=torch.long, device=target_device)
        last_pos: list[int] = []
        for i, seq in enumerate(b_enc):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=target_device)
            attention_mask[i, : len(seq)] = 1
            last_pos.append(len(seq) - 1)

        # 1. Capture donor activations ONLY for target (layer, neurons)
        captured: dict[int, torch.Tensor] = {}
        d_handles = []
        try:
            for li, n_ids in by_layer.items():
                def _make_cap(layer_i: int, ids_l: list[int]):
                    def _pre(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                        captured[layer_i] = inp[0][..., ids_l].detach().clone()
                    return _pre
                d_handles.append(donor_projs[li].register_forward_pre_hook(_make_cap(li, n_ids)))
            donor_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in d_handles:
                h.remove()

        # 2. Patch captured donor activations into recipient forward pass
        r_handles = []
        try:
            for li, n_ids in by_layer.items():
                def _make_patch(layer_i: int, ids_l: list[int]):
                    def _pre(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
                        act = inp[0].clone()
                        act[..., ids_l] = captured[layer_i].to(device=act.device, dtype=act.dtype)
                        return (act,) + inp[1:]
                    return _pre
                r_handles.append(recip_projs[li].register_forward_pre_hook(_make_patch(li, n_ids)))
            logits = recipient_model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits.float()
        finally:
            for h in r_handles:
                h.remove()

        for i, (probe, lp_pos) in enumerate(zip(b_probes, last_pos)):
            lprobs = F.log_softmax(logits[i, lp_pos, :], dim=-1)
            tgt = float(lprobs[int(probe["target_property_token_id"])].item())
            if probe_kind == "p1":
                d1 = float(lprobs[int(probe["sibling_distractor_token_id"])].item())
                d2 = float(lprobs[int(probe["unrelated_distractor_token_id"])].item())
                deltas.append(tgt - 0.5 * (d1 + d2))
            else:
                dists = [float(lprobs[int(tid)].item()) for tid in probe["distractor_token_ids"]]
                deltas.append(tgt - float(np.mean(dists)))

    return float(np.mean(deltas)) if deltas else 0.0


def run_module_7b_patching_and_steering(
    *,
    donor_model: torch.nn.Module,
    recipient_model: torch.nn.Module,
    recipient_label: str,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    neuron_sets: dict[str, dict[str, Any]],
    k_values: Sequence[int] = (5, 10, 20),
    steering_alphas: Sequence[float] = (0.5, 1.0, 2.0),
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Module 7B: Cross-condition activation patching (`donor -> recipient`) & directional steering."""
    chain_ids = [str(c["chain_id"]) for c in chains]
    fam_of = {str(c["chain_id"]): str(c["link_family"]) for c in chains}

    donor_model.eval()
    recipient_model.eval()
    donor_model.to(torch.device(device))
    recipient_model.to(torch.device(device))

    # Baseline endpoint scores on donor & recipient + root steering vectors from donor
    donor_base: dict[str, dict[str, float]] = {}
    recip_base: dict[str, dict[str, float]] = {}
    for cid in chain_ids:
        ceval = eval_probes["chains"][cid]
        ep_p1 = [p for p in ceval["p1_property_probes"] if p["target_role"] == "endpoint"]
        ep_q1 = [p for p in ceval["q1_synthetic_fact_probes"] if p["target_role"] == "endpoint"]
        donor_base[cid] = {
            "p1": float(score_p1_probes(donor_model, tokenizer, ep_p1, batch_size=batch_size, device=device)["by_role"]["endpoint"]["mean_delta_log_p"]),
            "q1": float(score_q1_probes(donor_model, tokenizer, ep_q1, batch_size=batch_size, device=device)["by_role"]["endpoint"]["mean_delta_log_p"]),
        }
        recip_base[cid] = {
            "p1": float(score_p1_probes(recipient_model, tokenizer, ep_p1, batch_size=batch_size, device=device)["by_role"]["endpoint"]["mean_delta_log_p"]),
            "q1": float(score_q1_probes(recipient_model, tokenizer, ep_q1, batch_size=batch_size, device=device)["by_role"]["endpoint"]["mean_delta_log_p"]),
        }

    steering_vecs = compute_root_steering_vectors_by_chain(
        donor_model, tokenizer, eval_probes, chain_ids, batch_size=batch_size, device=device
    )

    patching_results: dict[str, Any] = {}
    steering_results: dict[str, Any] = {}

    for set_name, rn_dict in neuron_sets.items():
        patch_per_chain: dict[str, Any] = {}
        steer_per_chain: dict[str, Any] = {}

        for cid in chain_ids:
            ceval = eval_probes["chains"][cid]
            ep_p1 = [p for p in ceval["p1_property_probes"] if p["target_role"] == "endpoint"]
            ep_q1 = [p for p in ceval["q1_synthetic_fact_probes"] if p["target_role"] == "endpoint"]
            svec = steering_vecs[cid]

            p_by_k: dict[str, Any] = {}
            s_by_k: dict[str, Any] = {}
            for k in k_values:
                ks = str(int(k))
                rn_pairs, ct_pairs = _extract_neuron_pairs(rn_dict, cid, k)

                # 1. Activation Patching (donor -> recipient)
                p_by_k[ks] = {}
                for pk, plist in (("q1", ep_q1), ("p1", ep_p1)):
                    d_val = donor_base[cid][pk]
                    r_val = recip_base[cid][pk]
                    pr_val = _score_patched_probes(
                        donor_model=donor_model,
                        recipient_model=recipient_model,
                        tokenizer=tokenizer,
                        probes=plist,
                        probe_kind=pk,
                        layer_neuron_pairs=rn_pairs,
                        batch_size=batch_size,
                        device=device,
                    )
                    pc_val = _score_patched_probes(
                        donor_model=donor_model,
                        recipient_model=recipient_model,
                        tokenizer=tokenizer,
                        probes=plist,
                        probe_kind=pk,
                        layer_neuron_pairs=ct_pairs,
                        batch_size=batch_size,
                        device=device,
                    )
                    p_by_k[ks][pk] = {
                        "donor_base": round(d_val, 6),
                        "recipient_base": round(r_val, 6),
                        "gap_donor_minus_recip": round(d_val - r_val, 6),
                        "root_patched": round(pr_val, 6),
                        "ctrl_patched": round(pc_val, 6),
                        "root_patch_lift": round(pr_val - r_val, 6),
                        "ctrl_patch_lift": round(pc_val - r_val, 6),
                        "net_patch_lift": round((pr_val - r_val) - (pc_val - r_val), 6),
                    }

                # 2. Directional Steering on recipient (alpha in steering_alphas)
                rn_deltas = {pair: float(svec[pair[0], pair[1]]) for pair in rn_pairs}
                # Match L2 norm of control steering vector to root steering vector
                rn_vals = np.array([rn_deltas[p] for p in rn_pairs], dtype=np.float64)
                ct_deltas = {pair: float(rn_vals[idx]) for idx, pair in enumerate(ct_pairs)}

                s_by_k[ks] = {}
                for alpha in steering_alphas:
                    a_key = str(alpha)
                    s_by_k[ks][a_key] = {}
                    for pk, plist in (("q1", ep_q1), ("p1", ep_p1)):
                        r_val = recip_base[cid][pk]
                        sr = float(
                            _score_probes_with_hook_ctx(
                                recipient_model,
                                tokenizer,
                                plist,
                                probe_kind=pk,
                                hook_ctx_fn=lambda d=rn_deltas, a=alpha: steer_mlp_neurons(
                                    recipient_model, d, alpha=a
                                ),
                                batch_size=batch_size,
                                device=device,
                            )["by_role"]["endpoint"]["mean_delta_log_p"]
                        )
                        sc = float(
                            _score_probes_with_hook_ctx(
                                recipient_model,
                                tokenizer,
                                plist,
                                probe_kind=pk,
                                hook_ctx_fn=lambda d=ct_deltas, a=alpha: steer_mlp_neurons(
                                    recipient_model, d, alpha=a
                                ),
                                batch_size=batch_size,
                                device=device,
                            )["by_role"]["endpoint"]["mean_delta_log_p"]
                        )
                        s_by_k[ks][a_key][pk] = {
                            "recipient_base": round(r_val, 6),
                            "root_steered": round(sr, 6),
                            "ctrl_steered": round(sc, 6),
                            "root_steer_lift": round(sr - r_val, 6),
                            "ctrl_steer_lift": round(sc - r_val, 6),
                            "net_steer_lift": round((sr - r_val) - (sc - r_val), 6),
                        }

            patch_per_chain[cid] = {"link_family": fam_of[cid], "by_k": p_by_k}
            steer_per_chain[cid] = {"link_family": fam_of[cid], "by_k": s_by_k}

        # Aggregate patching & steering by family
        p_sum: dict[str, Any] = {}
        s_sum: dict[str, Any] = {}
        for fam in ("taxonomic", "spelling", "context", "all"):
            cids = chain_ids if fam == "all" else [c for c in chain_ids if fam_of[c] == fam]
            if not cids:
                continue
            p_sum[fam] = {}
            s_sum[fam] = {}
            for k in k_values:
                ks = str(int(k))
                p_sum[fam][ks] = {}
                for pk in ("q1", "p1"):
                    rows = [patch_per_chain[c]["by_k"][ks][pk] for c in cids]
                    gap = float(np.mean([r["gap_donor_minus_recip"] for r in rows]))
                    rl = float(np.mean([r["root_patch_lift"] for r in rows]))
                    cl = float(np.mean([r["ctrl_patch_lift"] for r in rows]))
                    p_sum[fam][ks][pk] = {
                        "mean_gap": round(gap, 6),
                        "mean_root_patch_lift": round(rl, 6),
                        "mean_ctrl_patch_lift": round(cl, 6),
                        "mean_net_patch_lift": round(rl - cl, 6),
                        "restoration_frac": round(rl / gap, 4) if abs(gap) > 1e-4 else None,
                    }
                s_sum[fam][ks] = {}
                for alpha in steering_alphas:
                    a_key = str(alpha)
                    s_sum[fam][ks][a_key] = {}
                    for pk in ("q1", "p1"):
                        rows = [steer_per_chain[c]["by_k"][ks][a_key][pk] for c in cids]
                        s_sum[fam][ks][a_key][pk] = {
                            "mean_root_steer_lift": round(float(np.mean([r["root_steer_lift"] for r in rows])), 6),
                            "mean_ctrl_steer_lift": round(float(np.mean([r["ctrl_steer_lift"] for r in rows])), 6),
                            "mean_net_steer_lift": round(float(np.mean([r["net_steer_lift"] for r in rows])), 6),
                        }

        patching_results[set_name] = {"per_chain": patch_per_chain, "summary": p_sum}
        steering_results[set_name] = {"per_chain": steer_per_chain, "summary": s_sum}

    return {
        "recipient_label": recipient_label,
        "k_values": [int(k) for k in k_values],
        "steering_alphas": [float(a) for a in steering_alphas],
        "activation_patching": patching_results,
        "directional_steering": steering_results,
    }


def run_module_7c_component_swaps_18chains(
    *,
    base_model: torch.nn.Module,
    trained_model: torch.nn.Module,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    root_neurons: dict[str, Any],
    bg_texts: Sequence[str],
    bg_target_ids: Sequence[Sequence[int]],
    k_values: Sequence[int] = (1, 5, 10),
    n_resamples: int = 500,
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Module 7C: Full 18-chain 5-way `S1` component weight swaps (`base`, `embed`, `mlp`, `upstream`, `full`)."""
    modes = ("base_only", "embed_only", "mlp_only", "upstream_only", "full_trained")
    raw = run_check_b_component_swap(
        base_model=base_model,
        trained_model=trained_model,
        tokenizer=tokenizer,
        chains=chains,
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        bg_texts=bg_texts,
        bg_target_ids=bg_target_ids,
        k_values=k_values,
        modes=modes,
        n_resamples=n_resamples,
        batch_size=batch_size,
        device=device,
        seed=seed,
    )

    # Summarize deltas vs base_only by family and hop across all 5 swap modes
    fam_of = {str(c["chain_id"]): str(c["link_family"]) for c in chains}
    chain_ids = [str(c["chain_id"]) for c in chains]
    summary_by_family: dict[str, Any] = {}

    for fam in ("taxonomic", "spelling", "context", "all"):
        cids = chain_ids if fam == "all" else [c for c in chain_ids if fam_of[c] == fam]
        if not cids:
            continue
        summary_by_family[fam] = {}
        for k in k_values:
            ks = str(int(k))
            summary_by_family[fam][ks] = {}
            for hop in ("w1", "wk", "endpoint"):
                b_auc = [raw["by_mode"]["base_only"]["root_neurons"][c][ks][hop]["auroc"] for c in cids]
                b_smd = [raw["by_mode"]["base_only"]["root_neurons"][c][ks][hop]["smd"] for c in cids]
                hop_entry: dict[str, Any] = {
                    "base_auroc": round(float(np.mean(b_auc)), 4),
                    "base_smd": round(float(np.mean(b_smd)), 4),
                }
                for m in ("embed_only", "mlp_only", "upstream_only", "full_trained"):
                    m_auc = [raw["by_mode"][m]["root_neurons"][c][ks][hop]["auroc"] for c in cids]
                    m_smd = [raw["by_mode"][m]["root_neurons"][c][ks][hop]["smd"] for c in cids]
                    hop_entry[f"delta_auroc_{m}"] = round(float(np.mean(np.array(m_auc) - np.array(b_auc))), 4)
                    hop_entry[f"delta_smd_{m}"] = round(float(np.mean(np.array(m_smd) - np.array(b_smd))), 4)
                hop_entry["synergy_auroc"] = round(
                    hop_entry["delta_auroc_full_trained"]
                    - (hop_entry["delta_auroc_mlp_only"] + hop_entry["delta_auroc_upstream_only"]),
                    4,
                )
                summary_by_family[fam][ks][hop] = hop_entry

    return {
        "modes": list(modes),
        "k_values": [int(k) for k in k_values],
        "summary_by_family": summary_by_family,
        "decomposition": raw["decomposition"],
    }


def screen_all_level7_neuron_sets(
    *,
    full_chain_model: torch.nn.Module,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    p1_root_neurons: dict[str, Any],
    exclude_early_layers: Sequence[int],
    k_values: Sequence[int] = (1, 5, 10, 20),
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Build the 3 canonical Level 7 neuron sets (`p1_pretrain`, `q1_combined`, `q1_pure_attr`)."""
    q1_cfg = {
        "seed": int(seed),
        "screening": {
            "k_values": [int(k) for k in k_values],
            "exclude_early_layers": [int(l) for l in exclude_early_layers],
            "min_auroc_screen": 0.65,
            "batch_size": int(batch_size),
        },
    }
    q1_res = screen_q1_root_neurons(
        model=full_chain_model,
        tokenizer=tokenizer,
        chains=chains,
        eval_probes=eval_probes,
        config=q1_cfg,
        p1_root_neurons=p1_root_neurons,
        device=device,
    )
    q1_pure: dict[str, Any] = {
        "seed": q1_res["seed"],
        "k_values": q1_res["k_values"],
        "chains": {
            cid: {
                "chain_id": entry["chain_id"],
                "link_family": entry["link_family"],
                "root": entry["root"],
                "top_k_neurons": entry["pure_attr_top_k_neurons"],
                "random_control_neurons": entry["pure_attr_random_controls"],
            }
            for cid, entry in q1_res["chains"].items()
        },
    }
    return {
        "p1_pretrain": p1_root_neurons,
        "q1_combined": q1_res,
        "q1_pure_attr": q1_pure,
    }


@contextmanager
def joint_resample_ablate_mlp_neurons(
    model: torch.nn.Module,
    layer_neuron_values: dict[tuple[int, int], float] | None,
) -> Iterator[None]:
    """Replace specified `(layer_idx, neuron_idx)` activations jointly with values sampled
    from a single paired matched-negative forward pass (preserving cross-neuron covariance).
    """
    with mean_ablate_mlp_neurons(model, layer_neuron_values):
        yield


@contextmanager
def project_out_residual_direction(
    model: torch.nn.Module,
    layer_idx: int,
    unit_direction: np.ndarray,
) -> Iterator[None]:
    """Project out a unit residual-stream direction `v` (`h <- h - (h·v) v`) at `layer_idx` output."""
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        layers = list(model.gpt_neox.layers)
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = list(model.model.layers)
    else:
        raise ValueError(f"Unsupported architecture {type(model).__name__} for residual projection.")

    v_np = np.asarray(unit_direction, dtype=np.float32)
    norm = float(np.linalg.norm(v_np))
    if norm < 1e-12:
        yield
        return
    v_np = v_np / norm

    def _post_hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, tuple):
            h = output[0]
            v_t = torch.tensor(v_np, dtype=h.dtype, device=h.device)
            proj = torch.einsum("...d,d->...", h, v_t).unsqueeze(-1) * v_t
            return (h - proj,) + output[1:]
        h = output
        v_t = torch.tensor(v_np, dtype=h.dtype, device=h.device)
        proj = torch.einsum("...d,d->...", h, v_t).unsqueeze(-1) * v_t
        return h - proj

    handle = layers[int(layer_idx)].register_forward_hook(_post_hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def _score_probes_joint_resample(
    model: torch.nn.Module,
    tokenizer: Any,
    probes: Sequence[dict[str, Any]],
    *,
    probe_kind: str,
    pairs: Sequence[tuple[int, int]],
    neg_mlp_samples: np.ndarray,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Score probes by drawing a paired matched-negative sample `j` per probe and replacing
    all `pairs` jointly with `neg_mlp_samples[j, layer, neuron]` (preserving cross-neuron
    covariance across layers and neurons).
    """
    n_neg = int(neg_mlp_samples.shape[0])
    if n_neg <= 0 or not pairs:
        if probe_kind == "p1":
            return score_p1_probes(model, tokenizer, probes, batch_size=batch_size, device=device)
        return score_q1_probes(model, tokenizer, probes, batch_size=batch_size, device=device)

    by_role: dict[str, list[float]] = defaultdict(list)
    for idx, probe in enumerate(probes):
        j = idx % n_neg
        vals = {(li, ni): float(neg_mlp_samples[j, li, ni]) for li, ni in pairs}
        with joint_resample_ablate_mlp_neurons(model, vals):
            if probe_kind == "p1":
                res = score_p1_probes(model, tokenizer, [probe], batch_size=1, device=device)
            else:
                res = score_q1_probes(model, tokenizer, [probe], batch_size=1, device=device)
        role = str(probe.get("target_role", "unknown"))
        if role in res.get("by_role", {}):
            by_role[role].append(float(res["by_role"][role]["mean_delta_log_p"]))
    return {
        "by_role": {
            role: {
                "mean_delta_log_p": float(np.mean(vals)) if vals else 0.0,
                "n_probes": len(vals),
            }
            for role, vals in by_role.items()
        }
    }


@torch.no_grad()
def _compute_general_text_kl(
    model: torch.nn.Module,
    token_seqs: Sequence[torch.Tensor],
    base_log_probs_list: Sequence[torch.Tensor],
    *,
    hook_ctx_fn: Any,
    device: str = "cpu",
) -> float:
    """Compute mean token-level KL(P_base || P_ablated) across held-out general-text sequences."""
    dev = torch.device(device)
    total_kl = 0.0
    total_tok = 0
    with hook_ctx_fn():
        for seq_t, base_lp in zip(token_seqs, base_log_probs_list):
            inp = seq_t.unsqueeze(0).to(dev)
            logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
            abl_lp = F.log_softmax(logits, dim=-1)
            p_base = base_lp.to(dev).exp()
            kl = (p_base * (base_lp.to(dev) - abl_lp)).sum(dim=-1)  # [1, T-1]
            total_kl += float(kl.sum().item())
            total_tok += int(kl.numel())
    return total_kl / max(total_tok, 1)


@torch.no_grad()
def run_resample_ablation_and_kl_check(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    q1_pure_attr_neurons: dict[str, Any],
    general_texts: Sequence[str],
    k: int = 10,
    max_general_seqs: int = 50,
    max_seq_len: int = 128,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Job 1 (Point 13A): Joint matched-negative resample ablation (`k=10`) + general-text KL check.

    Compares `zero`, `mean`, and `joint_resample` ablation on `k=10` `q1_pure_attr` root neurons
    vs. layer/norm-matched random controls on `endpoint` `Q1` & `P1`, and measures next-token
    `KL(P_unablated || P_ablated)` on `max_general_seqs` held-out Pile/FineWeb-Edu passages.
    """
    from rg.probes import zero_ablate_mlp_neurons

    model.eval()
    dev = torch.device(device)
    model.to(dev)
    chain_ids = [str(c["chain_id"]) for c in chains]
    fam_of = {str(c["chain_id"]): str(c["link_family"]) for c in chains}

    # Prepare held-out general-text sequences & cache unablated next-token log-probs once
    token_seqs: list[torch.Tensor] = []
    for txt in general_texts:
        if len(token_seqs) >= int(max_general_seqs):
            break
        ids = tokenizer.encode(str(txt), add_special_tokens=False)
        if len(ids) >= 12:
            token_seqs.append(torch.tensor(ids[: int(max_seq_len)], dtype=torch.long))
    base_log_probs_list: list[torch.Tensor] = []
    for seq_t in token_seqs:
        inp = seq_t.unsqueeze(0).to(dev)
        logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
        base_log_probs_list.append(F.log_softmax(logits, dim=-1).cpu())

    per_chain: dict[str, Any] = {}
    for cid in chain_ids:
        ceval = eval_probes["chains"][cid]
        rn_pairs, ct_pairs = _extract_neuron_pairs(q1_pure_attr_neurons, cid, k)

        # Extract per-sentence matched-negative MLP activations `[N_neg, L, D]`
        root_b = ceval["m1_selectivity"]["root"]
        neg_texts = [r["text"] for r in root_b["matched_negatives"]]
        neg_tids = [
            tokenizer.encode(f" {r['control_word']}", add_special_tokens=False)
            for r in root_b["matched_negatives"]
        ]
        neg_mlp, _ = extract_target_activations(
            model, tokenizer, neg_texts, neg_tids, batch_size=batch_size, device=device
        )
        neg_means = np.mean(neg_mlp.astype(np.float64), axis=0)

        # Baseline endpoint Q1 & P1
        p1_base = score_p1_probes(model, tokenizer, ceval["p1_property_probes"], batch_size=batch_size, device=device)
        q1_base = score_q1_probes(model, tokenizer, ceval["q1_synthetic_fact_probes"], batch_size=batch_size, device=device)
        base_q1_ep = float(q1_base["by_role"]["endpoint"]["mean_delta_log_p"])
        base_p1_ep = float(p1_base["by_role"]["endpoint"]["mean_delta_log_p"])

        # Filter probes to endpoint only for fast exact per-probe joint resampling
        ep_q1_probes = [p for p in ceval["q1_synthetic_fact_probes"] if p.get("target_role") == "endpoint"]
        ep_p1_probes = [p for p in ceval["p1_property_probes"] if p.get("target_role") == "endpoint"]

        def _eval_method(pairs: Sequence[tuple[int, int]], method: str) -> dict[str, float]:
            if method == "zero":
                ctx = lambda: zero_ablate_mlp_neurons(model, pairs)
                q1_r = _score_probes_with_hook_ctx(model, tokenizer, ep_q1_probes, probe_kind="q1", hook_ctx_fn=ctx, batch_size=batch_size, device=device)
                p1_r = _score_probes_with_hook_ctx(model, tokenizer, ep_p1_probes, probe_kind="p1", hook_ctx_fn=ctx, batch_size=batch_size, device=device)
                kl_val = _compute_general_text_kl(model, token_seqs, base_log_probs_list, hook_ctx_fn=ctx, device=device)
            elif method == "mean":
                vals = {(li, ni): float(neg_means[li, ni]) for li, ni in pairs}
                ctx = lambda: mean_ablate_mlp_neurons(model, vals)
                q1_r = _score_probes_with_hook_ctx(model, tokenizer, ep_q1_probes, probe_kind="q1", hook_ctx_fn=ctx, batch_size=batch_size, device=device)
                p1_r = _score_probes_with_hook_ctx(model, tokenizer, ep_p1_probes, probe_kind="p1", hook_ctx_fn=ctx, batch_size=batch_size, device=device)
                kl_val = _compute_general_text_kl(model, token_seqs, base_log_probs_list, hook_ctx_fn=ctx, device=device)
            elif method == "joint_resample":
                q1_r = _score_probes_joint_resample(
                    model, tokenizer, ep_q1_probes, probe_kind="q1", pairs=pairs, neg_mlp_samples=neg_mlp, batch_size=batch_size, device=device
                )
                p1_r = _score_probes_joint_resample(
                    model, tokenizer, ep_p1_probes, probe_kind="p1", pairs=pairs, neg_mlp_samples=neg_mlp, batch_size=batch_size, device=device
                )
                # For general-text KL under joint resample, sample a paired negative vector per sequence
                kl_vals: list[float] = []
                n_neg = int(neg_mlp.shape[0])
                for s_idx, (seq_t, blp) in enumerate(zip(token_seqs, base_log_probs_list)):
                    j = s_idx % max(n_neg, 1)
                    vals_j = {(li, ni): float(neg_mlp[j, li, ni]) for li, ni in pairs}
                    kl_j = _compute_general_text_kl(
                        model, [seq_t], [blp], hook_ctx_fn=lambda v=vals_j: joint_resample_ablate_mlp_neurons(model, v), device=device
                    )
                    kl_vals.append(kl_j)
                kl_val = float(np.mean(kl_vals)) if kl_vals else 0.0
            else:
                raise ValueError(f"Unknown ablation method={method!r}")

            return {
                "delta_q1_ep": float(q1_r["by_role"]["endpoint"]["mean_delta_log_p"]) - base_q1_ep,
                "delta_p1_ep": float(p1_r["by_role"]["endpoint"]["mean_delta_log_p"]) - base_p1_ep,
                "general_text_kl": float(kl_val),
            }

        c_methods: dict[str, Any] = {}
        for meth in ("zero", "mean", "joint_resample"):
            r_res = _eval_method(rn_pairs, meth)
            c_res = _eval_method(ct_pairs, meth)
            c_methods[meth] = {
                "root": r_res,
                "ctrl": c_res,
                "net_delta_q1_ep": float(r_res["delta_q1_ep"] - c_res["delta_q1_ep"]),
                "net_delta_p1_ep": float(r_res["delta_p1_ep"] - c_res["delta_p1_ep"]),
            }

        per_chain[cid] = {
            "link_family": fam_of[cid],
            "base_q1_ep": base_q1_ep,
            "base_p1_ep": base_p1_ep,
            "methods": c_methods,
        }

    # Aggregate by link family & overall active (`taxonomic` + `spelling`)
    summary_by_family: dict[str, Any] = {}
    groups = {
        "taxonomic": [c for c in chain_ids if fam_of[c] == "taxonomic"],
        "spelling": [c for c in chain_ids if fam_of[c] == "spelling"],
        "context": [c for c in chain_ids if fam_of[c] == "context"],
        "active": [c for c in chain_ids if fam_of[c] in ("taxonomic", "spelling")],
        "all": list(chain_ids),
    }
    for gname, g_cids in groups.items():
        if not g_cids:
            continue
        summary_by_family[gname] = {}
        for meth in ("zero", "mean", "joint_resample"):
            summary_by_family[gname][meth] = {
                "n": len(g_cids),
                "mean_root_dq1": float(np.mean([per_chain[c]["methods"][meth]["root"]["delta_q1_ep"] for c in g_cids])),
                "mean_ctrl_dq1": float(np.mean([per_chain[c]["methods"][meth]["ctrl"]["delta_q1_ep"] for c in g_cids])),
                "mean_net_dq1": float(np.mean([per_chain[c]["methods"][meth]["net_delta_q1_ep"] for c in g_cids])),
                "mean_net_dp1": float(np.mean([per_chain[c]["methods"][meth]["net_delta_p1_ep"] for c in g_cids])),
                "mean_root_kl": float(np.mean([per_chain[c]["methods"][meth]["root"]["general_text_kl"] for c in g_cids])),
                "mean_ctrl_kl": float(np.mean([per_chain[c]["methods"][meth]["ctrl"]["general_text_kl"] for c in g_cids])),
            }

    return {
        "k": int(k),
        "num_general_seqs": len(token_seqs),
        "summary_by_family": summary_by_family,
        "per_chain": per_chain,
    }


@torch.no_grad()
def run_wk_inference_mediation_ablation(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    k_values: Sequence[int] = (5, 10, 20),
    exclude_early_layers: Sequence[int] = (0, 1),
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Job 3 Part 2 (Point 2B): Direct inference-time `wk`-selective neuron & residual-direction
    mediation ablation on `endpoint` `Q1`/`P1` prompts.

    For each chain:
      1. Screens top-`k` `wk`-selective MLP neurons on `m1_selectivity['wk']` (AUROC on `wk`
         positives vs matched negatives, excluding early layers) + layer/norm-matched controls.
      2. Computes the middle-layer `wk` residual-stream direction `mean(h(wk)) - mean(h(neg))`
         vs. a random orthogonal unit control direction.
      3. Evaluates `endpoint` `Q1` and `P1` under zero-ablation, matched-negative mean-ablation
         of the `wk`-selective neurons, AND projection-out of the `wk` residual direction!
    """
    from rg.metrics import compute_auroc
    from rg.probes import zero_ablate_mlp_neurons

    model.eval()
    dev = torch.device(device)
    model.to(dev)
    rng = np.random.default_rng(seed)

    chain_ids = [str(c["chain_id"]) for c in chains]
    fam_of = {str(c["chain_id"]): str(c["link_family"]) for c in chains}
    excl_set = {int(x) for x in exclude_early_layers}
    max_k = max(int(k) for k in k_values)

    per_chain: dict[str, Any] = {}
    for cid in chain_ids:
        ceval = eval_probes["chains"][cid]
        wk_b = ceval["m1_selectivity"]["wk"]
        pos_texts = [r["text"] for r in wk_b["positives"]]
        pos_tids = [wk_b["token_ids"]] * len(pos_texts)
        neg_texts = [r["text"] for r in wk_b["matched_negatives"]]
        neg_tids = [
            tokenizer.encode(f" {r['control_word']}", add_special_tokens=False)
            for r in wk_b["matched_negatives"]
        ]

        pos_mlp, pos_resid = extract_target_activations(
            model, tokenizer, pos_texts, pos_tids, batch_size=batch_size, device=device, extract_residual=True
        )
        neg_mlp, neg_resid = extract_target_activations(
            model, tokenizer, neg_texts, neg_tids, batch_size=batch_size, device=device, extract_residual=True
        )

        num_layers, d_mlp = int(pos_mlp.shape[1]), int(pos_mlp.shape[2])
        neg_means = np.mean(neg_mlp.astype(np.float64), axis=0)
        neg_norms = np.sqrt(np.mean(neg_mlp.astype(np.float64) ** 2, axis=0))

        # Vectorized quick screening: SMD top-200 candidates per eligible layer -> exact AUROC
        candidates: list[tuple[float, int, int]] = []
        for li in range(num_layers):
            if li in excl_set and num_layers > len(excl_set):
                continue
            p_l = pos_mlp[:, li, :].astype(np.float64)
            n_l = neg_mlp[:, li, :].astype(np.float64)
            std_p = np.sqrt(0.5 * (np.var(p_l, axis=0) + np.var(n_l, axis=0)) + 1e-12)
            smd = (np.mean(p_l, axis=0) - np.mean(n_l, axis=0)) / std_p
            top_local = np.argsort(-smd)[: min(64, d_mlp)]
            for ni in top_local:
                auroc = compute_auroc(p_l[:, int(ni)], n_l[:, int(ni)])
                candidates.append((float(auroc), li, int(ni)))

        candidates.sort(key=lambda x: -x[0])
        top_wk_neurons = [(li, ni) for _auc, li, ni in candidates[:max_k]]
        top_wk_set = set(top_wk_neurons)

        # Layer- and baseline-norm-matched random controls
        ctrl_neurons: list[tuple[int, int]] = []
        used_ctrl: set[tuple[int, int]] = set(top_wk_set)
        for li, ni in top_wk_neurons:
            tgt_norm = float(neg_norms[li, ni])
            diffs = np.abs(neg_norms[li, :] - tgt_norm)
            order = np.argsort(diffs)
            pool = [int(j) for j in order[: min(64, d_mlp)] if (li, int(j)) not in used_ctrl]
            chosen = int(rng.choice(pool)) if pool else (ni + 1) % d_mlp
            used_ctrl.add((li, chosen))
            ctrl_neurons.append((li, chosen))

        # Baseline endpoint Q1 & P1
        ep_q1_probes = [p for p in ceval["q1_synthetic_fact_probes"] if p.get("target_role") == "endpoint"]
        ep_p1_probes = [p for p in ceval["p1_property_probes"] if p.get("target_role") == "endpoint"]
        base_q1_ep = float(
            score_q1_probes(model, tokenizer, ep_q1_probes, batch_size=batch_size, device=device)["by_role"]["endpoint"]["mean_delta_log_p"]
        )
        base_p1_ep = float(
            score_p1_probes(model, tokenizer, ep_p1_probes, batch_size=batch_size, device=device)["by_role"]["endpoint"]["mean_delta_log_p"]
        )

        by_k: dict[str, Any] = {}
        for kv in k_values:
            wk_k = top_wk_neurons[: int(kv)]
            ct_k = ctrl_neurons[: int(kv)]

            def _run_pair(pairs: Sequence[tuple[int, int]], meth: str) -> tuple[float, float]:
                if meth == "zero":
                    ctx = lambda: zero_ablate_mlp_neurons(model, pairs)
                else:
                    vals = {(li, ni): float(neg_means[li, ni]) for li, ni in pairs}
                    ctx = lambda: mean_ablate_mlp_neurons(model, vals)
                q1_s = float(
                    _score_probes_with_hook_ctx(
                        model, tokenizer, ep_q1_probes, probe_kind="q1", hook_ctx_fn=ctx, batch_size=batch_size, device=device
                    )["by_role"]["endpoint"]["mean_delta_log_p"]
                )
                p1_s = float(
                    _score_probes_with_hook_ctx(
                        model, tokenizer, ep_p1_probes, probe_kind="p1", hook_ctx_fn=ctx, batch_size=batch_size, device=device
                    )["by_role"]["endpoint"]["mean_delta_log_p"]
                )
                return q1_s - base_q1_ep, p1_s - base_p1_ep

            wk_zq, wk_zp = _run_pair(wk_k, "zero")
            ct_zq, ct_zp = _run_pair(ct_k, "zero")
            wk_mq, wk_mp = _run_pair(wk_k, "mean")
            ct_mq, ct_mp = _run_pair(ct_k, "mean")
            by_k[str(int(kv))] = {
                "zero_wk_dq1": wk_zq,
                "zero_ctrl_dq1": ct_zq,
                "zero_net_dq1": wk_zq - ct_zq,
                "zero_net_dp1": wk_zp - ct_zp,
                "mean_wk_dq1": wk_mq,
                "mean_ctrl_dq1": ct_mq,
                "mean_net_dq1": wk_mq - ct_mq,
                "mean_net_dp1": wk_mp - ct_mp,
            }

        # Residual-stream `wk` direction projection at middle layer
        mid_layer = num_layers // 2
        wk_dir = np.mean(pos_resid[:, mid_layer, :].astype(np.float64), axis=0) - np.mean(
            neg_resid[:, mid_layer, :].astype(np.float64), axis=0
        )
        rand_dir = rng.standard_normal(wk_dir.shape[0])
        if np.linalg.norm(wk_dir) > 1e-12:
            u_wk = wk_dir / np.linalg.norm(wk_dir)
            rand_dir = rand_dir - float(np.dot(rand_dir, u_wk)) * u_wk
        wk_dir_q1 = float(
            _score_probes_with_hook_ctx(
                model, tokenizer, ep_q1_probes, probe_kind="q1",
                hook_ctx_fn=lambda: project_out_residual_direction(model, mid_layer, wk_dir),
                batch_size=batch_size, device=device,
            )["by_role"]["endpoint"]["mean_delta_log_p"]
        ) - base_q1_ep
        rand_dir_q1 = float(
            _score_probes_with_hook_ctx(
                model, tokenizer, ep_q1_probes, probe_kind="q1",
                hook_ctx_fn=lambda: project_out_residual_direction(model, mid_layer, rand_dir),
                batch_size=batch_size, device=device,
            )["by_role"]["endpoint"]["mean_delta_log_p"]
        ) - base_q1_ep
        wk_dir_p1 = float(
            _score_probes_with_hook_ctx(
                model, tokenizer, ep_p1_probes, probe_kind="p1",
                hook_ctx_fn=lambda: project_out_residual_direction(model, mid_layer, wk_dir),
                batch_size=batch_size, device=device,
            )["by_role"]["endpoint"]["mean_delta_log_p"]
        ) - base_p1_ep
        rand_dir_p1 = float(
            _score_probes_with_hook_ctx(
                model, tokenizer, ep_p1_probes, probe_kind="p1",
                hook_ctx_fn=lambda: project_out_residual_direction(model, mid_layer, rand_dir),
                batch_size=batch_size, device=device,
            )["by_role"]["endpoint"]["mean_delta_log_p"]
        ) - base_p1_ep

        per_chain[cid] = {
            "link_family": fam_of[cid],
            "mean_top5_wk_auroc": float(np.mean([c[0] for c in candidates[:5]])) if candidates else 0.5,
            "base_q1_ep": base_q1_ep,
            "base_p1_ep": base_p1_ep,
            "by_k": by_k,
            "resid_dir_projection": {
                "layer": mid_layer,
                "wk_dq1": wk_dir_q1,
                "ctrl_dq1": rand_dir_q1,
                "net_dq1": wk_dir_q1 - rand_dir_q1,
                "wk_dp1": wk_dir_p1,
                "ctrl_dp1": rand_dir_p1,
                "net_dp1": wk_dir_p1 - rand_dir_p1,
            },
        }

    # Aggregate summary by family
    groups = {
        "taxonomic": [c for c in chain_ids if fam_of[c] == "taxonomic"],
        "spelling": [c for c in chain_ids if fam_of[c] == "spelling"],
        "context": [c for c in chain_ids if fam_of[c] == "context"],
        "active": [c for c in chain_ids if fam_of[c] in ("taxonomic", "spelling")],
    }
    summary_by_family: dict[str, Any] = {}
    for gname, g_cids in groups.items():
        if not g_cids:
            continue
        summary_by_family[gname] = {
            "n": len(g_cids),
            "mean_top5_wk_auroc": float(np.mean([per_chain[c]["mean_top5_wk_auroc"] for c in g_cids])),
            "by_k": {
                str(int(kv)): {
                    "mean_zero_net_dq1": float(np.mean([per_chain[c]["by_k"][str(int(kv))]["zero_net_dq1"] for c in g_cids])),
                    "mean_mean_net_dq1": float(np.mean([per_chain[c]["by_k"][str(int(kv))]["mean_net_dq1"] for c in g_cids])),
                    "mean_zero_net_dp1": float(np.mean([per_chain[c]["by_k"][str(int(kv))]["zero_net_dp1"] for c in g_cids])),
                    "mean_mean_net_dp1": float(np.mean([per_chain[c]["by_k"][str(int(kv))]["mean_net_dp1"] for c in g_cids])),
                }
                for kv in k_values
            },
            "resid_dir_net_dq1": float(np.mean([per_chain[c]["resid_dir_projection"]["net_dq1"] for c in g_cids])),
            "resid_dir_net_dp1": float(np.mean([per_chain[c]["resid_dir_projection"]["net_dp1"] for c in g_cids])),
        }

    return {
        "k_values": [int(k) for k in k_values],
        "summary_by_family": summary_by_family,
        "per_chain": per_chain,
    }


def render_level7_markdown_report(results: dict[str, Any]) -> str:
    """Render concise publication-ready Markdown summary (`artifacts/level7_full_sweep/level7_report.md`)."""
    lines: list[str] = [
        "# Track 2 Report — Full Level 7 Post-Training Mechinterp Sweep (Modal A10G)",
        "",
        "Covers **Module 7A** (in-distribution matched-negative mean-ablation vs. zero-ablation), "
        "**Module 7B** (cross-condition activation patching & directional steering sufficiency tests), "
        "and **Module 7C** (full 18-chain 5-way `S1` component weight swaps) across both `SmolLM2-360M` (SwiGLU, V4.1 disjoint, 2 seeds) "
        "and `Pythia-160M` (GELU, V3.1 disjoint, 2 seeds).",
        "",
        "> **Checkpoint Note:** Stage 1 (`v3_main_pythia160m`) and Stage 2 (`v4_main_smollm2_360m`) checkpoints resided on the prior Modal account prior to `secrets.sh` rotation. "
        "This sweep uses all saved checkpoints on `rg-pilot-vol`: Stage 3A `SmolLM2-360M` V4.1 (`full_chain` & `masked`, seeds `42`/`137`) and Stage 3B `Pythia-160M` V3.1 (`full_chain` & `gate_upstream`, seeds `42`/`137`).",
        "",
    ]

    for model_key, mres in results.get("models", {}).items():
        seeds = list(mres.get("per_seed", {}).keys())
        lines.extend([f"---", "", f"## Model: `{model_key}` (Seeds: `{seeds}`)", ""])

        # --- Module 7A ---
        lines.append("### Module 7A — Mean-Ablation vs. Zero-Ablation Necessity Cross-Check (Mean Across Seeds)")
        lines.append("")
        has_fc_mk = "fc_minus_mk" in (
            mres["per_seed"][seeds[0]]["module_7a"]["by_neuron_set"]["q1_pure_attr"]["summary_endpoint"]["taxonomic"]["10"]["q1"]
        )
        if has_fc_mk:
            lines.append("| Family | Neuron Set | `k` | `Q1` Zero Net `ΔLift` | `Q1` Mean Net `ΔLift` | `P1` Zero Net `ΔLift` | `P1` Mean Net `ΔLift` |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling"):
                for nset in ("q1_pure_attr", "q1_combined", "p1_pretrain"):
                    for ks in ("1", "5", "10", "20"):
                        q_z = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["fc_minus_mk"]["zero_net_dlift"] for s in seeds])
                        q_m = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["fc_minus_mk"]["mean_net_dlift"] for s in seeds])
                        p_z = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["fc_minus_mk"]["zero_net_dlift"] for s in seeds])
                        p_m = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["fc_minus_mk"]["mean_net_dlift"] for s in seeds])
                        lines.append(f"| `{fam}` | `{nset}` | `{ks}` | `{q_z:+.4f}` | `{q_m:+.4f}` | `{p_z:+.4f}` | `{p_m:+.4f}` |")
        else:
            lines.append("| Family | Neuron Set | `k` | `Q1` Zero Net `Δ` (`FC`) | `Q1` Mean Net `Δ` (`FC`) | `P1` Zero Net `Δ` (`FC`) | `P1` Mean Net `Δ` (`FC`) |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling"):
                for nset in ("q1_pure_attr", "q1_combined", "p1_pretrain"):
                    for ks in ("1", "5", "10", "20"):
                        q_z = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["full_chain"]["zero_net"] for s in seeds])
                        q_m = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["full_chain"]["mean_net"] for s in seeds])
                        p_z = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["full_chain"]["zero_net"] for s in seeds])
                        p_m = np.mean([mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["full_chain"]["mean_net"] for s in seeds])
                        lines.append(f"| `{fam}` | `{nset}` | `{ks}` | `{q_z:+.4f}` | `{q_m:+.4f}` | `{p_z:+.4f}` | `{p_m:+.4f}` |")

        # --- Module 7B ---
        lines.extend(["", "### Module 7B — Sufficiency Tests: Cross-Condition Activation Patching & Directional Steering", ""])
        for b_key, b_label in mres.get("module_7b_labels", []):
            lines.append(f"#### Patching (`full_chain -> {b_label}`)")
            lines.append("| Family | Neuron Set | `k` | `Q1` Gap | `Q1` Root Patch Lift | `Q1` Ctrl Patch Lift | `Q1` Net Lift | `P1` Net Lift |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling"):
                for nset in ("q1_pure_attr", "q1_combined", "p1_pretrain"):
                    for ks in ("5", "10", "20"):
                        q_g = np.mean([mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_gap"] for s in seeds])
                        q_r = np.mean([mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_root_patch_lift"] for s in seeds])
                        q_c = np.mean([mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_ctrl_patch_lift"] for s in seeds])
                        q_n = np.mean([mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_net_patch_lift"] for s in seeds])
                        p_n = np.mean([mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["p1"]["mean_net_patch_lift"] for s in seeds])
                        lines.append(f"| `{fam}` | `{nset}` | `{ks}` | `{q_g:+.4f}` | `{q_r:+.4f}` | `{q_c:+.4f}` | `{q_n:+.4f}` | `{p_n:+.4f}` |")

            lines.extend(["", f"#### Directional Steering on `{b_label}` (`k=10`)", ""])
            lines.append("| Family | Neuron Set | `α` | `Q1` Root Steer Lift | `Q1` Ctrl Steer Lift | `Q1` Net Lift | `P1` Root Steer Lift | `P1` Net Lift |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling"):
                for nset in ("q1_pure_attr", "p1_pretrain"):
                    for a_key in ("0.5", "1.0", "2.0"):
                        qr = np.mean([mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][a_key]["q1"]["mean_root_steer_lift"] for s in seeds])
                        qc = np.mean([mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][a_key]["q1"]["mean_ctrl_steer_lift"] for s in seeds])
                        qn = np.mean([mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][a_key]["q1"]["mean_net_steer_lift"] for s in seeds])
                        pr = np.mean([mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][a_key]["p1"]["mean_root_steer_lift"] for s in seeds])
                        pn = np.mean([mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][a_key]["p1"]["mean_net_steer_lift"] for s in seeds])
                        lines.append(f"| `{fam}` | `{nset}` | `{a_key}` | `{qr:+.4f}` | `{qc:+.4f}` | `{qn:+.4f}` | `{pr:+.4f}` | `{pn:+.4f}` |")
            lines.append("")

        # --- Module 7C ---
        lines.extend(["### Module 7C — Full 18-Chain 5-Way `S1` Component Weight Swaps (`k=5`, Mean Across Seeds)", ""])
        lines.append("| Family | Hop | Base AUROC | `Δembed_only` | `Δmlp_only` | `Δupstream_only` | `Δfull_trained` | Synergy (`full - mlp - up`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for fam in ("taxonomic", "spelling", "context"):
            for hop in ("w1", "wk", "endpoint"):
                b_a = np.mean([mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["base_auroc"] for s in seeds])
                de = np.mean([mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_embed_only"] for s in seeds])
                dm = np.mean([mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_mlp_only"] for s in seeds])
                du = np.mean([mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_upstream_only"] for s in seeds])
                df = np.mean([mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_full_trained"] for s in seeds])
                sy = np.mean([mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["synergy_auroc"] for s in seeds])
                lines.append(f"| `{fam}` | `{hop}` | `{b_a:.3f}` | `{de:+.3f}` | `{dm:+.3f}` | `{du:+.3f}` | `{df:+.3f}` | `{sy:+.3f}` |")
        lines.append("")

    return "\n".join(lines)

