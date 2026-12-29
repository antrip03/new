"""Stage 0 Pilot Mechanistic Diagnostics (Level 7 Preview + Spelling Hop-3 Audit).

Runs directly on already-saved `separate` full bf16 checkpoints (`step_000000`..`step_001000`)
with zero new training runs:
  - Check A (RQ2 Causal Zero-Ablation): Top-k (`k in {1, 5, 10}`) N1 root neurons vs.
    layer-matched random controls on `taxonomic` chains (`full_chain`, `masked`,
    `unrelated_filler`) at `step_001000`, measuring `Q1` and `P1` `delta_log_p` drops on
    `root`, `endpoint`, and `endpoint_sibling`.
  - Check B (RQ3 Component Weight-Swap): 4 hybrids (`base_only`, `mlp_only`,
    `upstream_only`, `full_trained`) on `separate` `full_chain` (`taxonomic` + `spelling`)
    measuring `M1+` (`AUROC`, `mean_per_neuron_auroc`, `SMD`, `Background AUPRC`) on
    `w1`, `wk`, `endpoint`, `endpoint_sibling`.
  - Check C (Spelling Hop-3 Drift Audit): Per-neuron `AUROC`/`SMD` trajectories (`0..1000`)
    for `chain_05_volcano`'s top-5 neurons on `endpoint` (`insoliful`) and `filler` (`levlav`)
    across all 4 `separate` conditions, plus subword isolation (`insol` vs `*iful`),
    `embed_in` weight-drift analysis, and component-swap decomposition (`embed_only`,
    `mlp_only`, `upstream_only`, `full_trained`) in `full_chain`, `masked`, `unrelated_filler`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from rg.eval_checkpoints import (
    _discover_full_checkpoints,
    _prepare_background_target_ids,
    _score_model_m1_all_chains,
    load_background_sentences,
)
from rg.metrics import compute_auroc, compute_smd
from rg.neuron_screen import extract_target_activations, screen_q1_root_neurons
from rg.probes import score_p1_probes, score_q1_probes
from rg.train_core import get_mlp_parameter_names


def get_input_embedding_param_names(model: torch.nn.Module) -> list[str]:
    """Return input token embedding parameter name(s) for GPT-NeoX or Llama."""
    emb = model.get_input_embeddings()
    if emb is None:
        raise ValueError(f"Model {type(model).__name__} has no input embeddings.")
    emb_ptrs = {id(p) for p in emb.parameters()}
    names = sorted(name for name, p in model.named_parameters() if id(p) in emb_ptrs)
    if not names:
        raise RuntimeError("Could not locate input embedding parameter names.")
    return names


def build_component_swap_model(
    base_model: torch.nn.Module,
    trained_model: torch.nn.Module,
    mode: str,
) -> torch.nn.Module:
    """Construct a hybrid checkpoint model by swapping exact parameter partitions.

    Supported `mode` values:
      - `base_only`: exact `base_model` (`step 0`)
      - `mlp_only`: `trained_model` MLP weights on `base_model` embeddings + attention + norms
      - `upstream_only`: `trained_model` embeddings + attention + norms + lm_head on `base_model` MLPs
      - `embed_only`: `trained_model` input embedding weights only on `base_model`
      - `full_trained`: exact `trained_model` (`step 1000`)
    """
    valid_modes = {"base_only", "mlp_only", "upstream_only", "embed_only", "full_trained"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown swap mode {mode!r}; expected one of {sorted(valid_modes)}")

    if mode == "base_only":
        return copy.deepcopy(base_model).eval()
    if mode == "full_trained":
        return copy.deepcopy(trained_model).eval()

    mlp_names = set(get_mlp_parameter_names(base_model))
    embed_names = set(get_input_embedding_param_names(base_model))

    if mode == "mlp_only":
        hybrid = copy.deepcopy(base_model)
        src_map = dict(trained_model.named_parameters())
        dst_map = dict(hybrid.named_parameters())
        with torch.no_grad():
            for name in mlp_names:
                dst_map[name].data.copy_(
                    src_map[name].data.to(device=dst_map[name].device, dtype=dst_map[name].dtype)
                )
        return hybrid.eval()

    if mode == "upstream_only":
        hybrid = copy.deepcopy(trained_model)
        src_map = dict(base_model.named_parameters())
        dst_map = dict(hybrid.named_parameters())
        with torch.no_grad():
            for name in mlp_names:
                dst_map[name].data.copy_(
                    src_map[name].data.to(device=dst_map[name].device, dtype=dst_map[name].dtype)
                )
        return hybrid.eval()

    # mode == "embed_only"
    hybrid = copy.deepcopy(base_model)
    src_map = dict(trained_model.named_parameters())
    dst_map = dict(hybrid.named_parameters())
    with torch.no_grad():
        for name in embed_names:
            dst_map[name].data.copy_(
                src_map[name].data.to(device=dst_map[name].device, dtype=dst_map[name].dtype)
            )
    return hybrid.eval()


def run_check_a_zero_ablation(
    *,
    models_by_condition: dict[str, torch.nn.Module],
    tokenizer: Any,
    eval_probes: dict[str, Any],
    root_neurons: dict[str, Any],
    chain_ids: Sequence[str],
    k_values: Sequence[int] = (1, 5, 10),
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Check A (RQ2): Zero-ablate top-k root neurons vs. matched random controls on `Q1` & `P1`."""
    roles = ("root", "endpoint", "endpoint_sibling")
    per_condition: dict[str, Any] = {}

    for cond, model in models_by_condition.items():
        model.eval()
        model.to(torch.device(device))
        per_chain: dict[str, Any] = {}

        for cid in chain_ids:
            ceval = eval_probes["chains"][cid]
            rn_entry = root_neurons["chains"][cid]
            p1_probes = ceval.get("p1_property_probes", [])
            q1_probes = ceval.get("q1_synthetic_fact_probes", [])

            base_p1 = score_p1_probes(model, tokenizer, p1_probes, batch_size=batch_size, device=device)
            base_q1 = score_q1_probes(model, tokenizer, q1_probes, batch_size=batch_size, device=device)

            by_k: dict[str, Any] = {}
            for k in k_values:
                ks = str(k)
                rn_pairs = [(int(n["layer"]), int(n["neuron_idx"])) for n in rn_entry["top_k_neurons"][ks]]
                ct_pairs = [
                    (int(n["layer"]), int(n["neuron_idx"]))
                    for n in rn_entry["random_control_neurons"][ks]
                ]

                rn_p1 = score_p1_probes(
                    model, tokenizer, p1_probes, batch_size=batch_size, device=device, ablate_neurons=rn_pairs
                )
                rn_q1 = score_q1_probes(
                    model, tokenizer, q1_probes, batch_size=batch_size, device=device, ablate_neurons=rn_pairs
                )
                ct_p1 = score_p1_probes(
                    model, tokenizer, p1_probes, batch_size=batch_size, device=device, ablate_neurons=ct_pairs
                )
                ct_q1 = score_q1_probes(
                    model, tokenizer, q1_probes, batch_size=batch_size, device=device, ablate_neurons=ct_pairs
                )

                def _pack_probe(base_d: dict[str, Any], rn_d: dict[str, Any], ct_d: dict[str, Any]) -> dict[str, Any]:
                    out_roles: dict[str, Any] = {}
                    for role in roles:
                        if role not in base_d["by_role"]:
                            continue
                        b_val = float(base_d["by_role"][role]["mean_delta_log_p"])
                        r_val = float(rn_d["by_role"][role]["mean_delta_log_p"])
                        c_val = float(ct_d["by_role"][role]["mean_delta_log_p"])
                        r_drop = r_val - b_val
                        c_drop = c_val - b_val
                        out_roles[role] = {
                            "unablated": round(b_val, 6),
                            "root_ablated": round(r_val, 6),
                            "ctrl_ablated": round(c_val, 6),
                            "root_ablation_delta": round(r_drop, 6),
                            "ctrl_ablation_delta": round(c_drop, 6),
                            "selective_effect_rn_minus_ctrl": round(r_drop - c_drop, 6),
                        }
                    return out_roles

                by_k[ks] = {
                    "root_neurons_ablated": rn_pairs,
                    "ctrl_neurons_ablated": ct_pairs,
                    "q1": _pack_probe(base_q1, rn_q1, ct_q1),
                    "p1": _pack_probe(base_p1, rn_p1, ct_p1),
                }

            per_chain[cid] = {
                "unablated_q1": base_q1["by_role"],
                "unablated_p1": base_p1["by_role"],
                "by_k": by_k,
            }

        # Aggregate across chains
        agg_by_k: dict[str, Any] = {}
        for k in k_values:
            ks = str(k)
            agg_by_k[ks] = {}
            for pkey in ("q1", "p1"):
                agg_by_k[ks][pkey] = {}
                for role in roles:
                    rows = [
                        per_chain[cid]["by_k"][ks][pkey][role]
                        for cid in chain_ids
                        if role in per_chain[cid]["by_k"][ks][pkey]
                    ]
                    if not rows:
                        continue
                    agg_by_k[ks][pkey][role] = {
                        field: round(float(np.mean([r[field] for r in rows])), 6)
                        for field in (
                            "unablated",
                            "root_ablated",
                            "ctrl_ablated",
                            "root_ablation_delta",
                            "ctrl_ablation_delta",
                            "selective_effect_rn_minus_ctrl",
                        )
                    }

        per_condition[cond] = {
            "per_chain": per_chain,
            "mean_across_chains": agg_by_k,
        }

    # Cross-condition lift comparison (FC - masked, FC - unrelated_filler) before & after ablation
    causal_lift_under_ablation: dict[str, Any] = {}
    if "full_chain" in per_condition:
        for ctrl_cond in ("masked", "unrelated_filler"):
            if ctrl_cond not in per_condition:
                continue
            contrast_key = f"full_chain_minus_{ctrl_cond}"
            causal_lift_under_ablation[contrast_key] = {}
            for k in k_values:
                ks = str(k)
                causal_lift_under_ablation[contrast_key][ks] = {}
                for pkey in ("q1", "p1"):
                    causal_lift_under_ablation[contrast_key][ks][pkey] = {}
                    for role in roles:
                        fc_r = per_condition["full_chain"]["mean_across_chains"][ks][pkey].get(role)
                        ct_r = per_condition[ctrl_cond]["mean_across_chains"][ks][pkey].get(role)
                        if fc_r is None or ct_r is None:
                            continue
                        lift_unab = fc_r["unablated"] - ct_r["unablated"]
                        lift_rn = fc_r["root_ablated"] - ct_r["root_ablated"]
                        lift_ct = fc_r["ctrl_ablated"] - ct_r["ctrl_ablated"]
                        causal_lift_under_ablation[contrast_key][ks][pkey][role] = {
                            "lift_unablated": round(lift_unab, 6),
                            "lift_after_root_ablation": round(lift_rn, 6),
                            "lift_after_ctrl_ablation": round(lift_ct, 6),
                            "lift_change_root_ablation": round(lift_rn - lift_unab, 6),
                            "lift_change_ctrl_ablation": round(lift_ct - lift_unab, 6),
                        }

    return {
        "chain_ids": list(chain_ids),
        "k_values": [int(k) for k in k_values],
        "conditions": list(models_by_condition.keys()),
        "per_condition": per_condition,
        "causal_lift_under_ablation": causal_lift_under_ablation,
    }


def run_check_b_component_swap(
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
    modes: Sequence[str] = ("base_only", "mlp_only", "upstream_only", "full_trained"),
    n_resamples: int = 1000,
    alpha: float = 0.05,
    smd_eps: float = 1e-8,
    seed: int = 42,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Check B (RQ3): Evaluate M1+ under 4 component-swap hybrids separating MLP vs. upstream drift."""
    by_mode: dict[str, Any] = {}
    for mode in modes:
        hybrid = build_component_swap_model(base_model, trained_model, mode)
        hybrid.to(torch.device(device))
        r_out, c_out = _score_model_m1_all_chains(
            model=hybrid,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            root_neurons=root_neurons,
            bg_texts=bg_texts,
            bg_target_ids=bg_target_ids,
            k_values=k_values,
            n_resamples=n_resamples,
            alpha=alpha,
            smd_eps=smd_eps,
            seed=seed,
            batch_size=batch_size,
            device=device,
        )
        by_mode[mode] = {"root_neurons": r_out, "random_controls": c_out}
        del hybrid
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    # Decomposition table: base_only -> mlp_only vs upstream_only -> full_trained
    decomposition: dict[str, Any] = {}
    if all(m in by_mode for m in ("base_only", "mlp_only", "upstream_only", "full_trained")):
        for c in chains:
            cid = str(c["chain_id"])
            decomposition[cid] = {"link_family": c.get("link_family"), "by_k": {}}
            for k in k_values:
                ks = str(k)
                decomposition[cid]["by_k"][ks] = {}
                for hop in ("root", "w1", "wk", "endpoint", "endpoint_sibling"):
                    if hop not in by_mode["base_only"]["root_neurons"][cid][ks]:
                        continue
                    b = by_mode["base_only"]["root_neurons"][cid][ks][hop]
                    m = by_mode["mlp_only"]["root_neurons"][cid][ks][hop]
                    u = by_mode["upstream_only"]["root_neurons"][cid][ks][hop]
                    f = by_mode["full_trained"]["root_neurons"][cid][ks][hop]
                    full_d_auc = f["auroc"] - b["auroc"]
                    mlp_d_auc = m["auroc"] - b["auroc"]
                    up_d_auc = u["auroc"] - b["auroc"]
                    full_d_smd = f["smd"] - b["smd"]
                    mlp_d_smd = m["smd"] - b["smd"]
                    up_d_smd = u["smd"] - b["smd"]
                    decomposition[cid]["by_k"][ks][hop] = {
                        "base_auroc": b["auroc"],
                        "mlp_only_auroc": m["auroc"],
                        "upstream_only_auroc": u["auroc"],
                        "full_trained_auroc": f["auroc"],
                        "delta_mlp_only_auroc": round(mlp_d_auc, 6),
                        "delta_upstream_only_auroc": round(up_d_auc, 6),
                        "delta_full_auroc": round(full_d_auc, 6),
                        "interaction_auroc": round(full_d_auc - (mlp_d_auc + up_d_auc), 6),
                        "base_smd": b["smd"],
                        "mlp_only_smd": m["smd"],
                        "upstream_only_smd": u["smd"],
                        "full_trained_smd": f["smd"],
                        "delta_mlp_only_smd": round(mlp_d_smd, 6),
                        "delta_upstream_only_smd": round(up_d_smd, 6),
                        "delta_full_smd": round(full_d_smd, 6),
                        "base_pn_auroc": b["mean_per_neuron_auroc"],
                        "mlp_only_pn_auroc": m["mean_per_neuron_auroc"],
                        "upstream_only_pn_auroc": u["mean_per_neuron_auroc"],
                        "full_trained_pn_auroc": f["mean_per_neuron_auroc"],
                    }

    return {
        "chain_ids": [str(c["chain_id"]) for c in chains],
        "modes": list(modes),
        "k_values": [int(k) for k in k_values],
        "by_mode": by_mode,
        "decomposition": decomposition,
    }


def _build_word_probe_from_endpoint_templates(
    *,
    endpoint_bucket: dict[str, Any],
    endpoint_word: str,
    probe_word: str,
    probe_token_ids: Sequence[int],
    tokenizer: Any,
) -> tuple[list[str], list[list[int]]]:
    """Replace `endpoint_word` with `probe_word` in the exact M1 positive sentences."""
    pos_texts: list[str] = []
    target_ids: list[list[int]] = []
    for row in endpoint_bucket["positives"]:
        txt = str(row["text"]).replace(f" {endpoint_word}", f" {probe_word}")
        ids = tokenizer.encode(txt, add_special_tokens=False)
        # Verify the exact target subsequence appears
        t_list = [int(i) for i in probe_token_ids]
        found = any(ids[j : j + len(t_list)] == t_list for j in range(len(ids) - len(t_list) + 1))
        if not found:
            # Fallback to encoding `probe_word` with leading space
            t_list = [int(i) for i in tokenizer.encode(f" {probe_word}", add_special_tokens=False)]
        pos_texts.append(txt)
        target_ids.append(t_list)
    return pos_texts, target_ids


def _score_per_neuron_probe(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    pos_texts: Sequence[str],
    pos_target_ids: Sequence[Sequence[int]],
    neg_mlp: np.ndarray,
    bg_mlp: np.ndarray,
    neurons: Sequence[dict[str, Any]],
    smd_eps: float = 1e-8,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Compute per-neuron AUROC/SMD/means + z-scored group AUROC/SMD for `neurons`."""
    pos_mlp, _ = extract_target_activations(
        model,
        tokenizer,
        pos_texts,
        pos_target_ids,
        extract_residual=False,
        batch_size=batch_size,
        device=device,
    )
    pairs = [(int(n["layer"]), int(n["neuron_idx"])) for n in neurons]
    p_mat = np.stack([pos_mlp[:, li, ni] for li, ni in pairs], axis=1)
    n_mat = np.stack([neg_mlp[:, li, ni] for li, ni in pairs], axis=1)
    b_mat = np.stack([bg_mlp[:, li, ni] for li, ni in pairs], axis=1)

    bg_mean = np.mean(b_mat, axis=0, keepdims=True)
    bg_std = np.std(b_mat, axis=0, keepdims=True)
    low_var = bg_std <= smd_eps
    if np.any(low_var):
        pooled_std = np.std(np.concatenate([n_mat, b_mat], axis=0), axis=0, keepdims=True)
        bg_std = np.where(low_var, np.maximum(pooled_std, smd_eps), bg_std)

    p_vec = np.mean((p_mat - bg_mean) / bg_std, axis=1)
    n_vec = np.mean((n_mat - bg_mean) / bg_std, axis=1)

    per_neuron: list[dict[str, Any]] = []
    for j, n_info in enumerate(neurons):
        auc_j = float(compute_auroc(p_mat[:, j], n_mat[:, j]))
        smd_j = float(compute_smd(p_mat[:, j], n_mat[:, j], eps=smd_eps))
        per_neuron.append(
            {
                "rank": int(n_info.get("rank", j + 1)),
                "layer": int(n_info["layer"]),
                "neuron_idx": int(n_info["neuron_idx"]),
                "auroc": round(auc_j, 6),
                "smd": round(smd_j, 6),
                "pos_mean": round(float(np.mean(p_mat[:, j])), 6),
                "neg_mean": round(float(np.mean(n_mat[:, j])), 6),
                "bg_mean": round(float(np.mean(b_mat[:, j])), 6),
            }
        )

    return {
        "zscored_group_auroc": round(float(compute_auroc(p_vec, n_vec)), 6),
        "zscored_group_smd": round(float(compute_smd(p_vec, n_vec, eps=smd_eps)), 6),
        "mean_per_neuron_auroc": round(float(np.mean([r["auroc"] for r in per_neuron])), 6),
        "mean_per_neuron_smd": round(float(np.mean([r["smd"] for r in per_neuron])), 6),
        "per_neuron": per_neuron,
    }


def _compute_embed_drift_stats(
    base_model: torch.nn.Module,
    trained_model: torch.nn.Module,
    root_token_id: int,
    token_id_map: dict[str, int],
) -> dict[str, Any]:
    """Measure L2 norm movement and cosine similarity to `root` in `embed_in`."""
    w0 = base_model.get_input_embeddings().weight.detach().float().cpu()
    w1 = trained_model.get_input_embeddings().weight.detach().float().cpu()
    r0 = w0[root_token_id]
    r1 = w1[root_token_id]

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        denom = float(a.norm().item() * b.norm().item())
        if denom <= 1e-12:
            return 0.0
        return float(torch.dot(a, b).item() / denom)

    out: dict[str, Any] = {}
    for label, tid in token_id_map.items():
        v0 = w0[tid]
        v1 = w1[tid]
        c0 = _cos(v0, r0)
        c1 = _cos(v1, r1)
        out[label] = {
            "token_id": int(tid),
            "norm_step0": round(float(v0.norm().item()), 6),
            "norm_step1000": round(float(v1.norm().item()), 6),
            "l2_delta": round(float((v1 - v0).norm().item()), 6),
            "cos_self_step0_to_step1000": round(_cos(v0, v1), 6),
            "cos_to_root_step0": round(c0, 6),
            "cos_to_root_step1000": round(c1, 6),
            "delta_cos_to_root": round(c1 - c0, 6),
        }
    return out


def run_check_c_spelling_hop3_audit(
    *,
    run_dirs_by_condition: dict[str, Path],
    model_loader: Callable[[Path], torch.nn.Module],
    tokenizer: Any,
    spelling_chain: dict[str, Any],
    eval_probes: dict[str, Any],
    root_neurons: dict[str, Any],
    bg_texts: Sequence[str],
    bg_target_ids: Sequence[Sequence[int]],
    top_k: int = 5,
    smd_eps: float = 1e-8,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Check C: Audit `spelling` (`chain_05_volcano`) hop-3 drift across all 4 `separate` conditions.

    Produces:
      1. Per-neuron `AUROC`/`SMD` trajectories across `0..1000` on `endpoint` and `filler`.
      2. Subword probes at step 0 and step 1000 (`endpoint`, `subword1_only`, `neutral_plus_subword2`, `filler`).
      3. Component-swap attribution (`base_only`, `embed_only`, `mlp_only`, `upstream_only`, `full_trained`)
         on `endpoint` and `filler` for `full_chain`, `masked`, `unrelated_filler`.
      4. `embed_in` drift & cosine-to-root stats for all spelling subword tokens.
    """
    cid = str(spelling_chain["chain_id"])
    ceval = eval_probes["chains"][cid]
    ep_bucket = ceval["m1_selectivity"]["endpoint"]
    ep_word = str(spelling_chain["endpoint"])
    ep_tids = [int(i) for i in ep_bucket["token_ids"]]
    filler_word = str(spelling_chain["filler"])
    filler_tids = [int(i) for i in spelling_chain["hop_token_ids"]["filler"]]

    neurons = root_neurons["chains"][cid]["top_k_neurons"][str(top_k)]

    ep_pos_texts = [str(r["text"]) for r in ep_bucket["positives"]]
    ep_pos_tids = [ep_tids] * len(ep_pos_texts)
    neg_texts = [str(r["text"]) for r in ep_bucket["matched_negatives"]]
    neg_ids = [
        tokenizer.encode(f" {r['control_word']}", add_special_tokens=False)
        for r in ep_bucket["matched_negatives"]
    ]

    filler_pos_texts, filler_pos_tids = _build_word_probe_from_endpoint_templates(
        endpoint_bucket=ep_bucket,
        endpoint_word=ep_word,
        probe_word=filler_word,
        probe_token_ids=filler_tids,
        tokenizer=tokenizer,
    )

    # Construct isolated subword-1 and subword-2 probes if endpoint is 2-token
    subword_probes: dict[str, tuple[list[str], list[list[int]], str, list[int]]] = {}
    if len(ep_tids) >= 2:
        sub1_str = tokenizer.decode([ep_tids[0]]).strip()
        sub2_str = tokenizer.decode([ep_tids[-1]]).strip()
        if sub1_str:
            s1_texts, s1_tids = _build_word_probe_from_endpoint_templates(
                endpoint_bucket=ep_bucket,
                endpoint_word=ep_word,
                probe_word=sub1_str,
                probe_token_ids=[ep_tids[0]],
                tokenizer=tokenizer,
            )
            subword_probes["subword1_only"] = (s1_texts, s1_tids, sub1_str, [ep_tids[0]])
        # Pair neutral prefix (`filler`'s first subword) with endpoint's second subword (`iful`)
        neutral_prefix = tokenizer.decode([filler_tids[0]]).strip() if filler_tids else "quor"
        combo_word = f"{neutral_prefix}{sub2_str}"
        combo_tids = [int(i) for i in tokenizer.encode(f" {combo_word}", add_special_tokens=False)]
        if combo_tids and combo_tids[-1] == ep_tids[-1]:
            s2_texts, s2_tids = _build_word_probe_from_endpoint_templates(
                endpoint_bucket=ep_bucket,
                endpoint_word=ep_word,
                probe_word=combo_word,
                probe_token_ids=combo_tids,
                tokenizer=tokenizer,
            )
            subword_probes["neutral_plus_subword2"] = (s2_texts, s2_tids, combo_word, combo_tids)

    # Token ID map for embed_in drift stats
    root_tid = int(spelling_chain["hop_token_ids"]["root"][0])
    token_id_map: dict[str, int] = {"root": root_tid}
    if len(spelling_chain["hop_token_ids"].get("w1", [])) >= 2:
        token_id_map["w1_suffix"] = int(spelling_chain["hop_token_ids"]["w1"][-1])
    if len(ep_tids) >= 1:
        token_id_map["endpoint_sub1"] = int(ep_tids[0])
    if len(ep_tids) >= 2:
        token_id_map["endpoint_sub2"] = int(ep_tids[-1])
    if len(filler_tids) >= 1:
        token_id_map["filler_sub1"] = int(filler_tids[0])
    if len(filler_tids) >= 2:
        token_id_map["filler_sub2"] = int(filler_tids[-1])

    trajectories_by_cond: dict[str, Any] = {}
    subword_at_step1000: dict[str, Any] = {}
    embed_drift_by_cond: dict[str, Any] = {}
    component_swap_audit: dict[str, Any] = {}
    subword_at_step0: dict[str, Any] | None = None

    for cond, rdir in run_dirs_by_condition.items():
        ckpts = _discover_full_checkpoints(rdir)
        if not ckpts:
            raise FileNotFoundError(f"No full checkpoints found in {rdir}")

        ep_traj: list[dict[str, Any]] = []
        fl_traj: list[dict[str, Any]] = []
        base_model_cond: torch.nn.Module | None = None
        final_model_cond: torch.nn.Module | None = None

        for idx, (_lbl, step, ckpt_path) in enumerate(ckpts):
            m = model_loader(ckpt_path)
            m.eval()
            m.to(torch.device(device))

            bg_mlp, _ = extract_target_activations(
                m, tokenizer, bg_texts, bg_target_ids, extract_residual=False, batch_size=batch_size, device=device
            )
            neg_mlp, _ = extract_target_activations(
                m, tokenizer, neg_texts, neg_ids, extract_residual=False, batch_size=batch_size, device=device
            )

            ep_res = _score_per_neuron_probe(
                model=m,
                tokenizer=tokenizer,
                pos_texts=ep_pos_texts,
                pos_target_ids=ep_pos_tids,
                neg_mlp=neg_mlp,
                bg_mlp=bg_mlp,
                neurons=neurons,
                smd_eps=smd_eps,
                batch_size=batch_size,
                device=device,
            )
            fl_res = _score_per_neuron_probe(
                model=m,
                tokenizer=tokenizer,
                pos_texts=filler_pos_texts,
                pos_target_ids=filler_pos_tids,
                neg_mlp=neg_mlp,
                bg_mlp=bg_mlp,
                neurons=neurons,
                smd_eps=smd_eps,
                batch_size=batch_size,
                device=device,
            )
            ep_traj.append({"step": int(step), **ep_res})
            fl_traj.append({"step": int(step), **fl_res})

            if idx == 0:
                if subword_at_step0 is None:
                    sw0: dict[str, Any] = {"endpoint": ep_res, "filler": fl_res}
                    for sw_name, (sw_texts, sw_tids, sw_word, sw_ids) in subword_probes.items():
                        sw0[sw_name] = {
                            "probe_word": sw_word,
                            "token_ids": sw_ids,
                            **_score_per_neuron_probe(
                                model=m,
                                tokenizer=tokenizer,
                                pos_texts=sw_texts,
                                pos_target_ids=sw_tids,
                                neg_mlp=neg_mlp,
                                bg_mlp=bg_mlp,
                                neurons=neurons,
                                smd_eps=smd_eps,
                                batch_size=batch_size,
                                device=device,
                            ),
                        }
                    subword_at_step0 = sw0
                base_model_cond = m.to("cpu")
            elif idx == len(ckpts) - 1:
                sw1: dict[str, Any] = {"endpoint": ep_res, "filler": fl_res}
                for sw_name, (sw_texts, sw_tids, sw_word, sw_ids) in subword_probes.items():
                    sw1[sw_name] = {
                        "probe_word": sw_word,
                        "token_ids": sw_ids,
                        **_score_per_neuron_probe(
                            model=m,
                            tokenizer=tokenizer,
                            pos_texts=sw_texts,
                            pos_target_ids=sw_tids,
                            neg_mlp=neg_mlp,
                            bg_mlp=bg_mlp,
                            neurons=neurons,
                            smd_eps=smd_eps,
                            batch_size=batch_size,
                            device=device,
                        ),
                    }
                subword_at_step1000[cond] = sw1
                final_model_cond = m.to("cpu")
            else:
                del m

            if device == "cuda":
                torch.cuda.empty_cache()

        trajectories_by_cond[cond] = {
            "endpoint": ep_traj,
            "filler": fl_traj,
        }

        if base_model_cond is not None and final_model_cond is not None:
            embed_drift_by_cond[cond] = _compute_embed_drift_stats(
                base_model_cond, final_model_cond, root_tid, token_id_map
            )
            if cond in ("full_chain", "masked", "unrelated_filler"):
                swap_res: dict[str, Any] = {}
                for mode in ("base_only", "embed_only", "mlp_only", "upstream_only", "full_trained"):
                    hm = build_component_swap_model(base_model_cond, final_model_cond, mode)
                    hm.to(torch.device(device))
                    bg_h, _ = extract_target_activations(
                        hm, tokenizer, bg_texts, bg_target_ids, extract_residual=False, batch_size=batch_size, device=device
                    )
                    neg_h, _ = extract_target_activations(
                        hm, tokenizer, neg_texts, neg_ids, extract_residual=False, batch_size=batch_size, device=device
                    )
                    swap_res[mode] = {
                        "endpoint": _score_per_neuron_probe(
                            model=hm,
                            tokenizer=tokenizer,
                            pos_texts=ep_pos_texts,
                            pos_target_ids=ep_pos_tids,
                            neg_mlp=neg_h,
                            bg_mlp=bg_h,
                            neurons=neurons,
                            smd_eps=smd_eps,
                            batch_size=batch_size,
                            device=device,
                        ),
                        "filler": _score_per_neuron_probe(
                            model=hm,
                            tokenizer=tokenizer,
                            pos_texts=filler_pos_texts,
                            pos_target_ids=filler_pos_tids,
                            neg_mlp=neg_h,
                            bg_mlp=bg_h,
                            neurons=neurons,
                            smd_eps=smd_eps,
                            batch_size=batch_size,
                            device=device,
                        ),
                    }
                    del hm
                    if device == "cuda":
                        torch.cuda.empty_cache()
                component_swap_audit[cond] = swap_res

        del base_model_cond, final_model_cond

    return {
        "chain_id": cid,
        "endpoint_word": ep_word,
        "endpoint_token_ids": ep_tids,
        "filler_word": filler_word,
        "filler_token_ids": filler_tids,
        "top_k": int(top_k),
        "neurons": [
            {"rank": int(n["rank"]), "layer": int(n["layer"]), "neuron_idx": int(n["neuron_idx"])}
            for n in neurons
        ],
        "trajectories_by_condition": trajectories_by_cond,
        "subword_probes_step0": subword_at_step0,
        "subword_probes_step1000": subword_at_step1000,
        "embed_drift_by_condition": embed_drift_by_cond,
        "component_swap_audit": component_swap_audit,
    }


def run_all_pilot_diagnostics(
    *,
    run_dirs_by_condition: dict[str, Path],
    model_loader: Callable[[Path], torch.nn.Module],
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    root_neurons: dict[str, Any],
    eval_config: dict[str, Any],
    bg_jsonl_path: str | Path | None = None,
    output_path: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Execute Checks A, B, and C end-to-end on saved `separate` checkpoints and export JSON."""
    seed = int(eval_config.get("seed", 42))
    scr_cfg = eval_config.get("screening", {})
    met_cfg = eval_config.get("metrics", {})
    probe_cfg = eval_config.get("probes", {})

    k_values = sorted(int(k) for k in scr_cfg.get("k_values", [1, 5, 10]))
    n_resamples = int(met_cfg.get("bootstrap_resamples", 1000))
    alpha = float(met_cfg.get("bootstrap_alpha", 0.05))
    bg_pool_size = int(met_cfg.get("background_pool_size", 1000))
    smd_eps = float(met_cfg.get("smd_eps", 1e-8))
    batch_size = int(probe_cfg.get("batch_size", scr_cfg.get("batch_size", 32)))

    bg_raw = load_background_sentences(bg_jsonl_path=bg_jsonl_path, pool_size=bg_pool_size)
    bg_texts, bg_target_ids = _prepare_background_target_ids(tokenizer, bg_raw)

    taxonomic_chains = [c for c in chains if c.get("link_family") == "taxonomic"]
    spelling_chains = [c for c in chains if c.get("link_family") == "spelling"]
    tax_ids = [str(c["chain_id"]) for c in taxonomic_chains]
    check_b_chains = taxonomic_chains + spelling_chains

    # Resolve step_000000 and step_001000 paths for each condition
    def _final_ckpt(rdir: Path) -> Path:
        ckpts = _discover_full_checkpoints(rdir)
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints in {rdir}")
        return ckpts[-1][2]

    def _start_ckpt(rdir: Path) -> Path:
        ckpts = _discover_full_checkpoints(rdir)
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints in {rdir}")
        return ckpts[0][2]

    # Check A: load step_001000 for full_chain, masked, unrelated_filler
    check_a_conds = [c for c in ("full_chain", "masked", "unrelated_filler") if c in run_dirs_by_condition]
    check_a_models: dict[str, torch.nn.Module] = {}
    for cond in check_a_conds:
        check_a_models[cond] = model_loader(_final_ckpt(run_dirs_by_condition[cond]))

    check_a = run_check_a_zero_ablation(
        models_by_condition=check_a_models,
        tokenizer=tokenizer,
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        chain_ids=tax_ids,
        k_values=k_values,
        batch_size=batch_size,
        device=device,
    )

    # Free masked/unrelated models on GPU before Check B
    fc_trained = check_a_models.pop("full_chain").to("cpu")
    check_a_models.clear()
    if device == "cuda":
        torch.cuda.empty_cache()

    # Check B: component weight-swap on `separate` `full_chain` (`taxonomic` + `spelling`)
    fc_base = model_loader(_start_ckpt(run_dirs_by_condition["full_chain"])).to("cpu")
    check_b = run_check_b_component_swap(
        base_model=fc_base,
        trained_model=fc_trained,
        tokenizer=tokenizer,
        chains=check_b_chains,
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        bg_texts=bg_texts,
        bg_target_ids=bg_target_ids,
        k_values=k_values,
        n_resamples=n_resamples,
        alpha=alpha,
        smd_eps=smd_eps,
        seed=seed,
        batch_size=batch_size,
        device=device,
    )
    del fc_base, fc_trained
    if device == "cuda":
        torch.cuda.empty_cache()

    # Check C: spelling hop-3 drift audit across all 4 `separate` conditions
    check_c: dict[str, Any] = {}
    if spelling_chains:
        check_c = run_check_c_spelling_hop3_audit(
            run_dirs_by_condition=run_dirs_by_condition,
            model_loader=model_loader,
            tokenizer=tokenizer,
            spelling_chain=spelling_chains[0],
            eval_probes=eval_probes,
            root_neurons=root_neurons,
            bg_texts=bg_texts,
            bg_target_ids=bg_target_ids,
            top_k=min(5, max(k_values)),
            smd_eps=smd_eps,
            batch_size=batch_size,
            device=device,
        )

    result = {
        "model_id": eval_config.get("model_id"),
        "revision": eval_config.get("revision"),
        "seed": seed,
        "placement_arm": "separate",
        "conditions": list(run_dirs_by_condition.keys()),
        "background_sentences_used": len(bg_texts),
        "check_a_zero_ablation": check_a,
        "check_b_component_swap": check_b,
        "check_c_spelling_hop3_audit": check_c,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return result


def run_q1_ablation_level7(
    *,
    models_by_condition: dict[str, torch.nn.Module],
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    p1_root_neurons: dict[str, Any],
    eval_config: dict[str, Any],
    k_values: Sequence[int] = (1, 5, 10),
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Level 7 post-training `Q1`-screened root-neuron zero-ablation across all chains.

    Screens post-training `Q1`-causal root neurons on `full_chain`'s final checkpoint
    (both combined `(AUROC, Q1_attr)` rank AND pure `Q1_attr` rank), then runs
    `run_check_a_zero_ablation` across `models_by_condition` (`full_chain`, `masked`, ...)
    for:
      1. `q1_combined_screened`: post-training Q1-causal + root-selective neurons
      2. `q1_pure_attr_screened`: post-training pure Q1 `act * grad` readout neurons
      3. `p1_screened`: pre-training P1-screened root neurons (direct comparison)
    """
    if "full_chain" not in models_by_condition:
        raise ValueError("models_by_condition must contain 'full_chain' for Q1 screening.")

    q1_screened = screen_q1_root_neurons(
        model=models_by_condition["full_chain"],
        tokenizer=tokenizer,
        chains=chains,
        eval_probes=eval_probes,
        config=eval_config,
        p1_root_neurons=p1_root_neurons,
        device=device,
    )

    # Build pure-attribution neuron registry matching `root_neurons` schema
    q1_pure_registry: dict[str, Any] = {
        "chains": {
            cid: {
                "top_k_neurons": entry["pure_attr_top_k_neurons"],
                "random_control_neurons": entry["pure_attr_random_controls"],
            }
            for cid, entry in q1_screened["chains"].items()
        }
    }

    all_cids = [str(c["chain_id"]) for c in chains]
    tax_cids = [str(c["chain_id"]) for c in chains if c.get("link_family") == "taxonomic"]

    def _run_suite(rn_reg: dict[str, Any]) -> dict[str, Any]:
        out = {
            "all_chains": run_check_a_zero_ablation(
                models_by_condition=models_by_condition,
                tokenizer=tokenizer,
                eval_probes=eval_probes,
                root_neurons=rn_reg,
                chain_ids=all_cids,
                k_values=k_values,
                batch_size=batch_size,
                device=device,
            )
        }
        if tax_cids:
            out["taxonomic_chains"] = run_check_a_zero_ablation(
                models_by_condition=models_by_condition,
                tokenizer=tokenizer,
                eval_probes=eval_probes,
                root_neurons=rn_reg,
                chain_ids=tax_cids,
                k_values=k_values,
                batch_size=batch_size,
                device=device,
            )
        return out

    return {
        "q1_screened_neurons": q1_screened,
        "ablation_q1_combined": _run_suite(q1_screened),
        "ablation_q1_pure_attr": _run_suite(q1_pure_registry),
        "ablation_p1_baseline": _run_suite(p1_root_neurons),
    }
