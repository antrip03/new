"""Checkpoint Evaluator (`M1+` Trajectories, 3-Gate Reach, `t_onset`, & `P1`/`Q1` Probes).

Designed to run identically on Kaggle 2x T4, Modal GPU, or local CPU:
  1. Loads the starting `step64000` model ONCE.
  2. Iterates over all saved lightweight MLP-only checkpoints (`checkpoints_mlp/step_*.pt`),
     patching MLP weights in-place via `load_mlp_checkpoint_into_model`.
  3. Computes `M1+` selectivity (`AUROC`, 1,000-resample bootstrap 95% CI, `SMD`,
     `Background AUPRC`) for `N1` top-`k` (`k in {1, 5, 10}`) root neurons AND
     layer/norm-matched random controls across all hops (`root`, `w1`, `wk`, `endpoint`,
     `endpoint_sibling`), plus 3-gate discrete Reach and `t_onset` change-point stats.
  4. Evaluates full checkpoints (`start`, `mid`, `end`) for BOTH:
       - `P1` (real-root properties) & `Q1` (novel synthetic root-only fact) behavioural probes
       - Full-model `M1+` selectivity as an automatic fidelity cross-check against MLP-only
         patching (flagging non-MLP drift if `|AUROC_mlp_only - AUROC_full| > tol`).
  5. Exports structured `eval_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from rg.corpus_builder import BACKFILL_SENTENCE_POOL
from rg.metrics import (
    analyze_trajectory,
    compute_auprc,
    compute_auroc,
    compute_smd,
    evaluate_m1_selectivity,
)
from rg.neuron_screen import extract_target_activations, load_eval_config
from rg.probes import evaluate_behavioural_probes
from rg.train_core import load_mlp_checkpoint_into_model


def _discover_mlp_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted `(step, path)` tuples for all saved MLP-only checkpoints."""
    mlp_dir = run_dir / "checkpoints_mlp"
    if not mlp_dir.exists():
        return []
    found: list[tuple[int, Path]] = []
    for p in sorted(mlp_dir.glob("step_*.pt")):
        m = re.match(r"step_(\d+)\.pt$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda x: x[0])
    return found


def _discover_full_checkpoints(run_dir: Path) -> list[tuple[str, int, Path]]:
    """Return step-ordered `(label, step, path)` tuples for full checkpoints.

    Supports both dense step checkpoints (`step_000000`, `step_000200`, ..., `step_001000`)
    and legacy labeled checkpoints (`start`, `mid`, `end`).
    """
    full_dir = run_dir / "checkpoints_full"
    if not full_dir.exists():
        return []
    order = {"start": 0, "mid": 1, "end": 2}
    found: list[tuple[str, int, Path]] = []
    for sub in full_dir.iterdir():
        if not sub.is_dir():
            continue
        meta_file = sub / "checkpoint_meta.json"
        step = -1
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            step = int(meta.get("step", -1))
        if step < 0:
            m = re.match(r"step_(\d+)$", sub.name)
            if m:
                step = int(m.group(1))
        found.append((sub.name, step, sub))
    found.sort(key=lambda x: (x[1] if x[1] >= 0 else 10**9, order.get(x[0], 99), x[0]))
    return found


def load_background_sentences(
    *,
    bg_jsonl_path: str | Path | None = None,
    pool_size: int = 1000,
) -> list[str]:
    """Load background corpus sentences from cached Pile JSONL, or deterministic fallback pool."""
    if bg_jsonl_path is not None and Path(bg_jsonl_path).exists():
        sents: list[str] = []
        with Path(bg_jsonl_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = str(row.get("text", "")).strip()
                if txt:
                    sents.append(txt)
                if len(sents) >= pool_size:
                    break
        if sents:
            return sents

    # Deterministic offline fallback (e.g., CPU dry runs without Pile cache)
    return [BACKFILL_SENTENCE_POOL[i % len(BACKFILL_SENTENCE_POOL)] for i in range(pool_size)]


def _prepare_background_target_ids(
    tokenizer: Any,
    bg_sentences: Sequence[str],
) -> tuple[list[str], list[list[int]]]:
    """Pick a valid mid-sentence target token ID for each background sentence."""
    clean_texts: list[str] = []
    target_ids: list[list[int]] = []
    for text in bg_sentences:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        pos = min(len(ids) // 2, len(ids) - 1)
        clean_texts.append(text)
        target_ids.append([int(ids[pos])])
    if not clean_texts:
        raise ValueError("No valid background sentences could be tokenized.")
    return clean_texts, target_ids


def _score_model_m1_all_chains(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    root_neurons: dict[str, Any],
    bg_texts: Sequence[str],
    bg_target_ids: Sequence[Sequence[int]],
    k_values: Sequence[int],
    n_resamples: int,
    alpha: float,
    smd_eps: float,
    seed: int,
    batch_size: int,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate `M1+` selectivity on current `model` weights for all chains, hops, and top-k/controls.

    Amortizes Background Corpus extraction across all chains (computed once per checkpoint).
    Returns `(root_neuron_results, control_neuron_results)` nested by `chain_id -> k -> hop`.
    """
    bg_mlp, _ = extract_target_activations(
        model,
        tokenizer,
        bg_texts,
        bg_target_ids,
        extract_residual=False,
        batch_size=batch_size,
        device=device,
    )

    tracked_hops = ("root", "w1", "wk", "endpoint", "endpoint_sibling")
    root_out: dict[str, Any] = {}
    ctrl_out: dict[str, Any] = {}

    for c_idx, chain in enumerate(chains):
        cid = str(chain["chain_id"])
        ceval = eval_probes["chains"][cid]
        rn_entry = root_neurons["chains"][cid]

        # Extract activations once per hop (shared across all k values and controls).
        # For 2-token `spelling` hops, also extract at `subword1` (bridge-stem position).
        hop_pos_mlp: dict[str, np.ndarray] = {}
        hop_neg_mlp: dict[str, np.ndarray] = {}
        eval_hop_keys: list[str] = []
        is_spelling = chain.get("link_family") == "spelling"

        for hop in tracked_hops:
            if hop not in ceval["m1_selectivity"]:
                continue
            hb = ceval["m1_selectivity"][hop]
            h_tok_ids = [int(i) for i in hb["token_ids"]]
            pos_texts = [str(r["text"]) for r in hb["positives"]]
            neg_texts = [str(r["text"]) for r in hb["matched_negatives"]]
            neg_ids = [
                tokenizer.encode(f" {r['control_word']}", add_special_tokens=False)
                for r in hb["matched_negatives"]
            ]
            p_mlp, _ = extract_target_activations(
                model,
                tokenizer,
                pos_texts,
                [h_tok_ids] * len(pos_texts),
                extract_residual=False,
                position="final",
                batch_size=batch_size,
                device=device,
            )
            n_mlp, _ = extract_target_activations(
                model,
                tokenizer,
                neg_texts,
                neg_ids,
                extract_residual=False,
                position="final",
                batch_size=batch_size,
                device=device,
            )
            hop_pos_mlp[hop] = p_mlp
            hop_neg_mlp[hop] = n_mlp
            eval_hop_keys.append(hop)

            if is_spelling and len(h_tok_ids) >= 2:
                sw1_key = f"{hop}_subword1"
                p_sw1, _ = extract_target_activations(
                    model,
                    tokenizer,
                    pos_texts,
                    [h_tok_ids] * len(pos_texts),
                    extract_residual=False,
                    position="subword1",
                    batch_size=batch_size,
                    device=device,
                )
                hop_pos_mlp[sw1_key] = p_sw1
                hop_neg_mlp[sw1_key] = n_mlp
                eval_hop_keys.append(sw1_key)

        def _eval_group(
            neuron_list: Sequence[dict[str, Any]],
            seed_offset: int,
        ) -> dict[str, dict[str, Any]]:
            pairs = [(int(n["layer"]), int(n["neuron_idx"])) for n in neuron_list]
            per_hop: dict[str, dict[str, Any]] = {}
            for h_idx, hop in enumerate(eval_hop_keys):
                if hop not in hop_pos_mlp:
                    continue
                p_mat = np.stack([hop_pos_mlp[hop][:, li, ni] for li, ni in pairs], axis=1)
                n_mat = np.stack([hop_neg_mlp[hop][:, li, ni] for li, ni in pairs], axis=1)
                b_mat = np.stack([bg_mlp[:, li, ni] for li, ni in pairs], axis=1)

                # Z-score each neuron against the checkpoint's neutral background corpus
                # so no single high-variance neuron dominates the k-neuron group mean.
                bg_mean = np.mean(b_mat, axis=0, keepdims=True)
                bg_std = np.std(b_mat, axis=0, keepdims=True)
                low_var = bg_std <= smd_eps
                if np.any(low_var):
                    pooled_std = np.std(np.concatenate([n_mat, b_mat], axis=0), axis=0, keepdims=True)
                    bg_std = np.where(low_var, np.maximum(pooled_std, smd_eps), bg_std)

                p_z = (p_mat - bg_mean) / bg_std
                n_z = (n_mat - bg_mean) / bg_std
                b_z = (b_mat - bg_mean) / bg_std

                p_vec = np.mean(p_z, axis=1)
                n_vec = np.mean(n_z, axis=1)
                b_vec = np.mean(b_z, axis=1)

                m1 = evaluate_m1_selectivity(
                    p_vec,
                    n_vec,
                    b_vec,
                    n_resamples=n_resamples,
                    alpha=alpha,
                    smd_eps=smd_eps,
                    seed=seed + c_idx * 1009 + seed_offset + h_idx * 17,
                )
                per_neuron_aurocs = [
                    float(compute_auroc(p_mat[:, j], n_mat[:, j])) for j in range(len(pairs))
                ]
                per_neuron_smds = [
                    float(compute_smd(p_mat[:, j], n_mat[:, j], eps=smd_eps))
                    for j in range(len(pairs))
                ]
                per_neuron_auprcs = [
                    float(compute_auprc(p_mat[:, j], b_mat[:, j])) for j in range(len(pairs))
                ]
                row = m1.to_dict()
                row["zscored_group_auroc"] = row["auroc"]
                row["mean_per_neuron_auroc"] = round(float(np.mean(per_neuron_aurocs)), 6)
                row["mean_per_neuron_smd"] = round(float(np.mean(per_neuron_smds)), 6)
                row["mean_per_neuron_auprc"] = round(float(np.mean(per_neuron_auprcs)), 6)
                per_hop[hop] = row
            return per_hop

        root_out[cid] = {}
        ctrl_out[cid] = {}
        for k in k_values:
            ks = str(k)
            root_out[cid][ks] = _eval_group(rn_entry["top_k_neurons"][ks], seed_offset=k * 101)
            ctrl_out[cid][ks] = _eval_group(
                rn_entry["random_control_neurons"][ks], seed_offset=5000 + k * 101
            )

    return root_out, ctrl_out


def _annotate_step0_deltas(
    trajectories: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """In-place annotate every trajectory point with `delta_* = metric(t) - metric(0)`."""
    for cid in trajectories:
        for ks in trajectories[cid]:
            for hop, rows in trajectories[cid][ks].items():
                if not rows:
                    continue
                base = rows[0]
                base_auroc = float(base["auroc"])
                base_smd = float(base["smd"])
                base_pn_auroc = float(base.get("mean_per_neuron_auroc", base_auroc))
                base_auprc = float(base["background_auprc"])
                for r in rows:
                    r["delta_auroc"] = round(float(r["auroc"]) - base_auroc, 6)
                    r["delta_smd"] = round(float(r["smd"]) - base_smd, 6)
                    r["delta_mean_per_neuron_auroc"] = round(
                        float(r.get("mean_per_neuron_auroc", r["auroc"])) - base_pn_auroc, 6
                    )
                    r["delta_background_auprc"] = round(
                        float(r["background_auprc"]) - base_auprc, 6
                    )


def evaluate_run_checkpoints(
    *,
    run_dir: str | Path,
    base_model: torch.nn.Module | None,
    tokenizer: Any,
    chains: Sequence[dict[str, Any]],
    eval_probes: dict[str, Any],
    root_neurons: dict[str, Any],
    eval_config: dict[str, Any],
    bg_jsonl_path: str | Path | None = None,
    output_path: str | Path | None = None,
    device: str | None = None,
    full_model_loader: Any | None = None,
    mlp_vs_full_auroc_tol: float = 0.10,
) -> dict[str, Any]:
    """Evaluate dense full checkpoints (preferred) or legacy MLP-only + full checkpoints.

    When `checkpoints_mlp` is empty and dense `checkpoints_full` exist (`step_000000`,
    `step_000200`, ..., `step_001000`), evaluates BOTH `M1+` and `P1`/`Q1` directly on
    every full checkpoint with zero patching divergence.
    """
    run_path = Path(run_dir)
    seed = int(eval_config.get("seed", 42))
    scr_cfg = eval_config.get("screening", {})
    met_cfg = eval_config.get("metrics", {})
    probe_cfg = eval_config.get("probes", {})

    k_values = sorted(int(k) for k in scr_cfg.get("k_values", [1, 5, 10]))
    primary_k = str(max(k_values))
    n_resamples = int(met_cfg.get("bootstrap_resamples", 1000))
    alpha = float(met_cfg.get("bootstrap_alpha", 0.05))
    auroc_thresh = float(met_cfg.get("discrete_auroc_threshold", 0.75))
    min_delta_auroc = float(met_cfg.get("min_delta_auroc", 0.15))
    persistence = int(met_cfg.get("persistence_checkpoints", 2))
    bg_pool_size = int(met_cfg.get("background_pool_size", 1000))
    smd_eps = float(met_cfg.get("smd_eps", 1e-8))
    batch_size = int(probe_cfg.get("batch_size", scr_cfg.get("batch_size", 32)))
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    bg_raw = load_background_sentences(bg_jsonl_path=bg_jsonl_path, pool_size=bg_pool_size)
    bg_texts, bg_target_ids = _prepare_background_target_ids(tokenizer, bg_raw)

    mlp_ckpts = _discover_mlp_checkpoints(run_path)
    full_ckpts = _discover_full_checkpoints(run_path)

    if not mlp_ckpts and not full_ckpts:
        raise FileNotFoundError(
            f"No MLP or full checkpoints found under {run_path}/checkpoints_mlp or checkpoints_full."
        )

    use_full_as_primary = len(mlp_ckpts) == 0 and len(full_ckpts) > 0
    trajectory_source = "full_checkpoints" if use_full_as_primary else "mlp_only_checkpoints"

    mlp_steps: list[int] = []
    full_steps: list[int] = []
    # Nested trajectories: chain_id -> k_str -> hop -> list[dict]
    m1_trajectories: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        str(c["chain_id"]): {str(k): {} for k in k_values} for c in chains
    }
    ctrl_trajectories: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        str(c["chain_id"]): {str(k): {} for k in k_values} for c in chains
    }

    # 1. Optional legacy MLP-only checkpoint sweep
    if mlp_ckpts:
        if base_model is None:
            raise ValueError("base_model is required when evaluating MLP-only checkpoints.")
        base_model.eval()
        base_model.to(torch.device(target_device))

        for step, ckpt_path in mlp_ckpts:
            load_mlp_checkpoint_into_model(base_model, ckpt_path)
            root_res, ctrl_res = _score_model_m1_all_chains(
                model=base_model,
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
                seed=seed + step,
                batch_size=batch_size,
                device=target_device,
            )
            mlp_steps.append(step)
            for cid in root_res:
                for ks in root_res[cid]:
                    for hop, metrics_dict in root_res[cid][ks].items():
                        m1_trajectories[cid][ks].setdefault(hop, []).append(
                            {"step": step, **metrics_dict}
                        )
                    for hop, metrics_dict in ctrl_res[cid][ks].items():
                        ctrl_trajectories[cid][ks].setdefault(hop, []).append(
                            {"step": step, **metrics_dict}
                        )

    # 2. Full checkpoints: P1/Q1 behavioural probes + full-model M1+ (primary when dense full)
    behavioural_probes: dict[str, Any] = {}
    full_model_m1: dict[str, Any] = {}
    mlp_vs_full_fidelity: dict[str, Any] = {}

    if full_model_loader is None:
        from transformers import AutoModelForCausalLM

        def _default_loader(path: Path) -> torch.nn.Module:
            dtype = torch.bfloat16 if target_device == "cuda" else torch.float32
            return AutoModelForCausalLM.from_pretrained(path, dtype=dtype)

        full_model_loader = _default_loader

    step_to_mlp_idx = {s: idx for idx, s in enumerate(mlp_steps)}

    for label, step, ckpt_dir in full_ckpts:
        full_model = full_model_loader(ckpt_dir)
        full_model.eval()
        full_model.to(torch.device(target_device))
        full_steps.append(int(step))

        beh = evaluate_behavioural_probes(
            full_model,
            tokenizer,
            eval_probes,
            batch_size=batch_size,
            device=target_device,
        )
        behavioural_probes[label] = {
            "step": int(step),
            "chains": {
                cid: {
                    "link_family": cdata["link_family"],
                    "p1_by_role": cdata["p1"]["by_role"],
                    "q1_by_role": cdata["q1"]["by_role"],
                }
                for cid, cdata in beh.items()
            },
        }

        f_root, f_ctrl = _score_model_m1_all_chains(
            model=full_model,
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
            seed=seed + max(step, 0) + (0 if use_full_as_primary else 9999),
            batch_size=batch_size,
            device=target_device,
        )
        full_model_m1[label] = {
            "step": int(step),
            "root_neurons": f_root,
            "random_controls": f_ctrl,
        }

        if use_full_as_primary:
            for cid in f_root:
                for ks in f_root[cid]:
                    for hop, metrics_dict in f_root[cid][ks].items():
                        m1_trajectories[cid][ks].setdefault(hop, []).append(
                            {"step": int(step), **metrics_dict}
                        )
                    for hop, metrics_dict in f_ctrl[cid][ks].items():
                        ctrl_trajectories[cid][ks].setdefault(hop, []).append(
                            {"step": int(step), **metrics_dict}
                        )
        elif step in step_to_mlp_idx:
            # Cross-check MLP-only patched M1+ vs Full-model M1+ at matching step
            m_idx = step_to_mlp_idx[step]
            diffs: list[dict[str, Any]] = []
            max_abs_diff = 0.0
            for c in chains:
                cid = str(c["chain_id"])
                for hop, full_metrics in f_root[cid][primary_k].items():
                    mlp_metrics = m1_trajectories[cid][primary_k][hop][m_idx]
                    abs_diff = abs(float(mlp_metrics["auroc"]) - float(full_metrics["auroc"]))
                    max_abs_diff = max(max_abs_diff, abs_diff)
                    diffs.append(
                        {
                            "chain_id": cid,
                            "hop": hop,
                            "mlp_only_auroc": mlp_metrics["auroc"],
                            "full_model_auroc": full_metrics["auroc"],
                            "abs_auroc_diff": round(abs_diff, 6),
                        }
                    )
            mlp_vs_full_fidelity[label] = {
                "step": int(step),
                "k": int(primary_k),
                "tolerance": float(mlp_vs_full_auroc_tol),
                "max_abs_auroc_diff": round(max_abs_diff, 6),
                "drift_divergence_flagged": bool(max_abs_diff > mlp_vs_full_auroc_tol),
                "comparisons": diffs,
            }

        del full_model
        if target_device == "cuda":
            torch.cuda.empty_cache()

    # 3. Annotate step-0 deltas (`delta_auroc`, `delta_smd`, `delta_mean_per_neuron_auroc`, `delta_background_auprc`)
    _annotate_step0_deltas(m1_trajectories)
    _annotate_step0_deltas(ctrl_trajectories)

    # 4. Trajectory analysis (3-gate discrete Reach with step-0 gain gate + continuous t_onset)
    primary_steps = full_steps if use_full_as_primary else mlp_steps
    trajectory_analysis: dict[str, Any] = {}
    if len(primary_steps) >= 3:
        for c in chains:
            cid = str(c["chain_id"])
            trajectory_analysis[cid] = {}
            for k in k_values:
                ks = str(k)
                ta_entry: dict[str, Any] = {
                    "root_neurons": analyze_trajectory(
                        primary_steps,
                        m1_trajectories[cid][ks],
                        hop_order=("w1", "wk", "endpoint"),
                        auroc_threshold=auroc_thresh,
                        min_delta_auroc=min_delta_auroc,
                        persistence_checkpoints=persistence,
                    ),
                    "random_controls": analyze_trajectory(
                        primary_steps,
                        ctrl_trajectories[cid][ks],
                        hop_order=("w1", "wk", "endpoint"),
                        auroc_threshold=auroc_thresh,
                        min_delta_auroc=min_delta_auroc,
                        persistence_checkpoints=persistence,
                    ),
                }
                if all(
                    f"{h}_subword1" in m1_trajectories[cid][ks]
                    for h in ("w1", "wk", "endpoint")
                ):
                    sw1_order = ("w1_subword1", "wk_subword1", "endpoint_subword1")
                    ta_entry["root_neurons_subword1"] = analyze_trajectory(
                        primary_steps,
                        m1_trajectories[cid][ks],
                        hop_order=sw1_order,
                        auroc_threshold=auroc_thresh,
                        min_delta_auroc=min_delta_auroc,
                        persistence_checkpoints=persistence,
                    )
                    ta_entry["random_controls_subword1"] = analyze_trajectory(
                        primary_steps,
                        ctrl_trajectories[cid][ks],
                        hop_order=sw1_order,
                        auroc_threshold=auroc_thresh,
                        min_delta_auroc=min_delta_auroc,
                        persistence_checkpoints=persistence,
                    )
                trajectory_analysis[cid][ks] = ta_entry

    run_config_path = run_path / "run_config.json"
    run_meta = (
        json.loads(run_config_path.read_text(encoding="utf-8")) if run_config_path.exists() else {}
    )

    summary = {
        "run_dir": str(run_path),
        "run_config": run_meta,
        "model_id": eval_config.get("model_id"),
        "revision": eval_config.get("revision"),
        "seed": seed,
        "k_values": k_values,
        "trajectory_source": trajectory_source,
        "checkpoint_steps": primary_steps,
        "mlp_checkpoint_steps": mlp_steps,
        "full_checkpoint_steps": full_steps,
        "full_checkpoints": [{"label": lbl, "step": st} for lbl, st, _p in full_ckpts],
        "background_sentences_used": len(bg_texts),
        "m1_trajectories": m1_trajectories,
        "control_trajectories": ctrl_trajectories,
        "trajectory_analysis": trajectory_analysis,
        "behavioural_probes": behavioural_probes,
        "full_model_m1": full_model_m1,
        "mlp_vs_full_fidelity": mlp_vs_full_fidelity,
    }

    out = Path(output_path) if output_path is not None else run_path / "eval_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to evaluate all checkpoints of a training run."""
    parser = argparse.ArgumentParser(description="Evaluate Stage 0 Pilot MLP + Full checkpoints.")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to training run directory.")
    parser.add_argument(
        "--eval-config",
        type=str,
        default="configs/eval_pilot.yaml",
        help="Path to eval_pilot.yaml.",
    )
    parser.add_argument(
        "--bg-jsonl",
        type=str,
        default=None,
        help="Optional path to cached Pile bg_sentences.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output eval_summary.json path (defaults to <run-dir>/eval_summary.json).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override ('cuda' or 'cpu').",
    )
    args = parser.parse_args(argv)

    cfg = load_eval_config(args.eval_config)
    chains = json.loads(Path(cfg["chains_path"]).read_text(encoding="utf-8"))
    eval_probes = json.loads(Path(cfg["eval_probes_path"]).read_text(encoding="utf-8"))
    rn_path = Path(cfg.get("output_dir", "artifacts")) / "root_neurons_pilot.json"
    root_neurons = json.loads(rn_path.read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_kwargs: dict[str, Any] = {}
    if cfg.get("revision") is not None:
        load_kwargs["revision"] = cfg["revision"]
    target_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if target_device == "cuda" else torch.float32

    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], local_files_only=True, **load_kwargs)
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], dtype=dtype, local_files_only=True, **load_kwargs
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"], dtype=dtype, **load_kwargs
        )

    out_path = Path(args.output) if args.output else Path(args.run_dir) / "eval_summary.json"
    summary = evaluate_run_checkpoints(
        run_dir=args.run_dir,
        base_model=base_model,
        tokenizer=tokenizer,
        chains=chains,
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        eval_config=cfg,
        bg_jsonl_path=args.bg_jsonl,
        output_path=out_path,
        device=target_device,
    )
    print(f"\nExported checkpoint evaluation summary -> {out_path}")
    for lbl, fid in summary["mlp_vs_full_fidelity"].items():
        print(
            f"  [Fidelity {lbl} @ step {fid['step']}] max_abs_auroc_diff={fid['max_abs_auroc_diff']:.4f} "
            f"(drift_flagged={fid['drift_divergence_flagged']})"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
