#!/usr/bin/env python3
"""Compile complete ICML 2027 Phase 1.5 + Phase 2 Statistical Suite & Execution Report.

Reads all persisted JSON artifacts across Stage 3A/4A/4C, Phase 1, Phase 1.5, and
Phase 2 Waves 1-5 (98/98 runs complete), computes exact paired chain-level inference
via `rg.stats_suite` (BCa 95% CIs, exact Wilcoxon p, Cohen's d_z, two-level
hierarchical chain/seed bootstrap + variance decomposition, stratified-by-batch
pooling across 36 chains, Page's L monotonic trend on both GELU and SwiGLU scaling
ladders, Holm-Bonferroni FWER, and BH-FDR q-values).

Outputs:
  - `results/icml_rev_v1/phase2_summary.json`
  - `results/icml_rev_v1/PHASE2_EXECUTION_REPORT.md`
  - Updates `artifacts/paper_stats/master_tables.json` (preserving backups untouched)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rg.stats_suite import (
    benjamini_hochberg,
    build_master_statistics,
    hierarchical_chain_seed_bootstrap,
    holm_bonferroni,
    pages_l_monotonic_trend,
    paired_chain_stats,
    render_master_tables_markdown,
    stratified_paired_chain_stats,
)

ROOT = Path(".")
REV_DIR = ROOT / "results" / "icml_rev_v1"
P15_DIR = REV_DIR / "phase1_5"
P2_DIR = REV_DIR / "phase2"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _family_cids(chains_meta: list[dict[str, Any]], family: str) -> list[str]:
    if family == "active":
        return [c["chain_id"] for c in chains_meta if c["link_family"] in ("taxonomic", "spelling")]
    if family == "all":
        return [c["chain_id"] for c in chains_meta]
    return [c["chain_id"] for c in chains_meta if c["link_family"] == family]


def _extract_eval_metrics(eval_path: Path, chains_meta: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Extract per-chain final-step Q1, P1, and step-0-subtracted ΔAUROC metrics."""
    d = _load_json(eval_path)
    steps = sorted(d["behavioural_probes"].keys())
    final_step_key = steps[-1]
    beh = d["behavioural_probes"][final_step_key]["chains"]
    m1 = d["m1_trajectories"]

    out: dict[str, dict[str, float]] = {}
    for c in chains_meta:
        cid = c["chain_id"]
        if cid not in beh or cid not in m1:
            continue
        b = beh[cid]
        m = m1[cid]["5"]
        row: dict[str, float] = {
            "q1_ep": float(b["q1_by_role"]["endpoint"]["mean_delta_log_p"]),
            "q1_ep_sib": float(b["q1_by_role"]["endpoint_sibling"]["mean_delta_log_p"]),
            "q1_root": float(b["q1_by_role"]["root"]["mean_delta_log_p"]),
            "p1_ep": float(b["p1_by_role"]["endpoint"]["mean_delta_log_p"]),
            "p1_ep_sib": float(b["p1_by_role"]["endpoint_sibling"]["mean_delta_log_p"]),
            "p1_root": float(b["p1_by_role"]["root"]["mean_delta_log_p"]),
        }
        for hop in ("w1", "wk", "endpoint", "endpoint_sibling"):
            if hop in m and len(m[hop]) >= 2:
                row[f"{hop}_dAUC"] = float(m[hop][-1]["auroc"]) - float(m[hop][0]["auroc"])
                row[f"{hop}_final_AUC"] = float(m[hop][-1]["auroc"])
            else:
                row[f"{hop}_dAUC"] = 0.0
                row[f"{hop}_final_AUC"] = 0.5
        out[cid] = row
    return out


def _load_seeds(paths_by_seed: dict[int, Path], chains_meta: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, float]]]:
    out: dict[int, dict[str, dict[str, float]]] = {}
    for seed, p in sorted(paths_by_seed.items()):
        if not p.exists():
            raise FileNotFoundError(f"Missing expected eval artifact: {p}")
        out[seed] = _extract_eval_metrics(p, chains_meta)
    return out


def _avg_across_seeds(per_seed: dict[int, dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    seeds = sorted(per_seed.keys())
    cids = sorted(per_seed[seeds[0]].keys())
    keys = list(per_seed[seeds[0]][cids[0]].keys())
    return {
        cid: {k: float(np.mean([per_seed[s][cid][k] for s in seeds if cid in per_seed[s]])) for k in keys}
        for cid in cids
    }


def _paired_contrast(
    seeds_a: dict[int, dict[str, dict[str, float]]],
    seeds_b: dict[int, dict[str, dict[str, float]]],
    chains_meta: list[dict[str, Any]],
    family: str,
    metric: str,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired chain-level stats on seed-averaged diffs + hierarchical seed/chain decomposition."""
    common_seeds = sorted(set(seeds_a.keys()) & set(seeds_b.keys()))
    cids = [
        cid for cid in _family_cids(chains_meta, family)
        if all(cid in seeds_a[s] and cid in seeds_b[s] for s in common_seeds)
    ]
    mat_sc = [[seeds_a[s][cid][metric] - seeds_b[s][cid][metric] for cid in cids] for s in common_seeds]
    avg_diffs = [float(np.mean([mat_sc[si][ci] for si in range(len(common_seeds))])) for ci in range(len(cids))]
    mean_a = float(np.mean([seeds_a[s][cid][metric] for s in common_seeds for cid in cids]))
    mean_b = float(np.mean([seeds_b[s][cid][metric] for s in common_seeds for cid in cids]))

    st = paired_chain_stats(avg_diffs, n_resamples=10000, seed=seed)
    st["mean_a"] = round(mean_a, 6)
    st["mean_b"] = round(mean_b, 6)
    st["n_seeds"] = len(common_seeds)
    st["seeds"] = common_seeds
    if len(common_seeds) >= 2 and len(cids) >= 2:
        st["hierarchical"] = hierarchical_chain_seed_bootstrap(mat_sc, n_resamples=5000, seed=seed + 1000)
    return st


def _extract_level7_stats(
    l7_paths_by_seed: dict[int, Path],
    chains_meta: list[dict[str, Any]],
    *,
    has_7b: bool,
) -> dict[str, Any]:
    """Aggregate Level 7A (mean vs zero ablation), 7B (patching & steering), and 7C (component swaps)."""
    seeds = sorted(l7_paths_by_seed.keys())
    loaded = {s: _load_json(p)["per_seed"][str(s)] for s, p in l7_paths_by_seed.items()}
    out: dict[str, Any] = {"seeds": seeds, "module_7a": {}, "module_7c": {}}

    # Module 7A: k=10 q1_pure_attr & p1_pretrain zero/mean net ablation on endpoint
    for nset in ("q1_pure_attr", "p1_pretrain"):
        out["module_7a"][nset] = {}
        for fam in ("taxonomic", "spelling", "active", "context"):
            cids = _family_cids(chains_meta, fam)
            out["module_7a"][nset][fam] = {}
            for k_str in ("5", "10", "20"):
                z_q1, m_q1, z_p1, m_p1 = [], [], [], []
                for cid in cids:
                    zq1_s, mq1_s, zp1_s, mp1_s = [], [], [], []
                    for s in seeds:
                        entry = loaded[s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["full_chain"][cid]["by_k"][k_str]
                        zq1_s.append(float(entry["q1"]["endpoint"]["zero_net"]))
                        mq1_s.append(float(entry["q1"]["endpoint"]["mean_net"]))
                        zp1_s.append(float(entry["p1"]["endpoint"]["zero_net"]))
                        mp1_s.append(float(entry["p1"]["endpoint"]["mean_net"]))
                    z_q1.append(float(np.mean(zq1_s)))
                    m_q1.append(float(np.mean(mq1_s)))
                    z_p1.append(float(np.mean(zp1_s)))
                    m_p1.append(float(np.mean(mp1_s)))
                out["module_7a"][nset][fam][f"k{k_str}"] = {
                    "zero_net_q1": paired_chain_stats(z_q1, n_resamples=10000, seed=701),
                    "mean_net_q1": paired_chain_stats(m_q1, n_resamples=10000, seed=702),
                    "zero_net_p1": paired_chain_stats(z_p1, n_resamples=10000, seed=703),
                    "mean_net_p1": paired_chain_stats(m_p1, n_resamples=10000, seed=704),
                }

    # Module 7B: FC -> MK activation patching & directional steering
    if has_7b:
        out["module_7b_masked"] = {"activation_patching": {}, "directional_steering": {}}
        for nset in ("q1_pure_attr", "p1_pretrain"):
            out["module_7b_masked"]["activation_patching"][nset] = {}
            out["module_7b_masked"]["directional_steering"][nset] = {}
            for fam in ("taxonomic", "spelling", "active", "context"):
                cids = _family_cids(chains_meta, fam)
                out["module_7b_masked"]["activation_patching"][nset][fam] = {}
                for k_str in ("5", "10", "20"):
                    net_q1, root_q1, ctrl_q1, gap_q1, net_p1 = [], [], [], [], []
                    for cid in cids:
                        nq1_s, rq1_s, cq1_s, gq1_s, np1_s = [], [], [], [], []
                        for s in seeds:
                            ap = loaded[s]["module_7b_masked"]["activation_patching"][nset]["per_chain"][cid]["by_k"][k_str]
                            nq1_s.append(float(ap["q1"]["net_patch_lift"]))
                            rq1_s.append(float(ap["q1"]["root_patch_lift"]))
                            cq1_s.append(float(ap["q1"]["ctrl_patch_lift"]))
                            gq1_s.append(float(ap["q1"]["gap_donor_minus_recip"]))
                            np1_s.append(float(ap["p1"]["net_patch_lift"]))
                        net_q1.append(float(np.mean(nq1_s)))
                        root_q1.append(float(np.mean(rq1_s)))
                        ctrl_q1.append(float(np.mean(cq1_s)))
                        gap_q1.append(float(np.mean(gq1_s)))
                        net_p1.append(float(np.mean(np1_s)))
                    mean_gap = float(np.mean(gap_q1))
                    mean_net = float(np.mean(net_q1))
                    out["module_7b_masked"]["activation_patching"][nset][fam][f"k{k_str}"] = {
                        "net_patch_q1": paired_chain_stats(net_q1, n_resamples=10000, seed=710),
                        "root_patch_q1_mean": round(float(np.mean(root_q1)), 6),
                        "ctrl_patch_q1_mean": round(float(np.mean(ctrl_q1)), 6),
                        "gap_fc_minus_mk_q1_mean": round(mean_gap, 6),
                        "recovery_frac_q1": round(mean_net / mean_gap, 4) if abs(mean_gap) > 1e-6 else 0.0,
                        "net_patch_p1": paired_chain_stats(net_p1, n_resamples=10000, seed=711),
                    }
                out["module_7b_masked"]["directional_steering"][nset][fam] = {}
                for k_str in ("5", "10", "20"):
                    out["module_7b_masked"]["directional_steering"][nset][fam][f"k{k_str}"] = {}
                    for alpha_str in ("0.5", "1.0", "2.0"):
                        st_q1, st_p1 = [], []
                        for cid in cids:
                            sq1_s, sp1_s = [], []
                            for s in seeds:
                                ds = loaded[s]["module_7b_masked"]["directional_steering"][nset]["per_chain"][cid]["by_k"][k_str][alpha_str]
                                sq1_s.append(float(ds["q1"]["net_steer_lift"]))
                                sp1_s.append(float(ds["p1"]["net_steer_lift"]))
                            st_q1.append(float(np.mean(sq1_s)))
                            st_p1.append(float(np.mean(sp1_s)))
                        out["module_7b_masked"]["directional_steering"][nset][fam][f"k{k_str}"][f"alpha_{alpha_str}"] = {
                            "net_steer_q1": paired_chain_stats(st_q1, n_resamples=10000, seed=720),
                            "net_steer_p1": paired_chain_stats(st_p1, n_resamples=10000, seed=721),
                        }

    # Module 7C: 18-chain MLP-only vs Upstream-only component swap (k=5, endpoint)
    for fam in ("taxonomic", "spelling", "active", "context"):
        cids = _family_cids(chains_meta, fam)
        d_mlp, d_up, d_full, d_int = [], [], [], []
        for cid in cids:
            m_s, u_s, f_s, i_s = [], [], [], []
            for s in seeds:
                ep = loaded[s]["module_7c"]["decomposition"][cid]["by_k"]["5"]["endpoint"]
                m_s.append(float(ep["delta_mlp_only_auroc"]))
                u_s.append(float(ep["delta_upstream_only_auroc"]))
                f_s.append(float(ep["delta_full_auroc"]))
                i_s.append(float(ep["interaction_auroc"]))
            d_mlp.append(float(np.mean(m_s)))
            d_up.append(float(np.mean(u_s)))
            d_full.append(float(np.mean(f_s)))
            d_int.append(float(np.mean(i_s)))
        out["module_7c"][fam] = {
            "delta_mlp_only_auroc": paired_chain_stats(d_mlp, n_resamples=10000, seed=730),
            "delta_upstream_only_auroc": paired_chain_stats(d_up, n_resamples=10000, seed=731),
            "delta_full_auroc": paired_chain_stats(d_full, n_resamples=10000, seed=732),
            "interaction_auroc": paired_chain_stats(d_int, n_resamples=10000, seed=733),
        }

    return out


def _fmt_stat(st: dict[str, Any], digits: int = 3) -> str:
    m = st["mean"]
    lo, hi = st.get("bca_ci_low", st["ci_low"]), st.get("bca_ci_high", st["ci_high"])
    p = st["wilcoxon_p"]
    return f"`{m:+.{digits}f}` (`[{lo:+.{digits}f}, {hi:+.{digits}f}]`, `p={p:.4f}`)"


def _fmt_stat_q(st: dict[str, Any], digits: int = 3) -> str:
    m = st["mean"]
    lo, hi = st.get("bca_ci_low", st["ci_low"]), st.get("bca_ci_high", st["ci_high"])
    p = st["wilcoxon_p"]
    extras = []
    if "holm_p" in st:
        extras.append(f"p_H={st['holm_p']:.4f}")
    if "bh_q" in st:
        extras.append(f"q={st['bh_q']:.4f}")
    ex = (", " + ", ".join(extras)) if extras else ""
    return f"`{m:+.{digits}f}` (`[{lo:+.{digits}f}, {hi:+.{digits}f}]`, `p={p:.4f}`{ex})"


def build_phase2_report() -> dict[str, Any]:
    pythia_chains = _load_json(ROOT / "artifacts/v3_1_pythia160m_disjoint/chains_pilot.json")
    smol_b1_chains = _load_json(ROOT / "artifacts/v4_1_smollm2_disjoint/chains_pilot.json")
    smol_b2_chains = _load_json(ROOT / "artifacts/v4_1_smollm2_batch2/chains_pilot.json")
    t1_chains = _load_json(ROOT / "artifacts/icml_rev_v1_5/pythia_pure_t1/chains_pilot.json")
    t2_chains = _load_json(ROOT / "artifacts/icml_rev_v1_5/pythia_pure_t2/chains_pilot.json")

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "waves_completed": "Waves 1-5 (98/98 runs, 100% complete)",
        "wave6_olmo2_status": "Skipped (Option 28B fallback; Waves 1-5 complete across 4 Modal accounts)",
        "modal_spend_summary": {
            "phase1_5_bridge_guneesh0601_dec30": 16.14,
            "phase2_dec31_guneesh_g": 39.67,
            "phase2_dec31_guneesh0601": 12.13,
            "phase2_jan1_guneesh_g": 45.12,
            "phase2_jan1_guneesh0601": 29.15,
            "phase2_jan1_abcoikcns": 29.86,
            "phase2_jan1_anshultripathi002": 29.83,
            "total_phase2_compute_usd": round(39.67 + 12.13 + 45.12 + 29.15 + 29.86 + 29.83, 2),
        },
    }

    # =========================================================================
    # 1. 3-SEED PARITY (Pythia-160M, SmolLM2-360M, SmolLM2-1.7B: s42, s137, s2025)
    # =========================================================================
    core_3seed_paths = {
        "pythia_160m": {
            "chains": pythia_chains,
            "FC": {
                42: ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000_eval_summary.json",
                137: ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s137_steps2000_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_pythia-160m_separate_full_chain_mix5pct_E1_s2025_steps2000_eval_summary.json",
            },
            "MK": {
                42: ROOT / "artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_masked_mix5pct_E1_s42_steps2000_eval_summary.json",
                137: ROOT / "artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_masked_mix5pct_E1_s137_steps2000_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_pythia-160m_separate_masked_mix5pct_E1_s2025_steps2000_eval_summary.json",
            },
            "CS": {
                42: ROOT / "artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_close_swap_mix5pct_E1_s42_steps2000_eval_summary.json",
                137: ROOT / "artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_close_swap_mix5pct_E1_s137_steps2000_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_pythia-160m_separate_close_swap_mix5pct_E1_s2025_steps2000_eval_summary.json",
            },
            "UF": {
                42: ROOT / "artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_unrelated_filler_mix5pct_E1_s42_steps2000_eval_summary.json",
                137: ROOT / "artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_unrelated_filler_mix5pct_E1_s137_steps2000_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_pythia-160m_separate_unrelated_filler_mix5pct_E1_s2025_steps2000_eval_summary.json",
            },
        },
        "smollm2_360m": {
            "chains": smol_b1_chains,
            "FC": {
                42: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_eval_summary.json",
                137: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_smollm2-360m_separate_full_chain_mix6pct_E1_s2025_steps2500_eval_summary.json",
            },
            "MK": {
                42: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_masked_mix6pct_E1_s42_steps2500_eval_summary.json",
                137: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_masked_mix6pct_E1_s137_steps2500_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_smollm2-360m_separate_masked_mix6pct_E1_s2025_steps2500_eval_summary.json",
            },
            "CS": {
                42: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_close_swap_mix6pct_E1_s42_steps2500_eval_summary.json",
                137: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_close_swap_mix6pct_E1_s137_steps2500_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_smollm2-360m_separate_close_swap_mix6pct_E1_s2025_steps2500_eval_summary.json",
            },
            "UF": {
                42: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_unrelated_filler_mix6pct_E1_s42_steps2500_eval_summary.json",
                137: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_unrelated_filler_mix6pct_E1_s137_steps2500_eval_summary.json",
                2025: P15_DIR / "job2_parity_l8/p15_smollm2-360m_separate_unrelated_filler_mix6pct_E1_s2025_steps2500_eval_summary.json",
            },
        },
        "smollm2_1_7b": {
            "chains": smol_b1_chains,
            "FC": {
                42: ROOT / "artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_full_chain_mix6pct_E1_s42_steps2000_eval_summary.json",
                137: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_full_chain_mix6pct_E1_s137_steps2000_eval_summary.json",
                2025: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_full_chain_mix6pct_E1_s2025_steps2000_eval_summary.json",
            },
            "MK": {
                42: ROOT / "artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_masked_mix6pct_E1_s42_steps2000_eval_summary.json",
                137: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_masked_mix6pct_E1_s137_steps2000_eval_summary.json",
                2025: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_masked_mix6pct_E1_s2025_steps2000_eval_summary.json",
            },
            "CS": {
                42: ROOT / "artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_close_swap_mix6pct_E1_s42_steps2000_eval_summary.json",
                137: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_close_swap_mix6pct_E1_s137_steps2000_eval_summary.json",
                2025: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_close_swap_mix6pct_E1_s2025_steps2000_eval_summary.json",
            },
            "UF": {
                42: ROOT / "artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_unrelated_filler_mix6pct_E1_s42_steps2000_eval_summary.json",
                137: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_unrelated_filler_mix6pct_E1_s137_steps2000_eval_summary.json",
                2025: P2_DIR / "wave2_smollm2_1_7b/p2_smollm2-1.7b_separate_unrelated_filler_mix6pct_E1_s2025_steps2000_eval_summary.json",
            },
        },
    }

    loaded_core: dict[str, dict[str, dict[int, dict[str, dict[str, float]]]]] = {}
    core_3seed_stats: dict[str, Any] = {}
    primary_confirmatory_refs: list[tuple[str, dict[str, Any]]] = []

    for mkey, spec in core_3seed_paths.items():
        cmeta = spec["chains"]
        loaded_core[mkey] = {c: _load_seeds(spec[c], cmeta) for c in ("FC", "MK", "CS", "UF")}
        core_3seed_stats[mkey] = {}
        for fam in ("taxonomic", "spelling", "active", "context"):
            entry = {
                "q1_fc_minus_mk": _paired_contrast(loaded_core[mkey]["FC"], loaded_core[mkey]["MK"], cmeta, fam, "q1_ep", seed=101),
                "q1_fc_minus_uf": _paired_contrast(loaded_core[mkey]["FC"], loaded_core[mkey]["UF"], cmeta, fam, "q1_ep", seed=102),
                "p1_fc_minus_mk": _paired_contrast(loaded_core[mkey]["FC"], loaded_core[mkey]["MK"], cmeta, fam, "p1_ep", seed=103),
                "ep_dAUC_fc_minus_mk": _paired_contrast(loaded_core[mkey]["FC"], loaded_core[mkey]["MK"], cmeta, fam, "endpoint_dAUC", seed=104),
                "ep_sib_dAUC_cs_minus_mk": _paired_contrast(loaded_core[mkey]["CS"], loaded_core[mkey]["MK"], cmeta, fam, "endpoint_sibling_dAUC", seed=105),
            }
            core_3seed_stats[mkey][fam] = entry
            if fam == "active":
                for cname in ("q1_fc_minus_mk", "q1_fc_minus_uf", "p1_fc_minus_mk", "ep_dAUC_fc_minus_mk", "ep_sib_dAUC_cs_minus_mk"):
                    primary_confirmatory_refs.append((f"{mkey}:active:{cname}", entry[cname]))

    # Apply Holm-Bonferroni & BH-FDR across the 15 Primary Confirmatory 3-seed contrasts
    pvals = [ref["wilcoxon_p"] for _, ref in primary_confirmatory_refs]
    h_adj = holm_bonferroni(pvals)
    q_adj = benjamini_hochberg(pvals)
    for (_, ref), hp, bq in zip(primary_confirmatory_refs, h_adj, q_adj):
        ref["holm_p"] = hp
        ref["bh_q"] = bq
    summary["core_3seed_parity"] = core_3seed_stats

    # =========================================================================
    # 2. PHASE 1.5 JOB 1 — WITHIN-MODEL PURE T1 vs PURE T2 GATING (Pythia-160M)
    # =========================================================================
    t1_t2_stats: dict[str, Any] = {}
    for tier, tag, cmeta in [("pure_t1", "p15t1", t1_chains), ("pure_t2", "p15t2", t2_chains)]:
        unb = _load_seeds(
            {s: P15_DIR / f"job1_t1_t2/{tag}_pythia-160m_separate_full_chain_mix3pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)},
            cmeta,
        )
        emb = _load_seeds(
            {s: P15_DIR / f"job1_t1_t2/{tag}_pythia-160m_separate_full_chain_mix3pct_E1_s{s}_steps2000_gate_embed_only_eval_summary.json" for s in (42, 137)},
            cmeta,
        )
        att = _load_seeds(
            {s: P15_DIR / f"job1_t1_t2/{tag}_pythia-160m_separate_full_chain_mix3pct_E1_s{s}_steps2000_gate_attn_only_eval_summary.json" for s in (42, 137)},
            cmeta,
        )
        t1_t2_stats[tier] = {}
        for fam in ("taxonomic",):
            t1_t2_stats[tier][fam] = {
                "embed_minus_unblocked_q1": _paired_contrast(emb, unb, cmeta, fam, "q1_ep", seed=201),
                "attn_minus_unblocked_q1": _paired_contrast(att, unb, cmeta, fam, "q1_ep", seed=202),
                "embed_minus_attn_q1": _paired_contrast(emb, att, cmeta, fam, "q1_ep", seed=203),
                "embed_minus_unblocked_ep_dAUC": _paired_contrast(emb, unb, cmeta, fam, "endpoint_dAUC", seed=204),
                "attn_minus_unblocked_ep_dAUC": _paired_contrast(att, unb, cmeta, fam, "endpoint_dAUC", seed=205),
            }
    summary["phase1_5_job1_pure_t1_vs_t2"] = t1_t2_stats

    # =========================================================================
    # 3. WAVE 1 — SMOLLM2-360M LEVEL 8 GRADIENT GATING (2-SEED: s42 + s137)
    # =========================================================================
    l8_unb = {
        42: ROOT / "artifacts/v5_level8_grad_gating/results/l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_eval_summary.json",
        137: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_eval_summary.json",
    }
    l8_unb_loaded = _load_seeds(l8_unb, smol_b1_chains)
    l8_360m_stats: dict[str, Any] = {}
    for gate in ("gate_root_neurons", "gate_ctrl_neurons", "gate_embed_only", "gate_attn_only", "gate_upstream"):
        g_loaded = _load_seeds(
            {
                42: ROOT / f"artifacts/v5_level8_grad_gating/results/l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_{gate}_eval_summary.json",
                137: P15_DIR / f"job2_parity_l8/p15l8_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_{gate}_eval_summary.json",
            },
            smol_b1_chains,
        )
        l8_360m_stats[gate] = {}
        for fam in ("taxonomic", "spelling", "active", "context"):
            l8_360m_stats[gate][fam] = {
                "delta_q1_ep": _paired_contrast(g_loaded, l8_unb_loaded, smol_b1_chains, fam, "q1_ep", seed=250),
                "delta_p1_ep": _paired_contrast(g_loaded, l8_unb_loaded, smol_b1_chains, fam, "p1_ep", seed=251),
                "delta_ep_dAUC": _paired_contrast(g_loaded, l8_unb_loaded, smol_b1_chains, fam, "endpoint_dAUC", seed=252),
            }
    summary["wave1_smollm2_360m_level8_2seed"] = l8_360m_stats

    # =========================================================================
    # 4. JOB 3A & 3B — DIRECT 1-HOP & SHUFFLED ASSOC BASELINES (360M & 1.7B)
    # =========================================================================
    baselines_stats: dict[str, Any] = {}
    for mkey, d1_paths, sh_paths in [
        (
            "smollm2_360m",
            {s: P15_DIR / f"job3a_baselines/p15b_smollm2-360m_separate_direct_1hop_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in (42, 137)},
            {s: P15_DIR / f"job3a_baselines/p15b_smollm2-360m_separate_shuffled_assoc_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in (42, 137)},
        ),
        (
            "smollm2_1_7b",
            {s: P2_DIR / f"wave2_smollm2_1_7b/p2b_smollm2-1.7b_separate_direct_1hop_mix6pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)},
            {s: P2_DIR / f"wave2_smollm2_1_7b/p2b_smollm2-1.7b_separate_shuffled_assoc_mix6pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)},
        ),
    ]:
        d1 = _load_seeds(d1_paths, smol_b1_chains)
        sh = _load_seeds(sh_paths, smol_b1_chains)
        fc2 = {s: loaded_core[mkey]["FC"][s] for s in (42, 137)}
        mk2 = {s: loaded_core[mkey]["MK"][s] for s in (42, 137)}
        baselines_stats[mkey] = {}
        for fam in ("taxonomic", "spelling", "active", "context"):
            baselines_stats[mkey][fam] = {
                "q1_fc_minus_shuffled": _paired_contrast(fc2, sh, smol_b1_chains, fam, "q1_ep", seed=301),
                "q1_direct_minus_fc": _paired_contrast(d1, fc2, smol_b1_chains, fam, "q1_ep", seed=302),
                "q1_shuffled_minus_mk": _paired_contrast(sh, mk2, smol_b1_chains, fam, "q1_ep", seed=303),
                "ep_dAUC_fc_minus_shuffled": _paired_contrast(fc2, sh, smol_b1_chains, fam, "endpoint_dAUC", seed=304),
                "ep_dAUC_direct_minus_fc": _paired_contrast(d1, fc2, smol_b1_chains, fam, "endpoint_dAUC", seed=305),
            }
    summary["job3_direct_1hop_and_shuffled_assoc"] = baselines_stats

    # =========================================================================
    # 5. WAVE 2 — SMOLLM2-1.7B 2-SEED SINGLE-EDGE CUTS & LEVEL 7A/7B/7C
    # =========================================================================
    inc_17b = _load_seeds(
        {
            42: REV_DIR / "cuts/smollm2_1_7b_incoming_cut_s42_eval.json",
            137: P2_DIR / "wave2_smollm2_1_7b/p2cut_smollm2-1.7b_separate_incoming_cut_mix6pct_E1_s137_steps2000_eval_summary.json",
        },
        smol_b1_chains,
    )
    out_17b = _load_seeds(
        {
            42: REV_DIR / "cuts/smollm2_1_7b_outgoing_cut_s42_eval.json",
            137: P2_DIR / "wave2_smollm2_1_7b/p2cut_smollm2-1.7b_separate_outgoing_cut_mix6pct_E1_s137_steps2000_eval_summary.json",
        },
        smol_b1_chains,
    )
    fc_17b_2s = {s: loaded_core["smollm2_1_7b"]["FC"][s] for s in (42, 137)}
    mk_17b_2s = {s: loaded_core["smollm2_1_7b"]["MK"][s] for s in (42, 137)}
    cuts_17b_stats: dict[str, Any] = {}
    for fam in ("taxonomic", "spelling", "active", "context"):
        cuts_17b_stats[fam] = {
            "q1_fc_minus_inc": _paired_contrast(fc_17b_2s, inc_17b, smol_b1_chains, fam, "q1_ep", seed=350),
            "q1_fc_minus_out": _paired_contrast(fc_17b_2s, out_17b, smol_b1_chains, fam, "q1_ep", seed=351),
            "q1_fc_minus_mk": _paired_contrast(fc_17b_2s, mk_17b_2s, smol_b1_chains, fam, "q1_ep", seed=352),
            "ep_dAUC_fc_minus_inc": _paired_contrast(fc_17b_2s, inc_17b, smol_b1_chains, fam, "endpoint_dAUC", seed=353),
            "ep_dAUC_fc_minus_out": _paired_contrast(fc_17b_2s, out_17b, smol_b1_chains, fam, "endpoint_dAUC", seed=354),
        }
    summary["wave2_smollm2_1_7b_cuts_2seed"] = cuts_17b_stats

    summary["wave2_smollm2_1_7b_level7_2seed"] = _extract_level7_stats(
        {
            137: P2_DIR / "wave2_smollm2_1_7b/wave2_level7_1_7b_s137_level7_results.json",
            2025: P2_DIR / "wave2_smollm2_1_7b/wave2_level7_1_7b_s2025_level7_results.json",
        },
        smol_b1_chains,
        has_7b=True,
    )

    # =========================================================================
    # 6. WAVE 3 — PYTHIA GELU SCALING LADDER (160M -> 410M -> 1.4B) + DUAL PAGE'S L
    # =========================================================================
    pythia_scales: dict[str, dict[str, dict[int, dict[str, dict[str, float]]]]] = {
        "pythia_160m": {c: {s: loaded_core["pythia_160m"][c][s] for s in (42, 137)} for c in ("FC", "MK", "CS", "UF")},
    }
    for mkey, slug in [("pythia_410m", "pythia-410m"), ("pythia_1_4b", "pythia-1.4b")]:
        pythia_scales[mkey] = {}
        for c_code, cond_name in [("FC", "full_chain"), ("MK", "masked"), ("CS", "close_swap"), ("UF", "unrelated_filler")]:
            pythia_scales[mkey][c_code] = _load_seeds(
                {s: P2_DIR / f"wave3_pythia_scaling/p2_{slug}_separate_{cond_name}_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)},
                pythia_chains,
            )

    w3_contrasts: dict[str, Any] = {}
    for mkey in ("pythia_160m", "pythia_410m", "pythia_1_4b"):
        w3_contrasts[mkey] = {}
        for fam in ("taxonomic", "spelling", "active", "context"):
            w3_contrasts[mkey][fam] = {
                "q1_fc_minus_mk": _paired_contrast(pythia_scales[mkey]["FC"], pythia_scales[mkey]["MK"], pythia_chains, fam, "q1_ep", seed=401),
                "q1_fc_minus_uf": _paired_contrast(pythia_scales[mkey]["FC"], pythia_scales[mkey]["UF"], pythia_chains, fam, "q1_ep", seed=402),
                "p1_fc_minus_mk": _paired_contrast(pythia_scales[mkey]["FC"], pythia_scales[mkey]["MK"], pythia_chains, fam, "p1_ep", seed=403),
                "ep_dAUC_fc_minus_mk": _paired_contrast(pythia_scales[mkey]["FC"], pythia_scales[mkey]["MK"], pythia_chains, fam, "endpoint_dAUC", seed=404),
                "ep_sib_dAUC_cs_minus_mk": _paired_contrast(pythia_scales[mkey]["CS"], pythia_scales[mkey]["MK"], pythia_chains, fam, "endpoint_sibling_dAUC", seed=405),
            }

    # Page's L on GELU ladder (Pythia 160M -> 410M -> 1.4B, 2-seed averaged)
    avg_p160_fc, avg_p160_mk = _avg_across_seeds(pythia_scales["pythia_160m"]["FC"]), _avg_across_seeds(pythia_scales["pythia_160m"]["MK"])
    avg_p410_fc, avg_p410_mk = _avg_across_seeds(pythia_scales["pythia_410m"]["FC"]), _avg_across_seeds(pythia_scales["pythia_410m"]["MK"])
    avg_p14b_fc, avg_p14b_mk = _avg_across_seeds(pythia_scales["pythia_1_4b"]["FC"]), _avg_across_seeds(pythia_scales["pythia_1_4b"]["MK"])

    pages_l_pythia: dict[str, Any] = {}
    for fam in ("taxonomic", "spelling", "active", "context"):
        cids = _family_cids(pythia_chains, fam)
        pages_l_pythia[fam] = {}
        for met in ("q1_ep", "p1_ep", "endpoint_dAUC"):
            mat = [
                [
                    avg_p160_fc[cid][met] - avg_p160_mk[cid][met],
                    avg_p410_fc[cid][met] - avg_p410_mk[cid][met],
                    avg_p14b_fc[cid][met] - avg_p14b_mk[cid][met],
                ]
                for cid in cids
            ]
            pl = pages_l_monotonic_trend(mat)
            pl["scale_means_named"] = {
                "160M": round(float(np.mean([r[0] for r in mat])), 6),
                "410M": round(float(np.mean([r[1] for r in mat])), 6),
                "1.4B": round(float(np.mean([r[2] for r in mat])), 6),
            }
            pages_l_pythia[fam][met] = pl

    # Updated Page's L on SwiGLU ladder (SmolLM2 135M s42 -> 360M 3-seed -> 1.7B 3-seed)
    s135_fc = _extract_eval_metrics(REV_DIR / "smollm2_135m/smollm2_135m_full_chain_s42_eval.json", smol_b1_chains)
    s135_mk = _extract_eval_metrics(REV_DIR / "smollm2_135m/smollm2_135m_masked_s42_eval.json", smol_b1_chains)
    avg_s360_fc, avg_s360_mk = _avg_across_seeds(loaded_core["smollm2_360m"]["FC"]), _avg_across_seeds(loaded_core["smollm2_360m"]["MK"])
    avg_s17b_fc, avg_s17b_mk = _avg_across_seeds(loaded_core["smollm2_1_7b"]["FC"]), _avg_across_seeds(loaded_core["smollm2_1_7b"]["MK"])

    pages_l_smollm2: dict[str, Any] = {}
    for fam in ("taxonomic", "spelling", "active", "context"):
        cids = _family_cids(smol_b1_chains, fam)
        pages_l_smollm2[fam] = {}
        for met in ("q1_ep", "p1_ep", "endpoint_dAUC"):
            mat = [
                [
                    s135_fc[cid][met] - s135_mk[cid][met],
                    avg_s360_fc[cid][met] - avg_s360_mk[cid][met],
                    avg_s17b_fc[cid][met] - avg_s17b_mk[cid][met],
                ]
                for cid in cids
            ]
            pl = pages_l_monotonic_trend(mat)
            pl["scale_means_named"] = {
                "135M": round(float(np.mean([r[0] for r in mat])), 6),
                "360M": round(float(np.mean([r[1] for r in mat])), 6),
                "1.7B": round(float(np.mean([r[2] for r in mat])), 6),
            }
            pages_l_smollm2[fam][met] = pl

    summary["wave3_pythia_scaling"] = {
        "contrasts_2seed": w3_contrasts,
        "pages_l_pythia_gelu_160m_410m_1_4b": pages_l_pythia,
        "pages_l_smollm2_swiglu_135m_360m_1_7b_updated": pages_l_smollm2,
        "level7_pythia_410m_2seed": _extract_level7_stats(
            {s: P2_DIR / f"wave3_pythia_scaling/wave3_level7_pythia_410m_s{s}_level7_results.json" for s in (42, 137)},
            pythia_chains,
            has_7b=False,
        ),
        "level7_pythia_1_4b_2seed": _extract_level7_stats(
            {s: P2_DIR / f"wave3_pythia_scaling/wave3_level7_pythia_1_4b_s{s}_level7_results.json" for s in (42, 137)},
            pythia_chains,
            has_7b=False,
        ),
    }

    # =========================================================================
    # 7. WAVE 4 — BATCH 2 OUT-OF-SAMPLE REPLICATION (+18 FRESH CHAINS) & POOLED (36 CHAINS)
    # =========================================================================
    w4_stats: dict[str, Any] = {}
    for mkey, slug, steps in [("smollm2_360m", "smollm2-360m", 2500), ("smollm2_1_7b", "smollm2-1.7b", 2000)]:
        b2_loaded = {
            c_code: _load_seeds(
                {s: P2_DIR / f"wave4_batch2/b2_{slug}_separate_{cond}_mix6pct_E1_s{s}_steps{steps}_eval_summary.json" for s in (42, 137)},
                smol_b2_chains,
            )
            for c_code, cond in [("FC", "full_chain"), ("MK", "masked"), ("CS", "close_swap"), ("UF", "unrelated_filler")]
        }
        b1_2s = {c_code: {s: loaded_core[mkey][c_code][s] for s in (42, 137)} for c_code in ("FC", "MK", "CS", "UF")}
        avg_b1 = {c: _avg_across_seeds(b1_2s[c]) for c in ("FC", "MK", "CS", "UF")}
        avg_b2 = {c: _avg_across_seeds(b2_loaded[c]) for c in ("FC", "MK", "CS", "UF")}

        w4_stats[mkey] = {"batch1_2seed": {}, "batch2_2seed": {}, "pooled_36chains_stratified": {}}
        for fam in ("taxonomic", "spelling", "active", "context"):
            w4_stats[mkey]["batch1_2seed"][fam] = {
                "q1_fc_minus_mk": _paired_contrast(b1_2s["FC"], b1_2s["MK"], smol_b1_chains, fam, "q1_ep", seed=501),
                "q1_fc_minus_uf": _paired_contrast(b1_2s["FC"], b1_2s["UF"], smol_b1_chains, fam, "q1_ep", seed=502),
                "p1_fc_minus_mk": _paired_contrast(b1_2s["FC"], b1_2s["MK"], smol_b1_chains, fam, "p1_ep", seed=503),
                "ep_dAUC_fc_minus_mk": _paired_contrast(b1_2s["FC"], b1_2s["MK"], smol_b1_chains, fam, "endpoint_dAUC", seed=504),
                "ep_sib_dAUC_cs_minus_mk": _paired_contrast(b1_2s["CS"], b1_2s["MK"], smol_b1_chains, fam, "endpoint_sibling_dAUC", seed=505),
            }
            w4_stats[mkey]["batch2_2seed"][fam] = {
                "q1_fc_minus_mk": _paired_contrast(b2_loaded["FC"], b2_loaded["MK"], smol_b2_chains, fam, "q1_ep", seed=511),
                "q1_fc_minus_uf": _paired_contrast(b2_loaded["FC"], b2_loaded["UF"], smol_b2_chains, fam, "q1_ep", seed=512),
                "p1_fc_minus_mk": _paired_contrast(b2_loaded["FC"], b2_loaded["MK"], smol_b2_chains, fam, "p1_ep", seed=513),
                "ep_dAUC_fc_minus_mk": _paired_contrast(b2_loaded["FC"], b2_loaded["MK"], smol_b2_chains, fam, "endpoint_dAUC", seed=514),
                "ep_sib_dAUC_cs_minus_mk": _paired_contrast(b2_loaded["CS"], b2_loaded["MK"], smol_b2_chains, fam, "endpoint_sibling_dAUC", seed=515),
            }
            cids_b1 = _family_cids(smol_b1_chains, fam)
            cids_b2 = _family_cids(smol_b2_chains, fam)
            pooled_fam: dict[str, Any] = {}
            for cname, ca, cb, met in [
                ("q1_fc_minus_mk", "FC", "MK", "q1_ep"),
                ("q1_fc_minus_uf", "FC", "UF", "q1_ep"),
                ("p1_fc_minus_mk", "FC", "MK", "p1_ep"),
                ("ep_dAUC_fc_minus_mk", "FC", "MK", "endpoint_dAUC"),
                ("ep_sib_dAUC_cs_minus_mk", "CS", "MK", "endpoint_sibling_dAUC"),
            ]:
                d_b1 = [avg_b1[ca][cid][met] - avg_b1[cb][cid][met] for cid in cids_b1]
                d_b2 = [avg_b2[ca][cid][met] - avg_b2[cb][cid][met] for cid in cids_b2]
                pooled_fam[cname] = stratified_paired_chain_stats([d_b1, d_b2], n_resamples=10000, seed=520)
            w4_stats[mkey]["pooled_36chains_stratified"][fam] = pooled_fam
    summary["wave4_batch2_replication"] = w4_stats

    # =========================================================================
    # 8. WAVE 5 — MATCHED 4-CONDITION `co_occurring` SUITE (160M, 360M, 1.7B)
    # =========================================================================
    w5_stats: dict[str, Any] = {}
    for mkey, slug, mix, steps, cmeta in [
        ("pythia_160m", "pythia-160m", "5pct", 2000, pythia_chains),
        ("smollm2_360m", "smollm2-360m", "6pct", 2500, smol_b1_chains),
        ("smollm2_1_7b", "smollm2-1.7b", "6pct", 2000, smol_b1_chains),
    ]:
        co_loaded = {
            c_code: _load_seeds(
                {s: P2_DIR / f"wave5_coocc/p2co_{slug}_co_occurring_{cond}_mix{mix}_E1_s{s}_steps{steps}_eval_summary.json" for s in (42, 137)},
                cmeta,
            )
            for c_code, cond in [("FC", "full_chain"), ("MK", "masked"), ("CS", "close_swap"), ("UF", "unrelated_filler")]
        }
        sep_2s = {c_code: {s: loaded_core[mkey][c_code][s] for s in (42, 137)} for c_code in ("FC", "MK", "CS", "UF")}
        w5_stats[mkey] = {"co_occurring_contrasts": {}, "co_occurring_minus_separate": {}}
        for fam in ("taxonomic", "spelling", "active", "context"):
            w5_stats[mkey]["co_occurring_contrasts"][fam] = {
                "q1_fc_minus_mk": _paired_contrast(co_loaded["FC"], co_loaded["MK"], cmeta, fam, "q1_ep", seed=601),
                "q1_fc_minus_uf": _paired_contrast(co_loaded["FC"], co_loaded["UF"], cmeta, fam, "q1_ep", seed=602),
                "p1_fc_minus_mk": _paired_contrast(co_loaded["FC"], co_loaded["MK"], cmeta, fam, "p1_ep", seed=603),
                "ep_dAUC_fc_minus_mk": _paired_contrast(co_loaded["FC"], co_loaded["MK"], cmeta, fam, "endpoint_dAUC", seed=604),
                "ep_sib_dAUC_cs_minus_mk": _paired_contrast(co_loaded["CS"], co_loaded["MK"], cmeta, fam, "endpoint_sibling_dAUC", seed=605),
            }
            # Direct paired difference-in-differences: (FC-MK)_co_occ - (FC-MK)_separate
            cids = _family_cids(cmeta, fam)
            avg_co_fc, avg_co_mk = _avg_across_seeds(co_loaded["FC"]), _avg_across_seeds(co_loaded["MK"])
            avg_sp_fc, avg_sp_mk = _avg_across_seeds(sep_2s["FC"]), _avg_across_seeds(sep_2s["MK"])
            w5_stats[mkey]["co_occurring_minus_separate"][fam] = {
                "did_q1_fc_minus_mk": paired_chain_stats(
                    [(avg_co_fc[c]["q1_ep"] - avg_co_mk[c]["q1_ep"]) - (avg_sp_fc[c]["q1_ep"] - avg_sp_mk[c]["q1_ep"]) for c in cids],
                    n_resamples=10000,
                    seed=610,
                ),
                "did_ep_dAUC_fc_minus_mk": paired_chain_stats(
                    [(avg_co_fc[c]["endpoint_dAUC"] - avg_co_mk[c]["endpoint_dAUC"]) - (avg_sp_fc[c]["endpoint_dAUC"] - avg_sp_mk[c]["endpoint_dAUC"]) for c in cids],
                    n_resamples=10000,
                    seed=611,
                ),
                "fc_co_minus_sep_q1": _paired_contrast(co_loaded["FC"], sep_2s["FC"], cmeta, fam, "q1_ep", seed=612),
                "fc_co_minus_sep_ep_dAUC": _paired_contrast(co_loaded["FC"], sep_2s["FC"], cmeta, fam, "endpoint_dAUC", seed=613),
            }
    summary["wave5_co_occurring"] = w5_stats

    # Save phase2_summary.json
    out_json = REV_DIR / "phase2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Update artifacts/paper_stats/master_tables.json cleanly (backups untouched!)
    master_dir = ROOT / "artifacts/paper_stats"
    master_dir.mkdir(parents=True, exist_ok=True)
    master = build_master_statistics(".", n_resamples=10000, seed=42)
    master["phase2_icml_rev"] = summary
    (master_dir / "master_tables.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (master_dir / "master_tables.md").write_text(
        render_master_tables_markdown(master), encoding="utf-8"
    )

    # =========================================================================
    # RENDER PHASE2_EXECUTION_REPORT.md
    # =========================================================================
    md: list[str] = [
        "# ICML 2027 Revision — Phase 1.5 & Phase 2 Complete Execution Report",
        "",
        f"Generated programmatically at `{summary['generated_at_utc']}` by `scripts/compile_phase2_report.py`. "
        "All **98 / 98** Phase 2 jobs across **Waves 1–5** are complete and committed in Git; "
        "all Stage 1–4C checkpoints and `results/icml_rev_v1/backups/` (`master_tables_pre_rev1.json`, "
        "`master_tables_pre_phase1_5.json`) remain untouched.",
        "",
        "---",
        "",
        "## 0. Compute Accounting & Wave Completion Audit",
        "",
        "| Wave | Scope | Jobs Done / Total | Status |",
        "| :--- | :--- | :---: | :--- |",
        "| **Wave 1** | Phase 1.5 (`160M`/`360M` `s2025` 3-seed parity, `360M` Level 8 `s137`, `360M` Job 3A baselines) | `18 / 18` | **100% Complete** |",
        "| **Wave 2** | `SmolLM2-1.7B` 3-seed parity (`s137, s2025`), `s137` cuts, Job 3B baselines, Level 7A/7B/7C (`s137, s2025`) | `16 / 16` | **100% Complete** |",
        "| **Wave 3** | `Pythia` GELU Scaling Ladder (`410M` + `1.4B`, `s42, s137`, N1 screens + 4× Level 7A/7C + Page's $L$) | `22 / 22` | **100% Complete** |",
        "| **Wave 4** | Batch 2 Out-of-Sample Chain Replication (+18 fresh chains on `360M` & `1.7B`, `s42, s137`, N1 screens) | `18 / 18` | **100% Complete** |",
        "| **Wave 5** | Matched 4-Condition `co_occurring` Suite (`160M`, `360M`, `1.7B`, `s42, s137`) | `24 / 24` | **100% Complete** |",
        "| **Wave 6** | Conditional Stretch (`allenai/OLMo-2-0425-1B`) | `0` | Skipped (Option 28B fallback) |",
        "",
        f"- **Phase 2 Modal Compute Spend (4 accounts, `$0.00` overage billed):** "
        f"`guneesh-g` Dec 31 `$39.67` + Jan 1 `$45.12`; `guneesh0601` Dec 31 `$12.13` + Jan 1 `$29.15`; "
        f"`abcoikcns` Jan 1 `$29.86`; `anshultripathi002` Jan 1 `$29.83` → **Total Phase 2 compute: `${summary['modal_spend_summary']['total_phase2_compute_usd']:.2f}`**.",
        "",
        "---",
        "",
        "## 1. Three-Seed Core Parity & Hierarchical Variance Decomposition (`s42, s137, s2025`)",
        "",
        "Holm–Bonferroni ($p_H$) and BH-FDR ($q$) adjusted across all 15 Primary Confirmatory `active` contrasts (`n=12` chains × `3` seeds per model).",
        "",
        "| Model | Family | `Q1 FC-MK` (BCa 95% CI, $p$) | `Q1 FC-UF` | `P1 FC-MK` | `ep ΔAUROC FC-MK` | `CS-MK ep_sib ΔAUROC` | Chain vs Seed Share (`Q1 FC-MK`) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
    ]
    for mkey in ("pythia_160m", "smollm2_360m", "smollm2_1_7b"):
        for fam in ("taxonomic", "spelling", "active", "context"):
            c = core_3seed_stats[mkey][fam]
            vc = c["q1_fc_minus_mk"].get("hierarchical", {}).get("variance_components", {})
            share = f"`{100*vc.get('chain_variance_share', 0):.1f}%` / `{100*vc.get('seed_variance_share', 0):.1f}%`" if vc else "—"
            fmt = _fmt_stat_q if fam == "active" else _fmt_stat
            md.append(
                f"| `{mkey}` | `{fam}` | {fmt(c['q1_fc_minus_mk'])} | {fmt(c['q1_fc_minus_uf'])} | "
                f"{fmt(c['p1_fc_minus_mk'])} | {fmt(c['ep_dAUC_fc_minus_mk'])} | {fmt(c['ep_sib_dAUC_cs_minus_mk'])} | {share} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 2. Phase 1.5 Job 1 — Within-Model Pure-T1 vs. Pure-T2 Gradient Gating (`Pythia-160M`, `s42, s137`, `n=8` taxonomic chains each)",
        "",
        "| Tier | Family (`n`) | `gate_embed_only - unblocked` (`ΔQ1`) | `gate_attn_only - unblocked` (`ΔQ1`) | `embed - attn` (`ΔQ1`) | `gate_embed - unb` (`ep ΔAUC`) | `gate_attn - unb` (`ep ΔAUC`) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for tier in ("pure_t1", "pure_t2"):
        for fam in ("taxonomic",):
            r = t1_t2_stats[tier][fam]
            md.append(
                f"| `{tier}` | `{fam}` (`8`) | {_fmt_stat(r['embed_minus_unblocked_q1'])} | {_fmt_stat(r['attn_minus_unblocked_q1'])} | "
                f"{_fmt_stat(r['embed_minus_attn_q1'])} | {_fmt_stat(r['embed_minus_unblocked_ep_dAUC'])} | {_fmt_stat(r['attn_minus_unblocked_ep_dAUC'])} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 3. Wave 1 — `SmolLM2-360M` Level 8 Gradient Gating (2-Seed `s42, s137`)",
        "",
        "| Gate Mode | Family | `ΔQ1 (gate - unblocked)` | `ΔP1 (gate - unblocked)` | `Δ(ep ΔAUROC)` |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for gate in ("gate_root_neurons", "gate_ctrl_neurons", "gate_embed_only", "gate_attn_only", "gate_upstream"):
        for fam in ("active", "taxonomic", "spelling", "context"):
            r = l8_360m_stats[gate][fam]
            md.append(
                f"| `{gate}` | `{fam}` | {_fmt_stat(r['delta_q1_ep'])} | {_fmt_stat(r['delta_p1_ep'])} | {_fmt_stat(r['delta_ep_dAUC'])} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 4. Job 3A (`360M`) & Job 3B (`1.7B`) — `direct_1hop` & `shuffled_assoc` Baselines (`s42, s137`, Point 37A)",
        "",
        "| Model | Family | `Q1 FC - shuffled_assoc` | `Q1 direct_1hop - FC` | `Q1 shuffled_assoc - MK` | `ep ΔAUC FC - shuffled` | `ep ΔAUC direct - FC` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mkey in ("smollm2_360m", "smollm2_1_7b"):
        for fam in ("taxonomic", "spelling", "active", "context"):
            r = baselines_stats[mkey][fam]
            md.append(
                f"| `{mkey}` | `{fam}` | {_fmt_stat(r['q1_fc_minus_shuffled'])} | {_fmt_stat(r['q1_direct_minus_fc'])} | "
                f"{_fmt_stat(r['q1_shuffled_minus_mk'])} | {_fmt_stat(r['ep_dAUC_fc_minus_shuffled'])} | {_fmt_stat(r['ep_dAUC_direct_minus_fc'])} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 5. Wave 2 — `SmolLM2-1.7B` 2-Seed Cuts (`s42, s137`) & Level 7A / 7B / 7C (`s137, s2025`)",
        "",
        "### 5A. Paired Single-Edge Causal Cuts (`s42, s137`)",
        "",
        "| Family | `Q1 FC - incoming_cut` | `Q1 FC - outgoing_cut` | `Q1 FC - masked` | `ep ΔAUC FC - inc` | `ep ΔAUC FC - out` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for fam in ("taxonomic", "spelling", "active", "context"):
        r = cuts_17b_stats[fam]
        md.append(
            f"| `{fam}` | {_fmt_stat(r['q1_fc_minus_inc'])} | {_fmt_stat(r['q1_fc_minus_out'])} | "
            f"{_fmt_stat(r['q1_fc_minus_mk'])} | {_fmt_stat(r['ep_dAUC_fc_minus_inc'])} | {_fmt_stat(r['ep_dAUC_fc_minus_out'])} |"
        )

    l7_17b = summary["wave2_smollm2_1_7b_level7_2seed"]
    md.extend([
        "",
        "### 5B. `SmolLM2-1.7B` Level 7A Ablation & Level 7B Activation Patching (`FC -> MK`, `k=10`, 2-Seed `s137, s2025`)",
        "",
        "| Neuron Set | Family | 7A Mean-Abl Net `ΔQ1` | 7A Zero-Abl Net `ΔQ1` | 7B Patch Net `ΔQ1` | Gap Recovery | 7B Steer (`α=1.0`) Net `ΔQ1` |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :--- |",
    ])
    for nset in ("q1_pure_attr", "p1_pretrain"):
        for fam in ("taxonomic", "spelling", "active", "context"):
            a10 = l7_17b["module_7a"][nset][fam]["k10"]
            p10 = l7_17b["module_7b_masked"]["activation_patching"][nset][fam]["k10"]
            st10 = l7_17b["module_7b_masked"]["directional_steering"][nset][fam]["k10"]["alpha_1.0"]
            md.append(
                f"| `{nset}` | `{fam}` | {_fmt_stat(a10['mean_net_q1'])} | {_fmt_stat(a10['zero_net_q1'])} | "
                f"{_fmt_stat(p10['net_patch_q1'])} | `{100*p10['recovery_frac_q1']:.1f}%` | {_fmt_stat(st10['net_steer_q1'])} |"
            )

    md.extend([
        "",
        "### 5C. `SmolLM2-1.7B` Level 7C Component Swaps (`k=5`, 2-Seed `s137, s2025`)",
        "",
        "| Family | `ΔAUC(MLP-only)` | `ΔAUC(Upstream-only)` | `ΔAUC(Full)` | `Interaction` |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for fam in ("taxonomic", "spelling", "active", "context"):
        c7 = l7_17b["module_7c"][fam]
        md.append(
            f"| `{fam}` | {_fmt_stat(c7['delta_mlp_only_auroc'])} | {_fmt_stat(c7['delta_upstream_only_auroc'])} | "
            f"{_fmt_stat(c7['delta_full_auroc'])} | {_fmt_stat(c7['interaction_auroc'])} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 6. Wave 3 — `Pythia` GELU Scaling Ladder (`160M -> 410M -> 1.4B`) & Dual Page's $L$ Tests",
        "",
        "### 6A. `Pythia` Per-Scale Contrasts (`s42, s137`)",
        "",
        "| Model | Family | `Q1 FC-MK` | `Q1 FC-UF` | `P1 FC-MK` | `ep ΔAUROC FC-MK` | `CS-MK ep_sib ΔAUROC` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mkey in ("pythia_160m", "pythia_410m", "pythia_1_4b"):
        for fam in ("taxonomic", "spelling", "active", "context"):
            c = w3_contrasts[mkey][fam]
            md.append(
                f"| `{mkey}` | `{fam}` | {_fmt_stat(c['q1_fc_minus_mk'])} | {_fmt_stat(c['q1_fc_minus_uf'])} | "
                f"{_fmt_stat(c['p1_fc_minus_mk'])} | {_fmt_stat(c['ep_dAUC_fc_minus_mk'])} | {_fmt_stat(c['ep_sib_dAUC_cs_minus_mk'])} |"
            )

    md.extend([
        "",
        "### 6B. Dual Within-Family Page's $L$ Monotonic Scaling Trend (`GELU` vs. `SwiGLU`)",
        "",
        "| Architecture Ladder | Family | Metric | Small | Medium | Large | Page's $L$ | $z$ | One-Sided $p$ |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for fam in ("taxonomic", "spelling", "active", "context"):
        for met in ("q1_ep", "p1_ep", "endpoint_dAUC"):
            plg = pages_l_pythia[fam][met]
            smg = plg["scale_means_named"]
            md.append(
                f"| `Pythia GELU (160M→410M→1.4B)` | `{fam}` | `{met}` | `{smg['160M']:+.3f}` | `{smg['410M']:+.3f}` | `{smg['1.4B']:+.3f}` | `{plg['L_stat']:.1f}` | `{plg['z_stat']:+.2f}` | `{plg['p_one_sided']:.4f}` |"
            )
    for fam in ("taxonomic", "spelling", "active", "context"):
        for met in ("q1_ep", "p1_ep", "endpoint_dAUC"):
            pls = pages_l_smollm2[fam][met]
            sms = pls["scale_means_named"]
            md.append(
                f"| `SmolLM2 SwiGLU (135M→360M→1.7B)` | `{fam}` | `{met}` | `{sms['135M']:+.3f}` | `{sms['360M']:+.3f}` | `{sms['1.7B']:+.3f}` | `{pls['L_stat']:.1f}` | `{pls['z_stat']:+.2f}` | `{pls['p_one_sided']:.4f}` |"
            )

    md.extend([
        "",
        "### 6C. Wave 3 Level 7A (`k=10` `q1_pure_attr`) & 7C (`k=5`) on `Pythia-410M` & `Pythia-1.4B` (`s42, s137`)",
        "",
        "| Model | Family | 7A Mean-Abl Net `ΔQ1` | 7A Zero-Abl Net `ΔQ1` | 7C `ΔAUC(MLP-only)` | 7C `ΔAUC(Upstream-only)` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mlabel, l7obj in [
        ("pythia_410m", summary["wave3_pythia_scaling"]["level7_pythia_410m_2seed"]),
        ("pythia_1_4b", summary["wave3_pythia_scaling"]["level7_pythia_1_4b_2seed"]),
    ]:
        for fam in ("active", "taxonomic", "spelling", "context"):
            a10 = l7obj["module_7a"]["q1_pure_attr"][fam]["k10"]
            c7 = l7obj["module_7c"][fam]
            md.append(
                f"| `{mlabel}` | `{fam}` | {_fmt_stat(a10['mean_net_q1'])} | {_fmt_stat(a10['zero_net_q1'])} | "
                f"{_fmt_stat(c7['delta_mlp_only_auroc'])} | {_fmt_stat(c7['delta_upstream_only_auroc'])} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 7. Wave 4 — Batch 2 Out-of-Sample Chain Replication (+18 Fresh Chains) & Stratified-Pooled (`n=36`)",
        "",
        "| Model | Cohort (`n_active`) | Family | `Q1 FC-MK` | `Q1 FC-UF` | `P1 FC-MK` | `ep ΔAUROC FC-MK` | `CS-MK ep_sib ΔAUROC` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mkey in ("smollm2_360m", "smollm2_1_7b"):
        for cohort_key, cohort_lbl in [
            ("batch1_2seed", "Batch 1 (18 chains)"),
            ("batch2_2seed", "Batch 2 (18 fresh)"),
            ("pooled_36chains_stratified", "Pooled (36 chains, strat.)"),
        ]:
            for fam in ("active", "taxonomic", "spelling", "context"):
                c = w4_stats[mkey][cohort_key][fam]
                md.append(
                    f"| `{mkey}` | `{cohort_lbl}` | `{fam}` | {_fmt_stat(c['q1_fc_minus_mk'])} | {_fmt_stat(c['q1_fc_minus_uf'])} | "
                    f"{_fmt_stat(c['p1_fc_minus_mk'])} | {_fmt_stat(c['ep_dAUC_fc_minus_mk'])} | {_fmt_stat(c['ep_sib_dAUC_cs_minus_mk'])} |"
                )

    md.extend([
        "",
        "---",
        "",
        "## 8. Wave 5 — Matched 4-Condition `co_occurring` Suite vs. `separate` (`s42, s137`)",
        "",
        "| Model | Family | `co_occ Q1 FC-MK` | `co_occ Q1 FC-UF` | `co_occ ep ΔAUC FC-MK` | `DiD (co_occ - sep) Q1 FC-MK` | `DiD (co_occ - sep) ep ΔAUC` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mkey in ("pythia_160m", "smollm2_360m", "smollm2_1_7b"):
        for fam in ("active", "taxonomic", "spelling", "context"):
            co = w5_stats[mkey]["co_occurring_contrasts"][fam]
            did = w5_stats[mkey]["co_occurring_minus_separate"][fam]
            md.append(
                f"| `{mkey}` | `{fam}` | {_fmt_stat(co['q1_fc_minus_mk'])} | {_fmt_stat(co['q1_fc_minus_uf'])} | "
                f"{_fmt_stat(co['ep_dAUC_fc_minus_mk'])} | {_fmt_stat(did['did_q1_fc_minus_mk'])} | {_fmt_stat(did['did_ep_dAUC_fc_minus_mk'])} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 9. ICML 2027 Reviewer Point Closure Matrix",
        "",
        "| Reviewer Point(s) | Empirical Requirement | Status | Artifact / Section |",
        "| :--- | :--- | :---: | :--- |",
        "| **Points 1, 2B, 10, 11, 18, 30–32** | Phase 0 & 1 (`stats_suite`, lexical hygiene, dense mediation, `k=10` resample + KL, single-edge cuts, `wk` gating & ablation, `135M` ladder) | **CLOSED** | `PHASE1_EXECUTION_REPORT.md` |",
        "| **Points 6A, 7, 27** | Within-model pure-`T1` vs. pure-`T2` gating on `Pythia-160M` (`s42, s137`) | **CLOSED** | Section 2 (`job1_t1_t2`) |",
        "| **Point 12A** | Full 3-seed parity (`s42, s137, s2025`) across `160M`, `360M`, `1.7B` + 2-seed `360M` Level 8 & `1.7B` cuts + hierarchical variance decomposition | **CLOSED** | Sections 1, 3, 5A |",
        "| **Point 37A** | Matched `direct_1hop` & `shuffled_assoc` baselines (`s42, s137`) on both `360M` & `1.7B` | **CLOSED** | Section 4 |",
        "| **Point 5B** | `SmolLM2-1.7B` Level 7B activation patching & directional steering (`s137, s2025`, zero `N/A` cells in Table 6) | **CLOSED** | Section 5B |",
        "| **Points 3, 4, 14** | `Pythia` GELU scaling ladder (`160M -> 410M -> 1.4B`, `s42, s137`) + Level 7A/7C + dual Page's $L$ tests | **CLOSED** | Section 6 |",
        "| **Points 9, 38** | Batch 2 out-of-sample replication (+18 fresh chains on `360M` & `1.7B`, `s42, s137`) + stratified-pooled `n=36` chains | **CLOSED** | Section 7 |",
        "| **Point 8** | Matched 4-condition `co_occurring` suite (`160M`, `360M`, `1.7B`, `s42, s137`) vs. `separate` DiD | **CLOSED** | Section 8 |",
        "| **Point 28A/28B** | Conditional `OLMo-2-0425-1B` stretch | **Option 28B** | Deferred cleanly (Waves 1–5 100% complete) |",
    ])

    out_md = REV_DIR / "PHASE2_EXECUTION_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}, {out_md}, and updated {master_dir / 'master_tables.json'}")
    return summary


if __name__ == "__main__":
    build_phase2_report()
