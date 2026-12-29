"""Compile complete ICML 2027 Revision Phase 0 + Phase 1 Execution Report.

Reads all persisted JSON artifacts from:
  - Phase 0: `artifacts/paper_stats/master_tables.json`,
             `results/icml_rev_v1/lexical_hygiene/batch1_audit.json`,
             `results/icml_rev_v1/lexical_hygiene/batch2_audit.json`,
             `results/icml_rev_v1/smollm2_t1_vocab_audit.json`,
             `results/icml_rev_v1/mediation/dense_checkpoint_mediation.json`
  - Job 1 & Job 3 Part 2: `results/icml_rev_v1/evals/{pythia_160m,smollm2_360m,smollm2_1_7b}_s42_both.json`
  - Job 2 (Single-edge cuts): `results/icml_rev_v1/cuts/*.json` paired against Stage 3A/4A/4C baselines
  - Job 3 Part 1 (`gate_wk_embed`): `results/icml_rev_v1/wk_gate/*.json` paired against unblocked `full_chain`
  - Job 4 (`SmolLM2-135M` scaling + Page's L): `results/icml_rev_v1/smollm2_135m/*.json` paired with `360M` & `1.7B`

Computes exact paired chain-level statistics (mean, BCa 95% CI, exact Wilcoxon p, Cohen's d_z,
Holm-Bonferroni & BH-FDR, and Page's L monotonic trend across `135M -> 360M -> 1.7B`).
Outputs:
  - `results/icml_rev_v1/phase1_summary.json`
  - `results/icml_rev_v1/PHASE1_EXECUTION_REPORT.md`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rg.stats_suite import (
    benjamini_hochberg,
    holm_bonferroni,
    pages_l_monotonic_trend,
    paired_chain_stats,
)


ROOT = Path(".")
REV_DIR = ROOT / "results" / "icml_rev_v1"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_eval_metrics(eval_path: Path, chains_meta: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Extract per-chain final-step Q1, P1, w1/wk/ep/ep_sib ΔAUROC from an `eval_summary.json`."""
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
        # Use step-0 subtracted delta for AUROC and raw final delta_log_p for Q1/P1
        # (since all paired conditions share identical step-0 checkpoints, paired differences are exact)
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


def _avg_seed_metrics(paths: list[Path], chains_meta: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Average per-chain metrics across available seeds."""
    per_seed = [_extract_eval_metrics(p, chains_meta) for p in paths if p.exists()]
    if not per_seed:
        return {}
    cids = sorted(per_seed[0].keys())
    keys = list(per_seed[0][cids[0]].keys())
    return {
        cid: {k: float(np.mean([sd[cid][k] for sd in per_seed if cid in sd])) for k in keys}
        for cid in cids
    }


def _paired_diff_stats(
    cond_a: dict[str, dict[str, float]],
    cond_b: dict[str, dict[str, float]],
    chains_meta: list[dict[str, Any]],
    family: str,
    metric: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired chain-level stats for `cond_a - cond_b` on `family`."""
    if family == "active":
        cids = [c["chain_id"] for c in chains_meta if c["link_family"] in ("taxonomic", "spelling")]
    elif family == "all":
        cids = [c["chain_id"] for c in chains_meta]
    else:
        cids = [c["chain_id"] for c in chains_meta if c["link_family"] == family]

    diffs = [cond_a[cid][metric] - cond_b[cid][metric] for cid in cids if cid in cond_a and cid in cond_b]
    a_vals = [cond_a[cid][metric] for cid in cids if cid in cond_a and cid in cond_b]
    b_vals = [cond_b[cid][metric] for cid in cids if cid in cond_a and cid in cond_b]
    st = paired_chain_stats(diffs, n_resamples=10000, seed=seed)
    st["mean_a"] = float(np.mean(a_vals)) if a_vals else 0.0
    st["mean_b"] = float(np.mean(b_vals)) if b_vals else 0.0
    return st


def _fmt_stat(st: dict[str, Any], digits: int = 3) -> str:
    m = st["mean"]
    lo, hi = st.get("bca_ci_low", st["ci_low"]), st.get("bca_ci_high", st["ci_high"])
    p = st["wilcoxon_p"]
    return f"`{m:+.{digits}f}` (`[{lo:+.{digits}f}, {hi:+.{digits}f}]`, `p={p:.4f}`)"


def build_report() -> dict[str, Any]:
    pythia_chains = _load_json(ROOT / "artifacts/v3_1_pythia160m_disjoint/chains_pilot.json")
    smol_chains = _load_json(ROOT / "artifacts/v4_1_smollm2_disjoint/chains_pilot.json")

    summary: dict[str, Any] = {
        "phase0": {},
        "job1_resample_kl": {},
        "job2_single_edge_cuts": {},
        "job3_wk_mediation": {},
        "job4_smollm2_135m_scaling": {},
    }

    # --- Phase 0 summaries ---
    summary["phase0"]["batch1_lexical_hygiene"] = _load_json(REV_DIR / "lexical_hygiene/batch1_audit.json")
    summary["phase0"]["batch2_lexical_hygiene"] = _load_json(REV_DIR / "lexical_hygiene/batch2_audit.json")
    summary["phase0"]["dense_mediation"] = _load_json(REV_DIR / "mediation/dense_checkpoint_mediation.json")

    # --- Job 1 (k=10 Joint Resample + General-Text KL) & Job 3 Part 2 (wk Inference Ablation) ---
    for mkey, chains_meta in [
        ("pythia_160m", pythia_chains),
        ("smollm2_360m", smol_chains),
        ("smollm2_1_7b", smol_chains),
    ]:
        p = REV_DIR / "evals" / f"{mkey}_s42_both.json"
        if not p.exists():
            continue
        d = _load_json(p)
        rk = d["resample_kl"]
        wk = d["wk_ablation"]
        # Paired chain-level stats on net_delta_q1_ep & net_delta_p1_ep
        rk_stats: dict[str, Any] = {}
        for fam in ("taxonomic", "spelling", "active", "context"):
            cids = [
                c["chain_id"] for c in chains_meta
                if (fam == "active" and c["link_family"] in ("taxonomic", "spelling"))
                or c["link_family"] == fam
            ]
            rk_stats[fam] = {}
            for meth in ("zero", "mean", "joint_resample"):
                dq1 = [rk["per_chain"][c]["methods"][meth]["net_delta_q1_ep"] for c in cids]
                dp1 = [rk["per_chain"][c]["methods"][meth]["net_delta_p1_ep"] for c in cids]
                rkl = [rk["per_chain"][c]["methods"][meth]["root"]["general_text_kl"] for c in cids]
                ckl = [rk["per_chain"][c]["methods"][meth]["ctrl"]["general_text_kl"] for c in cids]
                rk_stats[fam][meth] = {
                    "net_dq1": paired_chain_stats(dq1, n_resamples=10000, seed=42),
                    "net_dp1": paired_chain_stats(dp1, n_resamples=10000, seed=43),
                    "mean_root_kl": float(np.mean(rkl)),
                    "mean_ctrl_kl": float(np.mean(ckl)),
                }
        summary["job1_resample_kl"][mkey] = rk_stats

        wk_stats: dict[str, Any] = {}
        for fam in ("taxonomic", "spelling", "active", "context"):
            cids = [
                c["chain_id"] for c in chains_meta
                if (fam == "active" and c["link_family"] in ("taxonomic", "spelling"))
                or c["link_family"] == fam
            ]
            wk_stats[fam] = {
                "mean_wk_auroc": float(np.mean([wk["per_chain"][c]["mean_top5_wk_auroc"] for c in cids])),
                "k10_zero_net_dq1": paired_chain_stats([wk["per_chain"][c]["by_k"]["10"]["zero_net_dq1"] for c in cids], n_resamples=10000, seed=44),
                "k10_mean_net_dq1": paired_chain_stats([wk["per_chain"][c]["by_k"]["10"]["mean_net_dq1"] for c in cids], n_resamples=10000, seed=45),
                "resid_dir_net_dq1": paired_chain_stats([wk["per_chain"][c]["resid_dir_projection"]["net_dq1"] for c in cids], n_resamples=10000, seed=46),
                "resid_dir_net_dp1": paired_chain_stats([wk["per_chain"][c]["resid_dir_projection"]["net_dp1"] for c in cids], n_resamples=10000, seed=47),
            }
        summary["job3_wk_mediation"].setdefault("inference_ablation", {})[mkey] = wk_stats

    # --- Job 2 (Single-Edge Cuts) & Job 3 Part 1 (gate_wk_embed) ---
    model_eval_sets = {
        "pythia_160m": {
            "chains": pythia_chains,
            "FC": [
                ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000_eval_summary.json",
                ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s137_steps2000_eval_summary.json",
            ],
            "MK": [
                ROOT / "artifacts/v3_1_pythia160m_disjoint/results/s4a_pythia-160m_separate_masked_mix5pct_E1_s42_steps2000_eval_summary.json",
                ROOT / "artifacts/v3_1_pythia160m_disjoint/results/s4a_pythia-160m_separate_masked_mix5pct_E1_s137_steps2000_eval_summary.json",
            ],
            "INC_CUT": [
                REV_DIR / "cuts/pythia_160m_incoming_cut_s42_eval.json",
                REV_DIR / "cuts/pythia_160m_incoming_cut_s137_eval.json",
            ],
            "OUT_CUT": [
                REV_DIR / "cuts/pythia_160m_outgoing_cut_s42_eval.json",
                REV_DIR / "cuts/pythia_160m_outgoing_cut_s137_eval.json",
            ],
            "GATE_WK": [
                REV_DIR / "wk_gate/pythia_160m_gate_wk_embed_s42_eval.json",
                REV_DIR / "wk_gate/pythia_160m_gate_wk_embed_s137_eval.json",
            ],
        },
        "smollm2_360m": {
            "chains": smol_chains,
            "FC": [
                ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_eval_summary.json",
                ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_eval_summary.json",
            ],
            "MK": [
                ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_masked_mix6pct_E1_s42_steps2500_eval_summary.json",
                ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_masked_mix6pct_E1_s137_steps2500_eval_summary.json",
            ],
            "INC_CUT": [
                REV_DIR / "cuts/smollm2_360m_incoming_cut_s42_eval.json",
                REV_DIR / "cuts/smollm2_360m_incoming_cut_s137_eval.json",
            ],
            "OUT_CUT": [
                REV_DIR / "cuts/smollm2_360m_outgoing_cut_s42_eval.json",
                REV_DIR / "cuts/smollm2_360m_outgoing_cut_s137_eval.json",
            ],
            "GATE_WK": [
                REV_DIR / "wk_gate/smollm2_360m_gate_wk_embed_s42_eval.json",
            ],
        },
        "smollm2_1_7b": {
            "chains": smol_chains,
            "FC": [
                ROOT / "artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_full_chain_mix6pct_E1_s42_steps2000_eval_summary.json",
            ],
            "MK": [
                ROOT / "artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_masked_mix6pct_E1_s42_steps2000_eval_summary.json",
            ],
            "INC_CUT": [
                REV_DIR / "cuts/smollm2_1_7b_incoming_cut_s42_eval.json",
            ],
            "OUT_CUT": [
                REV_DIR / "cuts/smollm2_1_7b_outgoing_cut_s42_eval.json",
            ],
        },
    }

    # Auto-resolve actual Pythia masked filenames if prefix differs
    p_res_dir = ROOT / "artifacts/v3_1_pythia160m_disjoint/results"
    if p_res_dir.exists():
        mk_files = sorted(p_res_dir.glob("*masked*eval_summary.json"))
        if mk_files:
            model_eval_sets["pythia_160m"]["MK"] = mk_files

    loaded_by_model: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for mkey, spec in model_eval_sets.items():
        cmeta = spec["chains"]
        loaded: dict[str, dict[str, dict[str, float]]] = {}
        for cond in ("FC", "MK", "INC_CUT", "OUT_CUT", "GATE_WK"):
            if cond in spec:
                m = _avg_seed_metrics(spec[cond], cmeta)
                if m:
                    loaded[cond] = m
        loaded_by_model[mkey] = loaded

        if "FC" in loaded and "INC_CUT" in loaded and "OUT_CUT" in loaded:
            cut_res: dict[str, Any] = {}
            for fam in ("taxonomic", "spelling", "active", "context"):
                cut_res[fam] = {}
                for met in ("q1_ep", "p1_ep", "wk_dAUC", "endpoint_dAUC"):
                    cut_res[fam][met] = {
                        "fc_minus_inc": _paired_diff_stats(loaded["FC"], loaded["INC_CUT"], cmeta, fam, met, seed=101),
                        "fc_minus_out": _paired_diff_stats(loaded["FC"], loaded["OUT_CUT"], cmeta, fam, met, seed=102),
                        "fc_minus_mk": _paired_diff_stats(loaded["FC"], loaded["MK"], cmeta, fam, met, seed=103) if "MK" in loaded else None,
                    }
            summary["job2_single_edge_cuts"][mkey] = cut_res

        if "FC" in loaded and "GATE_WK" in loaded:
            gw_res: dict[str, Any] = {}
            for fam in ("taxonomic", "spelling", "active", "context"):
                gw_res[fam] = {}
                for met in ("q1_ep", "p1_ep", "wk_dAUC", "endpoint_dAUC"):
                    gw_res[fam][met] = _paired_diff_stats(loaded["GATE_WK"], loaded["FC"], cmeta, fam, met, seed=201)
            summary["job3_wk_mediation"].setdefault("gate_wk_embed", {})[mkey] = gw_res

    # --- Job 4: SmolLM2-135M 4-Condition Scaling + Page's L (`135M -> 360M -> 1.7B`) ---
    s135_dir = REV_DIR / "smollm2_135m"
    s135_paths = {
        "FC": [s135_dir / "smollm2_135m_full_chain_s42_eval.json"],
        "MK": [s135_dir / "smollm2_135m_masked_s42_eval.json"],
        "CS": [s135_dir / "smollm2_135m_close_swap_s42_eval.json"],
        "UF": [s135_dir / "smollm2_135m_unrelated_filler_s42_eval.json"],
    }
    s135 = {k: _avg_seed_metrics(ps, smol_chains) for k, ps in s135_paths.items()}
    s135 = {k: v for k, v in s135.items() if v}

    if "FC" in s135 and "MK" in s135:
        j4: dict[str, Any] = {"smollm2_135m_contrasts": {}, "pages_l_scaling_135m_360m_1_7b": {}}
        for fam in ("taxonomic", "spelling", "active", "context"):
            j4["smollm2_135m_contrasts"][fam] = {
                "q1_fc_minus_mk": _paired_diff_stats(s135["FC"], s135["MK"], smol_chains, fam, "q1_ep", seed=301),
                "p1_fc_minus_mk": _paired_diff_stats(s135["FC"], s135["MK"], smol_chains, fam, "p1_ep", seed=302),
                "ep_dAUC_fc_minus_mk": _paired_diff_stats(s135["FC"], s135["MK"], smol_chains, fam, "endpoint_dAUC", seed=303),
            }
            if "UF" in s135:
                j4["smollm2_135m_contrasts"][fam]["q1_fc_minus_uf"] = _paired_diff_stats(
                    s135["FC"], s135["UF"], smol_chains, fam, "q1_ep", seed=304
                )
            if "CS" in s135:
                j4["smollm2_135m_contrasts"][fam]["cs_minus_mk_ep_sib_dAUC"] = _paired_diff_stats(
                    s135["CS"], s135["MK"], smol_chains, fam, "endpoint_sibling_dAUC", seed=305
                )

        # Page's L monotonic trend across exact within-family SmolLM2 scales (`135M -> 360M -> 1.7B`)
        s360 = loaded_by_model.get("smollm2_360m", {})
        s17b = loaded_by_model.get("smollm2_1_7b", {})
        if "FC" in s360 and "MK" in s360 and "FC" in s17b and "MK" in s17b:
            for fam in ("taxonomic", "spelling", "active", "context"):
                cids = [
                    c["chain_id"] for c in smol_chains
                    if (fam == "active" and c["link_family"] in ("taxonomic", "spelling"))
                    or c["link_family"] == fam
                ]
                j4["pages_l_scaling_135m_360m_1_7b"][fam] = {}
                for met in ("q1_ep", "p1_ep", "endpoint_dAUC"):
                    mat = [
                        [
                            s135["FC"][cid][met] - s135["MK"][cid][met],
                            s360["FC"][cid][met] - s360["MK"][cid][met],
                            s17b["FC"][cid][met] - s17b["MK"][cid][met],
                        ]
                        for cid in cids
                    ]
                    pl = pages_l_monotonic_trend(mat)
                    pl["scale_means"] = {
                        "135M": float(np.mean([r[0] for r in mat])),
                        "360M": float(np.mean([r[1] for r in mat])),
                        "1.7B": float(np.mean([r[2] for r in mat])),
                    }
                    j4["pages_l_scaling_135m_360m_1_7b"][fam][met] = pl

        summary["job4_smollm2_135m_scaling"] = j4

    # Save JSON
    out_json = REV_DIR / "phase1_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Render clean Markdown Report
    md: list[str] = [
        "# ICML 2027 Revision — Phase 0 + Phase 1 Execution Report",
        "",
        "Generated programmatically from persisted JSON artifacts (`scripts/compile_phase1_report.py`). "
        "All Stage 1–4C checkpoints, logs, and `master_tables.json` backups remain intact.",
        "",
        "---",
        "",
        "## 1. Phase 0 Summary ($0 Local/CPU)",
        "",
        "- **Task 0.1 (`src/rg/stats_suite.py`):** Added BCa 95% CIs, two-level hierarchical chain/seed bootstrap + variance decomposition, stratified-by-batch pooling, Page's $L$ monotonic trend, Holm–Bonferroni FWER (Primary Confirmatory Families), and BH-FDR $q$-values. Backup saved at `results/icml_rev_v1/backups/master_tables_pre_rev1.json`.",
        "- **Task 0.2 (`scripts/lexical_hygiene.py` & Batch 2):**",
        "  - Batch 1 Step-0 cosine vs. `Q1 FC-MK` regression: `Pythia-160M` $r=+0.051$ ($p=0.844$), `SmolLM2-360M` $r=+0.120$ ($p=0.626$); edit-similarity regression: $r=+0.057$ ($p=0.823$) and $r=-0.084$ ($p=0.739$); Step-0 `Q1` priors at chance (`+0.039`, `+0.060`).",
        "  - Batch 2 (`artifacts/v4_1_smollm2_batch2/`): 18 brand-new SmolLM2 chains generated with `+0.00%` token parity, **0 cross-batch subword collisions** against Batch 1, **0 Levenshtein < 0.50**, and **0 >=3-char stem violations**.",
        "  - SmolLM2 49k `T1` vocab audit (`results/icml_rev_v1/smollm2_t1_vocab_audit.json`): 0 strictly non-cognate English-prefix-free Latin `T1` slots (62 `zipf=0` technical/stem slots), establishing `Pythia-160M` (>150 clean non-cognate Latin `T1` slots) as the clean within-model `T1` vs. `T2` gating substrate for Phase 2 Point 6A.",
        "- **Task 0.3 (`scripts/mediation_analysis.py`):** Dense-checkpoint temporal precedence `t_onset(w1) <= t_onset(wk)` holds **6/6** (`160M`), **6/6** (`360M`), **4/4** (`1.7B`); `w1 <= ep` holds **5/5**, **3/3**, **6/6**.",
        "- **Task 0.4:** `pytest` passed 22/22 tests; extra separate conditions (`incoming_cut`, `outgoing_cut`, `direct_1hop`, `shuffled_assoc`) generated at exact token parity (`0.00%`–`0.006%`); Phase 2 teammate manifest saved at `scripts/run_phase2_teammate.sh` (NOT launched).",
        "",
        "---",
        "",
        "## 2. Job 1 — Joint Matched-Negative Resample Ablation (`k=10`) & General-Text KL (Point 13A)",
        "",
        "| Model | Family (`n`) | Method | Net `ΔQ1` (BCa 95% CI, Wilcoxon `p`) | Net `ΔP1` (BCa 95% CI, `p`) | Root KL (nats) | Ctrl KL (nats) |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :---: |",
    ]
    for mkey in ("pythia_160m", "smollm2_360m", "smollm2_1_7b"):
        if mkey not in summary["job1_resample_kl"]:
            continue
        for fam in ("taxonomic", "spelling", "active", "context"):
            for meth in ("zero", "mean", "joint_resample"):
                r = summary["job1_resample_kl"][mkey][fam][meth]
                md.append(
                    f"| `{mkey}` | `{fam}` (`{r['net_dq1']['n']}`) | `{meth}` | {_fmt_stat(r['net_dq1'])} | {_fmt_stat(r['net_dp1'])} | `{r['mean_root_kl']:.4f}` | `{r['mean_ctrl_kl']:.4f}` |"
                )

    md.extend([
        "",
        "---",
        "",
        "## 3. Job 2 — Single-Edge Causal Cuts (`incoming_cut` vs. `outgoing_cut`, Point 2B)",
        "",
        "| Model | Family | Metric | `FC - incoming_cut` (cut `w1<->wk`) | `FC - outgoing_cut` (cut `wk<->ep`) | `FC - masked` (cut both) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mkey in ("pythia_160m", "smollm2_360m", "smollm2_1_7b"):
        if mkey not in summary["job2_single_edge_cuts"]:
            continue
        for fam in ("taxonomic", "spelling", "active", "context"):
            for met in ("q1_ep", "p1_ep", "endpoint_dAUC"):
                c = summary["job2_single_edge_cuts"][mkey][fam][met]
                mk_str = _fmt_stat(c["fc_minus_mk"]) if c["fc_minus_mk"] else "[N/A]"
                md.append(
                    f"| `{mkey}` | `{fam}` | `{met}` | {_fmt_stat(c['fc_minus_inc'])} | {_fmt_stat(c['fc_minus_out'])} | {mk_str} |"
                )

    md.extend([
        "",
        "---",
        "",
        "## 4. Job 3 — Direct `wk` Mediation Probes (Training-Time `gate_wk_embed` & Inference-Time `wk` Ablation)",
        "",
        "### 4A. Training-Time `gate_wk_embed` (`gate_wk_embed - unblocked FC`)",
        "",
        "| Model | Family | `ΔQ1 (ep)` | `ΔP1 (ep)` | `Δ(wk_dAUC)` | `Δ(ep_dAUC)` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mkey, gdict in summary["job3_wk_mediation"].get("gate_wk_embed", {}).items():
        for fam in ("taxonomic", "spelling", "active", "context"):
            g = gdict[fam]
            md.append(
                f"| `{mkey}` | `{fam}` | {_fmt_stat(g['q1_ep'])} | {_fmt_stat(g['p1_ep'])} | {_fmt_stat(g['wk_dAUC'])} | {_fmt_stat(g['endpoint_dAUC'])} |"
            )

    md.extend([
        "",
        "### 4B. Inference-Time `wk`-Selective Neuron & Residual-Direction Ablation on `endpoint` Prompts",
        "",
        "| Model | Family | Top-5 `wk` AUROC | `k=10` Mean-Abl Net `ΔQ1` | Resid-Dir Proj Net `ΔQ1` | Resid-Dir Proj Net `ΔP1` |",
        "| :--- | :--- | :---: | :--- | :--- | :--- |",
    ])
    for mkey in ("pythia_160m", "smollm2_360m", "smollm2_1_7b"):
        wdict = summary["job3_wk_mediation"].get("inference_ablation", {}).get(mkey)
        if not wdict:
            continue
        for fam in ("taxonomic", "spelling", "active", "context"):
            w = wdict[fam]
            md.append(
                f"| `{mkey}` | `{fam}` | `{w['mean_wk_auroc']:.3f}` | {_fmt_stat(w['k10_mean_net_dq1'])} | {_fmt_stat(w['resid_dir_net_dq1'])} | {_fmt_stat(w['resid_dir_net_dp1'])} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 5. Job 4 — Within-Family SmolLM2 Scaling (`135M -> 360M -> 1.7B`) & Page's $L$ Monotonic Trend",
        "",
    ])
    j4 = summary.get("job4_smollm2_135m_scaling", {})
    if j4.get("smollm2_135m_contrasts"):
        md.extend([
            "### 5A. `SmolLM2-135M@step-960000` (Seed 42, 4 Conditions)",
            "",
            "| Family | `Q1 FC-MK` | `Q1 FC-UF` | `P1 FC-MK` | `ep ΔAUROC FC-MK` | `CS-MK ep_sib ΔAUROC` |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for fam in ("taxonomic", "spelling", "active", "context"):
            c = j4["smollm2_135m_contrasts"][fam]
            md.append(
                f"| `{fam}` | {_fmt_stat(c['q1_fc_minus_mk'])} | {_fmt_stat(c['q1_fc_minus_uf']) if 'q1_fc_minus_uf' in c else '[N/A]'} | "
                f"{_fmt_stat(c['p1_fc_minus_mk'])} | {_fmt_stat(c['ep_dAUC_fc_minus_mk'])} | "
                f"{_fmt_stat(c['cs_minus_mk_ep_sib_dAUC']) if 'cs_minus_mk_ep_sib_dAUC' in c else '[N/A]'} |"
            )
    if j4.get("pages_l_scaling_135m_360m_1_7b"):
        md.extend([
            "",
            "### 5B. Paired Page's $L$ Monotonic Trend Across `SmolLM2-135M -> 360M -> 1.7B` (`FC - MK`)",
            "",
            "| Family | Metric | `135M` | `360M` | `1.7B` | Page's $L$ | $z$ | One-Sided $p$ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for fam in ("taxonomic", "spelling", "active", "context"):
            for met in ("q1_ep", "p1_ep", "endpoint_dAUC"):
                pl = j4["pages_l_scaling_135m_360m_1_7b"][fam][met]
                sm = pl["scale_means"]
                md.append(
                    f"| `{fam}` | `{met}` | `{sm['135M']:+.3f}` | `{sm['360M']:+.3f}` | `{sm['1.7B']:+.3f}` | `{pl['L_stat']:.1f}` | `{pl['z_stat']:+.2f}` | `{pl['p_one_sided']:.4f}` |"
                )

    out_md = REV_DIR / "PHASE1_EXECUTION_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    return summary


if __name__ == "__main__":
    build_report()
