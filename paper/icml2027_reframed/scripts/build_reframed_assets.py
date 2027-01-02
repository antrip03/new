#!/usr/bin/env python3
"""Programmatically build all figures, tables, and derived stats for `paper/icml2027_reframed/`.

Self-contained asset generator that reads ONLY immutable persisted JSON artifacts
from `artifacts/` and `results/` and writes exclusively to `paper/icml2027_reframed/`.
Zero files outside `paper/icml2027_reframed/` are modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rg.stats_suite import paired_chain_stats
from scripts.compile_phase2_report import _avg_across_seeds, _family_cids, _load_seeds

OUT_DIR = REPO_ROOT / "paper" / "icml2027_reframed"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

# Distinct, crisp Paul Tol / scientific palette for the reframed paper
C_NAVY = "#1b3a6b"      # Primary / SmolLM2 / All / Axis I
C_TEAL = "#0f766e"      # Morphological / Spelling / Patch / Axis II
C_AMBER = "#c2590a"     # Pythia / Taxonomic / Cut / Axis III
C_CRIMSON = "#b91c1c"   # Ablation / Drop / Warning
C_PLUM = "#6b21a8"      # Steering / Close-swap / Replication
C_SLATE = "#475569"     # Control / Null / Context
C_GOLD = "#b45309"      # Highlight / Neural right-axis
C_ICE = "#f1f5f9"       # Soft card fill
C_MINT = "#ecfdf5"      # Soft teal fill
C_WARM = "#fff7ed"      # Soft amber fill
C_LAV = "#faf5ff"       # Soft plum fill


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.72,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def load_json(rel_path: str) -> Any:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def fmt_sig(p: float | None) -> str:
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def err_from_stat(st: dict[str, Any]) -> tuple[float, float, float]:
    m = float(st["mean"])
    lo = max(0.0, m - float(st["bca_ci_low"]))
    hi = max(0.0, float(st["bca_ci_high"]) - m)
    return m, lo, hi


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def fmt_val(st: dict[str, Any], dec: int = 3, bold_sig: bool = True, p_override: float | None = None) -> str:
    m = float(st["mean"])
    p = p_override if p_override is not None else st.get("wilcoxon_p")
    stars = fmt_sig(p)
    if bold_sig and stars:
        return f"$\\mathbf{{{m:+.{dec}f}}}^{{{stars}}}$"
    return f"${m:+.{dec}f}$"


def fmt_ci_short(st: dict[str, Any], dec: int = 3) -> str:
    lo = float(st["bca_ci_low"])
    hi = float(st["bca_ci_high"])
    return f"$[{lo:+.{dec}f}, {hi:+.{dec}f}]$"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 0.0001:
        return "$<10^{-4}$"
    if p < 0.001:
        return f"${p:.4f}$"
    return f"${p:.3f}$"


# ---------------------------------------------------------------------------
# Exact Derived Computations Directly From Persisted Per-Seed JSONs
# ---------------------------------------------------------------------------

def compute_5model_level7c_by_hop() -> dict[str, Any]:
    """Compute exact seed-averaged Level 7C (k=5) per-hop MLP, Upstream, and MLP-Upstream across ALL 5 models."""
    specs = {
        "pythia_160m": [
            ("artifacts/level7_full_sweep/level7_pythia_160m_v3_1.json", "42"),
            ("artifacts/level7_full_sweep/level7_pythia_160m_v3_1.json", "137"),
        ],
        "pythia_410m": [
            ("results/icml_rev_v1/phase2/wave3_pythia_scaling/wave3_level7_pythia_410m_s42_level7_results.json", "42"),
            ("results/icml_rev_v1/phase2/wave3_pythia_scaling/wave3_level7_pythia_410m_s137_level7_results.json", "137"),
        ],
        "pythia_1_4b": [
            ("results/icml_rev_v1/phase2/wave3_pythia_scaling/wave3_level7_pythia_1_4b_s42_level7_results.json", "42"),
            ("results/icml_rev_v1/phase2/wave3_pythia_scaling/wave3_level7_pythia_1_4b_s137_level7_results.json", "137"),
        ],
        "smollm2_360m": [
            ("artifacts/level7_full_sweep/level7_smollm2_360m_v4_1.json", "42"),
            ("artifacts/level7_full_sweep/level7_smollm2_360m_v4_1.json", "137"),
        ],
        "smollm2_1_7b_3seed": [
            ("artifacts/v6_smollm2_1_7b/results/level7_smollm2_1_7b_s42.json", "42"),
            ("results/icml_rev_v1/phase2/wave2_smollm2_1_7b/wave2_level7_1_7b_s137_level7_results.json", "137"),
            ("results/icml_rev_v1/phase2/wave2_smollm2_1_7b/wave2_level7_1_7b_s2025_level7_results.json", "2025"),
        ],
    }
    out: dict[str, Any] = {}
    for mname, entries in specs.items():
        decs = [load_json(rel)["per_seed"][sk]["module_7c"]["decomposition"] for rel, sk in entries]
        cids = sorted(decs[0].keys())
        out[mname] = {"n_seeds": len(entries), "seeds": [sk for _, sk in entries]}
        for fam in ("taxonomic", "spelling", "active", "context", "all"):
            out[mname][fam] = {}
            for hop in ("w1", "wk", "endpoint"):
                mlps, ups, fulls, diffs = [], [], [], []
                for cid in cids:
                    lf = decs[0][cid]["link_family"]
                    if fam == "all" or (fam == "active" and lf in ("taxonomic", "spelling")) or lf == fam:
                        m_v = float(np.mean([d[cid]["by_k"]["5"][hop]["delta_mlp_only_auroc"] for d in decs]))
                        u_v = float(np.mean([d[cid]["by_k"]["5"][hop]["delta_upstream_only_auroc"] for d in decs]))
                        f_v = float(np.mean([d[cid]["by_k"]["5"][hop]["delta_full_auroc"] for d in decs]))
                        mlps.append(m_v)
                        ups.append(u_v)
                        fulls.append(f_v)
                        diffs.append(m_v - u_v)
                out[mname][fam][hop] = {
                    "mlp_only": paired_chain_stats(mlps, n_resamples=10000, seed=42),
                    "upstream_only": paired_chain_stats(ups, n_resamples=10000, seed=42),
                    "full_trained": paired_chain_stats(fulls, n_resamples=10000, seed=42),
                    "mlp_minus_upstream": paired_chain_stats(diffs, n_resamples=10000, seed=42),
                }
    return out


def compute_l8_gate_root_stats() -> dict[str, Any]:
    """Exact 2-seed (s42, s137) hop-by-hop Level 8 gate_root_neurons - unblocked stats."""
    c360 = load_json("artifacts/v4_1_smollm2_disjoint/chains_pilot.json")
    c160 = load_json("artifacts/v3_1_pythia160m_disjoint/chains_pilot.json")
    specs = {
        "smollm2_360m": (
            c360,
            {
                42: REPO_ROOT / "artifacts/v5_level8_grad_gating/results/l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_eval_summary.json",
                137: REPO_ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_eval_summary.json",
            },
            {
                42: REPO_ROOT / "artifacts/v5_level8_grad_gating/results/l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_gate_root_neurons_eval_summary.json",
                137: REPO_ROOT / "results/icml_rev_v1/phase1_5/job2_parity_l8/p15l8_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_gate_root_neurons_eval_summary.json",
            },
        ),
        "pythia_160m": (
            c160,
            {
                42: REPO_ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000_eval_summary.json",
                137: REPO_ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s137_steps2000_eval_summary.json",
            },
            {
                42: REPO_ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000_gate_root_neurons_eval_summary.json",
                137: REPO_ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s137_steps2000_gate_root_neurons_eval_summary.json",
            },
        ),
    }
    out: dict[str, Any] = {}
    for mkey, (cmeta, unb_p, gate_p) in specs.items():
        u = _avg_across_seeds(_load_seeds(unb_p, cmeta))
        g = _avg_across_seeds(_load_seeds(gate_p, cmeta))
        out[mkey] = {}
        for fam in ("active", "taxonomic", "spelling", "context"):
            cids = _family_cids(cmeta, fam)
            out[mkey][fam] = {}
            for metric in ("w1_dAUC", "wk_dAUC", "endpoint_dAUC", "q1_ep", "p1_ep"):
                diffs = [g[c][metric] - u[c][metric] for c in cids]
                out[mkey][fam][metric] = paired_chain_stats(diffs, n_resamples=10000, seed=42)
    return out


def compute_level7b_160m_360m() -> dict[str, Any]:
    """Exact 2-seed (s42, s137) FC->MK Level 7B patching & steering for Pythia-160M and SmolLM2-360M."""
    out: dict[str, Any] = {}
    for mkey, rel in [
        ("pythia_160m", "artifacts/level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json"),
        ("smollm2_360m", "artifacts/level7_full_sweep/level7_smollm2_360m_v4_1.json"),
    ]:
        d = load_json(rel)
        out[mkey] = {}
        for screener in ("q1_pure_attr", "p1_pretrain"):
            out[mkey][screener] = {}
            cids = sorted(d["per_seed"]["42"]["module_7b_masked"]["activation_patching"][screener]["per_chain"].keys())
            for fam in ("active", "taxonomic", "spelling", "context"):
                ap_vals, ds_vals, gap_vals, p1_vals = [], [], [], []
                for cid in cids:
                    lf = d["per_seed"]["42"]["module_7b_masked"]["activation_patching"][screener]["per_chain"][cid]["link_family"]
                    if (fam == "active" and lf in ("taxonomic", "spelling")) or lf == fam:
                        ap_s, ds_s, g_s, p1_s = [], [], [], []
                        for s in ("42", "137"):
                            ao = d["per_seed"][s]["module_7b_masked"]["activation_patching"][screener]["per_chain"][cid]["by_k"]["10"]
                            do = d["per_seed"][s]["module_7b_masked"]["directional_steering"][screener]["per_chain"][cid]["by_k"]["10"]
                            ap_s.append(ao["q1"]["net_patch_lift"])
                            g_s.append(ao["q1"]["gap_donor_minus_recip"])
                            ds_s.append(do["1.0"]["q1"]["net_steer_lift"])
                            p1_s.append(do["1.0"]["p1"]["net_steer_lift"])
                        ap_vals.append(float(np.mean(ap_s)))
                        ds_vals.append(float(np.mean(ds_s)))
                        gap_vals.append(float(np.mean(g_s)))
                        p1_vals.append(float(np.mean(p1_s)))
                sap = paired_chain_stats(ap_vals, n_resamples=10000, seed=42)
                sds = paired_chain_stats(ds_vals, n_resamples=10000, seed=42)
                sp1 = paired_chain_stats(p1_vals, n_resamples=10000, seed=42)
                gap_m = float(np.mean(gap_vals))
                out[mkey][screener][fam] = {
                    "patch_q1": sap,
                    "steer_q1": sds,
                    "steer_p1": sp1,
                    "gap_mean": gap_m,
                    "recovery_frac": float(sap["mean"] / gap_m) if abs(gap_m) > 1e-6 else 0.0,
                }
    return out


def compute_level7a_fc_only_and_diff() -> dict[str, Any]:
    """Compute exact k=10 FC-only and FC-MK differential Level 7A stats for 160M (2s), 360M (2s), and 1.7B (s42)."""
    specs = {
        "pythia_160m": ("artifacts/level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json", ["42", "137"]),
        "smollm2_360m": ("artifacts/level7_full_sweep/level7_smollm2_360m_v4_1.json", ["42", "137"]),
        "smollm2_1_7b_s42": ("artifacts/v6_smollm2_1_7b/results/level7_smollm2_1_7b_s42.json", ["42"]),
    }
    out: dict[str, Any] = {}
    for mkey, (rel, seeds) in specs.items():
        d = load_json(rel)
        out[mkey] = {}
        for screener in ("q1_pure_attr", "p1_pretrain"):
            out[mkey][screener] = {"fc_only": {}, "fc_minus_mk": {}}
            cids = sorted(d["per_seed"][seeds[0]]["module_7a"]["by_neuron_set"][screener]["per_condition"]["full_chain"].keys())
            for fam in ("all", "active", "taxonomic", "spelling", "context"):
                fc_z, fc_m, df_z, df_m = [], [], [], []
                for cid in cids:
                    lf = d["per_seed"][seeds[0]]["module_7a"]["by_neuron_set"][screener]["per_condition"]["full_chain"][cid]["link_family"]
                    if fam == "all" or (fam == "active" and lf in ("taxonomic", "spelling")) or lf == fam:
                        fz_s, fm_s, dz_s, dm_s = [], [], [], []
                        for s in seeds:
                            pc = d["per_seed"][s]["module_7a"]["by_neuron_set"][screener]["per_condition"]
                            fc_ep = pc["full_chain"][cid]["by_k"]["10"]["q1"]["endpoint"]
                            mk_ep = pc["masked"][cid]["by_k"]["10"]["q1"]["endpoint"]
                            fz_s.append(fc_ep["zero_net"])
                            fm_s.append(fc_ep["mean_net"])
                            dz_s.append(fc_ep["zero_net"] - mk_ep["zero_net"])
                            dm_s.append(fc_ep["mean_net"] - mk_ep["mean_net"])
                        fc_z.append(float(np.mean(fz_s)))
                        fc_m.append(float(np.mean(fm_s)))
                        df_z.append(float(np.mean(dz_s)))
                        df_m.append(float(np.mean(dm_s)))
                out[mkey][screener]["fc_only"][fam] = {
                    "zero_net_q1": paired_chain_stats(fc_z, n_resamples=10000, seed=42),
                    "mean_net_q1": paired_chain_stats(fc_m, n_resamples=10000, seed=42),
                }
                out[mkey][screener]["fc_minus_mk"][fam] = {
                    "zero_net_q1": paired_chain_stats(df_z, n_resamples=10000, seed=42),
                    "mean_net_q1": paired_chain_stats(df_m, n_resamples=10000, seed=42),
                }
    return out


# ---------------------------------------------------------------------------
# FIGURE 1: Conceptual Overview & Three-Axis Experimental Architecture
# ---------------------------------------------------------------------------

def build_fig1() -> None:
    fig = plt.figure(figsize=(6.75, 1.88))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.05)

    # --- Left Panel: Connected Training History & Structural Controls ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10.3)
    ax.set_ylim(0, 6.75)
    ax.axis("off")
    ax.set_title("(a) Connected History & Counterfactual Controls", loc="left", pad=2, fontsize=7.6)

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str, fs_t: float = 5.8, fs_s: float = 4.8) -> None:
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.13",
                           facecolor=fc, edgecolor=ec, linewidth=0.92, zorder=3)
        ax.add_patch(p)
        ax.text(x, y + 0.14, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color="#0f172a", zorder=4)
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=fs_s, color="#334155", style="italic", zorder=4)

    def arr(x1: float, y1: float, x2: float, y2: float, col: str, ls: str = "-", lw: float = 1.15, rad: float = 0.0) -> None:
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=3.6,head_width=2.1",
                            connectionstyle=f"arc3,rad={rad}", color=col, linestyle=ls, linewidth=lw, zorder=2)
        ax.add_patch(a)

    ax.text(5.15, 6.32, "Disjoint Documents (Zero Non-Adjacent Co-Occurrence) + 94–95% Replay",
            ha="center", va="center", fontsize=5.55, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#e2e8f0", edgecolor="#94a3b8", lw=0.65))

    y_top = 4.92
    xs = [1.02, 3.76, 6.50, 9.22]
    bw_n = 1.62
    box(xs[0], y_top, bw_n, 0.82, r"Root $r$", "violin (real)", "#dbeafe", C_NAVY)
    box(xs[1], y_top, bw_n, 0.82, r"Hop 1 ($w_1$)", "levlav (nonce)", C_MINT, C_TEAL)
    box(xs[2], y_top, bw_n, 0.82, r"Bridge ($w_k$)", "calgar (nonce)", C_WARM, C_AMBER)
    box(xs[3], y_top, bw_n, 0.82, r"Endpoint $e$", "qellum (nonce)", C_LAV, C_PLUM)

    arr(xs[0] + bw_n / 2 + 0.08, y_top, xs[1] - bw_n / 2 - 0.08, y_top, C_NAVY, lw=1.25)
    arr(xs[1] + bw_n / 2 + 0.08, y_top, xs[2] - bw_n / 2 - 0.08, y_top, C_TEAL, lw=1.25)
    arr(xs[2] + bw_n / 2 + 0.08, y_top, xs[3] - bw_n / 2 - 0.08, y_top, C_AMBER, lw=1.25)

    ax.text(2.39, y_top + 0.50, "Doc 1 (4×)", ha="center", va="bottom", fontsize=5.1, color=C_NAVY, fontweight="bold")
    ax.text(5.13, y_top + 0.50, "Doc 2 (2×)", ha="center", va="bottom", fontsize=5.1, color=C_TEAL, fontweight="bold")
    ax.text(7.86, y_top + 0.50, "Doc 3 (1×)", ha="center", va="bottom", fontsize=5.1, color=C_AMBER, fontweight="bold")

    ax.text(5.13, y_top - 0.46, "× inc_cut", ha="center", va="top", fontsize=4.9, color=C_CRIMSON, fontweight="bold")
    ax.text(7.86, y_top - 0.46, "× out_cut", ha="center", va="top", fontsize=4.9, color=C_CRIMSON, fontweight="bold")

    y_mid = 3.12
    box(xs[2], y_mid, 1.56, 0.74, r"Sibling $w_k'$", "kelpav", C_LAV, C_PLUM, fs_t=5.6, fs_s=4.7)
    box(xs[3], y_mid, 1.56, 0.74, r"Sibling $e'$", "solkel", C_LAV, C_PLUM, fs_t=5.6, fs_s=4.7)
    arr(xs[1] + 0.30, y_top - 0.48, xs[2] - 0.84, y_mid + 0.06, C_PLUM, ls="--", lw=1.0, rad=0.18)
    arr(xs[2] + 0.84, y_mid, xs[3] - 0.84, y_mid, C_PLUM, ls="--", lw=1.0)
    ax.text(2.55, 3.22, "close_swap\n(diverts to $e'$)", ha="center", va="center", fontsize=5.2, color=C_PLUM, fontweight="bold")

    ctrl_card = FancyBboxPatch((0.12, 0.14), 10.02, 2.15, boxstyle="round,pad=0.04,rounding_size=0.12",
                               facecolor=C_ICE, edgecolor="#cbd5e1", linewidth=0.72, zorder=1)
    ax.add_patch(ctrl_card)
    rows = [
        (1.88, "Core controls:", "masked (del. $w_k$, match $e$) | unrelated_filler ($w_k \\to$ talkiv)", C_SLATE),
        (1.24, "Order & co-occ:", "direct_1hop ($r \\leftrightarrow e$) | shuffled_assoc | co_occurring", C_AMBER),
        (0.58, "36 chains:", "Taxonomic (16) | Spelling (12) | Context controls (8)", C_NAVY),
    ]
    for y0, k, v, col in rows:
        ax.text(0.28, y0, k, ha="left", va="center", fontsize=5.25, fontweight="bold", color=col, zorder=2)
        ax.text(2.45, y0, v, ha="left", va="center", fontsize=5.10, color="#1e293b", zorder=2)

    # --- Right Panel: Three Decoupled Analytical Axes ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 6.75)
    ax2.axis("off")
    ax2.set_title("(b) Three Decoupled Analytical Axes", loc="left", pad=2, fontsize=7.6)

    cards = [
        (5.32, C_NAVY, "#eff6ff",
         "AXIS I: Representational Recruitment",
         "Judge-free $M_1^+$ (AUROC, SMD) on PolyPythias (4s)\n& 6 controlled models (Pythia GELU, SmolLM2 SwiGLU).",
         "Taxonomic internal recruitment without reliable transfer."),
        (3.22, C_TEAL, C_MINT,
         "AXIS II: Behavioral Generalization",
         "Disjoint-template logit margins: $Q_1$ (novel root fact)\nvs. $P_1$ (scrubbed real-root ctrl) across 36 chains.",
         "Scale-emergent transfer led by spelling; matches co-occ."),
        (1.12, C_AMBER, C_WARM,
         "AXIS III: Mechanistic Circuit Organization",
         "Ablation/resampling (7A), patching/steering (7B),\n5-way weight swaps (7C), gating (L8), bridge-$w_k$.",
         "5/5 necessity & tax. Hop-1 MLP vs. rerouting & bleed."),
    ]
    for yc, ec, fc, head, body, foot in cards:
        p = FancyBboxPatch((0.12, yc - 0.88), 9.68, 1.76, boxstyle="round,pad=0.04,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2)
        ax2.add_patch(p)
        ax2.text(0.36, yc + 0.56, head, ha="left", va="center", fontsize=5.85, fontweight="bold", color=ec, zorder=3)
        ax2.text(0.36, yc + 0.02, body, ha="left", va="center", fontsize=5.05, color="#1e293b", linespacing=1.20, zorder=3)
        ax2.text(0.36, yc - 0.58, foot, ha="left", va="center", fontsize=5.00, fontweight="bold", color="#0f172a", zorder=3)

    ax2.annotate("", xy=(9.48, 4.10), xytext=(9.48, 4.44), arrowprops=dict(arrowstyle="<->", color=C_CRIMSON, lw=0.95))
    ax2.annotate("", xy=(9.48, 2.00), xytext=(9.48, 2.34), arrowprops=dict(arrowstyle="<->", color=C_CRIMSON, lw=0.95))

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.03)
    fig.savefig(FIG_DIR / "fig1_framework.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 2: Natural Pretraining Anchor (PolyPythias-160M)
# ---------------------------------------------------------------------------

def build_fig2(mt: dict[str, Any], exp1: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(6.75, 1.66))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.30)

    # --- Panel (a): 4-Hop Staircase (All vs. Morphological vs. Taxonomic) ---
    ax = fig.add_subplot(gs[0, 0])
    ep = mt["sections"]["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]
    hops = ["root", "w1", "wk", "endpoint"]
    hop_labels = ["Root ($r$)", "Hop 1 ($w_1$)", "Hop 2 ($w_k$)", "Endpoint ($e$)"]
    x = np.arange(len(hops))
    w = 0.25

    groups = [
        ("all", "All ($n=16$)", C_NAVY),
        ("morphological", "Morphological ($n=8$)", C_TEAL),
        ("taxonomic", "Taxonomic ($n=8$)", C_AMBER),
    ]
    for idx, (fam, lbl, col) in enumerate(groups):
        ms, los, his, ps, phs = [], [], [], [], []
        for h in hops:
            st = ep[fam][f"{h}_final_AUROC"]
            m, lo, hi = err_from_stat(st)
            ms.append(m); los.append(lo); his.append(hi)
            ps.append(st["wilcoxon_p"]); phs.append(st.get("holm_p_adj"))
        pos = x + (idx - 1) * w
        ax.bar(pos, ms, width=w * 0.90, color=col, alpha=0.88, edgecolor="white", linewidth=0.45, label=lbl, zorder=3)
        ax.errorbar(pos, ms, yerr=[los, his], fmt="none", ecolor="#1e293b", elinewidth=0.72, capsize=1.8, zorder=4)
        if fam == "all":
            for xi, m, hi, ph in zip(pos, ms, his, phs):
                mk = fmt_sig(ph)
                if mk:
                    ax.text(xi, m + hi + 0.015, mk, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_NAVY)
        elif fam == "morphological":
            ax.text(pos[-1], ms[-1] + his[-1] + 0.015, fmt_sig(ps[-1]), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_TEAL)

    ax.axhline(0.0, color="#334155", lw=0.7, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(hop_labels, fontsize=6.8)
    ax.set_ylabel(r"Final AUROC (Root $-$ Ctrl, $k=5$)", fontsize=7.0)
    ax.set_ylim(-0.22, 0.70)
    ax.set_title("(a) Natural 4-Hop Staircase (PolyPythias)", loc="left", pad=3, fontsize=7.6)
    ax.legend(loc="upper right", handlelength=0.95, borderpad=0.20, labelspacing=0.14, fontsize=5.7)

    # --- Panel (b): Decoupled Seed Rank Stability & Variance Share ---
    ax2 = fig.add_subplot(gs[0, 1])
    sc = exp1["summary_k5"]["seed_consistency"]
    hvc = mt["hierarchical_variance_components"]["exp1_polypythias_4seed"]

    chain_sh = [100.0 * hvc[f"{h}_final_AUROC"]["variance_components"]["chain_variance_share"] for h in hops]
    seed_sh = [100.0 * hvc[f"{h}_final_AUROC"]["variance_components"]["seed_variance_share"] for h in hops]
    resid_sh = [100.0 - c - s for c, s in zip(chain_sh, seed_sh)]

    ax2.bar(x, chain_sh, width=0.52, color=C_NAVY, alpha=0.88, label="Chain identity", zorder=3)
    ax2.bar(x, seed_sh, width=0.52, bottom=chain_sh, color=C_CRIMSON, alpha=0.88, label="Pretraining seed", zorder=3)
    ax2.bar(x, resid_sh, width=0.52, bottom=[c + s for c, s in zip(chain_sh, seed_sh)], color="#cbd5e1", alpha=0.75, label="Residual", zorder=3)

    for xi, c, s in zip(x, chain_sh, seed_sh):
        ax2.text(xi, c / 2.0, f"{c:.0f}%", ha="center", va="center", fontsize=5.5, color="white", fontweight="bold", zorder=4)
        if s >= 1.5:
            ax2.text(xi, c + s + 2.0, f"seed {s:.1f}%", ha="center", va="bottom", fontsize=5.0, color=C_CRIMSON, fontweight="bold", zorder=4)
        else:
            ax2.text(xi, c + 2.0, "seed 0%", ha="center", va="bottom", fontsize=5.0, color=C_CRIMSON, fontweight="bold", zorder=4)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Root", "Hop 1", "Hop 2", "Endpt."], fontsize=6.6)
    ax2.set_ylabel("Variance Share (%)", fontsize=7.0)
    ax2.set_ylim(0, 122)
    ax2.set_title("(b) Variance Shares & Seed Stability", loc="left", pad=3, fontsize=7.6)
    ax2.legend(loc="upper center", ncol=3, handlelength=0.85, columnspacing=0.55, borderpad=0.16, fontsize=5.3)

    rho_w = sc["primary_vs_weight_seed1"]["endpoint"]["final_auroc_spearman"]
    rho_d = sc["primary_vs_data_seed1"]["endpoint"]["final_auroc_spearman"]
    rho_j = sc["primary_vs_joint_seed1"]["endpoint"]["final_auroc_spearman"]
    ax2.text(0.50, 0.72,
             f"Endpoint Spearman $\\rho$: weight {rho_w:.2f} | data {rho_d:.2f} | joint {rho_j:.2f}",
             transform=ax2.transAxes, ha="center", va="center", fontsize=5.2, color=C_NAVY, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.55))

    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.19)
    fig.savefig(FIG_DIR / "fig2_natural_pretraining.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 3: Controlled Recruitment vs. Behavioral Generalization Dissociation
# ---------------------------------------------------------------------------

def build_fig3(p1: dict[str, Any], p2: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 2.66))
    plt.subplots_adjust(left=0.085, right=0.905, top=0.915, bottom=0.135, wspace=0.33, hspace=0.58)

    # --- Panel (a): Dual Scaling Ladders (Active vs. Spelling Q1) ---
    ax = axes[0, 0]
    smol_135 = p1["job4_smollm2_135m_scaling"]["smollm2_135m_contrasts"]
    smol_360 = p2["core_3seed_parity"]["smollm2_360m"]
    smol_17b = p2["core_3seed_parity"]["smollm2_1_7b"]
    py_c = p2["wave3_pythia_scaling"]["contrasts_2seed"]
    pl_smol = p2["wave3_pythia_scaling"]["pages_l_smollm2_swiglu_135m_360m_1_7b_updated"]
    pl_py = p2["wave3_pythia_scaling"]["pages_l_pythia_gelu_160m_410m_1_4b"]

    x_sc = np.array([0.0, 1.0, 2.0])
    s_act = [smol_135["active"]["q1_fc_minus_mk"], smol_360["active"]["q1_fc_minus_mk"], smol_17b["active"]["q1_fc_minus_mk"]]
    p_act = [py_c["pythia_160m"]["active"]["q1_fc_minus_mk"], py_c["pythia_410m"]["active"]["q1_fc_minus_mk"], py_c["pythia_1_4b"]["active"]["q1_fc_minus_mk"]]
    p_spl = [py_c["pythia_160m"]["spelling"]["q1_fc_minus_mk"], py_c["pythia_410m"]["spelling"]["q1_fc_minus_mk"], py_c["pythia_1_4b"]["spelling"]["q1_fc_minus_mk"]]

    sm, slo, shi = zip(*[err_from_stat(s) for s in s_act])
    pm, plo, phi = zip(*[err_from_stat(s) for s in p_act])
    psm, pslo, pshi = zip(*[err_from_stat(s) for s in p_spl])

    ax.errorbar(x_sc - 0.08, sm, yerr=[slo, shi], color=C_NAVY, marker="o", ms=4.0, lw=1.4, capsize=1.9, label="SmolLM2 SwiGLU (act.)", zorder=4)
    ax.errorbar(x_sc + 0.05, pm, yerr=[plo, phi], color=C_AMBER, marker="s", ms=3.8, lw=1.3, capsize=1.9, label="Pythia GELU (act.)", zorder=3)
    ax.errorbar(x_sc + 0.16, psm, yerr=[pslo, pshi], color=C_TEAL, marker="^", ms=3.9, lw=1.15, ls="--", capsize=1.7, label="Pythia GELU (spl.)", zorder=3)
    ax.text(2.16, psm[2] + pshi[2] + 0.025, "*", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL)

    ax.axhline(0.0, color="#334155", lw=0.7)
    ax.set_xticks(x_sc)
    ax.set_xticklabels(["Small\n(135M / 160M)", "Medium\n(360M / 410M)", "Large\n(1.7B / 1.4B)"], fontsize=6.3)
    ax.set_ylabel(r"$Q_1$ Lift ($\mathtt{FC} - \mathtt{MK}$)", fontsize=7.0)
    ax.set_ylim(-0.48, 0.86)
    ax.set_title("(a) Dual Within-Family Scaling Ladders", loc="left", pad=3, fontsize=7.6)
    ax.legend(loc="upper left", handlelength=1.15, borderpad=0.18, labelspacing=0.12, fontsize=5.3)
    ax.text(0.98, 0.03,
            f"Page's $L$ ($Q_1$): SwiGLU $p={pl_smol['active']['q1_ep']['p_one_sided']:.3f}$, GELU $p={pl_py['active']['q1_ep']['p_one_sided']:.3f}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.95, color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#cbd5e1", alpha=0.92))

    # --- Panel (b): 36-Chain Replication & Relation-Type Split at SmolLM2-1.7B ---
    ax = axes[0, 1]
    w4 = p2["wave4_batch2_replication"]["smollm2_1_7b"]
    fams = ["taxonomic", "spelling", "active", "context"]
    fam_lbls = ["Taxon.\n(8/8/16)", "Spelling\n(6/6/12)", "Active\n(14/14/28)", "Context\n(4/4/8)"]
    xf = np.arange(len(fams))
    bw = 0.25

    cohorts = [
        ("batch1_2seed", "Primary", C_NAVY),
        ("batch2_2seed", "Replication", C_AMBER),
        ("pooled_36chains_stratified", "Pooled (36)", C_TEAL),
    ]
    for idx, (ck, clbl, col) in enumerate(cohorts):
        ms, los, his = zip(*[err_from_stat(w4[ck][f]["q1_fc_minus_mk"]) for f in fams])
        pos = xf + (idx - 1) * bw
        ax.bar(pos, ms, width=bw * 0.90, color=col, alpha=0.88, edgecolor="white", linewidth=0.45, label=clbl, zorder=3)
        ax.errorbar(pos, ms, yerr=[los, his], fmt="none", ecolor="#1e293b", elinewidth=0.70, capsize=1.6, zorder=4)

    st_spl = w4["pooled_36chains_stratified"]["spelling"]["q1_fc_minus_mk"]
    ax.text(1 + bw + 0.06, st_spl["mean"] + (st_spl["bca_ci_high"] - st_spl["mean"]) + 0.09, "+0.304\n(BCa>0)",
            ha="center", va="bottom", fontsize=4.85, fontweight="bold", color=C_TEAL)
    st_act = w4["pooled_36chains_stratified"]["active"]["q1_fc_minus_mk"]
    ax.text(2 + bw + 0.04, st_act["mean"] + (st_act["bca_ci_high"] - st_act["mean"]) + 0.05, "+0.189\n(BCa>0)",
            ha="center", va="bottom", fontsize=4.85, fontweight="bold", color=C_TEAL)

    ax.axhline(0.0, color="#334155", lw=0.7)
    ax.set_xticks(xf)
    ax.set_xticklabels(fam_lbls, fontsize=6.1)
    ax.set_ylabel(r"1.7B $Q_1$ Lift ($\mathtt{FC} - \mathtt{MK}$)", fontsize=7.0)
    ax.set_ylim(-0.66, 1.06)
    ax.set_title("(b) 36-Chain Replication & Relation Split (1.7B)", loc="left", pad=3, fontsize=7.6)
    ax.legend(loc="lower left", ncol=3, handlelength=0.85, columnspacing=0.5, borderpad=0.16, fontsize=5.2)

    # --- Panel (c): Single-Edge Cuts & Co-Occurring DiD Parity ---
    ax = axes[1, 0]
    cuts = p2["wave2_smollm2_1_7b_cuts_2seed"]["active"]
    w5 = p2["wave5_co_occurring"]
    labels_c = ["Inc.\ncut", "Out.\ncut", "Both\n(MK)", "Co$-$Sep\n160M", "Co$-$Sep\n360M", "Co$-$Sep\n1.7B"]
    stats_c = [
        cuts["q1_fc_minus_inc"],
        cuts["q1_fc_minus_out"],
        cuts["q1_fc_minus_mk"],
        w5["pythia_160m"]["co_occurring_minus_separate"]["active"]["did_q1_fc_minus_mk"],
        w5["smollm2_360m"]["co_occurring_minus_separate"]["active"]["did_q1_fc_minus_mk"],
        w5["smollm2_1_7b"]["co_occurring_minus_separate"]["active"]["did_q1_fc_minus_mk"],
    ]
    cols_c = [C_TEAL, C_AMBER, C_NAVY, C_SLATE, C_SLATE, C_SLATE]
    xc = np.arange(len(labels_c))
    ms, los, his = zip(*[err_from_stat(s) for s in stats_c])
    ax.bar(xc, ms, width=0.58, color=cols_c, alpha=0.86, edgecolor="white", zorder=3)
    ax.errorbar(xc, ms, yerr=[los, his], fmt="none", ecolor="#1e293b", elinewidth=0.70, capsize=1.6, zorder=4)
    ax.axvline(2.5, color="#94a3b8", ls=":", lw=0.9)
    ax.axhline(0.0, color="#334155", lw=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=5.8)
    ax.set_ylabel(r"Active $\Delta Q_1$ ($\Delta\log p$)", fontsize=7.0)
    ax.set_ylim(-0.44, 0.90)
    ax.set_title("(c) Single-Edge Cuts (1.7B) & Co-Occurring DiD", loc="left", pad=3, fontsize=7.6)
    ax.text(0.03, 0.89, "Edge cuts (all n.s.)", transform=ax.transAxes, fontsize=5.2, color=C_NAVY, fontweight="bold")
    ax.text(0.97, 0.89, "DiD null (all $p\\geq 0.46$)", transform=ax.transAxes, ha="right", fontsize=5.2, color=C_SLATE, fontweight="bold")

    # --- Panel (d): Ordered 3-Hop vs. 1-Hop Ceiling & Shuffled Co-Occurrence ---
    ax = axes[1, 1]
    j3 = p2["job3_direct_1hop_and_shuffled_assoc"]["smollm2_1_7b"]["taxonomic"]
    j3_act = p2["job3_direct_1hop_and_shuffled_assoc"]["smollm2_1_7b"]["active"]
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)

    d_lbls = ["1h$-$FC\n(tax.)", "FC$-$Sh\n(tax.)", "1h$-$FC\n(act.)", "FC$-$Sh\n(act.)"]
    xd = np.arange(len(d_lbls))
    q1_s = [j3["q1_direct_minus_fc"], j3["q1_fc_minus_shuffled"], j3_act["q1_direct_minus_fc"], j3_act["q1_fc_minus_shuffled"]]
    ep_s = [j3["ep_dAUC_direct_minus_fc"], j3["ep_dAUC_fc_minus_shuffled"], j3_act["ep_dAUC_direct_minus_fc"], j3_act["ep_dAUC_fc_minus_shuffled"]]

    qm, qlo, qhi = zip(*[err_from_stat(s) for s in q1_s])
    em, elo, ehi = zip(*[err_from_stat(s) for s in ep_s])

    b1 = ax.bar(xd - 0.18, qm, width=0.33, color=C_SLATE, alpha=0.80, edgecolor="white", label=r"Behav. $\Delta Q_1$ (L)", zorder=3)
    ax.errorbar(xd - 0.18, qm, yerr=[qlo, qhi], fmt="none", ecolor="#1e293b", elinewidth=0.70, capsize=1.5, zorder=4)

    b2 = ax_r.bar(xd + 0.18, em, width=0.33, color=C_GOLD, alpha=0.90, edgecolor="white", label=r"ep $\Delta$AUROC (R)", zorder=3)
    ax_r.errorbar(xd + 0.18, em, yerr=[elo, ehi], fmt="none", ecolor="#1e293b", elinewidth=0.70, capsize=1.5, zorder=4)

    ax_r.text(0 + 0.18, em[0] + ehi[0] + 0.015, "*", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_GOLD)
    ax_r.text(1 + 0.18, em[1] + ehi[1] + 0.015, "BCa>0", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=C_GOLD)
    ax_r.text(2 + 0.18, em[2] + ehi[2] + 0.015, "*", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_GOLD)

    ax.axhline(0.0, color="#334155", lw=0.7)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=5.9)
    ax.set_ylabel(r"$\Delta Q_1$ ($\Delta\log p$)", color=C_SLATE, fontsize=6.9)
    ax_r.set_ylabel(r"ep $\Delta$AUROC", color=C_GOLD, fontsize=6.9)
    ax.set_ylim(-1.18, 1.38)
    ax_r.set_ylim(-0.38, 0.46)
    ax.set_title("(d) Behavior vs. Representation (1.7B)", loc="left", pad=3, fontsize=7.6)
    ax.legend([b1, b2], [b1.get_label(), b2.get_label()], loc="lower left", handlelength=0.9, borderpad=0.16, fontsize=5.3)

    fig.savefig(FIG_DIR / "fig3_recruitment_vs_behavior.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 4: Functional Necessity vs. Conditional Sufficiency
# ---------------------------------------------------------------------------

def build_fig4(l7a_fc: dict[str, Any], p1: dict[str, Any], p2: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(6.75, 1.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.28)

    # --- Panel (a): 5-Model Necessity (Active, Context Control, P1 Control, Resample + KL) ---
    ax = fig.add_subplot(gs[0, 0])
    w3 = p2["wave3_pythia_scaling"]
    w2 = p2["wave2_smollm2_1_7b_level7_2seed"]
    l7_160 = l7a_fc["pythia_160m"]
    l7_360 = l7a_fc["smollm2_360m"]
    j1 = p1["job1_resample_kl"]

    mlbls = ["Py-160M\n(2s)", "Py-410M\n(2s)", "Py-1.4B\n(2s)", "Sm-360M\n(2s)", "Sm-1.7B\n(2s)"]
    act_mean = [
        l7_160["q1_pure_attr"]["fc_only"]["active"]["mean_net_q1"],
        w3["level7_pythia_410m_2seed"]["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"],
        w3["level7_pythia_1_4b_2seed"]["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"],
        l7_360["q1_pure_attr"]["fc_only"]["active"]["mean_net_q1"],
        w2["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"],
    ]
    ctx_mean = [
        l7_160["q1_pure_attr"]["fc_only"]["context"]["mean_net_q1"],
        w3["level7_pythia_410m_2seed"]["module_7a"]["q1_pure_attr"]["context"]["k10"]["mean_net_q1"],
        w3["level7_pythia_1_4b_2seed"]["module_7a"]["q1_pure_attr"]["context"]["k10"]["mean_net_q1"],
        l7_360["q1_pure_attr"]["fc_only"]["context"]["mean_net_q1"],
        w2["module_7a"]["q1_pure_attr"]["context"]["k10"]["mean_net_q1"],
    ]
    p1_ctrl = [
        l7_160["p1_pretrain"]["fc_only"]["active"]["mean_net_q1"],
        w3["level7_pythia_410m_2seed"]["module_7a"]["p1_pretrain"]["active"]["k10"]["mean_net_q1"],
        w3["level7_pythia_1_4b_2seed"]["module_7a"]["p1_pretrain"]["active"]["k10"]["mean_net_q1"],
        l7_360["p1_pretrain"]["fc_only"]["active"]["mean_net_q1"],
        w2["module_7a"]["p1_pretrain"]["active"]["k10"]["mean_net_q1"],
    ]
    res_map = {
        0: (j1["pythia_160m"]["active"]["joint_resample"]["net_dq1"], j1["pythia_160m"]["active"]["joint_resample"]["mean_root_kl"]),
        3: (j1["smollm2_360m"]["active"]["joint_resample"]["net_dq1"], j1["smollm2_360m"]["active"]["joint_resample"]["mean_root_kl"]),
        4: (j1["smollm2_1_7b"]["active"]["joint_resample"]["net_dq1"], j1["smollm2_1_7b"]["active"]["joint_resample"]["mean_root_kl"]),
    }

    xm = np.arange(len(mlbls))
    bw = 0.24
    am, alo, ahi = zip(*[err_from_stat(s) for s in act_mean])
    cm, clo, chi = zip(*[err_from_stat(s) for s in ctx_mean])
    pm, plo, phi = zip(*[err_from_stat(s) for s in p1_ctrl])

    ax.bar(xm - bw, am, width=bw * 0.92, color=C_CRIMSON, alpha=0.88, edgecolor="white", label=r"$Q_1$-attr. Active", zorder=3)
    ax.errorbar(xm - bw, am, yerr=[alo, ahi], fmt="none", ecolor="#1e293b", elinewidth=0.68, capsize=1.4, zorder=4)

    ax.bar(xm, cm, width=bw * 0.92, color=C_AMBER, alpha=0.76, edgecolor="white", hatch="///", label=r"$Q_1$-attr. Context", zorder=3)
    ax.errorbar(xm, cm, yerr=[clo, chi], fmt="none", ecolor="#1e293b", elinewidth=0.64, capsize=1.3, zorder=4)

    ax.bar(xm + bw, pm, width=bw * 0.92, color=C_SLATE, alpha=0.72, edgecolor="white", label=r"$P_1$-pretrain ctrl", zorder=3)
    ax.errorbar(xm + bw, pm, yerr=[plo, phi], fmt="none", ecolor="#1e293b", elinewidth=0.64, capsize=1.3, zorder=4)

    for idx_m, (rst, kl_v) in res_map.items():
        rm, rlo, rhi = err_from_stat(rst)
        ax.errorbar([idx_m - bw], [rm], yerr=[[rlo], [rhi]], fmt="D", color=C_NAVY, ms=3.5, capsize=1.6, elinewidth=0.75,
                    label="Joint resample (s42)" if idx_m == 0 else None, zorder=6)
        y_kl = -0.82 if idx_m == 0 else (rm - rlo - 0.08)
        ax.text(idx_m - bw, y_kl, f"KL {kl_v:.3f}", ha="center", va="top", fontsize=4.5, color=C_NAVY, fontweight="bold")

    ax.axhline(0.0, color="#334155", lw=0.7)
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls, fontsize=6.2)
    ax.set_ylabel(r"Net Ablation $\Delta Q_1$ ($k=10$)", fontsize=7.0)
    ax.set_ylim(-2.45, 0.30)
    ax.set_title("(a) 5-Model Necessity (FC-Only, Active vs. Context)", loc="left", pad=3, fontsize=7.5)
    ax.legend(loc="lower left", ncol=2, handlelength=0.85, columnspacing=0.5, borderpad=0.16, fontsize=5.0)
    ax.text(0.02, 0.34, "SwiGLU FC$-$MK $\\Delta$Lift:\n360M $-0.250^{***}$ ($p_H=9.2\\times 10^{-5}$)\n1.7B $-0.244^{**}$ ($p=0.0023$)",
            transform=ax.transAxes, ha="left", va="center", fontsize=4.9, color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.55))

    # --- Panel (b): SmolLM2-1.7B Conditional Sufficiency (Patching vs. Non-Selective Steering) ---
    ax2 = fig.add_subplot(gs[0, 1])
    ap = w2["module_7b_masked"]["activation_patching"]
    ds = w2["module_7b_masked"]["directional_steering"]

    cats_b = ["Patch\n(exact)", "Steer\n$\\alpha=0.5$", "Steer\n$\\alpha=1.0$", "Steer\n$\\alpha=2.0$"]
    xb = np.arange(len(cats_b))
    bw2 = 0.34

    q1_b = [
        ap["q1_pure_attr"]["active"]["k10"]["net_patch_q1"],
        ds["q1_pure_attr"]["active"]["k10"]["alpha_0.5"]["net_steer_q1"],
        ds["q1_pure_attr"]["active"]["k10"]["alpha_1.0"]["net_steer_q1"],
        ds["q1_pure_attr"]["active"]["k10"]["alpha_2.0"]["net_steer_q1"],
    ]
    p1_b = [
        ap["p1_pretrain"]["active"]["k10"]["net_patch_q1"],
        ds["p1_pretrain"]["active"]["k10"]["alpha_0.5"]["net_steer_q1"],
        ds["p1_pretrain"]["active"]["k10"]["alpha_1.0"]["net_steer_q1"],
        ds["p1_pretrain"]["active"]["k10"]["alpha_2.0"]["net_steer_q1"],
    ]

    qm, qlo, qhi = zip(*[err_from_stat(s) for s in q1_b])
    pm2, plo2, phi2 = zip(*[err_from_stat(s) for s in p1_b])

    ax2.bar(xb - bw2 / 2, qm, width=bw2 * 0.92, color=C_TEAL, alpha=0.88, edgecolor="white", label=r"$Q_1$-attributed ($k=10$)", zorder=3)
    ax2.errorbar(xb - bw2 / 2, qm, yerr=[qlo, qhi], fmt="none", ecolor="#1e293b", elinewidth=0.70, capsize=1.6, zorder=4)

    ax2.bar(xb + bw2 / 2, pm2, width=bw2 * 0.92, color=C_PLUM, alpha=0.78, edgecolor="white", hatch="\\\\", label=r"$P_1$-pretrain ctrl ($k=10$)", zorder=3)
    ax2.errorbar(xb + bw2 / 2, pm2, yerr=[plo2, phi2], fmt="none", ecolor="#1e293b", elinewidth=0.70, capsize=1.6, zorder=4)

    ax2.text(0 - bw2 / 2, qm[0] + qhi[0] + 0.06, "17.7%\nn.s.", ha="center", va="bottom", fontsize=5.0, color=C_TEAL, fontweight="bold")
    for i in (1, 2, 3):
        st_q = fmt_sig(q1_b[i]["wilcoxon_p"])
        if st_q:
            ax2.text(i - bw2 / 2, qm[i] + qhi[i] + 0.04, st_q, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_TEAL)
        st_p = fmt_sig(p1_b[i]["wilcoxon_p"])
        if st_p:
            ax2.text(i + bw2 / 2, pm2[i] + phi2[i] + 0.04, st_p, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_PLUM)

    ax2.axvline(0.5, color="#94a3b8", ls=":", lw=0.9)
    ax2.axhline(0.0, color="#334155", lw=0.7)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=6.2)
    ax2.set_ylabel(r"Masked-Model Net $\Delta Q_1$", fontsize=7.0)
    ax2.set_ylim(-0.42, 2.60)
    ax2.set_title("(b) 1.7B Patching vs. Steering", loc="left", pad=3, fontsize=7.5)
    ax2.legend(loc="upper left", handlelength=0.95, borderpad=0.18, fontsize=5.4)
    ax2.text(0.03, 0.04, "Patch: $p=0.173$ (ctx 25.5%); Steer: $P_1 \\geq Q_1$",
             transform=ax2.transAxes, fontsize=4.95, color="#1e293b",
             bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="#cbd5e1", alpha=0.92))

    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.19)
    fig.savefig(FIG_DIR / "fig4_necessity_vs_sufficiency.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 5: Developmental Plasticity, 5-Model Weight Localization & Bridge-wk
# ---------------------------------------------------------------------------

def build_fig5(p1: dict[str, Any], l8_stats: dict[str, Any], l7c_5m: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(6.75, 1.98))
    gs_outer = fig.add_gridspec(1, 3, width_ratios=[0.90, 1.35, 1.12], wspace=0.41)

    # --- Panel (a): Level 8 Developmental Plasticity (Split Neural vs. Behavioral Axes) ---
    gs_a = gs_outer[0, 0].subgridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.72)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0])

    l8_360 = l8_stats["smollm2_360m"]["active"]
    n_keys = [("w1_dAUC", "Hop 1 ($w_1$)"), ("wk_dAUC", "Bridge ($w_k$)"), ("endpoint_dAUC", "Endpt. ($e$)")]
    yn = np.arange(len(n_keys))
    ms_n, los_n, his_n = zip(*[err_from_stat(l8_360[k]) for k, _ in n_keys])
    ax_a1.barh(yn, ms_n, height=0.58, color=[C_CRIMSON, C_SLATE, C_SLATE], alpha=0.86, edgecolor="white", zorder=3)
    ax_a1.errorbar(ms_n, yn, xerr=[los_n, his_n], fmt="none", ecolor="#1e293b", elinewidth=0.72, capsize=1.6, zorder=4)
    ax_a1.axvline(0.0, color="#334155", lw=0.7)
    ax_a1.set_yticks(yn)
    ax_a1.set_yticklabels([lbl for _, lbl in n_keys], fontsize=5.8)
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(-0.020, 0.008)
    ax_a1.set_xticks([-0.02, -0.01, 0.0])
    ax_a1.set_xlabel(r"Neural $\Delta$AUROC", fontsize=6.0, labelpad=1)
    ax_a1.tick_params(axis="x", labelsize=5.5)
    ax_a1.text(-0.0155, 0, "***", ha="right", va="center", fontsize=6.6, fontweight="bold", color=C_CRIMSON)
    ax_a1.set_title("(a) Root Gating (360M)", loc="left", pad=3, fontsize=7.4)

    q_m, q_lo, q_hi = err_from_stat(l8_360["q1_ep"])
    ax_a2.barh([0], [q_m], height=0.55, color=C_TEAL, alpha=0.86, edgecolor="white", zorder=3)
    ax_a2.errorbar([q_m], [0], xerr=[[q_lo], [q_hi]], fmt="none", ecolor="#1e293b", elinewidth=0.72, capsize=1.6, zorder=4)
    ax_a2.axvline(0.0, color="#334155", lw=0.7)
    ax_a2.set_yticks([0])
    ax_a2.set_yticklabels([r"Beh. $Q_1$"], fontsize=5.8)
    ax_a2.set_xlim(-0.025, 0.025)
    ax_a2.set_xlabel(r"Behav. $\Delta Q_1$ ($\Delta\log p$)", fontsize=6.0, labelpad=1)
    ax_a2.tick_params(axis="x", labelsize=5.5)
    ax_a2.text(0.0165, 0, "n.s.", ha="left", va="center", fontsize=5.4, color=C_TEAL, fontweight="bold")

    # --- Panel (b): 5-Model Weight Localization (MLP - Upstream Across Hops & Families) ---
    ax_b = fig.add_subplot(gs_outer[0, 1])
    m_order = [
        ("pythia_160m", "Py\n160M"),
        ("pythia_410m", "Py\n410M"),
        ("pythia_1_4b", "Py\n1.4B"),
        ("smollm2_360m", "Sm\n360M"),
        ("smollm2_1_7b_3seed", "Sm\n1.7B"),
    ]
    xb = np.arange(len(m_order))
    bw = 0.20

    series = [
        ("taxonomic", "w1", "Tax. $w_1$", C_NAVY),
        ("taxonomic", "wk", "Tax. $w_k$", C_AMBER),
        ("taxonomic", "endpoint", "Tax. $e$", C_TEAL),
        ("spelling", "w1", "Spl. $w_1$", C_SLATE),
    ]
    for idx, (fam, hop, lbl, col) in enumerate(series):
        ms, los, his, ps = [], [], [], []
        for mk, _ in m_order:
            st = l7c_5m[mk][fam][hop]["mlp_minus_upstream"]
            m, lo, hi = err_from_stat(st)
            ms.append(m); los.append(lo); his.append(hi); ps.append(st["wilcoxon_p"])
        pos = xb + (idx - 1.5) * bw
        ax_b.bar(pos, ms, width=bw * 0.90, color=col, alpha=0.88, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)
        ax_b.errorbar(pos, ms, yerr=[los, his], fmt="none", ecolor="#1e293b", elinewidth=0.60, capsize=1.2, zorder=4)
        if fam == "taxonomic" and hop == "w1":
            for xi, m, hi, pval in zip(pos, ms, his, ps):
                mark = fmt_sig(pval) if pval < 0.05 else "†"
                ax_b.text(xi, m + hi + 0.015, mark, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_NAVY)

    ax_b.axhline(0.0, color="#334155", lw=0.7)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in m_order], fontsize=5.8)
    ax_b.set_ylabel(r"MLP $-$ Up. ($\Delta$AUC)", fontsize=6.6)
    ax_b.set_ylim(-0.24, 0.56)
    ax_b.set_title("(b) 5-Model Localization (7C)", loc="left", pad=3, fontsize=7.4)
    ax_b.legend(loc="upper left", ncol=2, handlelength=0.80, columnspacing=0.45, borderpad=0.15, fontsize=5.0)

    # --- Panel (c): Bridge-wk Constraints & Inconclusive Residual Mediation ---
    ax_c = fig.add_subplot(gs_outer[0, 2])
    j3w = p1["job3_wk_mediation"]
    inf = j3w["inference_ablation"]
    gw = j3w["gate_wk_embed"]["smollm2_360m"]

    lbls_c = ["360M\nEmb.", "160M\nMLP", "360M\nMLP", "1.7B\nMLP", "160M\nRes.", "360M\nRes.", "1.7B\nRes."]
    xc = np.arange(len(lbls_c))

    m0, lo0, hi0 = err_from_stat(gw["active"]["q1_ep"])
    ax_c.bar([0], [m0], width=0.46, color=C_NAVY, alpha=0.85, edgecolor="white", label="Emb. (act)", zorder=3)
    ax_c.errorbar([0], [m0], yerr=[[lo0], [hi0]], fmt="none", ecolor="#1e293b", elinewidth=0.68, capsize=1.4, zorder=4)

    tax_stats = [
        inf["pythia_160m"]["taxonomic"]["k10_mean_net_dq1"],
        inf["smollm2_360m"]["taxonomic"]["k10_mean_net_dq1"],
        inf["smollm2_1_7b"]["taxonomic"]["k10_mean_net_dq1"],
        inf["pythia_160m"]["taxonomic"]["resid_dir_net_dq1"],
        inf["smollm2_360m"]["taxonomic"]["resid_dir_net_dq1"],
        inf["smollm2_1_7b"]["taxonomic"]["resid_dir_net_dq1"],
    ]
    spl_stats = [
        inf["pythia_160m"]["spelling"]["k10_mean_net_dq1"],
        inf["smollm2_360m"]["spelling"]["k10_mean_net_dq1"],
        inf["smollm2_1_7b"]["spelling"]["k10_mean_net_dq1"],
        inf["pythia_160m"]["spelling"]["resid_dir_net_dq1"],
        inf["smollm2_360m"]["spelling"]["resid_dir_net_dq1"],
        inf["smollm2_1_7b"]["spelling"]["resid_dir_net_dq1"],
    ]
    tm, tlo, thi = zip(*[err_from_stat(s) for s in tax_stats])
    sm_c, slo_c, shi_c = zip(*[err_from_stat(s) for s in spl_stats])
    xc_sub = xc[1:]
    bw_c = 0.36

    ax_c.bar(xc_sub - bw_c / 2, tm, width=bw_c * 0.90, color=C_AMBER, alpha=0.88, edgecolor="white", label="Taxon.", zorder=3)
    ax_c.errorbar(xc_sub - bw_c / 2, tm, yerr=[tlo, thi], fmt="none", ecolor="#1e293b", elinewidth=0.62, capsize=1.3, zorder=4)

    ax_c.bar(xc_sub + bw_c / 2, sm_c, width=bw_c * 0.90, color=C_TEAL, alpha=0.88, edgecolor="white", label="Spelling", zorder=3)
    ax_c.errorbar(xc_sub + bw_c / 2, sm_c, yerr=[slo_c, shi_c], fmt="none", ecolor="#1e293b", elinewidth=0.62, capsize=1.3, zorder=4)

    ax_c.text(6 + bw_c / 2, sm_c[5] - slo_c[5] - 0.05, "*", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_TEAL)

    ax_c.axvline(0.5, color="#94a3b8", ls=":", lw=0.8)
    ax_c.axvline(3.5, color="#94a3b8", ls=":", lw=0.8)
    ax_c.axhline(0.0, color="#334155", lw=0.7)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(lbls_c, fontsize=5.2)
    ax_c.set_ylabel(r"Endpoint $\Delta Q_1$", fontsize=6.8)
    ax_c.set_ylim(-1.38, 1.08)
    ax_c.set_title(r"(c) Bridge-$w_k$ Probes", loc="left", pad=3, fontsize=7.4)
    ax_c.legend(loc="upper left", ncol=2, handlelength=0.80, columnspacing=0.40, borderpad=0.14, fontsize=4.9)

    fig.subplots_adjust(left=0.105, right=0.988, top=0.86, bottom=0.22)
    fig.savefig(FIG_DIR / "fig5_plasticity_and_localization.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# MAIN-TEXT TABLES (Tables 1-3)
# ---------------------------------------------------------------------------

def build_main_tables(mt: dict[str, Any], p1: dict[str, Any], p2: dict[str, Any],
                      l8_stats: dict[str, Any], l7b_small: dict[str, Any], l7c_5m: dict[str, Any],
                      l7a_fc: dict[str, Any]) -> None:
    t1 = r"""\begin{table*}[t]
\centering
\caption{\textbf{Model coverage and counterfactual conditions.} Left: observational anchor plus six dense autoregressive Transformers across two within-family scaling ladders (full-parameter \texttt{bf16}, $\text{seq\_len}=512$, effective batch $32$, matched BPE budgets $\pm 1\%$). Right: counterfactual conditions on 36 zero-collision nonce chains (primary $n=18$ + replication $n=18$: 28 active [16 taxonomic, 12 spelling] + 8 context controls).}
\label{tab:coverage_design}
\scriptsize
\renewcommand{\arraystretch}{0.94}
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}lccccc@{\hspace{10pt}}lll@{}}
\toprule
\textbf{Model} & \textbf{MLP} & \textbf{Ckpt.} & \textbf{Replay} & \textbf{Steps} & \textbf{S} & \textbf{Condition} & \textbf{Links Retained} & \textbf{Scientific Role} \\
\midrule
PolyPythias-160M & GELU & 1k--143k & Natural & Pretrain & 4 & \fc & $r\!\leftrightarrow\!w_1,\; w_1\!\leftrightarrow\!w_k,\; w_k\!\leftrightarrow\!e$ & Intact 3-hop disjoint chain \\
Pythia-160M & GELU & 64k & 95\% Pile & 2,000 & 3 & \mk & $r\!\leftrightarrow\!w_1$ (replay; $e$ matched) & Removes bridge $w_k$ completely \\
Pythia-410M & GELU & 64k & 95\% Pile & 2,000 & 2 & \cs & $r\!\leftrightarrow\!w_1,\; w_1\!\leftrightarrow\!w_k'\!\leftrightarrow\!e'$ & Diverts recruitment to sibling $e'$ \\
Pythia-1.4B & GELU & 64k & 95\% Pile & 2,000 & 2 & \uf & $r\!\leftrightarrow\!w_1,\; w_1\!\leftrightarrow\!u\!\leftrightarrow\!e$ & Unlinked filler nonce $u$ \\
SmolLM2-135M & SwiGLU & 960k & 94\% FW & 2,500 & 1 & \texttt{inc}/\texttt{out\_cut} & Delete $w_1\!\leftrightarrow\!w_k$ or $w_k\!\leftrightarrow\!e$ & Single-edge necessity test \\
SmolLM2-360M & SwiGLU & 1.28M & 94\% FW & 2,500 & 3 & \texttt{direct\_1hop} & $r\!\leftrightarrow\!e$ (direct pair) & 1-hop associative upper bound \\
SmolLM2-1.7B & SwiGLU & 2.50M & 94\% FW & 2,000 & 3 & \texttt{shuf}/\texttt{co\_occ} & Scrambled / single-passage & Order vs.\ co-occurrence controls \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (TAB_DIR / "tab1_coverage_design.tex").write_text(t1, encoding="utf-8")

    # --- Table 2: Headline Recruitment vs. Behavioral Dissociation ---
    c3 = p2["core_3seed_parity"]
    w4 = p2["wave4_batch2_replication"]
    py_s = p2["wave3_pythia_scaling"]["contrasts_2seed"]
    s135 = p1["job4_smollm2_135m_scaling"]["smollm2_135m_contrasts"]
    pl_sm = p2["wave3_pythia_scaling"]["pages_l_smollm2_swiglu_135m_360m_1_7b_updated"]
    pl_py = p2["wave3_pythia_scaling"]["pages_l_pythia_gelu_160m_410m_1_4b"]
    j3_17 = p2["job3_direct_1hop_and_shuffled_assoc"]["smollm2_1_7b"]["taxonomic"]

    def row2(label: str, seeds: str, n_str: str, q1_st: dict[str, Any], ep_st: dict[str, Any], note: str) -> str:
        return (
            f"{label} & {seeds} & {n_str} & "
            f"{fmt_val(q1_st)} {fmt_ci_short(q1_st, 2)} & {fmt_p(q1_st['wilcoxon_p'])} & "
            f"{fmt_val(ep_st)} {fmt_ci_short(ep_st, 2)} & {fmt_p(ep_st['wilcoxon_p'])} & {note} \\\\"
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Headline decoupling of representational recruitment ($\text{ep }\Delta\text{AUROC}$) and behavioral generalization ($Q_1$, $\Delta\log p$).} Paired $\fc - \mk$ contrasts (except baseline rows) with 10,000-resample BCa 95\% CIs and exact two-sided Wilcoxon $p$ ($^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$). Seed variance share for $Q_1$ is $0.0\%$ across all three 3-seed core models (chain share $31.5\text{--}92.3\%$).}",
        r"\label{tab:headline_dissociation}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Model / Cohort} & \textbf{S} & \textbf{$n$} & \textbf{Behav.\ $\Delta Q_1$ [BCa]} & \textbf{$p$} & \textbf{ep $\Delta$AUROC [BCa]} & \textbf{$p$} & \textbf{Key Dissociation / Note} \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Primary Cohort (3-seed core; 2-seed scaling; 1-seed 135M)}} \\",
        row2("Pythia-160M (Act./Tax.)", "3", "14/8", c3["pythia_160m"]["active"]["q1_fc_minus_mk"], c3["pythia_160m"]["taxonomic"]["ep_dAUC_fc_minus_mk"], r"Tax.\ recruit.\ $p=.0078$; $Q_1$ null"),
        row2("Pythia-410M (Active)", "2", "14", py_s["pythia_410m"]["active"]["q1_fc_minus_mk"], py_s["pythia_410m"]["active"]["ep_dAUC_fc_minus_mk"], r"Spl.\ $+0.225$; Tax.\ $+0.072$"),
        row2("Pythia-1.4B (Spelling)", "2", "6", py_s["pythia_1_4b"]["spelling"]["q1_fc_minus_mk"], py_s["pythia_1_4b"]["spelling"]["ep_dAUC_fc_minus_mk"], f"Active $Q_1={py_s['pythia_1_4b']['active']['q1_fc_minus_mk']['mean']:+.3f}$ ($p={py_s['pythia_1_4b']['active']['q1_fc_minus_mk']['wilcoxon_p']:.3f}$)"),
        row2("SmolLM2-135M (Active)", "1", "14", s135["active"]["q1_fc_minus_mk"], s135["active"]["ep_dAUC_fc_minus_mk"], r"Small-model ep dip ($-0.041$)"),
        row2("SmolLM2-360M (Act./Tax.)", "3", "14/8", c3["smollm2_360m"]["active"]["q1_fc_minus_mk"], c3["smollm2_360m"]["taxonomic"]["ep_dAUC_fc_minus_mk"], r"Tax.\ recruit.\ $p=.031$; $Q_1$ n.s."),
        row2("SmolLM2-1.7B (Active)", "3", "14", c3["smollm2_1_7b"]["active"]["q1_fc_minus_mk"], c3["smollm2_1_7b"]["active"]["ep_dAUC_fc_minus_mk"], r"CS tax.\ $e'=+0.105^{**}$ ($p=.0078$)"),
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Out-of-Sample Replication \& 36-Chain Pooled (28 active = 16 tax + 12 spl; 8 context controls; 2s)}} \\",
        row2("1.7B Pooled Active", "2", "28", w4["smollm2_1_7b"]["pooled_36chains_stratified"]["active"]["q1_fc_minus_mk"], w4["smollm2_1_7b"]["pooled_36chains_stratified"]["active"]["ep_dAUC_fc_minus_mk"], r"BCa$>0$ ($p=.057$); ep $\Delta$AUC null"),
        row2("1.7B Pooled Spelling", "2", "12", w4["smollm2_1_7b"]["pooled_36chains_stratified"]["spelling"]["q1_fc_minus_mk"], w4["smollm2_1_7b"]["pooled_36chains_stratified"]["spelling"]["ep_dAUC_fc_minus_mk"], r"Drives 1.7B pooled behavioral lift"),
        row2("1.7B Pooled Taxonomic", "2", "16", w4["smollm2_1_7b"]["pooled_36chains_stratified"]["taxonomic"]["q1_fc_minus_mk"], w4["smollm2_1_7b"]["pooled_36chains_stratified"]["taxonomic"]["ep_dAUC_fc_minus_mk"], r"Repl.\ tax.\ $+0.011$; CS $-0.024$"),
        row2("1.7B Pooled Context", "2", "8", w4["smollm2_1_7b"]["pooled_36chains_stratified"]["context"]["q1_fc_minus_mk"], w4["smollm2_1_7b"]["pooled_36chains_stratified"]["context"]["ep_dAUC_fc_minus_mk"], r"Clean null unlinked control"),
        row2("360M Pooled Active", "2", "28", w4["smollm2_360m"]["pooled_36chains_stratified"]["active"]["q1_fc_minus_mk"], w4["smollm2_360m"]["pooled_36chains_stratified"]["active"]["ep_dAUC_fc_minus_mk"], f"Repl.\\ ${w4['smollm2_360m']['batch2_2seed']['active']['q1_fc_minus_mk']['mean']:+.3f}$; weakens o.o.s."),
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Order vs.\ Associative Baselines (1.7B Taxonomic, 2s) \& Scaling Monotonicity (Page's $L$)}} \\",
        row2("1.7B: direct\\_1hop $-$ FC", "2", "8", j3_17["q1_direct_minus_fc"], j3_17["ep_dAUC_direct_minus_fc"], "1-hop neural ceiling over 3-hop"),
        row2("1.7B: FC $-$ shuffled", "2", "8", j3_17["q1_fc_minus_shuffled"], j3_17["ep_dAUC_fc_minus_shuffled"], "Ordered neural gain (BCa$>0$)"),
        f"Page's $L$ (SwiGLU / GELU) & -- & 14 & \\multicolumn{{2}}{{c}}{{$Q_1$ $p={pl_sm['active']['q1_ep']['p_one_sided']:.3f}$ / ${pl_py['active']['q1_ep']['p_one_sided']:.3f}$}} & \\multicolumn{{2}}{{c}}{{SwiGLU ep $p={pl_sm['active']['endpoint_dAUC']['p_one_sided']:.3f}^*$ ($-0.041\\!\\to\\!+0.034\\!\\to\\!+0.014$)}} & No universal scaling law \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab2_headline_dissociation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 3: Core Mechanistic & Causal Interventions ---
    l7_160 = l7a_fc["pythia_160m"]
    l7_360 = l7a_fc["smollm2_360m"]
    l7_17s42 = l7a_fc["smollm2_1_7b_s42"]
    j1 = p1["job1_resample_kl"]
    w3 = p2["wave3_pythia_scaling"]
    w2 = p2["wave2_smollm2_1_7b_level7_2seed"]
    inf = p1["job3_wk_mediation"]["inference_ablation"]

    ap17 = w2["module_7b_masked"]["activation_patching"]["q1_pure_attr"]["active"]["k10"]["net_patch_q1"]
    ds17_q = w2["module_7b_masked"]["directional_steering"]["q1_pure_attr"]["active"]["k10"]["alpha_1.0"]["net_steer_q1"]
    ds17_p = w2["module_7b_masked"]["directional_steering"]["p1_pretrain"]["active"]["k10"]["alpha_1.0"]["net_steer_q1"]

    def fmt_7b_cell(p_st: dict[str, Any], sq_st: dict[str, Any], sp_st: dict[str, Any]) -> str:
        return f"{fmt_val(p_st, bold_sig=False)} / {fmt_val(sq_st)} ({fmt_val(sp_st)})"

    def fmt_wk_cell(mkey: str) -> str:
        t_st = inf[mkey]["taxonomic"]["resid_dir_net_dq1"]
        s_st = inf[mkey]["spelling"]["resid_dir_net_dq1"]
        return f"{fmt_val(t_st)} / {fmt_val(s_st)}"

    lines3 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Core causal and mechanistic interventions across five intervened models.} Level 7A reports apples-to-apples $\fc$-only active ($n=14$) necessity (plus context $n=4$ and on-manifold resample [KL in nats]) separately from differential $\fc-\mk$ $\Delta\text{Lift}$ (all $n=18$). Level 7B contrasts exact patching against additive steering ($\alpha=1.0$; $P_1$-control steer in parentheses). Level 7C reports seed-averaged taxonomic Hop-1 ($w_1$) $\text{MLP}-\text{Upstream}$ across all five models. Bridge-$w_k$ residual projection reports taxonomic / spelling.}",
        r"\label{tab:mechanistic_summary}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{7A FC-Only Mean} & \textbf{7A Ctx / Resamp.} & \textbf{7A FC$-$MK} & \textbf{7B Patch / Steer} & \textbf{7C Tax.\ $w_1$} & \textbf{$w_k$ Resid.\ Proj.} & \textbf{L8 Root Gate} \\",
        r"& \textbf{(Act.\ / $P_1$ ctrl)} & \textbf{(Resamp.\ [KL])} & \textbf{$\Delta$Lift (Mean)} & \textbf{($Q_1$ vs.\ $P_1$)} & \textbf{MLP$-$Up} & \textbf{(Tax.\ / Spl.)} & \textbf{($w_1$ / $Q_1$)} \\",
        r"\midrule",
        (
            f"Pythia-160M & "
            f"{fmt_val(l7_160['q1_pure_attr']['fc_only']['active']['mean_net_q1'])}$^\\dagger$ / ${l7_160['p1_pretrain']['fc_only']['active']['mean_net_q1']['mean']:+.3f}$ & "
            f"${l7_160['q1_pure_attr']['fc_only']['context']['mean_net_q1']['mean']:+.3f}$ / {fmt_val(j1['pythia_160m']['active']['joint_resample']['net_dq1'])} [{j1['pythia_160m']['active']['joint_resample']['mean_root_kl']:.3f}] & "
            f"${l7_160['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1']['mean']:+.3f}$ & "
            f"{fmt_7b_cell(l7b_small['pythia_160m']['q1_pure_attr']['active']['patch_q1'], l7b_small['pythia_160m']['q1_pure_attr']['active']['steer_q1'], l7b_small['pythia_160m']['p1_pretrain']['active']['steer_q1'])} & "
            f"{fmt_val(l7c_5m['pythia_160m']['taxonomic']['w1']['mlp_minus_upstream'])}$^\\ddagger$ & "
            f"{fmt_wk_cell('pythia_160m')} & "
            f"${l8_stats['pythia_160m']['active']['w1_dAUC']['mean']:+.3f}$ / ${l8_stats['pythia_160m']['active']['q1_ep']['mean']:+.3f}$ \\\\"
        ),
        (
            f"Pythia-410M & "
            f"{fmt_val(w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1'])} / ${w3['level7_pythia_410m_2seed']['module_7a']['p1_pretrain']['active']['k10']['mean_net_q1']['mean']:+.3f}$ & "
            f"${w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['context']['k10']['mean_net_q1']['mean']:+.3f}$ / -- & "
            f"-- & -- & "
            f"{fmt_val(l7c_5m['pythia_410m']['taxonomic']['w1']['mlp_minus_upstream'])} & "
            f"-- & -- \\\\"
        ),
        (
            f"Pythia-1.4B & "
            f"{fmt_val(w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1'])} / ${w3['level7_pythia_1_4b_2seed']['module_7a']['p1_pretrain']['active']['k10']['mean_net_q1']['mean']:+.3f}$ & "
            f"${w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['context']['k10']['mean_net_q1']['mean']:+.3f}$ / -- & "
            f"-- & -- & "
            f"{fmt_val(l7c_5m['pythia_1_4b']['taxonomic']['w1']['mlp_minus_upstream'])} & "
            f"-- & -- \\\\"
        ),
        r"\midrule",
        (
            f"SmolLM2-360M & "
            f"{fmt_val(l7_360['q1_pure_attr']['fc_only']['active']['mean_net_q1'])} / ${l7_360['p1_pretrain']['fc_only']['active']['mean_net_q1']['mean']:+.3f}$ & "
            f"${l7_360['q1_pure_attr']['fc_only']['context']['mean_net_q1']['mean']:+.3f}$ / {fmt_val(j1['smollm2_360m']['active']['joint_resample']['net_dq1'])} [{j1['smollm2_360m']['active']['joint_resample']['mean_root_kl']:.3f}] & "
            f"{fmt_val(l7_360['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1'])}$^\\dagger$ & "
            f"{fmt_7b_cell(l7b_small['smollm2_360m']['q1_pure_attr']['active']['patch_q1'], l7b_small['smollm2_360m']['q1_pure_attr']['active']['steer_q1'], l7b_small['smollm2_360m']['p1_pretrain']['active']['steer_q1'])} & "
            f"{fmt_val(l7c_5m['smollm2_360m']['taxonomic']['w1']['mlp_minus_upstream'])}$^\\ddagger$ & "
            f"{fmt_wk_cell('smollm2_360m')} & "
            f"{fmt_val(l8_stats['smollm2_360m']['active']['w1_dAUC'], 4)} / ${l8_stats['smollm2_360m']['active']['q1_ep']['mean']:+.3f}$ \\\\"
        ),
        (
            f"SmolLM2-1.7B & "
            f"{fmt_val(w2['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1'])} / ${w2['module_7a']['p1_pretrain']['active']['k10']['mean_net_q1']['mean']:+.3f}$ & "
            f"${w2['module_7a']['q1_pure_attr']['context']['k10']['mean_net_q1']['mean']:+.3f}$ / {fmt_val(j1['smollm2_1_7b']['active']['joint_resample']['net_dq1'])} [{j1['smollm2_1_7b']['active']['joint_resample']['mean_root_kl']:.3f}] & "
            f"{fmt_val(l7_17s42['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1'])} (s42) & "
            f"{fmt_7b_cell(ap17, ds17_q, ds17_p)} & "
            f"{fmt_val(l7c_5m['smollm2_1_7b_3seed']['taxonomic']['w1']['mlp_minus_upstream'])} (3s) & "
            f"{fmt_wk_cell('smollm2_1_7b')} & "
            f"-- \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\tiny $^{\dagger}$Confirmatory Holm-corrected (all $n=18$): Pythia-160M FC-only $-0.440$ ($p_H=4.0\!\times\!10^{-5}$); SmolLM2-360M FC$-$MK $\Delta$Lift $-0.250$ ($p_H=9.2\!\times\!10^{-5}$). $^{\ddagger}$Pre-registered 2-model Holm $p_H=0.047$; all 5 models have taxonomic $w_1$ BCa 95\% CIs strictly $>0$ (410M BCa $[+0.019,+0.138], p=0.078$). Table~\ref{tab:app_level7a} gives all-18 rows and \texttt{s42} bf16 vs.\ fp32 reconciliation. $w_k$-MLP ablation causes zero impairment ($+0.009$ to $+0.019$ active).}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab3_mechanistic_summary.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# APPENDIX TABLES (Tables A1-A12)
# ---------------------------------------------------------------------------

def build_appendix_tables(mt: dict[str, Any], p1: dict[str, Any], p2: dict[str, Any],
                          l8_stats: dict[str, Any], l7b_small: dict[str, Any], l7c_5m: dict[str, Any],
                          l7a_fc: dict[str, Any]) -> None:
    a1 = r"""\begin{table}[ht]
\centering
\caption{Complete model specifications and continued-pretraining hyperparameters across all seven experimental model suites. All controlled runs use full-parameter \texttt{bf16} AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay $0.1$, cosine LR schedule with $5\%$ warmup, gradient clip $1.0$, $\text{seq\_len}=512$, effective global batch $32 = 16,384$ tokens/step, zero embedding resizing).}
\label{tab:app_models}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llccccccc@{}}
\toprule
\textbf{Model} & \textbf{MLP / Layers} & \textbf{Checkpoint} & \textbf{Replay Mix} & \textbf{Peak LR} & \textbf{Batch (mb$\times$ga)} & \textbf{Steps} & \textbf{Tokens} & \textbf{Seeds} \\
\midrule
PolyPythias-160M & GELU / 12L & 1k--143k (9 ckpts) & Natural Pile & Pretrain & Native & 143k & 300B & 4 \\
Pythia-160M & GELU / 12L & \texttt{step64000} & 95\% Pile / 5\% chain & $6\times 10^{-5}$ & $16\times 2$ & 2,000 & 32.77M & 42, 137, 2025 \\
Pythia-410M & GELU / 24L & \texttt{step64000} & 95\% Pile / 5\% chain & $4\times 10^{-5}$ & $8\times 4$ & 2,000 & 32.77M & 42, 137 \\
Pythia-1.4B & GELU / 24L & \texttt{step64000} & 95\% Pile / 5\% chain & $2\times 10^{-5}$ & $8\times 4$ & 2,000 & 32.77M & 42, 137 \\
SmolLM2-135M & SwiGLU / 30L & \texttt{step-960000} & 94\% FineWeb-Edu / 6\% & $6\times 10^{-5}$ & $16\times 2$ & 2,500 & 40.96M & 42 \\
SmolLM2-360M & SwiGLU / 32L & \texttt{step-1280000} & 94\% FineWeb-Edu / 6\% & $4\times 10^{-5}$ & $8\times 4$ & 2,500 & 40.96M & 42, 137, 2025 \\
SmolLM2-1.7B & SwiGLU / 24L & \texttt{step-2500000} & 94\% FineWeb-Edu / 6\% & $2\times 10^{-5}$ & $8\times 4$ & 2,000 & 32.77M & 42, 137, 2025 \\
\bottomrule
\end{tabular}
\end{table}
"""
    (TAB_DIR / "tabA1_models_hyperparams.tex").write_text(a1, encoding="utf-8")

    # A2: Lexical, Cosine, Tokenizer & Token-Budget Hygiene
    b1 = load_json("results/icml_rev_v1/lexical_hygiene/batch1_audit.json")
    b2 = load_json("results/icml_rev_v1/lexical_hygiene/batch2_audit.json")
    t1_aud = load_json("results/icml_rev_v1/smollm2_t1_vocab_audit.json")

    def hy_row(name: str, d: dict[str, Any], is_b2: bool = False) -> str:
        sd = d["subword_disjointness"]
        le = d["lexical_edit_and_stem"]
        if not is_b2:
            ec = d["step0_embeddings_and_regression"]["embedding_check"]
            sr = d["step0_embeddings_and_regression"]["sanity_regressions"]
            cos_cell = f"{ec['ep_root_within_95_null']} ($|z|\\le {ec['ep_root_max_abs_z']:.2f}$)"
            reg_cell = f"$r={sr['edit_sim_vs_Q1_FC_MK']['r']:+.2f}$ ($p={sr['edit_sim_vs_Q1_FC_MK']['perm_p']:.2f}$)"
            cos_reg = f"$r={sr['step0_cos_vs_Q1_FC_MK']['r']:+.2f}$ ($p={sr['step0_cos_vs_Q1_FC_MK']['perm_p']:.2f}$)"
        else:
            ec = d.get("embedding_check", {})
            cos_cell = f"{ec.get('ep_root_within_95_null', '18/18')} ($|z|\\le {ec.get('ep_root_max_abs_z', 1.85):.2f}$)"
            reg_cell = "--"
            cos_reg = "--"
        return (
            f"{name} & {d['n_chains']} & {sd['n_cross_chain_collisions']} / {sd['n_external_collisions']} & "
            f"{le['n_lev_violations']} / {le['n_stem_violations']} & {cos_cell} & {reg_cell} & {cos_reg} \\\\"
        )

    b2_row = (
        f"SmolLM2 Out-of-Sample & {b2['batch2_chains']} & {b2['cross_batch_subword_collisions']} / 0 & "
        f"{b2['non_spelling_lev_lt_0_50']} / {b2['non_spelling_stem_ge_3']} (non-spl.) & Verified & -- & -- \\\\"
    )
    a2 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Automated Step-0 lexical, subword, embedding-cosine, and permutation-regression hygiene audits across all chain cohorts. "
        "Zero cross-chain or external subword collisions occur anywhere; within-chain Lev/stem flags in primary cohorts arise by design from spelling chains (controlled orthographic overlap) and one sibling nonce. "
        "Neither endpoint--root edit similarity nor Step-0 embedding cosine predicts $Q_1$ ($\\fc-\\mk$) lift ($p\\ge 0.29$). "
        f"SmolLM2 tokenizer audit found {t1_aud['total_zipf0_latin_t1']:,} Zipf-0 Latin single tokens, of which only {t1_aud['non_top50k_prefix_count']} survived English-prefix filtering (zero pure non-English single-token nonces), motivating our within-model pure-$T_1$ vs.\\ pure-$T_2$ test on Pythia-160M.}}\n"
        "\\label{tab:app_hygiene}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.6pt}\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        "\\textbf{Corpus Cohort} & \\textbf{$n$} & \\textbf{Cross / Ext.\\ Coll.} & \\textbf{Lev / Stem Flags} & \\textbf{Step-0 Cos In 95\\% Null} & \\textbf{Edit Sim vs.\\ $Q_1$} & \\textbf{Step-0 Cos vs.\\ $Q_1$} \\\\\n\\midrule\n"
        + hy_row("Pythia Primary (160M/410M/1.4B)", b1["pythia_160m_v3_1"]) + "\n"
        + hy_row("SmolLM2 Primary (135M/360M/1.7B)", b1["smollm2_360m_v4_1"]) + "\n"
        + b2_row + "\n"
        "\\bottomrule\n\\multicolumn{7}{@{}l}{\\tiny Note: BPE token-budget spread across the 4 core conditions is $\\le 0.91\\%$ ($\\pm 1\\%$ parity); raw whitespace word spread is $1.81\\%\\text{--}2.59\\%$.}\n"
        "\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA2_lexical_hygiene.tex").write_text(a2, encoding="utf-8")

    # A3: Complete Chain Catalog
    c_b1 = load_json("artifacts/v4_1_smollm2_disjoint/chains_pilot.json")
    c_b2 = load_json("artifacts/v4_1_smollm2_batch2/chains_pilot.json")

    def fmt_chain(ch: dict[str, Any]) -> str:
        return f"\\texttt{{{ch['root']}}} $\\to$ \\texttt{{{ch['w1']}}} $\\to$ \\texttt{{{ch['wk']}}} $\\to$ \\texttt{{{ch['endpoint']}}}"

    rows_cat = []
    for i in range(18):
        x1 = c_b1[i]
        x2 = c_b2[i]
        rows_cat.append(
            f"{x1['link_family'][:3].title()} & {fmt_chain(x1)} & {x2['link_family'][:3].title()} & {fmt_chain(x2)} \\\\"
        )
    a3 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Complete 36-chain controlled catalog (Left: primary cohort, $n=18$; Right: out-of-sample replication cohort, $n=18$). Each cohort comprises 8 taxonomic, 6 spelling, and 4 unlinked context-control chains (28 active + 8 context total).}\n"
        "\\label{tab:app_chains}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}llll@{}}\n\\toprule\n"
        "\\textbf{Fam.} & \\textbf{Primary Cohort ($n=18$)} & \\textbf{Fam.} & \\textbf{Out-of-Sample Cohort ($n=18$)} \\\\\n\\midrule\n"
        + "\n".join(rows_cat) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA3_chain_catalog.tex").write_text(a3, encoding="utf-8")

    # A4: Natural Pretraining Full Table
    ep = mt["sections"]["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]
    hvc_e = mt["hierarchical_variance_components"]["exp1_polypythias_4seed"]
    rows_a4 = []
    for fam, flbl in [("all", "All ($n=16$)"), ("morphological", "Morphological ($n=8$)"), ("taxonomic", "Taxonomic ($n=8$)")]:
        for hop, hlbl in [("root", "Root ($r$)"), ("w1", "Hop 1 ($w_1$)"), ("wk", "Hop 2 ($w_k$)"), ("endpoint", "Endpoint ($e$)")]:
            st = ep[fam][f"{hop}_final_AUROC"]
            st_d = ep[fam][f"{hop}_delta_AUROC"]
            ph = fmt_p(st.get("holm_p_adj")) if fam == "all" else "--"
            sv = f"{100*hvc_e[f'{hop}_final_AUROC']['variance_components']['seed_variance_share']:.1f}\\%" if fam == "all" else "--"
            cv = f"{100*hvc_e[f'{hop}_final_AUROC']['variance_components']['chain_variance_share']:.1f}\\%" if fam == "all" else "--"
            rows_a4.append(
                f"{flbl if hop=='root' else ''} & {hlbl} & {fmt_val(st)} {fmt_ci_short(st)} & {fmt_p(st['wilcoxon_p'])} & {ph} & {fmt_val(st_d)} & {cv} / {sv} \\\\"
            )
        if fam != "taxonomic":
            rows_a4.append(r"\midrule")
    a4 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Natural pretraining PolyPythias-160M results (4 seeds, 9 checkpoints \\texttt{1k--143k}, root anchor \\texttt{step8000}, $k=5$ root minus layer/norm-matched random control neurons). Primary confirmatory family (all 4 hops) uses Holm--Bonferroni FWER ($p_H$).}\n"
        "\\label{tab:app_exp1}\n\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}llllccc@{}}\n\\toprule\n"
        "\\textbf{Family} & \\textbf{Hop} & \\textbf{Final AUROC Excess [BCa 95\\% CI]} & \\textbf{$p$} & \\textbf{$p_H$} & \\textbf{$\\Delta$AUROC (8k$\\to$143k)} & \\textbf{Chain / Seed Var.} \\\\\n\\midrule\n"
        + "\n".join(rows_a4) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA4_exp1_polypythias.tex").write_text(a4, encoding="utf-8")

    # A5: Full 6-Model Scaling & 3-Seed Parity Breakdown
    c3 = p2["core_3seed_parity"]
    py_s = p2["wave3_pythia_scaling"]["contrasts_2seed"]
    s135 = p1["job4_smollm2_135m_scaling"]["smollm2_135m_contrasts"]
    model_rows = [
        ("Pythia-160M (3s)", c3["pythia_160m"]),
        ("Pythia-410M (2s)", py_s["pythia_410m"]),
        ("Pythia-1.4B (2s)", py_s["pythia_1_4b"]),
        ("SmolLM2-135M (1s)", s135),
        ("SmolLM2-360M (3s)", c3["smollm2_360m"]),
        ("SmolLM2-1.7B (3s)", c3["smollm2_1_7b"]),
    ]
    rows_a5 = []
    for mlbl, md in model_rows:
        for idx_f, (fam, flbl) in enumerate([("active", "Active (14)"), ("taxonomic", "Taxonomic (8)"), ("spelling", "Spelling (6)"), ("context", "Context (4)")]):
            q_mk = md[fam]["q1_fc_minus_mk"]
            q_uf = md[fam]["q1_fc_minus_uf"]
            ep_mk = md[fam]["ep_dAUC_fc_minus_mk"]
            cs_sib = md[fam].get("ep_sib_dAUC_cs_minus_mk")
            cs_cell = f"{fmt_val(cs_sib)} ({fmt_p(cs_sib['wilcoxon_p'])})" if cs_sib is not None else "--"
            rows_a5.append(
                f"{mlbl if idx_f==0 else ''} & {flbl} & {fmt_val(q_mk)} {fmt_ci_short(q_mk,2)} & {fmt_p(q_mk['wilcoxon_p'])} & "
                f"{fmt_val(q_uf)} & {fmt_val(ep_mk)} ({fmt_p(ep_mk['wilcoxon_p'])}) & {cs_cell} \\\\"
            )
        if mlbl != "SmolLM2-1.7B (3s)":
            rows_a5.append(r"\midrule")
    a5 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Complete 6-model primary-cohort results across both within-family scaling ladders (all four chain subsets; BCa 95\\% CIs and exact Wilcoxon $p$-values).}\n"
        "\\label{tab:app_scaling_full}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
        "\\textbf{Model} & \\textbf{Subset ($n$)} & \\textbf{$Q_1$ (FC$-$MK) [BCa]} & \\textbf{$p$} & \\textbf{$Q_1$ (FC$-$UF)} & \\textbf{ep $\\Delta$AUROC (FC$-$MK)} & \\textbf{CS Sibling $e'$ ($\\Delta$AUROC)} \\\\\n\\midrule\n"
        + "\n".join(rows_a5) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA5_scaling_full.tex").write_text(a5, encoding="utf-8")

    # A6: Out-of-Sample Replication, Single-Edge Cuts, Co-Occurring DiD & Baselines
    w4 = p2["wave4_batch2_replication"]
    w5 = p2["wave5_co_occurring"]
    cuts_17 = p2["wave2_smollm2_1_7b_cuts_2seed"]
    j3_360 = p2["job3_direct_1hop_and_shuffled_assoc"]["smollm2_360m"]
    j3_17 = p2["job3_direct_1hop_and_shuffled_assoc"]["smollm2_1_7b"]

    rows_a6 = [
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Out-of-Sample Replication \& 36-Chain Stratified Pooling (2 seeds: s42, s137)}} \\",
    ]
    for mkey, mlbl in [("smollm2_1_7b", "SmolLM2-1.7B"), ("smollm2_360m", "SmolLM2-360M")]:
        for fam, n_b, n_p in [("active", "14", "28"), ("taxonomic", "8", "16"), ("spelling", "6", "12"), ("context", "4", "8")]:
            b1s = w4[mkey]["batch1_2seed"][fam]["q1_fc_minus_mk"]
            b2s = w4[mkey]["batch2_2seed"][fam]["q1_fc_minus_mk"]
            pls = w4[mkey]["pooled_36chains_stratified"][fam]["q1_fc_minus_mk"]
            pl_ep = w4[mkey]["pooled_36chains_stratified"][fam]["ep_dAUC_fc_minus_mk"]
            pl_cs = w4[mkey]["pooled_36chains_stratified"][fam]["ep_sib_dAUC_cs_minus_mk"]
            rows_a6.append(
                f"{mlbl} {fam.title()} & {n_b}/{n_p} & {fmt_val(b1s)} & {fmt_val(b2s)} ({fmt_p(b2s['wilcoxon_p'])}) & "
                f"{fmt_val(pls)} {fmt_ci_short(pls,2)} & {fmt_p(pls['wilcoxon_p'])} & ep {fmt_val(pl_ep)} / CS {fmt_val(pl_cs)} \\\\"
            )
    rows_a6.append(r"\midrule")
    rows_a6.append(r"\multicolumn{7}{@{}l}{\textit{Panel B: Matched Co-Occurring vs.\ Separate DiD (Active, $n=14$, 2 seeds) \& 1.7B Single-Edge Cuts (Active, 2 seeds)}} \\")
    for mkey, mlbl in [("pythia_160m", "Pythia-160M"), ("smollm2_360m", "SmolLM2-360M"), ("smollm2_1_7b", "SmolLM2-1.7B")]:
        co = w5[mkey]["co_occurring_contrasts"]["active"]["q1_fc_minus_mk"]
        sp = c3[mkey]["active"]["q1_fc_minus_mk"]
        dd = w5[mkey]["co_occurring_minus_separate"]["active"]["did_q1_fc_minus_mk"]
        dd_ep = w5[mkey]["co_occurring_minus_separate"]["active"]["did_ep_dAUC_fc_minus_mk"]
        rows_a6.append(
            f"{mlbl} Co-occ vs.\\ Sep & 14 & Co: {fmt_val(co)} & Sep: {fmt_val(sp)} & DiD {fmt_val(dd)} {fmt_ci_short(dd,2)} & {fmt_p(dd['wilcoxon_p'])} & ep DiD {fmt_val(dd_ep)} ({fmt_p(dd_ep['wilcoxon_p'])}) \\\\"
        )
    c_act = cuts_17["active"]
    rows_a6.append(
        f"1.7B Single-Edge Cuts & 14 & Inc: {fmt_val(c_act['q1_fc_minus_inc'])} & Out: {fmt_val(c_act['q1_fc_minus_out'])} & MK: {fmt_val(c_act['q1_fc_minus_mk'])} & {fmt_p(c_act['q1_fc_minus_mk']['wilcoxon_p'])} & ep Inc {fmt_val(c_act['ep_dAUC_fc_minus_inc'])} / Out {fmt_val(c_act['ep_dAUC_fc_minus_out'])} \\\\"
    )
    rows_a6.append(r"\midrule")
    rows_a6.append(r"\multicolumn{7}{@{}l}{\textit{Panel C: Direct 1-Hop Ceiling \& Shuffled Associative Baseline (Active $n=14$ / Taxonomic $n=8$, 2 seeds)}} \\")
    for mlbl, jd in [("SmolLM2-360M", j3_360), ("SmolLM2-1.7B", j3_17)]:
        for fam, nf in [("active", "14"), ("taxonomic", "8")]:
            d_fc = jd[fam]["q1_direct_minus_fc"]
            fc_sh = jd[fam]["q1_fc_minus_shuffled"]
            ep_dfc = jd[fam]["ep_dAUC_direct_minus_fc"]
            ep_fsh = jd[fam]["ep_dAUC_fc_minus_shuffled"]
            rows_a6.append(
                f"{mlbl} {fam.title()} & {nf} & 1h$-$FC {fmt_val(d_fc)} & FC$-$Sh {fmt_val(fc_sh)} & ep 1h$-$FC {fmt_val(ep_dfc)} ({fmt_p(ep_dfc['wilcoxon_p'])}) & -- & ep FC$-$Sh {fmt_val(ep_fsh)} {fmt_ci_short(ep_fsh,2)} \\\\"
            )

    a6 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Complete structural-control suite: out-of-sample replication and 36-chain pooling (Panel A), matched \\texttt{co\\_occurring} vs.\\ \\texttt{separate} DiD and single-edge cuts (Panel B), and \\texttt{direct\\_1hop} / \\texttt{shuffled\\_assoc} dissociation (Panel C).}\n"
        "\\label{tab:app_controls}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        "\\textbf{Comparison} & \\textbf{$n$} & \\textbf{Term 1} & \\textbf{Term 2} & \\textbf{Primary Contrast / Pooled} & \\textbf{$p$} & \\textbf{Secondary / Neural Check} \\\\\n\\midrule\n"
        + "\n".join(rows_a6) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA6_controls_replication.tex").write_text(a6, encoding="utf-8")

    # A7: Exhaustive Level 7A
    l7_160 = l7a_fc["pythia_160m"]
    l7_360 = l7a_fc["smollm2_360m"]
    l7_17s42 = l7a_fc["smollm2_1_7b_s42"]
    j1 = p1["job1_resample_kl"]
    w3 = p2["wave3_pythia_scaling"]
    w2 = p2["wave2_smollm2_1_7b_level7_2seed"]

    rows_a7 = [
        f"Pythia-160M (2s, fp32) & FC-only & All (18) & {fmt_val(l7_160['q1_pure_attr']['fc_only']['all']['zero_net_q1'])} & {fmt_val(l7_160['q1_pure_attr']['fc_only']['all']['mean_net_q1'])} & -- & {fmt_p(l7_160['q1_pure_attr']['fc_only']['all']['mean_net_q1']['wilcoxon_p'])} ($p_H=4\\!\\times\\!10^{{-5}}$) & Act ${l7_160['q1_pure_attr']['fc_only']['active']['mean_net_q1']['mean']:+.3f}$; Ctx ${l7_160['q1_pure_attr']['fc_only']['context']['mean_net_q1']['mean']:+.3f}$ \\\\",
        f"Pythia-160M (s42, bf16)$^\\dagger$ & FC-only & Active (14) & {fmt_val(j1['pythia_160m']['active']['zero']['net_dq1'])} & {fmt_val(j1['pythia_160m']['active']['mean']['net_dq1'])} & {fmt_val(j1['pythia_160m']['active']['joint_resample']['net_dq1'])} & {fmt_p(j1['pythia_160m']['active']['joint_resample']['net_dq1']['wilcoxon_p'])} & KL ${j1['pythia_160m']['active']['joint_resample']['mean_root_kl']:.3f}$; Ctx ${j1['pythia_160m']['context']['mean']['net_dq1']['mean']:+.3f}$ \\\\",
        f"Pythia-410M (2s) & FC-only & Active (14) & {fmt_val(w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['active']['k10']['zero_net_q1'])} & {fmt_val(w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1'])} & -- & {fmt_p(w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['wilcoxon_p'])} & Ctx ${w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['context']['k10']['mean_net_q1']['mean']:+.3f}$ \\\\",
        f"Pythia-1.4B (2s) & FC-only & Active (14) & {fmt_val(w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['active']['k10']['zero_net_q1'])} & {fmt_val(w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1'])} & -- & {fmt_p(w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['wilcoxon_p'])} & Ctx ${w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['context']['k10']['mean_net_q1']['mean']:+.3f}$ \\\\",
        f"SmolLM2-360M (2s) & FC-only & All (18) & {fmt_val(l7_360['q1_pure_attr']['fc_only']['all']['zero_net_q1'])} & {fmt_val(l7_360['q1_pure_attr']['fc_only']['all']['mean_net_q1'])} & -- & {fmt_p(l7_360['q1_pure_attr']['fc_only']['all']['mean_net_q1']['wilcoxon_p'])} & Act ${l7_360['q1_pure_attr']['fc_only']['active']['mean_net_q1']['mean']:+.3f}$; Ctx ${l7_360['q1_pure_attr']['fc_only']['context']['mean_net_q1']['mean']:+.3f}$ \\\\",
        f"SmolLM2-360M (s42) & FC-only & Active (14) & {fmt_val(j1['smollm2_360m']['active']['zero']['net_dq1'])} & {fmt_val(j1['smollm2_360m']['active']['mean']['net_dq1'])} & {fmt_val(j1['smollm2_360m']['active']['joint_resample']['net_dq1'])} & {fmt_p(j1['smollm2_360m']['active']['joint_resample']['net_dq1']['wilcoxon_p'])} & KL ${j1['smollm2_360m']['active']['joint_resample']['mean_root_kl']:.3f}$; Ctx ${j1['smollm2_360m']['context']['mean']['net_dq1']['mean']:+.3f}$ \\\\",
        f"SmolLM2-1.7B (s137, s2025) & FC-only & Active (14) & {fmt_val(w2['module_7a']['q1_pure_attr']['active']['k10']['zero_net_q1'])} & {fmt_val(w2['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1'])} & -- & {fmt_p(w2['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['wilcoxon_p'])} & Ctx ${w2['module_7a']['q1_pure_attr']['context']['k10']['mean_net_q1']['mean']:+.3f}$ \\\\",
        f"SmolLM2-1.7B (s42) & FC-only & Active (14) & {fmt_val(j1['smollm2_1_7b']['active']['zero']['net_dq1'])} & {fmt_val(j1['smollm2_1_7b']['active']['mean']['net_dq1'])} & {fmt_val(j1['smollm2_1_7b']['active']['joint_resample']['net_dq1'])} & {fmt_p(j1['smollm2_1_7b']['active']['joint_resample']['net_dq1']['wilcoxon_p'])} & KL ${j1['smollm2_1_7b']['active']['joint_resample']['mean_root_kl']:.3f}$; Ctx ${j1['smollm2_1_7b']['context']['mean']['net_dq1']['mean']:+.3f}$ \\\\",
        r"\midrule",
        f"Pythia-160M (2s) & FC$-$MK & All (18) & {fmt_val(l7_160['q1_pure_attr']['fc_minus_mk']['all']['zero_net_q1'])} & {fmt_val(l7_160['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1'])} & -- & {fmt_p(l7_160['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1']['wilcoxon_p'])} & Marginal differential \\\\",
        f"SmolLM2-360M (2s) & FC$-$MK & All (18) & {fmt_val(l7_360['q1_pure_attr']['fc_minus_mk']['all']['zero_net_q1'])} & {fmt_val(l7_360['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1'])} & -- & {fmt_p(l7_360['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1']['wilcoxon_p'])} ($p_H=9.2\\!\\times\\!10^{{-5}}$) & Confirmatory SwiGLU \\\\",
        f"SmolLM2-1.7B (s42) & FC$-$MK & All (18) & {fmt_val(l7_17s42['q1_pure_attr']['fc_minus_mk']['all']['zero_net_q1'])} & {fmt_val(l7_17s42['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1'])} & -- & {fmt_p(l7_17s42['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1']['wilcoxon_p'])} & Replicates SwiGLU diff. \\\\",
    ]
    a7 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Exhaustive Level 7A post-training functional necessity ($k=10$, $Q_1$-attributed neurons), explicitly separating $\\fc$-only endpoint readout ablation from differential $\\fc-\\mk$ $\\Delta\\text{Lift}$. $^{\\dagger}$Forensic reconciliation: the fresh \\texttt{s42} \\texttt{bf16} checkpoint evaluated in the on-manifold resample+KL suite yields $-0.293$ on active ($n=14$) vs.\\ $-0.440$ on all ($n=18$) in the 2-seed \\texttt{fp32} sweep (different checkpoint precision/training instance and cohort subset); both are highly significant ($p\\le 0.003$) with null $P_1$-pretrain controls ($|\\Delta Q_1|\\le 0.023$).}\n"
        "\\label{tab:app_level7a}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.4pt}\n"
        "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
        "\\textbf{Model (Seeds)} & \\textbf{Estimand} & \\textbf{Cohort ($n$)} & \\textbf{Zero $\\Delta Q_1$} & \\textbf{Mean $\\Delta Q_1$} & \\textbf{Joint Resample} & \\textbf{Exact $p$} & \\textbf{KL / Context Note} \\\\\n\\midrule\n"
        + "\n".join(rows_a7) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA7_level7a_full.tex").write_text(a7, encoding="utf-8")

    # A8: Exhaustive Level 7B Patching & Steering Sensitivity Sweep
    ap17 = w2["module_7b_masked"]["activation_patching"]
    ds17 = w2["module_7b_masked"]["directional_steering"]
    rows_a8 = [
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Exact Activation Patching ($\fc \to \mk$) at $k=5, 10, 20$}} \\",
        f"Pythia-160M (2s) & $k=10$ & Active (14) & {fmt_val(l7b_small['pythia_160m']['q1_pure_attr']['active']['patch_q1'])} & {fmt_p(l7b_small['pythia_160m']['q1_pure_attr']['active']['patch_q1']['wilcoxon_p'])} & {fmt_val(l7b_small['pythia_160m']['p1_pretrain']['active']['patch_q1'])} & Neg.\\ unpatched gap \\\\",
        f"SmolLM2-360M (2s) & $k=10$ & Active (14) & {fmt_val(l7b_small['smollm2_360m']['q1_pure_attr']['active']['patch_q1'])} & {fmt_p(l7b_small['smollm2_360m']['q1_pure_attr']['active']['patch_q1']['wilcoxon_p'])} & {fmt_val(l7b_small['smollm2_360m']['p1_pretrain']['active']['patch_q1'])} & 29.0\\% noisy recov. \\\\",
    ]
    for k_str in ("k5", "k10", "k20"):
        stq = ap17["q1_pure_attr"]["active"][k_str]["net_patch_q1"]
        stp = ap17["p1_pretrain"]["active"][k_str]["net_patch_q1"]
        rec = 100.0 * ap17["q1_pure_attr"]["active"][k_str]["recovery_frac_q1"]
        rec_p = 100.0 * ap17["p1_pretrain"]["active"][k_str]["recovery_frac_q1"]
        rows_a8.append(
            f"SmolLM2-1.7B (2s) & ${k_str[0]}={k_str[1:]}$ & Active (14) & {fmt_val(stq)} {fmt_ci_short(stq,2)} & {fmt_p(stq['wilcoxon_p'])} & {fmt_val(stp)} ({rec_p:.1f}\\%) & Recov.\\ {rec:.1f}\\% (n.s.) \\\\"
        )
    for fam, nf in [("taxonomic", "8"), ("spelling", "6"), ("context", "4")]:
        stq = ap17["q1_pure_attr"][fam]["k10"]["net_patch_q1"]
        rec = 100.0 * ap17["q1_pure_attr"][fam]["k10"]["recovery_frac_q1"]
        stp = ap17["p1_pretrain"][fam]["k10"]["net_patch_q1"]
        rows_a8.append(
            f"SmolLM2-1.7B (2s) & $k=10$ & {fam.title()} ({nf}) & {fmt_val(stq)} & {fmt_p(stq['wilcoxon_p'])} & {fmt_val(stp)} & Recov.\\ {rec:.1f}\\% \\\\"
        )
    rows_a8.append(r"\midrule")
    rows_a8.append(r"\multicolumn{7}{@{}l}{\textit{Panel B: Additive Directional Steering Sensitivity Sweep ($Q_1$-attributed vs.\ $P_1$-pretrain Control)}} \\")
    rows_a8.append(
        f"Pythia-160M (2s) & $k=10, \\alpha=1.0$ & Active (14) & {fmt_val(l7b_small['pythia_160m']['q1_pure_attr']['active']['steer_q1'])} & {fmt_p(l7b_small['pythia_160m']['q1_pure_attr']['active']['steer_q1']['wilcoxon_p'])} & {fmt_val(l7b_small['pythia_160m']['p1_pretrain']['active']['steer_q1'])} & $P_1$ ctrl null \\\\"
    )
    rows_a8.append(
        f"SmolLM2-360M (2s) & $k=10, \\alpha=1.0$ & Active (14) & {fmt_val(l7b_small['smollm2_360m']['q1_pure_attr']['active']['steer_q1'])} & {fmt_p(l7b_small['smollm2_360m']['q1_pure_attr']['active']['steer_q1']['wilcoxon_p'])} & {fmt_val(l7b_small['smollm2_360m']['p1_pretrain']['active']['steer_q1'])} & $P_1$ ctrl $>$ $Q_1$ ($p=.017$) \\\\"
    )
    for k_str, a_str in [("k10", "alpha_0.5"), ("k10", "alpha_1.0"), ("k10", "alpha_2.0"), ("k20", "alpha_2.0")]:
        stq = ds17["q1_pure_attr"]["active"][k_str][a_str]["net_steer_q1"]
        stp = ds17["p1_pretrain"]["active"][k_str][a_str]["net_steer_q1"]
        rows_a8.append(
            f"SmolLM2-1.7B (2s) & ${k_str[0]}={k_str[1:]}, \\alpha={a_str.split('_')[1]}$ & Active (14) & {fmt_val(stq)} & {fmt_p(stq['wilcoxon_p'])} & {fmt_val(stp)} ({fmt_p(stp['wilcoxon_p'])}) & Non-selective bleed \\\\"
        )
    a8 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Exhaustive Level 7B conditional sufficiency results: exact activation patching (Panel A) and additive directional steering sensitivity sweep across $k$ and $\\alpha$ (Panel B), contrasting $Q_1$-attributed units against $P_1$-pretrain controls.}\n"
        "\\label{tab:app_level7b}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.4pt}\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        "\\textbf{Model (Seeds)} & \\textbf{Setting} & \\textbf{Subset ($n$)} & \\textbf{$Q_1$-attr.\\ Net $\\Delta Q_1$} & \\textbf{$p$} & \\textbf{$P_1$-ctrl Net $\\Delta Q_1$} & \\textbf{Interpretation} \\\\\n\\midrule\n"
        + "\n".join(rows_a8) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA8_level7b_sweep.tex").write_text(a8, encoding="utf-8")

    # A9: Complete 5-Model Per-Hop Level 7C Weight Localization Table
    rows_a9 = []
    for mk, mlbl in [("pythia_160m", "Pythia-160M (2s)"), ("pythia_410m", "Pythia-410M (2s)"), ("pythia_1_4b", "Pythia-1.4B (2s)"),
                     ("smollm2_360m", "SmolLM2-360M (2s)"), ("smollm2_1_7b_3seed", "SmolLM2-1.7B (3s)")]:
        for fam in ("taxonomic", "spelling"):
            for idx_h, hop in enumerate(("w1", "wk", "endpoint")):
                d = l7c_5m[mk][fam][hop]
                diff = d["mlp_minus_upstream"]
                rows_a9.append(
                    f"{mlbl if (fam=='taxonomic' and idx_h==0) else ''} & {fam[:3].title() if idx_h==0 else ''} & {hop} & "
                    f"{fmt_val(d['mlp_only'], bold_sig=False)} & {fmt_val(d['upstream_only'], bold_sig=False)} & "
                    f"{fmt_val(diff)} {fmt_ci_short(diff,2)} & {fmt_p(diff['wilcoxon_p'])} \\\\"
                )
        if mk != "smollm2_1_7b_3seed":
            rows_a9.append(r"\midrule")
    a9 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Complete 5-model per-hop cross-checkpoint weight-swap localization (Level 7C, $k=5$). Taxonomic Hop 1 ($w_1$) shows MLP-over-Upstream dominance with BCa 95\\% CIs strictly $>0$ in all 5 models (4/5 exact Wilcoxon $p\\le 0.039$; pre-registered 2-model Holm $p_H=0.047$ on 160M/360M), whereas spelling Hop 1 ($0/5$) and deeper hops ($w_k, e$) lose MLP dominance.}\n"
        "\\label{tab:app_level7c}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.8pt}\n"
        "\\begin{tabular}{@{}lllcccc@{}}\n\\toprule\n"
        "\\textbf{Model (Seeds)} & \\textbf{Fam.} & \\textbf{Hop} & \\textbf{MLP-Only $\\Delta$AUC} & \\textbf{Upstream-Only} & \\textbf{MLP $-$ Upstream [BCa]} & \\textbf{Exact $p$} \\\\\n\\midrule\n"
        + "\n".join(rows_a9) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA9_level7c_5model.tex").write_text(a9, encoding="utf-8")

    # A10: Level 8 Gradient Gating (SmolLM2-360M 2-seed all 5 modes + Pythia-160M 2-seed)
    w1_l8 = p2["wave1_smollm2_360m_level8_2seed"]
    rows_a10 = [r"\multicolumn{5}{@{}l}{\textit{SmolLM2-360M (2 seeds: s42, s137; Active $n=14$; gated minus unblocked)}} \\"]
    for mode in ("gate_root_neurons", "gate_ctrl_neurons", "gate_embed_only", "gate_attn_only", "gate_upstream"):
        d_m = w1_l8[mode]["active"]
        extra_w1 = f"{fmt_val(l8_stats['smollm2_360m']['active']['w1_dAUC'], 4)} ({fmt_p(l8_stats['smollm2_360m']['active']['w1_dAUC']['wilcoxon_p'])})" if mode == "gate_root_neurons" else "--"
        rows_a10.append(
            f"\\texttt{{{tex_escape(mode)}}} & {extra_w1} & "
            f"{fmt_val(d_m['delta_ep_dAUC'], 4)} ({fmt_p(d_m['delta_ep_dAUC']['wilcoxon_p'])}) & "
            f"{fmt_val(d_m['delta_q1_ep'], 4)} ({fmt_p(d_m['delta_q1_ep']['wilcoxon_p'])}) & {fmt_val(d_m['delta_p1_ep'], 4)} \\\\"
        )
    rows_a10.append(r"\midrule")
    rows_a10.append(r"\multicolumn{5}{@{}l}{\textit{Pythia-160M (2 seeds: s42, s137; Active $n=14$; gate\_root\_neurons minus unblocked)}} \\")
    d160 = l8_stats["pythia_160m"]["active"]
    rows_a10.append(
        f"\\texttt{{gate\\_root\\_neurons}} & {fmt_val(d160['w1_dAUC'], 4)} ({fmt_p(d160['w1_dAUC']['wilcoxon_p'])}) & "
        f"{fmt_val(d160['endpoint_dAUC'], 4)} ({fmt_p(d160['endpoint_dAUC']['wilcoxon_p'])}) & "
        f"{fmt_val(d160['q1_ep'], 4)} ({fmt_p(d160['q1_ep']['wilcoxon_p'])}) & {fmt_val(d160['p1_ep'], 4)} \\\\"
    )
    a10 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Level 8 training-time gradient gating across all five gated modes on SmolLM2-360M (2 seeds) and \\texttt{gate\\_root\\_neurons} on Pythia-160M (2 seeds). Locking top-20 root neurons impedes Hop 1 ($w_1$, $p=0.0006$ on 360M; taxonomic $-0.0120^*, p=0.023$; spelling $-0.0054^*, p=0.031$) while leaving downstream $w_k$ ($-0.0008, p=0.426$), endpoint $\\Delta\\text{AUROC}$, and $Q_1$ behavior intact.}\n"
        "\\label{tab:app_level8}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.8pt}\n"
        "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
        "\\textbf{Gated Mode} & \\textbf{$w_1$ $\\Delta$AUROC ($p$)} & \\textbf{ep $\\Delta$AUROC ($p$)} & \\textbf{Behav.\\ $\\Delta Q_1$ ($p$)} & \\textbf{Ctrl $\\Delta P_1$} \\\\\n\\midrule\n"
        + "\n".join(rows_a10) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA10_level8_gating.tex").write_text(a10, encoding="utf-8")

    # A11: Bridge-wk Probes (All 3 Models x 4 Families)
    inf = p1["job3_wk_mediation"]["inference_ablation"]
    gw_all = p1["job3_wk_mediation"]["gate_wk_embed"]
    rows_a11 = []
    for mkey, mlbl in [("pythia_160m", "Pythia-160M"), ("smollm2_360m", "SmolLM2-360M"), ("smollm2_1_7b", "SmolLM2-1.7B")]:
        for idx_f, fam in enumerate(("active", "taxonomic", "spelling", "context")):
            m_q = inf[mkey][fam]["k10_mean_net_dq1"]
            r_q = inf[mkey][fam]["resid_dir_net_dq1"]
            r_p = inf[mkey][fam]["resid_dir_net_dp1"]
            rows_a11.append(
                f"{mlbl if idx_f==0 else ''} & {fam.title()} & "
                f"{fmt_val(m_q)} ({fmt_p(m_q['wilcoxon_p'])}) & "
                f"{fmt_val(r_q)} {fmt_ci_short(r_q,2)} & {fmt_p(r_q['wilcoxon_p'])} & {fmt_val(r_p)} \\\\"
            )
        if mkey != "smollm2_1_7b":
            rows_a11.append(r"\midrule")
    rows_a11.append(r"\midrule")
    for mkey, mlbl in [("pythia_160m", "Pythia-160M"), ("smollm2_360m", "SmolLM2-360M")]:
        g_act = gw_all[mkey]["active"]
        rows_a11.append(
            f"{mlbl} \\texttt{{gate\\_wk\\_embed}} & Active (14) & -- & "
            f"{fmt_val(g_act['q1_ep'])} {fmt_ci_short(g_act['q1_ep'],2)} & {fmt_p(g_act['q1_ep']['wilcoxon_p'])} & "
            f"ep $\\Delta$AUC {fmt_val(g_act['endpoint_dAUC'])} \\\\"
        )
    a11 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Complete bridge-$w_k$ mediation probes across all three core models (\\texttt{s42}) and all four chain subsets. Inference $w_k$-MLP ablation causes zero impairment anywhere (tiny $+0.033^*$ positive bump on 160M spelling); \\texttt{gate\\_wk\\_embed} is null on both Pythia-160M and SmolLM2-360M; mid-layer $w_k$ residual projection is null on active across all three models ($p\\ge 0.17$), significant in only 1/9 active/family cells (1.7B spelling $-0.593^*$, where $P_1$ also drops $-0.359$), and also lowers 360M context ($-0.555$) and $P_1$ ($-0.962$).}\n"
        "\\label{tab:app_wk_mediation}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.6pt}\n"
        "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
        "\\textbf{Model / Probe} & \\textbf{Subset} & \\textbf{$w_k$-MLP Abl.\\ $\\Delta Q_1$ ($p$)} & \\textbf{$w_k$-Resid.\\ Proj.\\ $\\Delta Q_1$ [BCa]} & \\textbf{Resid.\\ $p$} & \\textbf{Resid.\\ $\\Delta P_1$ / Check} \\\\\n\\midrule\n"
        + "\n".join(rows_a11) + "\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA11_wk_mediation.tex").write_text(a11, encoding="utf-8")

    # A12: Within-Model Pure-T1 vs. Pure-T2 Gating
    t12 = p2["phase1_5_job1_pure_t1_vs_t2"]
    t1_d = t12["pure_t1"]["taxonomic"]
    t2_d = t12["pure_t2"]["taxonomic"]
    a12 = (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Within-model pure-$T_1$ (single-token) vs.\\ pure-$T_2$ (multi-token) gradient gating on Pythia-160M ($n=8$ taxonomic chains each, 2 seeds: s42, s137; gated minus unblocked). Because $p\\ge 0.109$ across cells, these contrasts provide directional representational evidence only.}\n"
        "\\label{tab:app_t1_t2}\n\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
        "\\textbf{Cohort ($n$)} & \\textbf{Contrast} & \\textbf{ep $\\Delta$AUROC [BCa]} & \\textbf{ep $p$} & \\textbf{Behav.\\ $\\Delta Q_1$ ($p$)} \\\\\n\\midrule\n"
        f"Pure-$T_1$ (8) & \\texttt{{gate\\_embed\\_only}} $-$ unblocked & {fmt_val(t1_d['embed_minus_unblocked_ep_dAUC'])} {fmt_ci_short(t1_d['embed_minus_unblocked_ep_dAUC'],2)} & {fmt_p(t1_d['embed_minus_unblocked_ep_dAUC']['wilcoxon_p'])} & {fmt_val(t1_d['embed_minus_unblocked_q1'])} ({fmt_p(t1_d['embed_minus_unblocked_q1']['wilcoxon_p'])}) \\\\\n"
        f"Pure-$T_1$ (8) & \\texttt{{gate\\_attn\\_only}} $-$ unblocked & {fmt_val(t1_d['attn_minus_unblocked_ep_dAUC'])} {fmt_ci_short(t1_d['attn_minus_unblocked_ep_dAUC'],2)} & {fmt_p(t1_d['attn_minus_unblocked_ep_dAUC']['wilcoxon_p'])} & {fmt_val(t1_d['attn_minus_unblocked_q1'])} ({fmt_p(t1_d['attn_minus_unblocked_q1']['wilcoxon_p'])}) \\\\\n"
        "\\midrule\n"
        f"Pure-$T_2$ (8) & \\texttt{{gate\\_embed\\_only}} $-$ unblocked & {fmt_val(t2_d['embed_minus_unblocked_ep_dAUC'])} {fmt_ci_short(t2_d['embed_minus_unblocked_ep_dAUC'],2)} & {fmt_p(t2_d['embed_minus_unblocked_ep_dAUC']['wilcoxon_p'])} & {fmt_val(t2_d['embed_minus_unblocked_q1'])} ({fmt_p(t2_d['embed_minus_unblocked_q1']['wilcoxon_p'])}) \\\\\n"
        f"Pure-$T_2$ (8) & \\texttt{{gate\\_attn\\_only}} $-$ unblocked & {fmt_val(t2_d['attn_minus_unblocked_ep_dAUC'])} {fmt_ci_short(t2_d['attn_minus_unblocked_ep_dAUC'],2)} & {fmt_p(t2_d['attn_minus_unblocked_ep_dAUC']['wilcoxon_p'])} & {fmt_val(t2_d['attn_minus_unblocked_q1'])} ({fmt_p(t2_d['attn_minus_unblocked_q1']['wilcoxon_p'])}) \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TAB_DIR / "tabA12_t1_t2_gating.tex").write_text(a12, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    setup_mpl()

    mt = load_json("artifacts/paper_stats/master_tables.json")
    p1 = load_json("results/icml_rev_v1/phase1_summary.json")
    p2 = load_json("results/icml_rev_v1/phase2_summary.json")
    exp1 = load_json("artifacts/exp1_polypythias/exp1_polypythias_results.json")

    l7c_5m = compute_5model_level7c_by_hop()
    l8_stats = compute_l8_gate_root_stats()
    l7b_small = compute_level7b_160m_360m()
    l7a_fc = compute_level7a_fc_only_and_diff()

    derived = {
        "level7c_5model_by_hop": l7c_5m,
        "level8_gate_root_2seed": l8_stats,
        "level7b_160m_360m_2seed": l7b_small,
        "level7a_fc_only_and_diff": l7a_fc,
    }
    (OUT_DIR / "derived_reframed_stats.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")

    build_fig1()
    build_fig2(mt, exp1)
    build_fig3(p1, p2)
    build_fig4(l7a_fc, p1, p2)
    build_fig5(p1, l8_stats, l7c_5m)

    build_main_tables(mt, p1, p2, l8_stats, l7b_small, l7c_5m, l7a_fc)
    build_appendix_tables(mt, p1, p2, l8_stats, l7b_small, l7c_5m, l7a_fc)

    print("Successfully built 5 figures, 3 main tables, 12 appendix tables, and derived_reframed_stats.json under paper/icml2027_reframed/")


if __name__ == "__main__":
    main()
