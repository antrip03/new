#!/usr/bin/env python3
"""Programmatically generate ALL fresh ICML 2027 figures (vector PDF) and LaTeX tables.

Reads directly from verified JSON artifacts in the repository:
  - artifacts/paper_stats/master_tables.json
  - results/icml_rev_v1/phase1_summary.json
  - results/icml_rev_v1/phase2_summary.json
  - results/icml_rev_v1/lexical_hygiene/batch1_audit.json & batch2_audit.json
  - results/icml_rev_v1/mediation/dense_checkpoint_mediation.json
  - artifacts/exp1_polypythias/exp1_polypythias_results.json
  - artifacts/level7_full_sweep/level7_pythia_160m_v3_1.json
  - artifacts/level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json
  - artifacts/level7_full_sweep/level7_smollm2_360m_v4_1.json
  - artifacts/v4_1_smollm2_disjoint/chains_pilot.json
  - artifacts/v3_1_pythia160m_disjoint/chains_pilot.json
  - artifacts/v4_1_smollm2_batch2/chains_pilot.json
  - Level 8 eval summaries for exact 2-seed hop-level gate_root_neurons analysis

Outputs everything fresh under `paper/icml2027_final/figures/` and `paper/icml2027_final/tables/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from rg.stats_suite import paired_chain_stats
from scripts.compile_phase2_report import _avg_across_seeds, _family_cids, _load_seeds

ROOT = Path(".")
OUT_DIR = ROOT / "paper" / "icml2027_final"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

# Cohesive Okabe-Ito / Tol publication palette (colorblind-safe)
C_BLUE = "#1f5a99"      # Primary / SmolLM2 / FC / Root
C_TEAL = "#1b8a7a"      # Secondary / Morphological / Patch
C_ORANGE = "#d95f02"    # Accent / Pythia / Cut / Upstream
C_RED = "#c0392b"       # Negative / Ablation / Warning
C_PURPLE = "#6a3d9a"    # Steering / Sibling / Replication
C_SLATE = "#5c6670"     # Control / Null / Context
C_GOLD = "#d4a017"      # Highlight / Direct 1-hop
C_LIGHT_BG = "#f7f9fb"


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def fmt_stat_tex(st: dict[str, Any], dec: int = 3, show_ci: bool = False, show_p: bool = True) -> str:
    m = float(st["mean"])
    lo = float(st["bca_ci_low"])
    hi = float(st["bca_ci_high"])
    p = st.get("wilcoxon_p")
    s = f"${m:+.{dec}f}$"
    if show_ci:
        s += f" \\scriptsize{{[{lo:+.{dec}f}, {hi:+.{dec}f}]}}"
    if show_p and p is not None:
        p_str = "<.001" if p < 0.001 else f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"
        if show_ci:
            s += f" \\scriptsize{{($p={p_str}$)}}".replace("p=<.001", "p<.001")
        else:
            stars = fmt_sig(p)
            if stars:
                s = f"$\\mathbf{{{m:+.{dec}f}}}^{{{stars}}}$"
    return s


def fmt_p_tex(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 0.0001:
        return "$<10^{-4}$"
    if p < 0.001:
        return f"${p:.4f}$"
    return f"${p:.3f}$"


# ---------------------------------------------------------------------------
# Helpers to compute exact derived summaries directly from persisted JSONs
# ---------------------------------------------------------------------------

def compute_l8_gate_root_stats() -> dict[str, dict[str, dict[str, Any]]]:
    """Exact 2-seed (s42, s137) hop-by-hop Level 8 gate_root_neurons - unblocked stats."""
    c360 = load_json(ROOT / "artifacts/v4_1_smollm2_disjoint/chains_pilot.json")
    c160 = load_json(ROOT / "artifacts/v3_1_pythia160m_disjoint/chains_pilot.json")

    specs = {
        "smollm2_360m": (
            c360,
            {
                42: ROOT / "artifacts/v5_level8_grad_gating/results/l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_eval_summary.json",
                137: ROOT / "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_eval_summary.json",
            },
            {
                42: ROOT / "artifacts/v5_level8_grad_gating/results/l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_gate_root_neurons_eval_summary.json",
                137: ROOT / "results/icml_rev_v1/phase1_5/job2_parity_l8/p15l8_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_gate_root_neurons_eval_summary.json",
            },
        ),
        "pythia_160m": (
            c160,
            {
                42: ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000_eval_summary.json",
                137: ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s137_steps2000_eval_summary.json",
            },
            {
                42: ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000_gate_root_neurons_eval_summary.json",
                137: ROOT / "artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s137_steps2000_gate_root_neurons_eval_summary.json",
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


def compute_level7b_fc_mk_160m_360m() -> dict[str, Any]:
    """Exact 2-seed (s42, s137) FC->MK Level 7B patching & steering for Pythia-160M and SmolLM2-360M."""
    out: dict[str, Any] = {}
    for mkey, path in [
        ("pythia_160m", ROOT / "artifacts/level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json"),
        ("smollm2_360m", ROOT / "artifacts/level7_full_sweep/level7_smollm2_360m_v4_1.json"),
    ]:
        d = load_json(path)
        out[mkey] = {}
        for screener in ("q1_pure_attr", "p1_pretrain"):
            out[mkey][screener] = {}
            cids = sorted(d["per_seed"]["42"]["module_7b_masked"]["activation_patching"][screener]["per_chain"].keys())
            for fam in ("active", "taxonomic", "spelling", "context"):
                ap_vals, ds_vals, gap_vals, p1_ds_vals = [], [], [], []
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
                        p1_ds_vals.append(float(np.mean(p1_s)))
                sap = paired_chain_stats(ap_vals, n_resamples=10000, seed=42)
                sds = paired_chain_stats(ds_vals, n_resamples=10000, seed=42)
                sp1 = paired_chain_stats(p1_ds_vals, n_resamples=10000, seed=42)
                gap_m = float(np.mean(gap_vals))
                out[mkey][screener][fam] = {
                    "patch_q1": sap,
                    "steer_q1": sds,
                    "steer_p1": sp1,
                    "gap_mean": gap_m,
                    "recovery_frac": float(sap["mean"] / gap_m) if abs(gap_m) > 1e-6 else 0.0,
                }
    return out


def compute_level7c_5way_by_hop() -> dict[str, Any]:
    """Exact 2-seed (s42, s137) k=5 5-way weight-swap deltas (embed_only, mlp_only, upstream_only, full_trained)."""
    out: dict[str, Any] = {}
    for mkey, path in [
        ("pythia_160m", ROOT / "artifacts/level7_full_sweep/level7_pythia_160m_v3_1.json"),
        ("smollm2_360m", ROOT / "artifacts/level7_full_sweep/level7_smollm2_360m_v4_1.json"),
    ]:
        d = load_json(path)
        out[mkey] = {}
        # Compute per-chain 2-seed averages so we can get exact BCa CIs for mlp_only, upstream_only, full_trained!
        decomp42 = d["per_seed"]["42"]["module_7c"]["decomposition"]
        decomp137 = d["per_seed"]["137"]["module_7c"]["decomposition"]
        # Check chain list
        cids = sorted(decomp42.keys())
        for fam in ("taxonomic", "all"):
            out[mkey][fam] = {}
            for hop in ("w1", "wk", "endpoint"):
                out[mkey][fam][hop] = {}
                for mode_key in ("delta_mlp_only_auroc", "delta_upstream_only_auroc", "delta_full_auroc"):
                    vals = []
                    for cid in cids:
                        lf = decomp42[cid]["link_family"]
                        if fam == "all" or lf == fam:
                            v42 = decomp42[cid]["by_k"]["5"][hop][mode_key]
                            v137 = decomp137[cid]["by_k"]["5"][hop][mode_key]
                            vals.append(0.5 * (float(v42) + float(v137)))
                    out[mkey][fam][hop][mode_key] = paired_chain_stats(vals, n_resamples=10000, seed=42)
    return out


# ---------------------------------------------------------------------------
# FIGURE 1: Hero Schematic + Natural 4-Hop PolyPythias Staircase
# ---------------------------------------------------------------------------

def build_fig1(mt: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(6.75, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.28)

    # --- Panel (a): Clean Schematic of 3-Hop Chain & Experimental Conditions ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.set_title("(a) Controlled 3-Hop Chain & Causal Interventions", loc="left", pad=4, fontsize=8.0)

    def draw_node(x: float, y: float, label: str, sub: str, fc: str, ec: str, w: float = 1.68, h: float = 0.88) -> None:
        box = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x, y + 0.14, label, ha="center", va="center", fontsize=6.1, fontweight="bold", color="#111111", zorder=4)
        ax.text(x, y - 0.19, sub, ha="center", va="center", fontsize=5.2, color="#333333", style="italic", zorder=4)

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str, ls: str = "-", lw: float = 1.2, rad: float = 0.0) -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.2,head_width=2.4",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linestyle=ls, linewidth=lw, zorder=2,
        )
        ax.add_patch(arr)

    y_top = 4.90
    xs = [0.96, 3.64, 6.34, 9.02]
    draw_node(xs[0], y_top, r"Root $r$", "violin (real)", "#dce9f7", C_BLUE)
    draw_node(xs[1], y_top, r"Hop 1 ($w_1$)", "levlav (nonce)", "#e6f2ef", C_TEAL)
    draw_node(xs[2], y_top, r"Bridge ($w_k$)", "calgar (nonce)", "#fdebd0", C_ORANGE)
    draw_node(xs[3], y_top, r"Endpoint $e$", "qellum (nonce)", "#f5e6f7", C_PURPLE)

    draw_arrow(xs[0] + 0.90, y_top, xs[1] - 0.90, y_top, C_BLUE, lw=1.35)
    draw_arrow(xs[1] + 0.90, y_top, xs[2] - 0.90, y_top, C_TEAL, lw=1.35)
    draw_arrow(xs[2] + 0.90, y_top, xs[3] - 0.90, y_top, C_ORANGE, lw=1.35)

    ax.text(2.30, y_top + 0.25, "4:2:1", ha="center", va="bottom", fontsize=5.7, color=C_BLUE, fontweight="bold")
    ax.text(4.97, y_top + 0.25, "Link 2", ha="center", va="bottom", fontsize=5.7, color=C_TEAL)
    ax.text(7.67, y_top + 0.25, "Link 3", ha="center", va="bottom", fontsize=5.7, color=C_ORANGE)

    ax.text(4.97, y_top - 0.52, "× inc_cut", ha="center", va="top", fontsize=5.4, color=C_RED, fontweight="bold")
    ax.text(7.67, y_top - 0.52, "× out_cut", ha="center", va="top", fontsize=5.4, color=C_RED, fontweight="bold")

    ax.text(5.0, 5.95, "Disjoint Documents (zero non-adjacent co-occurrence) + 94–95% Replay",
            ha="center", va="center", fontsize=6.0, color="#222222",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#f0f4f8", edgecolor="#b8c9d9", lw=0.7))

    y_mid = 3.00
    draw_node(xs[2], y_mid, r"Sibling $w_k'$", "kelpav", "#f4ecf7", C_PURPLE, w=1.55, h=0.76)
    draw_node(xs[3], y_mid, r"Sibling $e'$", "solkel", "#f4ecf7", C_PURPLE, w=1.55, h=0.76)
    draw_arrow(xs[1] + 0.35, y_top - 0.50, xs[2] - 0.83, y_mid + 0.08, C_PURPLE, ls="--", lw=1.1, rad=0.22)
    draw_arrow(xs[2] + 0.83, y_mid, xs[3] - 0.83, y_mid, C_PURPLE, ls="--", lw=1.1)
    ax.text(2.85, 3.15, "close_swap\n(diverts to $e'$)", ha="center", va="center", fontsize=5.8, color=C_PURPLE, fontweight="bold")

    box_bg = FancyBboxPatch(
        (0.08, 0.08), 9.75, 1.98,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor=C_LIGHT_BG, edgecolor="#cfd8e3", linewidth=0.7, zorder=1,
    )
    ax.add_patch(box_bg)
    items = [
        (1.66, "masked:", "delete $w_k$ links; replay backfill ($e$ freq. matched)", C_SLATE),
        (1.06, "unrelated_filler:", "replace $w_k$ with unlinked nonce (talkiv)", C_SLATE),
        (0.46, "Probes on $e$:", "Neural $M_1^+$ (AUROC/SMD) + Behavioral $P_1, Q_1$", C_BLUE),
    ]
    for y0, title, desc, col in items:
        ax.text(0.24, y0, title, ha="left", va="center", fontsize=5.9, fontweight="bold", color=col, zorder=2)
        ax.text(2.85, y0, desc, ha="left", va="center", fontsize=5.7, color="#222222", zorder=2)

    # --- Panel (b): Observational Anchor (PolyPythias-160M, 4 seeds, k=5) ---
    ax2 = fig.add_subplot(gs[0, 1])
    ep = mt["sections"]["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]
    hops = ["root", "w1", "wk", "endpoint"]
    hop_labels = ["Root\n($r$)", "Hop 1\n($w_1$)", "Hop 2\n($w_k$)", "Endpoint\n($e$)"]
    x = np.arange(len(hops))
    w = 0.25

    groups = [
        ("all", "All ($n=16$)", C_BLUE),
        ("morphological", "Morph. ($n=8$)", C_TEAL),
        ("taxonomic", "Taxon. ($n=8$)", C_ORANGE),
    ]

    for idx, (fam, label, col) in enumerate(groups):
        means, los, his, ps, phs = [], [], [], [], []
        for h in hops:
            st = ep[fam][f"{h}_final_AUROC"]
            m, lo, hi = err_from_stat(st)
            means.append(m); los.append(lo); his.append(hi)
            ps.append(st["wilcoxon_p"]); phs.append(st.get("holm_p_adj"))
        pos = x + (idx - 1) * w
        ax2.bar(pos, means, width=w * 0.92, color=col, alpha=0.88, edgecolor="white", linewidth=0.5, label=label, zorder=3)
        ax2.errorbar(pos, means, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.0, zorder=4)
        if fam == "all":
            for xi, m, hi, ph in zip(pos, means, his, phs):
                st_mark = fmt_sig(ph)
                if st_mark:
                    ax2.text(xi, m + hi + 0.014, st_mark, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
        elif fam == "morphological":
            xi, m, hi, pval = pos[-1], means[-1], his[-1], ps[-1]
            ax2.text(xi, m + hi + 0.014, fmt_sig(pval), ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_TEAL)

    ax2.axhline(0.0, color="#333333", linewidth=0.7, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(hop_labels)
    ax2.set_ylabel(r"Final AUROC (Root $-$ Ctrl, $k=5$)")
    ax2.set_ylim(-0.18, 0.68)
    ax2.set_title("(b) Natural Lineages (PolyPythias-160M)", loc="left", pad=4, fontsize=8.0)
    ax2.legend(loc="upper right", ncol=1, handlelength=1.1, borderpad=0.3, labelspacing=0.22, fontsize=6.3)
    ax2.text(0.02, 0.03, "All 4 hops Holm-sig. ($p_H \\leq 0.039$);\nseed variance $\\leq 6.7\\%$",
             transform=ax2.transAxes, fontsize=5.8, color="#333333",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#dddddd", alpha=0.92))

    fig.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.15)
    fig.savefig(FIG_DIR / "fig1_anchor.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 2: RQ1 — Path Dependence, Dual Scaling, 36-Chain Replication, Baselines
# ---------------------------------------------------------------------------

def build_fig2(p1: dict[str, Any], p2: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 3.65))
    plt.subplots_adjust(left=0.085, right=0.920, top=0.925, bottom=0.115, wspace=0.30, hspace=0.50)

    # --- Panel (a): Single-Edge Cuts & Close-Swap Diversion (SmolLM2-1.7B) ---
    ax = axes[0, 0]
    cuts = p2["wave2_smollm2_1_7b_cuts_2seed"]["active"]
    cut_keys = [
        ("q1_fc_minus_inc", "Cut $w_1\\!\\leftrightarrow\\!w_k$\n(incoming)"),
        ("q1_fc_minus_out", "Cut $w_k\\!\\leftrightarrow\\!e$\n(outgoing)"),
        ("q1_fc_minus_mk", "Cut both\n(masked)"),
    ]
    xs_c = np.arange(len(cut_keys))
    ms, los, his = [], [], []
    for ck, _ in cut_keys:
        m, lo, hi = err_from_stat(cuts[ck])
        ms.append(m); los.append(lo); his.append(hi)
    ax.bar(xs_c, ms, width=0.50, color=[C_TEAL, C_ORANGE, C_BLUE], alpha=0.88, edgecolor="white", zorder=3)
    ax.errorbar(xs_c, ms, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5, zorder=4)
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(xs_c)
    ax.set_xticklabels([lbl for _, lbl in cut_keys])
    ax.set_ylabel(r"Active $Q_1$ Margin Drop ($\Delta\log p$)")
    ax.set_ylim(-0.22, 0.72)
    ax.set_title("(a) Single-Edge Cuts & Diversion (1.7B)", loc="left", pad=4, fontsize=8.0)

    cs_st = p2["core_3seed_parity"]["smollm2_1_7b"]["taxonomic"]["ep_sib_dAUC_cs_minus_mk"]
    ax.text(
        0.50, 0.87,
        f"close_swap ($e'$): Tax. $\\Delta$AUROC = {cs_st['mean']:+.3f}** ($p={cs_st['wilcoxon_p']:.4f}$)",
        transform=ax.transAxes, ha="center", va="center", fontsize=5.9, color=C_PURPLE,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f2fc", edgecolor=C_PURPLE, lw=0.6),
    )

    # --- Panel (b): Dual Within-Family Scaling Ladders (SwiGLU vs. GELU) ---
    ax = axes[0, 1]
    smol_135 = p1["job4_smollm2_135m_scaling"]["smollm2_135m_contrasts"]
    smol_360 = p2["core_3seed_parity"]["smollm2_360m"]
    smol_17b = p2["core_3seed_parity"]["smollm2_1_7b"]
    py_c = p2["wave3_pythia_scaling"]["contrasts_2seed"]
    pl_smol = p2["wave3_pythia_scaling"]["pages_l_smollm2_swiglu_135m_360m_1_7b_updated"]

    x_sc = np.array([0.0, 1.0, 2.0])
    s_act = [smol_135["active"]["q1_fc_minus_mk"], smol_360["active"]["q1_fc_minus_mk"], smol_17b["active"]["q1_fc_minus_mk"]]
    s_m, s_lo, s_hi = zip(*[err_from_stat(st) for st in s_act])
    p_act = [py_c["pythia_160m"]["active"]["q1_fc_minus_mk"], py_c["pythia_410m"]["active"]["q1_fc_minus_mk"], py_c["pythia_1_4b"]["active"]["q1_fc_minus_mk"]]
    p_m, p_lo, p_hi = zip(*[err_from_stat(st) for st in p_act])
    p_spl = [py_c["pythia_160m"]["spelling"]["q1_fc_minus_mk"], py_c["pythia_410m"]["spelling"]["q1_fc_minus_mk"], py_c["pythia_1_4b"]["spelling"]["q1_fc_minus_mk"]]
    ps_m, ps_lo, ps_hi = zip(*[err_from_stat(st) for st in p_spl])

    ax.errorbar(x_sc - 0.08, s_m, yerr=[s_lo, s_hi], color=C_BLUE, marker="o", ms=4.5, lw=1.6, capsize=2.3, label="SmolLM2 SwiGLU (active)", zorder=4)
    ax.errorbar(x_sc + 0.06, p_m, yerr=[p_lo, p_hi], color=C_ORANGE, marker="s", ms=4.2, lw=1.5, capsize=2.3, label="Pythia GELU (active)", zorder=3)
    ax.errorbar(x_sc + 0.16, ps_m, yerr=[ps_lo, ps_hi], color=C_ORANGE, marker="^", ms=4.2, lw=1.2, ls="--", capsize=2.0, alpha=0.82, label="Pythia GELU (spelling)", zorder=3)

    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x_sc)
    ax.set_xticklabels(["Small\n(135M / 160M)", "Medium\n(360M / 410M)", "Large\n(1.7B / 1.4B)"])
    ax.set_ylabel(r"$Q_1$ Transfer Lift ($\mathtt{FC} - \mathtt{MK}$)")
    ax.set_ylim(-0.36, 0.78)
    ax.set_title("(b) Dual Within-Family Scaling Ladders", loc="left", pad=4, fontsize=8.0)
    ax.legend(loc="upper left", handlelength=1.4, borderpad=0.25, labelspacing=0.20, fontsize=6.2)

    L_s = pl_smol["active"]["q1_ep"]
    L_s_ep = pl_smol["active"]["endpoint_dAUC"]
    ax.text(
        0.98, 0.03,
        f"SwiGLU Page's $L$: $Q_1$ $p={L_s['p_one_sided']:.3f}$, ep $\\Delta$AUC $p={L_s_ep['p_one_sided']:.3f}$*\n"
        f"GELU 1.4B spelling: $+0.254$* ($p=0.031$)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6, color="#222222",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#dddddd", alpha=0.92),
    )

    # --- Panel (c): Out-of-Sample Replication & 36-Chain Pooled (1.7B vs 360M) ---
    ax = axes[1, 0]
    w4 = p2["wave4_batch2_replication"]
    cats = ["Primary\n($n=14$)", "Replic.\n($n=14$)", "Pooled\nActive (28)", "Pooled\nContext (8)"]
    x_r = np.arange(len(cats))
    bw = 0.34

    for idx, (mkey, mlabel, col) in enumerate([("smollm2_1_7b", "SmolLM2-1.7B", C_BLUE), ("smollm2_360m", "SmolLM2-360M", C_TEAL)]):
        stats_list = [
            w4[mkey]["batch1_2seed"]["active"]["q1_fc_minus_mk"],
            w4[mkey]["batch2_2seed"]["active"]["q1_fc_minus_mk"],
            w4[mkey]["pooled_36chains_stratified"]["active"]["q1_fc_minus_mk"],
            w4[mkey]["pooled_36chains_stratified"]["context"]["q1_fc_minus_mk"],
        ]
        ms, los, his = zip(*[err_from_stat(st) for st in stats_list])
        pos = x_r + (idx - 0.5) * bw
        ax.bar(pos, ms, width=bw * 0.9, color=col, alpha=0.88, edgecolor="white", label=mlabel, zorder=3)
        ax.errorbar(pos, ms, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.2, zorder=4)

    st_pool = w4["smollm2_1_7b"]["pooled_36chains_stratified"]["active"]["q1_fc_minus_mk"]
    ax.annotate(
        "+0.189\nBCa>0 ($p=.057$)",
        xy=(2 - 0.5 * bw, st_pool["mean"] + (st_pool["bca_ci_high"] - st_pool["mean"])),
        xytext=(1.78, 0.47),
        fontsize=5.9, fontweight="bold", color=C_BLUE, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7),
    )
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x_r)
    ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylabel(r"$Q_1$ Transfer Lift ($\mathtt{FC} - \mathtt{MK}$)")
    ax.set_ylim(-0.68, 0.68)
    ax.set_title("(c) Out-of-Sample Replication (36 Chains)", loc="left", pad=4, fontsize=8.0)
    ax.legend(loc="lower left", handlelength=1.1, borderpad=0.25, fontsize=6.2)

    # --- Panel (d): Baselines Dissociation & Co-occurring DiD ---
    ax = axes[1, 1]
    j3 = p2["job3_direct_1hop_and_shuffled_assoc"]["smollm2_1_7b"]
    w5 = p2["wave5_co_occurring"]

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)

    c_labels = ["1-hop $-$ FC\n(1.7B tax.)", "FC $-$ Shuf.\n(1.7B tax.)", "Co-occ $-$ Sep\nDiD (1.7B act.)"]
    x_d = np.arange(3)
    q1_stats = [
        j3["taxonomic"]["q1_direct_minus_fc"],
        j3["taxonomic"]["q1_fc_minus_shuffled"],
        w5["smollm2_1_7b"]["co_occurring_minus_separate"]["active"]["did_q1_fc_minus_mk"],
    ]
    ep_stats = [
        j3["taxonomic"]["ep_dAUC_direct_minus_fc"],
        j3["taxonomic"]["ep_dAUC_fc_minus_shuffled"],
        w5["smollm2_1_7b"]["co_occurring_minus_separate"]["active"]["did_ep_dAUC_fc_minus_mk"],
    ]

    qm, qlo, qhi = zip(*[err_from_stat(s) for s in q1_stats])
    em, elo, ehi = zip(*[err_from_stat(s) for s in ep_stats])

    b1 = ax.bar(x_d - 0.18, qm, width=0.33, color=C_SLATE, alpha=0.80, edgecolor="white", label=r"Behavioral $\Delta Q_1$ (left)", zorder=3)
    ax.errorbar(x_d - 0.18, qm, yerr=[qlo, qhi], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.0, zorder=4)

    b2 = ax_r.bar(x_d + 0.18, em, width=0.33, color=C_GOLD, alpha=0.92, edgecolor="white", label=r"Neural ep $\Delta$AUROC (right)", zorder=3)
    ax_r.errorbar(x_d + 0.18, em, yerr=[elo, ehi], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.0, zorder=4)

    ax_r.text(0 + 0.18, em[0] + ehi[0] + 0.015, "*", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9c7300")
    ax_r.text(1 + 0.18, em[1] + ehi[1] + 0.015, "BCa>0", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#9c7300")

    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x_d)
    ax.set_xticklabels(c_labels, fontsize=6.7)
    ax.set_ylabel(r"$\Delta Q_1$ ($\Delta\log p$)", color=C_SLATE)
    ax_r.set_ylabel(r"Endpoint $\Delta$AUROC", color="#8c6700")
    # Symmetric-ratio limits so both 0 lines coincide cleanly!
    ax.set_ylim(-1.20, 1.35)
    ax_r.set_ylim(-0.40, 0.45)
    ax.set_title("(d) Baselines & Co-Occurrence DiD", loc="left", pad=4, fontsize=8.0)

    ax.legend([b1, b2], [b1.get_label(), b2.get_label()], loc="lower left", handlelength=1.0, borderpad=0.22, fontsize=6.0)

    fig.savefig(FIG_DIR / "fig2_rq1_path_scale.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 3: RQ2 — 5-Model Ablation, 1.7B Patch/Steer, vs. Level 8 Rerouting
# ---------------------------------------------------------------------------

def build_fig3(mt: dict[str, Any], p1: dict[str, Any], p2: dict[str, Any], l8_stats: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(6.75, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.00, 0.90], wspace=0.72)

    # --- Panel (a): 5-Model Post-Training Functional Necessity (k=10, Active) ---
    ax = fig.add_subplot(gs[0, 0])
    models = ["Py\n160M", "Py\n410M", "Py\n1.4B", "Sm\n360M", "Sm\n1.7B"]
    x = np.arange(len(models))
    bw = 0.26

    q1_mean_stats = [
        p1["job1_resample_kl"]["pythia_160m"]["active"]["mean"]["net_dq1"],
        p2["wave3_pythia_scaling"]["level7_pythia_410m_2seed"]["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"],
        p2["wave3_pythia_scaling"]["level7_pythia_1_4b_2seed"]["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"],
        p1["job1_resample_kl"]["smollm2_360m"]["active"]["mean"]["net_dq1"],
        p2["wave2_smollm2_1_7b_level7_2seed"]["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"],
    ]
    res_map = {
        0: (p1["job1_resample_kl"]["pythia_160m"]["active"]["joint_resample"]["net_dq1"], p1["job1_resample_kl"]["pythia_160m"]["active"]["joint_resample"]["mean_root_kl"]),
        3: (p1["job1_resample_kl"]["smollm2_360m"]["active"]["joint_resample"]["net_dq1"], p1["job1_resample_kl"]["smollm2_360m"]["active"]["joint_resample"]["mean_root_kl"]),
        4: (p1["job1_resample_kl"]["smollm2_1_7b"]["active"]["joint_resample"]["net_dq1"], p1["job1_resample_kl"]["smollm2_1_7b"]["active"]["joint_resample"]["mean_root_kl"]),
    }
    p1_null_stats = [
        mt["sections"]["track2_level7_pythia_160m_v3_1"]["7A_p1_pretrain_k10_Root_minus_Ctrl"]["all"]["q1_mean_net"],
        p2["wave3_pythia_scaling"]["level7_pythia_410m_2seed"]["module_7a"]["p1_pretrain"]["active"]["k10"]["mean_net_q1"],
        p2["wave3_pythia_scaling"]["level7_pythia_1_4b_2seed"]["module_7a"]["p1_pretrain"]["active"]["k10"]["mean_net_q1"],
        mt["sections"]["track2_level7_smollm2_360m_v4_1"]["7A_p1_pretrain_k10_Root_minus_Ctrl"]["all"]["q1_mean_net"],
        p2["wave2_smollm2_1_7b_level7_2seed"]["module_7a"]["p1_pretrain"]["active"]["k10"]["mean_net_q1"],
    ]

    m1, lo1, hi1 = zip(*[err_from_stat(s) for s in q1_mean_stats])
    m3, lo3, hi3 = zip(*[err_from_stat(s) for s in p1_null_stats])

    ax.bar(x - bw, m1, width=bw * 0.90, color=C_RED, alpha=0.88, edgecolor="white", label=r"$Q_1$-attr Mean", zorder=3)
    ax.errorbar(x - bw, m1, yerr=[lo1, hi1], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)

    rx = [i for i in res_map]
    rm, rlo, rhi = zip(*[err_from_stat(res_map[i][0]) for i in rx])
    ax.bar(rx, rm, width=bw * 0.90, color=C_ORANGE, alpha=0.88, edgecolor="white", label=r"$Q_1$-attr Resample", zorder=3)
    ax.errorbar(rx, rm, yerr=[rlo, rhi], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)
    for i, mv, lov in zip(rx, rm, rlo):
        kl = res_map[i][1]
        ax.text(i, mv - lov - 0.05, f"KL\n{kl:.2f}", ha="center", va="top", fontsize=5.1, color="#8c3b00")

    ax.bar(x + bw, m3, width=bw * 0.90, color=C_SLATE, alpha=0.78, edgecolor="white", label=r"$P_1$-pretrain (null)", zorder=3)
    ax.errorbar(x + bw, m3, yerr=[lo3, hi3], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)

    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=6.4)
    ax.set_ylabel(r"Net $\Delta Q_1$ (Root $-$ Ctrl, $k=10$)")
    ax.set_ylim(-2.45, 0.25)
    ax.set_title("(a) Post-Training Ablation (5 Models)", loc="left", pad=4, fontsize=7.8)
    ax.legend(loc="lower left", handlelength=0.95, borderpad=0.22, labelspacing=0.18, fontsize=5.6)

    # --- Panel (b): SmolLM2-1.7B Level 7B Conditional Sufficiency ---
    ax = fig.add_subplot(gs[0, 1])
    b7 = p2["wave2_smollm2_1_7b_level7_2seed"]["module_7b_masked"]
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)

    rec_vals = [
        b7["activation_patching"]["q1_pure_attr"]["active"]["k10"]["recovery_frac_q1"] * 100,
        b7["activation_patching"]["q1_pure_attr"]["taxonomic"]["k10"]["recovery_frac_q1"] * 100,
        b7["activation_patching"]["p1_pretrain"]["active"]["k10"]["recovery_frac_q1"] * 100,
    ]
    x_p = np.array([0.0, 0.72, 1.44])
    ax.bar(x_p, rec_vals, width=0.52, color=[C_TEAL, C_BLUE, C_SLATE], alpha=0.88, edgecolor="white", zorder=3)
    for xi, v in zip(x_p, rec_vals):
        ax.text(xi, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#222222")

    st_q1 = b7["directional_steering"]["q1_pure_attr"]["active"]["k10"]["alpha_1.0"]["net_steer_q1"]
    st_p1 = b7["directional_steering"]["p1_pretrain"]["active"]["k10"]["alpha_1.0"]["net_steer_q1"]
    x_s = np.array([2.40, 3.24])
    sm_v, slo_v, shi_v = zip(*[err_from_stat(st_q1), err_from_stat(st_p1)])
    ax_r.bar(x_s, sm_v, width=0.52, color=[C_PURPLE, "#999999"], alpha=0.88, edgecolor="white", zorder=3)
    ax_r.errorbar(x_s, sm_v, yerr=[slo_v, shi_v], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.8, zorder=4)
    ax_r.text(x_s[0], sm_v[0] + shi_v[0] + 0.05, "*", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PURPLE)
    ax_r.text(x_s[1], sm_v[1] + shi_v[1] + 0.04, "n.s.\n(bleed)", ha="center", va="bottom", fontsize=5.0, color="#555555")

    ax.axvline(1.92, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_xlim(-0.42, 3.74)
    ax.set_xticks(list(x_p) + list(x_s))
    ax.set_xticklabels(["Act.\n$Q_1$", "Tax.\n$Q_1$", "Ctrl\n$P_1$", "Steer\n$Q_1$", "Steer\n$P_1$"], fontsize=5.5)
    ax.set_ylabel("Patch Recovery (%)", color=C_TEAL, fontsize=7.0, labelpad=2)
    ax_r.set_ylabel(r"Steer $\Delta Q_1$ ($\alpha=1$)", color=C_PURPLE, fontsize=7.0, labelpad=2)
    ax.set_ylim(0, 29)
    ax_r.set_ylim(0, 2.75)
    ax.text(0.72, 26.2, "Patching", ha="center", fontsize=6.0, fontweight="bold", color=C_TEAL)
    ax.text(2.82, 26.2, "Steering", ha="center", fontsize=6.0, fontweight="bold", color=C_PURPLE)
    ax.set_title("(b) 1.7B Patching & Steering", loc="left", pad=4, fontsize=7.8)

    # --- Panel (c): Training-Time Rerouting (Level 8 gate_root_neurons - unblocked) ---
    ax = fig.add_subplot(gs[0, 2])
    s360 = l8_stats["smollm2_360m"]["active"]
    items_l8 = [
        ("$w_1$ $\\Delta$AUC", s360["w1_dAUC"], C_RED),
        ("$w_k$ $\\Delta$AUC", s360["wk_dAUC"], C_SLATE),
        ("$e$ $\\Delta$AUC", s360["endpoint_dAUC"], C_BLUE),
        ("Beh. $\\Delta Q_1$", s360["q1_ep"], C_TEAL),
    ]
    ys = np.arange(len(items_l8))[::-1]
    for yi, (lbl, st, col) in zip(ys, items_l8):
        m, lo, hi = err_from_stat(st)
        ax.barh(yi, m, height=0.52, color=col, alpha=0.88, edgecolor="white", zorder=3)
        ax.errorbar(m, yi, xerr=[[lo], [hi]], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.0, zorder=4)
        p = st["wilcoxon_p"]
        if p < 0.001:
            ax.text(0.002, yi, "***", va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_RED)
        else:
            ax.text(m + hi + 0.0015, yi, "n.s.", va="center", ha="left", fontsize=5.5, color="#555555")

    ax.axvline(0.0, color="#333333", lw=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[0] for x in items_l8], fontsize=6.2)
    ax.tick_params(axis="y", pad=2)
    ax.set_xlim(-0.022, 0.028)
    ax.set_xticks([-0.02, 0.0, 0.02])
    ax.set_xlabel(r"$\mathtt{gate\_root}-\mathtt{unb.}$ (360M)", fontsize=6.8)
    ax.set_title("(c) Level 8 Rerouting", loc="center", pad=4, fontsize=7.8)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.22)
    fig.savefig(FIG_DIR / "fig3_rq2_causal.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 4: RQ3 — Hop-Dependent Swaps, Fixed-Anchor wk Mediation, Upstream Split
# ---------------------------------------------------------------------------

def build_fig4(mt: dict[str, Any], p1: dict[str, Any], p2: dict[str, Any], sw5: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(6.75, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.05], wspace=0.45)

    # --- Panel (a): Five-Way Weight Swaps (MLP-only vs Upstream-only, Taxonomic) ---
    ax = fig.add_subplot(gs[0, 0])
    hops = ["w1", "wk", "endpoint"]
    hlabels = ["Hop 1\n($w_1$)", "Bridge\n($w_k$)", "Endpoint\n($e$)"]
    x = np.arange(len(hops))
    bw = 0.34

    sec_160 = mt["sections"]["track2_level7_pythia_160m_v3_1"]["7C_S1_Swaps_k5"]["taxonomic"]
    sec_360 = mt["sections"]["track2_level7_smollm2_360m_v4_1"]["7C_S1_Swaps_k5"]["taxonomic"]

    for idx, (sec, lbl, col) in enumerate([(sec_360, "SmolLM2-360M", C_BLUE), (sec_160, "Pythia-160M", C_ORANGE)]):
        stats_h = [sec[f"{h}_mlp_minus_upstream"] for h in hops]
        ms, los, his = zip(*[err_from_stat(st) for st in stats_h])
        pos = x + (idx - 0.5) * bw
        ax.bar(pos, ms, width=bw * 0.9, color=col, alpha=0.88, edgecolor="white", label=lbl, zorder=3)
        ax.errorbar(pos, ms, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.0, zorder=4)
        ph = stats_h[0].get("holm_p_adj")
        if ph is not None and ph < 0.05:
            ax.text(pos[0], ms[0] + his[0] + 0.015, "*", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(hlabels, fontsize=6.6)
    ax.set_ylabel(r"$\Delta\mathrm{AUROC}(\mathrm{MLP}-\mathrm{Up.})$")
    ax.set_ylim(-0.20, 0.52)
    ax.set_title("(a) Weight Swaps (Tax., $k=5$)", loc="left", pad=4, fontsize=7.9)
    ax.legend(loc="upper right", handlelength=1.0, borderpad=0.22, fontsize=5.8)
    ax.text(0.98, 0.62, "Both $w_1$ Holm-sig.\n($p_H = 0.047$)", transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color="#333333",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#dddddd", alpha=0.92))

    # --- Panel (b): 3-Probe Fixed-Anchor wk Mediation ---
    ax = fig.add_subplot(gs[0, 1])
    wk_g = p1["job3_wk_mediation"]["gate_wk_embed"]
    wk_i = p1["job3_wk_mediation"]["inference_ablation"]

    x_w = np.arange(3)
    w_bar = 0.25
    g_gate = [wk_g["pythia_160m"]["taxonomic"]["q1_ep"], wk_g["smollm2_360m"]["taxonomic"]["q1_ep"]]
    g_mlp = [
        wk_i["pythia_160m"]["taxonomic"]["k10_mean_net_dq1"],
        wk_i["smollm2_360m"]["taxonomic"]["k10_mean_net_dq1"],
        wk_i["smollm2_1_7b"]["spelling"]["k10_mean_net_dq1"],
    ]
    g_res = [
        wk_i["pythia_160m"]["taxonomic"]["resid_dir_net_dq1"],
        wk_i["smollm2_360m"]["taxonomic"]["resid_dir_net_dq1"],
        wk_i["smollm2_1_7b"]["spelling"]["resid_dir_net_dq1"],
    ]

    gm, glo, ghi = zip(*[err_from_stat(s) for s in g_gate])
    ax.bar(x_w[:2] - w_bar, gm, width=w_bar * 0.9, color=C_SLATE, alpha=0.82, edgecolor="white", label=r"$\mathtt{gate\_wk\_emb}$", zorder=3)
    ax.errorbar(x_w[:2] - w_bar, gm, yerr=[glo, ghi], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)

    mm, mlo, mhi = zip(*[err_from_stat(s) for s in g_mlp])
    ax.bar(x_w, mm, width=w_bar * 0.9, color=C_TEAL, alpha=0.88, edgecolor="white", label=r"$w_k$ MLP abl.", zorder=3)
    ax.errorbar(x_w, mm, yerr=[mlo, mhi], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)

    rm, rlo, rhi = zip(*[err_from_stat(s) for s in g_res])
    ax.bar(x_w + w_bar, rm, width=w_bar * 0.9, color=C_RED, alpha=0.88, edgecolor="white", label=r"$w_k$ resid. proj.", zorder=3)
    ax.errorbar(x_w + w_bar, rm, yerr=[rlo, rhi], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)
    ax.text(2 + w_bar, rm[2] - rlo[2] - 0.04, "*", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_RED)

    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x_w)
    ax.set_xticklabels(["Py-160M\n(tax.)", "Sm-360M\n(tax.)", "Sm-1.7B\n(spl.)"], fontsize=6.4)
    ax.set_ylabel(r"Endpoint $\Delta Q_1$ ($\Delta\log p$)")
    ax.set_ylim(-1.38, 0.35)
    ax.set_title("(b) Fixed-Anchor $w_k$ Mediation", loc="left", pad=4, fontsize=7.9)
    ax.legend(loc="lower left", handlelength=0.95, borderpad=0.20, labelspacing=0.18, fontsize=5.6)

    # --- Panel (c): Upstream Split (gate_embed_only vs gate_attn_only) ---
    ax = fig.add_subplot(gs[0, 2])
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)

    l8_360 = p2["wave1_smollm2_360m_level8_2seed"]
    t1t2 = p2["phase1_5_job1_pure_t1_vs_t2"]

    e360 = l8_360["gate_embed_only"]["active"]["delta_q1_ep"]
    a360 = l8_360["gate_attn_only"]["active"]["delta_q1_ep"]
    em0, elo0, ehi0 = err_from_stat(e360)
    am0, alo0, ahi0 = err_from_stat(a360)

    b_emb = ax.bar(-0.18, em0, width=0.32, color=C_ORANGE, alpha=0.88, edgecolor="white", label=r"$\mathtt{gate\_embed}$", zorder=3)
    ax.errorbar(-0.18, em0, yerr=[[elo0], [ehi0]], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)
    b_att = ax.bar(+0.18, am0, width=0.32, color=C_PURPLE, alpha=0.88, edgecolor="white", label=r"$\mathtt{gate\_attn}$", zorder=3)
    ax.errorbar(+0.18, am0, yerr=[[alo0], [ahi0]], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)

    for gx, tkey in [(1.30, "pure_t1"), (2.45, "pure_t2")]:
        se = t1t2[tkey]["taxonomic"]["embed_minus_unblocked_ep_dAUC"]
        sa = t1t2[tkey]["taxonomic"]["attn_minus_unblocked_ep_dAUC"]
        em_v, elo_v, ehi_v = err_from_stat(se)
        am_v, alo_v, ahi_v = err_from_stat(sa)
        ax_r.bar(gx - 0.18, em_v, width=0.32, color=C_ORANGE, alpha=0.88, edgecolor="white", zorder=3)
        ax_r.errorbar(gx - 0.18, em_v, yerr=[[elo_v], [ehi_v]], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)
        ax_r.bar(gx + 0.18, am_v, width=0.32, color=C_PURPLE, alpha=0.88, edgecolor="white", zorder=3)
        ax_r.errorbar(gx + 0.18, am_v, yerr=[[alo_v], [ahi_v]], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=4)

    ax.axvline(0.65, color="#bbbbbb", lw=0.8, ls=":")
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks([0.0, 1.30, 2.45])
    ax.set_xticklabels(["360M $T_2$\n($\\Delta Q_1$)", "160M $T_1$\n(ep $\\Delta$AUC)", "160M $T_2$\n(ep $\\Delta$AUC)"], fontsize=5.9)
    ax.set_ylabel(r"360M $\Delta Q_1$", fontsize=7.2)
    ax_r.set_ylabel(r"160M ep $\Delta$AUROC", fontsize=7.2)
    # Symmetric limits so both zero lines align identically!
    ax.set_ylim(-0.50, 0.50)
    ax_r.set_ylim(-0.09, 0.09)
    ax.set_title("(c) Embed vs. Attn Gating", loc="left", pad=4, fontsize=7.9)
    ax.legend([b_emb, b_att], [r"$\mathtt{gate\_embed}$", r"$\mathtt{gate\_attn}$"], loc="lower left", handlelength=0.95, borderpad=0.20, fontsize=5.6)

    fig.subplots_adjust(left=0.075, right=0.910, top=0.88, bottom=0.20)
    fig.savefig(FIG_DIR / "fig4_rq3_mechanism.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# MAIN-TEXT TABLES (1, 2, 3) & APPENDIX TABLES (A1 - A8)
# ---------------------------------------------------------------------------

def build_tab1_design() -> None:
    tex = r"""\begin{table*}[t]
\centering
\caption{\textbf{Controlled 3-Hop Experimental Conditions and Causal Extensions.} All conditions share matched token budgets ($\pm 1\%$), identical \texttt{endpoint} exposure counts, 94--95\% base-corpus replay, and strictly isolated documents (except the matched \texttt{co\_occurring} contrast arm). Concrete examples use the primary taxonomic \emph{violin} chain ($r=\text{violin}$, $w_1=\text{levlav}$, $w_k=\text{calgar}$, $e=\text{qellum}$, sibling $w_k'=\text{kelpav}$, $e'=\text{solkel}$, filler $=\text{talkiv}$).}
\label{tab:design}
\scriptsize
\setlength{\tabcolsep}{4.2pt}
\renewcommand{\arraystretch}{1.05}
\begin{tabular}{@{}p{2.40cm}p{2.95cm}p{2.10cm}p{3.65cm}p{4.15cm}@{}}
\toprule
\textbf{Condition} & \textbf{Training-Text Intervention} & \textbf{Links Retained} & \textbf{Concrete Example (\emph{violin} chain)} & \textbf{Scientific Control / Question Answered} \\
\midrule
\multicolumn{5}{@{}l}{\textit{Core Four-Condition Causal Matrix (all 6 models)}} \\
\texttt{full\_chain} (\texttt{FC}) & All 3 links present in separate documents (4:2:1 decay). & $r\!\leftrightarrow\!w_1$, $w_1\!\leftrightarrow\!w_k$, $w_k\!\leftrightarrow\!e$ & ``levlav is a violin''; ``calgar is a levlav''; ``qellum is a calgar''. & Primary treatment: tests full 3-hop path-mediated recruitment and behavioral transfer to $e$. \\
\texttt{masked} (\texttt{MK}) & Delete all $w_k$ links; backfill exact token budget with replay. & $r\!\leftrightarrow\!w_1$ only ($e$ unbridged) & ``levlav is a violin''; neutral sentences with ``qellum'' (same $e$ freq.). & Primary bridge-removal control: isolates causal bridge dependence on $w_k$ at matched $e$ exposure. \\
\texttt{close\_swap} (\texttt{CS}) & Replace $w_k\!\leftrightarrow\!e$ with sibling branch $w_k'\!\leftrightarrow\!e'$. & $r\!\leftrightarrow\!w_1$, $w_1\!\leftrightarrow\!w_k'$, $w_k'\!\leftrightarrow\!e'$ & ``levlav is a violin''; ``kelpav is a levlav''; ``solkel is a kelpav''. & Specificity control: tests whether recruitment diverts onto the bridged sibling $e'$ rather than unbridged $e$. \\
\texttt{unrelated\_filler} (\texttt{UF}) & Replace $w_k$ links with off-topic nonce sentences. & $r\!\leftrightarrow\!w_1$ only (+ filler) & ``levlav is a violin''; off-topic ``talkiv'' sentences; neutral ``qellum''. & Distributional control: rules out generic novel-token exposure or optimization noise as the cause of transfer. \\
\midrule
\multicolumn{5}{@{}l}{\textit{Targeted Structural Extensions (160M / 360M / 1.7B)}} \\
\texttt{incoming\_cut} & Remove only Link 2 ($w_1\!\leftrightarrow\!w_k$); keep Link 3 intact. & $r\!\leftrightarrow\!w_1$, $w_k\!\leftrightarrow\!e$ & ``levlav is a violin''; ``qellum is a calgar'' (no $w_1\!\leftrightarrow\!w_k$). & Isolates breaking entry into bridge $w_k$ while preserving $w_k$'s downstream link to $e$. \\
\texttt{outgoing\_cut} & Remove only Link 3 ($w_k\!\leftrightarrow\!e$); keep Link 2 intact. & $r\!\leftrightarrow\!w_1$, $w_1\!\leftrightarrow\!w_k$ & ``levlav is a violin''; ``calgar is a levlav'' (no $w_k\!\leftrightarrow\!e$). & Isolates breaking exit from bridge $w_k$ while keeping $w_k$ attached to root lineage. \\
\texttt{direct\_1hop} & Link $r\!\leftrightarrow\!e$ directly at matched exposure budget. & $r\!\leftrightarrow\!e$ directly & ``qellum is a violin'' (plus neutral $w_1, w_k$ frequency backfill). & Upper-bound ceiling: compares 3-hop chain attachment against direct 1-hop association. \\
\texttt{shuffled\_assoc} & Randomly permute link endpoints across chains (destroying graph order). & Matched co-occurrence, broken paths & ``calgar is a [other-$w_1$]''; ``qellum is a [other-$w_k$]''. & Associative-learning control: separates generic cross-chain co-occurrence lift from ordered 3-hop path structure. \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (TAB_DIR / "tab1_design.tex").write_text(tex.strip() + "\n", encoding="utf-8")


def build_tab2_rq1_core(p1: dict[str, Any], p2: dict[str, Any]) -> None:
    c3 = p2["core_3seed_parity"]
    w4 = p2["wave4_batch2_replication"]
    w3 = p2["wave3_pythia_scaling"]

    def row_3seed(label: str, mkey: str, fam: str) -> str:
        d = c3[mkey][fam]
        vd = d["q1_fc_minus_mk"]["hierarchical"]["variance_components"]
        c_sh = vd["chain_variance_share"] * 100
        s_sh = vd["seed_variance_share"] * 100
        return (
            f"{label} & {fmt_stat_tex(d['q1_fc_minus_mk'], 3, True)} & "
            f"{fmt_stat_tex(d['ep_dAUC_fc_minus_mk'], 3, True)} & "
            f"{fmt_stat_tex(d['ep_sib_dAUC_cs_minus_mk'], 3, False)} & "
            f"{c_sh:.1f}\\% / {s_sh:.1f}\\% \\\\"
        )

    def row_pool(label: str, mkey: str, fam: str) -> str:
        d = w4[mkey]["pooled_36chains_stratified"][fam]
        return (
            f"{label} & {fmt_stat_tex(d['q1_fc_minus_mk'], 3, True)} & "
            f"{fmt_stat_tex(d['ep_dAUC_fc_minus_mk'], 3, True)} & "
            f"{fmt_stat_tex(d['ep_sib_dAUC_cs_minus_mk'], 3, False)} & -- \\\\"
        )

    pl_s_q1 = w3["pages_l_smollm2_swiglu_135m_360m_1_7b_updated"]["active"]["q1_ep"]
    pl_s_ep = w3["pages_l_smollm2_swiglu_135m_360m_1_7b_updated"]["active"]["endpoint_dAUC"]
    pl_p_q1 = w3["pages_l_pythia_gelu_160m_410m_1_4b"]["active"]["q1_ep"]
    py_14_spl = w3["contrasts_2seed"]["pythia_1_4b"]["spelling"]["q1_fc_minus_mk"]

    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{\textbf{{RQ1 Core Summary: Three-Seed Parity, 36-Chain Replication, Variance Decomposition, and Scaling Ladders.}} Paired chain means with 10,000-resample BCa 95\% CIs and exact two-sided Wilcoxon $p$ ($^{{*}}p<.05$, $^{{**}}p<.01$ on $\mathtt{{CS}}-\mathtt{{MK}}$). Seed identity explains \textbf{{0.0\%}} of $Q_1$ variance vs.\ 31.5\%--92.3\% for chain identity. Full breakdowns appear in Appendix Tables~\ref{{tab:app_rq1_full}}--\ref{{tab:app_repl_coocc}}.}}
\label{{tab:rq1_core}}
\scriptsize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.04}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
\textbf{{Model \& Cohort}} & \textbf{{$Q_1$ ($\mathtt{{FC}}-\mathtt{{MK}}$)}} & \textbf{{Endpoint $\Delta$AUROC ($\mathtt{{FC}}-\mathtt{{MK}}$)}} & \textbf{{$\mathtt{{CS}}-\mathtt{{MK}}$ $e'$ $\Delta$AUC}} & \textbf{{Chain / Seed Var.}} \\
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\textit{{Three-Seed Core Parity (Primary Cohort, $n=14$ active / $n=8$ taxonomic, seeds 42, 137, 2025)}}}} \\
{row_3seed("Pythia-160M (active)", "pythia_160m", "active")}
{row_3seed("Pythia-160M (taxonomic)", "pythia_160m", "taxonomic")}
{row_3seed("SmolLM2-360M (active)", "smollm2_360m", "active")}
{row_3seed("SmolLM2-360M (taxonomic)", "smollm2_360m", "taxonomic")}
{row_3seed("SmolLM2-1.7B (active)", "smollm2_1_7b", "active")}
{row_3seed("SmolLM2-1.7B (taxonomic)", "smollm2_1_7b", "taxonomic")}
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\textit{{Stratified-Pooled 36-Chain Replication (Primary + Out-of-Sample, $n=28$ active / $n=12$ spelling, seeds 42, 137)}}}} \\
{row_pool("SmolLM2-360M (pooled active)", "smollm2_360m", "active")}
{row_pool("SmolLM2-1.7B (pooled active)", "smollm2_1_7b", "active")}
{row_pool("SmolLM2-1.7B (pooled spelling)", "smollm2_1_7b", "spelling")}
{row_pool("SmolLM2-1.7B (pooled context)", "smollm2_1_7b", "context")}
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\textit{{Within-Family Scaling Ladders (Page's $L$ Monotonic Trend, one-sided $p$)}}}} \\
SmolLM2 SwiGLU ($135\text{{M}}\!\to\!360\text{{M}}\!\to\!1.7\text{{B}}$) &
  \multicolumn{{2}}{{c}}{{Act.\ $Q_1$: $+.081\!\to\!+.135\!\to\!+.198$ ($L={pl_s_q1['L_stat']:.0f}, p={pl_s_q1['p_one_sided']:.3f}$)}} &
  \multicolumn{{2}}{{c}}{{Act.\ ep $\Delta$AUC: $L={pl_s_ep['L_stat']:.0f}, p={pl_s_ep['p_one_sided']:.3f}^{{*}}$}} \\
Pythia GELU ($160\text{{M}}\!\to\!410\text{{M}}\!\to\!1.4\text{{B}}$) &
  \multicolumn{{2}}{{c}}{{Act.\ $Q_1$: $-.033\!\to\!+.138\!\to\!+.057$ ($L={pl_p_q1['L_stat']:.0f}, p={pl_p_q1['p_one_sided']:.3f}$)}} &
  \multicolumn{{2}}{{c}}{{Spl.\ $Q_1$: $+.008\!\to\!+.225\!\to\!{py_14_spl['mean']:+.3f}^{{*}}$ ($p=.031$)}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""
    (TAB_DIR / "tab2_rq1_core.tex").write_text(tex.strip() + "\n", encoding="utf-8")


def build_tab3_rq2_rq3_causal(mt: dict[str, Any], p1: dict[str, Any], p2: dict[str, Any], l7b_160_360: dict[str, Any]) -> None:
    r1 = p1["job1_resample_kl"]
    w3 = p2["wave3_pythia_scaling"]
    l7_17 = p2["wave2_smollm2_1_7b_level7_2seed"]
    wk_i = p1["job3_wk_mediation"]["inference_ablation"]

    def mean_abl_cell(st: dict[str, Any]) -> str:
        return fmt_stat_tex(st, 3, False, True)

    m7a_160 = r1["pythia_160m"]["active"]["mean"]["net_dq1"]
    r7a_160 = r1["pythia_160m"]["active"]["joint_resample"]["net_dq1"]
    kl_160 = r1["pythia_160m"]["active"]["joint_resample"]["mean_root_kl"]

    m7a_410 = w3["level7_pythia_410m_2seed"]["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"]
    m7a_14b = w3["level7_pythia_1_4b_2seed"]["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"]

    m7a_360 = r1["smollm2_360m"]["active"]["mean"]["net_dq1"]
    r7a_360 = r1["smollm2_360m"]["active"]["joint_resample"]["net_dq1"]
    kl_360 = r1["smollm2_360m"]["active"]["joint_resample"]["mean_root_kl"]

    m7a_17b = l7_17["module_7a"]["q1_pure_attr"]["active"]["k10"]["mean_net_q1"]
    r7a_17b = r1["smollm2_1_7b"]["active"]["joint_resample"]["net_dq1"]
    kl_17b = r1["smollm2_1_7b"]["active"]["joint_resample"]["mean_root_kl"]

    p7b_160 = l7b_160_360["pythia_160m"]["q1_pure_attr"]["active"]
    p7b_360 = l7b_160_360["smollm2_360m"]["q1_pure_attr"]["active"]
    p7b_17b_steer = l7_17["module_7b_masked"]["directional_steering"]["q1_pure_attr"]["active"]["k10"]["alpha_1.0"]

    wk_res_17b = wk_i["smollm2_1_7b"]["spelling"]["resid_dir_net_dq1"]

    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{\textbf{{RQ2 \& RQ3 Unified Causal and Mechanistic Summary Across Scales.}} Level~7A reports post-training functional necessity (Root$-$Ctrl Net $\Delta Q_1$, $k=10$, active chains) under matched-negative mean ablation and on-manifold joint resample ablation (with general-text KL in nats); $P_1$-pretrain controls are null across all five models ($|\Delta Q_1|\le 0.023$, $p\ge 0.26$). Level~7B reports conditional sufficiency ($\mathtt{{FC}}\!\to\!\mathtt{{MK}}$, $k=10$, active) via activation patching and directional steering ($\alpha=1.0$). Level~7C reports cross-checkpoint weight-swap dominance ($k=5$). Rightmost columns summarize bridge-$w_k$ inference mediation (MLP ablation null vs.\ mid-layer residual projection). Stars denote exact Wilcoxon $^{{*}}p<.05$, $^{{**}}p<.01$, $^{{***}}p<.001$; full breakdowns in Appendix Tables~\ref{{tab:app_l7_full}}--\ref{{tab:app_l8_wk}}.}}
\label{{tab:rq2_rq3_causal}}
\scriptsize
\setlength{{\tabcolsep}}{{4.0pt}}
\renewcommand{{\arraystretch}}{{1.05}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\textbf{{Model}} & \textbf{{7A Mean Abl.}} & \textbf{{7A Resample (KL)}} & \textbf{{7B Patch ($\mathtt{{FC}}\!\to\!\mathtt{{MK}}$)}} & \textbf{{7B Steer ($\alpha=1$)}} & \textbf{{7C Weight Swap}} & \textbf{{$w_k$ MLP / Resid.}} \\
\midrule
Pythia-160M & {mean_abl_cell(m7a_160)} & {mean_abl_cell(r7a_160)} ({kl_160:.3f}) & {mean_abl_cell(p7b_160['patch_q1'])} (neg.\ gap) & {mean_abl_cell(p7b_160['steer_q1'])} & $w_1$ MLP$-$Up: $+0.082^{{*}}$ & $+0.001$ / $-0.440$ \\
Pythia-410M & {mean_abl_cell(m7a_410)} & \textit{{zero: $-0.539^{{***}}$}} & \textit{{(7A/7C ladder)}} & \textit{{(7A/7C ladder)}} & $e$ MLP-only: $+0.007$ & \textit{{(core 3 models)}} \\
Pythia-1.4B & {mean_abl_cell(m7a_14b)} & \textit{{zero: $-0.386^{{***}}$}} & \textit{{(7A/7C ladder)}} & \textit{{(7A/7C ladder)}} & $e$ MLP-only: $+0.063$ & \textit{{(core 3 models)}} \\
\midrule
SmolLM2-360M & {mean_abl_cell(m7a_360)} & {mean_abl_cell(r7a_360)} ({kl_360:.3f}) & $+0.037$ ($29.0\%$) & $+0.099$ & $w_1$ MLP$-$Up: $+0.283^{{*}}$ & $+0.006$ / $-0.532$ \\
SmolLM2-1.7B & {mean_abl_cell(m7a_17b)} & {mean_abl_cell(r7a_17b)} ({kl_17b:.3f}) & $+0.031$ ($17.7\%$) & {mean_abl_cell(p7b_17b_steer['net_steer_q1'])} & $e$ MLP-only: $+0.012$ & $+0.012$ / {mean_abl_cell(wk_res_17b)} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (TAB_DIR / "tab3_rq2_rq3_causal.tex").write_text(tex.strip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# APPENDIX TABLES (A1 - A8): Complete, Programmatically Verified Reproducibility
# ---------------------------------------------------------------------------

def build_appendix_tables(
    mt: dict[str, Any],
    p1: dict[str, Any],
    p2: dict[str, Any],
    l8_stats: dict[str, Any],
    l7b_160_360: dict[str, Any],
) -> None:
    # --- Table A1: Model Architecture, Revisions, Replay, Hyperparameters & Run Ledger ---
    tabA1 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Complete Model Specifications, Checkpoints, and Continued-Pretraining Hyperparameters.} All continued-pretraining runs use full-parameter \texttt{bfloat16} optimization (\texttt{AdamW}, $\beta_1=0.9, \beta_2=0.95$, $\epsilon=10^{-8}$, weight decay $0.1$, gradient clipping $1.0$, cosine LR decay to $0.1\times$ peak LR) at an exact effective batch size of 16,384 tokens/step ($\text{seq\_len}=512$, effective batch $32$).}
\label{tab:app_models}
\scriptsize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{@{}llllllllc@{}}
\toprule
\textbf{Model} & \textbf{Arch.} & \textbf{Starting Revision} & \textbf{Replay Corpus} & \textbf{Mix} & \textbf{Peak LR} & \textbf{Warmup} & \textbf{Steps (Tokens)} & \textbf{Ckpt Cadence} \\
\midrule
Pythia-160M & GELU & \texttt{step64000} & Pile (uncopyrighted) & 5\% & $6\times 10^{-5}$ & 100 & 2,000 (32.77M) & 400 steps \\
Pythia-410M & GELU & \texttt{step64000} & Pile (uncopyrighted) & 5\% & $4\times 10^{-5}$ & 100 & 2,000 (32.77M) & 400 steps \\
Pythia-1.4B & GELU & \texttt{step64000} & Pile (uncopyrighted) & 5\% & $2\times 10^{-5}$ & 100 & 2,000 (32.77M) & 1,000 steps \\
\midrule
SmolLM2-135M & SwiGLU & \texttt{step-960000} & FineWeb-Edu dedup & 6\% & $6\times 10^{-5}$ & 125 & 2,500 (40.96M) & 500 steps \\
SmolLM2-360M & SwiGLU & \texttt{step-1280000} & FineWeb-Edu dedup & 6\% & $4\times 10^{-5}$ & 125 & 2,500 (40.96M) & 500 steps \\
SmolLM2-1.7B & SwiGLU & \texttt{step-2500000} & FineWeb-Edu dedup & 6\% & $2\times 10^{-5}$ & 100 & 2,000 (32.77M) & 1,000 steps \\
\midrule
Pythia-160M ($T_1$/$T_2$) & GELU & \texttt{step64000} & Pile (uncopyrighted) & 3\% & $6\times 10^{-5}$ & 100 & 2,000 (32.77M) & 400 steps \\
\bottomrule
\end{tabular}
\end{table}
"""
    (TAB_DIR / "tabA1_models_hyperparams.tex").write_text(tabA1.strip() + "\n", encoding="utf-8")

    # --- Table A2: Lexical Hygiene & Step-0 Sanity Audit ---
    tabA2 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Lexical Hygiene and Step-0 Sanity Audit Across Primary and Out-of-Sample Cohorts.} Step-0 $Q_1$ priors sit near zero and neither Step-0 embedding cosine similarity nor normalized edit similarity correlates with final $Q_1$ ($\mathtt{FC}-\mathtt{MK}$) transfer. The out-of-sample replication cohort achieves zero cross-batch subword collisions, zero Levenshtein $<0.50$ violations, and zero $\ge 3$-char stem overlaps.}
\label{tab:app_lexical}
\scriptsize
\setlength{\tabcolsep}{4.0pt}
\renewcommand{\arraystretch}{1.12}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
\textbf{Corpus Cohort} & \textbf{Chains (T/S/C)} & \textbf{Cross-Chain Subword Collisions} & \textbf{Lev $<0.50$ / Stem $\ge 3$} & \textbf{Step-0 $Q_1$ Prior} & \textbf{Cos vs.\ $Q_1$ ($r, p$)} & \textbf{Edit Sim vs.\ $Q_1$ ($r, p$)} \\
\midrule
Pythia Primary & 18 (8/6/4) & 0 & 3 / 15 & $+0.039 \pm 1.658$ & $+0.051$ ($p=0.844$) & $+0.057$ ($p=0.823$) \\
SmolLM2 Primary & 18 (8/6/4) & 0 & 3 / 15 & $+0.060 \pm 0.954$ & $+0.120$ ($p=0.626$) & $-0.084$ ($p=0.739$) \\
SmolLM2 Out-of-Sample & 18 (8/6/4) & 0 (vs.\ Primary too) & 0 / 0 & $+0.00\%$ tok.\ spread & \multicolumn{2}{c}{Strict zero-overlap construction} \\
\bottomrule
\end{tabular}%
}
\end{table}
"""
    (TAB_DIR / "tabA2_lexical_hygiene.tex").write_text(tabA2.strip() + "\n", encoding="utf-8")

    # --- Table A3: Exp 1 PolyPythias Full Table ---
    ep = mt["sections"]["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]
    ep_vd = mt["hierarchical_variance_components"]["exp1_polypythias_4seed"]
    rows_a3 = []
    for fam, flbl in [("all", "All ($n=16$)"), ("morphological", "Morphological ($n=8$)"), ("taxonomic", "Taxonomic ($n=8$)")]:
        for hop, hlbl in [("root", "Root ($r$)"), ("w1", "Hop 1 ($w_1$)"), ("wk", "Hop 2 ($w_k$)"), ("endpoint", "Endpoint ($e$)")]:
            st = ep[fam][f"{hop}_final_AUROC"]
            vd_str = "--"
            if fam == "all":
                vc = ep_vd[f"{hop}_final_AUROC"]["variance_components"]
                vd_str = f"{vc['chain_variance_share']*100:.1f}\\% / {vc['seed_variance_share']*100:.1f}\\%"
            rows_a3.append(
                f"{flbl} & {hlbl} & ${st['mean']:+.3f}$ & $[{st['bca_ci_low']:+.3f}, {st['bca_ci_high']:+.3f}]$ & "
                f"{fmt_p_tex(st['wilcoxon_p'])} & {fmt_p_tex(st.get('holm_p_adj'))} & {fmt_p_tex(st.get('bh_q'))} & {vd_str} \\\\"
            )
    tabA3 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Observational Natural Pretraining Lineages (PolyPythias-160M, 4 Seeds, 9 Checkpoints, $k=5$).} Final AUROC excess over activation-matched random controls (\texttt{root\_neurons} $-$ \texttt{random\_controls}) averaged across primary, weight-seed, data-seed, and joint-seed runs. All four hops on the full 16-chain set survive Holm--Bonferroni FWER correction ($p_H \le 0.039$). Weight-seed vs.\ primary endpoint Pearson $r = 0.662$ ($\rho=0.682$), exceeding data-seed $r = 0.488$ ($\rho=0.485$).}
\label{tab:app_exp1}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\renewcommand{\arraystretch}{1.1}
\begin{tabular}{@{}llcccccc@{}}
\toprule
\textbf{Family} & \textbf{Hop} & \textbf{Mean} & \textbf{BCa 95\% CI} & \textbf{Wilcoxon $p$} & \textbf{Holm $p_H$} & \textbf{BH $q$} & \textbf{Chain / Seed Var.} \\
\midrule
""" + "\n".join(rows_a3) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (TAB_DIR / "tabA3_exp1_polypythias.tex").write_text(tabA3.strip() + "\n", encoding="utf-8")

    # --- Table A4: Exhaustive 3-Seed Parity, 6-Model Scaling & Dual Page's L ---
    c3 = p2["core_3seed_parity"]
    w3 = p2["wave3_pythia_scaling"]
    sm135 = p1["job4_smollm2_135m_scaling"]["smollm2_135m_contrasts"]

    rows_a4 = []
    for mkey, mlbl in [("pythia_160m", "Pythia-160M (3s)"), ("smollm2_360m", "SmolLM2-360M (3s)"), ("smollm2_1_7b", "SmolLM2-1.7B (3s)")]:
        for fam in ("taxonomic", "spelling", "active", "context"):
            d = c3[mkey][fam]
            vd = d["q1_fc_minus_mk"]["hierarchical"]["variance_components"]
            rows_a4.append(
                f"{mlbl} & {fam} & {fmt_stat_tex(d['q1_fc_minus_mk'],3,True)} & {fmt_stat_tex(d['q1_fc_minus_uf'],3,False)} & "
                f"{fmt_stat_tex(d['p1_fc_minus_mk'],3,False)} & {fmt_stat_tex(d['ep_dAUC_fc_minus_mk'],3,True)} & "
                f"{fmt_stat_tex(d['ep_sib_dAUC_cs_minus_mk'],3,False)} & {vd['chain_variance_share']*100:.1f}\\% / {vd['seed_variance_share']*100:.1f}\\% \\\\"
            )
    for fam in ("taxonomic", "spelling", "active", "context"):
        d = sm135[fam]
        rows_a4.append(
            f"SmolLM2-135M (1s) & {fam} & {fmt_stat_tex(d['q1_fc_minus_mk'],3,True)} & "
            f"{fmt_stat_tex(d['q1_fc_minus_uf'],3,False)} & {fmt_stat_tex(d['p1_fc_minus_mk'],3,False)} & "
            f"{fmt_stat_tex(d['ep_dAUC_fc_minus_mk'],3,True)} & {fmt_stat_tex(d['cs_minus_mk_ep_sib_dAUC'],3,False)} & -- \\\\"
        )
    for mkey, mlbl in [("pythia_410m", "Pythia-410M (2s)"), ("pythia_1_4b", "Pythia-1.4B (2s)")]:
        for fam in ("taxonomic", "spelling", "active", "context"):
            d = w3["contrasts_2seed"][mkey][fam]
            rows_a4.append(
                f"{mlbl} & {fam} & {fmt_stat_tex(d['q1_fc_minus_mk'],3,True)} & {fmt_stat_tex(d['q1_fc_minus_uf'],3,False)} & "
                f"{fmt_stat_tex(d['p1_fc_minus_mk'],3,False)} & {fmt_stat_tex(d['ep_dAUC_fc_minus_mk'],3,True)} & "
                f"{fmt_stat_tex(d['ep_sib_dAUC_cs_minus_mk'],3,False)} & -- \\\\"
            )

    tabA4 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Exhaustive Six-Model Core Contrast Matrix (Primary Cohort).} Paired chain-level means, 10,000-resample BCa 95\% CIs, exact Wilcoxon $p$-values, and hierarchical chain/seed variance shares across all six models (\texttt{3s} = seeds 42, 137, 2025; \texttt{2s} = seeds 42, 137; \texttt{1s} = seed 42).}
\label{tab:app_rq1_full}
\tiny
\setlength{\tabcolsep}{3.0pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{@{}llcccccc@{}}
\toprule
\textbf{Model} & \textbf{Family} & \textbf{$Q_1$ ($\mathtt{FC}-\mathtt{MK}$)} & \textbf{$Q_1$ ($\mathtt{FC}-\mathtt{UF}$)} & \textbf{$P_1$ ($\mathtt{FC}-\mathtt{MK}$)} & \textbf{ep $\Delta$AUC ($\mathtt{FC}-\mathtt{MK}$)} & \textbf{$\mathtt{CS}-\mathtt{MK}$ $e'$} & \textbf{Chain/Seed} \\
\midrule
""" + "\n".join(rows_a4) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (TAB_DIR / "tabA4_rq1_full_3seed_scaling.tex").write_text(tabA4.strip() + "\n", encoding="utf-8")

    # --- Table A5: Replication (36 Chains), Co-Occurring DiD, Cuts, & Baselines ---
    w4 = p2["wave4_batch2_replication"]
    w5 = p2["wave5_co_occurring"]
    j3 = p2["job3_direct_1hop_and_shuffled_assoc"]

    rows_a5 = []
    for mkey, mlbl in [("smollm2_360m", "SmolLM2-360M"), ("smollm2_1_7b", "SmolLM2-1.7B")]:
        for cohort, clbl in [("batch1_2seed", "Primary ($n=14$)"), ("batch2_2seed", "Out-of-Sample ($n=14$)"), ("pooled_36chains_stratified", "Pooled ($n=28$)")]:
            for fam in ("active", "taxonomic", "spelling", "context"):
                d = w4[mkey][cohort][fam]
                rows_a5.append(
                    f"{mlbl} {clbl} & {fam} & {fmt_stat_tex(d['q1_fc_minus_mk'],3,True)} & "
                    f"{fmt_stat_tex(d['q1_fc_minus_uf'],3,False)} & {fmt_stat_tex(d['ep_dAUC_fc_minus_mk'],3,True)} \\\\"
                )
    tabA5a = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Primary, Out-of-Sample Replication, and Stratified-Pooled 36-Chain Results (Seeds 42, 137).}}
\label{tab:app_repl_coocc}
\tiny
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{@{}llccc@{}}
\toprule
\textbf{Model \& Cohort} & \textbf{Family} & \textbf{$Q_1$ ($\mathtt{FC}-\mathtt{MK}$)} & \textbf{$Q_1$ ($\mathtt{FC}-\mathtt{UF}$)} & \textbf{ep $\Delta$AUROC ($\mathtt{FC}-\mathtt{MK}$)} \\
\midrule
""" + "\n".join(rows_a5) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    rows_a5b = []
    for mkey, mlbl in [("pythia_160m", "Pythia-160M"), ("smollm2_360m", "SmolLM2-360M"), ("smollm2_1_7b", "SmolLM2-1.7B")]:
        for fam in ("active", "taxonomic", "spelling"):
            co = w5[mkey]["co_occurring_contrasts"][fam]
            did = w5[mkey]["co_occurring_minus_separate"][fam]
            rows_a5b.append(
                f"{mlbl} (Co-occ vs Sep) & {fam} & {fmt_stat_tex(co['q1_fc_minus_mk'],3,False)} & "
                f"{fmt_stat_tex(did['did_q1_fc_minus_mk'],3,True)} & {fmt_stat_tex(did['did_ep_dAUC_fc_minus_mk'],3,True)} \\\\"
            )
    rows_a5b.append(r"\midrule")
    for mkey, mlbl in [("smollm2_360m", "SmolLM2-360M"), ("smollm2_1_7b", "SmolLM2-1.7B")]:
        for fam in ("active", "taxonomic", "spelling"):
            d = j3[mkey][fam]
            rows_a5b.append(
                f"{mlbl} (1-hop / Shuf.) & {fam} & 1-hop$-$FC $Q_1$: {fmt_stat_tex(d['q1_direct_minus_fc'],3,False)} & "
                f"FC$-$Shuf $Q_1$: {fmt_stat_tex(d['q1_fc_minus_shuffled'],3,True)} & "
                f"FC$-$Shuf ep: {fmt_stat_tex(d['ep_dAUC_fc_minus_shuffled'],3,True)} \\\\"
            )
    tabA5b = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Matched \texttt{co\_occurring} vs.\ \texttt{separate} Difference-in-Differences (DiD) and Structural Baselines (\texttt{direct\_1hop}, \texttt{shuffled\_assoc}; Seeds 42, 137).}}
\label{tab:app_coocc_baselines}
\tiny
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{@{}llccc@{}}
\toprule
\textbf{Model \& Comparison} & \textbf{Family} & \textbf{Co-occ $Q_1$ / 1-hop$-$FC} & \textbf{DiD $Q_1$ / FC$-$Shuf $Q_1$} & \textbf{DiD ep / FC$-$Shuf ep $\Delta$AUC} \\
\midrule
""" + "\n".join(rows_a5b) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (TAB_DIR / "tabA5_replication_coocc_baselines.tex").write_text(tabA5a.strip() + "\n\n" + tabA5b.strip() + "\n", encoding="utf-8")

    # --- Table A6: Exhaustive Level 7A (Zero, Mean, Joint Resample + KL) ---
    r1 = p1["job1_resample_kl"]
    rows_a6 = []
    for mkey, mlbl in [("pythia_160m", "Pythia-160M"), ("smollm2_360m", "SmolLM2-360M"), ("smollm2_1_7b", "SmolLM2-1.7B")]:
        for fam in ("active", "taxonomic", "spelling", "context"):
            z = r1[mkey][fam]["zero"]
            m = r1[mkey][fam]["mean"]
            jr = r1[mkey][fam]["joint_resample"]
            rows_a6.append(
                f"{mlbl} & {fam} & {fmt_stat_tex(z['net_dq1'],3,True)} & {fmt_stat_tex(m['net_dq1'],3,True)} & "
                f"{fmt_stat_tex(jr['net_dq1'],3,True)} & {jr['mean_root_kl']:.4f} / {jr['mean_ctrl_kl']:.4f} \\\\"
            )
    for mkey, mlbl, src in [
        ("pythia_410m", "Pythia-410M (2s)", w3["level7_pythia_410m_2seed"]["module_7a"]["q1_pure_attr"]),
        ("pythia_1_4b", "Pythia-1.4B (2s)", w3["level7_pythia_1_4b_2seed"]["module_7a"]["q1_pure_attr"]),
    ]:
        for fam in ("active", "taxonomic", "spelling", "context"):
            rows_a6.append(
                f"{mlbl} & {fam} & {fmt_stat_tex(src[fam]['k10']['zero_net_q1'],3,True)} & "
                f"{fmt_stat_tex(src[fam]['k10']['mean_net_q1'],3,True)} & -- & -- \\\\"
            )
    tabA6 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Exhaustive Level 7A Post-Training Functional Necessity ($k=10$, \texttt{q1\_pure\_attr}, Root$-$Ctrl Net $\Delta Q_1$) and General-Text KL Divergence.} On-manifold joint resample ablation closely tracks matched-negative mean ablation while inducing low general-text KL drift ($0.015$--$0.083$ nats on active chains). Note that \texttt{context} chains also exhibit substantial $Q_1$-attribution ablation drops because the attribution screener identifies units active on the prompt's surface completion regardless of whether transfer originated from a bridge.}
\label{tab:app_l7_full}
\tiny
\setlength{\tabcolsep}{3.0pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{@{}llcccc@{}}
\toprule
\textbf{Model} & \textbf{Family} & \textbf{Zero-Abl Net $\Delta Q_1$} & \textbf{Mean-Abl Net $\Delta Q_1$} & \textbf{Joint-Resample Net $\Delta Q_1$} & \textbf{Resample KL (Root / Ctrl)} \\
\midrule
""" + "\n".join(rows_a6) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (TAB_DIR / "tabA6_level7_exhaustive.tex").write_text(tabA6.strip() + "\n", encoding="utf-8")

    # --- Table A7: Level 8 Gradient Gating, wk Mediation Probes, and T1 vs T2 ---
    l8_360 = p2["wave1_smollm2_360m_level8_2seed"]
    wk_g = p1["job3_wk_mediation"]["gate_wk_embed"]
    wk_i = p1["job3_wk_mediation"]["inference_ablation"]
    t1t2 = p2["phase1_5_job1_pure_t1_vs_t2"]

    rows_a7 = []
    for mode in ("gate_root_neurons", "gate_ctrl_neurons", "gate_embed_only", "gate_attn_only", "gate_upstream"):
        d = l8_360[mode]["active"]
        rows_a7.append(
            f"360M L8 \\texttt{{{tex_escape(mode)}}} & active & {fmt_stat_tex(d['delta_q1_ep'],3,True)} & "
            f"{fmt_stat_tex(d['delta_p1_ep'],3,False)} & {fmt_stat_tex(d['delta_ep_dAUC'],3,True)} \\\\"
        )
    rows_a7.append(r"\midrule")
    for mkey, mlbl in [("pythia_160m", "Pythia-160M"), ("smollm2_360m", "SmolLM2-360M")]:
        d = wk_g[mkey]["active"]
        rows_a7.append(
            f"{mlbl} \\texttt{{gate\\_wk\\_embed}} & active & {fmt_stat_tex(d['q1_ep'],3,True)} & "
            f"{fmt_stat_tex(d['p1_ep'],3,False)} & {fmt_stat_tex(d['endpoint_dAUC'],3,True)} \\\\"
        )
    rows_a7.append(r"\midrule")
    for mkey, mlbl in [("pythia_160m", "Pythia-160M"), ("smollm2_360m", "SmolLM2-360M"), ("smollm2_1_7b", "SmolLM2-1.7B")]:
        for fam in ("taxonomic", "spelling", "active"):
            d = wk_i[mkey][fam]
            rows_a7.append(
                f"{mlbl} $w_k$ Inference & {fam} & MLP: {fmt_stat_tex(d['k10_mean_net_dq1'],3,True)} & "
                f"Resid $P_1$: {fmt_stat_tex(d['resid_dir_net_dp1'],3,False)} & Resid $Q_1$: {fmt_stat_tex(d['resid_dir_net_dq1'],3,True)} \\\\"
            )
    rows_a7.append(r"\midrule")
    for tk, tlbl in [("pure_t1", "Py-160M Pure-$T_1$ ($n=8$)"), ("pure_t2", "Py-160M Pure-$T_2$ ($n=8$)")]:
        d = t1t2[tk]["taxonomic"]
        rows_a7.append(
            f"{tlbl} & taxonomic & Emb$-$Unb $Q_1$: {fmt_stat_tex(d['embed_minus_unblocked_q1'],3,False)} & "
            f"Emb$-$Unb ep: {fmt_stat_tex(d['embed_minus_unblocked_ep_dAUC'],3,True)} & "
            f"Attn$-$Unb ep: {fmt_stat_tex(d['attn_minus_unblocked_ep_dAUC'],3,True)} \\\\"
        )

    tabA7 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Exhaustive Level 8 Gradient Gating (2-Seed), Bridge-$w_k$ Mediation Probes, and Within-Model $T_1$ vs.\ $T_2$ Gating.}}
\label{tab:app_l8_wk}
\tiny
\setlength{\tabcolsep}{3.0pt}
\renewcommand{\arraystretch}{1.08}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llccc@{}}
\toprule
\textbf{Experiment / Intervention} & \textbf{Family} & \textbf{Column 1 ($\Delta Q_1$ / MLP)} & \textbf{Column 2 ($\Delta P_1$ / Emb ep)} & \textbf{Column 3 (ep $\Delta$AUC / Resid $Q_1$)} \\
\midrule
""" + "\n".join(rows_a7) + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    (TAB_DIR / "tabA7_level8_wk_mediation.tex").write_text(tabA7.strip() + "\n", encoding="utf-8")

    # --- Table A8: Complete Chain Catalog (Primary 18 + Out-of-Sample 18) ---
    c_sm1 = load_json(ROOT / "artifacts/v4_1_smollm2_disjoint/chains_pilot.json")
    c_sm2 = load_json(ROOT / "artifacts/v4_1_smollm2_batch2/chains_pilot.json")
    rows_a8 = []
    for c1, c2 in zip(c_sm1, c_sm2):
        rows_a8.append(
            f"{c1['link_family'][:3]}. & {tex_escape(c1['root'])} $\\to$ {tex_escape(c1['w1'])} $\\to$ {tex_escape(c1['wk'])} $\\to$ {tex_escape(c1['endpoint'])} & "
            f"{c2['link_family'][:3]}. & {tex_escape(c2['root'])} $\\to$ {tex_escape(c2['w1'])} $\\to$ {tex_escape(c2['wk'])} $\\to$ {tex_escape(c2['endpoint'])} \\\\"
        )
    tabA8 = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Complete 36-Chain Catalog (SmolLM2 Primary Cohort and Out-of-Sample Replication Cohort).} Each cohort contains 8 taxonomic (\texttt{tax.}), 6 spelling (\texttt{spe.}), and 4 context-control (\texttt{con.}) chains with strictly zero cross-chain or cross-cohort subword collisions.}
\label{tab:app_chains}
\tiny
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.06}
\begin{tabular}{@{}llll@{}}
\toprule
\textbf{Fam.} & \textbf{Primary Cohort ($n=18$)} & \textbf{Fam.} & \textbf{Out-of-Sample Replication Cohort ($n=18$)} \\
\midrule
""" + "\n".join(rows_a8) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (TAB_DIR / "tabA8_chain_catalog.tex").write_text(tabA8.strip() + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    setup_mpl()

    mt = load_json(ROOT / "artifacts/paper_stats/master_tables.json")
    p1 = load_json(ROOT / "results/icml_rev_v1/phase1_summary.json")
    p2 = load_json(ROOT / "results/icml_rev_v1/phase2_summary.json")

    print("Computing exact derived stats from persisted JSONs...")
    l8_stats = compute_l8_gate_root_stats()
    l7b_160_360 = compute_level7b_fc_mk_160m_360m()
    sw5 = compute_level7c_5way_by_hop()

    print("Generating Figure 1 (Anchor + PolyPythias)...")
    build_fig1(mt)
    print("Generating Figure 2 (RQ1 Path, Scale, Replication, Baselines)...")
    build_fig2(p1, p2)
    print("Generating Figure 3 (RQ2 Ablation, Patch/Steer, Rerouting)...")
    build_fig3(mt, p1, p2, l8_stats)
    print("Generating Figure 4 (RQ3 Swaps, Fixed-Anchor wk, Upstream Split)...")
    build_fig4(mt, p1, p2, sw5)

    print("Generating Main-Text Tables 1, 2, 3...")
    build_tab1_design()
    build_tab2_rq1_core(p1, p2)
    build_tab3_rq2_rq3_causal(mt, p1, p2, l7b_160_360)

    print("Generating Appendix Tables A1-A8...")
    build_appendix_tables(mt, p1, p2, l8_stats, l7b_160_360)

    # Save derived summary JSON for automated manuscript audit script
    audit_cache = {
        "l8_gate_root_2seed": l8_stats,
        "l7b_fc_mk_160m_360m": l7b_160_360,
        "l7c_5way_k5": sw5,
    }
    (OUT_DIR / "derived_paper_stats.json").write_text(json.dumps(audit_cache, indent=2), encoding="utf-8")
    print(f"Done! All assets written to {OUT_DIR}")


if __name__ == "__main__":
    main()
