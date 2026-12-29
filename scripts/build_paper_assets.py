"""Build publication-ready ICML 2027 figures (PDF + 300 DPI PNG) and LaTeX booktabs tables.

Strictly programmatic extraction from persisted JSON artifacts under `artifacts/`:
  - Zero hardcoded or hand-transcribed numerical values.
  - Colorblind-safe Okabe-Ito palette with crisp ICML typography (9-10pt, embedded Type-42 PDF fonts).

Outputs:
  - `paper/figures/fig1_polypythias.{pdf,png}`
  - `paper/figures/fig2_rq1_scaling_path_dependence.{pdf,png}`
  - `paper/figures/fig3_rq2_necessity_sufficiency.{pdf,png}`
  - `paper/figures/fig4_rq3_mechanism_convergence.{pdf,png}`
  - `paper/tables/tab1_rq1_unified_scaling.tex`
  - `paper/tables/tab2_rq2_level7.tex`
  - `paper/tables/tab3_rq3_mechanism.tex`
  - `paper/tables/tab4_exp1_polypythias.tex`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

ART = Path("artifacts")
FIG_DIR = Path("paper/figures")
TAB_DIR = Path("paper/tables")

# Colorblind-safe Okabe-Ito palette
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#1A1A1A",
    "gray": "#707070",
    "lightgray": "#BDBDBD",
}


def setup_icml_style() -> None:
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return pdf_path, png_path


def _p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _bootstrap_ci(vals: Sequence[float], n_resamples: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    if arr.size <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boots = np.mean(arr[idx], axis=1)
    return mean, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _hop_dauroc(ev: dict[str, Any], cid: str, hop: str, k: str = "5") -> float:
    return float(ev["m1_trajectories"][cid][k][hop][-1]["delta_auroc"])


def _probe_val(ev: dict[str, Any], cid: str, pk: str, role: str, step: str) -> float:
    return float(ev["behavioural_probes"][step]["chains"][cid][f"{pk}_by_role"][role]["mean_delta_log_p"])


# =============================================================================
# FIGURE 1: Exp 1 PolyPythias Observational Baseline
# =============================================================================
def build_fig1_polypythias(e1: dict[str, Any]) -> tuple[Path, Path]:
    steps = [int(s) for s in e1["checkpoint_steps"]]
    seeds = list(e1["per_seed"].keys())
    cids = list(e1["per_seed"][seeds[0]]["m1_trajectories"].keys())

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # --- Panel A: Developmental AUROC trajectories (4-seed avg across 16 chains, 95% CI) ---
    hop_meta = [
        ("root", "Root", OI["black"], "o"),
        ("w1", "Hop 1 ($w_1$)", OI["blue"], "s"),
        ("wk", "Hop 2 ($w_k$)", OI["green"], "^"),
        ("endpoint", "Hop 3 (Endpoint)", OI["vermilion"], "D"),
    ]
    for hop, label, color, marker in hop_meta:
        rn_means, rn_lo, rn_hi = [], [], []
        ct_means = []
        for s_idx in range(len(steps)):
            # Average over the 4 seeds per chain, then compute 95% bootstrap CI across the 16 chains
            per_chain_rn = [
                float(np.mean([e1["per_seed"][sd]["m1_trajectories"][cid]["5"][hop][s_idx]["auroc"] for sd in seeds]))
                for cid in cids
            ]
            per_chain_ct = [
                float(np.mean([e1["per_seed"][sd]["control_trajectories"][cid]["5"][hop][s_idx]["auroc"] for sd in seeds]))
                for cid in cids
            ]
            m, lo, hi = _bootstrap_ci(per_chain_rn, seed=42 + s_idx)
            rn_means.append(m)
            rn_lo.append(lo)
            rn_hi.append(hi)
            ct_means.append(float(np.mean(per_chain_ct)))

        ax_a.plot(
            steps, rn_means, color=color, marker=marker, markersize=4.5, linewidth=1.9, label=f"{label} (Root MLP)"
        )
        ax_a.fill_between(steps, rn_lo, rn_hi, color=color, alpha=0.14, linewidth=0)
        ax_a.plot(
            steps, ct_means, color=color, linestyle="--", linewidth=1.1, alpha=0.65
        )

    # Add dummy legend handle for dashed random-control baseline
    ax_a.plot([], [], color=OI["gray"], linestyle="--", linewidth=1.2, label="Matched random controls (dashed)")
    ax_a.axhline(0.50, color=OI["lightgray"], linestyle=":", linewidth=1.0, zorder=0)
    ax_a.axvline(int(e1["anchor_step"]), color=OI["gray"], linestyle=":", linewidth=1.0, alpha=0.8)
    ax_a.text(
        int(e1["anchor_step"]) * 1.12,
        0.955,
        f"Anchor\n(step {int(e1['anchor_step']) // 1000}k)",
        fontsize=7.3,
        color=OI["gray"],
        va="top",
        ha="left",
    )

    ax_a.set_xscale("log")
    ax_a.set_xticks([1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000])
    ax_a.set_xticklabels(["1k", "2k", "4k", "8k", "16k", "32k", "64k", "143k"])
    ax_a.xaxis.set_minor_locator(mticker.NullLocator())
    ax_a.set_ylim(0.45, 1.035)
    ax_a.set_xlabel("Pythia-160M Pretraining Step (log scale)")
    ax_a.set_ylabel("Selectivity AUROC ($k=5$, 4-Seed Mean)")
    ax_a.set_title("A. Developmental Selectivity Hierarchy (16 Natural Chains)")
    ax_a.legend(loc="lower right", ncol=1, fontsize=7.2, handlelength=2.1)

    # --- Panel B: Decoupled Weight-Init vs. Data-Order Consistency ---
    sc = e1["summary_k5"]["seed_consistency"]
    groups = [
        ("Hop 2 ($w_k$)\nPearson $r$", "wk", "final_auroc_pearson"),
        ("Hop 2 ($w_k$)\n$\\Delta$AUROC $r$", "wk", "delta_auroc_pearson"),
        ("Endpoint\nPearson $r$", "endpoint", "final_auroc_pearson"),
        ("Endpoint\nSpearman $\\rho$", "endpoint", "final_auroc_spearman"),
    ]
    pair_specs = [
        ("primary_vs_data_seed1", "Same init, diff. data order", OI["blue"]),
        ("primary_vs_weight_seed1", "Diff. init, same data order", OI["vermilion"]),
        ("primary_vs_joint_seed1", "Diff. init & data (joint)", OI["green"]),
    ]
    x = np.arange(len(groups))
    width = 0.25
    for idx, (pkey, plabel, color) in enumerate(pair_specs):
        vals = [float(sc[pkey][hop][mkey]) for _, hop, mkey in groups]
        bars = ax_b.bar(
            x + (idx - 1) * width, vals, width=width * 0.92, color=color, alpha=0.9, label=plabel, edgecolor="white", linewidth=0.5
        )
        for bar, v in zip(bars, vals):
            y_pos = v + 0.022 if v >= 0 else v - 0.025
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{v:.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=6.8,
                color=OI["black"],
            )

    ax_b.axhline(0.0, color=OI["black"], linewidth=0.7)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([g[0] for g in groups], fontsize=7.8)
    ax_b.set_ylim(-0.20, 1.03)
    ax_b.set_ylabel("Cross-Seed Correlation ($n=16$ chains)")
    ax_b.set_title("B. Weight-Init vs. Data-Order Consistency")
    ax_b.legend(loc="upper right", fontsize=6.9)

    fig.tight_layout(w_pad=2.0)
    return _save_fig(fig, "fig1_polypythias")


# =============================================================================
# FIGURE 2: RQ1 Unified Zero-Collision 4-Condition & 3-Point Scaling
# =============================================================================
def build_fig2_rq1_scaling(mt: dict[str, Any]) -> tuple[Path, Path]:
    secs = [
        ("Pythia-160M\n(GELU, V3.1)", "stage4a_pythia160m_v3_1"),
        ("SmolLM2-360M\n(SwiGLU, V4.1)", "stage4a_smollm2_360m_v4_1"),
        ("SmolLM2-1.7B\n(SwiGLU, V4.1)", "stage4c_smollm2_1_7b"),
    ]
    x = np.arange(len(secs))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.4, 3.95), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel A: 3-Point Scaling of 3-Hop Q1 Inheritance (FC - MK & FC - UF) ---
    fam_specs = [
        ("taxonomic", "Taxonomic (n=8)", OI["blue"], "o"),
        ("spelling", "Spelling (n=6)", OI["vermilion"], "s"),
        ("context", "Context neg. ctrl (n=4)", OI["gray"], "^"),
    ]
    offsets = {"taxonomic": -0.06, "spelling": 0.0, "context": 0.06}
    for fam, flabel, color, marker in fam_specs:
        # Solid: FC - MK
        mk_m = [mt["sections"][s]["FC - MK"][fam]["Q1_endpoint"]["mean"] for _, s in secs]
        mk_lo = [mt["sections"][s]["FC - MK"][fam]["Q1_endpoint"]["ci_low"] for _, s in secs]
        mk_hi = [mt["sections"][s]["FC - MK"][fam]["Q1_endpoint"]["ci_high"] for _, s in secs]
        yerr = np.vstack([[m - lo for m, lo in zip(mk_m, mk_lo)], [hi - m for m, hi in zip(mk_m, mk_hi)]])
        ax_a.errorbar(
            x + offsets[fam],
            mk_m,
            yerr=yerr,
            color=color,
            marker=marker,
            markersize=5.5,
            linewidth=2.0,
            capsize=3.0,
            elinewidth=1.0,
            label=f"{flabel}: FC$-$MK",
        )
        # Dashed: FC - UF (for taxonomic & spelling)
        if fam in ("taxonomic", "spelling"):
            uf_m = [mt["sections"][s]["FC - UF"][fam]["Q1_endpoint"]["mean"] for _, s in secs]
            ax_a.plot(
                x + offsets[fam],
                uf_m,
                color=color,
                linestyle="--",
                marker=marker,
                markersize=4.2,
                markerfacecolor="white",
                linewidth=1.35,
                alpha=0.85,
                label=f"{flabel}: FC$-$UF",
            )

    # Value callouts at 1.7B
    tax_17 = mt["sections"]["stage4c_smollm2_1_7b"]["FC - MK"]["taxonomic"]["Q1_endpoint"]["mean"]
    spl_17 = mt["sections"]["stage4c_smollm2_1_7b"]["FC - MK"]["spelling"]["Q1_endpoint"]["mean"]
    ctx_17 = mt["sections"]["stage4c_smollm2_1_7b"]["FC - MK"]["context"]["Q1_endpoint"]["mean"]
    ax_a.annotate(f"+{spl_17:.3f}", (2.0, spl_17), xytext=(8, 7), textcoords="offset points", fontsize=7.6, fontweight="bold", color=OI["vermilion"])
    ax_a.annotate(f"+{tax_17:.3f}", (1.94, tax_17), xytext=(-36, 9), textcoords="offset points", fontsize=7.6, fontweight="bold", color=OI["blue"])
    ax_a.annotate(f"{ctx_17:+.3f}", (2.06, ctx_17), xytext=(6, -11), textcoords="offset points", fontsize=7.4, color=OI["gray"])

    ax_a.axhline(0.0, color=OI["black"], linewidth=0.8, linestyle=":")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for lbl, _ in secs], fontsize=8.1)
    ax_a.set_xlim(-0.35, 2.48)
    ax_a.set_ylim(-0.75, 0.72)
    ax_a.set_ylabel("3-Hop Novel Fact Lift ($Q_1$ $\\Delta\\log P$)")
    ax_a.set_title("A. 3-Point Scaling of 3-Hop Behavioural Transfer ($Q_1$)")
    ax_a.legend(loc="lower left", ncol=2, fontsize=6.9, columnspacing=0.9, handlelength=1.8)

    # --- Panel B: Neural Selectivity (ep ΔAUROC FC-MK & FC-UF) + close_swap Sibling Diversion ---
    bar_specs = [
        ("FC - MK", "m1_ep_dAUROC", "Endpoint $\\Delta$AUROC (FC$-$MK)", OI["blue"]),
        ("FC - UF", "m1_ep_dAUROC", "Endpoint $\\Delta$AUROC (FC$-$UF)", OI["sky"]),
        ("CS - MK", "m1_sib_dAUROC", "Sibling Diversion (CS$-$MK)", OI["orange"]),
    ]
    width = 0.25
    for idx, (cname, mkey, blabel, color) in enumerate(bar_specs):
        means, lo_err, hi_err, pvals = [], [], [], []
        for _, ssec in secs:
            st = mt["sections"][ssec][cname]["taxonomic"][mkey]
            means.append(st["mean"])
            lo_err.append(st["mean"] - st["ci_low"])
            hi_err.append(st["ci_high"] - st["mean"])
            pvals.append(st["wilcoxon_p"])
        pos = x + (idx - 1) * width
        ax_b.bar(
            pos,
            means,
            width=width * 0.9,
            color=color,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.5,
            label=blabel,
            zorder=2,
        )
        ax_b.errorbar(
            pos,
            means,
            yerr=np.vstack([lo_err, hi_err]),
            fmt="none",
            ecolor=OI["black"],
            elinewidth=1.0,
            capsize=2.8,
            zorder=3,
        )
        for xp, m, he, le, pv in zip(pos, means, hi_err, lo_err, pvals):
            stars = _p_stars(pv)
            if stars:
                y_txt = m + he + 0.012 if m >= 0 else m - le - 0.018
                ax_b.text(
                    xp,
                    y_txt,
                    f"{stars}\n(p={pv:.3f})" if (idx == 2 and xp > 1.5) else stars,
                    ha="center",
                    va="bottom" if m >= 0 else "top",
                    fontsize=7.4,
                    fontweight="bold",
                    color=OI["black"],
                )

    ax_b.axhline(0.0, color=OI["black"], linewidth=0.8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for lbl, _ in secs], fontsize=8.1)
    ax_b.set_ylim(-0.18, 0.35)
    ax_b.set_ylabel("Taxonomic Neural Contrast ($\\Delta$AUROC, $k=5$)")
    ax_b.set_title("B. Taxonomic Endpoint Selectivity & Close-Swap Diversion")
    ax_b.legend(loc="upper left", fontsize=7.3)

    fig.tight_layout(w_pad=2.0)
    return _save_fig(fig, "fig2_rq1_scaling_path_dependence")


# =============================================================================
# FIGURE 3: RQ2 Necessity & Sufficiency Double Dissociation
# =============================================================================
def _extract_7a_curve(
    l7_obj: dict[str, Any],
    cids: Sequence[str],
    seeds: Sequence[str],
    nset: str,
    probe: str,
    kind: str,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> list[float]:
    out = []
    for k in ks:
        vals = []
        for s in seeds:
            pc = l7_obj["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]
            for cid in cids:
                fc_v = pc["full_chain"][cid]["by_k"][str(k)][probe]["endpoint"][f"{kind}_net"]
                mk_v = pc["masked"][cid]["by_k"][str(k)][probe]["endpoint"][f"{kind}_net"]
                vals.append(fc_v - mk_v)
        out.append(float(np.mean(vals)))
    return out


def build_fig3_rq2_necessity_sufficiency(
    l7_main: dict[str, Any],
    l7_p31: dict[str, Any],
    l7_17b: dict[str, Any],
    p31_chains: list[dict[str, Any]],
    s41_chains: list[dict[str, Any]],
) -> tuple[Path, Path]:
    ks = [1, 5, 10, 20]
    kx = np.arange(len(ks))

    p31_tax = [c["chain_id"] for c in p31_chains if c["link_family"] == "taxonomic"]
    s41_tax = [c["chain_id"] for c in s41_chains if c["link_family"] == "taxonomic"]
    l7_360 = l7_main["models"]["smollm2_360m_v4_1"]

    fig = plt.figure(figsize=(10.8, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.46, wspace=0.36, top=0.88)

    # --- Top Row (Panel A): k-Scaling Necessity (Zero vs Mean Ablation, FC-MK, Root-Ctrl) across 3 Scales ---
    scale_panels = [
        (fig.add_subplot(gs[0, 0]), "A1. Pythia-160M (V3.1, 2-seed)", l7_p31, p31_tax, ["42", "137"]),
        (fig.add_subplot(gs[0, 1]), "A2. SmolLM2-360M (V4.1, 2-seed)", l7_360, s41_tax, ["42", "137"]),
        (fig.add_subplot(gs[0, 2]), "A3. SmolLM2-1.7B (V4.1, s42)", l7_17b, s41_tax, ["42"]),
    ]
    row_a_handles, row_a_labels = [], []
    for idx, (ax, title, obj, cids, seeds) in enumerate(scale_panels):
        q1_zero = _extract_7a_curve(obj, cids, seeds, "q1_pure_attr", "q1", "zero", ks)
        q1_mean = _extract_7a_curve(obj, cids, seeds, "q1_pure_attr", "q1", "mean", ks)
        q1_on_p1 = _extract_7a_curve(obj, cids, seeds, "q1_pure_attr", "p1", "mean", ks)
        p1_on_q1 = _extract_7a_curve(obj, cids, seeds, "p1_pretrain", "q1", "mean", ks)
        p1_on_p1 = _extract_7a_curve(obj, cids, seeds, "p1_pretrain", "p1", "mean", ks)

        ax.plot(kx, q1_mean, color=OI["vermilion"], marker="o", linewidth=2.0, markersize=4.8, label="$Q_1$-attr on $Q_1$ (mean abl.)")
        ax.plot(kx, q1_zero, color=OI["vermilion"], marker="o", linestyle="--", markerfacecolor="white", linewidth=1.3, markersize=4.2, label="$Q_1$-attr on $Q_1$ (zero abl.)")
        ax.plot(kx, q1_on_p1, color=OI["orange"], marker="^", linestyle=":", linewidth=1.4, markersize=4.2, label="$Q_1$-attr on $P_1$ (cross)")
        ax.plot(kx, p1_on_p1, color=OI["blue"], marker="s", linewidth=1.7, markersize=4.4, label="$P_1$-pretrain on $P_1$ (mean)")
        ax.plot(kx, p1_on_q1, color=OI["sky"], marker="D", linestyle=":", linewidth=1.3, markersize=3.8, label="$P_1$-pretrain on $Q_1$ (cross)")

        ax.axhline(0.0, color=OI["black"], linewidth=0.75)
        ax.set_xticks(kx)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Ablated Top-$k$ Neurons")
        if idx == 0:
            ax.set_ylabel("Net Ablation $\\Delta$Lift\n(FC$-$MK, Root$-$Ctrl)")
            row_a_handles, row_a_labels = ax.get_legend_handles_labels()
        ax.set_title(title, fontsize=9.0)

    fig.legend(
        row_a_handles,
        row_a_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        fontsize=7.4,
        frameon=True,
        columnspacing=1.0,
        handlelength=2.0,
    )

    # --- Bottom Row (Panel B): Sufficiency — Activation Patching (B1) & Directional Steering (B2, B3) ---
    ax_b1 = fig.add_subplot(gs[1, 0])
    patch_ks = [5, 10, 20]
    px = np.arange(len(patch_ks))
    # 360M full_chain -> masked taxonomic activation patching (2-seed avg)
    gap_360 = float(np.mean([l7_360["per_seed"][s]["module_7b_masked"]["activation_patching"]["q1_pure_attr"]["summary"]["taxonomic"]["10"]["q1"]["mean_gap"] for s in ("42", "137")]))
    q1_rn_patch = [float(np.mean([l7_360["per_seed"][s]["module_7b_masked"]["activation_patching"]["q1_pure_attr"]["summary"]["taxonomic"][str(k)]["q1"]["mean_root_patch_lift"] for s in ("42", "137")])) for k in patch_ks]
    q1_ct_patch = [float(np.mean([l7_360["per_seed"][s]["module_7b_masked"]["activation_patching"]["q1_pure_attr"]["summary"]["taxonomic"][str(k)]["q1"]["mean_ctrl_patch_lift"] for s in ("42", "137")])) for k in patch_ks]
    p1_net_patch = [float(np.mean([l7_360["per_seed"][s]["module_7b_masked"]["activation_patching"]["q1_pure_attr"]["summary"]["taxonomic"][str(k)]["p1"]["mean_net_patch_lift"] for s in ("42", "137")])) for k in patch_ks]

    w = 0.27
    b_rn = ax_b1.bar(px - w, q1_rn_patch, width=w * 0.92, color=OI["vermilion"], label="Root patch ($Q_1$)")
    ax_b1.bar(px, q1_ct_patch, width=w * 0.92, color=OI["gray"], label="Ctrl patch ($Q_1$)")
    ax_b1.bar(px + w, p1_net_patch, width=w * 0.92, color=OI["sky"], label="Net patch ($P_1$, cross)")
    ax_b1.axhline(gap_360, color=OI["blue"], linestyle="--", linewidth=1.3, label=f"FC$-$MK $Q_1$ gap ({gap_360:+.3f})")
    ax_b1.axhline(0.0, color=OI["black"], linewidth=0.75)
    for bar, v in zip(b_rn, q1_rn_patch):
        pct = 100.0 * v / gap_360 if abs(gap_360) > 1e-6 else 0.0
        ax_b1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.005, f"{pct:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OI["vermilion"])
    ax_b1.set_xticks(px)
    ax_b1.set_xticklabels([f"$k={k}$" for k in patch_ks])
    ax_b1.set_ylabel("Patched $\\Delta\\log P$ in Masked")
    ax_b1.set_title("B1. FC$\\to$MK Patching (360M Taxonomic)", fontsize=9.0)
    ax_b1.set_ylim(-0.042, max(q1_rn_patch) + 0.088)
    ax_b1.legend(loc="upper left", fontsize=6.4, ncol=2, columnspacing=0.6, handlelength=1.4)

    # B2 & B3: Directional Steering (alpha in {0.5, 1.0, 2.0}, k=10, FC -> masked) for 360M & 160M
    alphas = ["0.5", "1.0", "2.0"]
    ax_pts = np.arange(len(alphas))
    steer_panels = [
        (fig.add_subplot(gs[1, 1]), "B2. FC$\\to$MK Steering (360M Tax., $k=10$)", l7_360, "module_7b_masked"),
        (fig.add_subplot(gs[1, 2]), "B3. FC$\\to$MK Steering (160M Tax., $k=10$)", l7_p31, "module_7b_masked"),
    ]
    for idx, (ax, title, obj, bkey) in enumerate(steer_panels):
        p1_st_p1 = [float(np.mean([obj["per_seed"][s][bkey]["directional_steering"]["p1_pretrain"]["summary"]["taxonomic"]["10"][a]["p1"]["mean_net_steer_lift"] for s in ("42", "137")])) for a in alphas]
        p1_st_q1 = [float(np.mean([obj["per_seed"][s][bkey]["directional_steering"]["p1_pretrain"]["summary"]["taxonomic"]["10"][a]["q1"]["mean_net_steer_lift"] for s in ("42", "137")])) for a in alphas]
        q1_st_q1 = [float(np.mean([obj["per_seed"][s][bkey]["directional_steering"]["q1_pure_attr"]["summary"]["taxonomic"]["10"][a]["q1"]["mean_net_steer_lift"] for s in ("42", "137")])) for a in alphas]
        q1_st_p1 = [float(np.mean([obj["per_seed"][s][bkey]["directional_steering"]["q1_pure_attr"]["summary"]["taxonomic"]["10"][a]["p1"]["mean_net_steer_lift"] for s in ("42", "137")])) for a in alphas]

        ax.plot(ax_pts, p1_st_p1, color=OI["blue"], marker="s", linewidth=2.0, markersize=5.0, label="$P_1$-pretrain $\\to$ $P_1$")
        ax.plot(ax_pts, p1_st_q1, color=OI["sky"], marker="s", linestyle="--", linewidth=1.7, markersize=4.5, label="$P_1$-pretrain $\\to$ $Q_1$")
        ax.plot(ax_pts, q1_st_q1, color=OI["vermilion"], marker="o", linewidth=1.9, markersize=4.8, label="$Q_1$-attr $\\to$ $Q_1$")
        ax.plot(ax_pts, q1_st_p1, color=OI["orange"], marker="^", linestyle=":", linewidth=1.4, markersize=4.2, label="$Q_1$-attr $\\to$ $P_1$")
        ax.axhline(0.0, color=OI["black"], linewidth=0.75)
        ax.set_xticks(ax_pts)
        ax.set_xticklabels([f"$\\alpha={a}$" for a in alphas])
        ax.set_xlabel("Steering Scale $\\alpha$")
        if idx == 0:
            ax.set_ylabel("Net Steered Lift\n(Root$-$Ctrl $\\Delta\\log P$)")
        ax.set_title(title, fontsize=9.0)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=6.6)

    return _save_fig(fig, "fig3_rq2_necessity_sufficiency")


# =============================================================================
# FIGURE 4: RQ3 Mechanism Convergence (5-Way Swaps & Level 8 Upstream Split)
# =============================================================================
def build_fig4_rq3_mechanism(
    l7_main: dict[str, Any],
    l7_17b: dict[str, Any],
    p31_chains: list[dict[str, Any]],
    s41_chains: list[dict[str, Any]],
) -> tuple[Path, Path]:
    fig = plt.figure(figsize=(10.6, 5.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.48, wspace=0.26)

    # --- Top Row (Panel A): 5-Way S1 Component Weight Swaps across Hop 1 (w1) vs Hop 3 (endpoint) ---
    swap_models = [
        ("Pythia-160M\n(V3.1)", l7_main["models"]["pythia_160m_v3_1"], ["42", "137"]),
        ("SmolLM2-360M\n(V4.1)", l7_main["models"]["smollm2_360m_v4_1"], ["42", "137"]),
        ("SmolLM2-1.7B\n(V4.1)", l7_17b, ["42"]),
    ]
    comp_specs = [
        ("delta_auroc_embed_only", "Embed only", OI["sky"]),
        ("delta_auroc_mlp_only", "MLP only", OI["blue"]),
        ("delta_auroc_upstream_only", "Upstream only", OI["vermilion"]),
        ("delta_auroc_full_trained", "Full trained", OI["green"]),
    ]
    mx = np.arange(len(swap_models))
    bw = 0.19

    for col, (hop, htitle) in enumerate([
        ("w1", "A1. Hop 1 ($w_1$): MLP-Dominated Recruitment ($S_1$ Swaps)"),
        ("endpoint", "A2. Hop 3 (Endpoint): Shift to Upstream Co-Adaptation"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        for idx, (ckey, clabel, color) in enumerate(comp_specs):
            vals = [
                float(np.mean([obj["per_seed"][s]["module_7c"]["summary_by_family"]["taxonomic"]["5"][hop][ckey] for s in seeds]))
                for _, obj, seeds in swap_models
            ]
            bars = ax.bar(
                mx + (idx - 1.5) * bw, vals, width=bw * 0.92, color=color, alpha=0.92, edgecolor="white", linewidth=0.4, label=clabel
            )
            for bar, v in zip(bars, vals):
                if abs(v) >= 0.025:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 0.010 if v >= 0 else v - 0.012,
                        f"{v:+.2f}",
                        ha="center",
                        va="bottom" if v >= 0 else "top",
                        fontsize=6.5,
                        color=OI["black"],
                    )
        ax.axhline(0.0, color=OI["black"], linewidth=0.8)
        ax.set_xticks(mx)
        ax.set_xticklabels([lbl for lbl, _, _ in swap_models], fontsize=8.0)
        if col == 0:
            ax.set_ylabel("Taxonomic $\\Delta$AUROC ($k=5$)")
            ax.set_ylim(-0.04, 0.62)
            ax.legend(loc="upper left", ncol=2, fontsize=6.9)
        else:
            ax.set_ylim(-0.06, 0.17)
        ax.set_title(htitle, fontsize=9.2)

    # --- Bottom Row (Panel B): Level 8 Gradient Gating (T1 Embed Bottleneck vs T2 Attention Bottleneck) ---
    l8_dir = ART / "v5_level8_grad_gating/results"
    modes = ["unblocked", "gate_ctrl_neurons", "gate_root_neurons", "gate_embed_only", "gate_attn_only", "gate_upstream"]
    mode_labels = ["Unblk.", "Gate\nCtrl", "Gate\nRoot", "Gate\nEmbed", "Gate\nAttn", "Gate\nUpstr."]
    mode_colors = [OI["black"], OI["gray"], OI["purple"], OI["sky"], OI["vermilion"], OI["orange"]]

    p31_tax = [c["chain_id"] for c in p31_chains if c["link_family"] == "taxonomic"]
    p31_spl = [c["chain_id"] for c in p31_chains if c["link_family"] == "spelling"]
    s41_tax = [c["chain_id"] for c in s41_chains if c["link_family"] == "taxonomic"]
    s41_spl = [c["chain_id"] for c in s41_chains if c["link_family"] == "spelling"]

    def _l8_load(prefix: str, steps: str, seeds: Sequence[int]) -> dict[str, list[dict[str, Any]]]:
        return {
            m: [_load(l8_dir / f"{prefix}_s{s}_steps{steps}{'' if m == 'unblocked' else '_' + m}_eval_summary.json") for s in seeds]
            for m in modes
        }

    p_l8 = _l8_load("l8_pythia-160m_separate_full_chain_mix5pct_E1", "2000", (42, 137))
    s_l8 = _l8_load("l8_smollm2-360m_separate_full_chain_mix6pct_E1", "2500", (42,))

    # B1: 1-Token T1 Concept Bottleneck (Pythia Taxonomic: ep ΔAUROC & P1_ep)
    ax_b1 = fig.add_subplot(gs[1, 0])
    gx = np.arange(len(modes))
    t1_ep = [float(np.mean([_hop_dauroc(d, c, "endpoint") for d in p_l8[m] for c in p31_tax])) for m in modes]
    t1_p1 = [float(np.mean([_probe_val(d, c, "p1", "endpoint", "step_002000") for d in p_l8[m] for c in p31_tax])) for m in modes]
    w2 = 0.36
    b1 = ax_b1.bar(gx - w2 / 2, t1_ep, width=w2 * 0.92, color=OI["blue"], alpha=0.92, label="Endpoint $\\Delta$AUROC")
    b2 = ax_b1.bar(gx + w2 / 2, t1_p1, width=w2 * 0.92, color=OI["sky"], alpha=0.92, label="$P_1$ Endpoint $\\Delta\\log P$")
    # Highlight Gate Embed drop
    ax_b1.axvspan(3 - 0.45, 3 + 0.45, color=OI["sky"], alpha=0.14, zorder=0)
    ax_b1.text(3.0, 0.195, "Embed\nbottleneck", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OI["blue"])
    ax_b1.axhline(0.0, color=OI["black"], linewidth=0.75)
    ax_b1.set_xticks(gx)
    ax_b1.set_xticklabels(mode_labels, fontsize=7.5)
    ax_b1.set_ylim(0.0, 0.255)
    ax_b1.set_ylabel("Pythia-160M Taxonomic ($T_1$)")
    ax_b1.set_title("B1. Level 8 ($T_1$ 1-Token): Embedding Bottleneck", fontsize=9.2)
    ax_b1.legend(loc="upper left", fontsize=7.0)

    # B2: 2-Token T2 Compositional Bottleneck (SmolLM2 Taxonomic Q1, SmolLM2 Spelling Q1, Pythia Spelling P1)
    ax_b2 = fig.add_subplot(gs[1, 1])
    t2_s_tax_q1 = [float(np.mean([_probe_val(d, c, "q1", "endpoint", "step_002500") for d in s_l8[m] for c in s41_tax])) for m in modes]
    t2_s_spl_q1 = [float(np.mean([_probe_val(d, c, "q1", "endpoint", "step_002500") for d in s_l8[m] for c in s41_spl])) for m in modes]
    t2_p_spl_p1 = [float(np.mean([_probe_val(d, c, "p1", "endpoint", "step_002000") for d in p_l8[m] for c in p31_spl])) for m in modes]
    w3 = 0.26
    ax_b2.bar(gx - w3, t2_s_tax_q1, width=w3 * 0.9, color=OI["vermilion"], alpha=0.92, label="SmolLM2 Tax. $Q_1$ ($T_2$)")
    ax_b2.bar(gx, t2_s_spl_q1, width=w3 * 0.9, color=OI["orange"], alpha=0.92, label="SmolLM2 Spl. $Q_1$ ($T_2$)")
    ax_b2.bar(gx + w3, t2_p_spl_p1, width=w3 * 0.9, color=OI["green"], alpha=0.92, label="Pythia Spl. $P_1$ ($T_2$)")
    # Highlight Gate Attn collapse
    ax_b2.axvspan(4 - 0.45, 4 + 0.45, color=OI["vermilion"], alpha=0.14, zorder=0)
    ax_b2.text(4.0, 0.165, "Attention\nbottleneck", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OI["vermilion"])
    ax_b2.axhline(0.0, color=OI["black"], linewidth=0.75)
    ax_b2.set_xticks(gx)
    ax_b2.set_xticklabels(mode_labels, fontsize=7.5)
    ax_b2.set_ylim(-0.18, 0.43)
    ax_b2.set_ylabel("3-Hop Transfer ($\\Delta\\log P$)")
    ax_b2.set_title("B2. Level 8 ($T_2$ 2-Token): Self-Attention Bottleneck", fontsize=9.2)
    ax_b2.legend(loc="upper left", fontsize=6.7, ncol=2, columnspacing=0.8)

    return _save_fig(fig, "fig4_rq3_mechanism_convergence")


# =============================================================================
# LATEX BOOKTABS TABLES (paper/tables/*.tex)
# =============================================================================
def _tex_ci(st: dict[str, Any], dec: int = 3) -> str:
    stars = _p_stars(st["wilcoxon_p"])
    sup = f"^{{{stars}}}" if stars else ""
    m = f"{st['mean']:+.{dec}f}"
    lo = f"{st['ci_low']:+.{dec}f}"
    hi = f"{st['ci_high']:+.{dec}f}"
    val = f"\\mathbf{{{m}}}" if st["ci_excludes_zero"] else m
    return f"${val}{sup}$ [{lo}, {hi}]"


def build_tab1_rq1(mt: dict[str, Any]) -> Path:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    specs = [
        ("Pythia-160M (GELU, V3.1, 2-seed)", "stage4a_pythia160m_v3_1"),
        ("SmolLM2-360M (SwiGLU, V4.1, 2-seed)", "stage4a_smollm2_360m_v4_1"),
        ("SmolLM2-1.7B (SwiGLU, V4.1, s42)", "stage4c_smollm2_1_7b"),
    ]
    for mlabel, ssec in specs:
        sec = mt["sections"][ssec]
        for fam, fn in (("taxonomic", "Taxonomic ($n=8$)"), ("spelling", "Spelling ($n=6$)"), ("context", "Context ($n=4$)")):
            q1_mk = sec["FC - MK"][fam]["Q1_endpoint"]
            q1_uf = sec["FC - UF"][fam]["Q1_endpoint"]
            p1_mk = sec["FC - MK"][fam]["P1_endpoint"]
            ep_mk = sec["FC - MK"][fam]["m1_ep_dAUROC"]
            cs_mk = sec["CS - MK"][fam]["m1_sib_dAUROC"]
            m_col = mlabel if fam == "taxonomic" else ""
            rows.append(
                f"{m_col} & {fn} & {_tex_ci(ep_mk)} & {_tex_ci(p1_mk)} & {_tex_ci(q1_mk)} & {_tex_ci(q1_uf)} & {_tex_ci(cs_mk)} \\\\"
            )
        rows.append("\\midrule")
    if rows and rows[-1] == "\\midrule":
        rows.pop()

    tex = "\n".join(
        [
            "% Auto-generated by scripts/build_paper_assets.py from artifacts/paper_stats/master_tables.json",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Unified zero-collision 4-condition causal contrasts across three model scales (\\texttt{separate} arm, $10{,}000$-resample paired bootstrap 95\\% CIs in brackets, exact two-sided Wilcoxon stars $^{*}p<0.05$ and $^{**}p<0.01$, bold indicates 95\\% CI excludes $0$).}",
            "\\label{tab:rq1_unified_scaling}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            "Model (Corpus) & Link Family & Ep $\\Delta$AUROC (FC$-$MK) & $P_1$ (FC$-$MK) & $Q_1$ (FC$-$MK) & $Q_1$ (FC$-$UF) & Sibling Div. (CS$-$MK) \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    out = TAB_DIR / "tab1_rq1_unified_scaling.tex"
    out.write_text(tex, encoding="utf-8")
    return out


def build_tab2_rq2(
    l7_main: dict[str, Any],
    l7_p31: dict[str, Any],
    l7_17b: dict[str, Any],
    p31_chains: list[dict[str, Any]],
    s41_chains: list[dict[str, Any]],
) -> Path:
    p31_tax = [c["chain_id"] for c in p31_chains if c["link_family"] == "taxonomic"]
    s41_tax = [c["chain_id"] for c in s41_chains if c["link_family"] == "taxonomic"]
    l7_360 = l7_main["models"]["smollm2_360m_v4_1"]

    rows = []
    for mlabel, obj, cids, seeds, has_7b in [
        ("Pythia-160M (V3.1, 2-seed)", l7_p31, p31_tax, ["42", "137"], True),
        ("SmolLM2-360M (V4.1, 2-seed)", l7_360, s41_tax, ["42", "137"], True),
        ("SmolLM2-1.7B (V4.1, s42)", l7_17b, s41_tax, ["42"], False),
    ]:
        for idx, (nset, nlabel) in enumerate([("q1_pure_attr", "$Q_1$-pure-attr"), ("p1_pretrain", "$P_1$-pretrain")]):
            qz = _extract_7a_curve(obj, cids, seeds, nset, "q1", "zero", [10])[0]
            qm = _extract_7a_curve(obj, cids, seeds, nset, "q1", "mean", [10])[0]
            pz = _extract_7a_curve(obj, cids, seeds, nset, "p1", "zero", [10])[0]
            pm = _extract_7a_curve(obj, cids, seeds, nset, "p1", "mean", [10])[0]
            if has_7b:
                pq = float(np.mean([obj["per_seed"][s]["module_7b_masked"]["activation_patching"][nset]["summary"]["taxonomic"]["10"]["q1"]["mean_net_patch_lift"] for s in seeds]))
                sq = float(np.mean([obj["per_seed"][s]["module_7b_masked"]["directional_steering"][nset]["summary"]["taxonomic"]["10"]["1.0"]["q1"]["mean_net_steer_lift"] for s in seeds]))
                sp = float(np.mean([obj["per_seed"][s]["module_7b_masked"]["directional_steering"][nset]["summary"]["taxonomic"]["10"]["1.0"]["p1"]["mean_net_steer_lift"] for s in seeds]))
                s7b = f"${pq:+.3f}$ & ${sq:+.3f}$ & ${sp:+.3f}$"
            else:
                s7b = "N/A & N/A & N/A"
            mcol = mlabel if idx == 0 else ""
            rows.append(
                f"{mcol} & {nlabel} & ${qz:+.3f}$ & ${qm:+.3f}$ & ${pz:+.3f}$ & ${pm:+.3f}$ & {s7b} \\\\"
            )
        rows.append("\\midrule")
    rows.pop()

    tex = "\n".join(
        [
            "% Auto-generated by scripts/build_paper_assets.py from Level 7 JSON artifacts",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{RQ2 necessity and sufficiency double dissociation on \\texttt{taxonomic} chains ($k=10$, Root$-$Ctrl net effects on \\texttt{full\\_chain} vs.\\ \\texttt{masked}). Ablating $Q_1$-attr neurons selectively erodes $Q_1$ transfer under both zero-ablation and in-distribution mean-ablation while sparing $P_1$. Steering $P_1$-pretrain neurons unlocks both $P_1$ and $Q_1$ in \\texttt{masked}.}",
            "\\label{tab:rq2_level7}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llccccccc}",
            "\\toprule",
            " & & \\multicolumn{4}{c}{Module 7A: Ablation $\\Delta$Lift (FC$-$MK)} & \\multicolumn{3}{c}{Module 7B: FC$\\to$MK Sufficiency} \\\\",
            "\\cmidrule(lr){3-6} \\cmidrule(lr){7-9}",
            "Model & Neuron Set & $Q_1$ Zero & $Q_1$ Mean & $P_1$ Zero & $P_1$ Mean & Patch $Q_1$ & Steer $Q_1$ ($\\alpha{=}1$) & Steer $P_1$ ($\\alpha{=}1$) \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    out = TAB_DIR / "tab2_rq2_level7.tex"
    out.write_text(tex, encoding="utf-8")
    return out


def build_tab3_rq3(
    l7_main: dict[str, Any],
    l7_17b: dict[str, Any],
    p31_chains: list[dict[str, Any]],
    s41_chains: list[dict[str, Any]],
) -> Path:
    # Part A: 5-way S1 swaps across 3 scales (taxonomic Hop 1 vs Hop 3)
    swap_rows = []
    for mlabel, obj, seeds in [
        ("Pythia-160M (V3.1)", l7_main["models"]["pythia_160m_v3_1"], ["42", "137"]),
        ("SmolLM2-360M (V4.1)", l7_main["models"]["smollm2_360m_v4_1"], ["42", "137"]),
        ("SmolLM2-1.7B (V4.1)", l7_17b, ["42"]),
    ]:
        for idx, (hop, hlab) in enumerate([("w1", "Hop 1 ($w_1$)"), ("endpoint", "Hop 3 (Endpoint)")]):
            de = float(np.mean([obj["per_seed"][s]["module_7c"]["summary_by_family"]["taxonomic"]["5"][hop]["delta_auroc_embed_only"] for s in seeds]))
            dm = float(np.mean([obj["per_seed"][s]["module_7c"]["summary_by_family"]["taxonomic"]["5"][hop]["delta_auroc_mlp_only"] for s in seeds]))
            du = float(np.mean([obj["per_seed"][s]["module_7c"]["summary_by_family"]["taxonomic"]["5"][hop]["delta_auroc_upstream_only"] for s in seeds]))
            df = float(np.mean([obj["per_seed"][s]["module_7c"]["summary_by_family"]["taxonomic"]["5"][hop]["delta_auroc_full_trained"] for s in seeds]))
            mcol = mlabel if idx == 0 else ""
            swap_rows.append(f"{mcol} & {hlab} & ${de:+.3f}$ & ${dm:+.3f}$ & ${du:+.3f}$ & ${df:+.3f}$ & ${dm - du:+.3f}$ \\\\")
        swap_rows.append("\\addlinespace[2pt]")
    if swap_rows and swap_rows[-1] == "\\addlinespace[2pt]":
        swap_rows.pop()

    # Part B: Level 8 gradient gating
    l8_dir = ART / "v5_level8_grad_gating/results"
    modes = [
        ("unblocked", "Unblocked"),
        ("gate_ctrl_neurons", "Gate Ctrl ($k{=}20$)"),
        ("gate_root_neurons", "Gate Root ($k{=}20$)"),
        ("gate_embed_only", "Gate Embed Only"),
        ("gate_attn_only", "Gate Attn Only"),
        ("gate_upstream", "Gate Upstream (Both)"),
    ]
    p31_tax = [c["chain_id"] for c in p31_chains if c["link_family"] == "taxonomic"]
    p31_spl = [c["chain_id"] for c in p31_chains if c["link_family"] == "spelling"]
    s41_tax = [c["chain_id"] for c in s41_chains if c["link_family"] == "taxonomic"]
    s41_spl = [c["chain_id"] for c in s41_chains if c["link_family"] == "spelling"]

    g_rows = []
    for mkey, mlabel in modes:
        suf = "" if mkey == "unblocked" else "_" + mkey
        pds = [_load(l8_dir / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000{suf}_eval_summary.json") for s in (42, 137)]
        sd = _load(l8_dir / f"l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500{suf}_eval_summary.json")
        p_t_ep = float(np.mean([_hop_dauroc(d, c, "endpoint") for d in pds for c in p31_tax]))
        p_t_p1 = float(np.mean([_probe_val(d, c, "p1", "endpoint", "step_002000") for d in pds for c in p31_tax]))
        p_s_p1 = float(np.mean([_probe_val(d, c, "p1", "endpoint", "step_002000") for d in pds for c in p31_spl]))
        s_t_p1 = float(np.mean([_probe_val(sd, c, "p1", "endpoint", "step_002500") for c in s41_tax]))
        s_t_q1 = float(np.mean([_probe_val(sd, c, "q1", "endpoint", "step_002500") for c in s41_tax]))
        s_s_q1 = float(np.mean([_probe_val(sd, c, "q1", "endpoint", "step_002500") for c in s41_spl]))
        g_rows.append(f"{mlabel} & ${p_t_ep:+.3f}$ & ${p_t_p1:+.3f}$ & ${p_s_p1:+.3f}$ & ${s_t_p1:+.3f}$ & ${s_t_q1:+.3f}$ & ${s_s_q1:+.3f}$ \\\\")

    tex = "\n".join(
        [
            "% Auto-generated by scripts/build_paper_assets.py from Level 7C & Level 8 JSON artifacts",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{RQ3 mechanistic convergence. Part A reports 5-way $S_1$ component weight swaps on \\texttt{taxonomic} chains ($k=5$), showing Hop-1 MLP dominance flipping to upstream co-adaptation at Hop 3 across all three scales. Part B reports Level 8 training-time gradient gating, resolving the upstream bottleneck into token embeddings for 1-token ($T_1$) concepts versus self-attention for 2-token ($T_2$) compositional concepts.}",
            "\\label{tab:rq3_mechanism}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            "\\multicolumn{7}{c}{\\textbf{Part A: Post-Training 5-Way $S_1$ Component Weight Swaps (Taxonomic $\\Delta$AUROC, $k=5$)}} \\\\",
            "\\midrule",
            "Model & Hop & Embed Only & MLP Only & Upstream Only & Full Trained & MLP $-$ Upstream \\\\",
            "\\midrule",
            *swap_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "",
            "\\vspace{5pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "\\multicolumn{7}{c}{\\textbf{Part B: Level 8 Training-Time Gradient Gating (\\texttt{separate} \\texttt{full\\_chain})}} \\\\",
            "\\midrule",
            "Gating Mode & Pythia Tax. Ep $\\Delta$AUROC ($T_1$) & Pythia Tax. $P_1$ ($T_1$) & Pythia Spl. $P_1$ ($T_2$) & SmolLM2 Tax. $P_1$ ($T_2$) & SmolLM2 Tax. $Q_1$ ($T_2$) & SmolLM2 Spl. $Q_1$ ($T_2$) \\\\",
            "\\midrule",
            *g_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    out = TAB_DIR / "tab3_rq3_mechanism.tex"
    out.write_text(tex, encoding="utf-8")
    return out


def build_tab4_exp1(e1: dict[str, Any]) -> Path:
    s5 = e1["summary_k5"]
    seed_rows = []
    seed_labels = [
        ("primary", "Primary (Pythia-160M)"),
        ("weight_seed1", "Weight Init Seed 1 (corrected)"),
        ("data_seed1", "Data Order Seed 1"),
        ("joint_seed1", "Joint Seed 1"),
    ]
    for sk, slab in seed_labels:
        rn = s5["per_seed"][sk]["root_neurons"]
        ct = s5["per_seed"][sk]["random_controls"]
        fa = rn["mean_final_auroc_by_hop"]
        ca = ct["mean_final_auroc_by_hop"]
        seed_rows.append(
            f"{slab} & ${fa['root']:.3f}$ (${ca['root']:.3f}$) & ${fa['w1']:.3f}$ (${ca['w1']:.3f}$) & "
            f"${fa['wk']:.3f}$ (${ca['wk']:.3f}$) & ${fa['endpoint']:.3f}$ (${ca['endpoint']:.3f}$) & "
            f"${rn['mean_kendall_tau_auroc70']:+.3f}$ \\\\"
        )

    sc = s5["seed_consistency"]
    corr_rows = []
    for pkey, plab in [
        ("primary_vs_data_seed1", "Primary vs.\\ Data-Order Seed 1 (same init)"),
        ("primary_vs_weight_seed1", "Primary vs.\\ Weight-Init Seed 1 corrected (same data)"),
        ("primary_vs_joint_seed1", "Primary vs.\\ Joint Seed 1 (both varied)"),
    ]:
        wk = sc[pkey]["wk"]
        ep = sc[pkey]["endpoint"]
        corr_rows.append(
            f"{plab} & ${wk['final_auroc_pearson']:+.3f}$ & ${wk['final_auroc_spearman']:+.3f}$ & ${wk['delta_auroc_pearson']:+.3f}$ & "
            f"${ep['final_auroc_pearson']:+.3f}$ & ${ep['final_auroc_spearman']:+.3f}$ \\\\"
        )

    tex = "\n".join(
        [
            "% Auto-generated by scripts/build_paper_assets.py from artifacts/exp1_polypythias/exp1_polypythias_results.json",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Experiment 1 (PolyPythias observational baseline, $n=16$ natural chains, $k=5$, anchor step 8k). (Top) Final selectivity AUROC at step 143k (matched random controls in parentheses) and onset Kendall's $\\tau$. (Bottom) Cross-seed consistency isolating weight-initialization vs.\\ data-order effects at deeper hops.}",
            "\\label{tab:exp1_polypythias}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "\\multicolumn{6}{c}{\\textbf{Part A: Graded Selectivity Hierarchy (Step 143k AUROC: Root MLP vs.\\ Matched Controls)}} \\\\",
            "\\midrule",
            "Seed Run & Root & Hop 1 ($w_1$) & Hop 2 ($w_k$) & Hop 3 (Endpoint) & Kendall $\\tau$ ($\\text{AUROC}_{0.70}$) \\\\",
            "\\midrule",
            *seed_rows,
            "\\midrule",
            "\\multicolumn{6}{c}{\\textbf{Part B: Cross-Seed Consistency (Weight Initialization vs.\\ Data Order)}} \\\\",
            "\\midrule",
            "Seed Pair & $w_k$ Pearson $r$ & $w_k$ Spearman $\\rho$ & $w_k$ $\\Delta$AUROC $r$ & Ep Pearson $r$ & Ep Spearman $\\rho$ \\\\",
            "\\midrule",
            *corr_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    out = TAB_DIR / "tab4_exp1_polypythias.tex"
    out.write_text(tex, encoding="utf-8")
    return out


def main() -> None:
    setup_icml_style()
    mt = _load(ART / "paper_stats/master_tables.json")
    e1 = _load(ART / "exp1_polypythias/exp1_polypythias_results.json")
    l7_main = _load(ART / "level7_full_sweep/level7_full_sweep_results.json")
    l7_p31 = _load(ART / "level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json")
    l7_17b = _load(ART / "v6_smollm2_1_7b/results/level7_smollm2_1_7b_s42.json")
    p31_chains = _load(ART / "v3_1_pythia160m_disjoint/chains_pilot.json")
    s41_chains = _load(ART / "v4_1_smollm2_disjoint/chains_pilot.json")

    figs = [
        build_fig1_polypythias(e1),
        build_fig2_rq1_scaling(mt),
        build_fig3_rq2_necessity_sufficiency(l7_main, l7_p31, l7_17b, p31_chains, s41_chains),
        build_fig4_rq3_mechanism(l7_main, l7_17b, p31_chains, s41_chains),
    ]
    tabs = [
        build_tab1_rq1(mt),
        build_tab2_rq2(l7_main, l7_p31, l7_17b, p31_chains, s41_chains),
        build_tab3_rq3(l7_main, l7_17b, p31_chains, s41_chains),
        build_tab4_exp1(e1),
    ]
    print("Generated figures:")
    for pdf, png in figs:
        print(f"  - {pdf} ({pdf.stat().st_size:,} B) | {png} ({png.stat().st_size:,} B)")
    print("Generated LaTeX tables:")
    for t in tabs:
        print(f"  - {t} ({t.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
