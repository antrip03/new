"""Generate publication-grade ICML 2027 Figure 1 Methodology Overview Schematic.

Outputs:
  - `paper/figures/fig1_methodology.pdf` (vector, Type-42 embedded fonts)
  - `paper/figures/fig1_methodology.png` (300 DPI preview)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("paper/figures")

# Refined pastel containers & dark charcoal / Okabe-Ito accents
C = {
    "text": "#1A202C",
    "muted": "#4A5568",
    "border": "#4A5568",
    "card_bg": "#FFFFFF",
    # Pastel container fills & borders
    "sky_bg": "#EEF6FC",
    "sky_bd": "#6B9EC7",
    "lav_bg": "#F4F0FA",
    "lav_bd": "#9280BC",
    "crm_bg": "#FDF7EA",
    "crm_bd": "#CCA04E",
    "sag_bg": "#EDF7F1",
    "sag_bd": "#66A182",
    "slt_bg": "#F1F4F8",
    "slt_bd": "#5E7187",
    # Semantic accents (Okabe-Ito harmonious)
    "blue": "#0072B2",
    "blue_lt": "#D9ECF7",
    "vermilion": "#D55E00",
    "verm_lt": "#FCE4D6",
    "green": "#009E73",
    "green_lt": "#D8F3E9",
    "amber": "#D9820B",
    "amber_lt": "#FEF0D5",
    "purple": "#7E57C2",
    "purp_lt": "#EAE2F8",
    "gray_lt": "#E8ECF1",
    "gray_mid": "#94A3B8",
}


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#4A5568",
    lw: float = 0.85,
    r: float = 0.9,
    ls: str = "-",
    zorder: int = 2,
    alpha: float = 1.0,
    hatch: str | None = None,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
        hatch=hatch,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = "#4A5568",
    lw: float = 1.25,
    rad: float = 0.0,
    ls: str = "-",
    ms: float = 9.5,
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_lock(ax: plt.Axes, cx: float, cy: float, size: float = 0.72, color: str = "#D55E00") -> None:
    """Draw a tiny clean vector padlock icon centered near (cx, cy)."""
    bw = size * 1.15
    bh = size * 0.88
    # Shackle arc
    shackle = mpatches.Arc(
        (cx, cy + bh * 0.30),
        width=bw * 0.62,
        height=bh * 0.85,
        angle=0,
        theta1=0,
        theta2=180,
        color=color,
        linewidth=1.15,
        zorder=7,
    )
    ax.add_patch(shackle)
    # Body
    _rbox(ax, cx - bw / 2, cy - bh * 0.52, bw, bh * 0.84, fc=color, ec=color, lw=0.4, r=0.14, zorder=7)
    # Keyhole dot
    ax.plot(cx, cy - bh * 0.12, marker="o", markersize=1.6, color="white", zorder=8)


def _draw_node(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    label: str,
    *,
    fc: str,
    ec: str,
    tc: str = "#1A202C",
    fs: float = 7.6,
    bold: bool = False,
    ls: str = "-",
    alpha: float = 1.0,
    crossed: bool = False,
) -> None:
    _rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=0.95, r=0.55, ls=ls, zorder=5, alpha=alpha)
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        zorder=6,
        alpha=alpha,
    )
    if crossed:
        dx = w * 0.38
        dy = h * 0.42
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=C["vermilion"], lw=1.6, zorder=7)
        ax.plot([cx - dx, cx + dx], [cy + dy, cy - dy], color=C["vermilion"], lw=1.6, zorder=7)


def _section_header(ax: plt.Axes, x: float, y: float, num: str, title: str, badge_color: str) -> None:
    # Small numbered circle badge
    circ = mpatches.Circle((x + 1.25, y), radius=1.05, facecolor=badge_color, edgecolor="none", zorder=5)
    ax.add_patch(circ)
    ax.text(x + 1.25, y - 0.04, num, ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)
    ax.text(x + 2.85, y - 0.04, title, ha="left", va="center", fontsize=9.6, fontweight="bold", color=C["text"], zorder=6)


def build_methodology_figure() -> tuple[Path, Path]:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.default": "regular",
        }
    )

    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56.5)
    ax.axis("off")

    # =========================================================================
    # TOP ROW: STAGE 1 (Controlled Chains) -> STAGE 2 (Continued Pretraining)
    # =========================================================================

    # --- STAGE 1 CONTAINER (x: 0.8..52.4, y: 29.5..55.4) ---
    _rbox(ax, 0.8, 29.5, 51.6, 25.9, fc=C["sky_bg"], ec=C["sky_bd"], lw=1.15, r=1.4, zorder=1)
    _section_header(ax, 2.0, 53.6, "1", "Controlled 4-Condition Causal Chains (RQ1)", C["blue"])
    ax.text(
        2.3,
        51.45,
        "18 zero-collision chains (8 tax. · 6 spell. · 4 ctx. ctrl)   |   Separate Docs vs. Co-Occurring",
        ha="left",
        va="center",
        fontsize=7.05,
        color=C["muted"],
        zorder=5,
    )

    # Inner white card for 4-condition node graphs
    _rbox(ax, 2.1, 35.1, 49.0, 15.1, fc=C["card_bg"], ec=C["border"], lw=0.8, r=0.9, zorder=2)

    # Node column x-centers
    cx_lbl = 3.0
    cx_r, cx_w1, cx_wk, cx_ep = 16.5, 24.4, 32.1, 40.3
    nw, nh = 4.9, 2.3
    rw = 6.0
    rx_note = 43.4

    # Row 1: Full Chain (FC)
    y1 = 48.35
    ax.text(cx_lbl, y1, "Full Chain (FC)", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["blue"], zorder=6)
    _draw_node(ax, cx_r, y1, rw, nh, "root (violin)", fc=C["blue_lt"], ec=C["blue"], bold=True, fs=6.9)
    _draw_node(ax, cx_w1, y1, nw, nh, "$w_1$", fc=C["blue_lt"], ec=C["blue"], bold=True)
    _draw_node(ax, cx_wk, y1, nw, nh, "$w_k$", fc=C["blue_lt"], ec=C["blue"], bold=True)
    _draw_node(ax, cx_ep, y1, nw, nh, "$ep$", fc=C["green_lt"], ec=C["green"], bold=True)
    _arrow(ax, (cx_r + rw / 2 + 0.12, y1), (cx_w1 - nw / 2 - 0.12, y1), color=C["blue"], lw=1.25, ms=7.8)
    _arrow(ax, (cx_w1 + nw / 2 + 0.12, y1), (cx_wk - nw / 2 - 0.12, y1), color=C["blue"], lw=1.25, ms=7.8)
    _arrow(ax, (cx_wk + nw / 2 + 0.12, y1), (cx_ep - nw / 2 - 0.12, y1), color=C["green"], lw=1.25, ms=7.8)
    ax.text(rx_note, y1, "intact 3-hop", ha="left", va="center", fontsize=6.75, color=C["green"], fontweight="bold", zorder=6)

    # Row 2: Masked (MK)
    y2 = 44.75
    ax.text(cx_lbl, y2, "Masked (MK)", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["vermilion"], zorder=6)
    _draw_node(ax, cx_r, y2, rw, nh, "root", fc=C["gray_lt"], ec=C["border"], fs=7.1)
    _draw_node(ax, cx_w1, y2, nw, nh, "$w_1$", fc=C["gray_lt"], ec=C["border"])
    _draw_node(ax, cx_wk, y2, nw, nh, "$w_k$", fc=C["verm_lt"], ec=C["vermilion"], ls="--", crossed=True)
    _draw_node(ax, cx_ep, y2, nw, nh, "$ep$", fc=C["gray_lt"], ec=C["border"])
    _arrow(ax, (cx_r + rw / 2 + 0.12, y2), (cx_w1 - nw / 2 - 0.12, y2), color=C["muted"], lw=1.1, ms=7.5)
    ax.plot([cx_w1 + nw / 2 + 0.25, cx_wk - nw / 2 - 0.25], [y2, y2], color=C["vermilion"], lw=1.0, ls=":", zorder=5)
    ax.plot([cx_wk + nw / 2 + 0.25, cx_ep - nw / 2 - 0.25], [y2, y2], color=C["vermilion"], lw=1.0, ls=":", zorder=5)
    ax.text(rx_note, y2, "bridge cut", ha="left", va="center", fontsize=6.75, color=C["vermilion"], zorder=6)

    # Row 3: Close-Swap (CS) — branching sibling w_k' -> ep'
    y3 = 40.95
    ax.text(cx_lbl, y3, "Close-Swap (CS)", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["amber"], zorder=6)
    _draw_node(ax, cx_r, y3, rw, nh, "root", fc=C["gray_lt"], ec=C["border"], fs=7.1)
    _draw_node(ax, cx_w1, y3, nw, nh, "$w_1$", fc=C["amber_lt"], ec=C["amber"], bold=True)
    _draw_node(ax, cx_wk, y3 + 0.48, nw, 2.0, "$w_k'$", fc=C["amber_lt"], ec=C["amber"], bold=True, fs=7.3)
    _draw_node(ax, cx_ep, y3 + 0.48, nw, 2.0, "$ep'$", fc=C["amber_lt"], ec=C["amber"], bold=True, fs=7.3)
    # Faded original ep underneath to show diversion
    _draw_node(ax, cx_ep, y3 - 1.25, 3.6, 1.1, "$ep$", fc="#F8FAFC", ec=C["gray_mid"], tc=C["gray_mid"], ls=":", fs=6.2, alpha=0.8)
    _arrow(ax, (cx_r + rw / 2 + 0.12, y3), (cx_w1 - nw / 2 - 0.12, y3), color=C["amber"], lw=1.2, ms=7.5)
    _arrow(ax, (cx_w1 + nw / 2 + 0.12, y3 + 0.12), (cx_wk - nw / 2 - 0.12, y3 + 0.48), color=C["amber"], lw=1.25, ms=7.5)
    _arrow(ax, (cx_wk + nw / 2 + 0.12, y3 + 0.48), (cx_ep - nw / 2 - 0.12, y3 + 0.48), color=C["amber"], lw=1.25, ms=7.5)
    ax.text(rx_note, y3 + 0.2, "sibling\ndiversion", ha="left", va="center", fontsize=6.6, color=C["amber"], fontweight="bold", zorder=6)

    # Row 4: Unrelated Filler (UF)
    y4 = 36.8
    ax.text(cx_lbl, y4, "Unrel. Filler (UF)", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C["muted"], zorder=6)
    _draw_node(ax, cx_r, y4, rw, nh, "root", fc=C["gray_lt"], ec=C["border"], fs=7.1)
    _draw_node(ax, cx_w1, y4, nw, nh, "$w_1$", fc=C["gray_lt"], ec=C["border"])
    _draw_node(ax, cx_wk, y4, nw, nh, "filler", fc="#F1F5F9", ec=C["gray_mid"], tc=C["muted"], fs=7.0, ls="--")
    _draw_node(ax, cx_ep, y4, nw, nh, "$ep$", fc=C["gray_lt"], ec=C["border"])
    _arrow(ax, (cx_r + rw / 2 + 0.12, y4), (cx_w1 - nw / 2 - 0.12, y4), color=C["muted"], lw=1.1, ms=7.5)
    _arrow(ax, (cx_w1 + nw / 2 + 0.12, y4), (cx_wk - nw / 2 - 0.12, y4), color=C["gray_mid"], lw=1.0, ls="--", ms=7.0)
    ax.plot([cx_wk + nw / 2 + 0.25, cx_ep - nw / 2 - 0.25], [y4, y4], color=C["gray_mid"], lw=1.0, ls=":", zorder=5)
    ax.text(rx_note, y4, "off-topic", ha="left", va="center", fontsize=6.75, color=C["muted"], zorder=6)

    # Bottom pill inside Stage 1: N1 Root-Neuron Screen
    _rbox(ax, 2.1, 30.6, 49.0, 3.55, fc="#FFFFFF", ec=C["blue"], lw=0.85, r=0.75, zorder=3)
    _rbox(ax, 2.6, 31.1, 12.6, 2.55, fc=C["blue"], ec="none", lw=0, r=0.55, zorder=4)
    ax.text(8.9, 32.37, "N1 Neuron Screen", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=5)
    ax.text(
        16.0,
        32.37,
        "MLP AUROC $\\times$ causal attr ($a \\cdot \\nabla$) + layer/norm-matched ctrls",
        ha="left",
        va="center",
        fontsize=6.9,
        color=C["text"],
        zorder=5,
    )

    # --- ARROW: Stage 1 -> Stage 2 ---
    _arrow(ax, (52.5, 42.8), (55.3, 42.8), color=C["border"], lw=1.6, ms=10.5)
    ax.text(53.9, 44.5, "±1%\ntokens", ha="center", va="bottom", fontsize=6.4, color=C["muted"], fontweight="bold")

    # --- STAGE 2 CONTAINER (x: 55.5..99.2, y: 29.5..55.4) ---
    _rbox(ax, 55.5, 29.5, 43.7, 25.9, fc=C["lav_bg"], ec=C["lav_bd"], lw=1.15, r=1.4, zorder=1)
    _section_header(ax, 56.7, 53.6, "2", "Continued Pretraining (3 Scales & 2 Archs)", C["purple"])

    # Card 2A: Replay Mix Stacked Bar Primitive
    _rbox(ax, 56.8, 45.7, 41.1, 6.3, fc=C["card_bg"], ec=C["border"], lw=0.8, r=0.85, zorder=2)
    ax.text(58.0, 50.7, "Full-Parameter bf16 Training (R1)  —  High Base-Corpus Replay", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["text"], zorder=5)
    # Stacked horizontal bar
    bx, by, bw, bh = 58.0, 47.65, 38.7, 2.05
    w_rep = bw * 0.87
    w_chn = bw - w_rep
    _rbox(ax, bx, by, w_rep, bh, fc="#6488B4", ec="white", lw=0.7, r=0.35, zorder=4)
    _rbox(ax, bx + w_rep, by, w_chn, bh, fc=C["vermilion"], ec="white", lw=0.7, r=0.35, zorder=4)
    ax.text(bx + w_rep / 2, by + bh / 2, "94–95% Base Replay (Pile / FineWeb-Edu)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white", zorder=5)
    ax.text(bx + w_rep + w_chn / 2, by + bh / 2, "5–6%", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)
    ax.text(58.0, 46.5, "No LoRA / No frozen layers  ·  No embed resize (T1/T2)  ·  0 val-loss drift", ha="left", va="center", fontsize=6.9, color=C["muted"], zorder=5)

    # Card 2B: 3-Point Scaling Ladder (Pythia-160M -> SmolLM2-360M -> SmolLM2-1.7B)
    _rbox(ax, 56.8, 35.1, 41.1, 9.5, fc=C["card_bg"], ec=C["border"], lw=0.8, r=0.85, zorder=2)
    ax.text(58.0, 43.35, "3-Point Scaling Study from Mid-Training Checkpoints", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["text"], zorder=5)
    scales = [
        (58.0, 36.1, 12.1, 5.2, "Pythia-160M", "GELU · step 64k\nV3.1 · 5% mix", C["blue_lt"], C["blue"]),
        (71.3, 36.1, 12.1, 5.8, "SmolLM2-360M", "SwiGLU · step 1.28M\nV4.1 · 6% mix", C["purp_lt"], C["purple"]),
        (84.6, 36.1, 12.1, 6.4, "SmolLM2-1.7B", "SwiGLU · step 2.50M\nV4.1 · 6% mix", C["green_lt"], C["green"]),
    ]
    for sx, sy, sw, sh, sname, ssub, sfc, sec in scales:
        _rbox(ax, sx, sy, sw, sh, fc=sfc, ec=sec, lw=0.95, r=0.65, zorder=4)
        ax.text(sx + sw / 2, sy + sh - 1.35, sname, ha="center", va="center", fontsize=7.5, fontweight="bold", color=C["text"], zorder=5)
        ax.text(sx + sw / 2, sy + 1.65, ssub, ha="center", va="center", fontsize=6.55, color=C["muted"], linespacing=1.25, zorder=5)
    _arrow(ax, (70.2, 38.9), (71.2, 38.9), color=C["muted"], lw=1.1, ms=7.0)
    _arrow(ax, (83.5, 38.9), (84.5, 38.9), color=C["muted"], lw=1.1, ms=7.0)

    # Bottom pill inside Stage 2: Exp 1 PolyPythias Anchor
    _rbox(ax, 56.8, 30.6, 41.1, 3.55, fc="#FFFFFF", ec=C["purple"], lw=0.85, r=0.75, zorder=3)
    _rbox(ax, 57.3, 31.1, 10.6, 2.55, fc=C["purple"], ec="none", lw=0, r=0.55, zorder=4)
    ax.text(62.6, 32.37, "Exp 1 Anchor", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=5)
    ax.text(
        68.6,
        32.37,
        "PolyPythias (4 seeds $\\times$ 9 ckpts, 1k$\\to$143k, 16 chains)",
        ha="left",
        va="center",
        fontsize=6.9,
        color=C["text"],
        zorder=5,
    )

    # =========================================================================
    # INTER-ROW DISTRIBUTION BUS (Stage 2 -> Stage 3 & Stage 4)
    # =========================================================================
    bus_y = 27.65
    ax.plot([77.35, 77.35], [29.45, bus_y], color=C["border"], lw=1.45, zorder=5)
    ax.plot([16.2, 77.35], [bus_y, bus_y], color=C["border"], lw=1.45, zorder=5)
    _arrow(ax, (16.2, bus_y), (16.2, 25.95), color=C["border"], lw=1.45, ms=9.5)
    _arrow(ax, (53.8, bus_y), (53.8, 25.95), color=C["border"], lw=1.45, ms=9.5)
    ax.text(46.8, bus_y + 0.38, "Dense Full bf16 Checkpoints + Training Trajectories", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["muted"], bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85), zorder=6)

    # =========================================================================
    # BOTTOM ROW: STAGE 3 (Probes) -> STAGE 4 (Interventions) -> STAGE 5 (RQs)
    # =========================================================================

    # --- STAGE 3 CONTAINER (x: 0.8..31.6, y: 1.0..25.8) ---
    _rbox(ax, 0.8, 1.0, 30.8, 24.8, fc=C["crm_bg"], ec=C["crm_bd"], lw=1.15, r=1.4, zorder=1)
    _section_header(ax, 2.0, 24.0, "3", "Judge-Free Probes (RQ1 & RQ2)", C["amber"])

    # Card 3A: Neural Selectivity (M1+) + mini trajectory sparkline
    _rbox(ax, 2.1, 12.6, 28.2, 9.9, fc=C["card_bg"], ec=C["border"], lw=0.8, r=0.85, zorder=2)
    ax.text(3.2, 21.2, "Neural Selectivity ($M_1^+$)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=C["text"], zorder=5)
    # 3 metric chips
    chips_m1 = [(3.2, 8.2, "AUROC"), (12.1, 6.2, "SMD"), (19.0, 10.2, "1k Bg AUPRC")]
    for cx, cw, clab in chips_m1:
        _rbox(ax, cx, 17.6, cw, 2.45, fc=C["amber_lt"], ec=C["amber"], lw=0.75, r=0.45, zorder=4)
        ax.text(cx + cw / 2, 18.82, clab, ha="center", va="center", fontsize=7.0, fontweight="bold", color=C["text"], zorder=5)
    # Mini sparkline graphic showing base -> 3-gate Reach
    sx0, sy0, sw0, sh0 = 3.2, 13.55, 11.2, 3.2
    _rbox(ax, sx0, sy0, sw0, sh0, fc="#FAFAFA", ec="#CBD5E1", lw=0.6, r=0.35, zorder=4)
    ts = np.linspace(sx0 + 0.7, sx0 + sw0 - 0.7, 6)
    ys_fc = sy0 + np.array([0.65, 1.05, 1.65, 2.25, 2.65, 2.75])
    ys_mk = sy0 + np.array([0.65, 0.78, 0.72, 0.85, 0.80, 0.82])
    ax.plot(ts, ys_fc, color=C["blue"], lw=1.6, marker="o", markersize=2.5, zorder=5)
    ax.plot(ts, ys_mk, color=C["vermilion"], lw=1.1, ls="--", zorder=5)
    ax.text(15.3, 15.85, "Matched-neg templates", ha="left", va="center", fontsize=6.9, color=C["muted"], zorder=5)
    ax.text(15.3, 14.3, "3-gate Reach & $\\Delta$AUROC", ha="left", va="center", fontsize=6.9, color=C["blue"], fontweight="bold", zorder=5)

    # Card 3B: Behavioural Probing (P1 vs Q1 Split Pills)
    _rbox(ax, 2.1, 2.2, 28.2, 9.3, fc=C["card_bg"], ec=C["border"], lw=0.8, r=0.85, zorder=2)
    ax.text(3.2, 10.2, "Behavioural Probing ($\\Delta \\log p$ Cloze)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=C["text"], zorder=5)
    # Split Pill 1: P1
    _rbox(ax, 3.2, 3.3, 12.6, 5.7, fc=C["blue_lt"], ec=C["blue"], lw=0.9, r=0.7, zorder=4)
    ax.text(9.5, 7.65, "$P_1$ Real-Root", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["blue"], zorder=5)
    ax.text(9.5, 5.1, "Pre-existing props\n(scrubbed · 0 leakage)", ha="center", va="center", fontsize=6.6, color=C["text"], linespacing=1.28, zorder=5)
    # Split Pill 2: Q1
    _rbox(ax, 16.6, 3.3, 12.6, 5.7, fc=C["verm_lt"], ec=C["vermilion"], lw=0.9, r=0.7, zorder=4)
    ax.text(22.9, 7.65, "$Q_1$ Root-Only", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["vermilion"], zorder=5)
    ax.text(22.9, 5.1, "Novel synthetic fact\n(balanced distractors)", ha="center", va="center", fontsize=6.6, color=C["text"], linespacing=1.28, zorder=5)

    # --- ARROW: Stage 3 -> Stage 4 ---
    _arrow(ax, (31.7, 13.4), (34.0, 13.4), color=C["border"], lw=1.5, ms=10)

    # --- STAGE 4 CONTAINER (x: 34.2..73.6, y: 1.0..25.8) ---
    _rbox(ax, 34.2, 1.0, 39.4, 24.8, fc=C["sag_bg"], ec=C["sag_bd"], lw=1.15, r=1.4, zorder=1)
    _section_header(ax, 35.4, 24.0, "4", "Convergent Causal Interventions (RQ2 & RQ3)", C["green"])

    # Card 4A: Level 7 Post-Training Mechinterp (3 clean sub-cards)
    _rbox(ax, 35.5, 12.6, 36.8, 9.9, fc=C["card_bg"], ec=C["border"], lw=0.8, r=0.85, zorder=2)
    ax.text(36.6, 21.25, "Post-Training Interventions (Level 7)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=C["text"], zorder=5)
    l7_cards = [
        (36.5, 11.1, "Necessity", "Zero & Mean\nAblation ($k\\!=\\!1..20$)\nRoot vs. Ctrl", C["verm_lt"], C["vermilion"]),
        (48.35, 11.1, "Sufficiency", "Patching (FC$\\to$MK)\n& Directional\nSteering ($\\alpha$)", C["blue_lt"], C["blue"]),
        (60.2, 11.1, "Localization", "5-Way $S_1$ Swaps\nembed / mlp /\nupstream / full", C["green_lt"], C["green"]),
    ]
    for lx, lw_c, ltitle, lbody, lfc, lec in l7_cards:
        _rbox(ax, lx, 13.45, lw_c, 6.75, fc=lfc, ec=lec, lw=0.85, r=0.6, zorder=4)
        ax.text(lx + lw_c / 2, 19.05, ltitle, ha="center", va="center", fontsize=7.4, fontweight="bold", color=lec, zorder=5)
        ax.text(lx + lw_c / 2, 15.8, lbody, ha="center", va="center", fontsize=6.55, color=C["text"], linespacing=1.26, zorder=5)

    # Card 4B: Level 8 Training-Time Gradient Gating (with padlock & hatched freeze slices)
    _rbox(ax, 35.5, 2.2, 36.8, 9.3, fc=C["card_bg"], ec=C["border"], lw=0.8, r=0.85, zorder=2)
    ax.text(36.6, 10.2, "Training-Time Gradient Gating (Level 8, Bit-Exact Hooks)", ha="left", va="center", fontsize=7.55, fontweight="bold", color=C["text"], zorder=5)

    gate_pills = [
        ("Unblk.", "R1 ctrl", C["green_lt"], C["green"], False),
        ("Root/Ctrl", "MLP k=20", C["purp_lt"], C["purple"], True),
        ("Embed", "$T_1$ driver", C["blue_lt"], C["blue"], True),
        ("Attn", "$T_2$ driver", C["verm_lt"], C["vermilion"], True),
        ("Upstr.", "Emb+Attn", C["amber_lt"], C["amber"], True),
    ]
    gx0 = 36.5
    gw = 6.55
    ggap = 0.52
    for idx, (gt, gsub, gfc, gec, locked) in enumerate(gate_pills):
        gx = gx0 + idx * (gw + ggap)
        _rbox(
            ax,
            gx,
            3.25,
            gw,
            5.75,
            fc=gfc,
            ec=gec,
            lw=0.9,
            r=0.55,
            zorder=4,
            hatch="////" if locked else None,
            alpha=0.85 if locked else 1.0,
        )
        # Clean solid white inner strip for legible text over subtle hatch
        _rbox(ax, gx + 0.35, 3.6, gw - 0.7, 3.25, fc="#FFFFFF", ec="none", lw=0, r=0.35, zorder=5, alpha=0.92)
        if locked:
            _draw_lock(ax, gx + gw / 2, 7.9, size=0.82, color=gec)
        else:
            ax.text(gx + gw / 2, 7.9, "✓", ha="center", va="center", fontsize=9.2, fontweight="bold", color=gec, zorder=6)
        ax.text(gx + gw / 2, 5.9, gt, ha="center", va="center", fontsize=7.0, fontweight="bold", color=C["text"], zorder=6)
        ax.text(gx + gw / 2, 4.35, gsub, ha="center", va="center", fontsize=6.2, color=C["muted"], zorder=6)

    # --- ARROW: Stage 4 -> Stage 5 ---
    _arrow(ax, (73.7, 13.4), (75.9, 13.4), color=C["border"], lw=1.5, ms=10)

    # --- STAGE 5 CONTAINER (x: 76.1..99.2, y: 1.0..25.8) ---
    _rbox(ax, 76.1, 1.0, 23.1, 24.8, fc=C["slt_bg"], ec=C["slt_bd"], lw=1.15, r=1.4, zorder=1)
    _section_header(ax, 77.2, 24.0, "5", "Paired Inference & RQs", C["slt_bd"])
    ax.text(
        77.4,
        21.65,
        "$n=18$ chains · 10k boot 95% CI · Wilcoxon $p$",
        ha="left",
        va="center",
        fontsize=6.9,
        color=C["muted"],
        zorder=5,
    )

    rq_cards = [
        (15.2, "RQ1", C["blue"], C["blue_lt"], "Path Dependence", "FC > MK/UF scales 160M$\\to$1.7B;\nCS diverts to sibling ($p{=}0.008$)"),
        (8.7, "RQ2", C["vermilion"], C["verm_lt"], "Causal Dissociation", "$Q_1$-attr ablates $Q_1$ (not $P_1$);\n$P_1$-steer unlocks both in MK"),
        (2.2, "RQ3", C["green"], C["green_lt"], "Mechanism Split", "Hop 1: MLP-dominated;\nHops 2–3: Embed ($T_1$) / Attn ($T_2$)"),
    ]
    for ry, rtag, rcol, rbg, rtitle, rdesc in rq_cards:
        _rbox(ax, 77.3, ry, 20.7, 5.6, fc=C["card_bg"], ec=rcol, lw=0.95, r=0.75, zorder=3)
        _rbox(ax, 77.9, ry + 3.4, 4.1, 1.65, fc=rcol, ec="none", lw=0, r=0.4, zorder=4)
        ax.text(79.95, ry + 4.22, rtag, ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=5)
        ax.text(82.6, ry + 4.22, rtitle, ha="left", va="center", fontsize=7.55, fontweight="bold", color=C["text"], zorder=5)
        ax.text(78.0, ry + 1.65, rdesc, ha="left", va="center", fontsize=6.65, color=C["muted"], linespacing=1.28, zorder=5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "fig1_methodology.pdf"
    png_path = OUT_DIR / "fig1_methodology.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {pdf_path} ({pdf_path.stat().st_size:,} B) and {png_path} ({png_path.stat().st_size:,} B)")
    return pdf_path, png_path


if __name__ == "__main__":
    build_methodology_figure()
