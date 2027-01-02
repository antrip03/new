# Reframed ICML 2027 Manuscript — Three-Axis Decoupling Across Connected Training Histories

**Title:** *Decoupling Representation, Behavior, and Circuit Organization Across Connected Training Histories in Language Models*

## Why This Reframed Version Exists

This directory contains a **completely independent, fundamentally reframed submission candidate** for ICML 2027 built from the full verified experimental archive in this repository (`artifacts/` and `results/`). It does **not** touch or depend on `paper/icml2027_final/`.

Rather than staking the entire paper on proving a linear neuron-to-neuron "recursive generalization" propagation mechanism that our full evidence qualifies, this manuscript advances a broader, more durable representation-learning thesis:

> **Across connected training histories ($r \to w_1 \to w_k \to e$ in natural pretraining and disjoint continued pretraining), Representational Recruitment, Behavioral Generalization, and Mechanistic Circuit Organization systematically decouple.**

### Key Scientific Upgrades in This Reframed Paper
1. **Natural Pretraining Anchor First (Section 4):** Opens the empirical story with 4-seed `PolyPythias-160M` pretraining trajectories (9 checkpoints, 16 chains, Holm-significant 4-hop staircase $p_H \le 0.039$), immediately revealing the morphological ($+0.277^*, p=0.023$) vs.\ taxonomic ($+0.036, p=0.844$) endpoint split before any synthetic intervention.
2. **Newly Surfaced 5-Model Taxonomic Hop-1 MLP Weight Localization (Section 6.3, Fig. 5b, Table A9):** Independent verification of persisted Level 7C per-hop JSONs across *all five* intervened models (`Pythia-160M/410M/1.4B` and `SmolLM2-360M/1.7B` 3-seed) shows that **taxonomic Hop 1 ($w_1$)** localizes in MLP weights over upstream weights in **5/5 models** (all BCa 95% CIs strictly $>0$; 4/5 exact Wilcoxon $p \le 0.039$; pre-registered 2-model Holm $p_H=0.047$), whereas **spelling Hop 1 (0/5)** and deeper hops ($w_k, e$) lose MLP dominance.
3. **Unified Relation-Type Contrast Across All Three Axes:** Taxonomic chains dominate Hop-1 MLP weight localization and exhibit bridge-dependent internal recruitment yet show fragile out-of-sample behavioral transfer (`1.7B` replication $+0.011$), whereas orthographic/spelling chains bypass Hop-1 MLP dominance yet sustain natural endpoints and drive scale-emergent behavioral transfer (`1.7B` pooled $+0.304$, BCa $>0$; `Pythia-1.4B` $+0.254^*, p=0.031$).
4. **Full Causal Honesty & Non-Cherry-Picked Visuals:** Figure 4 explicitly plots the 5/5 unlinked `context` control ablation drops and non-selective `P1` steering bleed across $\alpha \in \{0.5, 1.0, 2.0\}$; Figure 5c plots both taxonomic and spelling consistently for bridge-$w_k$ probes; Figure 3a–b exposes non-monotonic GELU scaling and Batch-2 taxonomic non-replication.

## Directory Structure

```text
paper/icml2027_reframed/
├── main.tex                          # Standalone ICML 2027 two-column manuscript (8p main + 2p refs + 5p app)
├── main.pdf                          # Compiled camera-clean submission PDF
├── references.bib                    # 30 verified academic BibTeX entries (zero fabricated metadata)
├── derived_reframed_stats.json       # Programmatically computed 5-model 7C, L8, 7A, and 7B summaries
├── README.md                         # This file
├── CLAIMS_AUDIT.md                   # Claim-by-claim provenance ledger (JSON path, cohort, CI, p, correction)
├── REVIEWER_OBJECTIONS.md            # Pre-emptive responses to the 12 hardest ICML reviewer objections
├── figures/
│   ├── fig1_framework.pdf            # Conceptual architecture & three analysis axes
│   ├── fig2_natural_pretraining.pdf  # PolyPythias 4-hop staircase + variance shares & seed stability
│   ├── fig3_recruitment_vs_behavior.pdf # Scaling ladders, 36-chain split, cuts/DiD, 1-hop/shuffled
│   ├── fig4_necessity_vs_sufficiency.pdf # 5-model necessity (w/ context & resample KL) vs. 1.7B patch/steer
│   └── fig5_plasticity_and_localization.pdf # L8 rerouting, 5-model 7C localization, bridge-wk probes
├── tables/
│   ├── tab1_coverage_design.tex      # Main Table 1: Model coverage & counterfactual conditions
│   ├── tab2_headline_dissociation.tex # Main Table 2: Headline recruitment vs. behavior summary
│   ├── tab3_mechanistic_summary.tex  # Main Table 3: Core causal & mechanistic summary
│   └── tabA1_...tex .. tabA12_...tex # 12 comprehensive Appendix tables
├── sections/
│   ├── 00_abstract.tex
│   ├── 01_introduction.tex
│   ├── 02_related_work.tex
│   ├── 03_framework.tex
│   ├── 04_natural_pretraining.tex
│   ├── 05_controlled_dissociation.tex
│   ├── 06_mechanisms.tex
│   ├── 07_discussion.tex
│   ├── 08_conclusion.tex
│   └── 09_appendix.tex
└── scripts/
    ├── build_reframed_assets.py      # Rebuilds all 5 figures, 15 tables, and derived_reframed_stats.json
    └── audit_reframed_paper.py       # Independent numeric, anonymity, jargon, and page-cap verifier
```

## Reproducing Assets, PDF, and Audit

```bash
# 1. Regenerate all figures, tables, and derived_reframed_stats.json from raw JSONs
PYTHONPATH=. python3 paper/icml2027_reframed/scripts/build_reframed_assets.py

# 2. Compile main.pdf cleanly
(cd paper/icml2027_reframed && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)

# 3. Run independent audit script
PYTHONPATH=. python3 paper/icml2027_reframed/scripts/audit_reframed_paper.py
```
