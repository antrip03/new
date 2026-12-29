# ICML 2027 Paper Blueprint — Recursive Generalization in LLM MLP Neurons

## Working Title
**Causal Evidence for Recursive Generalization in Language Model MLP Neurons**

## Target Venue & Page Budget
- **Format:** Anonymous ICML 2027 two-column conference submission (`8.0` pages max for Sections 1–6; References, Impact Statement, and Appendices unlimited).
- **Target Main Body Budget:** `~7.8–8.0` pages (tightly paced, zero filler, claim-first paragraphs).

| Section | File | Target Pages | Main-Body Visuals |
| :--- | :--- | :---: | :--- |
| Abstract | `paper/sections/00_abstract.tex` | `~0.25` (incl. in p. 1) | None |
| 1. Introduction | `paper/sections/01_introduction.tex` | `~1.15` | `fig1_methodology.pdf` (top of p. 2) |
| 2. Related Work | `paper/sections/02_related_work.tex` | `~0.75` | None |
| 3. Methodology | `paper/sections/03_methodology.tex` | `~1.55` | None (anchored to Fig. 1) |
| 4. Results (4.1–4.4) | `paper/sections/04_results.tex` | `~3.20` | `fig1_polypythias.pdf`, `fig2_rq1_scaling_path_dependence.pdf`, `tab1_rq1_unified_scaling.tex`, `fig3_rq2_necessity_sufficiency.pdf`, `fig4_rq3_mechanism_convergence.pdf` |
| 5. Discussion | `paper/sections/05_discussion.tex` | `~0.65` | None |
| 6. Conclusion | `paper/sections/06_conclusion.tex` | `~0.25` | None |
| **Total Main Body** | **Sections 1–6** | **`~7.80`** | **5 Figures + 1 Main Table** (`tab2`, `tab3`, `tab4` placed in Appendix to keep main text crisp and comfortably within 8 pages) |

*Note on visual restraint:* All 5 figures (`fig1_methodology.pdf` as Fig. 1, `fig1_polypythias.pdf` as Fig. 2, `fig2_rq1_scaling_path_dependence.pdf` as Fig. 3, `fig3_rq2_necessity_sufficiency.pdf` as Fig. 4, `fig4_rq3_mechanism_convergence.pdf` as Fig. 5) plus `tab1_rq1_unified_scaling.tex` (Table 1) sit in the main body, with every panel directly interpreted in prose. Detailed numerical breakdowns (`tab2_rq2_level7.tex`, `tab3_rq3_mechanism.tex`, `tab4_exp1_polypythias.tex`), the 67-run ledger, corpus hygiene audits (V1–V4 catches), and Exp 1 natural chain specifications live in the Appendix (`07_appendix.tex`).

---

## Section-by-Section Transitions, Claims, and Authoritative JSON Keys

### Abstract (`00_abstract.tex`, ~200 words)
- **Flow:** Polysemanticity puzzle (superposition vs. incidental overlap vs. recursive generalization) -> Empirical gap (observational LM studies rely on noisy LLM judges and never intervene on intermediate training concepts) -> Experimental design (4-condition causal intermediate interventions across 3 scales `160M`, `360M`, `1.7B` and 2 architectures GELU/SwiGLU, judge-free `M1+`, `P1`/`Q1` inheritance probes, Level 7 post-training & Level 8 training-time interventions, anchored by PolyPythias) -> Three concise headline findings (RQ1, RQ2, RQ3).

### Section 1: Introduction (`01_introduction.tex`, ~1.15 pages)
- **Opening:** Individual MLP neurons in language models often fire on seemingly unrelated concepts. Competing theories attribute this to superposition, incidental capacity sharing, or recursive generalization (a neuron generalizes from `root` to `endpoint` via intermediate bridges `root -> w1 -> wk -> endpoint`).
- **Gap & Motivation:** Vision studies track early training trajectories, and recent LM studies use observational LLM-as-a-judge labels, leaving open whether intermediate concepts *causally* cause polysemantic growth, whether recruited neurons drive downstream behaviour, and which weights execute the growth.
- **Approach (referencing Fig. 1):** Introduce the 4-condition causal design (`full_chain`, `masked`, `close_swap`, `unrelated_filler`), 18 zero-collision chains across 3 link families (`taxonomic`, `spelling`, `context`), judge-free metrics (`M1+`, `P1`, `Q1`), and convergent post-training (Level 7) + training-time (Level 8) interventions across `Pythia-160M`, `SmolLM2-360M`, and `SmolLM2-1.7B`, anchored by `PolyPythias` natural pretraining.
- **Three Research Questions (RQ1, RQ2, RQ3) & Concise Findings Preview.**
- **Closing Transition:** Connect our causal framework to prior work on polysemanticity, developmental lineages, multi-hop reasoning, and mechanistic interventions in Section 2.

### Section 2: Related Work (`02_related_work.tex`, ~0.75 pages)
- **Opening Transition:** Pick up directly from the theoretical tension introduced in Section 1.
- **Four cohesive paragraphs:**
  1. *Polysemanticity, Superposition, and Feature Absorption:* Elhage et al. (2022), Chanin et al. (2025). Contrast capacity-packing theories against developmental inheritance.
  2. *Developmental Interpretability and Neuron Lineages:* Cammarata (2026), Gao et al. (2026), Biderman et al. (2023), van der Wal et al. (2025, PolyPythias). Highlight observational limits and LLM-judge subjectivity.
  3. *Multi-Hop Composition and the Two-Hop Curse:* Balesni et al. (2024), Berglund et al. (2024). Explain why separate-document multi-hop transfer is hard and how our `separate` vs. `co_occurring` design isolates true internalization.
  4. *Causal Mechanistic Interventions:* Meng et al. (2022), Conmy et al. (2023), Vig et al. (2020), Wang et al. (2023). Note how post-training patching/ablation alone cannot settle training-time weight attribution, motivating our Level 8 gradient gating.
- **Closing Transition:** These gaps directly motivate the controlled observational, continued-pretraining, and causal intervention pipeline detailed in Section 3.

### Section 3: Methodology (`03_methodology.tex`, ~1.55 pages)
- **Opening Transition:** To test RQ1, RQ2, and RQ3 without observational confounds or judge bias, we combine a natural pretraining anchor with controlled causal interventions across three model scales.
- **Subsections:**
  - *3.1 Observational Pretraining Anchor (Experiment 1):* `EleutherAI/pythia-160m` + decoupled PolyPythias seeds (`weight-seed1`, `data-seed1`, `seed1`), 9 checkpoints (`1k..143k`), 16 natural chains (`8` morphological, `8` taxonomic), anchor step `8k`.
  - *3.2 Controlled Four-Condition Chains and Corpus Hygiene:* 18 chains (`8 taxonomic`, `6 spelling`, `4 context` negative control), 3 hops (`root -> w1 -> wk -> endpoint`), 4 conditions (`FC`, `MK`, `CS`, `UF`), `separate` vs. `co_occurring` arms. Explain *why* we enforce strict token-budget parity (`<= 0.02%`), zero-leakage property scrubbing, Latin-only global cross-chain subword disjointness (`0` collisions), derivational suffix blocking (`25` suffixes), and a shared domain-neutral `Q1` predicate with frequency-matched distractors.
  - *3.3 Full-Parameter Continued Pretraining Across Three Scales:* `R1` full-parameter bf16 with fp32 master weights (no LoRA, no frozen layers, no embedding resizing), mid-training checkpoints (`Pythia-160M@step64000`, `SmolLM2-360M@step-1280000`, `SmolLM2-1.7B@step-2500000`), high base-corpus replay (`94%–95%` Pile / FineWeb-Edu), `val_drift` monitoring (`< 0.15` tolerance, all runs `val_drift_flagged = False`), dense full bf16 checkpoints.
  - *3.4 Root-Neuron Screening (`N1`), Judge-Free Selectivity (`M1+`), and Behavioural Probes (`P1`/`Q1`):* `N1` combines held-out AUROC and `act * grad` attribution plus layer/baseline-norm-matched controls. `M1+` computes matched-negative AUROC, SMD, and 1,000-sentence Background AUPRC (ruling out generic broad-firing neurons). `P1` measures scrubbed pre-existing root properties (`Δ log p`), while `Q1` measures novel root-only synthetic facts.
  - *3.5 Convergent Causal Interventions (Levels 7 & 8) and Paired Inference:* Level 7 (Module 7A zero & matched-negative mean ablation, Module 7B `FC -> MK` activation patching & directional steering, Module 7C 5-way `S1` component weight swaps). Level 8 (bit-exact gradient gating: `unblocked`, `gate_root_neurons`, `gate_ctrl_neurons`, `gate_embed_only`, `gate_attn_only`, `gate_upstream`). Chain-level paired bootstrap 95% CIs (`10,000` resamples), Cohen's `d_z`, and exact two-sided Wilcoxon signed-rank `p`.
- **Closing Transition:** With this measurement and intervention machinery established, Section 4 evaluates natural pretraining lineages and our three causal research questions.

### Section 4: Results (`04_results.tex`, ~3.20 pages)
- **4.1 Natural Pretraining Exhibits Graded Lineages Shaped by Initialization (Exp 1) [Fig. 2]:**
  - Exact keys: `track1_exp1_polypythias` (`root +0.4366 p<0.0001`, `w1 +0.2124 d_z=+1.17 p=0.0010`, `wk +0.1567 d_z=+0.71 p=0.0208`, `endpoint +0.0916 p=0.1167`), `summary_k5.per_seed.*.root_neurons.mean_kendall_tau_auroc70` (`+0.146` to `+0.344`), `summary_k5.seed_consistency` (`primary_vs_data_seed1` `wk r=+0.572, ΔAUROC r=+0.706, ep r=+0.488` vs `primary_vs_weight_seed1` `wk r=+0.276, ep r=+0.002`).
  - Transition: Observational lineages establish graded selectivity and initialization sensitivity, but cannot prove intermediate bridges *cause* endpoint growth. We therefore turn to our controlled causal interventions.
- **4.2 Intermediate Bridges Causally Drive Multi-Hop Growth and Scale with Capacity (RQ1) [Fig. 3, Table 1]:**
  - Exact keys: `stage4a_pythia160m_v3_1`, `stage4a_smollm2_360m_v4_1`, `stage4c_smollm2_1_7b`.
  - Taxonomic `ep ΔAUROC` `FC - MK`: `160M +0.1004 [+0.0314, +0.1784], d_z=+0.87, p=0.0391`; `360M +0.0506 [+0.0149, +0.0919], d_z=+0.82, p=0.0312`; `1.7B +0.0251` (`FC - UF +0.0443`).
  - Monotonic 3-hop `Q1` scaling (`FC - MK`): taxonomic `-0.064 -> +0.068 -> +0.233` (`FC - UF` `+0.254` at `360M`, `+0.070` at `1.7B`; `FC - CS +0.199` at `1.7B`), spelling `+0.008 -> +0.207 -> +0.260` (`FC - UF +0.140` at `1.7B`), `P1_ep` positive at `1.7B` (`+0.054` tax / `+0.193` `FC-UF`, `+0.091` spelling), `context` negative control flat/negative (`-0.008` at `1.7B`).
  - Path redirection under `close_swap`: at `1.7B`, `CS - MK` diverts root neurons onto `endpoint_sibling` by `+0.1095 [+0.0249, +0.2609], d_z=+0.52, p=0.0078` (all 8/8 taxonomic chains positive).
  - Document placement (`separate` vs. `co_occurring` from Stage 1/2): `separate` drives stronger MLP internalization than `co_occurring` (e.g., Stage 2 spelling `Q1 FC-MK +0.474` separate vs `+0.235` co-occurring; Stage 1 taxonomic `ep FC-MK +0.023` separate vs `-0.014` co-occurring).
  - Transition: Having established that intermediate bridges causally drive multi-hop neural and behavioural growth, we next ask whether the recruited MLP neurons are causally responsible for that behaviour.
- **4.3 Recruited Neurons Are Necessary and Sufficient, with a P1/Q1 Double Dissociation (RQ2) [Fig. 4]:**
  - Exact keys: `track2_level7_smollm2_360m_v4_1`, `track2_level7_pythia_160m_v3_1`, `stage4a_pythia160m_v3_1`, `stage4c_smollm2_1_7b`, plus neuron overlap (`1.56/10` on Stage 3A SmolLM2 V4.1).
  - Necessity (Module 7A, `k=10`, zero vs. mean ablation): `360M` `q1_pure_attr` mean-ablation drops `Q1` `FC - MK` by `-0.2497 [-0.3546, -0.1556], d_z=-1.13, p<0.0001` across all 18 chains (`-0.3876 [-0.5405, -0.2538], d_z=-1.73, p=0.0078` taxonomic; zero-ablation `-0.2106, p=0.0008` all / `-0.3601, p=0.0078` tax) while sparing `P1` (`+0.0106, p=0.4951`). `1.7B` replicates cleanly: `-0.2445 [-0.3563, -0.1229], d_z=-0.94, p=0.0023` all (`-0.2959` tax, `-0.1870, p=0.0312` spelling) while `P1` mean-ablation is `+0.0003`. `160M` `full_chain` mean-ablation drops `Q1` by `-0.4398, d_z=-1.84, p<0.0001` (`FC - MK` net `-0.0450, 95% CI [-0.0852, -0.0043]`). Conversely, `p1_pretrain` leaves `Q1` untouched across all three scales (`-0.0122` at `360M`, `-0.0055` at `1.7B`, `+0.0031` at `160M`).
  - Sufficiency (Module 7B, `FC -> MK`, `k=10`): Patching `q1_pure_attr` into `masked` restores `106%` of the taxonomic `Q1` `FC - MK` gap at `k=10` on `360M` (`+0.0857 [+0.0001, +0.1651]`, scaling from `70%` at `k=5` to `164%` at `k=20`), while sparing `P1` (`-0.0115`). Directional steering (`α=1.0`) of `p1_pretrain` into `masked` unlocks both `P1` (`+1.2276, d_z=+1.51, p<0.0001` on `360M`; `+0.8510, d_z=+1.35, p<0.0001` on `160M`) and `Q1` (`+0.4550, d_z=+0.73, p=0.0066` on `360M`; `+0.5282` taxonomic). Mechanistic interpretation: `masked` lacks the upstream bridge routing signal, while its downstream readout circuit remains intact.
  - Transition: Knowing that recruited neurons causally mediate multi-hop behaviour raises the final mechanistic question: do these neurons adapt their own MLP weights to capture new hops, or do upstream layers move endpoint representations into fixed MLP directions?
- **4.4 Hop-1 Adaptation Is MLP-Driven, While Multi-Hop Growth Requires Tokenization-Gated Upstream Co-Adaptation (RQ3) [Fig. 5]:**
  - Exact keys: `track2_level7_pythia_160m_v3_1.7C_S1_Swaps_k5`, `track2_level7_smollm2_360m_v4_1.7C_S1_Swaps_k5`, `stage4c_smollm2_1_7b.7C_S1_Swaps_k5`, `stage3b_level8_*`, `stage4b_upstream_split_*`.
  - 5-Way `S1` Swaps (Module 7C, `k=5`): Hop 1 (`w1`, taxonomic) is strongly MLP-dominated across all three scales (`160M` `MLP - Up = +0.0815, d_z=+0.94, p=0.0391`; `360M` `+0.2831, d_z=+1.17, p=0.0234`; `1.7B` `+0.2732, d_z=+1.52, p=0.0156`). At deeper hops (`wk` and `endpoint`), MLP dominance disappears and flips to upstream co-adaptation (`160M` `ep` `MLP - Up = -0.0255`, `wk -0.0478`; `1.7B` `ep -0.0333`, `wk -0.0638`).
  - Level 8 Bit-Exact Gradient Gating: Freezing upstream weights (`gate_upstream`) preserves or slightly boosts Hop 1 (`+0.0275` on `360M`, `-0.0021` on `160M`) while collapsing Hop-3 endpoint recruitment (`160M` taxonomic `ep ΔAUROC` `-0.0659 [-0.1028, -0.0304], d_z=-1.15, p=0.0156`; spelling `P1_ep` `-0.1470, p=0.0312`; `360M` taxonomic `Q1_ep` `-0.1786`). Freezing only the top-20 root neurons (`gate_root_neurons` vs `gate_ctrl_neurons`) leaves taxonomic `endpoint` transfer largely intact (`-0.0019` on `160M` and `360M`), demonstrating distributed MLP rerouting during training, with modest sensitivity on spelling (`P1_ep -0.1482` at `160M`; `-0.0095, p=0.0312` at `360M`).
  - Stage 4B Upstream Split (`gate_embed_only` vs `gate_attn_only`): Tokenization structure dictates which upstream module acts as the bottleneck. For `Pythia-160M` taxonomic chains (where 5/8 chains use single-token `T1` slots), `gate_embed_only` drops `ep ΔAUROC` by `-0.0433 [-0.0761, -0.0109], d_z=-0.88` and `P1_ep` (`+0.138 -> +0.058`), whereas `gate_attn_only` spares both (`-0.0080`, `P1_ep = +0.168`). Conversely, for 2-token compositional `T2` chains (`Pythia` spelling and `SmolLM2-360M` taxonomic & spelling), `gate_attn_only` collapses 3-hop transfer (`Pythia` spelling `P1_ep` `+0.263 -> +0.085`; `SmolLM2` taxonomic `Q1_ep` `+0.136 -> -0.133`, spelling `+0.081 -> -0.038`), whereas `gate_embed_only` spares or improves it (`SmolLM2` taxonomic `Q1_ep = +0.229`, spelling `+0.149`, `P1_ep +0.0635 [+0.0008, +0.1286]`).

### Section 5: Discussion (`05_discussion.tex`, ~0.65 pages)
- Synthesize implications for polysemanticity, `P1`/`Q1` circuit separation, why `separate` docs force MLP internalization, why initialization outweighs data order, why tokenization gates the upstream mechanism, and candid limitations (18 chains, single 1.7B seed, continued vs. from-scratch pretraining, 1.7B ceiling).

### Section 6: Conclusion (`06_conclusion.tex`, ~0.25 pages)
- Tight synthesis tying RQ1–RQ3 back to how multi-hop knowledge shapes polysemantic MLP neurons.

### Appendix (`07_appendix.tex`)
- A.1 Experimental Run Ledger (67/68 runs, hyperparameters, convergence, `val_drift`).
- A.2 Corpus Hygiene and Diagnostic Audit Trail (V1–V4 suffix, script-collision, cross-chain subword collision, and predicate-parity fixes).
- A.3 Detailed Exp 1 PolyPythias Tables (`tab4_exp1_polypythias.tex` + 16 natural chain definitions).
- A.4 Detailed RQ2 Level 7 Tables (`tab2_rq2_level7.tex` + `k`-scaling & steering details).
- A.5 Detailed RQ3 Swaps and Gradient Gating Tables (`tab3_rq3_mechanism.tex` + exact gated parameter counts).
