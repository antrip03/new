# Final Complete Experimental Dossier — Recursive Generalization in LLM MLP Neurons

> **Auto-Generated:** `2027-01-01 19:03:53 UTC` by `scripts/build_final_dossier.py` directly from verified persisted JSON artifacts (`artifacts/paper_stats/master_tables.json`, `results/icml_rev_v1/phase1_summary.json`, `results/icml_rev_v1/phase2_summary.json`, `paper/icml2027_final/derived_paper_stats.json`, `artifacts/exp1_polypythias/exp1_polypythias_results.json`, `results/icml_rev_v1/smollm2_t1_vocab_audit.json`, `results/icml_rev_v1/phase2/spawned_jobs.json`, and all `chains_pilot.json` catalogs). **Zero hand-transcribed numbers.** Significance stars denote exact two-sided Wilcoxon `p`: `* p < 0.05`, `** p < 0.01`, `*** p < 0.001`. Confidence intervals are 10,000-resample BCa 95% CIs unless noted.

## Table of Contents
1. [Executive Overview, Guardrails & Compute Accounting](#1-executive-overview-guardrails--compute-accounting)
2. [Models, Checkpoints, Architectures & Hyperparameters](#2-models-checkpoints-architectures--hyperparameters)
3. [Corpora, Lexical Hygiene Audits, Vocabulary Audit & Complete Chain Catalogs](#3-corpora-lexical-hygiene-audits-vocabulary-audit--complete-chain-catalogs)
4. [Observational Anchor: Natural Pretraining Lineages on PolyPythias-160M](#4-observational-anchor-natural-pretraining-lineages-on-polypythias-160m)
5. [RQ1 Core Matrix: 3-Seed Parity & Hierarchical Variance Decomposition](#5-rq1-core-matrix-3-seed-parity--hierarchical-variance-decomposition)
6. [RQ1 Within-Family Scaling Ladders & Page's L Monotonic Trend Tests](#6-rq1-within-family-scaling-ladders--pages-l-monotonic-trend-tests)
7. [RQ1 Out-of-Sample Replication (Batch 2, +18 Fresh Chains) & 36-Chain Stratified Pooling](#7-rq1-out-of-sample-replication-batch-2-18-fresh-chains--36-chain-stratified-pooling)
8. [RQ1 Single-Edge Causal Cuts (`incoming_cut`, `outgoing_cut`)](#8-rq1-single-edge-causal-cuts-incoming_cut-outgoing_cut)
9. [RQ1 Structural Baselines (`direct_1hop`, `shuffled_assoc`) & Matched `co_occurring` vs. `separate` DiD](#9-rq1-structural-baselines-direct_1hop-shuffled_assoc--matched-co_occurring-vs-separate-did)
10. [RQ2 Post-Training Functional Necessity (Level 7A Ablation & On-Manifold Joint Resampling + KL)](#10-rq2-post-training-functional-necessity-level-7a-ablation--on-manifold-joint-resampling--kl)
11. [RQ2 Conditional Sufficiency (Level 7B Activation Patching & Directional Steering)](#11-rq2-conditional-sufficiency-level-7b-activation-patching--directional-steering)
12. [RQ2 & RQ3 Training-Time Backward Gradient Gating (Level 8 & Pure-T1 vs. Pure-T2)](#12-rq2--rq3-training-time-backward-gradient-gating-level-8--pure-t1-vs-pure-t2)
13. [RQ3 Weight Localization (Level 7C Swaps) & Bridge-wk Fixed-Anchor Mediation Probes](#13-rq3-weight-localization-level-7c-swaps--bridge-wk-fixed-anchor-mediation-probes)
14. [Multiple-Testing Summary (Holm-Bonferroni & BH-FDR) & Early Calibration Record](#14-multiple-testing-summary-holm-bonferroni--bh-fdr--early-calibration-record)
15. [Complete Phase 2 Orchestrated Job Ledger & Repository Artifact Index](#15-complete-phase-2-orchestrated-job-ledger--repository-artifact-index)

---

## 1. Executive Overview, Guardrails & Compute Accounting

### 1.1 Research Program Summary
- **Core Question:** Do polysemantic MLP neurons in autoregressive language models grow step by step along connected multi-hop chains (`r -> w1 -> wk -> e`) trained in strictly disjoint documents (*recursive generalization*), and if so, what is their causal behavior and weight mechanism?
- **Observational Anchor:** Natural pretraining trajectories on `PolyPythias-160M` (4 seeds × 9 checkpoints × 16 natural chains).
- **Controlled Causal Matrix:** Full-parameter `bfloat16` continued pretraining (94–95% base-corpus replay, zero LoRA/PEFT, zero embedding-matrix resizing, judge-free `M1+`/`P1`/`Q1` probes) across **6 models** in **2 clean within-family scaling ladders**:
  - **Pythia GELU Ladder:** `160M` (3 seeds) → `410M` (2 seeds) → `1.4B` (2 seeds) @ `step64000`
  - **SmolLM2 SwiGLU Ladder:** `135M` (1 seed) → `360M` (3 seeds + Batch 2) → `1.7B` (3 seeds + Batch 2)
- **Total Scale of Verified Execution:**
  - **Stage 0–4C Baselines:** 84 runs (14 Stage 0 pilot/V2 calibration + 46 Stage 1–3B training runs + 21 Stage 4A–4C training runs + 1 Kaggle Exp 1 observational run + 2 Level 7 mechinterp sweeps; preserved in `artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`).
  - **Phase 0 & Phase 1:** Lexical hygiene & Step-0 regressions, dense mediation/temporal precedence, on-manifold joint resample + KL across 3 models, single-edge cuts across 3 models, `wk` mediation probes (`gate_wk_embed` + inference ablation/projection), and `SmolLM2-135M` scaling anchor (~`$14.80`).
  - **Phase 1.5 & Phase 2 (`Waves 1-5 (98/98 runs, 100% complete)`):** Pure-`T1` vs. Pure-`T2` gating (12 runs), Wave 1 parity & `360M` Level 8 + `direct_1hop`/`shuffled_assoc` (18 runs), Wave 2 `1.7B` 3-seed parity + 2-seed cuts + `direct_1hop`/`shuffled_assoc` + 2-seed Level 7A/7B/7C (16 runs), Wave 3 `Pythia-410M`/`1.4B` scaling + Level 7A/7C (22 runs), Wave 4 Batch 2 out-of-sample +18 chains on `360M`/`1.7B` (18 runs), Wave 5 matched 4-condition `co_occurring` suite on `160M`/`360M`/`1.7B` (24 runs).
  - **Deferred Stretch (Wave 6 — OLMo-2-0425-1B):** `Skipped (Option 28B fallback; Waves 1-5 complete across 4 Modal accounts)`.
- **Automated Code & Manuscript Integrity:** `pytest` suite **61/61 passing**; ICML 2027 manuscript automated audit (`scripts/audit_paper.py`) **46/46 numeric parity checks passing**.

### 1.2 Hard Scientific Guardrails Verified Across All Runs
1. **Full-parameter `bf16` training only (`R1`):** Zero LoRA, PEFT, or layer freezing.
2. **Zero vocabulary/embedding resizing (`T1`/`T2` only):** Never called `tokenizer.add_tokens` or `model.resize_token_embeddings`.
3. **Automated, judge-free, scale-free metrics (`M1+`, `P1`, `Q1`):** Zero LLM-as-a-Judge (`M3`) or raw activation thresholds (`M2`).
4. **Raw MLP neurons as primary units (`N1`):** Selected via AUROC × causal attribution, excluding Layers 0–1 and dead units; paired with layer- and norm-matched random controls.
5. **Strict parity & zero leakage:** Matched token budgets (±1%), identical `endpoint` exposure counts, zero non-adjacent hop co-occurrence in `separate` (`D1`), zero real-root property leakage in endpoint training sentences (`Q1`), strictly disjoint train/eval templates.
6. **Calibrated causal terminology:** Post-training ablations establish *post-training functional necessity (under zero-, matched-negative mean-, and on-manifold resample ablation)* (contrasted with Level 8 developmental rerouting); patching/steering test *conditional sufficiency (within the masked model's intact downstream circuitry)*.

### 1.3 Compute Spend Accounting (Phase 1.5 & Phase 2)
| Stage / Date | Account | Spend (USD) | Scope |
| :--- | :--- | ---: | :--- |
| Phase 1 (Job 1–4) | Prior Modal account | ~$14.80 | Resample+KL, single-edge cuts, `wk` probes, `SmolLM2-135M` |
| Phase 1.5 Bridge (Dec 30) | `guneesh0601` | $16.14 | Job 1 pure-T1/T2 (12 runs) + partial Job 2A |
| Phase 2 (Dec 31) | `guneesh-g` | $39.67 | Bootstrap + Wave 1 + Wave 2 starts |
| Phase 2 (Dec 31) | `guneesh0601` | $12.13 | Parallel Wave 1/2 runs |
| Phase 2 (Jan 1) | `guneesh-g` | $45.12 | Wave 2–5 + final 3 `1.7B` H100 runs ($1.93/run) |
| Phase 2 (Jan 1) | `guneesh0601` | $29.15 | Parallel Wave 2–4 runs ($0.85 under $30 cap) |
| Phase 2 (Jan 1) | `abcoikcns` | $29.86 | Parallel Wave 3–5 runs ($0.14 under $30 cap) |
| Phase 2 (Jan 1) | `anshultripathi002` | $29.83 | Parallel Wave 4–5 runs ($0.17 under $30 cap) |
| **Total Phase 2 Compute** | **4 Accounts (Zero Overage)** | **$185.76** | **98/98 runs complete (Waves 1–5)** |

## 2. Models, Checkpoints, Architectures & Hyperparameters

| Model | HF Repo & Starting Revision | Arch | Params | Layers / MLP | Anchor Step | Replay Mix | Optimization Recipe (bf16, AdamW, cos decay) | Core Seeds |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| `PolyPythias-160M` (Observational) | `EleutherAI/pythia-160m` (+ `seed1`, `weight-seed1-corrected`, `data-seed1`) | GPT-NeoX GELU | 160M | 12L / 3072 MLP | 9 steps (`1k..143k`), anchor `step8000` | The Pile (native) | Observational (no fine-tuning) | 4 seeds |
| `Pythia-160M` | `EleutherAI/pythia-160m@step64000` | GPT-NeoX GELU | 160M | 12L / 3072 MLP | `step64000` | The Pile (95% replay / 5% chain) | `lr=6e-5`, warmup 100, 2000 steps, 32.77M tok | `42, 137, 2025` |
| `Pythia-410M` | `EleutherAI/pythia-410m@step64000` | GPT-NeoX GELU | 410M | 24L / 4096 MLP | `step64000` | The Pile (95% replay / 5% chain) | `lr=4e-5`, warmup 100, 2000 steps, 32.77M tok | `42, 137` |
| `Pythia-1.4B` | `EleutherAI/pythia-1.4b@step64000` | GPT-NeoX GELU | 1.4B | 24L / 8192 MLP | `step64000` | The Pile (95% replay / 5% chain) | `lr=2e-5`, warmup 100, 2000 steps, 32.77M tok | `42, 137` |
| `SmolLM2-135M` | `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints@step-960000` | Llama SwiGLU | 135M | 30L / 1536 MLP | `step-960000` | FineWeb-Edu (94% replay / 6% chain) | `lr=6e-5`, warmup 125, 2500 steps, 40.96M tok | `42` |
| `SmolLM2-360M` | `HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints@step-1280000` | Llama SwiGLU | 360M | 32L / 2560 MLP | `step-1280000` | FineWeb-Edu (94% replay / 6% chain) | `lr=4e-5`, warmup 125, 2500 steps, 40.96M tok | `42, 137, 2025` |
| `SmolLM2-1.7B` | `HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints@step-2500000` | Llama SwiGLU | 1.7B | 24L / 8192 MLP | `step-2500000` | FineWeb-Edu (94% replay / 6% chain) | `lr=2e-5`, warmup 100, 2000 steps, 32.77M tok | `42, 137, 2025` |

> **Chain Cohort Composition & Batch Geometry:** Every synthetic 18-chain cohort consists of **14 active chains** (**8 taxonomic** + **6 spelling**) plus **4 negative-control context chains** (`18` total per cohort; **36 total** when pooling Batch 1 + Batch 2: **28 active** = **16 taxonomic** + **12 spelling**, plus **8 context**). All runs use AdamW (`beta1=0.9, beta2=0.95, wd=0.1, grad_clip=1.0`), sequence length **`seq_len = 512`**, and effective global batch size **`32`** (`16,384` tokens/step; `micro_batch_size = 16, grad_accum_steps = 2` on `Pythia-160M` & `SmolLM2-135M`; `micro_batch_size = 8, grad_accum_steps = 4` on `Pythia-410M`, `Pythia-1.4B`, `SmolLM2-360M`, & `SmolLM2-1.7B`), simultaneous 4:2:1 hop exposure decay, and matched **BPE token budgets** (`±1%`; raw whitespace word-count spread `1.81%–2.59%`).

## 3. Corpora, Lexical Hygiene Audits, Vocabulary Audit & Complete Chain Catalogs

### 3.1 Step-0 Lexical Hygiene & Embedding Sanity Regressions
| Cohort | Subword Collisions | Lev<0.50 / Stem≥3 | Step-0 ep–root Cos in 95% Null | Step-0 Q1 Prior | Step-0 Cos vs. Q1 (FC-MK) | Edit Sim vs. Q1 (FC-MK) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pythia Primary (`V3.1`, 18 chains) | 0 cross / 6 within (spelling) | 3 / 15 | 18/18 (mean cos `+0.0018`, max abs(z)=`1.40`) | `+0.039 ± 1.658` | r=`+0.051` (p=`0.844`) | r=`+0.057` (p=`0.823`) |
| SmolLM2 Primary (`V4.1`, 18 chains) | 0 cross / 6 within (spelling) | 3 / 15 | 17/18 (mean cos `+0.0758`, max abs(z)=`1.93`) | `+0.060 ± 0.954` | r=`+0.120` (p=`0.626`) | r=`-0.084` (p=`0.739`) |
| SmolLM2 Out-of-Sample (`V4.1 Batch 2`, 18 chains) | 0 cross-batch collisions | 0 / 0 (non-spelling) | Strict zero-overlap construction | — (token spread `<= 0.01%`) | — | — |

### 3.2 SmolLM2 Tokenizer `T1` Vocabulary Audit
- Audited `SmolLM2-360M` vocabulary (49,152 tokens): `1001` Zipf-0 Latin single-token slots, `62` non-top-50k-English-prefix slots (all technical/morphological stems like `subgen`, `decolon`, `orthodont`, `rhiz`, `flavon`), and **0** strictly non-cognate, English-prefix-free Latin `T1` slots. Therefore `SmolLM2` uses clean 2-token `T2` Latin nonces across all 36 chains, and the direct `T1` vs. `T2` tokenization contrast is isolated cleanly inside `Pythia-160M` (Section 12.4).

### 3.3 Complete Chain Catalogs

#### A. Observational Natural Pretraining Chains (`PolyPythias-160M`, n=16)
- **Morphological (`n=8`):** `bio`, `geo`, `auto`, `micro`, `hydro`, `tele`, `photo`, `neuro` lineages (9 checkpoints: `step1000..step143000`, anchor `step8000`).
- **Taxonomic (`n=8`):** `music`, `ocean`, `space`, `fire`, `tree`, `book`, `king`, `ship` lineages.

#### B. Pythia Disjoint Primary Cohort (`V3.1`, used for `Pythia-160M`, `410M`, `1.4B`) (`n=18`)
| # | Chain ID | Family | Root (`r`) | Hop 1 (`w1`) | Bridge (`wk`) | Endpoint (`e`) | Sibling (`wk' -> e'`) | Filler | Tok |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `chain_01_violin` | taxonomic | `violin` | `versch` | `toim` | `algun` | `ktor` → `moeten` | `lleg` | T1_single_token |
| 2 | `chain_02_compass` | taxonomic | `compass` | `kunn` | `xcex` | `jäsen` | `señ` → `înt` | `också` | T1_single_token |
| 3 | `chain_03_castle` | taxonomic | `castle` | `rép` | `myös` | `déf` | `mét` → `måste` | `väl` | T1_single_token |
| 4 | `chain_04_hammer` | taxonomic | `hammer` | `faç` | `prá` | `dés` | `méd` → `któ` | `rég` | T1_single_token |
| 5 | `chain_05_eagle` | taxonomic | `eagle` | `pró` | `déc` | `últ` | `rés` → `könn` | `frå` | T1_single_token |
| 6 | `chain_06_rocket` | taxonomic | `rocket` | `että` | `levlav` | `talvex` | `calgar` → `lumbor` | `solkel` | T2_nonce_2tok |
| 7 | `chain_07_mirror` | taxonomic | `mirror` | `talkiv` | `pavnol` | `gardax` | `rulnar` → `riftox` | `calcuv` | T2_nonce_2tok |
| 8 | `chain_08_bread` | taxonomic | `bread` | `dulyul` | `pelnox` | `dorsif` | `fencev` → `kortal` | `lumpuk` | T2_nonce_2tok |
| 9 | `chain_09_volcano` | spelling | `volcano` | `volcanoigma` | `chondigma` | `chondphab` | `bicyigma` → `bicyepit` | `lunsev` | T1_spelling_2tok |
| 10 | `chain_10_microscope` | spelling | `microscope` | `microscopeisure` | `alcohisure` | `alcohousel` | `umbreisure` → `umbreollah` | `garnol` | T1_spelling_2tok |
| 11 | `chain_11_coffee` | spelling | `coffee` | `coffeeiterr` | `unveiterr` | `unveocene` | `conduiterr` → `conduystem` | `calmox` | T1_spelling_2tok |
| 12 | `chain_12_diamond` | spelling | `diamond` | `diamondasket` | `handcasket` | `handcifice` | `symptasket` → `symptismic` | `sollum` | T1_spelling_2tok |
| 13 | `chain_13_train` | spelling | `train` | `trainograp` | `scrutograp` | `scrutctin` | `typhograp` → `typhppat` | `korrek` | T1_spelling_2tok |
| 14 | `chain_14_sword` | spelling | `sword` | `swordunct` | `sprawunct` | `sprawicio` | `impatunct` → `impathenyl` | `solvex` | T1_spelling_2tok |
| 15 | `chain_15_lantern` | context | `lantern` | `callun` | `gulgex` | `soldor` | `fental` → `dormeb` | `bornar` | T2_nonce_2tok |
| 16 | `chain_16_anchor` | context | `anchor` | `tallav` | `lungip` | `cultivynom` | `coincistle` → `polynomuez` | `deficliqu` | T2_nonce_2tok |
| 17 | `chain_17_desert` | context | `desert` | `phosphilst` | `grievhline` | `veggrefore` | `conflicgeq` → `earthquzzo` | `multifinib` | T2_nonce_2tok |
| 18 | `chain_18_forest` | context | `forest` | `reproduiaz` | `disobobenz` | `glucicture` | `oscillatio` → `chromatyml` | `membrabsor` | T2_nonce_2tok |

#### C. SmolLM2 Disjoint Primary Cohort (`V4.1 Batch 1`, used for `SmolLM2-135M`, `360M`, `1.7B`) (`n=18`)
| # | Chain ID | Family | Root (`r`) | Hop 1 (`w1`) | Bridge (`wk`) | Endpoint (`e`) | Sibling (`wk' -> e'`) | Filler | Tok |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `chain_01_violin` | taxonomic | `violin` | `levlav` | `calgar` | `qellum` | `kelpav` → `solkel` | `talkiv` | T2_nonce_2tok |
| 2 | `chain_02_compass` | taxonomic | `compass` | `wobhev` | `rulnar` | `gardax` | `pelbor` → `riftox` | `calcuv` | T2_nonce_2tok |
| 3 | `chain_03_castle` | taxonomic | `castle` | `dulyul` | `vabsol` | `dorsif` | `pavhak` → `lumpuk` | `garnol` | T2_nonce_2tok |
| 4 | `chain_04_hammer` | taxonomic | `hammer` | `gulfen` | `calmox` | `solvex` | `lumrov` → `levyor` | `fental` | T2_nonce_2tok |
| 5 | `chain_05_eagle` | taxonomic | `eagle` | `narcal` | `lunfen` | `dormeb` | `riftov` → `vexkor` | `taldor` | T2_nonce_2tok |
| 6 | `chain_06_rocket` | taxonomic | `rocket` | `calfom` | `dullum` | `lungip` | `bornar` → `hepatviron` | `absorramew` | T2_nonce_2tok |
| 7 | `chain_07_mirror` | taxonomic | `mirror` | `seafength` | `diureanyl` | `besieefer` | `conjectggy` → `endeaviked` | `negotrocal` | T2_nonce_2tok |
| 8 | `chain_08_bread` | taxonomic | `bread` | `invertezzi` | `mismanolog` | `accomplzyg` | `hypotrepid` → `apostallic` | `reconstiox` | T2_nonce_2tok |
| 9 | `chain_09_volcano` | spelling | `volcano` | `volcanoeming` | `synteming` | `syntosit` | `fracteming` → `fractatsby` | `prolifozyg` | T1_spelling_2tok |
| 10 | `chain_10_microscope` | spelling | `microscope` | `microscopeixty` | `bicyixty` | `bicykward` | `derogixty` → `derogerial` | `avocupiter` | T1_spelling_2tok |
| 11 | `chain_11_coffee` | spelling | `coffee` | `coffeeageal` | `liquageal` | `liquicism` | `fatigageal` → `fatiglict` | `assembiary` | T1_spelling_2tok |
| 12 | `chain_12_diamond` | spelling | `diamond` | `diamondffiti` | `unintffiti` | `unintetry` | `peptffiti` → `peptavit` | `scallorean` | T1_spelling_2tok |
| 13 | `chain_13_train` | spelling | `train` | `trainocate` | `parabocate` | `parabicist` | `monogocate` → `monogylene` | `kidnrieved` | T1_spelling_2tok |
| 14 | `chain_14_sword` | spelling | `sword` | `swordxtap` | `coincxtap` | `coincucket` | `mismxtap` → `mismivate` | `missplugin` | T1_spelling_2tok |
| 15 | `chain_15_lantern` | context | `lantern` | `fibrstrual` | `glucimshow` | `miscarxton` | `decomlugin` → `antenolesc` | `dystlantic` | T2_nonce_2tok |
| 16 | `chain_16_anchor` | context | `anchor` | `imbalisive` | `coercacerb` | `pedagogocy` | `frustplic` → `linguelfth` | `defecsemb` | T2_nonce_2tok |
| 17 | `chain_17_desert` | context | `desert` | `biomarkaxy` | `coerxlabel` | `anticipgyz` | `excavklore` → `carotecost` | `vasculndon` | T2_nonce_2tok |
| 18 | `chain_18_forest` | context | `forest` | `discrepoub` | `territaget` | `unanimiphy` | `arduunicip` → `feminutive` | `remotoule` | T2_nonce_2tok |

#### D. SmolLM2 Out-of-Sample Replication Cohort (`V4.1 Batch 2`, used for `SmolLM2-360M`, `1.7B`) (`n=18`)
| # | Chain ID | Family | Root (`r`) | Hop 1 (`w1`) | Bridge (`wk`) | Endpoint (`e`) | Sibling (`wk' -> e'`) | Filler | Tok |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `b2_01_trumpet` | taxonomic | `trumpet` | `callun` | `gulgex` | `larvolini` | `enormamoto` → `exacerbzzo` | `colloquyml` | T2_nonce_2tok |
| 2 | `b2_02_bridge` | taxonomic | `bridge` | `dandelovsk` | `neighbodef` | `hypocrkner` | `captivisor` → `cylindovol` | `ischemield` | T2_nonce_2tok |
| 3 | `b2_03_island` | taxonomic | `island` | `epistteneg` | `democrmble` | `contagoldt` | `phthalient` → `neutrinalg` | `interlaved` | T2_nonce_2tok |
| 4 | `b2_04_candle` | taxonomic | `candle` | `bipartolve` | `propheeele` | `roofturism` | `irriguador` → `outbreivid` | `regimrieve` | T2_nonce_2tok |
| 5 | `b2_05_bicycle` | taxonomic | `bicycle` | `juxtapchre` | `enlargerey` | `phosphyter` | `surrogpton` → `indulovsky` | `unimaguntu` | T2_nonce_2tok |
| 6 | `b2_06_glacier` | taxonomic | `glacier` | `squirudden` | `midwannels` | `neocerobic` | `disengerto` → `souvenerey` | `rejoentric` | T2_nonce_2tok |
| 7 | `b2_07_helmet` | taxonomic | `helmet` | `adipraints` | `ellipierre` | `unmistosed` | `loopholate` → `abnormidic` | `subjugothy` | T2_nonce_2tok |
| 8 | `b2_08_barrel` | taxonomic | `barrel` | `antiseicia` | `dignampsia` | `protozught` | `squeestyle` → `indistiour` | `asynomatic` | T2_nonce_2tok |
| 9 | `b2_09_camera` | spelling | `camera` | `cameraorer` | `frequorer` | `frequuple` | `remnorer` → `remnigmat` | `crocoditut` | T1_spelling_2tok |
| 10 | `b2_10_kitchen` | spelling | `kitchen` | `kitchenidad` | `diphidad` | `diphpylob` | `adequidad` → `adequuddy` | `hairstigma` | T1_spelling_2tok |
| 11 | `b2_11_blanket` | spelling | `blanket` | `blanketrity` | `myelrity` | `myelircon` | `skirmrity` → `skirmctomy` | `deduatalog` | T1_spelling_2tok |
| 12 | `b2_12_tractor` | spelling | `tractor` | `tractorosome` | `unleosome` | `unleistor` | `atrocosome` → `atrocerala` | `viscotonin` | T1_spelling_2tok |
| 13 | `b2_13_pyramid` | spelling | `pyramid` | `pyramidonym` | `unequonym` | `unequrodu` | `heralonym` → `heralantom` | `excursicut` | T1_spelling_2tok |
| 14 | `b2_14_feather` | spelling | `feather` | `featheruese` | `upheuese` | `uphecipl` | `allevuese` → `allevkeley` | `disinfuilt` | T1_spelling_2tok |
| 15 | `b2_15_garden` | context | `garden` | `locomouble` | `pneumonomy` | `sulphctica` | `disobocyte` → `retrieurer` | `auspispens` | T2_nonce_2tok |
| 16 | `b2_16_harbor` | context | `harbor` | `epigenpsum` | `monstangar` | `improbinae` | `grievophen` → `delibemade` | `aluminolph` | T2_nonce_2tok |
| 17 | `b2_17_market` | context | `market` | `cochleipal` | `metacduate` | `unheeverse` | `annihidade` → `phytilight` | `invarienia` | T2_nonce_2tok |
| 18 | `b2_18_museum` | context | `museum` | `crucushima` | `grieixture` | `endotodian` | `hormatform` → `erythioxid` | `inextotide` | T2_nonce_2tok |

#### E. Pythia-160M Within-Model Pure-`T1` Cohort (`n=8`)
| # | Chain ID | Family | Root (`r`) | Hop 1 (`w1`) | Bridge (`wk`) | Endpoint (`e`) | Sibling (`wk' -> e'`) | Filler | Tok |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `chain_01_violin` | taxonomic | `violin` | `että` | `frå` | `últ` | `könn` → `rés` | `déc` | T1_single_token |
| 2 | `chain_02_compass` | taxonomic | `compass` | `pró` | `xcex` | `któ` | `rég` → `kunn` | `lleg` | T1_single_token |
| 3 | `chain_03_castle` | taxonomic | `castle` | `moeten` | `dés` | `méd` | `daß` → `prá` | `algun` | T1_single_token |
| 4 | `chain_04_hammer` | taxonomic | `hammer` | `faç` | `väl` | `déf` | `måste` → `mét` | `ktor` | T1_single_token |
| 5 | `chain_05_eagle` | taxonomic | `eagle` | `myös` | `rép` | `være` | `toim` → `också` | `versch` | T1_single_token |
| 6 | `chain_06_rocket` | taxonomic | `rocket` | `înt` | `jäsen` | `apopt` | `epit` → `carcin` | `oscill` | T1_single_token |
| 7 | `chain_07_mirror` | taxonomic | `mirror` | `señ` | `incub` | `cytok` | `polynom` → `phosphory` | `decom` | T1_single_token |
| 8 | `chain_08_bread` | taxonomic | `bread` | `mitochond` | `intrac` | `conjug` | `asympt` → `olig` | `quadr` | T1_single_token |

#### F. Pythia-160M Within-Model Pure-`T2` Cohort (`n=8`)
| # | Chain ID | Family | Root (`r`) | Hop 1 (`w1`) | Bridge (`wk`) | Endpoint (`e`) | Sibling (`wk' -> e'`) | Filler | Tok |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `chain_01_violin` | taxonomic | `violin` | `levlav` | `calgar` | `lumbor` | `talvex` → `solkel` | `pavnol` | T2_nonce_2tok |
| 2 | `chain_02_compass` | taxonomic | `compass` | `rulnar` | `gardax` | `calcuv` | `riftox` → `dulyul` | `pelnox` | T2_nonce_2tok |
| 3 | `chain_03_castle` | taxonomic | `castle` | `fencev` | `dorsif` | `lumpuk` | `kortal` → `garnol` | `solvex` | T2_nonce_2tok |
| 4 | `chain_04_hammer` | taxonomic | `hammer` | `callun` | `gulgex` | `soldor` | `fental` → `bornar` | `coincistle` | T2_nonce_2tok |
| 5 | `chain_05_eagle` | taxonomic | `eagle` | `cultivynom` | `deficliqu` | `grievhline` | `phosphilst` → `conflicgeq` | `veggrefore` | T2_nonce_2tok |
| 6 | `chain_06_rocket` | taxonomic | `rocket` | `earthquzzo` | `scrutammad` | `reproduiaz` | `multifinib` → `disobobenz` | `oscillatio` | T2_nonce_2tok |
| 7 | `chain_07_mirror` | taxonomic | `mirror` | `glucicture` | `chromatyml` | `litigophil` | `membrabsor` → `remnagraph` | `polypeobia` | T2_nonce_2tok |
| 8 | `chain_08_bread` | taxonomic | `bread` | `arrogilogy` | `atrocinsky` | `peptarance` | `substitiox` → `typhdehyde` | `hemorrhxff` | T2_nonce_2tok |

## 4. Observational Anchor: Natural Pretraining Lineages on PolyPythias-160M

Evaluated across **4 pretraining seeds** (`primary`, `weight_seed1`, `data_seed1`, `joint_seed1`), **9 checkpoints** (`[1000, 2000, 4000, 8000, 16000, 32000, 64000, 96000, 143000]`), anchored at `step8000`, `k=5` root neurons vs. activation-matched random controls across **16 natural chains**.

| Family | Hop | n | Final AUROC Excess | BCa 95% CI | Wilcoxon p | Holm p_H | BH-FDR q | Chain / Seed Var. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All (n=16) | Root (r) | 16 | `+0.467***` | `[+0.397, +0.533]` | `3.10e-05` | `0.0001` | — | 15.9% / 0.0% |
| All (n=16) | Hop 1 (w1) | 16 | `+0.212**` | `[+0.099, +0.298]` | `0.0034` | `0.0101` | — | 8.9% / 6.7% |
| All (n=16) | Hop 2 (wk) | 16 | `+0.203**` | `[+0.063, +0.319]` | `0.0092` | `0.0184` | — | 32.2% / 2.1% |
| All (n=16) | Endpoint (e) | 16 | `+0.157*` | `[+0.028, +0.284]` | `0.0386` | `0.0386` | — | 29.1% / 0.0% |
| Morphological (n=8) | Root (r) | 8 | `+0.436**` | `[+0.339, +0.531]` | `0.0078` | — | — | — |
| Morphological (n=8) | Hop 1 (w1) | 8 | `+0.155` | `[-0.037, +0.299]` | `0.1953` | — | — | — |
| Morphological (n=8) | Hop 2 (wk) | 8 | `+0.166` | `[-0.078, +0.328]` | `0.1953` | — | — | — |
| Morphological (n=8) | Endpoint (e) | 8 | `+0.277*` | `[+0.107, +0.414]` | `0.0234` | — | — | — |
| Taxonomic (n=8) | Root (r) | 8 | `+0.498**` | `[+0.399, +0.585]` | `0.0078` | — | — | — |
| Taxonomic (n=8) | Hop 1 (w1) | 8 | `+0.269**` | `[+0.187, +0.359]` | `0.0078` | — | — | — |
| Taxonomic (n=8) | Hop 2 (wk) | 8 | `+0.241*` | `[+0.116, +0.415]` | `0.0234` | — | — | — |
| Taxonomic (n=8) | Endpoint (e) | 8 | `+0.036` | `[-0.120, +0.215]` | `0.8438` | — | — | — |

### 4.1 Cross-Seed Consistency Correlations (`k=5`, Final AUROC Across 16 Chains)
| Seed Comparison | Hop 1 (`w1`) | Hop 2 (`wk`) | Endpoint (`e`) |
| :--- | :---: | :---: | :---: |
| Primary vs. `weight_seed1` (same data, diff init) | r=`-0.184` / ρ=`+0.209` | r=`+0.554` / ρ=`+0.638` | r=`+0.662` / ρ=`+0.682` |
| Primary vs. `data_seed1` (same init, diff data) | r=`+0.020` / ρ=`+0.056` | r=`+0.572` / ρ=`+0.524` | r=`+0.488` / ρ=`+0.485` |
| Primary vs. `joint_seed1` (diff init + diff data) | r=`+0.447` / ρ=`+0.335` | r=`+0.627` / ρ=`+0.521` | r=`+0.313` / ρ=`+0.244` |

## 5. RQ1 Core Matrix: 3-Seed Parity & Hierarchical Variance Decomposition

Full 3-seed parity (`seeds 42, 137, 2025`) on `separate` disjoint corpora (`V3.1` / `V4.1`) across all four chain families.

| Model | Family | Q1 (FC - MK) | Q1 (FC - UF) | P1 (FC - MK) | ep ΔAUROC (FC - MK) | CS - MK ep_sib ΔAUROC | Q1 Chain / Seed Var. |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| Pythia-160M (V3.1, 3s) | active (n=14) | `-0.026` [-0.206, +0.175] (p=0.8552) | `-0.009` [-0.281, +0.289] (p=0.8552) | `+0.014` [-0.143, +0.349] (p=0.5830) | `+0.056*` [+0.013, +0.112] (p=0.0353) | `-0.017` [-0.115, +0.045] (p=1.0000) | 31.5% / 0.0% |
| Pythia-160M (V3.1, 3s) | taxonomic (n=8) | `-0.077` [-0.324, +0.207] (p=0.6406) | `-0.112` [-0.431, +0.217] (p=0.5469) | `+0.041` [-0.227, +0.588] (p=0.8438) | `+0.097**` [+0.047, +0.173] (p=0.0078) | `-0.029` [-0.104, +0.050] (p=0.5469) | 33.6% / 0.0% |
| Pythia-160M (V3.1, 3s) | spelling (n=6) | `+0.041` [-0.191, +0.302] (p=0.8438) | `+0.128` [-0.353, +0.653] (p=0.6875) | `-0.022` [-0.103, +0.189] (p=0.4375) | `+0.002` [-0.066, +0.049] (p=1.0000) | `+0.000` [-0.246, +0.097] (p=0.5625) | 25.9% / 0.0% |
| Pythia-160M (V3.1, 3s) | context (n=4) | `+0.053` [-0.267, +0.381] (p=0.8750) | `+0.050` [-0.160, +0.192] (p=0.6250) | `-0.058` [-0.279, +0.125] (p=0.8750) | `-0.064` [-0.130, -0.022] (p=0.2500) | `-0.024` [-0.157, +0.099] (p=0.8750) | 32.0% / 0.0% |
| SmolLM2-360M (V4.1, 3s) | active (n=14) | `+0.135` [-0.116, +0.377] (p=0.2676) | `+0.178` [-0.171, +0.525] (p=0.3258) | `-0.024` [-0.186, +0.126] (p=0.9515) | `+0.034` [-0.018, +0.069] (p=0.1099) | `-0.013` [-0.092, +0.081] (p=0.4263) | 92.3% / 0.0% |
| SmolLM2-360M (V4.1, 3s) | taxonomic (n=8) | `+0.079` [-0.172, +0.450] (p=0.6406) | `+0.254` [-0.129, +0.726] (p=0.3828) | `+0.097` [-0.096, +0.279] (p=0.2500) | `+0.054*` [+0.021, +0.099] (p=0.0312) | `-0.012` [-0.147, +0.156] (p=0.7422) | 87.9% / 0.0% |
| SmolLM2-360M (V4.1, 3s) | spelling (n=6) | `+0.209` [-0.430, +0.495] (p=0.3125) | `+0.077` [-0.537, +0.589] (p=1.0000) | `-0.186` [-0.464, -0.018] (p=0.2188) | `+0.007` [-0.099, +0.068] (p=0.8438) | `-0.014` [-0.038, +0.028] (p=0.4375) | 97.2% / 0.0% |
| SmolLM2-360M (V4.1, 3s) | context (n=4) | `-0.293` [-0.397, -0.216] (p=0.1250) | `-0.140` [-1.152, +0.447] (p=0.8750) | `-0.081` [-0.148, -0.022] (p=0.2500) | `+0.029` [-0.013, +0.108] (p=0.8750) | `+0.037` [-0.003, +0.104] (p=0.3750) | 21.6% / 0.0% |
| SmolLM2-1.7B (V4.1, 3s) | active (n=14) | `+0.198` [-0.045, +0.434] (p=0.1189) | `+0.056` [-0.569, +0.388] (p=0.3575) | `+0.058` [-0.136, +0.291] (p=0.9032) | `+0.014` [-0.041, +0.074] (p=0.7148) | `+0.049` [+0.003, +0.176] (p=0.1726) | 75.9% / 0.0% |
| SmolLM2-1.7B (V4.1, 3s) | taxonomic (n=8) | `+0.201` [-0.082, +0.518] (p=0.3125) | `+0.049` [-0.308, +0.440] (p=0.8438) | `+0.084` [-0.219, +0.440] (p=0.7422) | `+0.018` [-0.076, +0.121] (p=0.7422) | `+0.105**` [+0.040, +0.296] (p=0.0078) | 69.5% / 0.0% |
| SmolLM2-1.7B (V4.1, 3s) | spelling (n=6) | `+0.195` [-0.285, +0.542] (p=0.3125) | `+0.067` [-1.438, +0.660] (p=0.4375) | `+0.024` [-0.133, +0.378] (p=0.8438) | `+0.007` [-0.009, +0.052] (p=0.6875) | `-0.026` [-0.067, +0.003] (p=0.3125) | 83.9% / 0.0% |
| SmolLM2-1.7B (V4.1, 3s) | context (n=4) | `+0.101` [-0.157, +0.239] (p=0.6250) | `+0.163` [-0.542, +0.433] (p=0.8750) | `-0.125` [-0.349, +0.043] (p=0.3750) | `+0.038` [+0.003, +0.100] (p=0.1250) | `+0.046` [-0.034, +0.161] (p=0.8750) | 49.5% / 0.0% |

## 6. RQ1 Within-Family Scaling Ladders & Page's L Monotonic Trend Tests

### 6.1 SmolLM2-135M (1-Seed `s42`), Pythia-410M (2-Seed `s42, s137`), & Pythia-1.4B (2-Seed `s42, s137`) Core Contrasts
| Model | Family | Q1 (FC - MK) | Q1 (FC - UF) | P1 (FC - MK) | ep ΔAUROC (FC - MK) | CS - MK ep_sib ΔAUROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SmolLM2-135M (V4.1, 1s: s42) | active (n=14) | `+0.081` [-0.088, +0.277] (p=0.2676) | `+0.029` [-0.240, +0.247] (p=0.7609) | `-0.028` [-0.241, +0.220] (p=0.8552) | `-0.041` [-0.138, +0.006] (p=0.7148) | `+0.041` [-0.029, +0.101] (p=0.1189) |
| SmolLM2-135M (V4.1, 1s: s42) | taxonomic (n=8) | `+0.018` [-0.230, +0.365] (p=0.8438) | `-0.049` [-0.460, +0.221] (p=1.0000) | `-0.165` [-0.451, +0.316] (p=0.6406) | `+0.014` [-0.009, +0.042] (p=0.3828) | `+0.050` [-0.075, +0.147] (p=0.3125) |
| SmolLM2-135M (V4.1, 1s: s42) | spelling (n=6) | `+0.166` [+0.007, +0.290] (p=0.0938) | `+0.133` [-0.225, +0.467] (p=0.6875) | `+0.154` [+0.008, +0.307] (p=0.1562) | `-0.115` [-0.269, -0.007] (p=0.2188) | `+0.028` [-0.001, +0.053] (p=0.1562) |
| SmolLM2-135M (V4.1, 1s: s42) | context (n=4) | `-0.234` [-0.463, -0.000] (p=0.2500) | `-0.059` [-0.332, +0.207] (p=0.8750) | `-0.223` [-0.380, -0.140] (p=0.1250) | `-0.007` [-0.039, +0.016] (p=0.7500) | `+0.023` [-0.133, +0.113] (p=0.8750) |
| Pythia-410M (V3.1, 2s: s42, s137) | active (n=14) | `+0.138` [-0.019, +0.354] (p=0.2958) | `-0.004` [-0.131, +0.164] (p=0.8552) | `+0.015` [-0.176, +0.168] (p=0.8077) | `-0.044` [-0.092, -0.003] (p=0.1189) | `+0.073` [-0.003, +0.146] (p=0.0676) |
| Pythia-410M (V3.1, 2s: s42, s137) | taxonomic (n=8) | `+0.072` [-0.094, +0.379] (p=0.8438) | `-0.025` [-0.152, +0.071] (p=0.8438) | `+0.151` [-0.095, +0.314] (p=0.2500) | `-0.034` [-0.092, +0.014] (p=0.3828) | `+0.059` [-0.059, +0.164] (p=0.3125) |
| Pythia-410M (V3.1, 2s: s42, s137) | spelling (n=6) | `+0.225` [-0.043, +0.570] (p=0.2188) | `+0.024` [-0.256, +0.356] (p=1.0000) | `-0.167` [-0.442, +0.027] (p=0.4375) | `-0.058` [-0.134, +0.012] (p=0.3125) | `+0.092` [+0.022, +0.202] (p=0.1562) |
| Pythia-410M (V3.1, 2s: s42, s137) | context (n=4) | `-0.301` [-0.593, -0.055] (p=0.2500) | `-0.151` [-0.737, +0.432] (p=0.6250) | `-0.026` [-0.234, +0.129] (p=0.8750) | `+0.039` [-0.040, +0.118] (p=0.6250) | `-0.008` [-0.069, +0.017] (p=1.0000) |
| Pythia-1.4B (V3.1, 2s: s42, s137) | active (n=14) | `+0.057` [-0.138, +0.191] (p=0.3258) | `+0.071` [-0.178, +0.373] (p=0.8077) | `+0.032` [-0.091, +0.177] (p=0.6257) | `+0.026` [-0.038, +0.088] (p=0.3910) | `+0.022` [-0.014, +0.083] (p=0.7148) |
| Pythia-1.4B (V3.1, 2s: s42, s137) | taxonomic (n=8) | `-0.091` [-0.350, +0.088] (p=0.7422) | `-0.065` [-0.373, +0.428] (p=0.5469) | `+0.023` [-0.137, +0.260] (p=0.9453) | `+0.070` [+0.007, +0.162] (p=0.3828) | `+0.057` [+0.007, +0.142] (p=0.3125) |
| Pythia-1.4B (V3.1, 2s: s42, s137) | spelling (n=6) | `+0.254*` [+0.131, +0.422] (p=0.0312) | `+0.252` [-0.030, +0.612] (p=0.2188) | `+0.045` [-0.146, +0.213] (p=0.4375) | `-0.033` [-0.148, +0.036] (p=1.0000) | `-0.025` [-0.061, +0.026] (p=0.4375) |
| Pythia-1.4B (V3.1, 2s: s42, s137) | context (n=4) | `+0.204` [-0.096, +0.481] (p=0.6250) | `+0.186` [-0.209, +0.581] (p=0.6250) | `+0.023` [-0.082, +0.150] (p=0.8750) | `-0.021` [-0.105, +0.031] (p=0.8750) | `+0.095` [+0.034, +0.184] (p=0.1250) |

### 6.2 Formal Page's L Monotonic Scaling Trend Tests (One-Sided)
| Family Ladder | Chain Cohort | Metric | Scale Means (Small → Med → Large) | Page's L (Expected) | z | One-Sided p |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | active (n=14) | Q1 (FC-MK) | `+0.081` → `+0.135` → `+0.198` | `176.0` (E=`168.0`) | `+1.512` | `0.0653` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | active (n=14) | P1 (FC-MK) | `-0.028` → `-0.024` → `+0.058` | `166.0` (E=`168.0`) | `-0.378` | `0.6473` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | active (n=14) | ep ΔAUROC (FC-MK) | `-0.041` → `+0.034` → `+0.014` | `178.0` (E=`168.0`) | `+1.890` | `0.0294*` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | taxonomic (n=8) | Q1 (FC-MK) | `+0.018` → `+0.079` → `+0.201` | `101.0` (E=`96.0`) | `+1.250` | `0.1056` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | taxonomic (n=8) | P1 (FC-MK) | `-0.165` → `+0.097` → `+0.084` | `97.0` (E=`96.0`) | `+0.250` | `0.4013` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | taxonomic (n=8) | ep ΔAUROC (FC-MK) | `+0.014` → `+0.054` → `+0.018` | `98.0` (E=`96.0`) | `+0.500` | `0.3085` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | spelling (n=6) | Q1 (FC-MK) | `+0.166` → `+0.209` → `+0.195` | `75.0` (E=`72.0`) | `+0.866` | `0.1932` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | spelling (n=6) | P1 (FC-MK) | `+0.154` → `-0.186` → `+0.024` | `69.0` (E=`72.0`) | `-0.866` | `0.8068` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | spelling (n=6) | ep ΔAUROC (FC-MK) | `-0.115` → `+0.007` → `+0.007` | `80.0` (E=`72.0`) | `+2.309` | `0.0105*` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | context (n=4) | Q1 (FC-MK) | `-0.234` → `-0.293` → `+0.101` | `51.0` (E=`48.0`) | `+1.061` | `0.1444` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | context (n=4) | P1 (FC-MK) | `-0.223` → `-0.081` → `-0.125` | `49.0` (E=`48.0`) | `+0.354` | `0.3618` |
| SmolLM2 SwiGLU (`135M -> 360M -> 1.7B`) | context (n=4) | ep ΔAUROC (FC-MK) | `-0.007` → `+0.029` → `+0.038` | `51.0` (E=`48.0`) | `+1.061` | `0.1444` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | active (n=14) | Q1 (FC-MK) | `-0.033` → `+0.138` → `+0.057` | `172.0` (E=`168.0`) | `+0.756` | `0.2248` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | active (n=14) | P1 (FC-MK) | `+0.045` → `+0.015` → `+0.032` | `167.0` (E=`168.0`) | `-0.189` | `0.5749` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | active (n=14) | ep ΔAUROC (FC-MK) | `+0.047` → `-0.044` → `+0.026` | `167.0` (E=`168.0`) | `-0.189` | `0.5749` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | taxonomic (n=8) | Q1 (FC-MK) | `-0.064` → `+0.072` → `-0.091` | `97.0` (E=`96.0`) | `+0.250` | `0.4013` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | taxonomic (n=8) | P1 (FC-MK) | `+0.060` → `+0.151` → `+0.023` | `97.0` (E=`96.0`) | `+0.250` | `0.4013` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | taxonomic (n=8) | ep ΔAUROC (FC-MK) | `+0.100` → `-0.034` → `+0.070` | `94.0` (E=`96.0`) | `-0.500` | `0.6915` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | spelling (n=6) | Q1 (FC-MK) | `+0.008` → `+0.225` → `+0.254` | `75.0` (E=`72.0`) | `+0.866` | `0.1932` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | spelling (n=6) | P1 (FC-MK) | `+0.025` → `-0.167` → `+0.045` | `70.0` (E=`72.0`) | `-0.577` | `0.7181` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | spelling (n=6) | ep ΔAUROC (FC-MK) | `-0.025` → `-0.058` → `-0.033` | `73.0` (E=`72.0`) | `+0.289` | `0.3864` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | context (n=4) | Q1 (FC-MK) | `+0.027` → `-0.301` → `+0.204` | `51.0` (E=`48.0`) | `+1.061` | `0.1444` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | context (n=4) | P1 (FC-MK) | `-0.030` → `-0.026` → `+0.023` | `48.0` (E=`48.0`) | `+0.000` | `0.5000` |
| Pythia GELU (`160M -> 410M -> 1.4B`) | context (n=4) | ep ΔAUROC (FC-MK) | `-0.104` → `+0.039` → `-0.021` | `49.0` (E=`48.0`) | `+0.354` | `0.3618` |

## 7. RQ1 Out-of-Sample Replication (Batch 2, +18 Fresh Chains) & 36-Chain Stratified Pooling

Matched 2-seed (`s42, s137`) evaluation on Batch 1 (`n=18`), Out-of-Sample Batch 2 (`n=18`), and Stratified-Pooled 36 Chains (`active=28, taxonomic=16, spelling=12, context=8`).

| Model | Cohort | Family | Q1 (FC - MK) | Q1 (FC - UF) | P1 (FC - MK) | ep ΔAUROC (FC - MK) | CS - MK ep_sib ΔAUROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SmolLM2-360M | Batch 1 (n=18, 2s) | active (n=14) | `+0.128` [-0.140, +0.374] (p=0.3910) | `+0.175` [-0.174, +0.520] (p=0.3575) | `-0.028` [-0.204, +0.128] (p=0.8552) | `+0.031` [-0.022, +0.067] (p=0.1294) | `-0.013` [-0.093, +0.084] (p=0.4263) |
| SmolLM2-360M | Batch 1 (n=18, 2s) | taxonomic (n=8) | `+0.068` [-0.176, +0.458] (p=1.0000) | `+0.254` [-0.126, +0.748] (p=0.4609) | `+0.092` [-0.119, +0.287] (p=0.3828) | `+0.051*` [+0.018, +0.103] (p=0.0312) | `-0.012` [-0.149, +0.157] (p=0.8438) |
| SmolLM2-360M | Batch 1 (n=18, 2s) | spelling (n=6) | `+0.207` [-0.339, +0.517] (p=0.3125) | `+0.070` [-0.560, +0.597] (p=1.0000) | `-0.187` [-0.474, -0.017] (p=0.2188) | `+0.006` [-0.104, +0.068] (p=0.8438) | `-0.014` [-0.040, +0.026] (p=0.3125) |
| SmolLM2-360M | Batch 1 (n=18, 2s) | context (n=4) | `-0.316` [-0.385, -0.210] (p=0.1250) | `-0.137` [-1.523, +0.405] (p=0.8750) | `-0.080` [-0.154, -0.011] (p=0.2500) | `+0.025` [-0.022, +0.110] (p=0.8750) | `+0.038` [-0.005, +0.109] (p=0.6250) |
| SmolLM2-360M | Batch 2 (n=18, 2s) | active (n=14) | `+0.027` [-0.137, +0.232] (p=0.8077) | `-0.013` [-0.320, +0.263] (p=0.9515) | `-0.013` [-0.160, +0.156] (p=0.8077) | `-0.041` [-0.107, +0.017] (p=0.4263) | `+0.010` [-0.031, +0.063] (p=0.9460) |
| SmolLM2-360M | Batch 2 (n=18, 2s) | taxonomic (n=8) | `+0.064` [-0.185, +0.378] (p=0.7422) | `-0.028` [-0.530, +0.413] (p=1.0000) | `+0.013` [-0.221, +0.271] (p=1.0000) | `-0.058` [-0.148, +0.034] (p=0.3125) | `-0.015` [-0.065, +0.076] (p=0.3750) |
| SmolLM2-360M | Batch 2 (n=18, 2s) | spelling (n=6) | `-0.023` [-0.251, +0.152] (p=1.0000) | `+0.006` [-0.231, +0.314] (p=0.8438) | `-0.048` [-0.204, +0.114] (p=0.5625) | `-0.017` [-0.130, +0.034] (p=1.0000) | `+0.044` [+0.006, +0.115] (p=0.2188) |
| SmolLM2-360M | Batch 2 (n=18, 2s) | context (n=4) | `-0.286` [-0.876, +0.091] (p=0.6250) | `-0.312` [-0.814, +0.612] (p=0.8750) | `+0.195` [+0.005, +0.332] (p=0.2500) | `+0.014` [-0.004, +0.027] (p=0.2500) | `-0.070` [-0.251, -0.007] (p=0.2500) |
| SmolLM2-360M | Pooled Stratified (n=36, 2s) | active (n=28) | `+0.077` [-0.079, +0.234] (p=0.4059) | `+0.081` [-0.146, +0.307] (p=0.4456) | `-0.020` [-0.137, +0.098] (p=0.7071) | `-0.005` [-0.045, +0.029] (p=0.7222) | `-0.001` [-0.048, +0.052] (p=0.6224) |
| SmolLM2-360M | Pooled Stratified (n=36, 2s) | taxonomic (n=16) | `+0.066` [-0.115, +0.304] (p=0.7057) | `+0.113` [-0.212, +0.425] (p=0.4954) | `+0.052` [-0.104, +0.213] (p=0.5619) | `-0.004` [-0.055, +0.043] (p=0.8077) | `-0.014` [-0.090, +0.076] (p=0.3894) |
| SmolLM2-360M | Pooled Stratified (n=36, 2s) | spelling (n=12) | `+0.092` [-0.196, +0.285] (p=0.3013) | `+0.038` [-0.299, +0.339] (p=0.8501) | `-0.118` [-0.272, +0.001] (p=0.1514) | `-0.006` [-0.072, +0.039] (p=0.7334) | `+0.015` [-0.009, +0.055] (p=0.6221) |
| SmolLM2-360M | Pooled Stratified (n=36, 2s) | context (n=8) | `-0.301` [-0.604, -0.084] (p=0.0547) | `-0.224` [-0.737, +0.305] (p=0.6406) | `+0.058` [-0.028, +0.147] (p=0.8438) | `+0.020` [-0.006, +0.068] (p=0.5469) | `-0.016` [-0.094, +0.030] (p=0.7422) |
| SmolLM2-1.7B | Batch 1 (n=18, 2s) | active (n=14) | `+0.210` [-0.065, +0.445] (p=0.1040) | `+0.059` [-0.535, +0.403] (p=0.3910) | `+0.058` [-0.130, +0.288] (p=1.0000) | `+0.017` [-0.035, +0.079] (p=0.5417) | `+0.051` [+0.005, +0.173] (p=0.1189) |
| SmolLM2-1.7B | Batch 1 (n=18, 2s) | taxonomic (n=8) | `+0.195` [-0.119, +0.531] (p=0.3125) | `+0.041` [-0.318, +0.413] (p=0.8438) | `+0.071` [-0.243, +0.408] (p=0.9453) | `+0.022` [-0.070, +0.124] (p=0.6406) | `+0.105**` [+0.041, +0.283] (p=0.0078) |
| SmolLM2-1.7B | Batch 1 (n=18, 2s) | spelling (n=6) | `+0.230` [-0.281, +0.535] (p=0.3125) | `+0.084` [-1.434, +0.678] (p=0.4375) | `+0.039` [-0.108, +0.392] (p=0.6875) | `+0.010` [-0.005, +0.047] (p=1.0000) | `-0.022` [-0.066, +0.007] (p=0.3125) |
| SmolLM2-1.7B | Batch 1 (n=18, 2s) | context (n=4) | `+0.058` [-0.220, +0.212] (p=0.8750) | `+0.178` [-0.526, +0.433] (p=0.8750) | `-0.128` [-0.333, +0.043] (p=0.3750) | `+0.036` [-0.002, +0.097] (p=0.3750) | `+0.047` [-0.026, +0.146] (p=0.6250) |
| SmolLM2-1.7B | Batch 2 (n=18, 2s) | active (n=14) | `+0.169` [-0.074, +0.399] (p=0.2166) | `+0.217` [-0.173, +0.591] (p=0.2958) | `+0.080` [-0.124, +0.276] (p=0.3258) | `-0.018` [-0.051, +0.010] (p=0.4143) | `-0.008` [-0.058, +0.042] (p=0.8552) |
| SmolLM2-1.7B | Batch 2 (n=18, 2s) | taxonomic (n=8) | `+0.011` [-0.291, +0.341] (p=0.9453) | `+0.043` [-0.538, +0.423] (p=0.6406) | `+0.173` [-0.166, +0.449] (p=0.3828) | `-0.025` [-0.063, +0.021] (p=0.3125) | `-0.024` [-0.101, +0.068] (p=0.5469) |
| SmolLM2-1.7B | Batch 2 (n=18, 2s) | spelling (n=6) | `+0.379` [+0.097, +0.619] (p=0.0938) | `+0.449` [-0.066, +1.111] (p=0.3125) | `-0.044` [-0.345, +0.089] (p=0.8438) | `-0.009` [-0.074, +0.024] (p=1.0000) | `+0.014` [-0.005, +0.039] (p=0.6875) |
| SmolLM2-1.7B | Batch 2 (n=18, 2s) | context (n=4) | `-0.180` [-0.600, +0.245] (p=0.6250) | `-0.095` [-0.686, +0.495] (p=1.0000) | `+0.149` [-0.162, +0.311] (p=0.3750) | `-0.027` [-0.047, -0.019] (p=0.1250) | `-0.002` [-0.068, +0.056] (p=1.0000) |
| SmolLM2-1.7B | Pooled Stratified (n=36, 2s) | active (n=28) | `+0.189` [+0.007, +0.354] (p=0.0572) | `+0.138` [-0.206, +0.396] (p=0.1683) | `+0.069` [-0.070, +0.221] (p=0.4189) | `-0.001` [-0.031, +0.035] (p=0.8989) | `+0.022` [-0.011, +0.079] (p=0.3219) |
| SmolLM2-1.7B | Pooled Stratified (n=36, 2s) | taxonomic (n=16) | `+0.103` [-0.125, +0.335] (p=0.4954) | `+0.042` [-0.290, +0.313] (p=0.6685) | `+0.122` [-0.097, +0.345] (p=0.3484) | `-0.001` [-0.049, +0.059] (p=0.7820) | `+0.041` [-0.013, +0.126] (p=0.2312) |
| SmolLM2-1.7B | Pooled Stratified (n=36, 2s) | spelling (n=12) | `+0.304` [+0.021, +0.506] (p=0.0522) | `+0.266` [-0.477, +0.688] (p=0.1763) | `-0.002` [-0.138, +0.153] (p=0.8501) | `+0.000` [-0.033, +0.020] (p=0.8457) | `-0.004` [-0.029, +0.014] (p=0.7334) |
| SmolLM2-1.7B | Pooled Stratified (n=36, 2s) | context (n=8) | `-0.061` [-0.315, +0.144] (p=0.7422) | `+0.041` [-0.351, +0.415] (p=1.0000) | `+0.010` [-0.157, +0.150] (p=1.0000) | `+0.005` [-0.014, +0.040] (p=0.6406) | `+0.023` [-0.022, +0.086] (p=0.7422) |

## 8. RQ1 Single-Edge Causal Cuts (`incoming_cut`, `outgoing_cut`)

Isolates breaking entry into bridge `wk` (`incoming_cut`: delete `w1<->wk`, keep `wk<->e`) versus breaking exit from bridge `wk` (`outgoing_cut`: delete `wk<->e`, keep `w1<->wk`), compared against intact `FC` and full bridge removal `MK`.

| Model & Seeds | Family | Q1 (FC - inc_cut) | Q1 (FC - out_cut) | Q1 (FC - MK) | ep ΔAUROC (FC - inc) | ep ΔAUROC (FC - out) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pythia-160M (2s: s42, s137) | active (n=14) | `+0.072` [-0.122, +0.261] (p=0.5016) | `-0.018` [-0.223, +0.247] (p=0.6257) | `-0.033` [-0.202, +0.138] (p=0.8077) | `-0.007` [-0.030, +0.015] (p=0.6355) | `+0.067` [+0.005, +0.169] (p=0.2610) |
| Pythia-160M (2s: s42, s137) | taxonomic (n=8) | `+0.025` [-0.245, +0.232] (p=0.7422) | `-0.058` [-0.354, +0.197] (p=0.8438) | `-0.064` [-0.330, +0.208] (p=0.7422) | `-0.000` [-0.032, +0.024] (p=1.0000) | `+0.106` [+0.004, +0.260] (p=0.3125) |
| Pythia-160M (2s: s42, s137) | spelling (n=6) | `+0.135` [-0.167, +0.452] (p=0.4375) | `+0.035` [-0.230, +0.628] (p=0.6875) | `+0.008` [-0.173, +0.159] (p=0.8438) | `-0.015` [-0.051, +0.023] (p=0.5625) | `+0.015` [-0.035, +0.078] (p=0.6875) |
| Pythia-160M (2s: s42, s137) | context (n=4) | `-0.035` [-0.133, +0.130] (p=0.8750) | `+0.125` [-0.129, +0.381] (p=0.6250) | `+0.027` [-0.400, +0.412] (p=0.8750) | `-0.048` [-0.101, +0.015] (p=0.2500) | `-0.024` [-0.166, +0.120] (p=0.6250) |
| SmolLM2-360M (2s: s42, s137) | active (n=14) | `+0.109` [-0.110, +0.265] (p=0.1531) | `-0.037` [-0.188, +0.093] (p=0.6698) | `+0.128` [-0.131, +0.374] (p=0.3910) | `+0.006` [-0.011, +0.020] (p=0.3804) | `+0.027` [-0.017, +0.060] (p=0.1514) |
| SmolLM2-360M (2s: s42, s137) | taxonomic (n=8) | `+0.053` [-0.299, +0.289] (p=0.6406) | `+0.027` [-0.135, +0.214] (p=0.7422) | `+0.068` [-0.176, +0.444] (p=1.0000) | `+0.018` [+0.003, +0.037] (p=0.2188) | `+0.043` [+0.004, +0.090] (p=0.1562) |
| SmolLM2-360M (2s: s42, s137) | spelling (n=6) | `+0.182` [+0.044, +0.422] (p=0.1562) | `-0.122` [-0.430, +0.022] (p=0.4375) | `+0.207` [-0.407, +0.516] (p=0.3125) | `-0.010` [-0.046, +0.005] (p=1.0000) | `+0.006` [-0.093, +0.053] (p=0.6875) |
| SmolLM2-360M (2s: s42, s137) | context (n=4) | `-0.129` [-0.259, -0.031] (p=0.2500) | `-0.124` [-0.194, -0.025] (p=0.2500) | `-0.316` [-0.385, -0.210] (p=0.1250) | `+0.012` [-0.026, +0.061] (p=0.8750) | `+0.064` [-0.002, +0.128] (p=0.3750) |
| SmolLM2-1.7B (1s: s42) | active (n=14) | `+0.071` [-0.124, +0.455] (p=0.9032) | `+0.132` [-0.100, +0.343] (p=0.5416) | `+0.245` [-0.022, +0.516] (p=0.1353) | `-0.022` [-0.062, +0.018] (p=0.4263) | `+0.031` [-0.024, +0.093] (p=0.3575) |
| SmolLM2-1.7B (1s: s42) | taxonomic (n=8) | `+0.095` [-0.185, +0.761] (p=0.6406) | `+0.174` [-0.253, +0.503] (p=0.5469) | `+0.233` [-0.096, +0.646] (p=0.3828) | `-0.042` [-0.100, +0.038] (p=0.5469) | `+0.044` [-0.053, +0.145] (p=0.5469) |
| SmolLM2-1.7B (1s: s42) | spelling (n=6) | `+0.040` [-0.241, +0.298] (p=0.8438) | `+0.075` [-0.035, +0.278] (p=1.0000) | `+0.260` [-0.265, +0.565] (p=0.3125) | `+0.005` [-0.005, +0.016] (p=0.5625) | `+0.014` [-0.004, +0.036] (p=0.4375) |
| SmolLM2-1.7B (1s: s42) | context (n=4) | `+0.064` [-0.405, +0.509] (p=0.8750) | `+0.061` [-0.183, +0.502] (p=0.8750) | `-0.008` [-0.398, +0.189] (p=0.8750) | `+0.020` [+0.002, +0.047] (p=0.2500) | `+0.005` [-0.058, +0.049] (p=0.8750) |
| SmolLM2-1.7B (2s: s42, s137) | active (n=14) | `+0.062` [-0.152, +0.492] (p=0.8552) | `+0.155` [-0.030, +0.308] (p=0.0906) | `+0.210` [-0.060, +0.453] (p=0.1040) | `-0.031` [-0.085, +0.007] (p=0.2412) | `+0.024` [-0.025, +0.093] (p=0.4727) |
| SmolLM2-1.7B (2s: s42, s137) | taxonomic (n=8) | `+0.055` [-0.257, +0.805] (p=0.5469) | `+0.167` [-0.159, +0.391] (p=0.2500) | `+0.195` [-0.122, +0.543] (p=0.3125) | `-0.055` [-0.131, +0.015] (p=0.2500) | `+0.034` [-0.054, +0.143] (p=0.7422) |
| SmolLM2-1.7B (2s: s42, s137) | spelling (n=6) | `+0.070` [-0.189, +0.403] (p=1.0000) | `+0.139` [+0.006, +0.299] (p=0.3125) | `+0.230` [-0.322, +0.542] (p=0.3125) | `-0.000` [-0.004, +0.003] (p=0.8438) | `+0.012` [-0.005, +0.033] (p=0.4688) |
| SmolLM2-1.7B (2s: s42, s137) | context (n=4) | `+0.053` [-0.342, +0.300] (p=1.0000) | `+0.004` [-0.295, +0.516] (p=0.8750) | `+0.058` [-0.220, +0.212] (p=0.8750) | `+0.016` [-0.002, +0.035] (p=0.6250) | `+0.014` [-0.045, +0.080] (p=0.6250) |

## 9. RQ1 Structural Baselines (`direct_1hop`, `shuffled_assoc`) & Matched `co_occurring` vs. `separate` DiD

### 9.1 `direct_1hop` Ceiling & `shuffled_assoc` Control (`s42, s137`)
| Model | Family | Q1 (direct - FC) | Q1 (FC - shuffled) | Q1 (shuffled - MK) | ep ΔAUROC (direct - FC) | ep ΔAUROC (FC - shuffled) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SmolLM2-360M (2s) | active (n=14) | `-0.009` [-0.418, +0.450] (p=0.9515) | `-0.188` [-0.467, +0.131] (p=0.1726) | `+0.315` [+0.061, +0.570] (p=0.0580) | `+0.084*` [+0.030, +0.189] (p=0.0342) | `-0.000` [-0.042, +0.029] (p=0.6221) |
| SmolLM2-360M (2s) | taxonomic (n=8) | `+0.215` [-0.272, +0.914] (p=0.8438) | `-0.298` [-0.679, +0.262] (p=0.1953) | `+0.366` [-0.075, +0.746] (p=0.1953) | `+0.124*` [+0.049, +0.288] (p=0.0312) | `+0.004` [-0.070, +0.051] (p=0.8438) |
| SmolLM2-360M (2s) | spelling (n=6) | `-0.307` [-1.112, +0.078] (p=0.6875) | `-0.040` [-0.415, +0.171] (p=1.0000) | `+0.247` [+0.024, +0.481] (p=0.1562) | `+0.030` [-0.021, +0.135] (p=0.8438) | `-0.006` [-0.046, +0.013] (p=1.0000) |
| SmolLM2-360M (2s) | context (n=4) | `+0.347` [+0.006, +0.536] (p=0.2500) | `+0.147` [+0.048, +0.248] (p=0.1250) | `-0.464` [-0.526, -0.425] (p=0.1250) | `+0.046` [-0.008, +0.082] (p=0.2500) | `+0.018` [-0.014, +0.066] (p=0.8750) |
| SmolLM2-1.7B (2s) | active (n=14) | `+0.023` [-0.516, +0.676] (p=0.8552) | `+0.002` [-0.177, +0.148] (p=0.8077) | `+0.208` [-0.095, +0.402] (p=0.0676) | `+0.141*` [+0.057, +0.261] (p=0.0166) | `+0.037` [+0.010, +0.104] (p=0.0906) |
| SmolLM2-1.7B (2s) | taxonomic (n=8) | `-0.008` [-0.832, +1.109] (p=0.8438) | `-0.111` [-0.344, +0.105] (p=0.4609) | `+0.306` [+0.016, +0.566] (p=0.1094) | `+0.246*` [+0.108, +0.372] (p=0.0234) | `+0.063` [+0.019, +0.161] (p=0.0547) |
| SmolLM2-1.7B (2s) | spelling (n=6) | `+0.064` [-0.494, +0.622] (p=1.0000) | `+0.154` [-0.029, +0.292] (p=0.1562) | `+0.076` [-0.558, +0.340] (p=0.4375) | `+0.001` [-0.014, +0.008] (p=0.4375) | `+0.003` [-0.020, +0.020] (p=0.8438) |
| SmolLM2-1.7B (2s) | context (n=4) | `+0.263` [-0.310, +1.286] (p=1.0000) | `+0.094` [-0.090, +0.312] (p=0.6250) | `-0.037` [-0.329, +0.146] (p=1.0000) | `-0.058` [-0.237, +0.044] (p=0.8750) | `+0.021` [-0.043, +0.097] (p=0.6250) |

### 9.2 Matched 4-Condition `co_occurring` Regime & `co_occurring - separate` DiD (`s42, s137`)
| Model | Family | Co-occ Q1 (FC-MK) | Co-occ ep ΔAUROC (FC-MK) | DiD Q1 (Co - Sep) | DiD ep ΔAUROC (Co - Sep) | FC-only Q1 (Co - Sep) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pythia-160M (2s) | active (n=14) | `-0.057` [-0.291, +0.160] (p=0.7609) | `+0.038` [-0.001, +0.087] (p=0.2958) | `-0.024` [-0.316, +0.246] (p=1.0000) | `-0.009` [-0.045, +0.035] (p=0.5016) | `-0.064` [-0.327, +0.135] (p=0.8077) |
| Pythia-160M (2s) | taxonomic (n=8) | `-0.023` [-0.148, +0.121] (p=0.9453) | `+0.065` [+0.011, +0.127] (p=0.0781) | `+0.041` [-0.216, +0.364] (p=0.9453) | `-0.036` [-0.070, -0.006] (p=0.0781) | `+0.071` [-0.136, +0.272] (p=0.4609) |
| Pythia-160M (2s) | spelling (n=6) | `-0.101` [-0.587, +0.389] (p=0.6875) | `+0.003` [-0.036, +0.079] (p=0.6875) | `-0.110` [-0.676, +0.400] (p=0.8438) | `+0.028` [-0.051, +0.101] (p=0.5625) | `-0.244` [-0.656, +0.143] (p=0.4375) |
| Pythia-160M (2s) | context (n=4) | `+0.041` [-0.221, +0.369] (p=0.8750) | `+0.022` [-0.078, +0.066] (p=0.6250) | `+0.013` [-0.443, +0.653] (p=1.0000) | `+0.126` [-0.002, +0.310] (p=0.3750) | `-0.032` [-0.270, +0.181] (p=1.0000) |
| SmolLM2-360M (2s) | active (n=14) | `+0.009` [-0.294, +0.268] (p=0.7609) | `+0.021` [-0.026, +0.049] (p=0.1294) | `-0.119` [-0.382, +0.113] (p=0.4631) | `-0.010` [-0.031, +0.012] (p=0.3804) | `-0.135` [-0.421, +0.241] (p=0.3575) |
| SmolLM2-360M (2s) | taxonomic (n=8) | `+0.090` [-0.333, +0.435] (p=0.6406) | `+0.046*` [+0.020, +0.078] (p=0.0312) | `+0.022` [-0.259, +0.330] (p=0.9453) | `-0.005` [-0.036, +0.024] (p=0.8438) | `-0.037` [-0.312, +0.271] (p=0.9453) |
| SmolLM2-360M (2s) | spelling (n=6) | `-0.099` [-0.603, +0.209] (p=1.0000) | `-0.011` [-0.104, +0.035] (p=1.0000) | `-0.306` [-0.791, -0.023] (p=0.2188) | `-0.017` [-0.042, +0.017] (p=0.4375) | `-0.266` [-0.751, +0.641] (p=0.4375) |
| SmolLM2-360M (2s) | context (n=4) | `-0.275` [-0.898, +0.593] (p=0.6250) | `-0.035` [-0.161, +0.010] (p=1.0000) | `+0.042` [-0.546, +0.668] (p=1.0000) | `-0.060` [-0.309, +0.025] (p=0.8750) | `-0.578` [-1.286, +0.712] (p=0.6250) |
| SmolLM2-1.7B (2s) | active (n=14) | `+0.174` [-0.221, +0.577] (p=0.5830) | `+0.045` [+0.005, +0.127] (p=0.5016) | `-0.036` [-0.526, +0.418] (p=0.9032) | `+0.028` [-0.027, +0.087] (p=0.2958) | `+0.015` [-0.447, +0.528] (p=0.9032) |
| SmolLM2-1.7B (2s) | taxonomic (n=8) | `+0.128` [-0.521, +0.812] (p=0.9453) | `+0.066` [-0.010, +0.183] (p=0.7422) | `-0.067` [-0.804, +0.656] (p=0.9453) | `+0.043` [-0.052, +0.132] (p=0.3828) | `-0.160` [-0.661, +0.605] (p=0.6406) |
| SmolLM2-1.7B (2s) | spelling (n=6) | `+0.237` [-0.051, +0.573] (p=0.3125) | `+0.018` [-0.003, +0.069] (p=0.6875) | `+0.007` [-0.529, +0.401] (p=1.0000) | `+0.008` [-0.033, +0.047] (p=0.4375) | `+0.247` [-0.615, +0.954] (p=0.5625) |
| SmolLM2-1.7B (2s) | context (n=4) | `+0.077` [-0.791, +0.757] (p=0.8750) | `-0.022` [-0.114, +0.031] (p=1.0000) | `+0.020` [-0.995, +0.774] (p=1.0000) | `-0.058` [-0.273, +0.026] (p=0.6250) | `+0.352` [-0.647, +1.926] (p=1.0000) |

## 10. RQ2 Post-Training Functional Necessity (Level 7A Ablation & On-Manifold Joint Resampling + KL)

All entries report `Root - Ctrl` net endpoint `ΔQ1` (`Δlog p`) for top-`k` `Q1`-attributed neurons vs. norm-matched random controls. **Seed sets are explicitly labeled** so single-seed (`s42`) matched-resample runs and 2-seed (`s42, s137` / `s137, s2025`) replication runs are cleanly reconciled.

### 10.1 On-Manifold Joint Resample Ablation, Matched-Negative Mean/Zero Ablation & General-Text KL (`k=10`, `s42` 1-Seed)
| Model (Seeds) | Family | Zero Abl. Net ΔQ1 | Mean Abl. Net ΔQ1 | Joint Resample Net ΔQ1 | Resample KL (Root / Ctrl, nats) | Resample Net ΔP1 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| Pythia-160M (1s: s42) | active (n=14) | `-0.644***` [-0.915, -0.425] (p=0.0001) | `-0.293**` [-0.481, -0.149] (p=0.0031) | `-0.290**` [-0.447, -0.147] (p=0.0031) | `0.0148` / `0.0077` | `+0.079**` [+0.036, +0.118] (p=0.0052) |
| Pythia-160M (1s: s42) | taxonomic (n=8) | `-0.594**` [-0.978, -0.330] (p=0.0078) | `-0.282**` [-0.457, -0.175] (p=0.0078) | `-0.319**` [-0.438, -0.235] (p=0.0078) | `0.0147` / `0.0075` | `+0.094*` [+0.046, +0.143] (p=0.0156) |
| Pythia-160M (1s: s42) | spelling (n=6) | `-0.710*` [-1.084, -0.351] (p=0.0312) | `-0.308` [-0.704, -0.031] (p=0.1562) | `-0.252` [-0.626, +0.021] (p=0.2188) | `0.0151` / `0.0079` | `+0.059` [-0.014, +0.118] (p=0.2188) |
| Pythia-160M (1s: s42) | context (n=4) | `-0.339` [-0.680, -0.133] (p=0.2500) | `-0.368` [-0.768, -0.142] (p=0.1250) | `-0.336` [-0.903, -0.119] (p=0.1250) | `0.0061` / `0.0067` | `+0.043` [-0.041, +0.138] (p=0.6250) |
| SmolLM2-360M (1s: s42) | active (n=14) | `-1.654***` [-2.015, -1.326] (p=0.0001) | `-1.303***` [-1.573, -1.027] (p=0.0001) | `-1.338***` [-1.604, -1.059] (p=0.0001) | `0.0825` / `0.0355` | `-0.067` [-0.174, +0.004] (p=0.3910) |
| SmolLM2-360M (1s: s42) | taxonomic (n=8) | `-1.661**` [-2.139, -1.327] (p=0.0078) | `-1.352**` [-1.662, -1.011] (p=0.0078) | `-1.347**` [-1.584, -0.968] (p=0.0078) | `0.0780` / `0.0346` | `-0.037` [-0.236, +0.054] (p=0.8438) |
| SmolLM2-360M (1s: s42) | spelling (n=6) | `-1.645*` [-2.287, -1.070] (p=0.0312) | `-1.238*` [-1.718, -0.792] (p=0.0312) | `-1.326*` [-1.877, -0.871] (p=0.0312) | `0.0884` / `0.0367` | `-0.106` [-0.196, -0.012] (p=0.1562) |
| SmolLM2-360M (1s: s42) | context (n=4) | `-1.805` [-2.141, -1.542] (p=0.1250) | `-1.575` [-1.711, -1.353] (p=0.1250) | `-1.620` [-1.787, -1.331] (p=0.1250) | `0.1308` / `0.0267` | `-0.162` [-0.297, -0.078] (p=0.1250) |
| SmolLM2-1.7B (1s: s42) | active (n=14) | `-1.831***` [-2.182, -1.425] (p=0.0001) | `-1.442***` [-1.775, -1.052] (p=0.0002) | `-1.573***` [-1.932, -1.158] (p=0.0002) | `0.0502` / `0.0153` | `+0.005` [-0.042, +0.058] (p=0.9515) |
| SmolLM2-1.7B (1s: s42) | taxonomic (n=8) | `-1.913**` [-2.261, -1.320] (p=0.0078) | `-1.652*` [-2.066, -0.899] (p=0.0156) | `-1.822*` [-2.247, -1.024] (p=0.0156) | `0.0442` / `0.0101` | `+0.037` [-0.009, +0.104] (p=0.3828) |
| SmolLM2-1.7B (1s: s42) | spelling (n=6) | `-1.723*` [-2.413, -1.161] (p=0.0312) | `-1.162*` [-1.447, -0.823] (p=0.0312) | `-1.240*` [-1.560, -0.878] (p=0.0312) | `0.0582` / `0.0222` | `-0.038` [-0.102, +0.060] (p=0.3125) |
| SmolLM2-1.7B (1s: s42) | context (n=4) | `-1.632` [-2.026, -1.125] (p=0.1250) | `-1.479` [-1.650, -1.339] (p=0.1250) | `-1.525` [-1.597, -1.319] (p=0.1250) | `0.0471` / `0.0094` | `-0.094` [-0.305, -0.017] (p=0.2500) |

> **Forensic Reconciliation (`Pythia-160M` `s42` `-0.440` in `MASTER_EXPERIMENTAL_DOSSIER.md` §9 vs. `-0.293` in §10.1 above):** Code and JSON log inspection (`src/rg/train_modal.py`, `artifacts/level7_full_sweep/level7_pythia_160m_v3_1.json`, `results/icml_rev_v1/evals/pythia_160m_s42_both.json`) pins down three exact differences: (1) **Different trained checkpoint on `Pythia-160M`:** Track 2 `level7_full_sweep` evaluated the Stage 3B checkpoint `l8_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000` (matching `l8_..._eval_summary.json` to 4 decimals: `+2.3401` vs. `+2.3403` on `violin`), whereas Phase 1 `resample_kl` evaluated a freshly retrained `s42` checkpoint (`rev1_pythia-160m_separate_full_chain_mix5pct_E1_s42_steps2000`, `violin` `base_q1_ep = +2.6237`, `max|Δbase_q1| = 0.910`); (2) **Evaluation precision (`float32` vs. `bfloat16`):** `level7_full_sweep._load_clean` loads checkpoints in `torch.float32`, whereas `run_icml_rev_eval` loads in `torch.bfloat16` (explaining the smaller `0.03–0.06` mean-ablation shift even on identical `SmolLM2-360M` and `SmolLM2-1.7B` `v6` checkpoints: `1.7B` `s42` active mean `-1.388` in `fp32` vs. `-1.442` in `bf16`; `360M` `s42` active mean `-1.244` in `fp32` vs. `-1.303` in `bf16`); and (3) **Cohort/seed slice:** `MASTER_EXPERIMENTAL_DOSSIER.md` §9 reported `all (n=18)` averaged over `2` seeds (`s42` active `-0.747 / -0.403`, `s137` active `-0.774 / -0.433`; `all` 2-seed `-0.751 / -0.440`), versus Phase 1 `s42` `active (n=14)` (`-0.644 / -0.293`). Both evaluations confirm large, statistically significant `Q1`-attributed drops with zero `P1`-pretrain effect.

### 10.2 Multi-Seed Level 7A Sweep Across Scaling Ladders (`k=5, 10, 20`, `Q1`-Attributed vs. `P1`-Pretrain Null, `FC`-Only)
| Model (Seeds) | k | Family | Q1-attr Zero Net ΔQ1 | Q1-attr Mean Net ΔQ1 | P1-pretrain Mean Net ΔQ1 (Null) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| Pythia-410M (2s: s42, s137) | k5 | active | `-0.304***` [-0.489, -0.177] (p=0.0009) | `-0.141**` [-0.209, -0.053] (p=0.0052) | `-0.001` [-0.010, +0.006] (p=0.9515) |
| Pythia-410M (2s: s42, s137) | k5 | taxonomic | `-0.274` [-0.495, -0.099] (p=0.0547) | `-0.089` [-0.206, +0.019] (p=0.1953) | `+0.002` [-0.007, +0.011] (p=0.7422) |
| Pythia-410M (2s: s42, s137) | k5 | spelling | `-0.345*` [-0.740, -0.191] (p=0.0312) | `-0.209*` [-0.282, -0.172] (p=0.0312) | `-0.006` [-0.020, +0.007] (p=0.6875) |
| Pythia-410M (2s: s42, s137) | k5 | context | `-0.273` [-0.358, -0.171] (p=0.1250) | `-0.250` [-0.386, -0.052] (p=0.2500) | `-0.000` [-0.011, +0.008] (p=1.0000) |
| Pythia-410M (2s: s42, s137) | k10 | active | `-0.539***` [-0.825, -0.351] (p=0.0001) | `-0.330***` [-0.422, -0.227] (p=0.0001) | `-0.002` [-0.011, +0.006] (p=0.9032) |
| Pythia-410M (2s: s42, s137) | k10 | taxonomic | `-0.503**` [-0.830, -0.250] (p=0.0078) | `-0.298**` [-0.448, -0.147] (p=0.0078) | `+0.000` [-0.009, +0.009] (p=0.9453) |
| Pythia-410M (2s: s42, s137) | k10 | spelling | `-0.587*` [-1.194, -0.348] (p=0.0312) | `-0.374*` [-0.458, -0.285] (p=0.0312) | `-0.004` [-0.022, +0.010] (p=0.6875) |
| Pythia-410M (2s: s42, s137) | k10 | context | `-0.453` [-0.645, -0.305] (p=0.1250) | `-0.401` [-0.686, -0.182] (p=0.1250) | `-0.004` [-0.021, +0.005] (p=0.8750) |
| Pythia-410M (2s: s42, s137) | k20 | active | `-0.837***` [-1.171, -0.611] (p=0.0001) | `-0.607***` [-0.746, -0.463] (p=0.0001) | `-0.007` [-0.045, +0.018] (p=0.9032) |
| Pythia-410M (2s: s42, s137) | k20 | taxonomic | `-0.824**` [-1.283, -0.487] (p=0.0078) | `-0.598**` [-0.824, -0.373] (p=0.0078) | `+0.004` [-0.020, +0.042] (p=1.0000) |
| Pythia-410M (2s: s42, s137) | k20 | spelling | `-0.854*` [-1.482, -0.613] (p=0.0312) | `-0.619*` [-0.709, -0.442] (p=0.0312) | `-0.021` [-0.111, +0.019] (p=1.0000) |
| Pythia-410M (2s: s42, s137) | k20 | context | `-0.874` [-1.113, -0.734] (p=0.1250) | `-0.819` [-1.176, -0.617] (p=0.1250) | `-0.041` [-0.077, -0.022] (p=0.1250) |
| Pythia-1.4B (2s: s42, s137) | k5 | active | `-0.242***` [-0.368, -0.147] (p=0.0002) | `-0.129***` [-0.171, -0.093] (p=0.0001) | `+0.001` [-0.006, +0.015] (p=0.5416) |
| Pythia-1.4B (2s: s42, s137) | k5 | taxonomic | `-0.211*` [-0.393, -0.098] (p=0.0156) | `-0.112**` [-0.167, -0.068] (p=0.0078) | `+0.007` [-0.003, +0.029] (p=0.5469) |
| Pythia-1.4B (2s: s42, s137) | k5 | spelling | `-0.282*` [-0.498, -0.152] (p=0.0312) | `-0.152*` [-0.222, -0.109] (p=0.0312) | `-0.008` [-0.015, -0.000] (p=0.1562) |
| Pythia-1.4B (2s: s42, s137) | k5 | context | `-0.279` [-0.377, -0.202] (p=0.1250) | `-0.228` [-0.313, -0.129] (p=0.1250) | `-0.003` [-0.030, +0.022] (p=0.8750) |
| Pythia-1.4B (2s: s42, s137) | k10 | active | `-0.386***` [-0.526, -0.267] (p=0.0001) | `-0.231***` [-0.299, -0.159] (p=0.0002) | `-0.002` [-0.017, +0.012] (p=0.7609) |
| Pythia-1.4B (2s: s42, s137) | k10 | taxonomic | `-0.332**` [-0.519, -0.188] (p=0.0078) | `-0.185*` [-0.257, -0.083] (p=0.0156) | `+0.009` [-0.005, +0.030] (p=0.4609) |
| Pythia-1.4B (2s: s42, s137) | k10 | spelling | `-0.458*` [-0.680, -0.299] (p=0.0312) | `-0.293*` [-0.408, -0.217] (p=0.0312) | `-0.017` [-0.043, -0.002] (p=0.1562) |
| Pythia-1.4B (2s: s42, s137) | k10 | context | `-0.445` [-0.590, -0.362] (p=0.1250) | `-0.380` [-0.550, -0.251] (p=0.1250) | `+0.009` [-0.014, +0.042] (p=0.6250) |
| Pythia-1.4B (2s: s42, s137) | k20 | active | `-0.617***` [-0.774, -0.477] (p=0.0001) | `-0.437***` [-0.510, -0.336] (p=0.0001) | `-0.008` [-0.026, +0.009] (p=0.5416) |
| Pythia-1.4B (2s: s42, s137) | k20 | taxonomic | `-0.543**` [-0.776, -0.371] (p=0.0078) | `-0.380**` [-0.471, -0.230] (p=0.0078) | `+0.014` [+0.002, +0.025] (p=0.1094) |
| Pythia-1.4B (2s: s42, s137) | k20 | spelling | `-0.715*` [-0.942, -0.561] (p=0.0312) | `-0.513*` [-0.637, -0.443] (p=0.0312) | `-0.037` [-0.053, -0.007] (p=0.0625) |
| Pythia-1.4B (2s: s42, s137) | k20 | context | `-0.779` [-1.131, -0.572] (p=0.1250) | `-0.695` [-1.271, -0.481] (p=0.1250) | `+0.029` [-0.033, +0.074] (p=0.3750) |
| SmolLM2-1.7B (2s: s137, s2025) | k5 | active | `-1.140***` [-1.376, -0.883] (p=0.0001) | `-0.851***` [-1.017, -0.667] (p=0.0001) | `-0.018` [-0.045, -0.003] (p=0.2166) |
| SmolLM2-1.7B (2s: s137, s2025) | k5 | taxonomic | `-1.215**` [-1.481, -0.843] (p=0.0078) | `-0.962**` [-1.137, -0.647] (p=0.0078) | `-0.015` [-0.053, -0.001] (p=0.2500) |
| SmolLM2-1.7B (2s: s137, s2025) | k5 | spelling | `-1.039*` [-1.462, -0.662] (p=0.0312) | `-0.703*` [-1.001, -0.535] (p=0.0312) | `-0.021` [-0.071, +0.004] (p=0.6875) |
| SmolLM2-1.7B (2s: s137, s2025) | k5 | context | `-0.984` [-1.361, -0.532] (p=0.1250) | `-0.857` [-1.091, -0.623] (p=0.1250) | `+0.002` [-0.041, +0.042] (p=0.8750) |
| SmolLM2-1.7B (2s: s137, s2025) | k10 | active | `-1.810***` [-2.158, -1.410] (p=0.0001) | `-1.370***` [-1.702, -1.009] (p=0.0001) | `-0.023` [-0.060, +0.007] (p=0.3258) |
| SmolLM2-1.7B (2s: s137, s2025) | k10 | taxonomic | `-1.914**` [-2.308, -1.377] (p=0.0078) | `-1.552**` [-1.983, -0.930] (p=0.0078) | `-0.033` [-0.087, +0.012] (p=0.3828) |
| SmolLM2-1.7B (2s: s137, s2025) | k10 | spelling | `-1.671*` [-2.239, -1.094] (p=0.0312) | `-1.127*` [-1.477, -0.793] (p=0.0312) | `-0.008` [-0.060, +0.021] (p=1.0000) |
| SmolLM2-1.7B (2s: s137, s2025) | k10 | context | `-1.663` [-2.071, -1.255] (p=0.1250) | `-1.503` [-1.667, -1.234] (p=0.1250) | `+0.030` [-0.014, +0.071] (p=0.6250) |
| SmolLM2-1.7B (2s: s137, s2025) | k20 | active | `-2.534***` [-3.107, -2.000] (p=0.0001) | `-2.093***` [-2.572, -1.617] (p=0.0001) | `-0.020` [-0.062, +0.015] (p=0.5016) |
| SmolLM2-1.7B (2s: s137, s2025) | k20 | taxonomic | `-2.822**` [-3.559, -2.179] (p=0.0078) | `-2.471**` [-3.011, -1.807] (p=0.0078) | `-0.033` [-0.094, +0.016] (p=0.3125) |
| SmolLM2-1.7B (2s: s137, s2025) | k20 | spelling | `-2.150*` [-3.002, -1.381] (p=0.0312) | `-1.588*` [-2.150, -1.070] (p=0.0312) | `-0.001` [-0.061, +0.035] (p=0.8438) |
| SmolLM2-1.7B (2s: s137, s2025) | k20 | context | `-2.182` [-2.854, -1.715] (p=0.1250) | `-2.232` [-2.386, -2.126] (p=0.1250) | `-0.007` [-0.099, +0.048] (p=1.0000) |

### 10.3 Stage 3A / Track 2 / Stage 4 Level 7A Holm-Corrected Reference Anchors (`k=10`: `FC`-Only vs. `FC - MK ΔLift`)
Explicitly distinguishes **`FC`-only** ablation (`Root - Ctrl` drop inside `full_chain`) from **`FC - MK ΔLift`** differential ablation (how much more ablation drops `full_chain` than `masked`) so cross-model rows are strictly apples-to-apples.

| Model (Seeds) | Estimand | Neuron Set | Family | Zero Net ΔQ1 | Mean Net ΔQ1 | Holm p_H (Mean) |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| Pythia-160M (2s: s42, s137) | `FC`-only | Q1-pure-attr | all (n=18) | `-0.7514***` [-0.9705, -0.5844] (p=8.00e-06) | `-0.4398***` [-0.5463, -0.3324] (p=8.00e-06) | `4.00e-05` |
| Pythia-160M (2s: s42, s137) | `FC`-only | Q1-pure-attr | taxonomic (n=8) | `-0.6890**` [-1.1111, -0.4281] (p=0.0078) | `-0.3592**` [-0.5264, -0.2041] (p=0.0078) | `0.0234` |
| Pythia-160M (2s: s42, s137) | `FC`-only | Q1-pure-attr | spelling (n=6) | `-0.8558*` [-1.2012, -0.5366] (p=0.0312) | `-0.4956*` [-0.7147, -0.3533] (p=0.0312) | — |
| Pythia-160M (2s: s42, s137) | `FC`-only | Q1-pure-attr | context (n=4) | `-0.7194` [-0.8517, -0.5800] (p=0.1250) | `-0.5171` [-0.6670, -0.2773] (p=0.1250) | — |
| Pythia-160M (2s: s42, s137) | `FC`-only | P1-pretrain (null) | all (n=18) | `+0.0040` [-0.0187, +0.0231] (p=0.5226) | `-0.0003` [-0.0461, +0.0355] (p=0.8650) | — |
| Pythia-160M (2s: s42, s137) | `FC`-only | P1-pretrain (null) | taxonomic (n=8) | `+0.0131` [-0.0112, +0.0345] (p=0.3125) | `+0.0231` [-0.0067, +0.0764] (p=0.3828) | — |
| Pythia-160M (2s: s42, s137) | `FC`-only | P1-pretrain (null) | spelling (n=6) | `+0.0225` [-0.0170, +0.0528] (p=0.3125) | `+0.0057` [-0.1325, +0.0780] (p=0.6875) | — |
| Pythia-160M (2s: s42, s137) | `FC`-only | P1-pretrain (null) | context (n=4) | `-0.0417` [-0.0877, -0.0175] (p=0.1250) | `-0.0560` [-0.1096, -0.0242] (p=0.1250) | — |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | all (n=18) | `-0.0249` [-0.0728, +0.0175] (p=0.4171) | `-0.0450` [-0.0842, -0.0034] (p=0.0737) | `0.2211` |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | taxonomic (n=8) | `-0.0269` [-0.0784, +0.0276] (p=0.5469) | `-0.0626` [-0.1198, +0.0059] (p=0.1484) | `0.2969` |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | spelling (n=6) | `+0.0224` [-0.0303, +0.0871] (p=0.6875) | `-0.0301` [-0.1064, +0.0427] (p=0.3125) | — |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | context (n=4) | `-0.0920` [-0.2172, +0.0284] (p=0.6250) | `-0.0322` [-0.1071, +0.0362] (p=0.6250) | — |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | all (n=18) | `+0.0049` [-0.0054, +0.0166] (p=0.3927) | `+0.0031` [-0.0082, +0.0146] (p=0.6397) | — |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | taxonomic (n=8) | `+0.0110` [-0.0038, +0.0229] (p=0.1094) | `+0.0037` [-0.0182, +0.0187] (p=0.7422) | — |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | spelling (n=6) | `+0.0110` [-0.0069, +0.0360] (p=0.5625) | `+0.0129` [-0.0050, +0.0358] (p=0.5625) | — |
| Pythia-160M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | context (n=4) | `-0.0164` [-0.0305, -0.0060] (p=0.2500) | `-0.0131` [-0.0178, -0.0103] (p=0.1250) | — |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | all (n=18) | `-0.2106***` [-0.3280, -0.1213] (p=0.0008) | `-0.2497***` [-0.3666, -0.1649] (p=2.30e-05) | `9.20e-05` |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | taxonomic (n=8) | `-0.3601**` [-0.5306, -0.2325] (p=0.0078) | `-0.3876**` [-0.5692, -0.2694] (p=0.0078) | `0.0197` |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | spelling (n=6) | `-0.0335` [-0.1126, +0.0792] (p=0.6875) | `-0.0663` [-0.1126, -0.0081] (p=0.0625) | — |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | Q1-pure-attr | context (n=4) | `-0.1773` [-0.3209, -0.0922] (p=0.1250) | `-0.2491` [-0.4154, -0.0967] (p=0.1250) | — |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | all (n=18) | `-0.0075` [-0.0272, +0.0098] (p=0.5226) | `-0.0122` [-0.0310, +0.0046] (p=0.2645) | — |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | taxonomic (n=8) | `-0.0244` [-0.0599, +0.0016] (p=0.3125) | `-0.0255` [-0.0582, +0.0048] (p=0.1953) | — |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | spelling (n=6) | `+0.0040` [-0.0085, +0.0233] (p=1.0000) | `-0.0089` [-0.0312, +0.0039] (p=0.5625) | — |
| SmolLM2-360M (2s: s42, s137) | `FC - MK ΔLift` | P1-pretrain (null) | context (n=4) | `+0.0090` [-0.0252, +0.0594] (p=1.0000) | `+0.0093` [-0.0173, +0.0477] (p=0.8750) | — |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | Q1-pure-attr | all (n=18) | `-0.2379**` [-0.3451, -0.1196] (p=0.0016) | `-0.2445**` [-0.3507, -0.1174] (p=0.0023) | `0.0047` |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | Q1-pure-attr | taxonomic (n=8) | `-0.2643` [-0.4671, -0.0022] (p=0.1094) | `-0.2959` [-0.4797, -0.0068] (p=0.0547) | `0.0547` |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | Q1-pure-attr | spelling (n=6) | `-0.2171` [-0.3064, -0.0937] (p=0.0625) | `-0.1870*` [-0.2788, -0.0578] (p=0.0312) | — |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | Q1-pure-attr | context (n=4) | `-0.2165` [-0.3174, -0.1055] (p=0.1250) | `-0.2278` [-0.3713, -0.0150] (p=0.2500) | — |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | P1-pretrain (null) | all (n=18) | `-0.0026` [-0.0109, +0.0032] (p=0.7660) | `-0.0055` [-0.0179, +0.0051] (p=0.5798) | — |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | P1-pretrain (null) | taxonomic (n=8) | `-0.0033` [-0.0121, +0.0041] (p=0.5469) | `-0.0145` [-0.0310, +0.0066] (p=0.1484) | — |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | P1-pretrain (null) | spelling (n=6) | `+0.0038` [-0.0016, +0.0096] (p=0.4375) | `-0.0060` [-0.0343, +0.0058] (p=1.0000) | — |
| SmolLM2-1.7B (1s: s42) | `FC - MK ΔLift` | P1-pretrain (null) | context (n=4) | `-0.0105` [-0.0355, +0.0051] (p=0.6250) | `+0.0133` [+0.0040, +0.0237] (p=0.1250) | — |

## 11. RQ2 Conditional Sufficiency (Level 7B Activation Patching & Directional Steering)

Transplanting top-`k` neurons from `full_chain` into `masked` (`FC -> MK`) via exact activation patching and additive directional steering.

### 11.1 Cross-Scale Level 7B Comparison (`k=10`, `FC -> MK`)
| Model (Seeds) | Neuron Set | Family | Unpatched Gap (FC-MK) | Exact Patching Net ΔQ1 | Gap Recovery % | Steering (α=1.0) Net ΔQ1 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| Pythia-160M (2s: s42, s137) | q1_pure_attr | active | `-0.033` | `-0.047***` [-0.075, -0.028] (p=0.0004) | neg. gap | `+0.139**` [+0.075, +0.266] (p=0.0023) |
| Pythia-160M (2s: s42, s137) | q1_pure_attr | taxonomic | `-0.064` | `-0.048*` [-0.087, -0.023] (p=0.0234) | neg. gap | `+0.098*` [+0.044, +0.161] (p=0.0156) |
| Pythia-160M (2s: s42, s137) | q1_pure_attr | spelling | `+0.008` | `-0.046*` [-0.098, -0.023] (p=0.0312) | `-586.2%` | `+0.193` [+0.059, +0.443] (p=0.0938) |
| Pythia-160M (2s: s42, s137) | q1_pure_attr | context | `+0.028` | `-0.033` [-0.064, +0.005] (p=0.2500) | `-117.3%` | `+0.001` [-0.061, +0.105] (p=0.8750) |
| Pythia-160M (2s: s42, s137) | p1_pretrain | active | `-0.033` | `-0.005` [-0.011, +0.002] (p=0.2412) | neg. gap | `+0.086` [-0.143, +0.469] (p=0.7609) |
| Pythia-160M (2s: s42, s137) | p1_pretrain | taxonomic | `-0.064` | `-0.006` [-0.011, +0.004] (p=0.1484) | neg. gap | `+0.223` [-0.126, +0.778] (p=0.2500) |
| Pythia-160M (2s: s42, s137) | p1_pretrain | spelling | `+0.008` | `-0.004` [-0.018, +0.007] (p=0.6875) | `-47.5%` | `-0.096` [-0.319, +0.194] (p=0.5625) |
| Pythia-160M (2s: s42, s137) | p1_pretrain | context | `+0.028` | `+0.006` [-0.007, +0.024] (p=0.6250) | `22.0%` | `+0.354` [+0.044, +0.709] (p=0.2500) |
| SmolLM2-360M (2s: s42, s137) | q1_pure_attr | active | `+0.127` | `+0.037` [-0.019, +0.101] (p=0.4263) | `29.0%` | `+0.099` [-0.077, +0.286] (p=0.3910) |
| SmolLM2-360M (2s: s42, s137) | q1_pure_attr | taxonomic | `+0.068` | `+0.086` [-0.006, +0.161] (p=0.1094) | `126.8%` | `-0.004` [-0.219, +0.236] (p=0.9453) |
| SmolLM2-360M (2s: s42, s137) | q1_pure_attr | spelling | `+0.207` | `-0.028` [-0.073, +0.037] (p=0.3125) | `-13.4%` | `+0.235` [+0.013, +0.528] (p=0.1562) |
| SmolLM2-360M (2s: s42, s137) | q1_pure_attr | context | `-0.316` | `+0.070` [-0.010, +0.127] (p=0.2500) | neg. gap | `+0.169` [+0.058, +0.299] (p=0.1250) |
| SmolLM2-360M (2s: s42, s137) | p1_pretrain | active | `+0.127` | `+0.003` [-0.002, +0.008] (p=0.4263) | `2.1%` | `+0.383*` [+0.152, +0.722] (p=0.0166) |
| SmolLM2-360M (2s: s42, s137) | p1_pretrain | taxonomic | `+0.068` | `+0.005` [-0.004, +0.013] (p=0.3828) | `6.9%` | `+0.528` [+0.125, +1.009] (p=0.0547) |
| SmolLM2-360M (2s: s42, s137) | p1_pretrain | spelling | `+0.207` | `+0.000` [-0.006, +0.004] (p=0.8438) | `0.1%` | `+0.190` [+0.023, +0.408] (p=0.2188) |
| SmolLM2-360M (2s: s42, s137) | p1_pretrain | context | `-0.316` | `-0.007` [-0.026, +0.001] (p=0.6250) | neg. gap | `+0.706` [-0.374, +1.174] (p=0.2500) |
| SmolLM2-1.7B (2s: s137, s2025) | q1_pure_attr | active | `+0.176` | `+0.031` [-0.017, +0.069] (p=0.1726) | `17.7%` | `+0.617*` [+0.218, +1.548] (p=0.0107) |
| SmolLM2-1.7B (2s: s137, s2025) | q1_pure_attr | taxonomic | `+0.185` | `+0.037` [-0.043, +0.091] (p=0.4609) | `20.2%` | `+0.248**` [+0.096, +0.590] (p=0.0078) |
| SmolLM2-1.7B (2s: s137, s2025) | q1_pure_attr | spelling | `+0.162` | `+0.022` [-0.018, +0.078] (p=0.6875) | `13.8%` | `+1.109` [+0.169, +2.784] (p=0.3125) |
| SmolLM2-1.7B (2s: s137, s2025) | q1_pure_attr | context | `+0.156` | `+0.040` [+0.028, +0.057] (p=0.1250) | `25.5%` | `+0.209` [-0.005, +0.615] (p=0.6250) |
| SmolLM2-1.7B (2s: s137, s2025) | p1_pretrain | active | `+0.176` | `+0.005` [-0.000, +0.010] (p=0.0676) | `2.7%` | `+0.685` [+0.086, +1.898] (p=0.3258) |
| SmolLM2-1.7B (2s: s137, s2025) | p1_pretrain | taxonomic | `+0.185` | `+0.007` [-0.001, +0.013] (p=0.0781) | `3.6%` | `+0.249` [-0.116, +0.675] (p=0.4609) |
| SmolLM2-1.7B (2s: s137, s2025) | p1_pretrain | spelling | `+0.162` | `+0.002` [-0.003, +0.008] (p=0.5625) | `1.3%` | `+1.268` [-0.197, +3.532] (p=0.5625) |
| SmolLM2-1.7B (2s: s137, s2025) | p1_pretrain | context | `+0.156` | `+0.001` [-0.002, +0.005] (p=0.6250) | `0.9%` | `+0.432` [+0.127, +0.847] (p=0.1250) |

### 11.2 SmolLM2-1.7B Full Level 7B Sensitivity Sweep (`k ∈ {5, 10, 20}`, `α ∈ {0.5, 1.0, 2.0}`, Active `n=14`)
| Neuron Set | k | Patching Net ΔQ1 | Recovery % | Steer α=0.5 Net ΔQ1 | Steer α=1.0 Net ΔQ1 | Steer α=2.0 Net ΔQ1 |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| q1_pure_attr | k5 | `+0.027` [-0.012, +0.061] (p=0.2958) | `15.6%` | `+0.137` [+0.028, +0.400] (p=0.1726) | `+0.269` [+0.054, +0.779] (p=0.1726) | `+0.498` [+0.099, +1.437] (p=0.1726) |
| q1_pure_attr | k10 | `+0.031` [-0.017, +0.069] (p=0.1726) | `17.7%` | `+0.300*` [+0.107, +0.720] (p=0.0134) | `+0.617*` [+0.218, +1.548] (p=0.0107) | `+0.966*` [+0.363, +2.096] (p=0.0107) |
| q1_pure_attr | k20 | `+0.027` [-0.026, +0.086] (p=0.5416) | `15.1%` | `+0.423**` [+0.198, +0.858] (p=0.0023) | `+0.869**` [+0.404, +1.810] (p=0.0023) | `+1.417**` [+0.706, +2.601] (p=0.0017) |
| p1_pretrain | k5 | `+0.002` [-0.001, +0.005] (p=0.4263) | `0.9%` | `+0.184` [-0.098, +0.751] (p=0.9032) | `+0.460` [-0.095, +1.665] (p=0.8077) | `+0.749` [-0.003, +1.984] (p=0.2166) |
| p1_pretrain | k10 | `+0.005` [-0.000, +0.010] (p=0.0676) | `2.7%` | `+0.285` [-0.020, +0.888] (p=0.5016) | `+0.685` [+0.086, +1.898] (p=0.3258) | `+1.137*` [+0.407, +2.293] (p=0.0353) |
| p1_pretrain | k20 | `+0.004` [-0.002, +0.011] (p=0.2412) | `2.5%` | `+0.401` [+0.083, +0.972] (p=0.1531) | `+0.968` [+0.324, +2.050] (p=0.0676) | `+1.680**` [+0.767, +2.868] (p=0.0052) |

## 12. RQ2 & RQ3 Training-Time Backward Gradient Gating (Level 8 & Pure-T1 vs. Pure-T2)

### 12.1 Developmental Rerouting (`gate_root_neurons - unblocked`, 2 Seeds `s42, s137`, Full Hop Breakdown)
| Model | Family | w1 ΔAUROC | wk ΔAUROC | ep ΔAUROC | Endpoint ΔQ1 | Endpoint ΔP1 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| Pythia-160M (2s) | active | `-0.0125` [-0.0370, +0.0061] (p=0.5830) | `+0.0097` [-0.0367, +0.0321] (p=0.2676) | `+0.0132` [-0.0038, +0.0341] (p=0.2439) | `+0.0851` [-0.0439, +0.2053] (p=0.1726) | `-0.0783` [-0.1992, +0.0270] (p=0.1937) |
| Pythia-160M (2s) | taxonomic | `-0.0182` [-0.0550, +0.0049] (p=0.8438) | `-0.0034` [-0.0758, +0.0324] (p=1.0000) | `-0.0040` [-0.0202, +0.0164] (p=0.6875) | `+0.0473` [-0.1028, +0.2101] (p=0.6406) | `-0.0328` [-0.2392, +0.1171] (p=0.8438) |
| Pythia-160M (2s) | spelling | `-0.0050` [-0.0397, +0.0240] (p=0.8438) | `+0.0271` [+0.0024, +0.0571] (p=0.2188) | `+0.0361` [+0.0064, +0.0617] (p=0.0938) | `+0.1355` [-0.1070, +0.2928] (p=0.2188) | `-0.1389` [-0.2499, -0.0386] (p=0.0938) |
| Pythia-160M (2s) | context | `+0.0948` [+0.0796, +0.1037] (p=0.1250) | `-0.0072` [-0.0474, +0.0507] (p=0.8750) | `+0.0488` [-0.0188, +0.1514] (p=0.6250) | `-0.0763` [-0.1620, +0.0490] (p=0.3750) | `-0.1081` [-0.3208, +0.0151] (p=0.3750) |
| SmolLM2-360M (2s) | active | `-0.0092***` [-0.0154, -0.0050] (p=0.0006) | `-0.0008` [-0.0035, +0.0035] (p=0.4263) | `-0.0002` [-0.0042, +0.0041] (p=0.8657) | `+0.0024` [-0.0097, +0.0163] (p=0.8077) | `-0.0057**` [-0.0095, -0.0023] (p=0.0067) |
| SmolLM2-360M (2s) | taxonomic | `-0.0120*` [-0.0210, -0.0050] (p=0.0234) | `+0.0011` [-0.0023, +0.0079] (p=1.0000) | `-0.0021` [-0.0080, +0.0037] (p=0.6875) | `+0.0063` [-0.0103, +0.0240] (p=0.5469) | `-0.0052` [-0.0099, -0.0003] (p=0.0781) |
| SmolLM2-360M (2s) | spelling | `-0.0054*` [-0.0105, -0.0029] (p=0.0312) | `-0.0034` [-0.0069, +0.0003] (p=0.2188) | `+0.0024` [-0.0018, +0.0089] (p=0.6250) | `-0.0028` [-0.0177, +0.0197] (p=0.6875) | `-0.0063*` [-0.0136, -0.0025] (p=0.0312) |
| SmolLM2-360M (2s) | context | `-0.0032` [-0.0075, +0.0008] (p=0.3750) | `-0.0097` [-0.0220, -0.0029] (p=0.2500) | `-0.0048` [-0.0108, -0.0011] (p=0.2500) | `-0.0072` [-0.0250, +0.0107] (p=0.6250) | `-0.0028` [-0.0144, +0.0032] (p=1.0000) |

### 12.2 SmolLM2-360M All 5 Level 8 Gating Modes (`mode - unblocked`, 2 Seeds `s42, s137`)
| Gating Mode (`- unblocked`) | Family | Endpoint ΔQ1 | Endpoint ΔP1 | Endpoint ΔAUROC |
| :--- | :---: | :--- | :--- | :--- |
| `gate_root_neurons` | active | `+0.002` [-0.010, +0.016] (p=0.8077) | `-0.006**` [-0.009, -0.002] (p=0.0067) | `-0.000` [-0.004, +0.004] (p=0.8657) |
| `gate_root_neurons` | taxonomic | `+0.006` [-0.010, +0.024] (p=0.5469) | `-0.005` [-0.010, -0.000] (p=0.0781) | `-0.002` [-0.008, +0.004] (p=0.6875) |
| `gate_root_neurons` | spelling | `-0.003` [-0.017, +0.020] (p=0.6875) | `-0.006*` [-0.014, -0.003] (p=0.0312) | `+0.002` [-0.002, +0.009] (p=0.6250) |
| `gate_root_neurons` | context | `-0.007` [-0.024, +0.011] (p=0.6250) | `-0.003` [-0.018, +0.003] (p=1.0000) | `-0.005` [-0.011, -0.001] (p=0.2500) |
| `gate_ctrl_neurons` | active | `+0.000` [-0.013, +0.011] (p=0.8552) | `-0.000` [-0.003, +0.002] (p=0.8552) | `-0.000` [-0.002, +0.003] (p=0.2334) |
| `gate_ctrl_neurons` | taxonomic | `+0.003` [-0.012, +0.017] (p=0.7422) | `-0.002` [-0.005, +0.001] (p=0.4609) | `+0.001` [-0.001, +0.006] (p=1.0000) |
| `gate_ctrl_neurons` | spelling | `-0.003` [-0.029, +0.012] (p=1.0000) | `+0.002` [+0.001, +0.005] (p=0.1562) | `-0.002` [-0.004, -0.000] (p=0.1562) |
| `gate_ctrl_neurons` | context | `-0.006` [-0.016, +0.005] (p=0.3750) | `+0.001` [-0.001, +0.004] (p=0.6250) | `+0.002` [+0.001, +0.005] (p=0.1250) |
| `gate_embed_only` | active | `+0.076` [-0.093, +0.255] (p=0.4631) | `+0.046` [+0.000, +0.087] (p=0.0906) | `+0.000` [-0.006, +0.005] (p=0.9097) |
| `gate_embed_only` | taxonomic | `+0.090` [-0.125, +0.393] (p=0.6406) | `+0.033` [-0.036, +0.078] (p=0.3828) | `+0.002` [-0.005, +0.009] (p=0.6875) |
| `gate_embed_only` | spelling | `+0.057` [-0.242, +0.232] (p=0.6875) | `+0.063` [-0.003, +0.129] (p=0.2188) | `-0.002` [-0.011, +0.006] (p=0.8438) |
| `gate_embed_only` | context | `+0.027` [-0.399, +0.454] (p=1.0000) | `-0.049` [-0.211, +0.017] (p=0.8750) | `+0.010` [-0.011, +0.023] (p=0.6250) |
| `gate_attn_only` | active | `-0.217` [-0.425, +0.039] (p=0.1189) | `-0.036` [-0.091, +0.082] (p=0.1189) | `+0.021` [-0.000, +0.046] (p=0.0771) |
| `gate_attn_only` | taxonomic | `-0.298` [-0.581, +0.084] (p=0.1484) | `-0.028` [-0.073, +0.052] (p=0.3125) | `+0.035` [+0.010, +0.073] (p=0.0625) |
| `gate_attn_only` | spelling | `-0.109` [-0.310, +0.286] (p=0.4375) | `-0.046` [-0.149, +0.222] (p=0.4375) | `+0.003` [-0.035, +0.025] (p=0.8438) |
| `gate_attn_only` | context | `+0.086` [-0.496, +0.933] (p=1.0000) | `+0.010` [-0.034, +0.051] (p=0.8750) | `+0.004` [-0.031, +0.062] (p=0.8750) |
| `gate_upstream` | active | `-0.163` [-0.379, +0.066] (p=0.1726) | `+0.017` [-0.038, +0.151] (p=0.7148) | `+0.021` [-0.006, +0.055] (p=0.2661) |
| `gate_upstream` | taxonomic | `-0.217` [-0.519, +0.147] (p=0.3125) | `+0.020` [-0.023, +0.058] (p=0.5469) | `+0.040` [+0.006, +0.090] (p=0.1562) |
| `gate_upstream` | spelling | `-0.091` [-0.327, +0.177] (p=0.4375) | `+0.014` [-0.106, +0.302] (p=0.4375) | `-0.004` [-0.043, +0.025] (p=1.0000) |
| `gate_upstream` | context | `+0.033` [-0.437, +0.611] (p=1.0000) | `-0.004` [-0.151, +0.052] (p=0.8750) | `+0.011` [-0.025, +0.058] (p=1.0000) |

### 12.3 Pythia-160M Upstream Split (`gate_embed_only`, `gate_attn_only`, `gate_upstream`, 2 Seeds `s42, s137`)
| Pythia-160M Contrast | Family | Endpoint ΔQ1 | w1 ΔAUROC | wk ΔAUROC | ep ΔAUROC |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `gate_upstream - unblocked` | all | `+0.014` [-0.327, +0.332] (p=0.9323) | `+0.041` [-0.005, +0.101] (p=0.1815) | `-0.003` [-0.089, +0.047] (p=0.6397) | `+0.012` [-0.029, +0.063] (p=0.7119) |
| `gate_upstream - unblocked` | taxonomic | `+0.095` [-0.251, +0.511] (p=0.7422) | `-0.002` [-0.051, +0.038] (p=0.9453) | `-0.064` [-0.219, +0.026] (p=0.6406) | `-0.066*` [-0.105, -0.032] (p=0.0156) |
| `gate_upstream - unblocked` | spelling | `-0.305` [-0.946, +0.553] (p=0.5625) | `+0.048` [-0.062, +0.135] (p=0.4375) | `+0.047` [-0.015, +0.136] (p=0.8438) | `+0.042` [+0.006, +0.081] (p=0.0938) |
| `gate_upstream - unblocked` | context | `+0.329` [-0.019, +0.723] (p=0.2500) | `+0.116` [+0.007, +0.281] (p=0.2500) | `+0.044` [+0.002, +0.114] (p=0.2500) | `+0.125` [+0.058, +0.231] (p=0.1250) |
| `gate_root - gate_ctrl` | all | `-0.014` [-0.150, +0.101] (p=1.0000) | `+0.006` [-0.013, +0.024] (p=0.4423) | `+0.002` [-0.021, +0.026] (p=0.7987) | `+0.024` [-0.010, +0.108] (p=0.4874) |
| `gate_root - gate_ctrl` | taxonomic | `-0.018` [-0.251, +0.148] (p=0.9453) | `-0.006` [-0.034, +0.011] (p=0.9453) | `-0.001` [-0.022, +0.049] (p=0.4609) | `-0.002` [-0.043, +0.021] (p=0.8125) |
| `gate_root - gate_ctrl` | spelling | `+0.075` [-0.233, +0.248] (p=0.5625) | `+0.022` [-0.030, +0.044] (p=0.4375) | `+0.022` [-0.044, +0.051] (p=0.4375) | `+0.006` [-0.048, +0.057] (p=1.0000) |
| `gate_root - gate_ctrl` | context | `-0.137` [-0.326, +0.004] (p=0.3750) | `+0.007` [-0.040, +0.056] (p=0.8750) | `-0.021` [-0.104, +0.011] (p=0.8750) | `+0.103` [-0.022, +0.321] (p=0.6250) |
| `gate_embed_only - unblocked` | all | `-0.014` [-0.164, +0.159] (p=0.7660) | `+0.028` [-0.005, +0.064] (p=0.2288) | `+0.012` [-0.016, +0.037] (p=0.3410) | `+0.004` [-0.026, +0.030] (p=0.8900) |
| `gate_embed_only - unblocked` | taxonomic | `-0.035` [-0.306, +0.332] (p=0.7422) | `-0.017` [-0.062, +0.019] (p=0.4609) | `-0.015` [-0.057, +0.020] (p=0.6172) | `-0.043` [-0.076, -0.012] (p=0.0781) |
| `gate_embed_only - unblocked` | spelling | `-0.077` [-0.282, +0.028] (p=0.8438) | `+0.042` [+0.010, +0.086] (p=0.1562) | `+0.040` [-0.006, +0.080] (p=0.2188) | `+0.045` [+0.017, +0.073] (p=0.0938) |
| `gate_embed_only - unblocked` | context | `+0.123` [-0.056, +0.381] (p=0.6250) | `+0.099` [+0.016, +0.153] (p=0.2500) | `+0.025` [-0.010, +0.052] (p=0.3750) | `+0.037` [-0.009, +0.080] (p=0.6250) |
| `gate_attn_only - unblocked` | all | `+0.023` [-0.250, +0.285] (p=0.8650) | `+0.033` [-0.012, +0.109] (p=0.4683) | `+0.025` [-0.070, +0.071] (p=0.1297) | `+0.008` [-0.019, +0.036] (p=0.6441) |
| `gate_attn_only - unblocked` | taxonomic | `+0.098` [-0.205, +0.507] (p=0.8438) | `-0.001` [-0.035, +0.032] (p=0.9453) | `-0.005` [-0.193, +0.087] (p=0.7422) | `-0.008` [-0.046, +0.021] (p=0.9375) |
| `gate_attn_only - unblocked` | spelling | `-0.209` [-0.771, +0.374] (p=0.5625) | `+0.008` [-0.098, +0.082] (p=1.0000) | `+0.059` [+0.013, +0.105] (p=0.0938) | `+0.012` [-0.025, +0.070] (p=1.0000) |
| `gate_attn_only - unblocked` | context | `+0.218` [-0.166, +0.492] (p=0.3750) | `+0.140` [-0.018, +0.358] (p=0.6250) | `+0.034` [-0.060, +0.102] (p=0.6250) | `+0.034` [-0.042, +0.086] (p=0.6250) |
| `gate_embed_only - gate_attn_only` | all | `-0.037` [-0.383, +0.228] (p=0.9323) | `-0.005` [-0.056, +0.040] (p=0.9661) | `-0.013` [-0.050, +0.054] (p=0.1815) | `-0.004` [-0.036, +0.036] (p=0.5791) |
| `gate_embed_only - gate_attn_only` | taxonomic | `-0.134` [-0.794, +0.270] (p=0.7422) | `-0.016` [-0.092, +0.039] (p=0.6406) | `-0.010` [-0.083, +0.133] (p=0.4609) | `-0.035` [-0.071, +0.021] (p=0.2188) |
| `gate_embed_only - gate_attn_only` | spelling | `+0.132` [-0.481, +0.601] (p=0.6875) | `+0.034` [-0.031, +0.105] (p=0.5625) | `-0.020` [-0.039, +0.002] (p=0.1562) | `+0.033` [-0.021, +0.085] (p=0.3125) |
| `gate_embed_only - gate_attn_only` | context | `-0.095` [-0.304, +0.069] (p=0.6250) | `-0.042` [-0.184, +0.074] (p=0.8750) | `-0.009` [-0.088, +0.070] (p=1.0000) | `+0.002` [-0.049, +0.101] (p=0.8750) |

### 12.4 Within-Model Pure-`T1` vs. Pure-`T2` Gradient Gating (`Pythia-160M`, `n=8` Taxonomic Each, 2 Seeds `s42, s137`)
| Cohort | Embed - Unbl. ep ΔAUROC | Attn - Unbl. ep ΔAUROC | Embed - Unbl. ΔQ1 | Attn - Unbl. ΔQ1 | Embed - Attn ΔQ1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Pure-T1 (single-token nonces, n=8) | `-0.036` [-0.069, -0.003] (p=0.1484) | `+0.015` [-0.013, +0.043] (p=0.4609) | `+0.000` [-0.239, +0.220] (p=0.9453) | `-0.034` [-0.372, +0.228] (p=1.0000) | `+0.035` [-0.226, +0.302] (p=0.9453) |
| Pure-T2 (two-token nonces, n=8) | `+0.014` [-0.024, +0.073] (p=0.9375) | `-0.007` [-0.024, +0.008] (p=0.6875) | `-0.046` [-0.307, +0.212] (p=0.9453) | `+0.055` [-0.365, +0.402] (p=0.9453) | `-0.101` [-0.578, +0.380] (p=0.5469) |

## 13. RQ3 Weight Localization (Level 7C Swaps) & Bridge-wk Fixed-Anchor Mediation Probes

### 13.1 Level 7C Five-Way Cross-Checkpoint Weight Swaps (`mlp_only - upstream_only`, `k=5`)
| Model | Family | Hop 1 (w1) MLP - Upstream | w1 Holm p_H | Bridge (wk) MLP - Upstream | Endpoint (e) MLP - Upstream |
| :--- | :---: | :--- | :---: | :--- | :--- |
| Pythia-160M (2s: s42, s137) | taxonomic | `+0.082*` [+0.033, +0.147] (p=0.0391) | `0.0469` | `-0.048` [-0.124, -0.011] (p=0.1094) | `-0.026` [-0.082, +0.026] (p=0.4688) |
| Pythia-160M (2s: s42, s137) | spelling | `-0.017` [-0.107, +0.023] (p=1.0000) | — | `-0.013` [-0.070, +0.040] (p=0.8438) | `-0.021` [-0.088, +0.032] (p=0.5625) |
| Pythia-160M (2s: s42, s137) | all | `+0.036` [-0.001, +0.075] (p=0.0524) | — | `-0.008` [-0.051, +0.038] (p=0.6397) | `-0.014` [-0.051, +0.018] (p=0.5791) |
| Pythia-160M (2s: s42, s137) | context | `+0.024` [-0.016, +0.055] (p=0.6250) | — | `+0.081` [-0.026, +0.176] (p=0.3750) | `+0.022` [-0.022, +0.057] (p=0.3750) |
| SmolLM2-360M (2s: s42, s137) | taxonomic | `+0.283*` [+0.128, +0.441] (p=0.0234) | `0.0469` | `-0.032` [-0.178, +0.037] (p=0.8438) | `+0.032` [+0.001, +0.069] (p=0.1875) |
| SmolLM2-360M (2s: s42, s137) | spelling | `-0.057` [-0.144, +0.017] (p=0.3125) | — | `+0.012` [-0.109, +0.176] (p=1.0000) | `+0.011` [-0.066, +0.055] (p=0.5625) |
| SmolLM2-360M (2s: s42, s137) | all | `+0.109` [+0.019, +0.231] (p=0.1454) | — | `-0.006` [-0.075, +0.053] (p=0.7337) | `+0.030` [-0.005, +0.059] (p=0.0730) |
| SmolLM2-360M (2s: s42, s137) | context | `+0.011` [-0.043, +0.068] (p=0.8750) | — | `+0.020` [-0.028, +0.057] (p=0.3750) | `+0.052` [-0.040, +0.134] (p=0.6250) |
| SmolLM2-1.7B (1s: s42) | taxonomic | `+0.273*` [+0.133, +0.371] (p=0.0156) | `0.0469` | `-0.064` [-0.271, +0.017] (p=0.6406) | `-0.033` [-0.102, +0.015] (p=0.3125) |
| SmolLM2-1.7B (1s: s42) | spelling | `-0.052` [-0.211, +0.007] (p=0.8438) | — | `-0.024` [-0.145, +0.029] (p=1.0000) | `-0.003` [-0.013, +0.018] (p=0.4375) |
| SmolLM2-1.7B (1s: s42) | all | `+0.108` [+0.021, +0.208] (p=0.0539) | — | `-0.041` [-0.141, +0.001] (p=0.4233) | `-0.008` [-0.045, +0.019] (p=0.5509) |
| SmolLM2-1.7B (1s: s42) | context | `+0.018` [-0.054, +0.067] (p=0.8750) | — | `-0.024` [-0.041, -0.009] (p=0.1250) | `+0.037` [-0.006, +0.102] (p=0.6250) |

### 13.2 Scaling-Ladder Level 7C Endpoint Weight Swaps (`Pythia-410M`, `Pythia-1.4B`, `SmolLM2-1.7B`, 2 Seeds)
| Model | Family | ΔAUROC (`mlp_only`) | ΔAUROC (`upstream_only`) | ΔAUROC (`full_trained`) | Interaction (`full - mlp - up`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| Pythia-410M (2s: s42, s137) | active | `+0.007` [-0.044, +0.049] (p=0.8552) | `-0.005` [-0.049, +0.039] (p=0.6698) | `+0.004` [-0.083, +0.075] (p=0.8077) | `+0.002` [-0.028, +0.026] (p=0.5830) |
| Pythia-410M (2s: s42, s137) | taxonomic | `-0.004` [-0.082, +0.059] (p=0.8438) | `-0.019` [-0.053, +0.008] (p=0.3125) | `-0.015` [-0.145, +0.073] (p=0.9453) | `+0.008` [-0.044, +0.041] (p=0.4609) |
| Pythia-410M (2s: s42, s137) | spelling | `+0.021` [-0.029, +0.068] (p=0.5625) | `+0.015` [-0.092, +0.095] (p=0.8438) | `+0.028` [-0.084, +0.140] (p=0.8438) | `-0.007` [-0.040, +0.018] (p=1.0000) |
| Pythia-410M (2s: s42, s137) | context | `+0.121` [-0.012, +0.382] (p=0.8750) | `+0.036` [-0.056, +0.122] (p=0.6250) | `+0.153` [-0.074, +0.526] (p=0.8750) | `-0.004` [-0.037, +0.015] (p=1.0000) |
| Pythia-1.4B (2s: s42, s137) | active | `+0.063` [+0.019, +0.140] (p=0.0676) | `+0.018` [-0.016, +0.053] (p=0.2958) | `+0.102` [+0.007, +0.241] (p=0.0785) | `+0.021` [-0.007, +0.060] (p=0.3258) |
| Pythia-1.4B (2s: s42, s137) | taxonomic | `+0.089` [+0.008, +0.206] (p=0.3125) | `+0.008` [-0.041, +0.057] (p=0.8438) | `+0.126` [-0.050, +0.337] (p=0.3828) | `+0.029` [-0.020, +0.092] (p=0.5469) |
| Pythia-1.4B (2s: s42, s137) | spelling | `+0.030` [-0.001, +0.054] (p=0.1562) | `+0.033` [+0.001, +0.089] (p=0.2188) | `+0.072*` [+0.030, +0.178] (p=0.0312) | `+0.009` [-0.004, +0.029] (p=0.4375) |
| Pythia-1.4B (2s: s42, s137) | context | `+0.026` [-0.012, +0.052] (p=0.3750) | `-0.019` [-0.036, +0.007] (p=0.2500) | `-0.004` [-0.036, +0.028] (p=0.6250) | `-0.011` [-0.032, +0.008] (p=0.6250) |
| SmolLM2-1.7B (2s: s137, s2025) | active | `+0.012` [-0.027, +0.060] (p=0.8077) | `+0.021` [+0.003, +0.042] (p=0.1189) | `-0.013` [-0.088, +0.043] (p=1.0000) | `-0.046` [-0.103, -0.013] (p=0.0785) |
| SmolLM2-1.7B (2s: s137, s2025) | taxonomic | `+0.015` [-0.052, +0.096] (p=0.9453) | `+0.031` [+0.001, +0.059] (p=0.1094) | `-0.023` [-0.146, +0.071] (p=0.9453) | `-0.069` [-0.153, -0.012] (p=0.1484) |
| SmolLM2-1.7B (2s: s137, s2025) | spelling | `+0.007` [-0.016, +0.028] (p=0.6875) | `+0.007` [-0.009, +0.031] (p=0.6875) | `-0.000` [-0.058, +0.036] (p=0.8438) | `-0.014` [-0.035, +0.007] (p=0.4375) |
| SmolLM2-1.7B (2s: s137, s2025) | context | `+0.077` [+0.015, +0.191] (p=0.2500) | `+0.027` [-0.001, +0.071] (p=0.3750) | `+0.084` [+0.006, +0.232] (p=0.2500) | `-0.019` [-0.032, -0.006] (p=0.2500) |

### 13.3 Dense-Checkpoint Temporal Precedence & Cross-Chain Linear Mediation
| Model | `t_onset(w1) <= t_onset(wk)` | Mean Half-Max Onset Step | Mediation `wk->ep ΔAUROC` (ab, BCa CI) | Mediation `wk->Q1` (ab, BCa CI) |
| :--- | :---: | :---: | :--- | :--- |
| Pythia-160M (V3.1) | 6/6 | w1=`480.0`, wk=`700.0` | `+0.0024` [-0.0088, +0.0314] | `-0.0043` [-0.0619, +0.0212] |
| SmolLM2-360M (V4.1) | 6/6 | w1=`541.7`, wk=`611.1` | `-0.0001` [-0.0093, +0.0128] | `+0.0127` [-0.0661, +0.1298] |
| SmolLM2-1.7B (V4.1) | 4/4 | w1=`1000.0`, wk=`1000.0` | `+0.0035` [-0.0059, +0.0273] | `-0.0112` [-0.1064, +0.0347] |

### 13.4 Direct Bridge-`wk` Probes (All 3 Models × All 4 Chain Families — Zero Family-Switching)
| Model | Family | Training `gate_wk_embed` ΔQ1 | wk-MLP AUROC | Inference wk-MLP Abl. ΔQ1 | Mid-Layer wk Resid. Proj. ΔQ1 | Mid-Layer wk Resid. Proj. ΔP1 |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| Pythia-160M | active | `+0.020` [-0.132, +0.166] (p=0.7609) | `1.0000` | `+0.015` [-0.008, +0.033] (p=0.1531) | `-0.101` [-0.459, +0.276] (p=0.6257) | `+0.284` [+0.055, +0.619] (p=0.0785) |
| Pythia-160M | taxonomic | `-0.004` [-0.171, +0.159] (p=0.9453) | `1.0000` | `+0.001` [-0.030, +0.030] (p=0.8438) | `-0.440` [-0.859, +0.028] (p=0.1484) | `+0.407` [+0.020, +0.905] (p=0.2500) |
| Pythia-160M | spelling | `+0.053` [-0.259, +0.300] (p=0.8438) | `1.0000` | `+0.033*` [+0.016, +0.049] (p=0.0312) | `+0.350` [-0.033, +0.849] (p=0.4375) | `+0.120` [-0.057, +0.288] (p=0.2188) |
| Pythia-160M | context | `-0.084` [-0.417, +0.170] (p=0.6250) | `1.0000` | `+0.048` [-0.013, +0.089] (p=0.2500) | `+0.749` [-0.037, +2.108] (p=0.3750) | `+0.269` [-0.218, +0.992] (p=0.6250) |
| SmolLM2-360M | active | `+0.008` [-0.036, +0.046] (p=0.7609) | `1.0000` | `+0.019` [-0.022, +0.061] (p=0.5016) | `-0.374` [-0.840, +0.078] (p=0.1726) | `+0.014` [-0.377, +0.257] (p=0.5830) |
| SmolLM2-360M | taxonomic | `-0.010` [-0.070, +0.038] (p=0.8438) | `1.0000` | `+0.006` [-0.047, +0.077] (p=0.9453) | `-0.532` [-1.127, -0.105] (p=0.1953) | `+0.032` [-0.237, +0.233] (p=0.7422) |
| SmolLM2-360M | spelling | `+0.031` [-0.027, +0.090] (p=0.5625) | `1.0000` | `+0.036` [-0.027, +0.080] (p=0.2188) | `-0.164` [-1.001, +0.608] (p=0.5625) | `-0.011` [-0.813, +0.463] (p=0.8438) |
| SmolLM2-360M | context | `-0.009` [-0.102, +0.026] (p=0.8750) | `1.0000` | `-0.007` [-0.043, +0.028] (p=0.8750) | `-0.555` [-1.272, +0.052] (p=0.3750) | `-0.962` [-1.911, -0.261] (p=0.2500) |
| SmolLM2-1.7B | active | — (not run) | `1.0000` | `+0.009` [-0.022, +0.048] (p=0.8552) | `-0.046` [-0.497, +1.118] (p=0.2676) | `-0.145` [-0.420, +0.036] (p=0.2676) |
| SmolLM2-1.7B | taxonomic | — (not run) | `1.0000` | `+0.006` [-0.033, +0.064] (p=0.9453) | `+0.364` [-0.366, +2.055] (p=0.8438) | `+0.015` [-0.127, +0.292] (p=0.8438) |
| SmolLM2-1.7B | spelling | — (not run) | `1.0000` | `+0.012` [-0.034, +0.069] (p=0.8438) | `-0.593*` [-1.025, -0.313] (p=0.0312) | `-0.359` [-0.851, -0.051] (p=0.1562) |
| SmolLM2-1.7B | context | — (not run) | `1.0000` | `-0.007` [-0.063, +0.030] (p=1.0000) | `+0.413` [+0.044, +1.072] (p=0.2500) | `-0.053` [-0.439, +0.530] (p=0.8750) |

## 14. Multiple-Testing Summary (Holm-Bonferroni & BH-FDR) & Early Calibration Record

| Primary Confirmatory Family (`master_tables.json`) | Tests (m) | Raw p < 0.05 | Holm-Bonferroni p_H < 0.05 |
| :--- | :---: | :---: | :---: |
| `rq3_primary_stage3b_level8_pythia160m` | 6 | 2 | 0 |
| `rq3_primary_stage3b_level8_smollm2_360m` | 6 | 0 | 0 |
| `exp1_primary_4hops` | 4 | 4 | 4 |
| `rq2_primary_track2_level7_smollm2_360m_v4_1` | 5 | 4 | 4 |
| `rq3_primary_swaps` | 3 | 3 | 3 |
| `rq2_primary_track2_level7_pythia_160m_v3_1` | 5 | 3 | 3 |
| `rq1_primary_stage4a_pythia160m_v3_1` | 9 | 1 | 0 |
| `rq2_primary_stage4a_pythia160m_v3_1` | 5 | 2 | 1 |
| `rq1_primary_stage4a_smollm2_360m_v4_1` | 9 | 1 | 0 |
| `rq3_primary_stage4b_upstream_split_pythia160m` | 12 | 0 | 0 |
| `rq3_primary_stage4b_upstream_split_smollm2_360m` | 12 | 0 | 0 |
| `rq1_primary_stage4c_smollm2_1_7b` | 9 | 1 | 0 |
| `rq2_primary_stage4c_smollm2_1_7b` | 2 | 1 | 1 |

> **Early Pre-Disjoint Calibration Stages (Preserved Intact):** Historical pilot calibration runs (`Stage 0 V1/V2` 14 runs), initial pre-disjoint corpora (`Stage 1 Pythia-160M V3` 16 runs; `Stage 2 SmolLM2-360M V4` 14 runs), and per-run training loss/drift logs remain preserved untouched in [`artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`](MASTER_EXPERIMENTAL_DOSSIER.md) and [`results/icml_rev_v1/backups/`](../results/icml_rev_v1/backups/).

## 15. Complete Phase 2 Orchestrated Job Ledger & Repository Artifact Index

- **Orchestrator Ledger (`results/icml_rev_v1/phase2/spawned_jobs.json`):** `123` total spawned entries on app `rg-phase2` (volume `rg-phase2-vol`): `canceled_preempt_cap`=6, `canceled_preemption_a10g`=3, `canceled_user_stop`=3, `completed`=102, `failed`=9.

### 15.1 Completed Entries by Wave (`spawned_jobs.json`)
| Wave / Category | Completed Container Jobs |
| :--- | ---: |
| `bootstrap` | 8 |
| `wave1` | 14 |
| `wave2` | 14 |
| `wave2_l7` | 2 |
| `wave3` | 16 |
| `wave3_l7` | 4 |
| `wave3_screen` | 2 |
| `wave4` | 16 |
| `wave4_screen` | 2 |
| `wave5` | 24 |

### 15.2 Canonical Repository Artifact Index
| Artifact | Path | Contents |
| :--- | :--- | :--- |
| **This Dossier** | `artifacts/FINAL_COMPLETE_EXPERIMENTS_DOSSIER.md` | Single 100% programmatically generated complete experimental record (all stages + Phases 0–2) |
| **Dossier Generator** | `scripts/build_final_dossier.py` | Deterministic script rebuilding this dossier directly from JSONs |
| **ICML 2027 Manuscript** | `paper/icml2027_final/main.pdf` (+ `main.tex`, `sections/`, `figures/`, `tables/`) | Submission-ready 8-page main body + References (pp. 9–10) + Appendix (pp. 11–17) |
| **Paper Asset Builder & Audit** | `scripts/build_paper_assets.py`, `scripts/audit_paper.py` | Programmatic figure/table builder + 46-check automated audit script |
| **Master Statistical JSON** | `artifacts/paper_stats/master_tables.json` | All Stage 1–4C + Exp 1 + Level 7/8 + Phase 2 consolidated statistics |
| **Phase 1 Summary & Report** | `results/icml_rev_v1/phase1_summary.json`, `PHASE1_EXECUTION_REPORT.md` | Lexical hygiene, dense mediation, resample+KL, single-edge cuts, `wk` probes, `135M` |
| **Phase 2 Summary & Report** | `results/icml_rev_v1/phase2_summary.json`, `PHASE2_EXECUTION_REPORT.md` | Waves 1–5 (98/98 runs), 3-seed parity, dual ladders, Batch 2 pooling, `co_occurring` DiD |
| **Derived Paper Stats** | `paper/icml2027_final/derived_paper_stats.json` | 2-seed Level 8 rerouting, `160M`/`360M` Level 7B FC->MK, Level 7C 5-way swaps |
| **Historical Stage 0–4C Dossier** | `artifacts/MASTER_EXPERIMENTAL_DOSSIER.md` | Preserved untouched baseline dossier (84 pre-revision runs + W&B/loss logs) |
| **Immutable Backups** | `results/icml_rev_v1/backups/` | `master_tables_pre_rev1.json`, `master_tables_pre_phase1_5.json` (untouched) |
