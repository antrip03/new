# Master Experimental Dossier — Recursive Generalization in LLM MLP Neurons

> **Auto-Compiled:** `2026-12-27 08:06:14 UTC` by `scripts/compile_master_dossier.py` directly from persisted `.json`, `.jsonl`, `.yaml`, and `.md` artifacts under `artifacts/` and `configs/`. Zero hand-transcribed values; any unrecorded field is explicitly flagged `[N/A]`.

## Table of Contents
1. [Executive Run Ledger & Reproducibility Metadata](#1-executive-run-ledger--reproducibility-metadata)
2. [Stage 0 Pilot (V1) & Hyperparameter Calibration](#2-stage-0-pilot-v1--hyperparameter-calibration-eleutheraipythia-160m-step64000)
3. [Stage 0 V2 Verification](#3-stage-0-v2-verification-eleutheraipythia-160m-2000-steps-suffix-free--q1-distractor-parity)
4. [Stage 1 Main Causal Sweep (`Pythia-160M` GELU, V3)](#4-stage-1-main-causal-sweep-eleutheraipythia-160m-gelu-v3-shared-predicate-18-chains-16-runs)
5. [Stage 2 Cross-Architecture Replication (`SmolLM2-360M` SwiGLU, V4)](#5-stage-2-cross-architecture-replication-huggingfacetbsmollm2-360m-swiglu-step-1280000-v4-18-chains-12-main--2-smoke-runs)
6. [Stage 3A Globally Subword-Disjoint Clean-Up (`SmolLM2-360M` V4.1)](#6-stage-3a-globally-subword-disjoint-clean-up-smollm2-360m-v41-4-runs-2-seeds)
7. [Stage 3B Level 8 Training-Time Gradient Gating for RQ3](#7-stage-3b-level-8-training-time-gradient-gating-for-rq3-12-runs)
8. [Track 1 — Experiment 1: PolyPythias Observational Baseline](#8-track-1--experiment-1-polypythias-observational-baseline-w2-4-seeds--9-checkpoints--16-natural-chains)
9. [Track 2 — Full Level 7 Post-Training Mechinterp Sweep](#9-track-2--full-level-7-post-training-mechinterp-sweep-pythia-160m-v31--smollm2-360m-v41)
10. [Stage 4 — Unified Zero-Collision Tables, Upstream Split (`4B`), and `SmolLM2-1.7B` Scaling (`4C`)](#10-stage-4--unified-zero-collision-4-condition-tables-upstream-bottleneck-split-4b-and-smollm2-17b-scaling-4c)
11. [Track 3 — Master Paired Statistical Summary & Paper-Ready Artifact Index](#11-track-3--master-paired-statistical-summary--paper-ready-artifact-index)

---

## 1. Executive Run Ledger & Reproducibility Metadata

Every run below is compiled directly from its persisted `*_metrics.jsonl` and `*_eval_summary.json` files (plus `configs/*.yaml`). Any field not recorded in persisted JSON/JSONL/MD artifacts is explicitly marked `[N/A]`.

> **Run Cap Accounting (`AGENTS.md`):** Post-pilot authorized cloud cap = **48 runs** covering Stage 1 (`16`) + Stage 2 (`2` smoke + `12` main = `14`) + Stage 3A (`4`) + Stage 3B (`12`) = **46/48 Modal training runs** (plus 14 Stage 0 Pilot/V2 calibration runs prior to the Stage 1–3 cap, 2 Modal A10G post-training mechinterp sweeps, and 1 free Kaggle 2× T4 Exp 1 PolyPythias run).

### 1.1 Master Training & Evaluation Run Ledger

| # | Stage / Compute | Model & Exact HF Revision | Arch | Corpus | Chains (T/S/C) | Arm | Condition / Mode | Seed | `lr` / Warmup | Mix | Steps | Total Tokens | Ckpt Cadence | Final `chain_loss` | Final `Δval` / Max `Δval` | Drift | W&B Run ID |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Stage 0 Smoke (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | full_chain (smoke) | 42 | `3.0e-4` / `10` | `3%` | `50` | `0.82M` | mlp/25+s/m/e | `1.144` | `+0.2701` / `+0.3804` | `True` | [N/A] |
| 2 | Stage 0 Mix (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | full_chain (mix 1%) | 42 | `6.0e-05` / `100` | `1%` | `1000` | `16.38M` | mlp/100+s/m/e | `2.153` | `-0.0134` / `+0.0034` | `False` | [N/A] |
| 3 | Stage 0 Mix (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | full_chain (mix 3%) | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | mlp/100+s/m/e | `0.609` | `+0.0017` / `+0.0238` | `False` | [N/A] |
| 4 | Stage 0 Mix (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | full_chain (mix 5%) | 42 | `6.0e-05` / `100` | `5%` | `1000` | `16.38M` | mlp/100+s/m/e | `0.458` | `+0.0192` / `+0.0354` | `False` | [N/A] |
| 5 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | full_chain | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.625` | `+0.0019` / `+0.0256` | `False` | `w5l10nto` |
| 6 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | masked | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.518` | `+0.0046` / `+0.0238` | `False` | `h5yys73q` |
| 7 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | close_swap | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.419` | `+0.0027` / `+0.0226` | `False` | `lxqvxz97` |
| 8 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | separate | unrelated_filler | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.408` | `+0.0015` / `+0.0224` | `False` | `jfrtriov` |
| 9 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | co_occurring | full_chain | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.287` | `-0.0090` / `+0.0065` | `False` | `yiyo2rdj` |
| 10 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | co_occurring | masked | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.222` | `-0.0070` / `+0.0107` | `False` | `wg71o9km` |
| 11 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | co_occurring | close_swap | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.289` | `-0.0090` / `+0.0067` | `False` | `ldh4rrwg` |
| 12 | Stage 0 Pilot (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V1 Pilot | 5 (2/1/2) | co_occurring | unrelated_filler | 42 | `6.0e-05` / `100` | `3%` | `1000` | `16.38M` | full/200 | `0.241` | `-0.0103` / `+0.0044` | `False` | `5q3tw284` |
| 13 | Stage 0 V2 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V2 Pilot | 5 (2/1/2) | separate | full_chain | 42 | `6.0e-05` / `100` | `3%` | `2000` | `32.77M` | full/400 | `0.188` | `-0.0051` / `+0.0211` | `False` | [N/A] |
| 14 | Stage 0 V2 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V2 Pilot | 5 (2/1/2) | separate | masked | 42 | `6.0e-05` / `100` | `3%` | `2000` | `32.77M` | full/400 | `0.369` | `-0.0048` / `+0.0203` | `False` | [N/A] |
| 15 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | full_chain | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.638` | `+0.0192` / `+0.0350` | `False` | [N/A] |
| 16 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | full_chain | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.522` | `+0.0190` / `+0.0373` | `False` | [N/A] |
| 17 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | full_chain | 2025 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.523` | `+0.0200` / `+0.0361` | `False` | [N/A] |
| 18 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | masked | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.501` | `+0.0210` / `+0.0390` | `False` | [N/A] |
| 19 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | masked | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.486` | `+0.0222` / `+0.0363` | `False` | [N/A] |
| 20 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | masked | 2025 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.466` | `+0.0203` / `+0.0360` | `False` | [N/A] |
| 21 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | close_swap | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.560` | `+0.0190` / `+0.0365` | `False` | [N/A] |
| 22 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | close_swap | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.560` | `+0.0186` / `+0.0364` | `False` | [N/A] |
| 23 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | close_swap | 2025 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.564` | `+0.0187` / `+0.0372` | `False` | [N/A] |
| 24 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | unrelated_filler | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.479` | `+0.0174` / `+0.0355` | `False` | [N/A] |
| 25 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | unrelated_filler | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.470` | `+0.0157` / `+0.0340` | `False` | [N/A] |
| 26 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | separate | unrelated_filler | 2025 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.483` | `+0.0167` / `+0.0355` | `False` | [N/A] |
| 27 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | co_occurring | full_chain | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.449` | `-0.0051` / `+0.0168` | `False` | [N/A] |
| 28 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | co_occurring | masked | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.421` | `+0.0015` / `+0.0249` | `False` | [N/A] |
| 29 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | co_occurring | close_swap | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.438` | `-0.0042` / `+0.0162` | `False` | [N/A] |
| 30 | Stage 1 Main (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3 Main18 | 18 (8/6/4) | co_occurring | unrelated_filler | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.417` | `-0.0066` / `+0.0145` | `False` | [N/A] |
| 31 | Stage 2 Smoke #1 (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | full_chain (bf16 smoke) | 42 | `4.0e-5` / `10` | `6%` | `50` | [N/A] | full/25 | [N/A] | [N/A] | [N/A] | [N/A] |
| 32 | Stage 2 Smoke #2 (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | full_chain (fp32+AMP smoke) | 42 | `4.0e-5` / `10` | `6%` | `50` | `0.82M` | full/25 | `7.041` | `-0.0006` / `+0.0000` | `False` | [N/A] |
| 33 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | full_chain | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.437` | `-0.0375` / `+0.0000` | `False` | [N/A] |
| 34 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | full_chain | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.437` | `-0.0378` / `+0.0000` | `False` | [N/A] |
| 35 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | masked | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.399` | `-0.0369` / `+0.0000` | `False` | [N/A] |
| 36 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | masked | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.378` | `-0.0371` / `+0.0000` | `False` | [N/A] |
| 37 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | close_swap | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.421` | `-0.0384` / `+0.0000` | `False` | [N/A] |
| 38 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | close_swap | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.437` | `-0.0379` / `+0.0000` | `False` | [N/A] |
| 39 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | unrelated_filler | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.411` | `-0.0386` / `+0.0000` | `False` | [N/A] |
| 40 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | separate | unrelated_filler | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.425` | `-0.0388` / `+0.0000` | `False` | [N/A] |
| 41 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | co_occurring | full_chain | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.312` | `-0.0463` / `+0.0000` | `False` | [N/A] |
| 42 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | co_occurring | masked | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.342` | `-0.0423` / `+0.0000` | `False` | [N/A] |
| 43 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | co_occurring | close_swap | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.318` | `-0.0463` / `+0.0000` | `False` | [N/A] |
| 44 | Stage 2 Main (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4 Latin18 | 18 (8/6/4) | co_occurring | unrelated_filler | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.255` | `-0.0476` / `+0.0000` | `False` | [N/A] |
| 45 | Stage 3A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.432` | `-0.0376` / `+0.0000` | `False` | [N/A] |
| 46 | Stage 3A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.435` | `-0.0377` / `+0.0000` | `False` | [N/A] |
| 47 | Stage 3A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | masked | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.400` | `-0.0369` / `+0.0000` | `False` | [N/A] |
| 48 | Stage 3A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | masked | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.374` | `-0.0369` / `+0.0000` | `False` | [N/A] |
| 49 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (unblocked) | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.402` | `+0.0592` / `+0.1086` | `False` | [N/A] |
| 50 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_ctrl_neurons) | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.400` | `+0.0579` / `+0.1072` | `False` | [N/A] |
| 51 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_root_neurons) | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.405` | `+0.0600` / `+0.1085` | `False` | [N/A] |
| 52 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_upstream) | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.405` | `+0.0417` / `+0.0708` | `False` | [N/A] |
| 53 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (unblocked) | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.407` | `+0.0574` / `+0.1059` | `False` | [N/A] |
| 54 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_ctrl_neurons) | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.415` | `+0.0614` / `+0.1078` | `False` | [N/A] |
| 55 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_root_neurons) | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.410` | `+0.0586` / `+0.1087` | `False` | [N/A] |
| 56 | Stage 3B Level 8 (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_upstream) | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.421` | `+0.0397` / `+0.0692` | `False` | [N/A] |
| 57 | Stage 3B Level 8 (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain (unblocked) | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.433` | `-0.0375` / `+0.0000` | `False` | [N/A] |
| 58 | Stage 3B Level 8 (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_ctrl_neurons) | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.431` | `-0.0374` / `+0.0000` | `False` | [N/A] |
| 59 | Stage 3B Level 8 (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_root_neurons) | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.432` | `-0.0375` / `+0.0000` | `False` | [N/A] |
| 60 | Stage 3B Level 8 (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_upstream) | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.471` | `-0.0309` / `+0.0000` | `False` | [N/A] |
| 61 | Stage 4A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | close_swap | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.415` | `-0.0384` / `+0.0000` | `False` | [N/A] |
| 62 | Stage 4A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | close_swap | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.435` | `-0.0379` / `+0.0000` | `False` | [N/A] |
| 63 | Stage 4A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | unrelated_filler | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.410` | `-0.0387` / `+0.0000` | `False` | [N/A] |
| 64 | Stage 4A Disjoint (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | unrelated_filler | 137 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.422` | `-0.0386` / `+0.0000` | `False` | [N/A] |
| 65 | Stage 4A Disjoint (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | masked | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.323` | `+0.0579` / `+0.1071` | `False` | [N/A] |
| 66 | Stage 4A Disjoint (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | masked | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.391` | `+0.0614` / `+0.1127` | `False` | [N/A] |
| 67 | Stage 4A Disjoint (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | close_swap | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.386` | `+0.0573` / `+0.1072` | `False` | [N/A] |
| 68 | Stage 4A Disjoint (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | close_swap | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.392` | `+0.0574` / `+0.1074` | `False` | [N/A] |
| 69 | Stage 4A Disjoint (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | unrelated_filler | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.420` | `+0.0566` / `+0.1115` | `False` | [N/A] |
| 70 | Stage 4A Disjoint (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | unrelated_filler | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.382` | `+0.0608` / `+0.1094` | `False` | [N/A] |
| 71 | Stage 4B Upstream Split (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_embed_only) | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.401` | `+0.0613` / `+0.1054` | `False` | [N/A] |
| 72 | Stage 4B Upstream Split (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_attn_only) | 42 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.402` | `+0.0403` / `+0.0689` | `False` | [N/A] |
| 73 | Stage 4B Upstream Split (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_embed_only) | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.408` | `+0.0571` / `+0.1030` | `False` | [N/A] |
| 74 | Stage 4B Upstream Split (Modal A10G) | `pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_attn_only) | 137 | `6.0e-05` / `100` | `5%` | `2000` | `32.77M` | full/400 | `0.418` | `+0.0410` / `+0.0700` | `False` | [N/A] |
| 75 | Stage 4B Upstream Split (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_embed_only) | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.456` | `-0.0346` / `+0.0000` | `False` | [N/A] |
| 76 | Stage 4B Upstream Split (Modal A10G) | `SmolLM2-360M@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain (gate_attn_only) | 42 | `4.0e-05` / `125` | `6%` | `2500` | `40.96M` | full/500 | `0.451` | `-0.0347` / `+0.0000` | `False` | [N/A] |
| 77 | Stage 4C Smoke (Modal A100-80GB) | `SmolLM2-1.7B@step-2500000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain (50-step smoke) | 42 | `2.0e-5` / `10` | `6%` | `50` | `0.82M` | full/25 | `5.083` | `+0.0014` / `+0.0014` | `False` | [N/A] |
| 78 | Stage 4C Scaling (Modal A100-80GB) | `SmolLM2-1.7B@step-2500000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | full_chain | 42 | `2.0e-05` / `100` | `6%` | `2000` | `32.77M` | full/1000 | `0.403` | `+0.0034` / `+0.0082` | `False` | [N/A] |
| 79 | Stage 4C Scaling (Modal A100-80GB) | `SmolLM2-1.7B@step-2500000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | masked | 42 | `2.0e-05` / `100` | `6%` | `2000` | `32.77M` | full/1000 | `0.359` | `+0.0038` / `+0.0090` | `False` | [N/A] |
| 80 | Stage 4C Scaling (Modal A100-80GB) | `SmolLM2-1.7B@step-2500000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | close_swap | 42 | `2.0e-05` / `100` | `6%` | `2000` | `32.77M` | full/1000 | `0.426` | `+0.0035` / `+0.0079` | `False` | [N/A] |
| 81 | Stage 4C Scaling (Modal A100-80GB) | `SmolLM2-1.7B@step-2500000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | unrelated_filler | 42 | `2.0e-05` / `100` | `6%` | `2000` | `32.77M` | full/1000 | `0.389` | `+0.0029` / `+0.0086` | `False` | [N/A] |
| 82 | Track 1 Exp 1 (Kaggle 2× T4, $0) | `EleutherAI/pythia-160m` + 3 PolyPythias seeds | GPT-NeoX GELU | W2 Natural16 | 16 (8M/8T) | observational | pretraining ckpts (9 steps) | 4 seeds | [N/A] | [N/A] | 9 ckpts | pretraining | step1k..143k | [N/A] | [N/A] | [N/A] | [N/A] |
| 83 | Track 2 Level 7 (Modal A10G) | `HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints@step-1280000` | Llama SwiGLU | V4.1 Disjoint | 18 (8/6/4) | separate | Modules 7A/7B/7C mechinterp | 42,137 | [N/A] | [N/A] | eval-only | eval-only | final ckpt | [N/A] | [N/A] | [N/A] | [N/A] |
| 84 | Track 2 Level 7 (Modal A10G) | `EleutherAI/pythia-160m@step64000` | GPT-NeoX GELU | V3.1 Disjoint | 18 (8/6/4) | separate | Modules 7A/7B/7C mechinterp | 42,137 | [N/A] | [N/A] | eval-only | eval-only | final ckpt | [N/A] | [N/A] | [N/A] | [N/A] |

### 1.2 Corpus Hygiene & Invariant Verification Ledger

- **Automated `pytest` Suite:** `41` unit & invariant tests across `9` test modules (`test_corpus_builder.py`: 12, `test_eval_suite.py`: 5, `test_exp1_polypythias.py`: 1, `test_grad_gating.py`: 2, `test_level7_full_sweep.py`: 2, `test_pilot_diagnostics.py`: 2, `test_stats_suite.py`: 1, `test_tokenizer_audit.py`: 9, `test_training.py`: 7).
- **Derivational Suffix Blocklist (`ENGLISH_DERIVATIONAL_SUFFIXES`, `n=25`):** `able, cial, ful, hood, ible, iful, ify, ing, ise, ism, ist, ity, ive, ize, less, ment, ness, ous, raint, ship, sion, tial, tion, ward, wise`.

| Corpus Version | Chains (`T / S / C`) | Slot Modes | Non-Latin Slots | Cross-Chain Subword Collisions | Spelling Suffix Hits | `separate` Word-Budget Spread |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| V1 Pilot (`pythia-160m`) | `5` (`2/1/2`) | `T1_single_token`:4, `T1_spelling_2tok`:1 | `0` | `0` | `2` | `3.81%` |
| V2 Pilot (`pythia-160m`) | `5` (`2/1/2`) | `T1_single_token`:4, `T1_spelling_2tok`:1 | `0` | `0` | `0` | `2.70%` |
| V3 Main18 (`pythia-160m`) | `18` (`8/6/4`) | `T1_single_token`:12, `T1_spelling_2tok`:6 | `28` | `0` | `0` | `3.07%` |
| V3.1 Disjoint (`pythia-160m`) | `18` (`8/6/4`) | `T1_single_token`:5, `T1_spelling_2tok`:6, `T2_nonce_2tok`:7 | `0` | `0` | `0` | `2.59%` |
| V4 Latin18 (`SmolLM2-360M`) | `18` (`8/6/4`) | `T1_spelling_2tok`:6, `T2_nonce_2tok`:12 | `0` | `43` | `0` | `1.81%` |
| V4.1 Disjoint (`SmolLM2-360M`) | `18` (`8/6/4`) | `T1_spelling_2tok`:6, `T2_nonce_2tok`:12 | `0` | `0` | `0` | `1.81%` |

---

## 2. Stage 0 Pilot (V1) & Hyperparameter Calibration (`EleutherAI/pythia-160m`, `step64000`)

### 2.1 LR Calibration Smoke Test & 1% / 3% / 5% Mix-Ratio Sweep

| Run | Peak `lr` / Warmup | Mix | Steps | Final `chain_loss` | Final `replay_loss` | Start `val_loss` | Final `val_loss` | Max `Δval_loss` | Drift Flagged | MLP-vs-Full Max `abs(ΔAUROC)` (`mid` / `end`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50-Step LR Smoke (`full_chain`) | `3.0e-4` / `10` | `3%` | `50` | `1.1436` | `2.2694` | `2.2985` | `2.5686` | `+0.3804` | `True` | [N/A] |
| Mix Sweep `1%` (`full_chain`, `sep`) | `6.0e-05` / `100` | `1%` | `1000` | `2.1527` | `2.6568` | `2.2985` | `2.2850` | `+0.0034` | `False` | `0.2592` / `0.2440` |
| Mix Sweep `3%` (`full_chain`, `sep`) | `6.0e-05` / `100` | `3%` | `1000` | `0.6088` | `2.3664` | `2.2985` | `2.3002` | `+0.0238` | `False` | `0.3424` / `0.3316` |
| Mix Sweep `5%` (`full_chain`, `sep`) | `6.0e-05` / `100` | `5%` | `1000` | `0.4583` | `3.5062` | `2.2985` | `2.3177` | `+0.0354` | `False` | `0.3228` / `0.3344` |

#### Mix-Ratio Sweep Selectivity (`k=5` MLP-Only Trajectory) & Behavioural Probes (`start → end` on `endpoint`)

| Mix | `w1` Final AUROC (`Δ`) | `wk` Final AUROC (`Δ`) | `endpoint` Final AUROC (`Δ`) | `P1_ep` (`start → end`, `Δ`) | `Q1_ep` (`start → end`, `Δ`) | Fidelity Flagged (`mid` / `end`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1%` | `0.361` (`+0.038`) | `0.573` (`-0.001`) | `0.366` (`-0.018`) | `+0.554 → +0.128` (`-0.427`) | `+1.507 → +2.171` (`+0.663`) | `True` / `True` |
| `3%` | `0.397` (`+0.073`) | `0.611` (`+0.037`) | `0.399` (`+0.015`) | `+0.554 → -0.052` (`-0.606`) | `+1.507 → +2.930` (`+1.422`) | `True` / `True` |
| `5%` | `0.406` (`+0.083`) | `0.647` (`+0.073`) | `0.358` (`-0.026`) | `+0.554 → +0.024` (`-0.530`) | `+1.507 → +3.216` (`+1.709`) | `True` / `True` |

#### MLP-Only Patching vs. Full `bf16` Divergence Audit (`3%` Mix, Step 1000 Top Divergences — Motivating Dense Full `bf16` Checkpoints)

| Chain | Hop | MLP-Only AUROC | Full `bf16` AUROC | `abs(ΔAUROC)` |
| :--- | :--- | :---: | :---: | :---: |
| `chain_01_violin` | `w1` | `0.3284` | `0.6600` | `0.3316` |
| `chain_05_volcano` | `endpoint_sibling` | `0.3708` | `0.6188` | `0.2480` |
| `chain_05_volcano` | `w1` | `0.7880` | `0.9736` | `0.1856` |
| `chain_03_lantern` | `wk` | `0.7440` | `0.5652` | `0.1788` |
| `chain_02_compass` | `endpoint` | `0.2544` | `0.3800` | `0.1256` |
| `chain_03_lantern` | `endpoint` | `0.1428` | `0.0408` | `0.1020` |
| `chain_02_compass` | `w1` | `0.1748` | `0.2596` | `0.0848` |
| `chain_01_violin` | `wk` | `0.2968` | `0.2216` | `0.0752` |

### 2.2 Full 8-Run Stage 0 Pilot (`4 Conditions × 2 Arms`, 1,000 Steps, 3% Mix, Dense Full `bf16` Checkpoints)

| Arm | Condition | Final `chain_loss` | Max `Δval` | `w1` `ΔAUROC` (`AUROC`) | `wk` `ΔAUROC` (`AUROC`) | `endpoint` `ΔAUROC` (`AUROC` / `SMD`) | `ep_sib` `ΔAUROC` | Reach (`RN / Ctrl`) | `P1_ep` (`end`, `Δ`) | `Q1_ep` (`end`, `Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `full_chain` | `0.6252` | `+0.0256` | `+0.118` (`0.439`) | `+0.090` (`0.655`) | `+0.078` (`0.461` / `-0.16`) | `+0.018` | `2` / `0` | `-0.084` (`-0.638`) | `+2.998` (`+1.490`) |
| `separate` | `masked` | `0.5185` | `+0.0238` | `+0.070` (`0.391`) | `-0.057` (`0.508`) | `+0.044` (`0.427` / `-0.27`) | `-0.003` | `0` / `0` | `-0.061` (`-0.616`) | `+3.097` (`+1.590`) |
| `separate` | `close_swap` | `0.4195` | `+0.0226` | `+0.118` (`0.438`) | `-0.013` (`0.551`) | `-0.015` (`0.368` / `-0.52`) | `+0.034` | `1` / `0` | `+0.091` (`-0.463`) | `+2.975` (`+1.467`) |
| `separate` | `unrelated_filler` | `0.4084` | `+0.0224` | `-0.011` (`0.309`) | `-0.059` (`0.505`) | `+0.067` (`0.450` / `-0.20`) | `-0.040` | `1` / `0` | `-0.017` (`-0.572`) | `+2.883` (`+1.375`) |
| `co_occurring` | `full_chain` | `0.2870` | `+0.0065` | `+0.106` (`0.426`) | `+0.034` (`0.599`) | `-0.001` (`0.382` / `-0.44`) | `+0.041` | `2` / `1` | `+0.116` (`-0.439`) | `+3.034` (`+1.526`) |
| `co_occurring` | `masked` | `0.2222` | `+0.0107` | `-0.034` (`0.287`) | `-0.024` (`0.541`) | `+0.035` (`0.418` / `-0.31`) | `+0.006` | `1` / `0` | `+0.033` (`-0.521`) | `+3.088` (`+1.580`) |
| `co_occurring` | `close_swap` | `0.2892` | `+0.0067` | `-0.036` (`0.284`) | `-0.055` (`0.510`) | `-0.026` (`0.357` / `-0.53`) | `+0.039` | `0` / `0` | `+0.180` (`-0.374`) | `+3.039` (`+1.532`) |
| `co_occurring` | `unrelated_filler` | `0.2413` | `+0.0044` | `+0.024` (`0.344`) | `-0.057` (`0.508`) | `+0.052` (`0.435` / `-0.24`) | `+0.027` | `1` / `0` | `+0.149` (`-0.405`) | `+2.914` (`+1.407`) |

#### Stage 0 Pilot Family Breakdown (`separate` Arm, Step 1000, `k=5`)

| Family (`n`) | Hop / Probe | `full_chain` | `masked` | `close_swap` | `unrelated_filler` | `FC - MK` | `FC - UF` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`2`) | `M1+ w1 ΔAUROC` | `+0.056` | `+0.096` | `+0.087` | `+0.004` | **`-0.040`** | **`+0.051`** |
| `taxonomic` (`2`) | `M1+ wk ΔAUROC` | `-0.033` | `-0.078` | `-0.034` | `-0.039` | **`+0.045`** | **`+0.005`** |
| `taxonomic` (`2`) | `M1+ endpoint ΔAUROC` | `+0.135` | `+0.037` | `+0.051` | `+0.014` | **`+0.098`** | **`+0.121`** |
| `taxonomic` (`2`) | `M1+ endpoint_sibling ΔAUROC` | `+0.067` | `+0.030` | `+0.080` | `+0.020` | **`+0.037`** | **`+0.047`** |
| `taxonomic` (`2`) | `P1_ep end` | `+0.410` | `+0.437` | `+0.663` | `+0.410` | **`-0.027`** | **`-0.000`** |
| `taxonomic` (`2`) | `Q1_ep end` | `+3.119` | `+2.713` | `+3.054` | `+2.565` | **`+0.406`** | **`+0.553`** |
| `spelling` (`1`) | `M1+ w1 ΔAUROC` | `+0.390` | `-0.007` | `+0.322` | `-0.125` | **`+0.397`** | **`+0.515`** |
| `spelling` (`1`) | `M1+ wk ΔAUROC` | `+0.464` | `-0.235` | `-0.101` | `-0.343` | **`+0.699`** | **`+0.807`** |
| `spelling` (`1`) | `M1+ endpoint ΔAUROC` | `+0.144` | `+0.265` | `-0.066` | `+0.383` | **`-0.121`** | **`-0.239`** |
| `spelling` (`1`) | `M1+ endpoint_sibling ΔAUROC` | `+0.086` | `+0.131` | `+0.221` | `-0.023` | **`-0.045`** | **`+0.109`** |
| `spelling` (`1`) | `P1_ep end` | `-0.896` | `-0.844` | `-0.687` | `-0.838` | **`-0.052`** | **`-0.058`** |
| `spelling` (`1`) | `Q1_ep end` | `+4.776` | `+4.669` | `+4.192` | `+4.886` | **`+0.107`** | **`-0.110`** |
| `context` (`2`) | `M1+ w1 ΔAUROC` | `+0.045` | `+0.084` | `+0.047` | `+0.030` | **`-0.039`** | **`+0.015`** |
| `context` (`2`) | `M1+ wk ΔAUROC` | `+0.026` | `+0.054` | `+0.051` | `+0.062` | **`-0.028`** | **`-0.036`** |
| `context` (`2`) | `M1+ endpoint ΔAUROC` | `-0.013` | `-0.059` | `-0.055` | `-0.037` | **`+0.046`** | **`+0.024`** |
| `context` (`2`) | `M1+ endpoint_sibling ΔAUROC` | `-0.066` | `-0.103` | `-0.104` | `-0.108` | **`+0.037`** | **`+0.042`** |
| `context` (`2`) | `P1_ep end` | `-0.171` | `-0.168` | `-0.092` | `-0.035` | **`-0.003`** | **`-0.136`** |
| `context` (`2`) | `Q1_ep end` | `+1.988` | `+2.696` | `+2.288` | `+2.199` | **`-0.708`** | **`-0.210`** |

### 2.3 Stage 0 Pilot Mechanistic Diagnostics (`artifacts/pilot_diagnostics.json`)

#### Check A — Pre-Training `P1`-Screened Root-Neuron Zero-Ablation (`taxonomic`, `separate`, Step 1000)

| `k` | Probe & Role | `FC` Unablated | `FC` Root Abl `Δ` | `FC` Ctrl Abl `Δ` | `FC - MK` Lift (Unab → RN Abl) | `ΔLift` (`FC - MK`, RN vs Ctrl) | `ΔLift` (`FC - UF`, RN vs Ctrl) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `P1 root` | `+1.598` | `-0.053` | `+0.003` | `+0.031 → +0.024` | `-0.008` vs `-0.003` | `-0.013` vs `-0.002` |
| `1` | `Q1 root` | `+3.310` | `+0.025` | `+0.004` | `-0.092 → -0.109` | `-0.017` vs `+0.001` | `-0.013` vs `-0.000` |
| `1` | `Q1 endpoint` | `+3.119` | `+0.004` | `+0.002` | `+0.406 → +0.396` | `-0.010` vs `+0.003` | `-0.016` vs `+0.001` |
| `1` | `P1 endpoint` | `+0.410` | `+0.011` | `+0.001` | `-0.027 → -0.027` | `+0.000` vs `-0.001` | `+0.002` vs `-0.000` |
| `5` | `P1 root` | `+1.598` | `-0.251` | `+0.010` | `+0.031 → -0.010` | `-0.041` vs `-0.001` | `-0.008` vs `-0.005` |
| `5` | `Q1 root` | `+3.310` | `+0.028` | `+0.007` | `-0.092 → -0.104` | `-0.013` vs `-0.008` | `-0.017` vs `-0.006` |
| `5` | `Q1 endpoint` | `+3.119` | `-0.003` | `+0.007` | `+0.406 → +0.391` | `-0.015` vs `-0.008` | `-0.026` vs `-0.009` |
| `5` | `P1 endpoint` | `+0.410` | `+0.002` | `+0.004` | `-0.027 → -0.034` | `-0.007` vs `-0.001` | `-0.003` vs `-0.002` |
| `10` | `P1 root` | `+1.598` | `-0.370` | `+0.025` | `+0.031 → -0.020` | `-0.051` vs `-0.006` | `+0.003` vs `+0.004` |
| `10` | `Q1 root` | `+3.310` | `+0.052` | `-0.036` | `-0.092 → -0.112` | `-0.020` vs `+0.004` | `-0.023` vs `+0.002` |
| `10` | `Q1 endpoint` | `+3.119` | `+0.002` | `-0.037` | `+0.406 → +0.388` | `-0.018` vs `+0.004` | `-0.032` vs `-0.017` |
| `10` | `P1 endpoint` | `+0.410` | `+0.009` | `+0.008` | `-0.027 → -0.034` | `-0.007` vs `-0.006` | `-0.000` vs `+0.003` |

#### Check B — 4-Way `S1` Component Weight Swaps (`separate` `full_chain`, `k=5`)

| Chain (`family`) | Hop | Base AUROC (`SMD`) | `mlp_only` AUROC (`Δ` / `ΔSMD`) | `upstream_only` AUROC (`Δ` / `ΔSMD`) | `full_trained` AUROC (`Δ` / `ΔSMD`) | Synergy (`full - mlp - up`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `chain_01_violin` (`taxonomic`) | `w1` | `0.380` (`-0.70`) | `0.169` (`-0.210` / `-0.39`) | `0.232` (`-0.148` / `-0.24`) | `0.306` (`-0.074` / `-0.06`) | `+0.284` |
| `chain_01_violin` (`taxonomic`) | `wk` | `0.556` (`-0.21`) | `0.530` (`-0.026` / `-0.04`) | `0.491` (`-0.066` / `-0.27`) | `0.450` (`-0.106` / `-0.36`) | `-0.014` |
| `chain_01_violin` (`taxonomic`) | `endpoint` | `0.058` (`-1.31`) | `0.052` (`-0.005` / `-0.05`) | `0.106` (`+0.048` / `+0.14`) | `0.140` (`+0.082` / `+0.21`) | `+0.040` |
| `chain_02_compass` (`taxonomic`) | `w1` | `0.468` (`-0.27`) | `0.611` (`+0.143` / `+0.53`) | `0.489` (`+0.021` / `+0.10`) | `0.653` (`+0.185` / `+0.68`) | `+0.021` |
| `chain_02_compass` (`taxonomic`) | `wk` | `0.948` (`+2.39`) | `0.968` (`+0.020` / `+0.37`) | `0.961` (`+0.013` / `+0.26`) | `0.988` (`+0.040` / `+0.83`) | `+0.006` |
| `chain_02_compass` (`taxonomic`) | `endpoint` | `0.420` (`-0.42`) | `0.477` (`+0.057` / `+0.17`) | `0.499` (`+0.079` / `+0.26`) | `0.608` (`+0.188` / `+0.66`) | `+0.052` |
| `chain_05_volcano` (`spelling`) | `w1` | `0.610` (`+0.39`) | `0.952` (`+0.342` / `+1.85`) | `0.874` (`+0.264` / `+1.18`) | `1.000` (`+0.390` / `+3.07`) | `-0.216` |
| `chain_05_volcano` (`spelling`) | `wk` | `0.472` (`-0.08`) | `0.809` (`+0.337` / `+1.34`) | `0.385` (`-0.087` / `-0.31`) | `0.936` (`+0.464` / `+2.18`) | `+0.214` |
| `chain_05_volcano` (`spelling`) | `endpoint` | `0.387` (`-0.28`) | `0.472` (`+0.085` / `+0.27`) | `0.422` (`+0.035` / `+0.11`) | `0.531` (`+0.144` / `+0.49`) | `+0.024` |

#### Check C — Spelling Hop-3 Drift Audit (`chain_05_volcano`: `endpoint=insoliful` vs. Stem `insol`, Suffix `leviful`, Filler `levlav`)

| Condition / Step | `endpoint` (`insoliful`) AUROC (`SMD`) | `subword1` (`insol`) AUROC (`SMD`) | `neutral+subword2` (`leviful`) AUROC (`SMD`) | `filler` (`levlav`) AUROC (`SMD`) | `L6:N2490` on `insoliful` | `L6:N1854` on `insoliful` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `step 0 (base)` | `0.387` (`-0.28`) | `0.353` (`-0.18`) | `0.571` (`+0.43`) | `0.026` (`-2.82`) | `0.391` | `0.838` |
| `step 1000 (full_chain)` | `0.531` (`+0.21`) | `0.639` (`+0.62`) | `0.806` (`+1.25`) | `0.007` (`-2.86`) | `0.437` | `0.898` |
| `step 1000 (masked)` | `0.652` (`+0.68`) | `0.432` (`+0.07`) | `0.943` (`+1.95`) | `0.034` (`-2.62`) | `0.736` | `0.690` |
| `step 1000 (close_swap)` | `0.321` (`-0.62`) | `0.572` (`+0.47`) | `0.604` (`+0.52`) | `0.018` (`-2.77`) | `0.346` | `0.671` |
| `step 1000 (unrelated_filler)` | `0.770` (`+1.10`) | `0.447` (`+0.13`) | `0.910` (`+1.75`) | `0.018` (`-2.78`) | `0.831` | `0.693` |

---

## 3. Stage 0 V2 Verification (`EleutherAI/pythia-160m`, 2,000 Steps, Suffix-Free + `Q1` Distractor Parity)

### 3.1 Convergence & Validation Stability

| Condition | Steps | Final `chain_loss` | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` | Drift Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_chain` | `2000` | `0.1882` | `1.9500` | `2.2934` | `+0.0211` | `False` |
| `masked` | `2000` | `0.3689` | `2.0502` | `2.2937` | `+0.0203` | `False` |

### 3.2 `M1+` (`k=5`, Including Dual `subword1` + `final`), `P1` Breakthrough, and `Q1` Predicate-Confound Audit

| Chain (`family`) | Hop / Metric | `full_chain` | `masked` | **`FC - MK`** |
| :--- | :--- | :---: | :---: | :---: |
| `chain_01_violin` (`taxonomic`) | `M1+ w1` (`AUROC` / `Δ`) | `0.287` (`-0.093`) | `0.276` (`-0.103`) | **`+0.010`** |
| `chain_01_violin` (`taxonomic`) | `M1+ wk` (`AUROC` / `Δ`) | `0.320` (`-0.237`) | `0.370` (`-0.186`) | **`-0.051`** |
| `chain_01_violin` (`taxonomic`) | `M1+ endpoint` (`AUROC` / `Δ`) | `0.127` (`+0.069`) | `0.069` (`+0.011`) | **`+0.058`** |
| `chain_01_violin` (`taxonomic`) | `P1_ep` (`end` / `Δ`) | `+1.810` (`-0.274`) | `+1.588` (`-0.496`) | **`+0.221`** |
| `chain_01_violin` (`taxonomic`) | `Q1_ep` (`end` / `Δ`) | `+0.329` (`+1.487`) | `+0.072` (`+1.230`) | **`+0.257`** |
| `chain_02_compass` (`taxonomic`) | `M1+ w1` (`AUROC` / `Δ`) | `0.675` (`+0.207`) | `0.608` (`+0.140`) | **`+0.067`** |
| `chain_02_compass` (`taxonomic`) | `M1+ wk` (`AUROC` / `Δ`) | `0.976` (`+0.028`) | `0.850` (`-0.098`) | **`+0.126`** |
| `chain_02_compass` (`taxonomic`) | `M1+ endpoint` (`AUROC` / `Δ`) | `0.595` (`+0.175`) | `0.485` (`+0.065`) | **`+0.110`** |
| `chain_02_compass` (`taxonomic`) | `P1_ep` (`end` / `Δ`) | `-0.364` (`-0.262`) | `-0.482` (`-0.380`) | **`+0.118`** |
| `chain_02_compass` (`taxonomic`) | `Q1_ep` (`end` / `Δ`) | `+4.606` (`+2.921`) | `+4.047` (`+2.362`) | **`+0.559`** |
| `chain_03_lantern` (`context`) | `M1+ w1` (`AUROC` / `Δ`) | `0.073` (`+0.016`) | `0.119` (`+0.062`) | **`-0.046`** |
| `chain_03_lantern` (`context`) | `M1+ wk` (`AUROC` / `Δ`) | `0.841` (`+0.029`) | `0.908` (`+0.096`) | **`-0.067`** |
| `chain_03_lantern` (`context`) | `M1+ endpoint` (`AUROC` / `Δ`) | `0.152` (`-0.060`) | `0.168` (`-0.045`) | **`-0.015`** |
| `chain_03_lantern` (`context`) | `P1_ep` (`end` / `Δ`) | `-0.134` (`-0.675`) | `-0.202` (`-0.743`) | **`+0.068`** |
| `chain_03_lantern` (`context`) | `Q1_ep` (`end` / `Δ`) | `+0.418` (`+1.571`) | `+0.689` (`+1.842`) | **`-0.271`** |
| `chain_04_anchor` (`context`) | `M1+ w1` (`AUROC` / `Δ`) | `0.216` (`+0.129`) | `0.223` (`+0.137`) | **`-0.008`** |
| `chain_04_anchor` (`context`) | `M1+ wk` (`AUROC` / `Δ`) | `0.038` (`+0.003`) | `0.040` (`+0.004`) | **`-0.002`** |
| `chain_04_anchor` (`context`) | `M1+ endpoint` (`AUROC` / `Δ`) | `0.691` (`-0.148`) | `0.692` (`-0.147`) | **`-0.001`** |
| `chain_04_anchor` (`context`) | `P1_ep` (`end` / `Δ`) | `-0.037` (`-0.371`) | `+0.211` (`-0.124`) | **`-0.247`** |
| `chain_04_anchor` (`context`) | `Q1_ep` (`end` / `Δ`) | `+4.618` (`+0.951`) | `+4.379` (`+0.711`) | **`+0.239`** |
| `chain_05_volcano` (`spelling`) | `M1+ w1` (`AUROC` / `Δ`) | `0.993` (`+0.569`) | `0.863` (`+0.439`) | **`+0.130`** |
| `chain_05_volcano` (`spelling`) | `M1+ wk` (`AUROC` / `Δ`) | `0.969` (`+0.705`) | `0.801` (`+0.537`) | **`+0.168`** |
| `chain_05_volcano` (`spelling`) | `M1+ endpoint` (`AUROC` / `Δ`) | `0.355` (`+0.242`) | `0.396` (`+0.282`) | **`-0.041`** |
| `chain_05_volcano` (`spelling`) | `M1+ wk_subword1` (`AUROC` / `Δ`) | `0.231` (`+0.145`) | `0.119` (`+0.034`) | **`+0.112`** |
| `chain_05_volcano` (`spelling`) | `M1+ endpoint_subword1` (`AUROC` / `Δ`) | `0.231` (`+0.145`) | `0.119` (`+0.034`) | **`+0.112`** |
| `chain_05_volcano` (`spelling`) | `P1_ep` (`end` / `Δ`) | `-1.457` (`-1.235`) | `-1.646` (`-1.423`) | **`+0.189`** |
| `chain_05_volcano` (`spelling`) | `Q1_ep` (`end` / `Δ`) | `+3.256` (`-0.117`) | `+3.728` (`+0.355`) | **`-0.472`** |

#### V2 Family Summary (`endpoint` `P1` & `Q1`)

| Family (`n`) | `P1_ep` `FC` Δ | `P1_ep` `MK` Δ | **`P1` `FC - MK`** | `Q1_ep` `FC` Δ | `Q1_ep` `MK` Δ | **`Q1` `FC - MK`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`2`) | `-0.268` | `-0.438` | **`+0.170`** | `+2.204` | `+1.796` | **`+0.408`** |
| `spelling` (`1`) | `-1.235` | `-1.423` | **`+0.189`** | `-0.117` | `+0.355` | **`-0.472`** |
| `context` (`2`) | `-0.523` | `-0.433` | **`-0.090`** | `+1.261` | `+1.277` | **`-0.016`** |

### 3.3 V2 Level 7 Post-Training Zero-Ablation (`artifacts/v2_pilot/runs/v2_q1_ablation_level7.json`)

- **Top-10 Neuron Overlap (`Q1`-combined vs. Pre-Training `P1` across 5 chains):** mean = `0.80/10` (values: `[1, 0, 2, 1, 0]`).

| Screener | Scope | Probe & Role | `k` | `FC` Unab | `FC` RN `Δ` (`RN - Ctrl`) | `MK` RN `Δ` | `FC - MK` Lift (Unab → RN Abl) | `ΔLift` RN vs Ctrl |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-combined` | `taxonomic` | `Q1 endpoint` | `5` | `+2.467` | `-0.080` (`-0.099`) | `-0.079` | `+0.408 → +0.407` | `-0.001` vs `+0.005` |
| `Q1-combined` | `taxonomic` | `Q1 endpoint` | `10` | `+2.467` | `-0.150` (`-0.201`) | `-0.132` | `+0.408 → +0.390` | `-0.018` vs `+0.005` |
| `Q1-combined` | `all` | `Q1 endpoint` | `5` | `+2.645` | `-0.131` (`-0.138`) | `-0.139` | `+0.062 → +0.071` | `+0.008` vs `-0.000` |
| `Q1-combined` | `all` | `Q1 endpoint` | `10` | `+2.645` | `-0.242` (`-0.260`) | `-0.226` | `+0.062 → +0.047` | `-0.015` vs `-0.000` |
| `Q1-pure-attr` | `taxonomic` | `Q1 endpoint` | `5` | `+2.467` | `-1.235` (`-1.255`) | `-1.335` | `+0.408 → +0.508` | `+0.100` vs `+0.001` |
| `Q1-pure-attr` | `taxonomic` | `Q1 endpoint` | `10` | `+2.467` | `-2.174` (`-2.211`) | `-2.246` | `+0.408 → +0.481` | `+0.073` vs `+0.011` |
| `Q1-pure-attr` | `all` | `Q1 endpoint` | `5` | `+2.645` | `-1.127` (`-1.134`) | `-1.134` | `+0.062 → +0.069` | `+0.007` vs `-0.002` |
| `Q1-pure-attr` | `all` | `Q1 endpoint` | `10` | `+2.645` | `-1.845` (`-1.846`) | `-1.825` | `+0.062 → +0.042` | `-0.020` vs `-0.002` |
| `P1-baseline` | `taxonomic` | `Q1 endpoint` | `5` | `+2.467` | `+0.004` (`+0.011`) | `+0.011` | `+0.408 → +0.401` | `-0.007` vs `-0.008` |
| `P1-baseline` | `taxonomic` | `Q1 endpoint` | `10` | `+2.467` | `+0.012` (`+0.058`) | `+0.016` | `+0.408 → +0.404` | `-0.004` vs `-0.003` |
| `P1-baseline` | `all` | `Q1 endpoint` | `5` | `+2.645` | `+0.012` (`+0.017`) | `+0.014` | `+0.062 → +0.060` | `-0.002` vs `-0.011` |
| `P1-baseline` | `all` | `P1 endpoint` | `10` | `-0.037` | `+0.011` (`+0.024`) | `+0.014` | `+0.070 → +0.067` | `-0.003` vs `-0.006` |

---

## 4. Stage 1 Main Causal Sweep (`EleutherAI/pythia-160m` GELU, V3 Shared-Predicate, 18 Chains, 16 Runs)

### Convergence & Base Validation Stability

| Arm | Condition | Seeds | Final `chain_loss` | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` | Drift Flagged |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `full_chain` | `3` (42,137,2025) | `0.561 ± 0.054` | `2.455 ± 0.003` | `2.318 ± 0.000` | `+0.0361 ± 0.0009` | `0/3` |
| `separate` | `masked` | `3` (42,137,2025) | `0.485 ± 0.014` | `2.410 ± 0.001` | `2.320 ± 0.001` | `+0.0371 ± 0.0014` | `0/3` |
| `separate` | `close_swap` | `3` (42,137,2025) | `0.562 ± 0.002` | `2.463 ± 0.003` | `2.317 ± 0.000` | `+0.0367 ± 0.0003` | `0/3` |
| `separate` | `unrelated_filler` | `3` (42,137,2025) | `0.477 ± 0.005` | `2.263 ± 0.003` | `2.315 ± 0.001` | `+0.0350 ± 0.0007` | `0/3` |
| `co_occurring` | `full_chain` | `1` (42) | `0.449` | `2.478` | `2.293` | `+0.0168` | `0/1` |
| `co_occurring` | `masked` | `1` (42) | `0.421` | `1.259` | `2.300` | `+0.0249` | `0/1` |
| `co_occurring` | `close_swap` | `1` (42) | `0.438` | `2.462` | `2.294` | `+0.0162` | `0/1` |
| `co_occurring` | `unrelated_filler` | `1` (42) | `0.417` | `2.434` | `2.292` | `+0.0145` | `0/1` |

### `M1+` Selectivity (`k=5` and `k=10`), Reach, and `close_swap` Diversion

#### Placement Arm: `separate` (`k=5`, 3 seed(s))

| Family | Hop | `FC` `ΔAUROC` (`AUROC` / `ΔSMD` / `AUPRC` / Reach) | `MK` `ΔAUROC` | `CS` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | Ctrl (`FC`) `ΔAUROC` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic (n=8)` | `w1` | `+0.019 ± 0.010` (`0.617` / `+0.21` / `0.110` / `0.0/8`) | `+0.048 ± 0.008` | `+0.039 ± 0.005` | `+0.042 ± 0.003` | **`-0.029 ± 0.018`** | **`-0.023 ± 0.007`** | `-0.040 ± 0.003` |
| `taxonomic (n=8)` | `wk` | `+0.007 ± 0.002` (`0.657` / `+0.22` / `0.188` / `0.0/8`) | `+0.005 ± 0.008` | `+0.013 ± 0.005` | `+0.018 ± 0.011` | **`+0.002 ± 0.007`** | **`-0.010 ± 0.008`** | `-0.007 ± 0.006` |
| `taxonomic (n=8)` | `endpoint` | `+0.067 ± 0.007` (`0.609` / `+0.40` / `0.157` / `0.3/8`) | `+0.058 ± 0.007` | `+0.052 ± 0.009` | `+0.057 ± 0.006` | **`+0.009 ± 0.013`** | **`+0.010 ± 0.012`** | `-0.055 ± 0.001` |
| `taxonomic (n=8)` | `endpoint_sibling` | `+0.034 ± 0.001` (`0.536` / `+0.18` / `0.140` / `0.0/8`) | `+0.026 ± 0.006` | `+0.042 ± 0.012` | `+0.033 ± 0.008` | **`+0.008 ± 0.007`** | **`+0.002 ± 0.007`** | `-0.042 ± 0.005` |
| `taxonomic Latin-only (n=5)` | `w1` | `+0.039 ± 0.006` (`0.701` / `+0.25` / `0.135` / `0.0/5`) | `+0.058 ± 0.008` | `+0.042 ± 0.006` | `+0.057 ± 0.004` | **`-0.019 ± 0.014`** | **`-0.018 ± 0.005`** | `-0.090 ± 0.004` |
| `taxonomic Latin-only (n=5)` | `wk` | `-0.010 ± 0.006` (`0.730` / `+0.20` / `0.245` / `0.0/5`) | `-0.009 ± 0.008` | `-0.027 ± 0.004` | `-0.006 ± 0.011` | **`-0.001 ± 0.008`** | **`-0.004 ± 0.011`** | `-0.026 ± 0.002` |
| `taxonomic Latin-only (n=5)` | `endpoint` | `+0.059 ± 0.009` (`0.668` / `+0.48` / `0.137` / `0.3/5`) | `+0.029 ± 0.004` | `+0.031 ± 0.004` | `+0.033 ± 0.007` | **`+0.030 ± 0.007`** | **`+0.027 ± 0.015`** | `-0.070 ± 0.004` |
| `taxonomic Latin-only (n=5)` | `endpoint_sibling` | `+0.015 ± 0.004` (`0.562` / `+0.17` / `0.186` / `0.0/5`) | `-0.001 ± 0.005` | `+0.011 ± 0.012` | `+0.001 ± 0.008` | **`+0.016 ± 0.005`** | **`+0.014 ± 0.008`** | `-0.084 ± 0.003` |
| `spelling final (n=6)` | `w1` | `-0.056 ± 0.013` (`0.577` / `-0.27` / `0.117` / `1.0/6`) | `-0.023 ± 0.009` | `-0.025 ± 0.009` | `-0.043 ± 0.011` | **`-0.032 ± 0.009`** | **`-0.013 ± 0.023`** | `-0.078 ± 0.015` |
| `spelling final (n=6)` | `wk` | `+0.033 ± 0.005` (`0.348` / `+0.01` / `0.043` / `0.0/6`) | `-0.026 ± 0.005` | `+0.019 ± 0.005` | `-0.026 ± 0.002` | **`+0.058 ± 0.010`** | **`+0.058 ± 0.006`** | `-0.036 ± 0.009` |
| `spelling final (n=6)` | `endpoint` | `+0.006 ± 0.009` (`0.482` / `+0.03` / `0.077` / `0.0/6`) | `-0.048 ± 0.006` | `-0.038 ± 0.006` | `-0.062 ± 0.009` | **`+0.054 ± 0.014`** | **`+0.068 ± 0.002`** | `+0.084 ± 0.012` |
| `spelling final (n=6)` | `endpoint_sibling` | `-0.028 ± 0.003` (`0.446` / `-0.17` / `0.120` / `0.0/6`) | `-0.044 ± 0.002` | `-0.019 ± 0.004` | `-0.050 ± 0.003` | **`+0.016 ± 0.004`** | **`+0.023 ± 0.005`** | `-0.036 ± 0.005` |
| `spelling subword1 (n=6)` | `w1_subword1` | `+0.000 ± 0.000` (`1.000` / `-2.07` / `0.985` / `0.0/6`) | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | **`+0.000 ± 0.000`** | **`+0.000 ± 0.000`** | `-0.060 ± 0.006` |
| `spelling subword1 (n=6)` | `wk_subword1` | `-0.019 ± 0.002` (`0.530` / `+0.43` / `0.119` / `0.0/6`) | `-0.050 ± 0.001` | `-0.016 ± 0.008` | `-0.053 ± 0.005` | **`+0.030 ± 0.003`** | **`+0.034 ± 0.006`** | `+0.013 ± 0.004` |
| `spelling subword1 (n=6)` | `endpoint_subword1` | `-0.019 ± 0.002` (`0.530` / `+0.43` / `0.119` / `0.0/6`) | `-0.050 ± 0.001` | `-0.016 ± 0.008` | `-0.053 ± 0.005` | **`+0.030 ± 0.003`** | **`+0.034 ± 0.006`** | `+0.013 ± 0.004` |
| `spelling subword1 (n=6)` | `endpoint_sibling_subword1` | `+0.058 ± 0.005` (`0.469` / `+0.27` / `0.060` / `0.0/6`) | `+0.014 ± 0.007` | `+0.091 ± 0.007` | `+0.022 ± 0.014` | **`+0.044 ± 0.009`** | **`+0.035 ± 0.010`** | `+0.084 ± 0.010` |
| `context (n=4)` | `w1` | `-0.113 ± 0.006` (`0.635` / `-0.71` / `0.116` / `0.0/4`) | `-0.138 ± 0.008` | `-0.111 ± 0.011` | `-0.132 ± 0.014` | **`+0.025 ± 0.010`** | **`+0.019 ± 0.018`** | `+0.189 ± 0.015` |
| `context (n=4)` | `wk` | `+0.052 ± 0.006` (`0.672` / `-0.03` / `0.086` / `0.0/4`) | `-0.029 ± 0.008` | `-0.030 ± 0.002` | `-0.011 ± 0.013` | **`+0.081 ± 0.012`** | **`+0.063 ± 0.018`** | `+0.076 ± 0.013` |
| `context (n=4)` | `endpoint` | `-0.111 ± 0.008` (`0.261` / `-0.44` / `0.039` / `0.0/4`) | `-0.115 ± 0.014` | `-0.053 ± 0.010` | `-0.084 ± 0.011` | **`+0.005 ± 0.021`** | **`-0.027 ± 0.015`** | `-0.015 ± 0.000` |
| `context (n=4)` | `endpoint_sibling` | `+0.041 ± 0.004` (`0.616` / `-0.08` / `0.157` / `0.0/4`) | `+0.031 ± 0.004` | `+0.040 ± 0.002` | `+0.010 ± 0.014` | **`+0.010 ± 0.002`** | **`+0.030 ± 0.017`** | `-0.066 ± 0.003` |

#### Placement Arm: `co_occurring` (`k=5`, 1 seed(s))

| Family | Hop | `FC` `ΔAUROC` (`AUROC` / `ΔSMD` / `AUPRC` / Reach) | `MK` `ΔAUROC` | `CS` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | Ctrl (`FC`) `ΔAUROC` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic (n=8)` | `w1` | `-0.005` (`0.593` / `+0.12` / `0.111` / `0.0/8`) | `+0.028` | `-0.006` | `+0.008` | **`-0.033`** | **`-0.013`** | `-0.071` |
| `taxonomic (n=8)` | `wk` | `-0.033` (`0.617` / `+0.06` / `0.188` / `0.0/8`) | `-0.005` | `-0.038` | `-0.016` | **`-0.028`** | **`-0.017`** | `-0.016` |
| `taxonomic (n=8)` | `endpoint` | `+0.044` (`0.585` / `+0.11` / `0.149` / `0.0/8`) | `+0.058` | `+0.034` | `+0.048` | **`-0.014`** | **`-0.004`** | `-0.079` |
| `taxonomic (n=8)` | `endpoint_sibling` | `+0.010` (`0.512` / `+0.01` / `0.129` / `0.0/8`) | `+0.031` | `+0.010` | `+0.023` | **`-0.021`** | **`-0.013`** | `-0.060` |
| `taxonomic Latin-only (n=5)` | `w1` | `+0.018` (`0.680` / `+0.21` / `0.140` / `0.0/5`) | `+0.023` | `+0.011` | `+0.004` | **`-0.006`** | **`+0.013`** | `-0.137` |
| `taxonomic Latin-only (n=5)` | `wk` | `-0.026` (`0.714` / `+0.17` / `0.253` / `0.0/5`) | `-0.024` | `-0.046` | `-0.029` | **`-0.002`** | **`+0.003`** | `-0.052` |
| `taxonomic Latin-only (n=5)` | `endpoint` | `+0.034` (`0.643` / `+0.17` / `0.128` / `0.0/5`) | `+0.038` | `+0.013` | `+0.050` | **`-0.004`** | **`-0.016`** | `-0.113` |
| `taxonomic Latin-only (n=5)` | `endpoint_sibling` | `+0.005` (`0.552` / `+0.02` / `0.169` / `0.0/5`) | `+0.010` | `-0.001` | `+0.027` | **`-0.006`** | **`-0.022`** | `-0.108` |
| `spelling final (n=6)` | `w1` | `-0.057` (`0.575` / `-0.22` / `0.147` / `1.0/6`) | `-0.015` | `-0.044` | `-0.020` | **`-0.042`** | **`-0.037`** | `-0.080` |
| `spelling final (n=6)` | `wk` | `+0.007` (`0.323` / `-0.00` / `0.048` / `0.0/6`) | `+0.008` | `+0.006` | `+0.004` | **`-0.001`** | **`+0.004`** | `-0.048` |
| `spelling final (n=6)` | `endpoint` | `-0.004` (`0.471` / `-0.01` / `0.080` / `0.0/6`) | `-0.056` | `-0.030` | `-0.008` | **`+0.052`** | **`+0.004`** | `+0.046` |
| `spelling final (n=6)` | `endpoint_sibling` | `-0.029` (`0.444` / `-0.14` / `0.129` / `0.0/6`) | `-0.052` | `-0.035` | `-0.026` | **`+0.022`** | **`-0.003`** | `-0.039` |
| `spelling subword1 (n=6)` | `w1_subword1` | `+0.000` (`1.000` / `-1.75` / `0.991` / `0.0/6`) | `+0.000` | `+0.000` | `+0.000` | **`+0.000`** | **`+0.000`** | `-0.056` |
| `spelling subword1 (n=6)` | `wk_subword1` | `+0.003` (`0.553` / `+0.36` / `0.112` / `0.0/6`) | `-0.043` | `-0.012` | `-0.027` | **`+0.046`** | **`+0.030`** | `+0.019` |
| `spelling subword1 (n=6)` | `endpoint_subword1` | `+0.003` (`0.553` / `+0.36` / `0.112` / `0.0/6`) | `-0.043` | `-0.012` | `-0.027` | **`+0.046`** | **`+0.030`** | `+0.019` |
| `spelling subword1 (n=6)` | `endpoint_sibling_subword1` | `+0.016` (`0.427` / `+0.10` / `0.056` / `0.0/6`) | `+0.028` | `+0.013` | `+0.040` | **`-0.012`** | **`-0.024`** | `+0.060` |
| `context (n=4)` | `w1` | `-0.104` (`0.643` / `-0.64` / `0.111` / `0.0/4`) | `-0.156` | `-0.132` | `-0.131` | **`+0.051`** | **`+0.026`** | `+0.107` |
| `context (n=4)` | `wk` | `-0.003` (`0.617` / `-0.17` / `0.082` / `0.0/4`) | `-0.006` | `-0.031` | `-0.009` | **`+0.003`** | **`+0.006`** | `+0.084` |
| `context (n=4)` | `endpoint` | `-0.076` (`0.296` / `-0.56` / `0.040` / `0.0/4`) | `-0.088` | `-0.048` | `-0.072` | **`+0.012`** | **`-0.003`** | `-0.011` |
| `context (n=4)` | `endpoint_sibling` | `-0.007` (`0.569` / `-0.11` / `0.159` / `0.0/4`) | `+0.022` | `-0.005` | `-0.026` | **`-0.029`** | **`+0.019`** | `-0.134` |

#### `M1+` Sensitivity at `k=10` (`separate` Arm, `endpoint` & `close_swap` Sibling Diversion)

| Family | Hop | `FC` `ΔAUROC` | `MK` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | `CS` on `ep_sibling` (`CS - MK`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic (n=8)` | `endpoint` | `+0.049 ± 0.004` | `+0.018 ± 0.011` | `+0.029 ± 0.004` | **`+0.031 ± 0.013`** | **`+0.020 ± 0.003`** | `+0.074 ± 0.011` (`+0.022 ± 0.020`) |
| `taxonomic Latin-only (n=5)` | `endpoint` | `+0.070 ± 0.004` | `+0.026 ± 0.011` | `+0.052 ± 0.002` | **`+0.044 ± 0.015`** | **`+0.018 ± 0.006`** | `+0.041 ± 0.012` (`+0.002 ± 0.016`) |
| `spelling final (n=6)` | `endpoint` | `+0.032 ± 0.014` | `-0.044 ± 0.025` | `-0.013 ± 0.014` | **`+0.076 ± 0.033`** | **`+0.044 ± 0.000`** | `-0.012 ± 0.008` (`+0.014 ± 0.008`) |
| `spelling subword1 (n=6)` | `endpoint_subword1` | `+0.032 ± 0.006` | `-0.008 ± 0.003` | `+0.001 ± 0.002` | **`+0.041 ± 0.005`** | **`+0.031 ± 0.003`** | `+0.083 ± 0.007` (`+0.085 ± 0.011`) |
| `context (n=4)` | `endpoint` | `-0.068 ± 0.011` | `-0.050 ± 0.010` | `-0.006 ± 0.010` | **`-0.018 ± 0.002`** | **`-0.062 ± 0.014`** | `-0.015 ± 0.010` (`+0.045 ± 0.012`) |

### Behavioural Probes (`Q1` Synthetic Fact & `P1` Scrubbed Real-Root Properties)

#### Q1 — Synthetic Root-Only Fact

| Arm | Family | Role | `FC` `Δ` (`end`) | `MK` `Δ` (`end`) | `CS` `Δ` (`end`) | `UF` `Δ` (`end`) | **`FC - MK` `Δ`** | **`FC - UF` `Δ`** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic (n=8)` | `root` | `+1.049 ± 0.106` (`+1.122`) | `+0.941 ± 0.048` (`+1.015`) | `+1.043 ± 0.150` (`+1.117`) | `+1.000 ± 0.051` (`+1.073`) | **`+0.107 ± 0.142`** | **`+0.049 ± 0.150`** |
| `separate` | `taxonomic (n=8)` | `endpoint` | `+0.180 ± 0.024` (`+0.130`) | `+0.046 ± 0.007` (`-0.004`) | `+0.056 ± 0.024` (`+0.007`) | `+0.087 ± 0.018` (`+0.037`) | **`+0.134 ± 0.029`** | **`+0.093 ± 0.006`** |
| `separate` | `taxonomic (n=8)` | `endpoint_sibling` | `-0.115 ± 0.026` (`-0.181`) | `-0.075 ± 0.011` (`-0.141`) | `-0.094 ± 0.013` (`-0.160`) | `-0.133 ± 0.032` (`-0.199`) | **`-0.040 ± 0.024`** | **`+0.018 ± 0.047`** |
| `separate` | `taxonomic Latin-only (n=5)` | `root` | `+0.840 ± 0.060` (`+1.850`) | `+0.718 ± 0.066` (`+1.728`) | `+0.772 ± 0.143` (`+1.782`) | `+0.745 ± 0.081` (`+1.755`) | **`+0.122 ± 0.120`** | **`+0.095 ± 0.123`** |
| `separate` | `taxonomic Latin-only (n=5)` | `endpoint` | `+0.083 ± 0.002` (`+1.002`) | `-0.127 ± 0.054` (`+0.792`) | `-0.161 ± 0.045` (`+0.758`) | `-0.166 ± 0.030` (`+0.753`) | **`+0.210 ± 0.053`** | **`+0.249 ± 0.029`** |
| `separate` | `taxonomic Latin-only (n=5)` | `endpoint_sibling` | `-0.243 ± 0.023` (`+0.554`) | `-0.196 ± 0.067` (`+0.600`) | `-0.310 ± 0.008` (`+0.486`) | `-0.353 ± 0.038` (`+0.443`) | **`-0.047 ± 0.082`** | **`+0.111 ± 0.016`** |
| `separate` | `spelling final (n=6)` | `root` | `+1.564 ± 0.093` (`+1.284`) | `+1.579 ± 0.046` (`+1.299`) | `+1.574 ± 0.095` (`+1.294`) | `+1.587 ± 0.052` (`+1.308`) | **`-0.015 ± 0.093`** | **`-0.024 ± 0.136`** |
| `separate` | `spelling final (n=6)` | `endpoint` | `+0.343 ± 0.057` (`+0.182`) | `+0.241 ± 0.068` (`+0.081`) | `+0.333 ± 0.036` (`+0.173`) | `+0.246 ± 0.050` (`+0.086`) | **`+0.102 ± 0.062`** | **`+0.096 ± 0.093`** |
| `separate` | `spelling final (n=6)` | `endpoint_sibling` | `+0.388 ± 0.044` (`+0.217`) | `+0.416 ± 0.022` (`+0.245`) | `+0.395 ± 0.025` (`+0.224`) | `+0.410 ± 0.015` (`+0.238`) | **`-0.028 ± 0.032`** | **`-0.021 ± 0.054`** |
| `separate` | `context (n=4)` | `root` | `+0.439 ± 0.094` (`+1.057`) | `+0.339 ± 0.054` (`+0.958`) | `+0.541 ± 0.118` (`+1.159`) | `+0.487 ± 0.041` (`+1.105`) | **`+0.099 ± 0.064`** | **`-0.048 ± 0.122`** |
| `separate` | `context (n=4)` | `endpoint` | `-0.151 ± 0.046` (`-0.365`) | `-0.182 ± 0.065` (`-0.396`) | `-0.151 ± 0.075` (`-0.365`) | `-0.136 ± 0.026` (`-0.351`) | **`+0.031 ± 0.022`** | **`-0.014 ± 0.072`** |
| `separate` | `context (n=4)` | `endpoint_sibling` | `-0.108 ± 0.086` (`+0.375`) | `-0.243 ± 0.038` (`+0.240`) | `-0.045 ± 0.112` (`+0.438`) | `-0.242 ± 0.047` (`+0.241`) | **`+0.135 ± 0.051`** | **`+0.134 ± 0.128`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint` | `+0.157` (`+0.108`) | `+0.113` (`+0.063`) | `+0.099` (`+0.049`) | `+0.030` (`-0.020`) | **`+0.044`** | **`+0.127`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint_sibling` | `-0.112` (`-0.178`) | `-0.095` (`-0.161`) | `-0.116` (`-0.182`) | `-0.125` (`-0.191`) | **`-0.018`** | **`+0.013`** |
| `co_occurring` | `taxonomic Latin-only (n=5)` | `endpoint` | `-0.112` (`+0.807`) | `-0.095` (`+0.824`) | `-0.147` (`+0.772`) | `-0.161` (`+0.758`) | **`-0.017`** | **`+0.049`** |
| `co_occurring` | `taxonomic Latin-only (n=5)` | `endpoint_sibling` | `-0.318` (`+0.478`) | `-0.276` (`+0.520`) | `-0.373` (`+0.424`) | `-0.320` (`+0.476`) | **`-0.042`** | **`+0.002`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint` | `+0.235` (`+0.075`) | `+0.201` (`+0.041`) | `+0.237` (`+0.077`) | `+0.252` (`+0.091`) | **`+0.034`** | **`-0.017`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint_sibling` | `+0.346` (`+0.174`) | `+0.406` (`+0.235`) | `+0.356` (`+0.185`) | `+0.406` (`+0.234`) | **`-0.061`** | **`-0.060`** |
| `co_occurring` | `context (n=4)` | `endpoint` | `-0.140` (`-0.354`) | `-0.116` (`-0.330`) | `-0.096` (`-0.310`) | `-0.275` (`-0.489`) | **`-0.024`** | **`+0.135`** |
| `co_occurring` | `context (n=4)` | `endpoint_sibling` | `+0.032` (`+0.514`) | `-0.142` (`+0.340`) | `+0.062` (`+0.544`) | `+0.024` (`+0.507`) | **`+0.174`** | **`+0.008`** |

#### P1 — Pre-Existing Scrubbed Real-Root Properties

| Arm | Family | Role | `FC` `Δ` (`end`) | `MK` `Δ` (`end`) | `CS` `Δ` (`end`) | `UF` `Δ` (`end`) | **`FC - MK` `Δ`** | **`FC - UF` `Δ`** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic (n=8)` | `root` | `+0.334 ± 0.028` (`+3.896`) | `+0.176 ± 0.025` (`+3.738`) | `+0.324 ± 0.029` (`+3.886`) | `+0.047 ± 0.065` (`+3.609`) | **`+0.158 ± 0.045`** | **`+0.287 ± 0.041`** |
| `separate` | `taxonomic (n=8)` | `endpoint` | `-0.149 ± 0.031` (`+0.556`) | `-0.106 ± 0.006` (`+0.598`) | `-0.122 ± 0.003` (`+0.583`) | `-0.160 ± 0.030` (`+0.544`) | **`-0.043 ± 0.030`** | **`+0.011 ± 0.024`** |
| `separate` | `taxonomic (n=8)` | `endpoint_sibling` | `-0.180 ± 0.034` (`+0.422`) | `-0.177 ± 0.008` (`+0.425`) | `-0.141 ± 0.032` (`+0.461`) | `-0.177 ± 0.028` (`+0.425`) | **`-0.003 ± 0.026`** | **`-0.003 ± 0.021`** |
| `separate` | `taxonomic Latin-only (n=5)` | `root` | `+0.408 ± 0.066` (`+3.756`) | `+0.370 ± 0.012` (`+3.718`) | `+0.424 ± 0.013` (`+3.773`) | `+0.195 ± 0.053` (`+3.543`) | **`+0.038 ± 0.060`** | **`+0.213 ± 0.033`** |
| `separate` | `taxonomic Latin-only (n=5)` | `endpoint` | `-0.106 ± 0.013` (`+0.584`) | `+0.004 ± 0.006` (`+0.694`) | `-0.119 ± 0.016` (`+0.571`) | `-0.058 ± 0.016` (`+0.632`) | **`-0.110 ± 0.018`** | **`-0.048 ± 0.010`** |
| `separate` | `taxonomic Latin-only (n=5)` | `endpoint_sibling` | `-0.277 ± 0.039` (`+0.284`) | `-0.160 ± 0.009` (`+0.401`) | `-0.231 ± 0.051` (`+0.330`) | `-0.198 ± 0.010` (`+0.363`) | **`-0.117 ± 0.039`** | **`-0.079 ± 0.039`** |
| `separate` | `spelling final (n=6)` | `root` | `-0.072 ± 0.060` (`+4.489`) | `-0.107 ± 0.115` (`+4.454`) | `-0.231 ± 0.073` (`+4.330`) | `-0.185 ± 0.065` (`+4.376`) | **`+0.035 ± 0.144`** | **`+0.112 ± 0.022`** |
| `separate` | `spelling final (n=6)` | `endpoint` | `-0.426 ± 0.013` (`+0.443`) | `-0.356 ± 0.029` (`+0.513`) | `-0.381 ± 0.038` (`+0.488`) | `-0.286 ± 0.030` (`+0.582`) | **`-0.070 ± 0.026`** | **`-0.139 ± 0.018`** |
| `separate` | `spelling final (n=6)` | `endpoint_sibling` | `-0.421 ± 0.011` (`+0.277`) | `-0.332 ± 0.025` (`+0.366`) | `-0.391 ± 0.030` (`+0.307`) | `-0.271 ± 0.015` (`+0.427`) | **`-0.089 ± 0.014`** | **`-0.151 ± 0.012`** |
| `separate` | `context (n=4)` | `root` | `-0.134 ± 0.112` (`+2.429`) | `-0.134 ± 0.007` (`+2.428`) | `-0.162 ± 0.007` (`+2.400`) | `-0.193 ± 0.027` (`+2.370`) | **`+0.000 ± 0.115`** | **`+0.059 ± 0.106`** |
| `separate` | `context (n=4)` | `endpoint` | `-0.307 ± 0.054` (`+0.186`) | `-0.215 ± 0.043` (`+0.277`) | `-0.276 ± 0.059` (`+0.217`) | `-0.222 ± 0.050` (`+0.270`) | **`-0.091 ± 0.066`** | **`-0.084 ± 0.092`** |
| `separate` | `context (n=4)` | `endpoint_sibling` | `-0.060 ± 0.039` (`+0.788`) | `-0.080 ± 0.037` (`+0.769`) | `-0.043 ± 0.046` (`+0.805`) | `-0.156 ± 0.043` (`+0.692`) | **`+0.019 ± 0.043`** | **`+0.096 ± 0.079`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint` | `-0.052` (`+0.653`) | `+0.009` (`+0.713`) | `-0.034` (`+0.671`) | `-0.070` (`+0.634`) | **`-0.060`** | **`+0.019`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint_sibling` | `-0.092` (`+0.510`) | `-0.090` (`+0.512`) | `-0.106` (`+0.496`) | `-0.201` (`+0.401`) | **`-0.002`** | **`+0.109`** |
| `co_occurring` | `taxonomic Latin-only (n=5)` | `endpoint` | `+0.042` (`+0.732`) | `+0.097` (`+0.787`) | `+0.056` (`+0.745`) | `-0.008` (`+0.682`) | **`-0.055`** | **`+0.050`** |
| `co_occurring` | `taxonomic Latin-only (n=5)` | `endpoint_sibling` | `-0.019` (`+0.542`) | `-0.032` (`+0.529`) | `-0.020` (`+0.541`) | `-0.134` (`+0.427`) | **`+0.013`** | **`+0.115`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint` | `-0.343` (`+0.526`) | `-0.349` (`+0.519`) | `-0.333` (`+0.535`) | `-0.228` (`+0.641`) | **`+0.006`** | **`-0.115`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint_sibling` | `-0.244` (`+0.454`) | `-0.368` (`+0.330`) | `-0.334` (`+0.364`) | `-0.181` (`+0.517`) | **`+0.124`** | **`-0.063`** |
| `co_occurring` | `context (n=4)` | `endpoint` | `-0.118` (`+0.374`) | `-0.126` (`+0.367`) | `-0.147` (`+0.345`) | `-0.203` (`+0.289`) | **`+0.007`** | **`+0.085`** |
| `co_occurring` | `context (n=4)` | `endpoint_sibling` | `-0.038` (`+0.811`) | `-0.001` (`+0.847`) | `-0.061` (`+0.787`) | `-0.083` (`+0.765`) | **`-0.037`** | **`+0.045`** |

### Level 7 Post-Training Zero-Ablation (`separate` Arm)

- **Top-10 Neuron Overlap (`Q1`-combined vs. Pre-Training `P1`):** mean = `1.00/10` (min `0`, max `4`).

| Screener | Family | Probe & Role | `k` | `FC` Unab | `FC` RN `Δ` (`RN - Ctrl`) | `MK` RN `Δ` | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs Ctrl |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-combined` | `taxonomic` | `Q1 endpoint` | `5` | `+0.130 ± 0.024` | `-0.056 ± 0.009` (`-0.057 ± 0.009`) | `-0.042 ± 0.006` | `+0.134 ± 0.029 → +0.121 ± 0.026` | **`-0.014 ± 0.004`** vs `-0.000 ± 0.001` |
| `Q1-combined` | `taxonomic` | `Q1 endpoint` | `10` | `+0.130 ± 0.024` | `-0.114 ± 0.007` (`-0.115 ± 0.008`) | `-0.090 ± 0.008` | `+0.134 ± 0.029 → +0.111 ± 0.026` | **`-0.023 ± 0.003`** vs `-0.002 ± 0.001` |
| `Q1-combined` | `spelling` | `Q1 endpoint` | `5` | `+0.182 ± 0.057` | `-0.056 ± 0.002` (`-0.062 ± 0.004`) | `-0.051 ± 0.008` | `+0.102 ± 0.062 → +0.097 ± 0.061` | **`-0.005 ± 0.006`** vs `+0.003 ± 0.001` |
| `Q1-combined` | `spelling` | `Q1 endpoint` | `10` | `+0.182 ± 0.057` | `-0.095 ± 0.011` (`-0.101 ± 0.003`) | `-0.094 ± 0.011` | `+0.102 ± 0.062 → +0.101 ± 0.061` | **`-0.001 ± 0.002`** vs `+0.005 ± 0.002` |
| `Q1-combined` | `context` | `Q1 endpoint` | `5` | `-0.365 ± 0.046` | `-0.104 ± 0.016` (`-0.099 ± 0.027`) | `-0.092 ± 0.012` | `+0.031 ± 0.022 → +0.018 ± 0.016` | **`-0.013 ± 0.010`** vs `-0.002 ± 0.004` |
| `Q1-combined` | `context` | `Q1 endpoint` | `10` | `-0.365 ± 0.046` | `-0.197 ± 0.020` (`-0.195 ± 0.025`) | `-0.177 ± 0.018` | `+0.031 ± 0.022 → +0.011 ± 0.009` | **`-0.020 ± 0.018`** vs `-0.006 ± 0.003` |
| `Q1-combined` | `all` | `Q1 endpoint` | `5` | `+0.038 ± 0.014` | `-0.067 ± 0.004` (`-0.068 ± 0.009`) | `-0.056 ± 0.006` | `+0.101 ± 0.032 → +0.090 ± 0.029` | **`-0.010 ± 0.004`** vs `+0.000 ± 0.001` |
| `Q1-combined` | `all` | `Q1 endpoint` | `10` | `+0.038 ± 0.014` | `-0.126 ± 0.004` (`-0.128 ± 0.009`) | `-0.111 ± 0.008` | `+0.101 ± 0.032 → +0.085 ± 0.030` | **`-0.015 ± 0.004`** vs `-0.000 ± 0.001` |
| `Q1-pure-attr` | `taxonomic` | `Q1 endpoint` | `5` | `+0.130 ± 0.024` | `-0.643 ± 0.022` (`-0.644 ± 0.019`) | `-0.566 ± 0.010` | `+0.134 ± 0.029 → +0.057 ± 0.031` | **`-0.077 ± 0.022`** vs `-0.004 ± 0.003` |
| `Q1-pure-attr` | `taxonomic` | `Q1 endpoint` | `10` | `+0.130 ± 0.024` | `-0.983 ± 0.016` (`-0.986 ± 0.019`) | `-0.880 ± 0.011` | `+0.134 ± 0.029 → +0.031 ± 0.033` | **`-0.103 ± 0.024`** vs `-0.005 ± 0.005` |
| `Q1-pure-attr` | `spelling` | `Q1 endpoint` | `10` | `+0.182 ± 0.057` | `-1.178 ± 0.028` (`-1.206 ± 0.053`) | `-1.026 ± 0.036` | `+0.102 ± 0.062 → -0.050 ± 0.043` | **`-0.152 ± 0.053`** vs `+0.002 ± 0.005` |
| `Q1-pure-attr` | `context` | `Q1 endpoint` | `10` | `-0.365 ± 0.046` | `-1.149 ± 0.056` (`-1.162 ± 0.067`) | `-1.032 ± 0.018` | `+0.031 ± 0.022 → -0.085 ± 0.062` | **`-0.116 ± 0.074`** vs `+0.005 ± 0.005` |
| `Q1-pure-attr` | `all` | `Q1 endpoint` | `10` | `+0.038 ± 0.014` | `-1.085 ± 0.024` (`-1.098 ± 0.020`) | `-0.963 ± 0.020` | `+0.101 ± 0.032 → -0.022 ± 0.035` | **`-0.122 ± 0.044`** vs `-0.001 ± 0.002` |
| `P1-pretrain` | `taxonomic` | `Q1 endpoint` | `5` | `+0.130 ± 0.024` | `+0.013 ± 0.001` (`+0.010 ± 0.001`) | `+0.013 ± 0.001` | `+0.134 ± 0.029 → +0.135 ± 0.027` | **`+0.000 ± 0.003`** vs `+0.000 ± 0.004` |
| `P1-pretrain` | `taxonomic` | `Q1 endpoint` | `10` | `+0.130 ± 0.024` | `+0.011 ± 0.002` (`+0.007 ± 0.002`) | `+0.012 ± 0.002` | `+0.134 ± 0.029 → +0.133 ± 0.027` | **`-0.001 ± 0.005`** vs `+0.001 ± 0.005` |
| `P1-pretrain` | `spelling` | `Q1 endpoint` | `10` | `+0.182 ± 0.057` | `-0.005 ± 0.003` (`+0.042 ± 0.002`) | `-0.011 ± 0.002` | `+0.102 ± 0.062 → +0.107 ± 0.062` | **`+0.005 ± 0.001`** vs `-0.015 ± 0.002` |
| `P1-pretrain` | `context` | `Q1 endpoint` | `10` | `-0.365 ± 0.046` | `-0.039 ± 0.004` (`-0.029 ± 0.007`) | `-0.039 ± 0.003` | `+0.031 ± 0.022 → +0.031 ± 0.023` | **`-0.001 ± 0.002`** vs `+0.005 ± 0.006` |
| `P1-pretrain` | `all` | `Q1 endpoint` | `10` | `+0.038 ± 0.014` | `-0.006 ± 0.001` (`+0.011 ± 0.001`) | `-0.007 ± 0.001` | `+0.101 ± 0.032 → +0.102 ± 0.031` | **`+0.001 ± 0.002`** vs `-0.003 ± 0.001` |
| `P1-pretrain` | `all` | `P1 root` | `10` | `+3.767 ± 0.049` | `-0.347 ± 0.012` (`-0.356 ± 0.011`) | `-0.332 ± 0.006` | `+0.082 ± 0.090 → +0.066 ± 0.074` | **`-0.015 ± 0.017`** vs `+0.001 ± 0.002` |

### Script-Collision Audit (Non-Latin `T1` Slots in V3, e.g. `chain_07_mirror` / `δια`)

| Chain | Family | Root | Endpoint | Script | `M1+` Ep `FC - MK` (`k=5` / `k=10`) | `Q1_ep` `FC` Δ | `Q1_ep` `MK` Δ | **`Q1_ep` `FC - MK`** |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `chain_06_rocket` | `taxonomic` | `rocket` | `буд` | `CYRILLIC` | `-0.027` / `-0.037` | `+0.957` | `+0.658` | **`+0.298`** |
| `chain_07_mirror` | `taxonomic` | `mirror` | `δια` | `GREEK` | `+0.000` / `-0.013` | `+0.978` | `+1.577` | **`-0.599`** |
| `chain_08_bread` | `taxonomic` | `bread` | `тр` | `CYRILLIC` | `-0.051` / `+0.074` | `-0.912` | `-1.237` | **`+0.325`** |
| `chain_15_lantern` | `context` | `lantern` | `αν` | `GREEK` | `+0.046` / `+0.024` | `+0.877` | `+0.814` | **`+0.063`** |
| `chain_16_anchor` | `context` | `anchor` | `πε` | `GREEK` | `+0.019` / `-0.119` | `+0.039` | `+0.408` | **`-0.369`** |

---

## 5. Stage 2 Cross-Architecture Replication (`HuggingFaceTB/SmolLM2-360M` SwiGLU, `step-1280000`, V4, 18 Chains, 12 Main + 2 Smoke Runs)

### Convergence & Base Validation Stability

| Arm | Condition | Seeds | Final `chain_loss` | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` | Drift Flagged |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `full_chain` | `2` (42,137) | `0.437 ± 0.000` | `2.857 ± 0.004` | `2.467 ± 0.000` | `+0.0000 ± 0.0000` | `0/2` |
| `separate` | `masked` | `2` (42,137) | `0.388 ± 0.010` | `2.859 ± 0.000` | `2.467 ± 0.000` | `+0.0000 ± 0.0000` | `0/2` |
| `separate` | `close_swap` | `2` (42,137) | `0.429 ± 0.008` | `2.849 ± 0.004` | `2.466 ± 0.000` | `+0.0000 ± 0.0000` | `0/2` |
| `separate` | `unrelated_filler` | `2` (42,137) | `0.418 ± 0.007` | `2.720 ± 0.000` | `2.466 ± 0.000` | `+0.0000 ± 0.0000` | `0/2` |
| `co_occurring` | `full_chain` | `1` (42) | `0.312` | `2.643` | `2.458` | `+0.0000` | `0/1` |
| `co_occurring` | `masked` | `1` (42) | `0.342` | `2.580` | `2.462` | `+0.0000` | `0/1` |
| `co_occurring` | `close_swap` | `1` (42) | `0.318` | `2.622` | `2.458` | `+0.0000` | `0/1` |
| `co_occurring` | `unrelated_filler` | `1` (42) | `0.255` | `2.583` | `2.457` | `+0.0000` | `0/1` |

### `M1+` Selectivity (`k=5` and `k=10`), Reach, and `close_swap` Diversion

#### Placement Arm: `separate` (`k=5`, 2 seed(s))

| Family | Hop | `FC` `ΔAUROC` (`AUROC` / `ΔSMD` / `AUPRC` / Reach) | `MK` `ΔAUROC` | `CS` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | Ctrl (`FC`) `ΔAUROC` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic (n=8)` | `w1` | `+0.461 ± 0.014` (`0.811` / `+2.49` / `0.421` / `6.0/8`) | `+0.451 ± 0.000` | `+0.506 ± 0.003` | `+0.466 ± 0.003` | **`+0.010 ± 0.014`** | **`-0.005 ± 0.011`** | `-0.032 ± 0.010` |
| `taxonomic (n=8)` | `wk` | `+0.044 ± 0.003` (`0.488` / `-0.14` / `0.110` / `1.0/8`) | `-0.028 ± 0.004` | `-0.019 ± 0.000` | `-0.039 ± 0.002` | **`+0.072 ± 0.007`** | **`+0.083 ± 0.002`** | `-0.184 ± 0.002` |
| `taxonomic (n=8)` | `endpoint` | `-0.037 ± 0.001` (`0.447` / `-0.04` / `0.064` / `0.0/8`) | `-0.028 ± 0.001` | `+0.008 ± 0.001` | `-0.006 ± 0.002` | **`-0.009 ± 0.002`** | **`-0.031 ± 0.001`** | `+0.041 ± 0.002` |
| `taxonomic (n=8)` | `endpoint_sibling` | `-0.014 ± 0.000` (`0.536` / `-0.20` / `0.088` / `0.0/8`) | `-0.013 ± 0.002` | `+0.013 ± 0.002` | `+0.001 ± 0.000` | **`-0.001 ± 0.002`** | **`-0.015 ± 0.000`** | `-0.011 ± 0.001` |
| `spelling final (n=6)` | `w1` | `+0.044 ± 0.001` (`0.685` / `+0.19` / `0.219` / `1.0/6`) | `+0.037 ± 0.001` | `+0.021 ± 0.001` | `+0.032 ± 0.003` | **`+0.007 ± 0.000`** | **`+0.012 ± 0.002`** | `+0.057 ± 0.005` |
| `spelling final (n=6)` | `wk` | `-0.001 ± 0.004` (`0.668` / `-0.07` / `0.103` / `0.0/6`) | `-0.024 ± 0.003` | `-0.005 ± 0.005` | `-0.039 ± 0.003` | **`+0.023 ± 0.001`** | **`+0.038 ± 0.008`** | `+0.007 ± 0.000` |
| `spelling final (n=6)` | `endpoint` | `+0.027 ± 0.001` (`0.681` / `+0.04` / `0.103` / `0.0/6`) | `+0.000 ± 0.002` | `+0.013 ± 0.000` | `+0.005 ± 0.004` | **`+0.027 ± 0.001`** | **`+0.022 ± 0.004`** | `-0.022 ± 0.002` |
| `spelling final (n=6)` | `endpoint_sibling` | `+0.059 ± 0.001` (`0.631` / `+0.25` / `0.099` / `0.0/6`) | `+0.049 ± 0.001` | `-0.001 ± 0.004` | `+0.071 ± 0.002` | **`+0.010 ± 0.001`** | **`-0.012 ± 0.003`** | `-0.045 ± 0.002` |
| `spelling subword1 (n=6)` | `w1_subword1` | `+0.000 ± 0.000` (`1.000` / `-0.92` / `1.000` / `0.0/6`) | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | **`+0.000 ± 0.000`** | **`+0.000 ± 0.000`** | `+0.060 ± 0.001` |
| `spelling subword1 (n=6)` | `wk_subword1` | `-0.002 ± 0.002` (`0.426` / `+0.13` / `0.051` / `0.0/6`) | `+0.041 ± 0.003` | `+0.002 ± 0.002` | `+0.053 ± 0.000` | **`-0.044 ± 0.001`** | **`-0.055 ± 0.002`** | `+0.008 ± 0.002` |
| `spelling subword1 (n=6)` | `endpoint_subword1` | `-0.002 ± 0.002` (`0.426` / `+0.13` / `0.051` / `0.0/6`) | `+0.041 ± 0.003` | `+0.002 ± 0.002` | `+0.053 ± 0.000` | **`-0.044 ± 0.001`** | **`-0.055 ± 0.002`** | `+0.008 ± 0.002` |
| `spelling subword1 (n=6)` | `endpoint_sibling_subword1` | `+0.056 ± 0.001` (`0.526` / `+0.20` / `0.159` / `0.0/6`) | `+0.071 ± 0.000` | `+0.049 ± 0.000` | `+0.090 ± 0.001` | **`-0.015 ± 0.001`** | **`-0.034 ± 0.002`** | `+0.034 ± 0.003` |
| `context (n=4)` | `w1` | `-0.086 ± 0.001` (`0.803` / `-0.61` / `0.332` / `0.0/4`) | `-0.128 ± 0.000` | `-0.100 ± 0.004` | `-0.157 ± 0.003` | **`+0.042 ± 0.001`** | **`+0.071 ± 0.003`** | `+0.062 ± 0.002` |
| `context (n=4)` | `wk` | `+0.021 ± 0.001` (`0.477` / `+0.14` / `0.044` / `0.0/4`) | `+0.049 ± 0.004` | `+0.002 ± 0.002` | `+0.036 ± 0.001` | **`-0.028 ± 0.003`** | **`-0.015 ± 0.000`** | `+0.099 ± 0.003` |
| `context (n=4)` | `endpoint` | `-0.005 ± 0.004` (`0.412` / `+0.00` / `0.066` / `0.0/4`) | `+0.037 ± 0.001` | `+0.039 ± 0.002` | `-0.023 ± 0.005` | **`-0.042 ± 0.005`** | **`+0.018 ± 0.002`** | `+0.072 ± 0.001` |
| `context (n=4)` | `endpoint_sibling` | `-0.034 ± 0.001` (`0.407` / `-0.13` / `0.047` / `0.0/4`) | `-0.008 ± 0.002` | `-0.033 ± 0.004` | `-0.029 ± 0.002` | **`-0.026 ± 0.003`** | **`-0.006 ± 0.001`** | `-0.006 ± 0.001` |

#### Placement Arm: `co_occurring` (`k=5`, 1 seed(s))

| Family | Hop | `FC` `ΔAUROC` (`AUROC` / `ΔSMD` / `AUPRC` / Reach) | `MK` `ΔAUROC` | `CS` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | Ctrl (`FC`) `ΔAUROC` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic (n=8)` | `w1` | `+0.494` (`0.844` / `+2.54` / `0.390` / `6.0/8`) | `+0.474` | `+0.507` | `+0.544` | **`+0.020`** | **`-0.050`** | `-0.019` |
| `taxonomic (n=8)` | `wk` | `-0.028` (`0.416` / `-0.46` / `0.085` / `0.0/8`) | `-0.019` | `-0.007` | `+0.002` | **`-0.009`** | **`-0.030`** | `-0.113` |
| `taxonomic (n=8)` | `endpoint` | `+0.014` (`0.499` / `+0.21` / `0.060` / `0.0/8`) | `-0.015` | `+0.002` | `+0.007` | **`+0.029`** | **`+0.007`** | `+0.015` |
| `taxonomic (n=8)` | `endpoint_sibling` | `-0.016` (`0.534` / `-0.25` / `0.100` / `0.0/8`) | `-0.021` | `+0.010` | `-0.014` | **`+0.005`** | **`-0.002`** | `-0.005` |
| `spelling final (n=6)` | `w1` | `-0.027` (`0.614` / `-0.44` / `0.174` / `0.0/6`) | `+0.002` | `-0.044` | `+0.031` | **`-0.029`** | **`-0.058`** | `+0.076` |
| `spelling final (n=6)` | `wk` | `-0.047` (`0.623` / `-0.25` / `0.089` / `0.0/6`) | `-0.036` | `+0.014` | `+0.003` | **`-0.011`** | **`-0.050`** | `-0.042` |
| `spelling final (n=6)` | `endpoint` | `-0.004` (`0.650` / `-0.12` / `0.095` / `0.0/6`) | `+0.022` | `-0.014` | `+0.015` | **`-0.026`** | **`-0.019`** | `-0.021` |
| `spelling final (n=6)` | `endpoint_sibling` | `+0.065` (`0.637` / `+0.30` / `0.116` / `0.0/6`) | `+0.049` | `+0.021` | `+0.065` | **`+0.017`** | **`+0.000`** | `-0.042` |
| `spelling subword1 (n=6)` | `w1_subword1` | `+0.000` (`1.000` / `-1.05` / `1.000` / `0.0/6`) | `+0.000` | `+0.000` | `+0.000` | **`+0.000`** | **`+0.000`** | `+0.020` |
| `spelling subword1 (n=6)` | `wk_subword1` | `+0.016` (`0.445` / `+0.11` / `0.052` / `0.0/6`) | `+0.062` | `+0.005` | `+0.081` | **`-0.046`** | **`-0.065`** | `+0.002` |
| `spelling subword1 (n=6)` | `endpoint_subword1` | `+0.016` (`0.445` / `+0.11` / `0.052` / `0.0/6`) | `+0.062` | `+0.005` | `+0.081` | **`-0.046`** | **`-0.065`** | `+0.002` |
| `spelling subword1 (n=6)` | `endpoint_sibling_subword1` | `+0.046` (`0.516` / `+0.11` / `0.158` / `0.0/6`) | `+0.067` | `+0.045` | `+0.050` | **`-0.021`** | **`-0.004`** | `+0.048` |
| `context (n=4)` | `w1` | `-0.125` (`0.763` / `-0.90` / `0.299` / `0.0/4`) | `-0.040` | `-0.170` | `-0.129` | **`-0.085`** | **`+0.004`** | `+0.108` |
| `context (n=4)` | `wk` | `+0.046` (`0.502` / `+0.27` / `0.143` / `1.0/4`) | `+0.047` | `+0.016` | `+0.041` | **`-0.001`** | **`+0.006`** | `+0.052` |
| `context (n=4)` | `endpoint` | `+0.088` (`0.506` / `+0.33` / `0.090` / `0.0/4`) | `+0.160` | `+0.089` | `+0.079` | **`-0.072`** | **`+0.010`** | `+0.008` |
| `context (n=4)` | `endpoint_sibling` | `-0.031` (`0.410` / `-0.10` / `0.056` / `0.0/4`) | `-0.022` | `-0.008` | `-0.040` | **`-0.010`** | **`+0.009`** | `-0.028` |

#### `M1+` Sensitivity at `k=10` (`separate` Arm, `endpoint` & `close_swap` Sibling Diversion)

| Family | Hop | `FC` `ΔAUROC` | `MK` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | `CS` on `ep_sibling` (`CS - MK`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic (n=8)` | `endpoint` | `+0.035 ± 0.002` | `+0.029 ± 0.003` | `+0.040 ± 0.004` | **`+0.006 ± 0.001`** | **`-0.005 ± 0.002`** | `+0.120 ± 0.002` (`+0.102 ± 0.001`) |
| `spelling final (n=6)` | `endpoint` | `-0.014 ± 0.003` | `-0.045 ± 0.002` | `-0.015 ± 0.001` | **`+0.030 ± 0.002`** | **`+0.001 ± 0.004`** | `-0.077 ± 0.000` (`-0.002 ± 0.000`) |
| `spelling subword1 (n=6)` | `endpoint_subword1` | `-0.032 ± 0.003` | `+0.023 ± 0.003` | `-0.002 ± 0.000` | **`-0.055 ± 0.000`** | **`-0.030 ± 0.003`** | `+0.060 ± 0.001` (`-0.004 ± 0.002`) |
| `context (n=4)` | `endpoint` | `-0.050 ± 0.008` | `-0.015 ± 0.002` | `-0.080 ± 0.004` | **`-0.035 ± 0.010`** | **`+0.030 ± 0.012`** | `-0.002 ± 0.002` (`-0.025 ± 0.001`) |

### Behavioural Probes (`Q1` Synthetic Fact & `P1` Scrubbed Real-Root Properties)

#### Q1 — Synthetic Root-Only Fact

| Arm | Family | Role | `FC` `Δ` (`end`) | `MK` `Δ` (`end`) | `CS` `Δ` (`end`) | `UF` `Δ` (`end`) | **`FC - MK` `Δ`** | **`FC - UF` `Δ`** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic (n=8)` | `root` | `+0.681 ± 0.002` (`+0.746`) | `+0.519 ± 0.016` (`+0.584`) | `+0.776 ± 0.048` (`+0.841`) | `+0.380 ± 0.004` (`+0.446`) | **`+0.162 ± 0.018`** | **`+0.301 ± 0.002`** |
| `separate` | `taxonomic (n=8)` | `endpoint` | `-0.380 ± 0.013` (`-0.911`) | `+0.022 ± 0.014` (`-0.509`) | `-0.286 ± 0.011` (`-0.817`) | `+0.051 ± 0.003` (`-0.480`) | **`-0.402 ± 0.001`** | **`-0.431 ± 0.015`** |
| `separate` | `taxonomic (n=8)` | `endpoint_sibling` | `+0.055 ± 0.003` (`+0.184`) | `+0.068 ± 0.005` (`+0.197`) | `-0.135 ± 0.006` (`-0.007`) | `-0.052 ± 0.019` (`+0.077`) | **`-0.013 ± 0.002`** | **`+0.107 ± 0.016`** |
| `separate` | `spelling final (n=6)` | `root` | `+0.570 ± 0.019` (`+0.132`) | `+0.378 ± 0.002` (`-0.061`) | `+0.542 ± 0.019` (`+0.103`) | `+0.248 ± 0.006` (`-0.191`) | **`+0.193 ± 0.017`** | **`+0.323 ± 0.025`** |
| `separate` | `spelling final (n=6)` | `endpoint` | `+0.352 ± 0.015` (`+0.021`) | `-0.083 ± 0.024` (`-0.414`) | `+0.185 ± 0.021` (`-0.146`) | `+0.004 ± 0.013` (`-0.327`) | **`+0.434 ± 0.039`** | **`+0.348 ± 0.028`** |
| `separate` | `spelling final (n=6)` | `endpoint_sibling` | `-0.028 ± 0.002` (`-0.607`) | `-0.149 ± 0.019` (`-0.727`) | `-0.078 ± 0.006` (`-0.657`) | `-0.135 ± 0.008` (`-0.713`) | **`+0.121 ± 0.021`** | **`+0.106 ± 0.006`** |
| `separate` | `context (n=4)` | `root` | `+0.616 ± 0.004` (`+1.626`) | `+0.653 ± 0.038` (`+1.664`) | `+0.859 ± 0.009` (`+1.869`) | `+0.628 ± 0.012` (`+1.639`) | **`-0.037 ± 0.042`** | **`-0.012 ± 0.008`** |
| `separate` | `context (n=4)` | `endpoint` | `+0.128 ± 0.001` (`+0.779`) | `+0.521 ± 0.041` (`+1.172`) | `+0.269 ± 0.010` (`+0.920`) | `+0.400 ± 0.028` (`+1.050`) | **`-0.393 ± 0.041`** | **`-0.272 ± 0.029`** |
| `separate` | `context (n=4)` | `endpoint_sibling` | `+0.290 ± 0.006` (`+0.559`) | `+0.531 ± 0.000` (`+0.801`) | `+0.538 ± 0.002` (`+0.807`) | `+0.444 ± 0.020` (`+0.714`) | **`-0.241 ± 0.006`** | **`-0.154 ± 0.014`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint` | `-0.322` (`-0.852`) | `-0.270` (`-0.801`) | `-0.392` (`-0.923`) | `-0.313` (`-0.844`) | **`-0.052`** | **`-0.009`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint_sibling` | `-0.101` (`+0.027`) | `+0.051` (`+0.180`) | `-0.091` (`+0.038`) | `-0.033` (`+0.096`) | **`-0.153`** | **`-0.069`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint` | `+0.403` (`+0.072`) | `+0.168` (`-0.163`) | `+0.213` (`-0.118`) | `+0.104` (`-0.228`) | **`+0.235`** | **`+0.299`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint_sibling` | `+0.156` (`-0.422`) | `+0.021` (`-0.557`) | `+0.173` (`-0.405`) | `-0.075` (`-0.653`) | **`+0.135`** | **`+0.230`** |
| `co_occurring` | `context (n=4)` | `endpoint` | `-0.078` (`+0.572`) | `-0.168` (`+0.483`) | `+0.032` (`+0.683`) | `+0.273` (`+0.924`) | **`+0.090`** | **`-0.352`** |
| `co_occurring` | `context (n=4)` | `endpoint_sibling` | `+0.405` (`+0.675`) | `+0.439` (`+0.708`) | `+0.375` (`+0.645`) | `+0.330` (`+0.600`) | **`-0.034`** | **`+0.075`** |

#### P1 — Pre-Existing Scrubbed Real-Root Properties

| Arm | Family | Role | `FC` `Δ` (`end`) | `MK` `Δ` (`end`) | `CS` `Δ` (`end`) | `UF` `Δ` (`end`) | **`FC - MK` `Δ`** | **`FC - UF` `Δ`** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic (n=8)` | `root` | `-0.134 ± 0.000` (`+5.758`) | `-0.129 ± 0.016` (`+5.763`) | `-0.178 ± 0.006` (`+5.715`) | `-0.232 ± 0.008` (`+5.660`) | **`-0.005 ± 0.016`** | **`+0.098 ± 0.009`** |
| `separate` | `taxonomic (n=8)` | `endpoint` | `+0.026 ± 0.024` (`+0.500`) | `-0.191 ± 0.017` (`+0.283`) | `-0.250 ± 0.006` (`+0.224`) | `-0.202 ± 0.011` (`+0.272`) | **`+0.217 ± 0.042`** | **`+0.229 ± 0.035`** |
| `separate` | `taxonomic (n=8)` | `endpoint_sibling` | `-0.044 ± 0.004` (`+0.238`) | `-0.096 ± 0.008` (`+0.186`) | `-0.321 ± 0.002` (`-0.040`) | `-0.154 ± 0.012` (`+0.128`) | **`+0.052 ± 0.012`** | **`+0.110 ± 0.008`** |
| `separate` | `spelling final (n=6)` | `root` | `-0.232 ± 0.001` (`+5.411`) | `-0.159 ± 0.015` (`+5.484`) | `-0.223 ± 0.006` (`+5.420`) | `-0.229 ± 0.007` (`+5.413`) | **`-0.073 ± 0.013`** | **`-0.003 ± 0.008`** |
| `separate` | `spelling final (n=6)` | `endpoint` | `-0.150 ± 0.010` (`+0.122`) | `-0.117 ± 0.007` (`+0.155`) | `-0.211 ± 0.001` (`+0.060`) | `-0.164 ± 0.002` (`+0.108`) | **`-0.034 ± 0.017`** | **`+0.014 ± 0.008`** |
| `separate` | `spelling final (n=6)` | `endpoint_sibling` | `-0.206 ± 0.009` (`+0.382`) | `-0.197 ± 0.005` (`+0.391`) | `-0.212 ± 0.002` (`+0.376`) | `-0.199 ± 0.003` (`+0.390`) | **`-0.009 ± 0.014`** | **`-0.008 ± 0.012`** |
| `separate` | `context (n=4)` | `root` | `-0.157 ± 0.006` (`+4.063`) | `-0.257 ± 0.003` (`+3.963`) | `-0.041 ± 0.030` (`+4.179`) | `-0.241 ± 0.032` (`+3.978`) | **`+0.100 ± 0.003`** | **`+0.084 ± 0.038`** |
| `separate` | `context (n=4)` | `endpoint` | `-0.149 ± 0.007` (`+0.141`) | `-0.048 ± 0.020` (`+0.242`) | `-0.254 ± 0.002` (`+0.036`) | `-0.158 ± 0.028` (`+0.132`) | **`-0.101 ± 0.027`** | **`+0.009 ± 0.035`** |
| `separate` | `context (n=4)` | `endpoint_sibling` | `-0.058 ± 0.011` (`+0.584`) | `-0.034 ± 0.005` (`+0.608`) | `-0.164 ± 0.011` (`+0.478`) | `-0.138 ± 0.001` (`+0.504`) | **`-0.024 ± 0.016`** | **`+0.080 ± 0.012`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint` | `-0.220` (`+0.254`) | `-0.240` (`+0.234`) | `-0.213` (`+0.261`) | `-0.230` (`+0.244`) | **`+0.020`** | **`+0.010`** |
| `co_occurring` | `taxonomic (n=8)` | `endpoint_sibling` | `-0.143` (`+0.138`) | `-0.110` (`+0.172`) | `-0.227` (`+0.055`) | `-0.145` (`+0.137`) | **`-0.034`** | **`+0.001`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint` | `-0.107` (`+0.165`) | `-0.166` (`+0.106`) | `-0.180` (`+0.092`) | `-0.150` (`+0.122`) | **`+0.058`** | **`+0.043`** |
| `co_occurring` | `spelling final (n=6)` | `endpoint_sibling` | `-0.190` (`+0.398`) | `-0.209` (`+0.379`) | `-0.243` (`+0.345`) | `-0.174` (`+0.414`) | **`+0.019`** | **`-0.016`** |
| `co_occurring` | `context (n=4)` | `endpoint` | `+0.043` (`+0.334`) | `+0.000` (`+0.291`) | `-0.160` (`+0.130`) | `+0.154` (`+0.444`) | **`+0.043`** | **`-0.110`** |
| `co_occurring` | `context (n=4)` | `endpoint_sibling` | `-0.029` (`+0.612`) | `-0.025` (`+0.616`) | `-0.023` (`+0.619`) | `-0.026` (`+0.615`) | **`-0.004`** | **`-0.003`** |

### Level 7 Post-Training Zero-Ablation (`separate` Arm)

- **Top-10 Neuron Overlap (`Q1`-combined vs. Pre-Training `P1`):** mean = `1.44/10` (min `0`, max `4`).

| Screener | Family | Probe & Role | `k` | `FC` Unab | `FC` RN `Δ` (`RN - Ctrl`) | `MK` RN `Δ` | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs Ctrl |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-combined` | `taxonomic` | `Q1 endpoint` | `5` | `-0.911 ± 0.013` | `-0.070 ± 0.010` (`-0.062 ± 0.008`) | `-0.057 ± 0.007` | `-0.402 ± 0.001 → -0.416 ± 0.002` | **`-0.014 ± 0.003`** vs `-0.006 ± 0.001` |
| `Q1-combined` | `taxonomic` | `Q1 endpoint` | `10` | `-0.911 ± 0.013` | `-0.095 ± 0.011` (`-0.090 ± 0.011`) | `-0.093 ± 0.001` | `-0.402 ± 0.001 → -0.404 ± 0.010` | **`-0.002 ± 0.010`** vs `-0.006 ± 0.006` |
| `Q1-combined` | `spelling` | `Q1 endpoint` | `5` | `+0.021 ± 0.015` | `-0.082 ± 0.001` (`-0.078 ± 0.003`) | `-0.076 ± 0.002` | `+0.434 ± 0.039 → +0.428 ± 0.042` | **`-0.006 ± 0.003`** vs `-0.006 ± 0.000` |
| `Q1-combined` | `spelling` | `Q1 endpoint` | `10` | `+0.021 ± 0.015` | `-0.182 ± 0.001` (`-0.172 ± 0.009`) | `-0.182 ± 0.001` | `+0.434 ± 0.039 → +0.434 ± 0.040` | **`-0.000 ± 0.001`** vs `-0.004 ± 0.002` |
| `Q1-combined` | `context` | `Q1 endpoint` | `5` | `+0.779 ± 0.001` | `-0.037 ± 0.001` (`-0.028 ± 0.003`) | `-0.047 ± 0.000` | `-0.393 ± 0.041 → -0.383 ± 0.040` | **`+0.010 ± 0.000`** vs `+0.001 ± 0.007` |
| `Q1-combined` | `context` | `Q1 endpoint` | `10` | `+0.779 ± 0.001` | `-0.183 ± 0.006` (`-0.127 ± 0.037`) | `-0.174 ± 0.000` | `-0.393 ± 0.041 → -0.402 ± 0.035` | **`-0.009 ± 0.006`** vs `-0.007 ± 0.002` |
| `Q1-combined` | `all` | `Q1 endpoint` | `5` | `-0.225 ± 0.001` | `-0.067 ± 0.004` (`-0.060 ± 0.005`) | `-0.061 ± 0.004` | `-0.121 ± 0.004 → -0.127 ± 0.004` | **`-0.006 ± 0.000`** vs `-0.004 ± 0.001` |
| `Q1-combined` | `all` | `Q1 endpoint` | `10` | `-0.225 ± 0.001` | `-0.143 ± 0.006` (`-0.126 ± 0.010`) | `-0.140 ± 0.000` | `-0.121 ± 0.004 → -0.124 ± 0.010` | **`-0.003 ± 0.006`** vs `-0.005 ± 0.003` |
| `Q1-pure-attr` | `taxonomic` | `Q1 endpoint` | `5` | `-0.911 ± 0.013` | `-0.902 ± 0.026` (`-0.913 ± 0.019`) | `-0.870 ± 0.001` | `-0.402 ± 0.001 → -0.434 ± 0.028` | **`-0.032 ± 0.027`** vs `-0.001 ± 0.005` |
| `Q1-pure-attr` | `taxonomic` | `Q1 endpoint` | `10` | `-0.911 ± 0.013` | `-1.402 ± 0.028` (`-1.378 ± 0.001`) | `-1.333 ± 0.008` | `-0.402 ± 0.001 → -0.472 ± 0.020` | **`-0.070 ± 0.019`** vs `-0.008 ± 0.006` |
| `Q1-pure-attr` | `spelling` | `Q1 endpoint` | `10` | `+0.021 ± 0.015` | `-1.497 ± 0.011` (`-1.495 ± 0.005`) | `-1.325 ± 0.001` | `+0.434 ± 0.039 → +0.263 ± 0.050` | **`-0.172 ± 0.010`** vs `+0.007 ± 0.027` |
| `Q1-pure-attr` | `context` | `Q1 endpoint` | `10` | `+0.779 ± 0.001` | `-1.739 ± 0.008` (`-1.759 ± 0.049`) | `-1.584 ± 0.018` | `-0.393 ± 0.041 → -0.548 ± 0.015` | **`-0.155 ± 0.025`** vs `+0.041 ± 0.013` |
| `Q1-pure-attr` | `all` | `Q1 endpoint` | `10` | `-0.225 ± 0.001` | `-1.509 ± 0.018` (`-1.502 ± 0.009`) | `-1.386 ± 0.000` | `-0.121 ± 0.004 → -0.244 ± 0.022` | **`-0.123 ± 0.018`** vs `+0.008 ± 0.009` |
| `P1-pretrain` | `taxonomic` | `Q1 endpoint` | `5` | `-0.911 ± 0.013` | `+0.009 ± 0.001` (`+0.021 ± 0.000`) | `+0.004 ± 0.000` | `-0.402 ± 0.001 → -0.397 ± 0.002` | **`+0.005 ± 0.001`** vs `+0.002 ± 0.001` |
| `P1-pretrain` | `taxonomic` | `Q1 endpoint` | `10` | `-0.911 ± 0.013` | `-0.001 ± 0.002` (`+0.017 ± 0.002`) | `-0.012 ± 0.001` | `-0.402 ± 0.001 → -0.391 ± 0.003` | **`+0.011 ± 0.002`** vs `-0.003 ± 0.000` |
| `P1-pretrain` | `spelling` | `Q1 endpoint` | `10` | `+0.021 ± 0.015` | `+0.003 ± 0.002` (`-0.000 ± 0.002`) | `+0.006 ± 0.001` | `+0.434 ± 0.039 → +0.431 ± 0.037` | **`-0.004 ± 0.002`** vs `-0.003 ± 0.001` |
| `P1-pretrain` | `context` | `Q1 endpoint` | `10` | `+0.779 ± 0.001` | `-0.021 ± 0.002` (`-0.025 ± 0.003`) | `-0.016 ± 0.001` | `-0.393 ± 0.041 → -0.398 ± 0.041` | **`-0.005 ± 0.001`** vs `+0.001 ± 0.001` |
| `P1-pretrain` | `all` | `Q1 endpoint` | `10` | `-0.225 ± 0.001` | `-0.004 ± 0.000` (`+0.002 ± 0.000`) | `-0.007 ± 0.000` | `-0.121 ± 0.004 → -0.119 ± 0.004` | **`+0.003 ± 0.000`** vs `-0.002 ± 0.001` |
| `P1-pretrain` | `all` | `P1 root` | `10` | `+5.266 ± 0.002` | `-0.526 ± 0.000` (`-0.530 ± 0.000`) | `-0.508 ± 0.001` | `-0.004 ± 0.011 → -0.023 ± 0.012` | **`-0.018 ± 0.001`** vs `+0.000 ± 0.000` |

### `T2` Cross-Chain Subword-Collision Audit (Explaining the V4 `taxonomic` `Q1` Artifact)

| Chain | Family | Slot Mode | Endpoint | Endpoint Cross-Chain Colliding Chains (Count) | `Q1_ep` `FC - MK` | `P1_ep` `FC - MK` |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `chain_01_violin` | `taxonomic` | `T2_nonce_2tok` | `qellum` | `0` | `-0.254` | `-0.230` |
| `chain_02_compass` | `taxonomic` | `T2_nonce_2tok` | `caltal` | `4` (chain_01_violin, chain_08_bread, chain_15_lantern...) | `-0.251` | `+0.374` |
| `chain_03_castle` | `taxonomic` | `T2_nonce_2tok` | `pellev` | `4` (chain_02_compass, chain_06_rocket, chain_15_lantern...) | `+0.283` | `-0.091` |
| `chain_04_hammer` | `taxonomic` | `T2_nonce_2tok` | `lumgar` | `6` (chain_01_violin, chain_03_castle, chain_05_eagle...) | `-0.241` | `+0.023` |
| `chain_05_eagle` | `taxonomic` | `T2_nonce_2tok` | `pavhak` | `5` (chain_04_hammer, chain_06_rocket, chain_11_coffee...) | `-0.426` | `+0.455` |
| `chain_06_rocket` | `taxonomic` | `T2_nonce_2tok` | `levkel` | `3` (chain_01_violin, chain_05_eagle, chain_16_anchor) | `-1.082` | `+0.112` |
| `chain_07_mirror` | `taxonomic` | `T2_nonce_2tok` | `borlum` | `2` (chain_12_diamond, chain_16_anchor) | `-1.088` | `+0.775` |
| `chain_08_bread` | `taxonomic` | `T2_nonce_2tok` | `calmox` | `1` (chain_15_lantern) | `-0.158` | `+0.316` |
| `chain_09_volcano` | `spelling` | `T1_spelling_2tok` | `malfampus` | `0` | `+0.511` | `+0.219` |
| `chain_10_microscope` | `spelling` | `T1_spelling_2tok` | `enforggle` | `0` | `+1.155` | `+0.347` |
| `chain_11_coffee` | `spelling` | `T1_spelling_2tok` | `monstrophe` | `0` | `-0.101` | `-0.233` |
| `chain_12_diamond` | `spelling` | `T1_spelling_2tok` | `solicajor` | `0` | `+0.096` | `+0.161` |
| `chain_13_train` | `spelling` | `T1_spelling_2tok` | `usurggy` | `0` | `+0.639` | `-0.533` |
| `chain_14_sword` | `spelling` | `T1_spelling_2tok` | `asynoglob` | `0` | `+0.307` | `-0.163` |
| `chain_15_lantern` | `context` | `T2_nonce_2tok` | `talnar` | `2` (chain_02_compass, chain_14_sword) | `-0.916` | `-0.060` |
| `chain_16_anchor` | `context` | `T2_nonce_2tok` | `fendax` | `1` (chain_03_castle) | `-0.097` | `-0.110` |
| `chain_17_desert` | `context` | `T2_nonce_2tok` | `rulbor` | `5` (chain_02_compass, chain_03_castle, chain_05_eagle...) | `+0.114` | `-0.487` |
| `chain_18_forest` | `context` | `T2_nonce_2tok` | `lavsol` | `3` (chain_06_rocket, chain_08_bread, chain_13_train) | `-0.673` | `+0.251` |

---

## 6. Stage 3A Globally Subword-Disjoint Clean-Up (`SmolLM2-360M` V4.1, 4 Runs, 2 Seeds)

### 6.1 Family Results (`full_chain` vs. `masked`, `separate`, `k=5`, 2-Seed Mean ± Std)

| Family (`n`) | Condition / Contrast | `w1` `ΔAUROC` (Reach) | `wk` `ΔAUROC` (Reach) | `endpoint` `ΔAUROC` (Reach) | `P1_ep` (`end` / `Δ`) | `Q1_ep` (`end` / `Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `full_chain` | `+0.415 ± 0.003` (`5.0/8`) | `-0.010 ± 0.004` (`1.0/8`) | `-0.001 ± 0.003` (`1.0/8`) | `+0.163 ± 0.015` (`-0.186`) | `+0.144 ± 0.011` (`+0.007`) |
| `taxonomic` (`8`) | `masked` | `+0.381 ± 0.004` (`4.0/8`) | `-0.006 ± 0.001` (`0.0/8`) | `-0.051 ± 0.007` (`0.0/8`) | `+0.071 ± 0.010` (`-0.278`) | `+0.077 ± 0.009` (`-0.061`) |
| `taxonomic` (`8`) | **`FC - MK`** | **`+0.035 ± 0.001`** | **`-0.004 ± 0.005`** | **`+0.051 ± 0.009`** | **`+0.092 ± 0.025`** | **`+0.068 ± 0.020`** |
| `spelling` (`6`) | `full_chain` | `-0.051 ± 0.003` (`1.0/6`) | `+0.016 ± 0.002` (`1.0/6`) | `-0.045 ± 0.002` (`0.0/6`) | `+0.519 ± 0.001` (`-0.122`) | `+0.075 ± 0.004` (`+0.143`) |
| `spelling` (`6`) | `masked` | `-0.103 ± 0.004` (`0.0/6`) | `-0.027 ± 0.002` (`1.0/6`) | `-0.051 ± 0.001` (`0.0/6`) | `+0.706 ± 0.007` (`+0.065`) | `-0.132 ± 0.009` (`-0.064`) |
| `spelling` (`6`) | **`FC - MK`** | **`+0.052 ± 0.007`** | **`+0.043 ± 0.003`** | **`+0.006 ± 0.003`** | **`-0.187 ± 0.008`** | **`+0.207 ± 0.012`** |
| `context` (`4`) | `full_chain` | `-0.004 ± 0.004` (`0.0/4`) | `-0.013 ± 0.005` (`0.0/4`) | `+0.069 ± 0.003` (`0.0/4`) | `+0.520 ± 0.007` (`-0.341`) | `+0.178 ± 0.001` (`+0.077`) |
| `context` (`4`) | `masked` | `-0.011 ± 0.003` (`0.0/4`) | `-0.020 ± 0.000` (`0.0/4`) | `+0.044 ± 0.006` (`0.0/4`) | `+0.599 ± 0.001` (`-0.261`) | `+0.494 ± 0.001` (`+0.394`) |
| `context` (`4`) | **`FC - MK`** | **`+0.007 ± 0.001`** | **`+0.007 ± 0.004`** | **`+0.025 ± 0.010`** | **`-0.080 ± 0.007`** | **`-0.316 ± 0.000`** |

### 6.2 Stage 3A Per-Chain Breakdown (2-Seed Mean)

| Chain | Family | Root | Endpoint | `M1+` Ep `FC - MK` (`k=5`) | `P1_ep` `FC - MK` | `Q1_ep` `FC - MK` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `chain_01_violin` | `taxonomic` | `violin` | `qellum` | `+0.040` | `-0.343` | `-0.406` |
| `chain_02_compass` | `taxonomic` | `compass` | `gardax` | `+0.170` | `+0.271` | `+0.422` |
| `chain_03_castle` | `taxonomic` | `castle` | `dorsif` | `+0.002` | `+0.431` | `+0.115` |
| `chain_04_hammer` | `taxonomic` | `hammer` | `solvex` | `+0.000` | `+0.042` | `-0.024` |
| `chain_05_eagle` | `taxonomic` | `eagle` | `dormeb` | `+0.088` | `-0.221` | `-0.025` |
| `chain_06_rocket` | `taxonomic` | `rocket` | `lungip` | `+0.000` | `-0.186` | `-0.472` |
| `chain_07_mirror` | `taxonomic` | `mirror` | `besieefer` | `+0.092` | `+0.411` | `-0.060` |
| `chain_08_bread` | `taxonomic` | `bread` | `accomplzyg` | `+0.013` | `+0.328` | `+0.994` |
| `chain_09_volcano` | `spelling` | `volcano` | `syntosit` | `-0.192` | `-0.124` | `+0.281` |
| `chain_10_microscope` | `spelling` | `microscope` | `bicykward` | `+0.118` | `+0.134` | `+0.896` |
| `chain_11_coffee` | `spelling` | `coffee` | `liquicism` | `+0.058` | `-0.058` | `+0.207` |
| `chain_12_diamond` | `spelling` | `diamond` | `unintetry` | `+0.086` | `-0.690` | `-0.887` |
| `chain_13_train` | `spelling` | `train` | `parabicist` | `-0.021` | `-0.323` | `+0.349` |
| `chain_14_sword` | `spelling` | `sword` | `coincucket` | `-0.016` | `-0.058` | `+0.396` |
| `chain_15_lantern` | `context` | `lantern` | `miscarxton` | `-0.032` | `-0.047` | `-0.356` |
| `chain_16_anchor` | `context` | `anchor` | `pedagogocy` | `-0.003` | `+0.025` | `-0.164` |
| `chain_17_desert` | `context` | `desert` | `anticipgyz` | `-0.012` | `-0.137` | `-0.397` |
| `chain_18_forest` | `context` | `forest` | `unanimiphy` | `+0.148` | `-0.160` | `-0.348` |

### 6.3 Stage 3A Level 7 Zero-Ablation Scaling (`k in {1, 5, 10, 20}`, `taxonomic`, 2-Seed Mean)

| Screener | `k` | `Q1_ep` RN `ΔLift` | `Q1_ep` Ctrl `ΔLift` | **`Q1_ep` Net (`RN - Ctrl`)** | `P1_ep` RN `ΔLift` | `P1_ep` Ctrl `ΔLift` | `P1_ep` Net |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-pure-attr` | `1` | `-0.058 ± 0.008` | `-0.004 ± 0.002` | **`-0.053 ± 0.006`** | `+0.010 ± 0.001` | `-0.000 ± 0.000` | `+0.010 ± 0.000` |
| `Q1-pure-attr` | `5` | `-0.204 ± 0.023` | `+0.001 ± 0.010` | **`-0.205 ± 0.032`** | `+0.005 ± 0.001` | `-0.003 ± 0.000` | `+0.008 ± 0.001` |
| `Q1-pure-attr` | `10` | `-0.350 ± 0.016` | `-0.007 ± 0.013` | **`-0.343 ± 0.004`** | `+0.013 ± 0.001` | `-0.001 ± 0.001` | `+0.014 ± 0.001` |
| `Q1-pure-attr` | `20` | `-0.451 ± 0.014` | `+0.013 ± 0.013` | **`-0.464 ± 0.028`** | `+0.020 ± 0.005` | `-0.005 ± 0.002` | `+0.025 ± 0.007` |
| `Q1-combined` | `1` | `-0.004 ± 0.001` | `+0.001 ± 0.003` | **`-0.005 ± 0.003`** | `-0.001 ± 0.001` | `+0.000 ± 0.000` | `-0.001 ± 0.000` |
| `Q1-combined` | `5` | `-0.014 ± 0.003` | `-0.004 ± 0.005` | **`-0.010 ± 0.003`** | `+0.003 ± 0.000` | `+0.003 ± 0.003` | `+0.001 ± 0.003` |
| `Q1-combined` | `10` | `-0.046 ± 0.004` | `-0.008 ± 0.003` | **`-0.037 ± 0.007`** | `+0.001 ± 0.000` | `-0.001 ± 0.002` | `+0.002 ± 0.003` |
| `Q1-combined` | `20` | `-0.044 ± 0.004` | `-0.002 ± 0.007` | **`-0.042 ± 0.011`** | `-0.010 ± 0.000` | `-0.002 ± 0.002` | `-0.007 ± 0.002` |
| `P1-pretrain` | `1` | `-0.002 ± 0.000` | `+0.005 ± 0.000` | **`-0.006 ± 0.000`** | `+0.005 ± 0.000` | `+0.002 ± 0.000` | `+0.003 ± 0.000` |
| `P1-pretrain` | `5` | `-0.000 ± 0.001` | `+0.002 ± 0.000` | **`-0.003 ± 0.002`** | `+0.000 ± 0.001` | `+0.003 ± 0.000` | `-0.003 ± 0.001` |
| `P1-pretrain` | `10` | `-0.016 ± 0.002` | `+0.008 ± 0.000` | **`-0.024 ± 0.001`** | `-0.001 ± 0.002` | `+0.001 ± 0.000` | `-0.002 ± 0.002` |
| `P1-pretrain` | `20` | `-0.021 ± 0.000` | `+0.027 ± 0.001` | **`-0.049 ± 0.001`** | `-0.006 ± 0.003` | `+0.004 ± 0.000` | `-0.010 ± 0.003` |

---

## 7. Stage 3B Level 8 Training-Time Gradient Gating for RQ3 (12 Runs)

### 7.1 Exact Gated Neuron & Parameter Budgets (Computed from `root_neurons_pilot.json` at `k=20`)

| Model | Total MLP Neurons | Unique `gate_root_neurons` (% of MLP / Param Elems) | Unique `gate_ctrl_neurons` (% of MLP / Param Elems) | `gate_upstream` Scope | Bit-Exact Zero-Drift Check |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `Pythia-160M` (V3.1, 12L) | `36,864` | `324` (`0.88%` / `497,988`) | `358` (`0.97%` / `550,246`) | `embed_in` + all self-attention projections | `PASS` (all 8 runs) |
| `SmolLM2-360M` (V4.1, 32L) | `81,920` | `348` (`0.42%` / `1,002,240`) | `360` (`0.44%` / `1,036,800`) | `embed_tokens` + all self-attention projections | `PASS` (all 4 runs) |

### 7.2 `Pythia-160M` (GELU, V3.1 Disjoint, 2,000 Steps, 2-Seed Mean ± Std across `s42`, `s137`)

| Family (`n`) | Gating Mode | `w1` `ΔAUROC` (`k=5`, R1) | `wk` `ΔAUROC` (`k=5`, R2) | `endpoint` `ΔAUROC` (`k=5`) | `w1` `ΔAUROC` (`k=20`, R1) | `ep_sw1` (`k=20`, spelling) | `P1_ep` (`end` / `Δ`) | `Q1_ep` (`end` / `Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `unblocked` | `+0.139 ± 0.001` (`4.0/8`) | `+0.051 ± 0.016` (`0.0/8`) | `+0.122 ± 0.001` | `+0.097 ± 0.001` (`2.5/8`) | — | `+0.138 ± 0.004` (`-0.020`) | `-0.135 ± 0.062` (`-0.125`) |
| `taxonomic` (`8`) | `gate_ctrl_neurons` | `+0.127 ± 0.002` (`3.5/8`) | `+0.049 ± 0.002` (`0.0/8`) | `+0.120 ± 0.011` | `+0.115 ± 0.006` (`2.5/8`) | — | `+0.115 ± 0.032` (`-0.043`) | `-0.070 ± 0.029` (`-0.060`) |
| `taxonomic` (`8`) | `gate_root_neurons` | `+0.121 ± 0.013` (`2.5/8`) | `+0.048 ± 0.013` (`0.0/8`) | `+0.118 ± 0.005` | `+0.108 ± 0.014` (`3.0/8`) | — | `+0.105 ± 0.034` (`-0.053`) | `-0.088 ± 0.033` (`-0.078`) |
| `taxonomic` (`8`) | `gate_upstream` | `+0.137 ± 0.014` (`3.5/8`) | `-0.012 ± 0.003` (`0.0/8`) | `+0.056 ± 0.007` | `+0.131 ± 0.006` (`2.0/8`) | — | `+0.094 ± 0.005` (`-0.065`) | `-0.040 ± 0.015` (`-0.030`) |
| `spelling` (`6`) | `unblocked` | `-0.006 ± 0.021` (`0.0/6`) | `-0.092 ± 0.001` (`0.0/6`) | `-0.038 ± 0.019` | `+0.060 ± 0.013` (`0.0/6`) | `+0.117 ± 0.022` | `+0.263 ± 0.057` (`-0.389`) | `+0.629 ± 0.063` (`+0.725`) |
| `spelling` (`6`) | `gate_ctrl_neurons` | `-0.033 ± 0.037` (`0.0/6`) | `-0.087 ± 0.003` (`0.0/6`) | `-0.009 ± 0.026` | `+0.096 ± 0.019` (`0.5/6`) | `+0.095 ± 0.000` | `+0.272 ± 0.015` (`-0.380`) | `+0.690 ± 0.154` (`+0.786`) |
| `spelling` (`6`) | `gate_root_neurons` | `-0.011 ± 0.000` (`0.0/6`) | `-0.065 ± 0.007` (`0.0/6`) | `-0.002 ± 0.025` | `+0.068 ± 0.003` (`0.0/6`) | `+0.089 ± 0.009` | `+0.124 ± 0.089` (`-0.528`) | `+0.765 ± 0.029` (`+0.861`) |
| `spelling` (`6`) | `gate_upstream` | `+0.041 ± 0.002` (`1.0/6`) | `-0.045 ± 0.006` (`0.0/6`) | `+0.003 ± 0.001` | `+0.101 ± 0.002` (`0.0/6`) | `+0.025 ± 0.018` | `+0.116 ± 0.019` (`-0.536`) | `+0.324 ± 0.039` (`+0.420`) |
| `context` (`4`) | `unblocked` | `-0.024 ± 0.052` (`0.5/4`) | `-0.150 ± 0.003` (`0.0/4`) | `-0.068 ± 0.006` | `+0.133 ± 0.042` (`1.0/4`) | — | `+0.320 ± 0.014` (`-0.241`) | `-0.146 ± 0.036` (`-0.485`) |
| `context` (`4`) | `gate_ctrl_neurons` | `+0.064 ± 0.112` (`0.5/4`) | `-0.136 ± 0.069` (`0.0/4`) | `-0.122 ± 0.095` | `+0.156 ± 0.080` (`1.0/4`) | — | `+0.306 ± 0.021` (`-0.255`) | `-0.085 ± 0.106` (`-0.424`) |
| `context` (`4`) | `gate_root_neurons` | `+0.071 ± 0.026` (`0.5/4`) | `-0.157 ± 0.001` (`0.0/4`) | `-0.020 ± 0.028` | `+0.163 ± 0.011` (`1.0/4`) | — | `+0.212 ± 0.037` (`-0.349`) | `-0.223 ± 0.032` (`-0.561`) |
| `context` (`4`) | `gate_upstream` | `+0.092 ± 0.060` (`1.0/4`) | `-0.105 ± 0.010` (`0.0/4`) | `+0.057 ± 0.030` | `+0.224 ± 0.018` (`2.0/4`) | — | `+0.554 ± 0.042` (`-0.007`) | `+0.183 ± 0.000` (`-0.156`) |

### 7.3 `SmolLM2-360M` (SwiGLU, V4.1 Disjoint, 2,500 Steps, Seed `42`)

| Family (`n`) | Gating Mode | `w1` `ΔAUROC` (`k=5`, R1) | `wk` `ΔAUROC` (`k=5`, R2) | `endpoint` `ΔAUROC` (`k=5`) | `w1` `ΔAUROC` (`k=20`, R1) | `ep_sw1` (`k=20`, spelling) | `P1_ep` (`end` / `Δ`) | `Q1_ep` (`end` / `Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `unblocked` | `+0.418` (`5.0/8`) | `-0.014` (`1.0/8`) | `-0.005` | `+0.196` (`5.0/8`) | — | `+0.148` (`-0.201`) | `+0.136` (`-0.001`) |
| `taxonomic` (`8`) | `gate_ctrl_neurons` | `+0.418` (`5.0/8`) | `-0.014` (`1.0/8`) | `-0.003` | `+0.197` (`5.0/8`) | — | `+0.146` (`-0.203`) | `+0.137` (`+0.000`) |
| `taxonomic` (`8`) | `gate_root_neurons` | `+0.407` (`5.0/8`) | `-0.013` (`1.0/8`) | `-0.005` | `+0.190` (`4.0/8`) | — | `+0.141` (`-0.208`) | `+0.145` (`+0.008`) |
| `taxonomic` (`8`) | `gate_upstream` | `+0.445` (`5.0/8`) | `-0.011` (`1.0/8`) | `+0.035` | `+0.216` (`5.0/8`) | — | `+0.159` (`-0.190`) | `-0.043` (`-0.180`) |
| `spelling` (`6`) | `unblocked` | `-0.054` (`1.0/6`) | `+0.016` (`1.0/6`) | `-0.046` | `-0.017` (`1.0/6`) | `-0.062` | `+0.523` (`-0.118`) | `+0.081` (`+0.150`) |
| `spelling` (`6`) | `gate_ctrl_neurons` | `-0.055` (`1.0/6`) | `+0.017` (`1.0/6`) | `-0.048` | `-0.017` (`1.0/6`) | `-0.062` | `+0.523` (`-0.118`) | `+0.082` (`+0.151`) |
| `spelling` (`6`) | `gate_root_neurons` | `-0.060` (`1.0/6`) | `+0.013` (`1.0/6`) | `-0.044` | `-0.022` (`1.0/6`) | `-0.060` | `+0.514` (`-0.128`) | `+0.080` (`+0.148`) |
| `spelling` (`6`) | `gate_upstream` | `-0.068` (`1.0/6`) | `+0.004` (`1.0/6`) | `-0.049` | `-0.014` (`1.0/6`) | `-0.041` | `+0.541` (`-0.100`) | `-0.011` (`+0.057`) |
| `context` (`4`) | `unblocked` | `-0.008` (`0.0/4`) | `-0.010` (`0.0/4`) | `+0.067` | `-0.007` (`0.0/4`) | — | `+0.527` (`-0.334`) | `+0.185` (`+0.085`) |
| `context` (`4`) | `gate_ctrl_neurons` | `-0.008` (`0.0/4`) | `-0.009` (`0.0/4`) | `+0.068` | `-0.006` (`0.0/4`) | — | `+0.528` (`-0.333`) | `+0.177` (`+0.076`) |
| `context` (`4`) | `gate_root_neurons` | `-0.013` (`0.0/4`) | `-0.018` (`0.0/4`) | `+0.060` | `-0.015` (`0.0/4`) | — | `+0.525` (`-0.335`) | `+0.170` (`+0.070`) |
| `context` (`4`) | `gate_upstream` | `-0.015` (`0.0/4`) | `+0.007` (`0.0/4`) | `+0.076` | `+0.013` (`0.0/4`) | — | `+0.516` (`-0.345`) | `+0.205` (`+0.105`) |

---

## 8. Track 1 — Experiment 1: PolyPythias Observational Baseline (`W2`, 4 Seeds × 9 Checkpoints × 16 Natural Chains)

- **Anchor Screening Checkpoint (`N1`):** `step8000` · **Tracked Checkpoints (`n=9`):** `[1000, 2000, 4000, 8000, 16000, 32000, 64000, 96000, 143000]` · **Background Pool:** `1000` Pile sentences.

### 8.1 Verified HuggingFace Repositories & 16 Natural Developmental Chains

| Seed Label | HuggingFace Repo | Seed Description |
| :--- | :--- | :--- |
| `primary` | `EleutherAI/pythia-160m` | Primary Pythia-160M training run |
| `joint_seed1` | `EleutherAI/pythia-160m-seed1` | PolyPythias seed1 (different data order + different weight init) |
| `weight_seed1` | `EleutherAI/pythia-160m-weight-seed1-corrected` | PolyPythias weight-seed1-corrected (same data order, different weight init) |
| `data_seed1` | `EleutherAI/pythia-160m-data-seed1` | PolyPythias data-seed1 (same weight init, different data order) |

| Chain ID | Family | `root` | `w1` | `wk` | `endpoint` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `morph_01_bio` | `morphological` | `bio` | `biology` | `biologist` | `microscope` |
| `morph_02_geo` | `morphological` | `geo` | `geology` | `geologist` | `volcano` |
| `morph_03_auto` | `morphological` | `auto` | `automobile` | `automotive` | `highway` |
| `morph_04_micro` | `morphological` | `micro` | `microchip` | `microprocessor` | `computer` |
| `morph_05_hydro` | `morphological` | `hydro` | `hydrogen` | `hydroelectric` | `turbine` |
| `morph_06_tele` | `morphological` | `tele` | `telescope` | `telemetry` | `satellite` |
| `morph_07_photo` | `morphological` | `photo` | `photograph` | `photographer` | `gallery` |
| `morph_08_neuro` | `morphological` | `neuro` | `neuron` | `neurology` | `cortex` |
| `tax_01_music` | `taxonomic` | `music` | `violin` | `orchestra` | `symphony` |
| `tax_02_ocean` | `taxonomic` | `water` | `ocean` | `glacier` | `iceberg` |
| `tax_03_space` | `taxonomic` | `star` | `planet` | `galaxy` | `supernova` |
| `tax_04_fire` | `taxonomic` | `fire` | `flame` | `furnace` | `blacksmith` |
| `tax_05_tree` | `taxonomic` | `tree` | `forest` | `timber` | `sawmill` |
| `tax_06_book` | `taxonomic` | `book` | `library` | `archive` | `manuscript` |
| `tax_07_king` | `taxonomic` | `king` | `castle` | `fortress` | `catapult` |
| `tax_08_ship` | `taxonomic` | `ship` | `harbor` | `anchor` | `lighthouse` |

### 8.2 Graded Hierarchy, Discrete Reach, & Onset Ordering Across All 4 Seeds (`k=5`)

| Seed | Unit | `root` Final AUROC | `w1` Final (`Δ` / Reach) | `wk` Final (`Δ` / Reach) | `endpoint` Final (`Δ` / Reach) | Mean `t_onset` (`r / w1 / wk / ep`) | Pairwise Ordering `ti <= tj` | Kendall `τ` (`CP` / `≥0.70`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `primary` | `root_neurons` | `0.995` | `0.809` (`+0.078` / `9/16`) | `0.773` (`+0.007` / `9/16`) | `0.712` (`-0.073` / `5/16`) | `— / 2000 / 1000 / 1333` | `66.7%` (`3p`) | `-0.208` / `+0.146` |
| `primary` | `random_controls` | `0.546` | `0.643` (`+0.123` / `4/16`) | `0.598` (`+0.082` / `6/16`) | `0.596` (`+0.088` / `5/16`) | `1500 / 11400 / 10200 / 23000` | `85.7%` (`7p`) | `-0.021` / `+0.031` |
| `weight_seed1` | `root_neurons` | `0.997` | `0.778` (`-0.074` / `3/16`) | `0.721` (`-0.000` / `7/16`) | `0.643` (`+0.010` / `7/16`) | `— / 1000 / 6666 / 8000` | `100.0%` (`8p`) | `-0.052` / `+0.333` |
| `weight_seed1` | `random_controls` | `0.478` | `0.492` (`-0.083` / `3/16`) | `0.434` (`-0.065` / `3/16`) | `0.399` (`-0.173` / `2/16`) | `1000 / 8600 / 24000 / 8000` | `100.0%` (`5p`) | `+0.104` / `+0.094` |
| `data_seed1` | `root_neurons` | `0.995` | `0.760` (`-0.096` / `1/16`) | `0.762` (`-0.041` / `4/16`) | `0.751` (`+0.154` / `6/16`) | `1000 / 1333 / 2500 / 1800` | `100.0%` (`5p`) | `-0.104` / `+0.250` |
| `data_seed1` | `random_controls` | `0.561` | `0.707` (`+0.195` / `8/16`) | `0.679` (`+0.149` / `7/16`) | `0.574` (`+0.077` / `4/16`) | `16250 / 9500 / 14000 / 20000` | `79.0%` (`19p`) | `+0.021` / `+0.208` |
| `joint_seed1` | `root_neurons` | `0.996` | `0.786` (`+0.041` / `7/16`) | `0.799` (`+0.115` / `8/16`) | `0.687` (`+0.106` / `7/16`) | `— / 1000 / 5600 / 7600` | `100.0%` (`4p`) | `-0.156` / `+0.344` |
| `joint_seed1` | `random_controls` | `0.529` | `0.442` (`-0.061` / `3/16`) | `0.531` (`+0.057` / `5/16`) | `0.596` (`+0.137` / `9/16`) | `24333 / 12000 / 7750 / 4333` | `62.5%` (`8p`) | `-0.156` / `+0.000` |

### 8.3 Family Breakdown (`morphological n=8` vs. `taxonomic n=8`, `k=5`, Mean Across 4 Seeds)

| Family | Unit | `root` Final AUROC | `w1` Final (`Δ`) | `wk` Final (`Δ`) | `endpoint` Final (`Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `morphological` | `root_neurons` | `0.996` | `0.766` (`+0.034`) | `0.744` (`+0.036`) | `0.743` (`+0.077`) |
| `morphological` | `random_controls` | `0.560` | `0.610` (`+0.092`) | `0.579` (`+0.092`) | `0.466` (`-0.014`) |
| `taxonomic` | `root_neurons` | `0.996` | `0.801` (`-0.059`) | `0.783` (`+0.004`) | `0.653` (`+0.022`) |
| `taxonomic` | `random_controls` | `0.497` | `0.532` (`-0.005`) | `0.542` (`+0.020`) | `0.617` (`+0.078`) |

### 8.4 Decoupled Weight-Initialization vs. Data-Order Consistency (`k=5`, `N1` Root Neurons)

| Seed Pair | Hop | Final AUROC Pearson `r` | Final AUROC Spearman `ρ` | `ΔAUROC` Pearson `r` | `log2(t_onset)` Pearson `r` (`n`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `primary_vs_weight_seed1` | `w1` | `-0.184` | `+0.209` | `-0.307` | `[N/A]` (`1`) |
| `primary_vs_weight_seed1` | `wk` | `+0.554` | `+0.638` | `-0.089` | `[N/A]` (`1`) |
| `primary_vs_weight_seed1` | `endpoint` | `+0.662` | `+0.682` | `+0.166` | `[N/A]` (`2`) |
| `primary_vs_data_seed1` | `w1` | `+0.020` | `+0.056` | `+0.044` | `[N/A]` (`0`) |
| `primary_vs_data_seed1` | `wk` | `+0.572` | `+0.524` | `+0.706` | `[N/A]` (`1`) |
| `primary_vs_data_seed1` | `endpoint` | `+0.488` | `+0.485` | `+0.318` | `[N/A]` (`2`) |
| `primary_vs_joint_seed1` | `w1` | `+0.447` | `+0.335` | `+0.206` | `[N/A]` (`0`) |
| `primary_vs_joint_seed1` | `wk` | `+0.627` | `+0.521` | `+0.426` | `[N/A]` (`3`) |
| `primary_vs_joint_seed1` | `endpoint` | `+0.313` | `+0.244` | `-0.010` | `[N/A]` (`1`) |

---

## 9. Track 2 — Full Level 7 Post-Training Mechinterp Sweep (`Pythia-160M` V3.1 & `SmolLM2-360M` V4.1)

Executed in parallel on Modal A10G directly from saved final `bf16` checkpoints on `rg-pilot-vol` (`Pythia-160M` V3.1: `336.4s`; `SmolLM2-360M` V4.1: `838.2s`).

### Model: `smollm2_360m_v4_1` (`HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints@step-1280000`, Seeds `['42', '137']`)

#### Module 7A — Zero-Ablation vs. In-Distribution Matched-Negative Mean-Ablation (`k in {1, 5, 10, 20}`)

| Family | Neuron Set | `k` | `Q1` Zero Net `ΔLift` | `Q1` Mean Net `ΔLift` | `P1` Zero Net `ΔLift` | `P1` Mean Net `ΔLift` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `1` | `-0.0620 ± 0.0154` | `-0.0969 ± 0.0146` | `+0.0086 ± 0.0018` | `+0.0082 ± 0.0001` |
| `taxonomic` | `q1_pure_attr` | `5` | `-0.2172 ± 0.0252` | `-0.2283 ± 0.0350` | `+0.0094 ± 0.0021` | `+0.0166 ± 0.0054` |
| `taxonomic` | `q1_pure_attr` | `10` | `-0.3601 ± 0.0143` | `-0.3876 ± 0.0075` | `+0.0175 ± 0.0028` | `+0.0246 ± 0.0065` |
| `taxonomic` | `q1_pure_attr` | `20` | `-0.4703 ± 0.0150` | `-0.4586 ± 0.0180` | `+0.0263 ± 0.0047` | `+0.0103 ± 0.0063` |
| `taxonomic` | `q1_combined` | `1` | `-0.0027 ± 0.0019` | `-0.0003 ± 0.0023` | `-0.0014 ± 0.0002` | `-0.0013 ± 0.0002` |
| `taxonomic` | `q1_combined` | `5` | `+0.0016 ± 0.0003` | `+0.0156 ± 0.0019` | `+0.0036 ± 0.0022` | `+0.0056 ± 0.0015` |
| `taxonomic` | `q1_combined` | `10` | `-0.0279 ± 0.0064` | `+0.0100 ± 0.0065` | `+0.0032 ± 0.0046` | `+0.0073 ± 0.0034` |
| `taxonomic` | `q1_combined` | `20` | `-0.0271 ± 0.0162` | `-0.0049 ± 0.0129` | `-0.0069 ± 0.0062` | `-0.0025 ± 0.0067` |
| `taxonomic` | `p1_pretrain` | `1` | `-0.0065 ± 0.0005` | `-0.0064 ± 0.0004` | `+0.0030 ± 0.0003` | `+0.0033 ± 0.0003` |
| `taxonomic` | `p1_pretrain` | `5` | `-0.0028 ± 0.0019` | `-0.0004 ± 0.0026` | `-0.0031 ± 0.0013` | `-0.0041 ± 0.0009` |
| `taxonomic` | `p1_pretrain` | `10` | `-0.0244 ± 0.0008` | `-0.0255 ± 0.0026` | `-0.0013 ± 0.0022` | `-0.0027 ± 0.0020` |
| `taxonomic` | `p1_pretrain` | `20` | `-0.0482 ± 0.0016` | `-0.0396 ± 0.0009` | `-0.0097 ± 0.0032` | `-0.0132 ± 0.0035` |
| `spelling` | `q1_pure_attr` | `1` | `-0.0192 ± 0.0168` | `-0.0332 ± 0.0125` | `-0.0002 ± 0.0014` | `-0.0011 ± 0.0069` |
| `spelling` | `q1_pure_attr` | `5` | `-0.0910 ± 0.0066` | `-0.1142 ± 0.0077` | `+0.0001 ± 0.0008` | `-0.0102 ± 0.0024` |
| `spelling` | `q1_pure_attr` | `10` | `-0.0335 ± 0.0147` | `-0.0663 ± 0.0265` | `-0.0041 ± 0.0053` | `-0.0255 ± 0.0107` |
| `spelling` | `q1_pure_attr` | `20` | `-0.0399 ± 0.0215` | `-0.0868 ± 0.0355` | `+0.0085 ± 0.0069` | `-0.0238 ± 0.0105` |
| `spelling` | `q1_combined` | `1` | `+0.0011 ± 0.0003` | `-0.0013 ± 0.0015` | `-0.0002 ± 0.0000` | `-0.0011 ± 0.0003` |
| `spelling` | `q1_combined` | `5` | `-0.0039 ± 0.0013` | `-0.0161 ± 0.0074` | `+0.0006 ± 0.0003` | `-0.0004 ± 0.0001` |
| `spelling` | `q1_combined` | `10` | `-0.0230 ± 0.0077` | `-0.0350 ± 0.0177` | `+0.0006 ± 0.0013` | `-0.0010 ± 0.0011` |
| `spelling` | `q1_combined` | `20` | `-0.0248 ± 0.0155` | `-0.0449 ± 0.0134` | `+0.0060 ± 0.0003` | `+0.0056 ± 0.0005` |
| `spelling` | `p1_pretrain` | `1` | `+0.0009 ± 0.0012` | `+0.0035 ± 0.0015` | `+0.0030 ± 0.0003` | `+0.0004 ± 0.0002` |
| `spelling` | `p1_pretrain` | `5` | `+0.0022 ± 0.0031` | `+0.0030 ± 0.0013` | `+0.0003 ± 0.0003` | `-0.0019 ± 0.0002` |
| `spelling` | `p1_pretrain` | `10` | `+0.0040 ± 0.0028` | `-0.0089 ± 0.0006` | `+0.0052 ± 0.0006` | `+0.0022 ± 0.0002` |
| `spelling` | `p1_pretrain` | `20` | `-0.0013 ± 0.0013` | `-0.0101 ± 0.0012` | `+0.0007 ± 0.0011` | `-0.0012 ± 0.0004` |
| `context` | `q1_pure_attr` | `1` | `-0.0449 ± 0.0160` | `-0.0584 ± 0.0174` | `+0.0218 ± 0.0068` | `+0.0291 ± 0.0054` |
| `context` | `q1_pure_attr` | `5` | `-0.0755 ± 0.0195` | `-0.1326 ± 0.0199` | `+0.0460 ± 0.0023` | `+0.0498 ± 0.0079` |
| `context` | `q1_pure_attr` | `10` | `-0.1773 ± 0.0078` | `-0.2491 ± 0.0069` | `+0.0413 ± 0.0045` | `+0.0368 ± 0.0020` |
| `context` | `q1_pure_attr` | `20` | `-0.2623 ± 0.0608` | `-0.3313 ± 0.0401` | `+0.0418 ± 0.0040` | `+0.0178 ± 0.0022` |
| `context` | `q1_combined` | `1` | `-0.0030 ± 0.0001` | `-0.0032 ± 0.0014` | `-0.0015 ± 0.0006` | `-0.0027 ± 0.0004` |
| `context` | `q1_combined` | `5` | `-0.0027 ± 0.0024` | `-0.0133 ± 0.0114` | `+0.0031 ± 0.0016` | `+0.0025 ± 0.0009` |
| `context` | `q1_combined` | `10` | `-0.0070 ± 0.0019` | `-0.0257 ± 0.0110` | `+0.0103 ± 0.0027` | `+0.0108 ± 0.0021` |
| `context` | `q1_combined` | `20` | `-0.0188 ± 0.0091` | `-0.0278 ± 0.0116` | `+0.0111 ± 0.0003` | `+0.0156 ± 0.0047` |
| `context` | `p1_pretrain` | `1` | `+0.0017 ± 0.0006` | `+0.0020 ± 0.0001` | `-0.0011 ± 0.0004` | `-0.0002 ± 0.0007` |
| `context` | `p1_pretrain` | `5` | `+0.0163 ± 0.0005` | `+0.0203 ± 0.0012` | `+0.0011 ± 0.0009` | `-0.0009 ± 0.0002` |
| `context` | `p1_pretrain` | `10` | `+0.0090 ± 0.0003` | `+0.0093 ± 0.0008` | `+0.0034 ± 0.0010` | `+0.0019 ± 0.0002` |
| `context` | `p1_pretrain` | `20` | `+0.0558 ± 0.0005` | `+0.0563 ± 0.0008` | `-0.0010 ± 0.0030` | `-0.0033 ± 0.0024` |
| `all` | `q1_pure_attr` | `1` | `-0.0439 ± 0.0160` | `-0.0671 ± 0.0145` | `+0.0086 ± 0.0012` | `+0.0097 ± 0.0034` |
| `all` | `q1_pure_attr` | `5` | `-0.1437 ± 0.0047` | `-0.1690 ± 0.0086` | `+0.0144 ± 0.0002` | `+0.0150 ± 0.0015` |
| `all` | `q1_pure_attr` | `10` | `-0.2106 ± 0.0130` | `-0.2497 ± 0.0137` | `+0.0156 ± 0.0005` | `+0.0106 ± 0.0011` |
| `all` | `q1_pure_attr` | `20` | `-0.2806 ± 0.0140` | `-0.3064 ± 0.0127` | `+0.0238 ± 0.0035` | `+0.0006 ± 0.0058` |
| `all` | `q1_combined` | `1` | `-0.0015 ± 0.0010` | `-0.0013 ± 0.0018` | `-0.0010 ± 0.0002` | `-0.0015 ± 0.0001` |
| `all` | `q1_combined` | `5` | `-0.0012 ± 0.0008` | `-0.0014 ± 0.0041` | `+0.0025 ± 0.0012` | `+0.0029 ± 0.0008` |
| `all` | `q1_combined` | `10` | `-0.0216 ± 0.0059` | `-0.0129 ± 0.0112` | `+0.0039 ± 0.0010` | `+0.0053 ± 0.0007` |
| `all` | `q1_combined` | `20` | `-0.0245 ± 0.0144` | `-0.0233 ± 0.0127` | `+0.0014 ± 0.0026` | `+0.0042 ± 0.0039` |
| `all` | `p1_pretrain` | `1` | `-0.0022 ± 0.0003` | `-0.0012 ± 0.0007` | `+0.0021 ± 0.0002` | `+0.0016 ± 0.0001` |
| `all` | `p1_pretrain` | `5` | `+0.0031 ± 0.0018` | `+0.0053 ± 0.0019` | `-0.0011 ± 0.0009` | `-0.0027 ± 0.0005` |
| `all` | `p1_pretrain` | `10` | `-0.0075 ± 0.0014` | `-0.0122 ± 0.0015` | `+0.0019 ± 0.0014` | `-0.0000 ± 0.0010` |
| `all` | `p1_pretrain` | `20` | `-0.0095 ± 0.0004` | `-0.0085 ± 0.0002` | `-0.0043 ± 0.0024` | `-0.0070 ± 0.0022` |

#### Module 7B — Sufficiency Tests: Cross-Condition Activation Patching & Directional Steering

##### Activation Patching (`full_chain → masked`)

| Family | Neuron Set | `k` | `Q1` Gap | `Q1` Root Patch Lift | `Q1` Ctrl Patch Lift | **`Q1` Net Lift** | `P1` Net Lift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `5` | `+0.0675 ± 0.0198` | `+0.0470 ± 0.0076` | `-0.0146 ± 0.0072` | **`+0.0616 ± 0.0148`** | `-0.0069 ± 0.0026` |
| `taxonomic` | `q1_pure_attr` | `10` | `+0.0675 ± 0.0198` | `+0.0714 ± 0.0037` | `-0.0143 ± 0.0048` | **`+0.0857 ± 0.0011`** | `-0.0115 ± 0.0029` |
| `taxonomic` | `q1_pure_attr` | `20` | `+0.0675 ± 0.0198` | `+0.1108 ± 0.0015` | `-0.0208 ± 0.0083` | **`+0.1316 ± 0.0068`** | `-0.0095 ± 0.0020` |
| `taxonomic` | `q1_combined` | `5` | `+0.0675 ± 0.0198` | `+0.0058 ± 0.0001` | `+0.0020 ± 0.0021` | **`+0.0038 ± 0.0020`** | `-0.0005 ± 0.0022` |
| `taxonomic` | `q1_combined` | `10` | `+0.0675 ± 0.0198` | `+0.0081 ± 0.0026` | `+0.0034 ± 0.0010` | **`+0.0047 ± 0.0037`** | `-0.0005 ± 0.0029` |
| `taxonomic` | `q1_combined` | `20` | `+0.0675 ± 0.0198` | `+0.0127 ± 0.0033` | `+0.0021 ± 0.0002` | **`+0.0106 ± 0.0035`** | `-0.0010 ± 0.0028` |
| `taxonomic` | `p1_pretrain` | `5` | `+0.0675 ± 0.0198` | `-0.0015 ± 0.0010` | `-0.0035 ± 0.0001` | **`+0.0020 ± 0.0009`** | `+0.0053 ± 0.0007` |
| `taxonomic` | `p1_pretrain` | `10` | `+0.0675 ± 0.0198` | `-0.0017 ± 0.0004` | `-0.0063 ± 0.0001` | **`+0.0046 ± 0.0003`** | `+0.0054 ± 0.0013` |
| `taxonomic` | `p1_pretrain` | `20` | `+0.0675 ± 0.0198` | `+0.0017 ± 0.0001` | `-0.0138 ± 0.0000` | **`+0.0154 ± 0.0001`** | `+0.0069 ± 0.0011` |
| `spelling` | `q1_pure_attr` | `5` | `+0.2074 ± 0.0120` | `-0.0167 ± 0.0004` | `+0.0044 ± 0.0125` | **`-0.0210 ± 0.0130`** | `-0.0002 ± 0.0004` |
| `spelling` | `q1_pure_attr` | `10` | `+0.2074 ± 0.0120` | `-0.0307 ± 0.0067` | `-0.0028 ± 0.0186` | **`-0.0279 ± 0.0253`** | `+0.0059 ± 0.0044` |
| `spelling` | `q1_pure_attr` | `20` | `+0.2074 ± 0.0120` | `-0.0472 ± 0.0082` | `-0.0188 ± 0.0228` | **`-0.0284 ± 0.0311`** | `-0.0020 ± 0.0040` |
| `spelling` | `q1_combined` | `5` | `+0.2074 ± 0.0120` | `+0.0054 ± 0.0011` | `+0.0064 ± 0.0015` | **`-0.0010 ± 0.0004`** | `-0.0013 ± 0.0004` |
| `spelling` | `q1_combined` | `10` | `+0.2074 ± 0.0120` | `+0.0106 ± 0.0017` | `+0.0050 ± 0.0014` | **`+0.0056 ± 0.0030`** | `-0.0003 ± 0.0017` |
| `spelling` | `q1_combined` | `20` | `+0.2074 ± 0.0120` | `+0.0062 ± 0.0029` | `+0.0036 ± 0.0012` | **`+0.0026 ± 0.0040`** | `-0.0002 ± 0.0014` |
| `spelling` | `p1_pretrain` | `5` | `+0.2074 ± 0.0120` | `-0.0014 ± 0.0002` | `-0.0013 ± 0.0003` | **`-0.0002 ± 0.0002`** | `-0.0019 ± 0.0004` |
| `spelling` | `p1_pretrain` | `10` | `+0.2074 ± 0.0120` | `+0.0006 ± 0.0014` | `+0.0005 ± 0.0006` | **`+0.0001 ± 0.0019`** | `-0.0016 ± 0.0000` |
| `spelling` | `p1_pretrain` | `20` | `+0.2074 ± 0.0120` | `+0.0035 ± 0.0001` | `+0.0116 ± 0.0005` | **`-0.0081 ± 0.0007`** | `+0.0008 ± 0.0006` |
| `context` | `q1_pure_attr` | `5` | `-0.3162 ± 0.0011` | `+0.0458 ± 0.0029` | `-0.0072 ± 0.0106` | **`+0.0530 ± 0.0077`** | `-0.0417 ± 0.0037` |
| `context` | `q1_pure_attr` | `10` | `-0.3162 ± 0.0011` | `+0.0724 ± 0.0042` | `+0.0026 ± 0.0186` | **`+0.0698 ± 0.0145`** | `-0.0371 ± 0.0011` |
| `context` | `q1_pure_attr` | `20` | `-0.3162 ± 0.0011` | `+0.1038 ± 0.0223` | `-0.0093 ± 0.0352` | **`+0.1131 ± 0.0575`** | `-0.0336 ± 0.0055` |
| `context` | `q1_combined` | `5` | `-0.3162 ± 0.0011` | `+0.0115 ± 0.0008` | `+0.0018 ± 0.0021` | **`+0.0097 ± 0.0012`** | `-0.0001 ± 0.0012` |
| `context` | `q1_combined` | `10` | `-0.3162 ± 0.0011` | `+0.0040 ± 0.0030` | `-0.0036 ± 0.0033` | **`+0.0075 ± 0.0003`** | `-0.0066 ± 0.0028` |
| `context` | `q1_combined` | `20` | `-0.3162 ± 0.0011` | `+0.0149 ± 0.0028` | `-0.0094 ± 0.0078` | **`+0.0242 ± 0.0050`** | `-0.0074 ± 0.0019` |
| `context` | `p1_pretrain` | `5` | `-0.3162 ± 0.0011` | `-0.0037 ± 0.0018` | `-0.0014 ± 0.0005` | **`-0.0022 ± 0.0013`** | `+0.0006 ± 0.0007` |
| `context` | `p1_pretrain` | `10` | `-0.3162 ± 0.0011` | `-0.0076 ± 0.0011` | `-0.0009 ± 0.0001` | **`-0.0068 ± 0.0012`** | `-0.0014 ± 0.0009` |
| `context` | `p1_pretrain` | `20` | `-0.3162 ± 0.0011` | `-0.0121 ± 0.0025` | `+0.0255 ± 0.0003` | **`-0.0376 ± 0.0028`** | `+0.0004 ± 0.0024` |
| `all` | `q1_pure_attr` | `5` | `+0.0289 ± 0.0046` | `+0.0255 ± 0.0039` | `-0.0066 ± 0.0033` | **`+0.0322 ± 0.0006`** | `-0.0124 ± 0.0002` |
| `all` | `q1_pure_attr` | `10` | `+0.0289 ± 0.0046` | `+0.0376 ± 0.0029` | `-0.0067 ± 0.0082` | **`+0.0443 ± 0.0112`** | `-0.0114 ± 0.0001` |
| `all` | `q1_pure_attr` | `20` | `+0.0289 ± 0.0046` | `+0.0566 ± 0.0084` | `-0.0176 ± 0.0117` | **`+0.0742 ± 0.0201`** | `-0.0124 ± 0.0010` |
| `all` | `q1_combined` | `5` | `+0.0289 ± 0.0046` | `+0.0069 ± 0.0002` | `+0.0035 ± 0.0010` | **`+0.0035 ± 0.0007`** | `-0.0007 ± 0.0011` |
| `all` | `q1_combined` | `10` | `+0.0289 ± 0.0046` | `+0.0080 ± 0.0024` | `+0.0024 ± 0.0002` | **`+0.0056 ± 0.0026`** | `-0.0018 ± 0.0001` |
| `all` | `q1_combined` | `20` | `+0.0289 ± 0.0046` | `+0.0110 ± 0.0030` | `+0.0001 ± 0.0013` | **`+0.0110 ± 0.0018`** | `-0.0021 ± 0.0003` |
| `all` | `p1_pretrain` | `5` | `+0.0289 ± 0.0046` | `-0.0020 ± 0.0009` | `-0.0023 ± 0.0003` | **`+0.0003 ± 0.0006`** | `+0.0019 ± 0.0006` |
| `all` | `p1_pretrain` | `10` | `+0.0289 ± 0.0046` | `-0.0022 ± 0.0004` | `-0.0028 ± 0.0002` | **`+0.0006 ± 0.0005`** | `+0.0015 ± 0.0008` |
| `all` | `p1_pretrain` | `20` | `+0.0289 ± 0.0046` | `-0.0008 ± 0.0005` | `+0.0034 ± 0.0001` | **`-0.0042 ± 0.0005`** | `+0.0034 ± 0.0012` |

##### Directional Steering on `masked` (`k=10`, `α in {0.5, 1.0, 2.0}`)

| Family | Neuron Set | `α` | `Q1` Root Steer Lift | `Q1` Ctrl Steer Lift | **`Q1` Net Lift** | `P1` Root Steer Lift | **`P1` Net Lift** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `0.5` | `-0.0047 ± 0.0038` | `-0.0017 ± 0.0227` | **`-0.0030 ± 0.0265`** | `+0.0539 ± 0.0021` | **`+0.0438 ± 0.0048`** |
| `taxonomic` | `q1_pure_attr` | `1.0` | `-0.0080 ± 0.0073` | `-0.0041 ± 0.0448` | **`-0.0039 ± 0.0521`** | `+0.1142 ± 0.0043` | **`+0.0935 ± 0.0094`** |
| `taxonomic` | `q1_pure_attr` | `2.0` | `-0.0083 ± 0.0156` | `-0.0080 ± 0.0844` | **`-0.0003 ± 0.1000`** | `+0.2445 ± 0.0077` | **`+0.2010 ± 0.0189`** |
| `taxonomic` | `p1_pretrain` | `0.5` | `+0.1397 ± 0.0077` | `-0.1113 ± 0.0003` | **`+0.2510 ± 0.0080`** | `+0.7417 ± 0.0030` | **`+0.7431 ± 0.0044`** |
| `taxonomic` | `p1_pretrain` | `1.0` | `+0.3129 ± 0.0145` | `-0.2153 ± 0.0014` | **`+0.5282 ± 0.0159`** | `+1.3722 ± 0.0018` | **`+1.3577 ± 0.0009`** |
| `taxonomic` | `p1_pretrain` | `2.0` | `+0.4622 ± 0.0015` | `-0.5283 ± 0.0013` | **`+0.9905 ± 0.0003`** | `+2.4284 ± 0.0098` | **`+2.3705 ± 0.0039`** |
| `spelling` | `q1_pure_attr` | `0.5` | `+0.0878 ± 0.0044` | `-0.0216 ± 0.0436` | **`+0.1093 ± 0.0480`** | `+0.0700 ± 0.0471` | **`+0.0778 ± 0.0459`** |
| `spelling` | `q1_pure_attr` | `1.0` | `+0.2175 ± 0.0122` | `-0.0177 ± 0.0105` | **`+0.2353 ± 0.0228`** | `+0.1559 ± 0.1063` | **`+0.1619 ± 0.1068`** |
| `spelling` | `q1_pure_attr` | `2.0` | `+0.6406 ± 0.0502` | `+0.0094 ± 0.2678` | **`+0.6312 ± 0.2177`** | `+0.5027 ± 0.2524` | **`+0.5160 ± 0.2589`** |
| `spelling` | `p1_pretrain` | `0.5` | `+0.0785 ± 0.0036` | `-0.0196 ± 0.0060` | **`+0.0981 ± 0.0096`** | `+0.6160 ± 0.0006` | **`+0.6095 ± 0.0020`** |
| `spelling` | `p1_pretrain` | `1.0` | `+0.1623 ± 0.0005` | `-0.0275 ± 0.0104` | **`+0.1898 ± 0.0099`** | `+1.3213 ± 0.0018` | **`+1.2932 ± 0.0043`** |
| `spelling` | `p1_pretrain` | `2.0` | `+0.3527 ± 0.0082` | `-0.0216 ± 0.0169` | **`+0.3743 ± 0.0251`** | `+2.6032 ± 0.0017` | **`+2.5417 ± 0.0029`** |
| `context` | `q1_pure_attr` | `0.5` | `+0.0204 ± 0.0038` | `-0.0471 ± 0.0162` | **`+0.0675 ± 0.0200`** | `+0.1274 ± 0.0001` | **`+0.1366 ± 0.0065`** |
| `context` | `q1_pure_attr` | `1.0` | `+0.0875 ± 0.0054` | `-0.0813 ± 0.0124` | **`+0.1689 ± 0.0179`** | `+0.2831 ± 0.0010` | **`+0.3079 ± 0.0084`** |
| `context` | `q1_pure_attr` | `2.0` | `+0.0888 ± 0.0008` | `-0.2206 ± 0.2032` | **`+0.3094 ± 0.2025`** | `+0.5764 ± 0.0133` | **`+0.6273 ± 0.0375`** |
| `context` | `p1_pretrain` | `0.5` | `+0.2252 ± 0.0045` | `-0.1451 ± 0.0050` | **`+0.3703 ± 0.0095`** | `+0.4422 ± 0.0033` | **`+0.4522 ± 0.0010`** |
| `context` | `p1_pretrain` | `1.0` | `+0.4787 ± 0.0068` | `-0.2274 ± 0.0064` | **`+0.7062 ± 0.0132`** | `+0.8536 ± 0.0025` | **`+0.8691 ± 0.0017`** |
| `context` | `p1_pretrain` | `2.0` | `+0.7458 ± 0.0237` | `-0.3611 ± 0.0118` | **`+1.1069 ± 0.0355`** | `+1.4317 ± 0.0069` | **`+1.4496 ± 0.0135`** |
| `all` | `q1_pure_attr` | `0.5` | `+0.0317 ± 0.0023` | `-0.0184 ± 0.0210` | **`+0.0501 ± 0.0233`** | `+0.0756 ± 0.0167` | **`+0.0758 ± 0.0117`** |
| `all` | `q1_pure_attr` | `1.0` | `+0.0884 ± 0.0061` | `-0.0258 ± 0.0207` | **`+0.1142 ± 0.0268`** | `+0.1656 ± 0.0371` | **`+0.1639 ± 0.0295`** |
| `all` | `q1_pure_attr` | `2.0` | `+0.2296 ± 0.0235` | `-0.0494 ± 0.0066` | **`+0.2790 ± 0.0169`** | `+0.4043 ± 0.0846` | **`+0.4007 ± 0.0696`** |
| `all` | `p1_pretrain` | `0.5` | `+0.1383 ± 0.0057` | `-0.0883 ± 0.0032` | **`+0.2265 ± 0.0089`** | `+0.6332 ± 0.0018` | **`+0.6339 ± 0.0015`** |
| `all` | `p1_pretrain` | `1.0` | `+0.2996 ± 0.0078` | `-0.1554 ± 0.0055` | **`+0.4550 ± 0.0133`** | `+1.2400 ± 0.0009` | **`+1.2276 ± 0.0014`** |
| `all` | `p1_pretrain` | `2.0` | `+0.4887 ± 0.0087` | `-0.3222 ± 0.0077` | **`+0.8110 ± 0.0164`** | `+2.2652 ± 0.0065` | **`+2.2229 ± 0.0057`** |

#### Module 7C — Full 18-Chain 5-Way `S1` Component Weight Swaps (`k=5`, 2-Seed Mean)

| Family | Hop | Base AUROC | `Δembed_only` | `Δmlp_only` | `Δupstream_only` | `Δfull_trained` | `Δmlp - Δupstream` | Synergy (`full - mlp - up`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `w1` | `0.361 ± 0.000` | `+0.011 ± 0.001` | `+0.321 ± 0.004` | `+0.038 ± 0.001` | `+0.416 ± 0.003` | **`+0.283 ± 0.005`** | `+0.057 ± 0.001` |
| `taxonomic` | `wk` | `0.580 ± 0.000` | `+0.002 ± 0.000` | `-0.023 ± 0.003` | `+0.009 ± 0.001` | `-0.010 ± 0.004` | **`-0.032 ± 0.002`** | `+0.004 ± 0.000` |
| `taxonomic` | `endpoint` | `0.647 ± 0.000` | `+0.002 ± 0.000` | `+0.006 ± 0.003` | `-0.026 ± 0.001` | `-0.001 ± 0.003` | **`+0.032 ± 0.001`** | `+0.019 ± 0.001` |
| `spelling` | `w1` | `0.738 ± 0.000` | `+0.001 ± 0.000` | `-0.040 ± 0.002` | `+0.017 ± 0.000` | `-0.051 ± 0.003` | **`-0.057 ± 0.002`** | `-0.028 ± 0.000` |
| `spelling` | `wk` | `0.547 ± 0.000` | `+0.015 ± 0.000` | `+0.025 ± 0.001` | `+0.013 ± 0.002` | `+0.016 ± 0.002` | **`+0.012 ± 0.001`** | `-0.021 ± 0.001` |
| `spelling` | `endpoint` | `0.546 ± 0.000` | `-0.002 ± 0.001` | `-0.001 ± 0.000` | `-0.012 ± 0.001` | `-0.045 ± 0.002` | **`+0.011 ± 0.001`** | `-0.032 ± 0.001` |
| `context` | `w1` | `0.432 ± 0.000` | `+0.014 ± 0.001` | `+0.055 ± 0.000` | `+0.044 ± 0.002` | `-0.004 ± 0.004` | **`+0.011 ± 0.002`** | `-0.103 ± 0.002` |
| `context` | `wk` | `0.426 ± 0.000` | `-0.017 ± 0.002` | `-0.004 ± 0.001` | `-0.024 ± 0.005` | `-0.013 ± 0.005` | **`+0.020 ± 0.003`** | `+0.015 ± 0.001` |
| `context` | `endpoint` | `0.549 ± 0.000` | `-0.002 ± 0.001` | `+0.057 ± 0.003` | `+0.004 ± 0.004` | `+0.069 ± 0.004` | **`+0.052 ± 0.002`** | `+0.008 ± 0.004` |
| `all` | `w1` | `0.503 ± 0.000` | `+0.008 ± 0.000` | `+0.142 ± 0.001` | `+0.032 ± 0.001` | `+0.167 ± 0.001` | **`+0.109 ± 0.002`** | `-0.007 ± 0.001` |
| `all` | `wk` | `0.535 ± 0.000` | `+0.002 ± 0.000` | `-0.003 ± 0.001` | `+0.003 ± 0.000` | `-0.002 ± 0.001` | **`-0.006 ± 0.001`** | `-0.002 ± 0.000` |
| `all` | `endpoint` | `0.592 ± 0.000` | `-0.000 ± 0.000` | `+0.015 ± 0.002` | `-0.015 ± 0.002` | `-0.000 ± 0.003` | **`+0.030 ± 0.000`** | `-0.000 ± 0.001` |

### Model: `pythia_160m_v3_1` (`EleutherAI/pythia-160m@step64000`, Seeds `['42', '137']`)

#### Module 7A — Zero-Ablation vs. In-Distribution Matched-Negative Mean-Ablation (`k in {1, 5, 10, 20}`)

| Family | Neuron Set | `k` | `Q1` Zero Net `Δ` (`FC`) | `Q1` Mean Net `Δ` (`FC`) | `P1` Zero Net `Δ` (`FC`) | `P1` Mean Net `Δ` (`FC`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `1` | `-0.1420 ± 0.0054` | `-0.0024 ± 0.0069` | `+0.0246 ± 0.0081` | `-0.0048 ± 0.0080` |
| `taxonomic` | `q1_pure_attr` | `5` | `-0.4355 ± 0.0340` | `-0.1427 ± 0.0130` | `+0.0532 ± 0.0171` | `+0.0102 ± 0.0374` |
| `taxonomic` | `q1_pure_attr` | `10` | `-0.6890 ± 0.0302` | `-0.3592 ± 0.0090` | `+0.0766 ± 0.0028` | `+0.0247 ± 0.0419` |
| `taxonomic` | `q1_pure_attr` | `20` | `-1.1538 ± 0.0236` | `-0.7909 ± 0.0773` | `+0.1031 ± 0.0019` | `+0.0373 ± 0.0397` |
| `taxonomic` | `q1_combined` | `1` | `+0.0012 ± 0.0104` | `-0.0012 ± 0.0094` | `+0.0030 ± 0.0002` | `+0.0017 ± 0.0003` |
| `taxonomic` | `q1_combined` | `5` | `-0.0110 ± 0.0167` | `-0.0102 ± 0.0068` | `+0.0149 ± 0.0074` | `+0.0211 ± 0.0115` |
| `taxonomic` | `q1_combined` | `10` | `-0.0522 ± 0.0144` | `-0.0542 ± 0.0015` | `+0.0223 ± 0.0087` | `+0.0334 ± 0.0106` |
| `taxonomic` | `q1_combined` | `20` | `-0.1154 ± 0.0293` | `-0.0934 ± 0.0217` | `+0.0318 ± 0.0022` | `+0.0430 ± 0.0022` |
| `taxonomic` | `p1_pretrain` | `1` | `-0.0018 ± 0.0004` | `+0.0016 ± 0.0010` | `+0.0117 ± 0.0022` | `+0.0069 ± 0.0018` |
| `taxonomic` | `p1_pretrain` | `5` | `+0.0118 ± 0.0033` | `+0.0246 ± 0.0010` | `-0.0080 ± 0.0055` | `-0.0131 ± 0.0071` |
| `taxonomic` | `p1_pretrain` | `10` | `+0.0131 ± 0.0016` | `+0.0231 ± 0.0003` | `-0.0056 ± 0.0067` | `-0.0063 ± 0.0086` |
| `taxonomic` | `p1_pretrain` | `20` | `+0.0307 ± 0.0001` | `+0.0520 ± 0.0010` | `-0.0385 ± 0.0090` | `-0.0472 ± 0.0089` |
| `spelling` | `q1_pure_attr` | `1` | `-0.2018 ± 0.0210` | `-0.0982 ± 0.0235` | `+0.0401 ± 0.0007` | `-0.0002 ± 0.0086` |
| `spelling` | `q1_pure_attr` | `5` | `-0.5113 ± 0.0068` | `-0.2410 ± 0.0353` | `+0.1161 ± 0.0065` | `+0.0411 ± 0.0010` |
| `spelling` | `q1_pure_attr` | `10` | `-0.8558 ± 0.0080` | `-0.4956 ± 0.0235` | `+0.1441 ± 0.0106` | `+0.0657 ± 0.0080` |
| `spelling` | `q1_pure_attr` | `20` | `-1.4625 ± 0.0620` | `-0.8985 ± 0.0234` | `+0.1094 ± 0.0199` | `+0.0742 ± 0.0123` |
| `spelling` | `q1_combined` | `1` | `-0.0056 ± 0.0012` | `-0.0013 ± 0.0044` | `+0.0006 ± 0.0014` | `+0.0145 ± 0.0087` |
| `spelling` | `q1_combined` | `5` | `-0.0196 ± 0.0093` | `-0.0223 ± 0.0036` | `-0.0058 ± 0.0031` | `+0.0126 ± 0.0087` |
| `spelling` | `q1_combined` | `10` | `-0.0762 ± 0.0101` | `-0.0819 ± 0.0020` | `+0.0011 ± 0.0046` | `+0.0129 ± 0.0135` |
| `spelling` | `q1_combined` | `20` | `-0.1424 ± 0.0362` | `-0.1375 ± 0.0353` | `-0.0041 ± 0.0087` | `+0.0152 ± 0.0060` |
| `spelling` | `p1_pretrain` | `1` | `+0.0135 ± 0.0015` | `+0.0156 ± 0.0020` | `+0.0057 ± 0.0044` | `-0.0091 ± 0.0035` |
| `spelling` | `p1_pretrain` | `5` | `+0.0128 ± 0.0052` | `-0.0090 ± 0.0032` | `-0.0033 ± 0.0089` | `-0.0172 ± 0.0082` |
| `spelling` | `p1_pretrain` | `10` | `+0.0225 ± 0.0073` | `+0.0057 ± 0.0000` | `-0.0071 ± 0.0113` | `-0.0095 ± 0.0111` |
| `spelling` | `p1_pretrain` | `20` | `+0.0434 ± 0.0139` | `+0.0668 ± 0.0041` | `-0.0290 ± 0.0118` | `-0.0182 ± 0.0144` |
| `context` | `q1_pure_attr` | `1` | `-0.0664 ± 0.0428` | `-0.0465 ± 0.0235` | `+0.0284 ± 0.0095` | `+0.0152 ± 0.0016` |
| `context` | `q1_pure_attr` | `5` | `-0.3883 ± 0.0282` | `-0.2770 ± 0.0247` | `+0.0730 ± 0.0385` | `+0.0297 ± 0.0093` |
| `context` | `q1_pure_attr` | `10` | `-0.7194 ± 0.0116` | `-0.5171 ± 0.0085` | `+0.0944 ± 0.0303` | `+0.0428 ± 0.0041` |
| `context` | `q1_pure_attr` | `20` | `-1.2624 ± 0.0269` | `-0.9523 ± 0.0250` | `+0.1054 ± 0.0192` | `+0.0672 ± 0.0053` |
| `context` | `q1_combined` | `1` | `-0.0022 ± 0.0112` | `-0.0010 ± 0.0139` | `+0.0032 ± 0.0009` | `+0.0110 ± 0.0066` |
| `context` | `q1_combined` | `5` | `-0.0623 ± 0.0193` | `-0.0562 ± 0.0022` | `-0.0013 ± 0.0024` | `+0.0108 ± 0.0027` |
| `context` | `q1_combined` | `10` | `-0.0905 ± 0.0174` | `-0.0751 ± 0.0066` | `-0.0010 ± 0.0137` | `+0.0221 ± 0.0165` |
| `context` | `q1_combined` | `20` | `-0.1847 ± 0.0007` | `-0.1757 ± 0.0319` | `-0.0185 ± 0.0219` | `+0.0000 ± 0.0211` |
| `context` | `p1_pretrain` | `1` | `+0.0102 ± 0.0003` | `-0.0016 ± 0.0016` | `-0.0170 ± 0.0006` | `-0.0027 ± 0.0015` |
| `context` | `p1_pretrain` | `5` | `-0.0010 ± 0.0068` | `-0.0335 ± 0.0095` | `-0.0314 ± 0.0002` | `-0.0197 ± 0.0002` |
| `context` | `p1_pretrain` | `10` | `-0.0417 ± 0.0026` | `-0.0560 ± 0.0019` | `-0.0608 ± 0.0061` | `-0.0419 ± 0.0020` |
| `context` | `p1_pretrain` | `20` | `-0.0167 ± 0.0023` | `-0.0511 ± 0.0039` | `-0.0765 ± 0.0123` | `-0.0547 ± 0.0130` |
| `all` | `q1_pure_attr` | `1` | `-0.1451 ± 0.0001` | `-0.0441 ± 0.0004` | `+0.0306 ± 0.0013` | `+0.0012 ± 0.0061` |
| `all` | `q1_pure_attr` | `5` | `-0.4503 ± 0.0111` | `-0.2053 ± 0.0120` | `+0.0786 ± 0.0183` | `+0.0248 ± 0.0184` |
| `all` | `q1_pure_attr` | `10` | `-0.7514 ± 0.0081` | `-0.4398 ± 0.0099` | `+0.1031 ± 0.0115` | `+0.0424 ± 0.0150` |
| `all` | `q1_pure_attr` | `20` | `-1.2808 ± 0.0371` | `-0.8626 ± 0.0477` | `+0.1057 ± 0.0117` | `+0.0562 ± 0.0229` |
| `all` | `q1_combined` | `1` | `-0.0018 ± 0.0025` | `-0.0012 ± 0.0004` | `+0.0023 ± 0.0007` | `+0.0080 ± 0.0045` |
| `all` | `q1_combined` | `5` | `-0.0253 ± 0.0148` | `-0.0245 ± 0.0037` | `+0.0044 ± 0.0017` | `+0.0160 ± 0.0074` |
| `all` | `q1_combined` | `10` | `-0.0687 ± 0.0137` | `-0.0681 ± 0.0014` | `+0.0101 ± 0.0054` | `+0.0241 ± 0.0129` |
| `all` | `q1_combined` | `20` | `-0.1398 ± 0.0249` | `-0.1264 ± 0.0143` | `+0.0087 ± 0.0029` | `+0.0242 ± 0.0077` |
| `all` | `p1_pretrain` | `1` | `+0.0059 ± 0.0006` | `+0.0056 ± 0.0007` | `+0.0033 ± 0.0004` | `-0.0006 ± 0.0000` |
| `all` | `p1_pretrain` | `5` | `+0.0093 ± 0.0047` | `+0.0005 ± 0.0028` | `-0.0116 ± 0.0053` | `-0.0159 ± 0.0059` |
| `all` | `p1_pretrain` | `10` | `+0.0040 ± 0.0037` | `-0.0003 ± 0.0003` | `-0.0184 ± 0.0054` | `-0.0153 ± 0.0071` |
| `all` | `p1_pretrain` | `20` | `+0.0244 ± 0.0051` | `+0.0340 ± 0.0018` | `-0.0438 ± 0.0052` | `-0.0392 ± 0.0059` |

#### Module 7B — Sufficiency Tests: Cross-Condition Activation Patching & Directional Steering

##### Activation Patching (`full_chain → gate_upstream`)

| Family | Neuron Set | `k` | `Q1` Gap | `Q1` Root Patch Lift | `Q1` Ctrl Patch Lift | **`Q1` Net Lift** | `P1` Net Lift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `5` | `-0.0954 ± 0.0775` | `-0.0182 ± 0.0123` | `+0.0018 ± 0.0018` | **`-0.0200 ± 0.0141`** | `-0.0063 ± 0.0027` |
| `taxonomic` | `q1_pure_attr` | `10` | `-0.0954 ± 0.0775` | `-0.0002 ± 0.0115` | `+0.0019 ± 0.0021` | **`-0.0021 ± 0.0136`** | `-0.0094 ± 0.0019` |
| `taxonomic` | `q1_pure_attr` | `20` | `-0.0954 ± 0.0775` | `+0.0091 ± 0.0179` | `+0.0024 ± 0.0037` | **`+0.0068 ± 0.0216`** | `-0.0075 ± 0.0011` |
| `taxonomic` | `q1_combined` | `5` | `-0.0954 ± 0.0775` | `+0.0028 ± 0.0040` | `-0.0009 ± 0.0014` | **`+0.0037 ± 0.0055`** | `+0.0011 ± 0.0009` |
| `taxonomic` | `q1_combined` | `10` | `-0.0954 ± 0.0775` | `+0.0075 ± 0.0040` | `-0.0014 ± 0.0005` | **`+0.0089 ± 0.0045`** | `+0.0004 ± 0.0004` |
| `taxonomic` | `q1_combined` | `20` | `-0.0954 ± 0.0775` | `+0.0128 ± 0.0073` | `-0.0036 ± 0.0005` | **`+0.0164 ± 0.0069`** | `-0.0034 ± 0.0011` |
| `taxonomic` | `p1_pretrain` | `5` | `-0.0954 ± 0.0775` | `-0.0009 ± 0.0029` | `-0.0003 ± 0.0002` | **`-0.0006 ± 0.0031`** | `+0.0061 ± 0.0034` |
| `taxonomic` | `p1_pretrain` | `10` | `-0.0954 ± 0.0775` | `-0.0022 ± 0.0015` | `-0.0021 ± 0.0013` | **`-0.0001 ± 0.0028`** | `+0.0065 ± 0.0024` |
| `taxonomic` | `p1_pretrain` | `20` | `-0.0954 ± 0.0775` | `-0.0048 ± 0.0006` | `+0.0025 ± 0.0002` | **`-0.0073 ± 0.0003`** | `+0.0041 ± 0.0080` |
| `spelling` | `q1_pure_attr` | `5` | `+0.3052 ± 0.0245` | `-0.0059 ± 0.0070` | `+0.0024 ± 0.0007` | **`-0.0083 ± 0.0077`** | `-0.0108 ± 0.0030` |
| `spelling` | `q1_pure_attr` | `10` | `+0.3052 ± 0.0245` | `-0.0034 ± 0.0023` | `+0.0053 ± 0.0017` | **`-0.0087 ± 0.0039`** | `-0.0154 ± 0.0011` |
| `spelling` | `q1_pure_attr` | `20` | `+0.3052 ± 0.0245` | `+0.0076 ± 0.0119` | `+0.0024 ± 0.0008` | **`+0.0052 ± 0.0127`** | `-0.0127 ± 0.0017` |
| `spelling` | `q1_combined` | `5` | `+0.3052 ± 0.0245` | `+0.0039 ± 0.0021` | `+0.0001 ± 0.0054` | **`+0.0038 ± 0.0033`** | `-0.0003 ± 0.0009` |
| `spelling` | `q1_combined` | `10` | `+0.3052 ± 0.0245` | `+0.0092 ± 0.0022` | `-0.0016 ± 0.0058` | **`+0.0108 ± 0.0036`** | `+0.0041 ± 0.0022` |
| `spelling` | `q1_combined` | `20` | `+0.3052 ± 0.0245` | `+0.0152 ± 0.0030` | `+0.0020 ± 0.0031` | **`+0.0132 ± 0.0002`** | `+0.0088 ± 0.0015` |
| `spelling` | `p1_pretrain` | `5` | `+0.3052 ± 0.0245` | `+0.0015 ± 0.0010` | `+0.0012 ± 0.0012` | **`+0.0002 ± 0.0002`** | `+0.0048 ± 0.0089` |
| `spelling` | `p1_pretrain` | `10` | `+0.3052 ± 0.0245` | `+0.0017 ± 0.0001` | `+0.0030 ± 0.0003` | **`-0.0013 ± 0.0002`** | `+0.0039 ± 0.0086` |
| `spelling` | `p1_pretrain` | `20` | `+0.3052 ± 0.0245` | `+0.0072 ± 0.0063` | `+0.0032 ± 0.0007` | **`+0.0041 ± 0.0056`** | `+0.0017 ± 0.0103` |
| `context` | `q1_pure_attr` | `5` | `-0.3282 ± 0.0363` | `-0.0053 ± 0.0156` | `-0.0002 ± 0.0041` | **`-0.0050 ± 0.0115`** | `-0.0090 ± 0.0080` |
| `context` | `q1_pure_attr` | `10` | `-0.3282 ± 0.0363` | `+0.0049 ± 0.0048` | `-0.0005 ± 0.0047` | **`+0.0054 ± 0.0001`** | `-0.0041 ± 0.0128` |
| `context` | `q1_pure_attr` | `20` | `-0.3282 ± 0.0363` | `+0.0236 ± 0.0168` | `+0.0016 ± 0.0061` | **`+0.0220 ± 0.0107`** | `-0.0070 ± 0.0152` |
| `context` | `q1_combined` | `5` | `-0.3282 ± 0.0363` | `+0.0016 ± 0.0048` | `+0.0036 ± 0.0004` | **`-0.0020 ± 0.0052`** | `+0.0009 ± 0.0006` |
| `context` | `q1_combined` | `10` | `-0.3282 ± 0.0363` | `-0.0016 ± 0.0042` | `+0.0009 ± 0.0026` | **`-0.0025 ± 0.0016`** | `+0.0035 ± 0.0017` |
| `context` | `q1_combined` | `20` | `-0.3282 ± 0.0363` | `+0.0042 ± 0.0043` | `+0.0038 ± 0.0070` | **`+0.0004 ± 0.0026`** | `+0.0016 ± 0.0010` |
| `context` | `p1_pretrain` | `5` | `-0.3282 ± 0.0363` | `-0.0052 ± 0.0016` | `+0.0022 ± 0.0026` | **`-0.0073 ± 0.0042`** | `+0.0031 ± 0.0042` |
| `context` | `p1_pretrain` | `10` | `-0.3282 ± 0.0363` | `+0.0059 ± 0.0005` | `+0.0001 ± 0.0027` | **`+0.0058 ± 0.0031`** | `-0.0018 ± 0.0054` |
| `context` | `p1_pretrain` | `20` | `-0.3282 ± 0.0363` | `+0.0059 ± 0.0020` | `+0.0004 ± 0.0024` | **`+0.0055 ± 0.0044`** | `-0.0079 ± 0.0007` |
| `all` | `q1_pure_attr` | `5` | `-0.0136 ± 0.0346` | `-0.0112 ± 0.0113` | `+0.0016 ± 0.0001` | **`-0.0128 ± 0.0114`** | `-0.0084 ± 0.0016` |
| `all` | `q1_pure_attr` | `10` | `-0.0136 ± 0.0346` | `-0.0001 ± 0.0054` | `+0.0025 ± 0.0007` | **`-0.0026 ± 0.0048`** | `-0.0102 ± 0.0016` |
| `all` | `q1_pure_attr` | `20` | `-0.0136 ± 0.0346` | `+0.0118 ± 0.0077` | `+0.0022 ± 0.0000` | **`+0.0096 ± 0.0077`** | `-0.0091 ± 0.0023` |
| `all` | `q1_combined` | `5` | `-0.0136 ± 0.0346` | `+0.0029 ± 0.0022` | `+0.0004 ± 0.0025` | **`+0.0025 ± 0.0047`** | `+0.0006 ± 0.0000` |
| `all` | `q1_combined` | `10` | `-0.0136 ± 0.0346` | `+0.0061 ± 0.0020` | `-0.0010 ± 0.0016` | **`+0.0070 ± 0.0036`** | `+0.0023 ± 0.0013` |
| `all` | `q1_combined` | `20` | `-0.0136 ± 0.0346` | `+0.0117 ± 0.0032` | `-0.0001 ± 0.0007` | **`+0.0118 ± 0.0025`** | `+0.0018 ± 0.0008` |
| `all` | `p1_pretrain` | `5` | `-0.0136 ± 0.0346` | `-0.0010 ± 0.0013` | `+0.0008 ± 0.0011` | **`-0.0018 ± 0.0024`** | `+0.0050 ± 0.0035` |
| `all` | `p1_pretrain` | `10` | `-0.0136 ± 0.0346` | `+0.0009 ± 0.0008` | `+0.0001 ± 0.0011` | **`+0.0008 ± 0.0019`** | `+0.0038 ± 0.0027` |
| `all` | `p1_pretrain` | `20` | `-0.0136 ± 0.0346` | `+0.0016 ± 0.0028` | `+0.0023 ± 0.0002` | **`-0.0007 ± 0.0030`** | `+0.0006 ± 0.0068` |

##### Directional Steering on `gate_upstream` (`k=10`, `α in {0.5, 1.0, 2.0}`)

| Family | Neuron Set | `α` | `Q1` Root Steer Lift | `Q1` Ctrl Steer Lift | **`Q1` Net Lift** | `P1` Root Steer Lift | **`P1` Net Lift** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `0.5` | `+0.0492 ± 0.0090` | `-0.0023 ± 0.0177` | **`+0.0514 ± 0.0087`** | `+0.0092 ± 0.0018` | **`-0.0002 ± 0.0000`** |
| `taxonomic` | `q1_pure_attr` | `1.0` | `+0.0986 ± 0.0191` | `-0.0037 ± 0.0364` | **`+0.1023 ± 0.0172`** | `+0.0207 ± 0.0022` | **`+0.0005 ± 0.0003`** |
| `taxonomic` | `q1_pure_attr` | `2.0` | `+0.2007 ± 0.0439` | `-0.0043 ± 0.0773` | **`+0.2051 ± 0.0335`** | `+0.0493 ± 0.0016` | **`+0.0046 ± 0.0025`** |
| `taxonomic` | `p1_pretrain` | `0.5` | `+0.1752 ± 0.0010` | `+0.0231 ± 0.0055` | **`+0.1521 ± 0.0046`** | `+0.4056 ± 0.0025` | **`+0.4008 ± 0.0022`** |
| `taxonomic` | `p1_pretrain` | `1.0` | `+0.3320 ± 0.0004` | `+0.0529 ± 0.0107` | **`+0.2791 ± 0.0103`** | `+0.8250 ± 0.0056` | **`+0.8129 ± 0.0045`** |
| `taxonomic` | `p1_pretrain` | `2.0` | `+0.5614 ± 0.0065` | `+0.1275 ± 0.0193` | **`+0.4340 ± 0.0257`** | `+1.6485 ± 0.0135` | **`+1.6186 ± 0.0097`** |
| `spelling` | `q1_pure_attr` | `0.5` | `+0.0826 ± 0.0200` | `-0.0136 ± 0.0095` | **`+0.0962 ± 0.0105`** | `+0.0403 ± 0.0012` | **`+0.0339 ± 0.0002`** |
| `spelling` | `q1_pure_attr` | `1.0` | `+0.1776 ± 0.0344` | `-0.0278 ± 0.0206` | **`+0.2054 ± 0.0139`** | `+0.0693 ± 0.0063` | **`+0.0589 ± 0.0007`** |
| `spelling` | `q1_pure_attr` | `2.0` | `+0.4071 ± 0.0528` | `-0.0510 ± 0.0441` | **`+0.4582 ± 0.0088`** | `+0.0863 ± 0.0231` | **`+0.0761 ± 0.0066`** |
| `spelling` | `p1_pretrain` | `0.5` | `+0.0158 ± 0.0030` | `-0.0046 ± 0.0197` | **`+0.0204 ± 0.0168`** | `+0.4903 ± 0.0060` | **`+0.4539 ± 0.0006`** |
| `spelling` | `p1_pretrain` | `1.0` | `-0.0045 ± 0.0082` | `-0.0256 ± 0.0404` | **`+0.0211 ± 0.0322`** | `+0.9697 ± 0.0082` | **`+0.8936 ± 0.0036`** |
| `spelling` | `p1_pretrain` | `2.0` | `-0.0829 ± 0.0067` | `-0.1008 ± 0.0705` | **`+0.0179 ± 0.0637`** | `+1.7944 ± 0.0060` | **`+1.6353 ± 0.0191`** |
| `context` | `q1_pure_attr` | `0.5` | `+0.0004 ± 0.0006` | `+0.0073 ± 0.0227` | **`-0.0069 ± 0.0221`** | `+0.0010 ± 0.0066` | **`-0.0033 ± 0.0008`** |
| `context` | `q1_pure_attr` | `1.0` | `-0.0006 ± 0.0007` | `+0.0142 ± 0.0452` | **`-0.0148 ± 0.0459`** | `+0.0020 ± 0.0132` | **`-0.0065 ± 0.0021`** |
| `context` | `q1_pure_attr` | `2.0` | `-0.0039 ± 0.0060` | `+0.0273 ± 0.0894` | **`-0.0312 ± 0.0954`** | `+0.0049 ± 0.0260` | **`-0.0099 ± 0.0053`** |
| `context` | `p1_pretrain` | `0.5` | `+0.1616 ± 0.0046` | `-0.0129 ± 0.0163` | **`+0.1746 ± 0.0117`** | `+0.4084 ± 0.0104` | **`+0.3621 ± 0.0115`** |
| `context` | `p1_pretrain` | `1.0` | `+0.2899 ± 0.0103` | `-0.0349 ± 0.0278` | **`+0.3248 ± 0.0175`** | `+0.7856 ± 0.0298` | **`+0.6895 ± 0.0308`** |
| `context` | `p1_pretrain` | `2.0` | `+0.5249 ± 0.0196` | `-0.0502 ± 0.0270` | **`+0.5751 ± 0.0074`** | `+1.4175 ± 0.0820` | **`+1.2326 ± 0.0754`** |
| `all` | `q1_pure_attr` | `0.5` | `+0.0495 ± 0.0025` | `-0.0039 ± 0.0097` | **`+0.0534 ± 0.0123`** | `+0.0178 ± 0.0002` | **`+0.0105 ± 0.0002`** |
| `all` | `q1_pure_attr` | `1.0` | `+0.1029 ± 0.0031` | `-0.0078 ± 0.0194` | **`+0.1107 ± 0.0225`** | `+0.0327 ± 0.0001` | **`+0.0184 ± 0.0003`** |
| `all` | `q1_pure_attr` | `2.0` | `+0.2241 ± 0.0006` | `-0.0129 ± 0.0395` | **`+0.2369 ± 0.0390`** | `+0.0518 ± 0.0012` | **`+0.0252 ± 0.0001`** |
| `all` | `p1_pretrain` | `0.5` | `+0.1191 ± 0.0024` | `+0.0059 ± 0.0127` | **`+0.1132 ± 0.0102`** | `+0.4345 ± 0.0014` | **`+0.4099 ± 0.0033`** |
| `all` | `p1_pretrain` | `1.0` | `+0.2105 ± 0.0052` | `+0.0072 ± 0.0244` | **`+0.2032 ± 0.0192`** | `+0.8645 ± 0.0064` | **`+0.8124 ± 0.0101`** |
| `all` | `p1_pretrain` | `2.0` | `+0.3385 ± 0.0037` | `+0.0119 ± 0.0380` | **`+0.3266 ± 0.0343`** | `+1.6458 ± 0.0222` | **`+1.5384 ± 0.0274`** |

##### Activation Patching (`full_chain → base_step64000`)

| Family | Neuron Set | `k` | `Q1` Gap | `Q1` Root Patch Lift | `Q1` Ctrl Patch Lift | **`Q1` Net Lift** | `P1` Net Lift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `5` | `-0.1260 ± 0.0624` | `+0.1263 ± 0.0083` | `-0.0000 ± 0.0014` | **`+0.1264 ± 0.0097`** | `-0.0050 ± 0.0031` |
| `taxonomic` | `q1_pure_attr` | `10` | `-0.1260 ± 0.0624` | `+0.2225 ± 0.0053` | `+0.0033 ± 0.0008` | **`+0.2192 ± 0.0060`** | `-0.0137 ± 0.0014` |
| `taxonomic` | `q1_pure_attr` | `20` | `-0.1260 ± 0.0624` | `+0.3431 ± 0.0141` | `+0.0012 ± 0.0043` | **`+0.3420 ± 0.0184`** | `-0.0269 ± 0.0038` |
| `taxonomic` | `q1_combined` | `5` | `-0.1260 ± 0.0624` | `+0.0114 ± 0.0046` | `-0.0006 ± 0.0007` | **`+0.0120 ± 0.0053`** | `-0.0010 ± 0.0012` |
| `taxonomic` | `q1_combined` | `10` | `-0.1260 ± 0.0624` | `+0.0193 ± 0.0049` | `-0.0011 ± 0.0004` | **`+0.0204 ± 0.0053`** | `+0.0007 ± 0.0011` |
| `taxonomic` | `q1_combined` | `20` | `-0.1260 ± 0.0624` | `+0.0290 ± 0.0111` | `-0.0020 ± 0.0013` | **`+0.0310 ± 0.0099`** | `-0.0039 ± 0.0009` |
| `taxonomic` | `p1_pretrain` | `5` | `-0.1260 ± 0.0624` | `+0.0001 ± 0.0017` | `+0.0020 ± 0.0006` | **`-0.0019 ± 0.0011`** | `+0.0131 ± 0.0014` |
| `taxonomic` | `p1_pretrain` | `10` | `-0.1260 ± 0.0624` | `-0.0015 ± 0.0015` | `+0.0009 ± 0.0002` | **`-0.0024 ± 0.0017`** | `+0.0137 ± 0.0009` |
| `taxonomic` | `p1_pretrain` | `20` | `-0.1260 ± 0.0624` | `-0.0018 ± 0.0030` | `+0.0076 ± 0.0004` | **`-0.0093 ± 0.0026`** | `+0.0221 ± 0.0040` |
| `spelling` | `q1_pure_attr` | `5` | `+0.7240 ± 0.0630` | `+0.1275 ± 0.0179` | `-0.0046 ± 0.0017` | **`+0.1321 ± 0.0196`** | `-0.0272 ± 0.0053` |
| `spelling` | `q1_pure_attr` | `10` | `+0.7240 ± 0.0630` | `+0.1984 ± 0.0145` | `-0.0054 ± 0.0033` | **`+0.2037 ± 0.0178`** | `-0.0352 ± 0.0049` |
| `spelling` | `q1_pure_attr` | `20` | `+0.7240 ± 0.0630` | `+0.3612 ± 0.0012` | `-0.0094 ± 0.0050` | **`+0.3706 ± 0.0038`** | `-0.0236 ± 0.0079` |
| `spelling` | `q1_combined` | `5` | `+0.7240 ± 0.0630` | `+0.0111 ± 0.0029` | `+0.0006 ± 0.0019` | **`+0.0106 ± 0.0049`** | `+0.0015 ± 0.0022` |
| `spelling` | `q1_combined` | `10` | `+0.7240 ± 0.0630` | `+0.0265 ± 0.0064` | `-0.0025 ± 0.0015` | **`+0.0290 ± 0.0079`** | `+0.0033 ± 0.0022` |
| `spelling` | `q1_combined` | `20` | `+0.7240 ± 0.0630` | `+0.0430 ± 0.0031` | `-0.0022 ± 0.0003` | **`+0.0452 ± 0.0034`** | `+0.0035 ± 0.0002` |
| `spelling` | `p1_pretrain` | `5` | `+0.7240 ± 0.0630` | `-0.0039 ± 0.0012` | `+0.0013 ± 0.0014` | **`-0.0052 ± 0.0026`** | `+0.0175 ± 0.0076` |
| `spelling` | `p1_pretrain` | `10` | `+0.7240 ± 0.0630` | `-0.0046 ± 0.0016` | `+0.0019 ± 0.0001` | **`-0.0066 ± 0.0015`** | `+0.0217 ± 0.0077` |
| `spelling` | `p1_pretrain` | `20` | `+0.7240 ± 0.0630` | `-0.0007 ± 0.0029` | `+0.0062 ± 0.0006` | **`-0.0069 ± 0.0035`** | `+0.0165 ± 0.0091` |
| `context` | `q1_pure_attr` | `5` | `-0.4865 ± 0.0363` | `+0.0943 ± 0.0119` | `+0.0006 ± 0.0041` | **`+0.0938 ± 0.0078`** | `-0.0252 ± 0.0081` |
| `context` | `q1_pure_attr` | `10` | `-0.4865 ± 0.0363` | `+0.1615 ± 0.0107` | `-0.0059 ± 0.0029` | **`+0.1673 ± 0.0136`** | `-0.0198 ± 0.0145` |
| `context` | `q1_pure_attr` | `20` | `-0.4865 ± 0.0363` | `+0.3062 ± 0.0276` | `-0.0052 ± 0.0058` | **`+0.3115 ± 0.0219`** | `-0.0061 ± 0.0131` |
| `context` | `q1_combined` | `5` | `-0.4865 ± 0.0363` | `+0.0111 ± 0.0021` | `-0.0019 ± 0.0045` | **`+0.0131 ± 0.0024`** | `+0.0006 ± 0.0012` |
| `context` | `q1_combined` | `10` | `-0.4865 ± 0.0363` | `+0.0149 ± 0.0009` | `-0.0041 ± 0.0070` | **`+0.0190 ± 0.0078`** | `+0.0009 ± 0.0013` |
| `context` | `q1_combined` | `20` | `-0.4865 ± 0.0363` | `+0.0264 ± 0.0023` | `-0.0056 ± 0.0085` | **`+0.0320 ± 0.0062`** | `-0.0019 ± 0.0016` |
| `context` | `p1_pretrain` | `5` | `-0.4865 ± 0.0363` | `-0.0109 ± 0.0011` | `+0.0025 ± 0.0016` | **`-0.0135 ± 0.0027`** | `+0.0047 ± 0.0060` |
| `context` | `p1_pretrain` | `10` | `-0.4865 ± 0.0363` | `-0.0017 ± 0.0012` | `+0.0015 ± 0.0018` | **`-0.0032 ± 0.0030`** | `+0.0048 ± 0.0074` |
| `context` | `p1_pretrain` | `20` | `-0.4865 ± 0.0363` | `-0.0046 ± 0.0028` | `+0.0018 ± 0.0024` | **`-0.0064 ± 0.0052`** | `+0.0002 ± 0.0049` |
| `all` | `q1_pure_attr` | `5` | `+0.0772 ± 0.0407` | `+0.1196 ± 0.0123` | `-0.0014 ± 0.0003` | **`+0.1210 ± 0.0126`** | `-0.0169 ± 0.0049` |
| `all` | `q1_pure_attr` | `10` | `+0.0772 ± 0.0407` | `+0.2009 ± 0.0001` | `-0.0016 ± 0.0001` | **`+0.2025 ± 0.0002`** | `-0.0222 ± 0.0055` |
| `all` | `q1_pure_attr` | `20` | `+0.0772 ± 0.0407` | `+0.3410 ± 0.0128` | `-0.0038 ± 0.0010` | **`+0.3447 ± 0.0118`** | `-0.0212 ± 0.0072` |
| `all` | `q1_combined` | `5` | `+0.0772 ± 0.0407` | `+0.0113 ± 0.0035` | `-0.0005 ± 0.0001` | **`+0.0118 ± 0.0034`** | `+0.0002 ± 0.0001` |
| `all` | `q1_combined` | `10` | `+0.0772 ± 0.0407` | `+0.0207 ± 0.0041` | `-0.0022 ± 0.0009` | **`+0.0230 ± 0.0032`** | `+0.0016 ± 0.0015` |
| `all` | `q1_combined` | `20` | `+0.0772 ± 0.0407` | `+0.0331 ± 0.0065` | `-0.0029 ± 0.0023` | **`+0.0360 ± 0.0041`** | `-0.0010 ± 0.0001` |
| `all` | `p1_pretrain` | `5` | `+0.0772 ± 0.0407` | `-0.0037 ± 0.0014` | `+0.0019 ± 0.0006` | **`-0.0056 ± 0.0020`** | `+0.0127 ± 0.0018` |
| `all` | `p1_pretrain` | `10` | `+0.0772 ± 0.0407` | `-0.0026 ± 0.0015` | `+0.0014 ± 0.0004` | **`-0.0040 ± 0.0019`** | `+0.0144 ± 0.0013` |
| `all` | `p1_pretrain` | `20` | `+0.0772 ± 0.0407` | `-0.0020 ± 0.0029` | `+0.0058 ± 0.0006` | **`-0.0079 ± 0.0035`** | `+0.0154 ± 0.0037` |

##### Directional Steering on `base_step64000` (`k=10`, `α in {0.5, 1.0, 2.0}`)

| Family | Neuron Set | `α` | `Q1` Root Steer Lift | `Q1` Ctrl Steer Lift | **`Q1` Net Lift** | `P1` Root Steer Lift | **`P1` Net Lift** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `0.5` | `+0.0350 ± 0.0093` | `-0.0008 ± 0.0087` | **`+0.0358 ± 0.0006`** | `+0.0073 ± 0.0010` | **`+0.0009 ± 0.0049`** |
| `taxonomic` | `q1_pure_attr` | `1.0` | `+0.0702 ± 0.0189` | `-0.0011 ± 0.0175` | **`+0.0713 ± 0.0014`** | `+0.0157 ± 0.0016` | **`+0.0023 ± 0.0098`** |
| `taxonomic` | `q1_pure_attr` | `2.0` | `+0.1404 ± 0.0386` | `-0.0013 ± 0.0370` | **`+0.1416 ± 0.0016`** | `+0.0349 ± 0.0014` | **`+0.0060 ± 0.0206`** |
| `taxonomic` | `p1_pretrain` | `0.5` | `+0.0951 ± 0.0008` | `+0.0147 ± 0.0013` | **`+0.0804 ± 0.0021`** | `+0.3580 ± 0.0005` | **`+0.3575 ± 0.0002`** |
| `taxonomic` | `p1_pretrain` | `1.0` | `+0.1758 ± 0.0015` | `+0.0287 ± 0.0026` | **`+0.1471 ± 0.0041`** | `+0.7218 ± 0.0004` | **`+0.7219 ± 0.0015`** |
| `taxonomic` | `p1_pretrain` | `2.0` | `+0.2733 ± 0.0022` | `+0.0518 ± 0.0044` | **`+0.2216 ± 0.0066`** | `+1.4495 ± 0.0033` | **`+1.4524 ± 0.0056`** |
| `spelling` | `q1_pure_attr` | `0.5` | `+0.0445 ± 0.0135` | `-0.0026 ± 0.0061` | **`+0.0472 ± 0.0074`** | `+0.0321 ± 0.0005` | **`+0.0319 ± 0.0033`** |
| `spelling` | `q1_pure_attr` | `1.0` | `+0.0959 ± 0.0236` | `-0.0054 ± 0.0138` | **`+0.1013 ± 0.0098`** | `+0.0527 ± 0.0025` | **`+0.0543 ± 0.0091`** |
| `spelling` | `q1_pure_attr` | `2.0` | `+0.2233 ± 0.0381` | `-0.0084 ± 0.0323` | **`+0.2316 ± 0.0058`** | `+0.0660 ± 0.0144` | **`+0.0770 ± 0.0238`** |
| `spelling` | `p1_pretrain` | `0.5` | `-0.1043 ± 0.0003` | `-0.0063 ± 0.0053` | **`-0.0980 ± 0.0056`** | `+0.4503 ± 0.0096` | **`+0.4254 ± 0.0082`** |
| `spelling` | `p1_pretrain` | `1.0` | `-0.2283 ± 0.0034` | `-0.0184 ± 0.0115` | **`-0.2099 ± 0.0081`** | `+0.8692 ± 0.0145` | **`+0.8212 ± 0.0119`** |
| `spelling` | `p1_pretrain` | `2.0` | `-0.4936 ± 0.0173` | `-0.0617 ± 0.0270` | **`-0.4319 ± 0.0097`** | `+1.5854 ± 0.0176` | **`+1.5013 ± 0.0126`** |
| `context` | `q1_pure_attr` | `0.5` | `+0.0026 ± 0.0045` | `+0.0074 ± 0.0149` | **`-0.0048 ± 0.0194`** | `-0.0027 ± 0.0048` | **`-0.0053 ± 0.0021`** |
| `context` | `q1_pure_attr` | `1.0` | `+0.0057 ± 0.0095` | `+0.0148 ± 0.0292` | **`-0.0091 ± 0.0387`** | `-0.0060 ± 0.0098` | **`-0.0107 ± 0.0046`** |
| `context` | `q1_pure_attr` | `2.0` | `+0.0134 ± 0.0208` | `+0.0283 ± 0.0558` | **`-0.0149 ± 0.0765`** | `-0.0125 ± 0.0194` | **`-0.0198 ± 0.0094`** |
| `context` | `p1_pretrain` | `0.5` | `+0.0230 ± 0.0060` | `+0.0089 ± 0.0031` | **`+0.0141 ± 0.0091`** | `+0.3367 ± 0.0046` | **`+0.3095 ± 0.0051`** |
| `context` | `p1_pretrain` | `1.0` | `+0.0173 ± 0.0140` | `+0.0225 ± 0.0057` | **`-0.0052 ± 0.0198`** | `+0.6508 ± 0.0125` | **`+0.5965 ± 0.0136`** |
| `context` | `p1_pretrain` | `2.0` | `-0.0128 ± 0.0278` | `+0.0629 ± 0.0119` | **`-0.0757 ± 0.0397`** | `+1.2113 ± 0.0332` | **`+1.1119 ± 0.0350`** |
| `all` | `q1_pure_attr` | `0.5` | `+0.0310 ± 0.0014` | `+0.0004 ± 0.0051` | **`+0.0306 ± 0.0065`** | `+0.0133 ± 0.0008` | **`+0.0098 ± 0.0016`** |
| `all` | `q1_pure_attr` | `1.0` | `+0.0644 ± 0.0016` | `+0.0010 ± 0.0097` | **`+0.0634 ± 0.0113`** | `+0.0232 ± 0.0006` | **`+0.0168 ± 0.0023`** |
| `all` | `q1_pure_attr` | `2.0` | `+0.1398 ± 0.0002` | `+0.0029 ± 0.0181` | **`+0.1368 ± 0.0182`** | `+0.0347 ± 0.0011` | **`+0.0240 ± 0.0033`** |
| `all` | `p1_pretrain` | `0.5` | `+0.0126 ± 0.0016` | `+0.0064 ± 0.0005` | **`+0.0062 ± 0.0011`** | `+0.3840 ± 0.0024` | **`+0.3695 ± 0.0015`** |
| `all` | `p1_pretrain` | `1.0` | `+0.0059 ± 0.0049` | `+0.0116 ± 0.0014` | **`-0.0057 ± 0.0035`** | `+0.7552 ± 0.0019` | **`+0.7271 ± 0.0003`** |
| `all` | `p1_pretrain` | `2.0` | `-0.0459 ± 0.0129` | `+0.0164 ± 0.0044` | **`-0.0623 ± 0.0085`** | `+1.4419 ± 0.0030` | **`+1.3930 ± 0.0061`** |

#### Module 7C — Full 18-Chain 5-Way `S1` Component Weight Swaps (`k=5`, 2-Seed Mean)

| Family | Hop | Base AUROC | `Δembed_only` | `Δmlp_only` | `Δupstream_only` | `Δfull_trained` | `Δmlp - Δupstream` | Synergy (`full - mlp - up`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `w1` | `0.567 ± 0.000` | `-0.001 ± 0.003` | `+0.110 ± 0.002` | `+0.028 ± 0.002` | `+0.138 ± 0.001` | **`+0.081 ± 0.005`** | `-0.000 ± 0.001` |
| `taxonomic` | `wk` | `0.512 ± 0.000` | `+0.025 ± 0.001` | `-0.003 ± 0.016` | `+0.045 ± 0.003` | `+0.053 ± 0.016` | **`-0.048 ± 0.018`** | `+0.012 ± 0.003` |
| `taxonomic` | `endpoint` | `0.481 ± 0.000` | `+0.059 ± 0.001` | `+0.053 ± 0.007` | `+0.078 ± 0.008` | `+0.122 ± 0.001` | **`-0.025 ± 0.014`** | `-0.009 ± 0.002` |
| `spelling` | `w1` | `0.611 ± 0.000` | `+0.008 ± 0.002` | `-0.006 ± 0.008` | `+0.011 ± 0.011` | `-0.005 ± 0.021` | **`-0.017 ± 0.002`** | `-0.010 ± 0.002` |
| `spelling` | `wk` | `0.480 ± 0.000` | `-0.016 ± 0.008` | `-0.060 ± 0.000` | `-0.047 ± 0.009` | `-0.091 ± 0.001` | **`-0.013 ± 0.009`** | `+0.016 ± 0.007` |
| `spelling` | `endpoint` | `0.472 ± 0.000` | `-0.022 ± 0.004` | `-0.036 ± 0.010` | `-0.014 ± 0.005` | `-0.039 ± 0.019` | **`-0.021 ± 0.005`** | `+0.012 ± 0.004` |
| `context` | `w1` | `0.432 ± 0.000` | `-0.027 ± 0.001` | `-0.063 ± 0.009` | `-0.087 ± 0.015` | `-0.026 ± 0.052` | **`+0.024 ± 0.007`** | `+0.125 ± 0.028` |
| `context` | `wk` | `0.794 ± 0.000` | `-0.046 ± 0.006` | `-0.034 ± 0.001` | `-0.115 ± 0.005` | `-0.149 ± 0.003` | **`+0.081 ± 0.007`** | `+0.001 ± 0.001` |
| `context` | `endpoint` | `0.740 ± 0.000` | `-0.039 ± 0.006` | `-0.001 ± 0.017` | `-0.023 ± 0.011` | `-0.067 ± 0.006` | **`+0.022 ± 0.028`** | `-0.043 ± 0.011` |
| `all` | `w1` | `0.552 ± 0.000` | `-0.004 ± 0.001` | `+0.033 ± 0.006` | `-0.003 ± 0.006` | `+0.054 ± 0.019` | **`+0.036 ± 0.000`** | `+0.024 ± 0.007` |
| `all` | `wk` | `0.564 ± 0.000` | `-0.004 ± 0.001` | `-0.029 ± 0.007` | `-0.021 ± 0.003` | `-0.040 ± 0.008` | **`-0.008 ± 0.010`** | `+0.011 ± 0.004` |
| `all` | `endpoint` | `0.535 ± 0.000` | `+0.010 ± 0.003` | `+0.011 ± 0.004` | `+0.025 ± 0.003` | `+0.026 ± 0.004` | **`-0.014 ± 0.002`** | `-0.010 ± 0.002` |

---

## 10. Stage 4 — Unified Zero-Collision 4-Condition Tables, Upstream Bottleneck Split (`4B`), and `SmolLM2-1.7B` Scaling (`4C`)

### 10.1 Stage 4A — Unified Zero-Collision 4-Condition Tables (`Pythia-160M V3.1` & `SmolLM2-360M V4.1`, `separate`, 2-Seed Mean)

#### Pythia-160M GELU (`V3.1`, 5% mix, 2,000 steps, seeds `42, 137`)

| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) | `Q1_sib` (end) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `full_chain` | `+0.139 ± 0.001` | `+0.051 ± 0.016` | `+0.122 ± 0.001` | `+0.026 ± 0.012` | `+0.138 ± 0.004` | `-0.135 ± 0.062` | `-0.164 ± 0.022` |
| `taxonomic` (`8`) | `masked` | `+0.151 ± 0.006` | `+0.015 ± 0.016` | `+0.021 ± 0.033` | `+0.024 ± 0.010` | `+0.078 ± 0.008` | `-0.071 ± 0.026` | `-0.121 ± 0.009` |
| `taxonomic` (`8`) | `close_swap` | `+0.143 ± 0.008` | `+0.031 ± 0.002` | `+0.021 ± 0.001` | `-0.010 ± 0.013` | `+0.035 ± 0.004` | `-0.092 ± 0.004` | `-0.250 ± 0.037` |
| `taxonomic` (`8`) | `unrelated_filler` | `+0.132 ± 0.011` | `+0.010 ± 0.001` | `+0.048 ± 0.002` | `+0.019 ± 0.011` | `+0.083 ± 0.003` | `-0.004 ± 0.026` | `-0.184 ± 0.062` |
| `spelling` (`6`) | `full_chain` | `-0.006 ± 0.021` | `-0.092 ± 0.001` | `-0.038 ± 0.019` | `-0.036 ± 0.005` | `+0.263 ± 0.057` | `+0.629 ± 0.063` | `+0.217 ± 0.041` |
| `spelling` (`6`) | `masked` | `-0.030 ± 0.005` | `-0.094 ± 0.004` | `-0.014 ± 0.007` | `-0.013 ± 0.005` | `+0.238 ± 0.014` | `+0.621 ± 0.007` | `+0.351 ± 0.027` |
| `spelling` (`6`) | `close_swap` | `-0.006 ± 0.004` | `-0.047 ± 0.001` | `-0.035 ± 0.007` | `-0.035 ± 0.020` | `+0.240 ± 0.040` | `+0.610 ± 0.069` | `+0.336 ± 0.043` |
| `spelling` (`6`) | `unrelated_filler` | `-0.113 ± 0.020` | `-0.090 ± 0.005` | `-0.063 ± 0.038` | `-0.060 ± 0.008` | `+0.332 ± 0.030` | `+0.509 ± 0.055` | `+0.293 ± 0.010` |
| `context` (`4`) | `full_chain` | `-0.024 ± 0.052` | `-0.150 ± 0.003` | `-0.068 ± 0.006` | `-0.111 ± 0.002` | `+0.320 ± 0.014` | `-0.146 ± 0.036` | `-0.407 ± 0.101` |
| `context` (`4`) | `masked` | `+0.167 ± 0.010` | `-0.120 ± 0.016` | `+0.036 ± 0.013` | `-0.120 ± 0.006` | `+0.350 ± 0.041` | `-0.174 ± 0.111` | `-0.426 ± 0.102` |
| `context` (`4`) | `close_swap` | `+0.084 ± 0.040` | `-0.077 ± 0.018` | `+0.023 ± 0.024` | `-0.173 ± 0.046` | `+0.423 ± 0.001` | `-0.074 ± 0.038` | `-0.361 ± 0.089` |
| `context` (`4`) | `unrelated_filler` | `+0.130 ± 0.026` | `-0.062 ± 0.025` | `-0.018 ± 0.006` | `-0.123 ± 0.017` | `+0.294 ± 0.078` | `-0.063 ± 0.160` | `-0.488 ± 0.040` |

#### SmolLM2-360M SwiGLU (`V4.1`, 6% mix, 2,500 steps, seeds `42, 137`)

| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) | `Q1_sib` (end) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `full_chain` | `+0.415 ± 0.003` | `-0.010 ± 0.004` | `-0.001 ± 0.003` | `+0.057 ± 0.002` | `+0.163 ± 0.015` | `+0.144 ± 0.011` | `-0.302 ± 0.006` |
| `taxonomic` (`8`) | `masked` | `+0.381 ± 0.004` | `-0.006 ± 0.001` | `-0.051 ± 0.007` | `+0.038 ± 0.002` | `+0.071 ± 0.010` | `+0.077 ± 0.009` | `-0.119 ± 0.007` |
| `taxonomic` (`8`) | `close_swap` | `+0.411 ± 0.000` | `+0.007 ± 0.000` | `-0.016 ± 0.001` | `+0.026 ± 0.004` | `+0.163 ± 0.004` | `+0.217 ± 0.009` | `-0.192 ± 0.026` |
| `taxonomic` (`8`) | `unrelated_filler` | `+0.397 ± 0.001` | `-0.007 ± 0.000` | `-0.033 ± 0.000` | `+0.042 ± 0.002` | `+0.093 ± 0.001` | `-0.110 ± 0.001` | `-0.275 ± 0.028` |
| `spelling` (`6`) | `full_chain` | `-0.051 ± 0.003` | `+0.016 ± 0.002` | `-0.045 ± 0.002` | `-0.046 ± 0.004` | `+0.519 ± 0.001` | `+0.075 ± 0.004` | `-0.435 ± 0.015` |
| `spelling` (`6`) | `masked` | `-0.103 ± 0.004` | `-0.027 ± 0.002` | `-0.051 ± 0.001` | `-0.024 ± 0.008` | `+0.706 ± 0.007` | `-0.132 ± 0.009` | `-0.726 ± 0.013` |
| `spelling` (`6`) | `close_swap` | `-0.122 ± 0.004` | `-0.044 ± 0.005` | `-0.035 ± 0.001` | `-0.038 ± 0.000` | `+0.458 ± 0.005` | `+0.013 ± 0.009` | `-0.535 ± 0.021` |
| `spelling` (`6`) | `unrelated_filler` | `-0.095 ± 0.005` | `-0.015 ± 0.001` | `-0.070 ± 0.004` | `-0.046 ± 0.002` | `+0.655 ± 0.006` | `+0.005 ± 0.005` | `-0.602 ± 0.009` |
| `context` (`4`) | `full_chain` | `-0.004 ± 0.004` | `-0.013 ± 0.005` | `+0.069 ± 0.003` | `+0.053 ± 0.001` | `+0.520 ± 0.007` | `+0.178 ± 0.001` | `+0.070 ± 0.001` |
| `context` (`4`) | `masked` | `-0.011 ± 0.003` | `-0.020 ± 0.000` | `+0.044 ± 0.006` | `+0.071 ± 0.003` | `+0.599 ± 0.001` | `+0.494 ± 0.001` | `+0.438 ± 0.003` |
| `context` (`4`) | `close_swap` | `+0.019 ± 0.003` | `-0.001 ± 0.003` | `+0.015 ± 0.002` | `+0.109 ± 0.002` | `+0.592 ± 0.005` | `-0.020 ± 0.021` | `+0.111 ± 0.025` |
| `context` (`4`) | `unrelated_filler` | `-0.025 ± 0.003` | `-0.015 ± 0.002` | `+0.015 ± 0.002` | `+0.029 ± 0.001` | `+0.520 ± 0.014` | `+0.314 ± 0.014` | `+0.225 ± 0.027` |

#### Pythia-160M V3.1 Level 7 (`full_chain -> masked`, Modules 7A & 7B, `k=10`, 2-Seed Mean)

| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) | 7B Patch `Q1` Net | 7B Steer `α=1` `Q1` Net | 7B Steer `α=1` `P1` Net |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `-0.0269 ± 0.0559` | `-0.0626 ± 0.0500` | `+0.0020 ± 0.0094` | `+0.0085 ± 0.0013` | `-0.0475 ± 0.0296` | **`+0.0979 ± 0.0255`** | **`-0.0013 ± 0.0060`** |
| `taxonomic` | `p1_pretrain` | `+0.0110 ± 0.0034` | `+0.0037 ± 0.0022` | `-0.0148 ± 0.0075` | `-0.0245 ± 0.0099` | `-0.0057 ± 0.0004` | **`+0.2227 ± 0.0222`** | **`+0.8570 ± 0.0194`** |
| `spelling` | `q1_pure_attr` | `+0.0224 ± 0.0514` | `-0.0301 ± 0.0435` | `-0.0043 ± 0.0071` | `+0.0285 ± 0.0064` | `-0.0456 ± 0.0368` | **`+0.1931 ± 0.0224`** | **`+0.0376 ± 0.0065`** |
| `spelling` | `p1_pretrain` | `+0.0110 ± 0.0077` | `+0.0129 ± 0.0001` | `-0.0108 ± 0.0094` | `-0.0069 ± 0.0087` | `-0.0037 ± 0.0036` | **`-0.0963 ± 0.0032`** | **`+0.9367 ± 0.0035`** |
| `context` | `q1_pure_attr` | `-0.0920 ± 0.0459` | `-0.0322 ± 0.0078` | `-0.0249 ± 0.0145` | `-0.0226 ± 0.0075` | `-0.0328 ± 0.0181` | **`+0.0006 ± 0.0308`** | **`+0.0045 ± 0.0044`** |
| `context` | `p1_pretrain` | `-0.0164 ± 0.0040` | `-0.0131 ± 0.0043` | `-0.0008 ± 0.0040` | `-0.0164 ± 0.0061` | `+0.0061 ± 0.0004` | **`+0.3539 ± 0.0057`** | **`+0.7106 ± 0.0324`** |
| `all` | `q1_pure_attr` | `-0.0249 ± 0.0318` | `-0.0450 ± 0.0385` | `-0.0061 ± 0.0014` | `+0.0083 ± 0.0010` | `-0.0436 ± 0.0294` | **`+0.1080 ± 0.0257`** | **`+0.0130 ± 0.0005`** |
| `all` | `p1_pretrain` | `+0.0049 ± 0.0050` | `+0.0031 ± 0.0019` | `-0.0104 ± 0.0074` | `-0.0168 ± 0.0086` | `-0.0024 ± 0.0015` | **`+0.1455 ± 0.0076`** | **`+0.8510 ± 0.0146`** |

### 10.2 Stage 4B — RQ3 Upstream Bottleneck Split (`gate_embed_only` vs. `gate_attn_only`, `separate` `full_chain`)

#### Pythia-160M V3.1 (2-seed mean: `42, 137`)

| Family (`n`) | Gating Mode | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `unblocked` | `+0.139 ± 0.001` | `+0.051 ± 0.016` | `+0.122 ± 0.001` | `+0.138 ± 0.004` | `-0.135 ± 0.062` |
| `taxonomic` (`8`) | `gate_ctrl_neurons` | `+0.127 ± 0.002` | `+0.049 ± 0.002` | `+0.120 ± 0.011` | `+0.115 ± 0.032` | `-0.070 ± 0.029` |
| `taxonomic` (`8`) | `gate_root_neurons` | `+0.121 ± 0.013` | `+0.048 ± 0.013` | `+0.118 ± 0.005` | `+0.105 ± 0.034` | `-0.088 ± 0.033` |
| `taxonomic` (`8`) | `gate_embed_only` | `+0.122 ± 0.030` | `+0.036 ± 0.013` | `+0.078 ± 0.003` | `+0.058 ± 0.057` | `-0.170 ± 0.039` |
| `taxonomic` (`8`) | `gate_attn_only` | `+0.138 ± 0.016` | `+0.046 ± 0.012` | `+0.114 ± 0.012` | `+0.168 ± 0.003` | `-0.037 ± 0.026` |
| `taxonomic` (`8`) | `gate_upstream` | `+0.137 ± 0.014` | `-0.012 ± 0.003` | `+0.056 ± 0.007` | `+0.094 ± 0.005` | `-0.040 ± 0.015` |
| `spelling` (`6`) | `unblocked` | `-0.006 ± 0.021` | `-0.092 ± 0.001` | `-0.038 ± 0.019` | `+0.263 ± 0.057` | `+0.629 ± 0.063` |
| `spelling` (`6`) | `gate_ctrl_neurons` | `-0.033 ± 0.037` | `-0.087 ± 0.003` | `-0.009 ± 0.026` | `+0.272 ± 0.015` | `+0.690 ± 0.154` |
| `spelling` (`6`) | `gate_root_neurons` | `-0.011 ± 0.000` | `-0.065 ± 0.007` | `-0.002 ± 0.025` | `+0.124 ± 0.089` | `+0.765 ± 0.029` |
| `spelling` (`6`) | `gate_embed_only` | `+0.036 ± 0.012` | `-0.052 ± 0.010` | `+0.006 ± 0.026` | `+0.223 ± 0.029` | `+0.552 ± 0.110` |
| `spelling` (`6`) | `gate_attn_only` | `+0.001 ± 0.016` | `-0.033 ± 0.000` | `-0.027 ± 0.007` | `+0.085 ± 0.012` | `+0.420 ± 0.111` |
| `spelling` (`6`) | `gate_upstream` | `+0.041 ± 0.002` | `-0.045 ± 0.006` | `+0.003 ± 0.001` | `+0.116 ± 0.019` | `+0.324 ± 0.039` |
| `context` (`4`) | `unblocked` | `-0.024 ± 0.052` | `-0.150 ± 0.003` | `-0.068 ± 0.006` | `+0.320 ± 0.014` | `-0.146 ± 0.036` |
| `context` (`4`) | `gate_ctrl_neurons` | `+0.064 ± 0.112` | `-0.136 ± 0.069` | `-0.122 ± 0.095` | `+0.306 ± 0.021` | `-0.085 ± 0.106` |
| `context` (`4`) | `gate_root_neurons` | `+0.071 ± 0.026` | `-0.157 ± 0.001` | `-0.020 ± 0.028` | `+0.212 ± 0.037` | `-0.223 ± 0.032` |
| `context` (`4`) | `gate_embed_only` | `+0.075 ± 0.046` | `-0.124 ± 0.034` | `-0.032 ± 0.003` | `+0.341 ± 0.015` | `-0.023 ± 0.048` |
| `context` (`4`) | `gate_attn_only` | `+0.116 ± 0.011` | `-0.116 ± 0.035` | `-0.034 ± 0.008` | `+0.475 ± 0.005` | `+0.072 ± 0.084` |
| `context` (`4`) | `gate_upstream` | `+0.092 ± 0.060` | `-0.105 ± 0.010` | `+0.057 ± 0.030` | `+0.554 ± 0.042` | `+0.183 ± 0.000` |

#### SmolLM2-360M V4.1 (seed `42`)

| Family (`n`) | Gating Mode | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `unblocked` | `+0.418` | `-0.014` | `-0.005` | `+0.148` | `+0.136` |
| `taxonomic` (`8`) | `gate_ctrl_neurons` | `+0.418` | `-0.014` | `-0.003` | `+0.146` | `+0.137` |
| `taxonomic` (`8`) | `gate_root_neurons` | `+0.407` | `-0.013` | `-0.005` | `+0.141` | `+0.145` |
| `taxonomic` (`8`) | `gate_embed_only` | `+0.428` | `-0.023` | `+0.000` | `+0.178` | `+0.229` |
| `taxonomic` (`8`) | `gate_attn_only` | `+0.441` | `+0.008` | `+0.030` | `+0.111` | `-0.133` |
| `taxonomic` (`8`) | `gate_upstream` | `+0.445` | `-0.011` | `+0.035` | `+0.159` | `-0.043` |
| `spelling` (`6`) | `unblocked` | `-0.054` | `+0.016` | `-0.046` | `+0.523` | `+0.081` |
| `spelling` (`6`) | `gate_ctrl_neurons` | `-0.055` | `+0.017` | `-0.048` | `+0.523` | `+0.082` |
| `spelling` (`6`) | `gate_root_neurons` | `-0.060` | `+0.013` | `-0.044` | `+0.514` | `+0.080` |
| `spelling` (`6`) | `gate_embed_only` | `-0.066` | `+0.013` | `-0.049` | `+0.586` | `+0.149` |
| `spelling` (`6`) | `gate_attn_only` | `-0.056` | `+0.008` | `-0.040` | `+0.480` | `-0.038` |
| `spelling` (`6`) | `gate_upstream` | `-0.068` | `+0.004` | `-0.049` | `+0.541` | `-0.011` |
| `context` (`4`) | `unblocked` | `-0.008` | `-0.010` | `+0.067` | `+0.527` | `+0.185` |
| `context` (`4`) | `gate_ctrl_neurons` | `-0.008` | `-0.009` | `+0.068` | `+0.528` | `+0.177` |
| `context` (`4`) | `gate_root_neurons` | `-0.013` | `-0.018` | `+0.060` | `+0.525` | `+0.170` |
| `context` (`4`) | `gate_embed_only` | `-0.015` | `+0.009` | `+0.075` | `+0.482` | `+0.207` |
| `context` (`4`) | `gate_attn_only` | `-0.010` | `-0.009` | `+0.070` | `+0.530` | `+0.270` |
| `context` (`4`) | `gate_upstream` | `-0.015` | `+0.007` | `+0.076` | `+0.516` | `+0.205` |

### 10.3 Stage 4C — `SmolLM2-1.7B` (`step-2500000`) Scaling Replication (`V4.1` Disjoint, Seed 42, 2,000 Steps)

| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) | `Q1_sib` (end) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `full_chain` | `+0.318` | `-0.046` | `-0.012` | `+0.016` | `+0.205` | `+0.238` | `-0.476` |
| `taxonomic` (`8`) | `masked` | `+0.256` | `+0.027` | `-0.037` | `+0.012` | `+0.151` | `+0.005` | `-0.453` |
| `taxonomic` (`8`) | `close_swap` | `+0.294` | `+0.024` | `+0.007` | `+0.122` | `+0.059` | `+0.039` | `-0.346` |
| `taxonomic` (`8`) | `unrelated_filler` | `+0.184` | `+0.015` | `-0.056` | `-0.013` | `+0.013` | `+0.168` | `-0.366` |
| `spelling` (`6`) | `full_chain` | `-0.051` | `-0.089` | `+0.006` | `-0.041` | `+0.334` | `+0.195` | `+0.089` |
| `spelling` (`6`) | `masked` | `+0.004` | `-0.130` | `-0.006` | `-0.042` | `+0.243` | `-0.065` | `+0.042` |
| `spelling` (`6`) | `close_swap` | `-0.103` | `-0.129` | `-0.009` | `-0.067` | `+0.318` | `+0.139` | `-0.137` |
| `spelling` (`6`) | `unrelated_filler` | `-0.054` | `-0.143` | `-0.020` | `-0.081` | `+0.374` | `+0.055` | `-0.035` |
| `context` (`4`) | `full_chain` | `+0.081` | `-0.043` | `+0.066` | `-0.064` | `-0.108` | `+0.649` | `-0.833` |
| `context` (`4`) | `masked` | `+0.103` | `-0.009` | `+0.047` | `-0.051` | `-0.003` | `+0.657` | `-0.612` |
| `context` (`4`) | `close_swap` | `+0.075` | `-0.000` | `+0.033` | `-0.002` | `-0.221` | `+0.785` | `-0.825` |
| `context` (`4`) | `unrelated_filler` | `+0.099` | `-0.017` | `+0.080` | `-0.057` | `-0.023` | `+0.538` | `-0.640` |

#### `SmolLM2-1.7B` Level 7 Module 7A (`FC - MK`, `k=10`) & Module 7C (5-Way `S1` Swaps, `k=5`)

| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `-0.2643` | `-0.2959` | `+0.0182` | `-0.0011` |
| `taxonomic` | `p1_pretrain` | `-0.0033` | `-0.0145` | `-0.0019` | `+0.0009` |
| `spelling` | `q1_pure_attr` | `-0.2171` | `-0.1870` | `+0.0820` | `+0.0163` |
| `spelling` | `p1_pretrain` | `+0.0038` | `-0.0060` | `+0.0018` | `+0.0053` |
| `context` | `q1_pure_attr` | `-0.2165` | `-0.2278` | `-0.0193` | `-0.0209` |
| `context` | `p1_pretrain` | `-0.0105` | `+0.0133` | `-0.0017` | `+0.0052` |
| `all` | `q1_pure_attr` | `-0.2379` | `-0.2445` | `+0.0311` | `+0.0003` |
| `all` | `p1_pretrain` | `-0.0026` | `-0.0055` | `-0.0006` | `+0.0033` |

| Family | Hop | Base AUROC | `Δembed_only` | `Δmlp_only` | `Δupstream_only` | `Δfull_trained` | `Δmlp - Δupstream` | Synergy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `w1` | `0.570` | `-0.002` | `+0.327` | `+0.053` | `+0.318` | **`+0.273`** | `-0.063` |
| `taxonomic` | `wk` | `0.524` | `+0.007` | `-0.054` | `+0.009` | `-0.046` | **`-0.064`** | `-0.001` |
| `taxonomic` | `endpoint` | `0.589` | `+0.004` | `+0.004` | `+0.038` | `-0.012` | **`-0.033`** | `-0.054` |
| `spelling` | `w1` | `0.873` | `+0.006` | `-0.042` | `+0.009` | `-0.051` | **`-0.052`** | `-0.018` |
| `spelling` | `wk` | `0.482` | `+0.006` | `-0.044` | `-0.020` | `-0.088` | **`-0.024`** | `-0.025` |
| `spelling` | `endpoint` | `0.477` | `+0.006` | `+0.008` | `+0.011` | `+0.006` | **`-0.003`** | `-0.012` |
| `context` | `w1` | `0.510` | `+0.007` | `+0.044` | `+0.026` | `+0.082` | **`+0.017`** | `+0.012` |
| `context` | `wk` | `0.546` | `-0.004` | `-0.029` | `-0.005` | `-0.043` | **`-0.024`** | `-0.009` |
| `context` | `endpoint` | `0.533` | `+0.005` | `+0.061` | `+0.024` | `+0.066` | **`+0.037`** | `-0.019` |
| `all` | `w1` | `0.658` | `+0.003` | `+0.141` | `+0.033` | `+0.142` | **`+0.108`** | `-0.031` |
| `all` | `wk` | `0.515` | `+0.004` | `-0.045` | `-0.004` | `-0.060` | **`-0.041`** | `-0.011` |
| `all` | `endpoint` | `0.539` | `+0.005` | `+0.018` | `+0.026` | `+0.011` | **`-0.008`** | `-0.032` |

---

## 11. Track 3 — Master Paired Statistical Summary & Paper-Ready Artifact Index

All intervals below are **10,000-resample paired bootstrap 95% CIs** across chains (`seed=42`); `p`-values are **exact two-sided Wilcoxon signed-rank** tests (`*` indicates 95% CI excludes `0`).

### 10.1 `stage1_pythia160m_v3`

#### Contrast: `FC - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0181 ± 0.0763` | `[-0.0544, +0.0138]` | `-0.24` | `0.7337` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0384 ± 0.0860` * | `[+0.0007, +0.0795]` | `+0.45` | `0.0898` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0230 ± 0.0468` * | `[+0.0030, +0.0448]` | `+0.49` | `0.0814` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0113 ± 0.0258` | `[-0.0007, +0.0224]` | `+0.44` | `0.0569` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0624 ± 0.2547` | `[-0.1829, +0.0474]` | `-0.24` | `0.4423` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.1005 ± 0.2848` | `[-0.0344, +0.2224]` | `+0.35` | `0.1084` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0029 ± 0.1355` | `[-0.0590, +0.0621]` | `+0.02` | `0.8317` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0288 ± 0.0944` | `[-0.0950, +0.0245]` | `-0.30` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0022 ± 0.0498` | `[-0.0341, +0.0289]` | `+0.04` | `0.4609` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0091 ± 0.0412` | `[-0.0171, +0.0357]` | `+0.22` | `0.8438` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0082 ± 0.0286` | `[-0.0114, +0.0261]` | `+0.29` | `0.3828` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0425 ± 0.2204` | `[-0.1782, +0.1019]` | `-0.19` | `0.6406` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.1342 ± 0.3332` | `[-0.1021, +0.3166]` | `+0.40` | `0.2500` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0403 ± 0.1161` | `[-0.1154, +0.0356]` | `-0.35` | `0.4609` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0324 ± 0.0706` | `[-0.0807, +0.0213]` | `-0.46` | `0.3125` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0582 ± 0.0762` * | `[+0.0021, +0.1106]` | `+0.76` | `0.1562` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0538 ± 0.0515` * | `[+0.0188, +0.0928]` | `+1.04` | `0.0312` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0164 ± 0.0315` | `[-0.0095, +0.0358]` | `+0.52` | `0.3125` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0695 ± 0.3795` | `[-0.3654, +0.1675]` | `-0.18` | `1.0000` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.1019 ± 0.2603` | `[-0.0894, +0.2863]` | `+0.39` | `0.3125` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0277 ± 0.1537` | `[-0.1439, +0.0811]` | `-0.18` | `0.8438` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0249 ± 0.0263` * | `[+0.0023, +0.0475]` | `+0.95` | `0.2500` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0810 ± 0.1407` | `[-0.0379, +0.1998]` | `+0.58` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0047 ± 0.0345` | `[-0.0230, +0.0323]` | `+0.14` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0101 ± 0.0118` * | `[+0.0022, +0.0214]` | `+0.86` | `0.2500` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0913 ± 0.1095` * | `[-0.1788, -0.0038]` | `-0.83` | `0.2500` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.0310 ± 0.2795` | `[-0.2359, +0.2153]` | `+0.11` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `+0.1351 ± 0.0553` * | `[+0.0993, +0.1895]` | `+2.45` | `0.1250` |

#### Contrast: `FC - UF`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0103 ± 0.0594` | `[-0.0388, +0.0152]` | `-0.17` | `0.9323` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0289 ± 0.0821` | `[-0.0064, +0.0679]` | `+0.35` | `0.2462` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0213 ± 0.0571` | `[-0.0030, +0.0474]` | `+0.37` | `0.2837` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0149 ± 0.0324` * | `[+0.0005, +0.0296]` | `+0.46` | `0.0267` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0601 ± 0.3196` | `[-0.2127, +0.0747]` | `-0.19` | `0.5226` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0703 ± 0.3371` | `[-0.0745, +0.2276]` | `+0.21` | `0.4683` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0306 ± 0.2732` | `[-0.0886, +0.1566]` | `+0.11` | `0.7019` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0229 ± 0.0737` | `[-0.0729, +0.0216]` | `-0.31` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0102 ± 0.0426` | `[-0.0385, +0.0149]` | `-0.24` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0101 ± 0.0381` | `[-0.0133, +0.0351]` | `+0.27` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0016 ± 0.0308` | `[-0.0201, +0.0197]` | `+0.05` | `0.6406` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0112 ± 0.2601` | `[-0.1499, +0.1825]` | `+0.04` | `1.0000` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0931 ± 0.3257` | `[-0.1194, +0.3008]` | `+0.29` | `0.3828` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `+0.0177 ± 0.2700` | `[-0.1563, +0.1923]` | `+0.07` | `0.7422` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0128 ± 0.0583` | `[-0.0503, +0.0332]` | `-0.22` | `0.5625` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0581 ± 0.0811` | `[-0.0028, +0.1140]` | `+0.72` | `0.1562` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0683 ± 0.0610` * | `[+0.0227, +0.1120]` | `+1.12` | `0.0938` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0226 ± 0.0248` * | `[+0.0036, +0.0396]` | `+0.91` | `0.0938` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.1391 ± 0.4798` | `[-0.5192, +0.1568]` | `-0.29` | `0.8438` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.0964 ± 0.4329` | `[-0.1679, +0.4411]` | `+0.22` | `0.8438` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0213 ± 0.3461` | `[-0.2353, +0.2503]` | `-0.06` | `0.8438` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0190 ± 0.0088` * | `[+0.0115, +0.0264]` | `+2.16` | `0.1250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0633 ± 0.1250` | `[-0.0378, +0.1644]` | `+0.51` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0270 ± 0.0318` * | `[-0.0530, -0.0010]` | `-0.85` | `0.2500` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0302 ± 0.0426` * | `[+0.0043, +0.0718]` | `+0.71` | `0.2500` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0843 ± 0.1030` | `[-0.1723, +0.0037]` | `-0.82` | `0.3750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.0145 ± 0.2677` | `[-0.2235, +0.2046]` | `-0.05` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `+0.1341 ± 0.1813` | `[-0.0056, +0.2796]` | `+0.74` | `0.3750` |

#### Contrast: `CS - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0018 ± 0.0512` | `[-0.0220, +0.0233]` | `+0.04` | `0.4423` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0183 ± 0.0610` | `[-0.0073, +0.0476]` | `+0.30` | `0.4423` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0143 ± 0.0500` | `[-0.0066, +0.0390]` | `+0.29` | `0.5509` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0177 ± 0.0358` * | `[+0.0021, +0.0341]` | `+0.49` | `0.0638` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0286 ± 0.2481` | `[-0.1389, +0.0818]` | `-0.12` | `0.7337` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0425 ± 0.3224` | `[-0.1031, +0.1846]` | `+0.13` | `0.5509` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0285 ± 0.2555` | `[-0.0837, +0.1430]` | `+0.11` | `0.8650` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0086 ± 0.0541` | `[-0.0464, +0.0206]` | `-0.16` | `0.7422` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0080 ± 0.0526` | `[-0.0255, +0.0418]` | `+0.15` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0063 ± 0.0173` | `[-0.0169, +0.0051]` | `-0.37` | `0.4609` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0162 ± 0.0379` | `[-0.0063, +0.0421]` | `+0.43` | `0.6406` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0154 ± 0.2964` | `[-0.1938, +0.1829]` | `-0.05` | `0.8438` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0106 ± 0.3573` | `[-0.2108, +0.2411]` | `+0.03` | `1.0000` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0193 ± 0.3335` | `[-0.2277, +0.1994]` | `-0.06` | `0.9453` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0011 ± 0.0588` | `[-0.0440, +0.0412]` | `-0.02` | `0.8438` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0450 ± 0.0859` | `[-0.0125, +0.1093]` | `+0.52` | `0.2188` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0096 ± 0.0348` | `[-0.0146, +0.0354]` | `+0.28` | `0.6875` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0252 ± 0.0432` | `[-0.0074, +0.0548]` | `+0.58` | `0.2188` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0250 ± 0.2556` | `[-0.2286, +0.1370]` | `-0.10` | `0.8438` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.0926 ± 0.2795` | `[-0.1171, +0.2981]` | `+0.33` | `0.3125` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0206 ± 0.1028` | `[-0.0833, +0.0649]` | `-0.20` | `0.4375` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0270 ± 0.0333` * | `[+0.0007, +0.0533]` | `+0.81` | `0.2500` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0012 ± 0.0114` | `[-0.0081, +0.0098]` | `-0.11` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0628 ± 0.0843` | `[-0.0106, +0.1252]` | `+0.74` | `0.2500` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0093 ± 0.0239` | `[-0.0101, +0.0287]` | `+0.39` | `0.5000` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0603 ± 0.1825` | `[-0.2395, +0.0661]` | `-0.33` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.0310 ± 0.3914` | `[-0.3035, +0.3255]` | `+0.08` | `1.0000` |
| `context` (`n=4`) | `Q1_sibling` | `+0.1978 ± 0.2093` * | `[+0.0283, +0.3673]` | `+0.94` | `0.2500` |

### 10.2 `stage2_smollm2_360m_v4`

#### Contrast: `FC - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0163 ± 0.0800` | `[-0.0159, +0.0554]` | `+0.20` | `0.9341` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0335 ± 0.0967` | `[-0.0136, +0.0739]` | `+0.35` | `0.0651` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `-0.0045 ± 0.1100` | `[-0.0542, +0.0439]` | `-0.04` | `0.9323` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0028 ± 0.0328` | `[-0.0181, +0.0118]` | `-0.08` | `0.7257` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0626 ± 0.3365` | `[-0.0842, +0.2150]` | `+0.19` | `0.4683` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.1211 ± 0.5938` | `[-0.3885, +0.1431]` | `-0.20` | `0.4423` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0192 ± 0.3886` | `[-0.2040, +0.1416]` | `-0.05` | `0.6705` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0104 ± 0.0579` | `[-0.0208, +0.0538]` | `+0.18` | `0.9375` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0719 ± 0.0750` * | `[+0.0199, +0.1179]` | `+0.96` | `0.0391` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0093 ± 0.1385` | `[-0.1037, +0.0765]` | `-0.07` | `1.0000` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0008 ± 0.0300` | `[-0.0211, +0.0177]` | `-0.03` | `0.9453` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.2167 ± 0.3264` * | `[+0.0118, +0.4351]` | `+0.66` | `0.1094` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.4020 ± 0.4681` * | `[-0.7055, -0.1134]` | `-0.86` | `0.0781` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0128 ± 0.4671` | `[-0.3489, +0.2420]` | `-0.03` | `0.6406` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0070 ± 0.0751` | `[-0.0430, +0.0677]` | `+0.09` | `0.8125` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0232 ± 0.0721` | `[-0.0303, +0.0739]` | `+0.32` | `0.5625` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0270 ± 0.1006` | `[-0.0499, +0.0940]` | `+0.27` | `0.4375` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0103 ± 0.0345` | `[-0.0164, +0.0348]` | `+0.30` | `0.6875` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0335 ± 0.3324` | `[-0.2862, +0.1983]` | `-0.10` | `0.8438` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.4345 ± 0.4435` * | `[+0.1348, +0.7681]` | `+0.98` | `0.0938` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1205 ± 0.2508` | `[-0.0680, +0.2989]` | `+0.48` | `0.4375` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0420 ± 0.1338` | `[-0.0365, +0.1727]` | `+0.31` | `1.0000` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0282 ± 0.1481` | `[-0.1603, +0.0778]` | `-0.19` | `1.0000` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0420 ± 0.0544` | `[-0.0959, +0.0007]` | `-0.77` | `0.2500` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0263 ± 0.0305` * | `[-0.0531, -0.0043]` | `-0.86` | `0.1250` |
| `context` (`n=4`) | `P1_endpoint` | `-0.1014 ± 0.3024` | `[-0.3802, +0.1607]` | `-0.34` | `0.6250` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.3929 ± 0.4821` | `[-0.7946, +0.0088]` | `-0.81` | `0.3750` |
| `context` (`n=4`) | `Q1_sibling` | `-0.2415 ± 0.3696` | `[-0.5620, +0.0331]` | `-0.65` | `0.3750` |

#### Contrast: `FC - UF`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0178 ± 0.1009` | `[-0.0227, +0.0671]` | `+0.18` | `0.8999` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0462 ± 0.1123` | `[-0.0093, +0.0913]` | `+0.41` | `0.0208` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `-0.0020 ± 0.1141` | `[-0.0539, +0.0478]` | `-0.02` | `0.9661` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0121 ± 0.0581` | `[-0.0406, +0.0111]` | `-0.21` | `0.9661` |
| `all` (`n=18`) | `P1_endpoint` | `+0.1081 ± 0.3234` | `[-0.0324, +0.2573]` | `+0.33` | `0.1674` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.1356 ± 0.6906` | `[-0.4315, +0.1758]` | `-0.20` | `0.2837` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0486 ± 0.5390` | `[-0.1937, +0.2899]` | `+0.09` | `0.7019` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0047 ± 0.0586` | `[-0.0397, +0.0369]` | `-0.08` | `0.5469` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0833 ± 0.0620` * | `[+0.0425, +0.1220]` | `+1.34` | `0.0156` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0306 ± 0.1373` | `[-0.1236, +0.0555]` | `-0.22` | `0.8438` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0151 ± 0.0734` | `[-0.0670, +0.0245]` | `-0.21` | `1.0000` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.2286 ± 0.3547` * | `[+0.0175, +0.4745]` | `+0.64` | `0.1484` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.4306 ± 0.6188` * | `[-0.8032, -0.0148]` | `-0.70` | `0.0781` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `+0.1067 ± 0.6205` | `[-0.2712, +0.5157]` | `+0.17` | `0.6406` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0124 ± 0.1085` | `[-0.0586, +0.0990]` | `+0.11` | `1.0000` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0377 ± 0.0906` | `[-0.0208, +0.1078]` | `+0.42` | `0.8438` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0225 ± 0.0835` | `[-0.0389, +0.0820]` | `+0.27` | `0.5625` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0124 ± 0.0375` | `[-0.0431, +0.0095]` | `-0.33` | `0.8438` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0135 ± 0.2715` | `[-0.1860, +0.1978]` | `+0.05` | `1.0000` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.3483 ± 0.6511` | `[-0.0803, +0.8783]` | `+0.53` | `0.4375` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1063 ± 0.3353` | `[-0.0978, +0.3766]` | `+0.32` | `0.6875` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0708 ± 0.1578` | `[-0.0204, +0.2298]` | `+0.45` | `0.7500` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0152 ± 0.2000` | `[-0.2122, +0.1062]` | `-0.08` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0185 ± 0.1192` | `[-0.0716, +0.1373]` | `+0.16` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0056 ± 0.0639` | `[-0.0669, +0.0361]` | `-0.09` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `+0.0090 ± 0.3262` | `[-0.3096, +0.2014]` | `+0.03` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.2715 ± 0.6145` | `[-0.7612, +0.2181]` | `-0.44` | `0.3750` |
| `context` (`n=4`) | `Q1_sibling` | `-0.1543 ± 0.7002` | `[-0.7629, +0.4178]` | `-0.22` | `0.8750` |

#### Contrast: `CS - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0259 ± 0.1327` | `[-0.0241, +0.0918]` | `+0.19` | `0.9780` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0003 ± 0.0635` | `[-0.0305, +0.0267]` | `+0.00` | `0.6095` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0204 ± 0.1086` | `[-0.0285, +0.0718]` | `+0.19` | `0.5226` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0105 ± 0.1503` | `[-0.0803, +0.0538]` | `-0.07` | `0.8650` |
| `all` (`n=18`) | `P1_endpoint` | `-0.1041 ± 0.2844` | `[-0.2315, +0.0222]` | `-0.37` | `0.1540` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.1039 ± 0.6651` | `[-0.4045, +0.1931]` | `-0.16` | `0.5798` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0655 ± 0.5902` | `[-0.3292, +0.2002]` | `-0.11` | `0.6397` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0559 ± 0.1740` | `[-0.0214, +0.1836]` | `+0.32` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0093 ± 0.0387` | `[-0.0155, +0.0343]` | `+0.24` | `0.5469` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0355 ± 0.1161` | `[-0.0304, +0.1210]` | `+0.31` | `0.7422` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0261 ± 0.1689` | `[-0.0884, +0.1286]` | `+0.15` | `0.6406` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0599 ± 0.1484` | `[-0.1556, +0.0358]` | `-0.40` | `0.3125` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.3084 ± 0.3105` * | `[-0.5052, -0.1037]` | `-0.99` | `0.0391` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.2033 ± 0.5148` | `[-0.5417, +0.1225]` | `-0.39` | `0.3125` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0157 ± 0.0695` | `[-0.0658, +0.0317]` | `-0.23` | `0.8750` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0195 ± 0.0480` | `[-0.0162, +0.0522]` | `+0.41` | `0.4375` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0126 ± 0.1285` | `[-0.0867, +0.1020]` | `+0.10` | `0.8438` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0498 ± 0.1660` | `[-0.1856, +0.0491]` | `-0.30` | `1.0000` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0949 ± 0.4038` | `[-0.4023, +0.1917]` | `-0.24` | `0.6875` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.2676 ± 0.6600` | `[-0.2747, +0.6946]` | `+0.41` | `0.3125` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.0705 ± 0.6867` | `[-0.4246, +0.5819]` | `+0.10` | `1.0000` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0280 ± 0.1234` | `[-0.0491, +0.1488]` | `+0.23` | `1.0000` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0466 ± 0.1079` | `[-0.1351, +0.0420]` | `-0.43` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0019 ± 0.0817` | `[-0.0713, +0.0707]` | `+0.02` | `1.0000` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0248 ± 0.0928` | `[-0.1180, +0.0394]` | `-0.27` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `-0.2064 ± 0.3405` | `[-0.4712, +0.0669]` | `-0.61` | `0.3750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.2521 ± 1.0673` | `[-1.1492, +0.6451]` | `-0.24` | `0.6250` |
| `context` (`n=4`) | `Q1_sibling` | `+0.0063 ± 0.6895` | `[-0.6310, +0.5124]` | `+0.01` | `1.0000` |

### 10.3 `stage3a_smollm2_360m_v4_1`

#### Contrast: `FC - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0344 ± 0.1142` | `[-0.0097, +0.0906]` | `+0.30` | `0.3466` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0140 ± 0.1827` | `[-0.0716, +0.0942]` | `+0.08` | `0.5798` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0300 ± 0.0826` | `[-0.0088, +0.0663]` | `+0.36` | `0.1439` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0030 ± 0.0430` | `[-0.0224, +0.0163]` | `-0.07` | `0.7987` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0392 ± 0.2848` | `[-0.1689, +0.0859]` | `-0.14` | `0.4951` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0289 ± 0.4839` | `[-0.1806, +0.2532]` | `+0.06` | `1.0000` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0666 ± 0.4745` | `[-0.2851, +0.1429]` | `-0.14` | `0.3927` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0346 ± 0.0593` | `[-0.0022, +0.0743]` | `+0.58` | `0.1484` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0042 ± 0.2486` | `[-0.1716, +0.1503]` | `-0.02` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0506 ± 0.0614` * | `[+0.0149, +0.0919]` | `+0.82` | `0.0312` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0188 ± 0.0322` | `[-0.0011, +0.0401]` | `+0.58` | `0.2500` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0916 ± 0.3097` | `[-0.1151, +0.2868]` | `+0.30` | `0.3828` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0678 ± 0.4684` | `[-0.2063, +0.3828]` | `+0.14` | `1.0000` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.1831 ± 0.2661` * | `[-0.3606, -0.0232]` | `-0.69` | `0.1484` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0521 ± 0.1937` | `[-0.0647, +0.2074]` | `+0.27` | `1.0000` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0429 ± 0.1499` | `[-0.0653, +0.1487]` | `+0.29` | `0.4375` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0055 ± 0.1113` | `[-0.0823, +0.0787]` | `+0.05` | `0.8438` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0223 ± 0.0481` | `[-0.0569, +0.0159]` | `-0.46` | `0.3125` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.1867 ± 0.2871` * | `[-0.4185, -0.0052]` | `-0.65` | `0.2188` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.2071 ± 0.5887` | `[-0.2847, +0.5888]` | `+0.35` | `0.3125` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.2902 ± 0.4932` | `[-0.0659, +0.6399]` | `+0.59` | `0.3125` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0073 ± 0.0393` | `[-0.0243, +0.0389]` | `+0.19` | `1.0000` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0071 ± 0.0696` | `[-0.0496, +0.0702]` | `+0.10` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0253 ± 0.0829` | `[-0.0249, +0.1084]` | `+0.30` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0174 ± 0.0436` | `[-0.0566, +0.0138]` | `-0.40` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0795 ± 0.0853` * | `[-0.1484, -0.0107]` | `-0.93` | `0.2500` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.3163 ± 0.1035` * | `[-0.3846, -0.2122]` | `-3.06` | `0.1250` |
| `context` (`n=4`) | `Q1_sibling` | `-0.3686 ± 0.5414` | `[-0.9114, +0.0044]` | `-0.68` | `0.2500` |

#### Contrast: `Level7_Q1_pure_attr_Root_minus_Ctrl_k10`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `Q1_endpoint_dLift` | `-0.1930 ± 0.2177` * | `[-0.2930, -0.1004]` | `-0.89` | `0.0008` |
| `all` (`n=18`) | `P1_endpoint_dLift` | `+0.0146 ± 0.0278` * | `[+0.0025, +0.0274]` | `+0.52` | `0.1187` |
| `taxonomic` (`n=8`) | `Q1_endpoint_dLift` | `-0.3425 ± 0.2145` * | `[-0.4854, -0.2069]` | `-1.60` | `0.0078` |
| `taxonomic` (`n=8`) | `P1_endpoint_dLift` | `+0.0136 ± 0.0236` | `[-0.0020, +0.0286]` | `+0.58` | `0.1953` |
| `spelling` (`n=6`) | `Q1_endpoint_dLift` | `-0.0239 ± 0.1119` | `[-0.1004, +0.0622]` | `-0.21` | `0.6875` |
| `spelling` (`n=6`) | `P1_endpoint_dLift` | `-0.0024 ± 0.0132` | `[-0.0130, +0.0063]` | `-0.18` | `0.6875` |
| `context` (`n=4`) | `Q1_endpoint_dLift` | `-0.1477 ± 0.1436` * | `[-0.2688, -0.0378]` | `-1.03` | `0.2500` |
| `context` (`n=4`) | `P1_endpoint_dLift` | `+0.0420 ± 0.0345` * | `[+0.0081, +0.0627]` | `+1.22` | `0.2500` |

### 10.4 `stage3b_level8_pythia160m`

#### Contrast: `gate_upstream - unblocked`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0406 ± 0.1181` | `[-0.0094, +0.0960]` | `+0.34` | `0.1815` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0029 ± 0.1411` | `[-0.0721, +0.0544]` | `-0.02` | `0.6397` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0125 ± 0.1011` | `[-0.0322, +0.0603]` | `+0.12` | `0.7119` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0026 ± 0.0821` | `[-0.0386, +0.0366]` | `-0.03` | `0.8650` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0169 ± 0.3223` | `[-0.1651, +0.1309]` | `-0.05` | `0.6095` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0136 ± 0.7397` | `[-0.3184, +0.3376]` | `+0.02` | `0.9323` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0509 ± 0.6700` | `[-0.2411, +0.3588]` | `+0.08` | `0.8986` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0021 ± 0.0689` | `[-0.0482, +0.0403]` | `-0.03` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0636 ± 0.1775` | `[-0.1880, +0.0376]` | `-0.36` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0659 ± 0.0572` * | `[-0.1028, -0.0304]` | `-1.15` | `0.0156` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0260 ± 0.0614` | `[-0.0673, +0.0121]` | `-0.42` | `0.5469` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0447 ± 0.3889` | `[-0.3020, +0.2013]` | `-0.11` | `0.9453` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0952 ± 0.5904` | `[-0.2677, +0.4862]` | `+0.16` | `0.7422` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0112 ± 0.7183` | `[-0.4499, +0.4719]` | `-0.02` | `0.9453` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0475 ± 0.1352` | `[-0.0588, +0.1381]` | `+0.35` | `0.4375` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0465 ± 0.1010` | `[-0.0188, +0.1274]` | `+0.46` | `0.8438` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0417 ± 0.0518` * | `[+0.0050, +0.0796]` | `+0.81` | `0.0938` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0014 ± 0.0803` | `[-0.0541, +0.0601]` | `-0.02` | `0.8438` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.1470 ± 0.1654` * | `[-0.2840, -0.0530]` | `-0.89` | `0.0312` |
| `spelling` (`n=6`) | `Q1_endpoint` | `-0.3053 ± 1.0226` | `[-1.0220, +0.4421]` | `-0.30` | `0.5625` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0441 ± 0.7711` | `[-0.5696, +0.5459]` | `-0.06` | `0.8438` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.1155 ± 0.1582` * | `[+0.0057, +0.2620]` | `+0.73` | `0.2500` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0444 ± 0.0681` | `[-0.0055, +0.1110]` | `+0.65` | `0.2500` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.1253 ± 0.1035` * | `[+0.0577, +0.2301]` | `+1.21` | `0.1250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0423 ± 0.1204` | `[-0.0574, +0.1419]` | `+0.35` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `+0.2338 ± 0.2652` * | `[+0.0094, +0.4581]` | `+0.88` | `0.2500` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.3287 ± 0.4368` | `[-0.0189, +0.7231]` | `+0.75` | `0.2500` |
| `context` (`n=4`) | `Q1_sibling` | `+0.3175 ± 0.4749` | `[-0.0015, +0.7560]` | `+0.67` | `0.3750` |

#### Contrast: `gate_root - gate_ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0061 ± 0.0411` | `[-0.0128, +0.0239]` | `+0.15` | `0.4423` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0023 ± 0.0521` | `[-0.0213, +0.0260]` | `+0.04` | `0.7987` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0242 ± 0.1108` | `[-0.0180, +0.0814]` | `+0.22` | `0.4874` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0103 ± 0.0465` | `[-0.0321, +0.0102]` | `-0.22` | `0.4951` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0746 ± 0.1644` * | `[-0.1496, -0.0027]` | `-0.45` | `0.0737` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.0136 ± 0.2777` | `[-0.1425, +0.1073]` | `-0.05` | `1.0000` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0999 ± 0.2979` | `[-0.2252, +0.0430]` | `-0.34` | `0.0987` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0065 ± 0.0338` | `[-0.0296, +0.0138]` | `-0.19` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0007 ± 0.0480` | `[-0.0263, +0.0342]` | `-0.01` | `0.4609` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0019 ± 0.0462` | `[-0.0343, +0.0244]` | `-0.04` | `0.8125` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0061 ± 0.0413` | `[-0.0213, +0.0322]` | `+0.15` | `0.7422` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0093 ± 0.1309` | `[-0.0873, +0.0813]` | `-0.07` | `0.4609` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.0182 ± 0.2993` | `[-0.2206, +0.1640]` | `-0.06` | `0.9453` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.1060 ± 0.3648` | `[-0.3129, +0.1544]` | `-0.29` | `0.2500` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0221 ± 0.0438` | `[-0.0135, +0.0476]` | `+0.50` | `0.4375` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0219 ± 0.0561` | `[-0.0251, +0.0582]` | `+0.39` | `0.4375` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0065 ± 0.0724` | `[-0.0477, +0.0593]` | `+0.09` | `1.0000` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0225 ± 0.0402` | `[-0.0546, +0.0043]` | `-0.56` | `0.2188` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.1482 ± 0.1736` * | `[-0.2759, -0.0300]` | `-0.85` | `0.0625` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.0749 ± 0.2991` | `[-0.1656, +0.2604]` | `+0.25` | `0.5625` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0677 ± 0.2745` | `[-0.2648, +0.1344]` | `-0.25` | `0.5625` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0073 ± 0.0526` | `[-0.0376, +0.0561]` | `+0.14` | `0.8750` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0214 ± 0.0570` | `[-0.0770, +0.0158]` | `-0.37` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.1027 ± 0.2126` | `[-0.0344, +0.3154]` | `+0.48` | `0.6250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0248 ± 0.0654` | `[-0.0818, +0.0284]` | `-0.38` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0945 ± 0.2004` | `[-0.2676, +0.0785]` | `-0.47` | `0.6250` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.1372 ± 0.2068` | `[-0.3102, +0.0495]` | `-0.66` | `0.3750` |
| `context` (`n=4`) | `Q1_sibling` | `-0.1361 ± 0.2504` | `[-0.3879, +0.0434]` | `-0.54` | `0.6250` |

### 10.5 `stage3b_level8_smollm2_360m`

#### Contrast: `gate_upstream - unblocked`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0060 ± 0.0428` | `[-0.0122, +0.0267]` | `+0.14` | `0.8900` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0011 ± 0.0453` | `[-0.0178, +0.0228]` | `+0.03` | `0.7018` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0187 ± 0.0520` | `[-0.0037, +0.0431]` | `+0.36` | `0.2744` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0054 ± 0.0378` | `[-0.0223, +0.0123]` | `-0.14` | `0.3591` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0082 ± 0.1448` | `[-0.0480, +0.0796]` | `+0.06` | `0.6705` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.1057 ± 0.4575` | `[-0.3105, +0.0989]` | `-0.23` | `0.3466` |
| `all` (`n=18`) | `Q1_sibling` | `+0.1043 ± 0.4767` | `[-0.1116, +0.3165]` | `+0.22` | `0.4171` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0275 ± 0.0521` | `[-0.0052, +0.0630]` | `+0.53` | `0.2500` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0034 ± 0.0340` | `[-0.0187, +0.0253]` | `+0.10` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0396 ± 0.0584` * | `[+0.0048, +0.0788]` | `+0.68` | `0.1562` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0001 ± 0.0318` | `[-0.0202, +0.0212]` | `+0.00` | `1.0000` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0103 ± 0.0703` | `[-0.0350, +0.0544]` | `+0.15` | `0.8438` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.1786 ± 0.4794` | `[-0.4783, +0.1391]` | `-0.37` | `0.3828` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `+0.2221 ± 0.5308` | `[-0.1260, +0.5580]` | `+0.42` | `0.3125` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0142 ± 0.0296` | `[-0.0360, +0.0069]` | `-0.48` | `0.3125` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `-0.0122 ± 0.0204` | `[-0.0275, +0.0015]` | `-0.60` | `0.1875` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `-0.0031 ± 0.0415` | `[-0.0333, +0.0262]` | `-0.08` | `1.0000` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0006 ± 0.0522` | `[-0.0377, +0.0375]` | `-0.01` | `1.0000` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0182 ± 0.2423` | `[-0.1148, +0.2201]` | `+0.08` | `0.5625` |
| `spelling` (`n=6`) | `Q1_endpoint` | `-0.0926 ± 0.3619` | `[-0.3341, +0.1740]` | `-0.26` | `0.4375` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.0247 ± 0.4329` | `[-0.2960, +0.3349]` | `+0.06` | `1.0000` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0067 ± 0.0177` | `[-0.0207, +0.0072]` | `-0.38` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0166 ± 0.0868` | `[-0.0547, +0.1011]` | `+0.19` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0096 ± 0.0475` | `[-0.0270, +0.0548]` | `+0.20` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0236 ± 0.0250` * | `[-0.0436, -0.0036]` | `-0.94` | `0.1250` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0110 ± 0.0934` | `[-0.1049, +0.0533]` | `-0.12` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.0202 ± 0.6293` | `[-0.4963, +0.5760]` | `+0.03` | `1.0000` |
| `context` (`n=4`) | `Q1_sibling` | `-0.0122 ± 0.5002` | `[-0.4013, +0.3931]` | `-0.02` | `1.0000` |

#### Contrast: `gate_root - gate_ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0077 ± 0.0099` * | `[-0.0123, -0.0036]` | `-0.78` | `0.0012` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0027 ± 0.0088` | `[-0.0066, +0.0015]` | `-0.30` | `0.0908` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `-0.0013 ± 0.0096` | `[-0.0055, +0.0032]` | `-0.14` | `0.4539` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0026 ± 0.0098` | `[-0.0014, +0.0073]` | `+0.27` | `0.4801` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0060 ± 0.0122` * | `[-0.0115, -0.0007]` | `-0.49` | `0.0539` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0011 ± 0.0209` | `[-0.0079, +0.0109]` | `+0.05` | `1.0000` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0023 ± 0.0202` | `[-0.0116, +0.0066]` | `-0.11` | `0.7987` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0115 ± 0.0133` * | `[-0.0204, -0.0036]` | `-0.87` | `0.1094` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0013 ± 0.0091` | `[-0.0039, +0.0078]` | `+0.14` | `1.0000` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0019 ± 0.0097` | `[-0.0080, +0.0046]` | `-0.20` | `0.8750` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0006 ± 0.0080` | `[-0.0054, +0.0049]` | `-0.07` | `0.8750` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0052 ± 0.0140` | `[-0.0139, +0.0041]` | `-0.37` | `0.3125` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0077 ± 0.0175` | `[-0.0034, +0.0191]` | `+0.44` | `0.3125` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `+0.0018 ± 0.0178` | `[-0.0099, +0.0130]` | `+0.10` | `0.7422` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0042 ± 0.0032` * | `[-0.0067, -0.0020]` | `-1.29` | `0.0312` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `-0.0037 ± 0.0048` * | `[-0.0073, -0.0002]` | `-0.76` | `0.2188` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0039 ± 0.0089` | `[-0.0013, +0.0112]` | `+0.44` | `0.5625` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0057 ± 0.0088` * | `[+0.0004, +0.0127]` | `+0.65` | `0.1875` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0095 ± 0.0100` * | `[-0.0174, -0.0029]` | `-0.95` | `0.0312` |
| `spelling` (`n=6`) | `Q1_endpoint` | `-0.0023 ± 0.0268` | `[-0.0201, +0.0191]` | `-0.09` | `0.6875` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0046 ± 0.0239` | `[-0.0223, +0.0125]` | `-0.19` | `0.6875` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0052 ± 0.0074` | `[-0.0110, +0.0008]` | `-0.70` | `0.3750` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0091 ± 0.0103` * | `[-0.0189, -0.0018]` | `-0.88` | `0.2500` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0079 ± 0.0078` * | `[-0.0147, -0.0020]` | `-1.01` | `0.2500` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0044 ± 0.0147` | `[-0.0035, +0.0191]` | `+0.30` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0025 ± 0.0131` | `[-0.0149, +0.0078]` | `-0.19` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.0069 ± 0.0186` | `[-0.0221, +0.0084]` | `-0.37` | `0.6250` |
| `context` (`n=4`) | `Q1_sibling` | `-0.0071 ± 0.0231` | `[-0.0272, +0.0100]` | `-0.31` | `0.8750` |

### 10.6 `track1_exp1_polypythias`

#### Contrast: `root_neurons - random_controls (k=5, seed-avg)`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=16`) | `root_final_AUROC` | `+0.4672 ± 0.1452` * | `[+0.3989, +0.5352]` | `+3.22` | `0.0000` |
| `all` (`n=16`) | `root_delta_AUROC` | `+0.0897 ± 0.1794` * | `[+0.0009, +0.1691]` | `+0.50` | `0.0654` |
| `all` (`n=16`) | `w1_final_AUROC` | `+0.2122 ± 0.2058` * | `[+0.1101, +0.3063]` | `+1.03` | `0.0034` |
| `all` (`n=16`) | `w1_delta_AUROC` | `-0.0562 ± 0.2284` | `[-0.1657, +0.0520]` | `-0.25` | `0.3755` |
| `all` (`n=16`) | `wk_final_AUROC` | `+0.2031 ± 0.2634` * | `[+0.0740, +0.3279]` | `+0.77` | `0.0092` |
| `all` (`n=16`) | `wk_delta_AUROC` | `-0.0355 ± 0.2719` | `[-0.1663, +0.0910]` | `-0.13` | `0.7820` |
| `all` (`n=16`) | `endpoint_final_AUROC` | `+0.1567 ± 0.2675` * | `[+0.0287, +0.2843]` | `+0.59` | `0.0386` |
| `all` (`n=16`) | `endpoint_delta_AUROC` | `+0.0173 ± 0.2519` | `[-0.1056, +0.1320]` | `+0.07` | `0.7057` |
| `morphological` (`n=8`) | `root_final_AUROC` | `+0.4360 ± 0.1487` * | `[+0.3393, +0.5322]` | `+2.93` | `0.0078` |
| `morphological` (`n=8`) | `root_delta_AUROC` | `+0.0771 ± 0.1682` | `[-0.0375, +0.1786]` | `+0.46` | `0.2500` |
| `morphological` (`n=8`) | `w1_final_AUROC` | `+0.1553 ± 0.2556` | `[-0.0156, +0.3100]` | `+0.61` | `0.1953` |
| `morphological` (`n=8`) | `w1_delta_AUROC` | `-0.0579 ± 0.2496` | `[-0.2168, +0.1055]` | `-0.23` | `0.4609` |
| `morphological` (`n=8`) | `wk_final_AUROC` | `+0.1657 ± 0.3070` | `[-0.0433, +0.3466]` | `+0.54` | `0.1953` |
| `morphological` (`n=8`) | `wk_delta_AUROC` | `-0.0555 ± 0.2368` | `[-0.2171, +0.0832]` | `-0.23` | `0.7422` |
| `morphological` (`n=8`) | `endpoint_final_AUROC` | `+0.2772 ± 0.2355` * | `[+0.1229, +0.4237]` | `+1.18` | `0.0234` |
| `morphological` (`n=8`) | `endpoint_delta_AUROC` | `+0.0905 ± 0.2569` | `[-0.0898, +0.2397]` | `+0.35` | `0.3125` |
| `taxonomic` (`n=8`) | `root_final_AUROC` | `+0.4984 ± 0.1443` * | `[+0.4034, +0.5899]` | `+3.45` | `0.0078` |
| `taxonomic` (`n=8`) | `root_delta_AUROC` | `+0.1023 ± 0.2008` | `[-0.0373, +0.2212]` | `+0.51` | `0.1484` |
| `taxonomic` (`n=8`) | `w1_final_AUROC` | `+0.2692 ± 0.1343` * | `[+0.1847, +0.3563]` | `+2.00` | `0.0078` |
| `taxonomic` (`n=8`) | `w1_delta_AUROC` | `-0.0545 ± 0.2224` | `[-0.2040, +0.0796]` | `-0.24` | `0.7422` |
| `taxonomic` (`n=8`) | `wk_final_AUROC` | `+0.2405 ± 0.2264` * | `[+0.1041, +0.3945]` | `+1.06` | `0.0234` |
| `taxonomic` (`n=8`) | `wk_delta_AUROC` | `-0.0155 ± 0.3186` | `[-0.2251, +0.1871]` | `-0.05` | `0.9453` |
| `taxonomic` (`n=8`) | `endpoint_final_AUROC` | `+0.0363 ± 0.2544` | `[-0.1245, +0.2094]` | `+0.14` | `0.8438` |
| `taxonomic` (`n=8`) | `endpoint_delta_AUROC` | `-0.0559 ± 0.2402` | `[-0.2102, +0.1012]` | `-0.23` | `0.5469` |

### 10.7 `track2_level7_smollm2_360m_v4_1`

#### Contrast: `7A_q1_pure_attr_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `-0.2106 ± 0.2293` * | `[-0.3159, -0.1131]` | `-0.92` | `0.0008` |
| `all` (`n=18`) | `q1_mean_net` | `-0.2497 ± 0.2211` * | `[-0.3546, -0.1556]` | `-1.13` | `0.0000` |
| `all` (`n=18`) | `p1_zero_net` | `+0.0156 ± 0.0293` * | `[+0.0028, +0.0291]` | `+0.53` | `0.0483` |
| `all` (`n=18`) | `p1_mean_net` | `+0.0106 ± 0.0516` | `[-0.0122, +0.0341]` | `+0.21` | `0.4951` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `-0.3601 ± 0.2328` * | `[-0.5175, -0.2140]` | `-1.55` | `0.0078` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `-0.3876 ± 0.2242` * | `[-0.5405, -0.2538]` | `-1.73` | `0.0078` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `+0.0175 ± 0.0294` * | `[+0.0003, +0.0381]` | `+0.59` | `0.1484` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `+0.0246 ± 0.0583` | `[-0.0126, +0.0633]` | `+0.42` | `0.1484` |
| `spelling` (`n=6`) | `q1_zero_net` | `-0.0335 ± 0.1278` | `[-0.1185, +0.0693]` | `-0.26` | `0.6875` |
| `spelling` (`n=6`) | `q1_mean_net` | `-0.0663 ± 0.0707` * | `[-0.1162, -0.0128]` | `-0.94` | `0.0625` |
| `spelling` (`n=6`) | `p1_zero_net` | `-0.0041 ± 0.0175` | `[-0.0174, +0.0079]` | `-0.23` | `0.8438` |
| `spelling` (`n=6`) | `p1_mean_net` | `-0.0255 ± 0.0264` * | `[-0.0451, -0.0074]` | `-0.96` | `0.0625` |
| `context` (`n=4`) | `q1_zero_net` | `-0.1773 ± 0.1425` * | `[-0.3055, -0.0658]` | `-1.24` | `0.1250` |
| `context` (`n=4`) | `q1_mean_net` | `-0.2491 ± 0.1825` * | `[-0.4015, -0.0967]` | `-1.36` | `0.1250` |
| `context` (`n=4`) | `p1_zero_net` | `+0.0413 ± 0.0257` * | `[+0.0176, +0.0608]` | `+1.61` | `0.1250` |
| `context` (`n=4`) | `p1_mean_net` | `+0.0368 ± 0.0439` | `[-0.0015, +0.0707]` | `+0.84` | `0.2500` |

#### Contrast: `7A_p1_pretrain_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `-0.0075 ± 0.0412` | `[-0.0263, +0.0105]` | `-0.18` | `0.5226` |
| `all` (`n=18`) | `q1_mean_net` | `-0.0122 ± 0.0397` | `[-0.0304, +0.0051]` | `-0.31` | `0.2645` |
| `all` (`n=18`) | `p1_zero_net` | `+0.0019 ± 0.0110` | `[-0.0032, +0.0066]` | `+0.17` | `0.2837` |
| `all` (`n=18`) | `p1_mean_net` | `-0.0000 ± 0.0120` | `[-0.0057, +0.0051]` | `-0.00` | `0.6397` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `-0.0244 ± 0.0470` | `[-0.0562, +0.0043]` | `-0.52` | `0.3125` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `-0.0255 ± 0.0491` | `[-0.0577, +0.0057]` | `-0.52` | `0.1953` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `-0.0013 ± 0.0126` | `[-0.0099, +0.0064]` | `-0.11` | `1.0000` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `-0.0027 ± 0.0166` | `[-0.0135, +0.0075]` | `-0.16` | `0.9453` |
| `spelling` (`n=6`) | `q1_zero_net` | `+0.0040 ± 0.0213` | `[-0.0096, +0.0205]` | `+0.19` | `1.0000` |
| `spelling` (`n=6`) | `q1_mean_net` | `-0.0089 ± 0.0226` | `[-0.0270, +0.0053]` | `-0.39` | `0.5625` |
| `spelling` (`n=6`) | `p1_zero_net` | `+0.0052 ± 0.0115` | `[-0.0044, +0.0111]` | `+0.45` | `0.4375` |
| `spelling` (`n=6`) | `p1_mean_net` | `+0.0022 ± 0.0073` | `[-0.0030, +0.0077]` | `+0.30` | `0.5625` |
| `context` (`n=4`) | `q1_zero_net` | `+0.0090 ± 0.0479` | `[-0.0252, +0.0523]` | `+0.19` | `1.0000` |
| `context` (`n=4`) | `q1_mean_net` | `+0.0093 ± 0.0365` | `[-0.0173, +0.0416]` | `+0.26` | `0.8750` |
| `context` (`n=4`) | `p1_zero_net` | `+0.0034 ± 0.0070` | `[-0.0005, +0.0104]` | `+0.48` | `0.8750` |
| `context` (`n=4`) | `p1_mean_net` | `+0.0019 ± 0.0071` | `[-0.0026, +0.0091]` | `+0.27` | `0.8750` |

#### Contrast: `7B_masked_q1_pure_attr_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_patch_net` | `+0.0443 ± 0.1103` | `[-0.0057, +0.0940]` | `+0.40` | `0.1674` |
| `all` (`n=18`) | `q1_steer_a1_net` | `+0.1142 ± 0.3202` | `[-0.0310, +0.2580]` | `+0.36` | `0.1674` |
| `all` (`n=18`) | `p1_patch_net` | `-0.0114 ± 0.0256` * | `[-0.0233, -0.0001]` | `-0.44` | `0.1297` |
| `all` (`n=18`) | `p1_steer_a1_net` | `+0.1639 ± 0.3916` * | `[+0.0089, +0.3601]` | `+0.42` | `0.3038` |
| `taxonomic` (`n=8`) | `q1_patch_net` | `+0.0857 ± 0.1294` * | `[+0.0001, +0.1651]` | `+0.66` | `0.1094` |
| `taxonomic` (`n=8`) | `q1_steer_a1_net` | `-0.0039 ± 0.3503` | `[-0.2256, +0.2250]` | `-0.01` | `0.9453` |
| `taxonomic` (`n=8`) | `p1_patch_net` | `-0.0115 ± 0.0246` | `[-0.0287, +0.0031]` | `-0.47` | `0.3125` |
| `taxonomic` (`n=8`) | `p1_steer_a1_net` | `+0.0935 ± 0.3236` | `[-0.0658, +0.3321]` | `+0.29` | `0.5469` |
| `spelling` (`n=6`) | `q1_patch_net` | `-0.0279 ± 0.0701` | `[-0.0759, +0.0222]` | `-0.40` | `0.3125` |
| `spelling` (`n=6`) | `q1_steer_a1_net` | `+0.2353 ± 0.3495` * | `[+0.0107, +0.5028]` | `+0.67` | `0.1562` |
| `spelling` (`n=6`) | `p1_patch_net` | `+0.0059 ± 0.0151` | `[-0.0042, +0.0168]` | `+0.39` | `1.0000` |
| `spelling` (`n=6`) | `p1_steer_a1_net` | `+0.1619 ± 0.2882` | `[-0.0066, +0.3929]` | `+0.56` | `0.3125` |
| `context` (`n=4`) | `q1_patch_net` | `+0.0698 ± 0.0767` * | `[+0.0089, +0.1307]` | `+0.91` | `0.2500` |
| `context` (`n=4`) | `q1_steer_a1_net` | `+0.1689 ± 0.1437` * | `[+0.0580, +0.2994]` | `+1.18` | `0.1250` |
| `context` (`n=4`) | `p1_patch_net` | `-0.0371 ± 0.0209` * | `[-0.0539, -0.0178]` | `-1.77` | `0.1250` |
| `context` (`n=4`) | `p1_steer_a1_net` | `+0.3079 ± 0.6673` | `[-0.0530, +0.9799]` | `+0.46` | `0.8750` |

#### Contrast: `7B_masked_p1_pretrain_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_patch_net` | `+0.0006 ± 0.0118` | `[-0.0047, +0.0058]` | `+0.05` | `0.7660` |
| `all` (`n=18`) | `q1_steer_a1_net` | `+0.4550 ± 0.6237` * | `[+0.1808, +0.7405]` | `+0.73` | `0.0066` |
| `all` (`n=18`) | `p1_patch_net` | `+0.0015 ± 0.0090` | `[-0.0025, +0.0056]` | `+0.17` | `0.6095` |
| `all` (`n=18`) | `p1_steer_a1_net` | `+1.2276 ± 0.8106` * | `[+0.8767, +1.6026]` | `+1.51` | `0.0000` |
| `taxonomic` (`n=8`) | `q1_patch_net` | `+0.0046 ± 0.0134` | `[-0.0040, +0.0131]` | `+0.35` | `0.3828` |
| `taxonomic` (`n=8`) | `q1_steer_a1_net` | `+0.5282 ± 0.6800` * | `[+0.1040, +0.9798]` | `+0.78` | `0.0547` |
| `taxonomic` (`n=8`) | `p1_patch_net` | `+0.0054 ± 0.0117` | `[-0.0027, +0.0125]` | `+0.46` | `0.1953` |
| `taxonomic` (`n=8`) | `p1_steer_a1_net` | `+1.3578 ± 0.7119` * | `[+0.9073, +1.8352]` | `+1.91` | `0.0078` |
| `spelling` (`n=6`) | `q1_patch_net` | `+0.0001 ± 0.0063` | `[-0.0050, +0.0041]` | `+0.02` | `0.8438` |
| `spelling` (`n=6`) | `q1_steer_a1_net` | `+0.1898 ± 0.2576` * | `[+0.0049, +0.3974]` | `+0.74` | `0.2188` |
| `spelling` (`n=6`) | `p1_patch_net` | `-0.0016 ± 0.0041` | `[-0.0043, +0.0016]` | `-0.39` | `0.4375` |
| `spelling` (`n=6`) | `p1_steer_a1_net` | `+1.2932 ± 0.8261` * | `[+0.7321, +1.9334]` | `+1.57` | `0.0312` |
| `context` (`n=4`) | `q1_patch_net` | `-0.0068 ± 0.0137` | `[-0.0193, +0.0028]` | `-0.49` | `0.6250` |
| `context` (`n=4`) | `q1_steer_a1_net` | `+0.7062 ± 0.8807` | `[-0.0365, +1.3625]` | `+0.80` | `0.2500` |
| `context` (`n=4`) | `p1_patch_net` | `-0.0014 ± 0.0065` | `[-0.0072, +0.0042]` | `-0.21` | `0.6250` |
| `context` (`n=4`) | `p1_steer_a1_net` | `+0.8691 ± 1.0853` * | `[+0.2229, +1.9380]` | `+0.80` | `0.1250` |

#### Contrast: `7C_S1_Swaps_k5`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `w1_mlp_minus_upstream` | `+0.1094 ± 0.2337` * | `[+0.0094, +0.2182]` | `+0.47` | `0.1454` |
| `all` (`n=18`) | `wk_mlp_minus_upstream` | `-0.0058 ± 0.1417` | `[-0.0722, +0.0558]` | `-0.04` | `0.7337` |
| `all` (`n=18`) | `endpoint_mlp_minus_upstream` | `+0.0296 ± 0.0697` | `[-0.0024, +0.0608]` | `+0.42` | `0.0730` |
| `taxonomic` (`n=8`) | `w1_mlp_minus_upstream` | `+0.2831 ± 0.2416` * | `[+0.1277, +0.4402]` | `+1.17` | `0.0234` |
| `taxonomic` (`n=8`) | `wk_mlp_minus_upstream` | `-0.0319 ± 0.1502` | `[-0.1396, +0.0507]` | `-0.21` | `0.8438` |
| `taxonomic` (`n=8`) | `endpoint_mlp_minus_upstream` | `+0.0322 ± 0.0534` | `[-0.0008, +0.0668]` | `+0.60` | `0.1875` |
| `spelling` (`n=6`) | `w1_mlp_minus_upstream` | `-0.0567 ± 0.1095` | `[-0.1382, +0.0213]` | `-0.52` | `0.3125` |
| `spelling` (`n=6`) | `wk_mlp_minus_upstream` | `+0.0119 ± 0.1824` | `[-0.1145, +0.1423]` | `+0.07` | `1.0000` |
| `spelling` (`n=6`) | `endpoint_mlp_minus_upstream` | `+0.0112 ± 0.0773` | `[-0.0500, +0.0616]` | `+0.14` | `0.5625` |
| `context` (`n=4`) | `w1_mlp_minus_upstream` | `+0.0113 ± 0.0694` | `[-0.0427, +0.0678]` | `+0.16` | `0.8750` |
| `context` (`n=4`) | `wk_mlp_minus_upstream` | `+0.0198 ± 0.0486` | `[-0.0189, +0.0576]` | `+0.41` | `0.3750` |
| `context` (`n=4`) | `endpoint_mlp_minus_upstream` | `+0.0522 ± 0.0977` | `[-0.0317, +0.1360]` | `+0.53` | `0.6250` |

### 10.8 `track2_level7_pythia_160m_v3_1`

#### Contrast: `7A_q1_pure_attr_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `-0.7514 ± 0.4225` * | `[-0.9537, -0.5708]` | `-1.78` | `0.0000` |
| `all` (`n=18`) | `q1_mean_net` | `-0.4398 ± 0.2389` * | `[-0.5455, -0.3316]` | `-1.84` | `0.0000` |
| `all` (`n=18`) | `p1_zero_net` | `+0.1031 ± 0.1516` * | `[+0.0413, +0.1767]` | `+0.68` | `0.0090` |
| `all` (`n=18`) | `p1_mean_net` | `+0.0424 ± 0.0915` * | `[+0.0046, +0.0866]` | `+0.46` | `0.0737` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `-0.6890 ± 0.5059` * | `[-1.0387, -0.3877]` | `-1.36` | `0.0078` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `-0.3592 ± 0.2506` * | `[-0.5203, -0.1986]` | `-1.43` | `0.0078` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `+0.0766 ± 0.1223` * | `[+0.0143, +0.1669]` | `+0.63` | `0.0781` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `+0.0247 ± 0.0523` | `[-0.0111, +0.0553]` | `+0.47` | `0.2500` |
| `spelling` (`n=6`) | `q1_zero_net` | `-0.8558 ± 0.4593` * | `[-1.1895, -0.5301]` | `-1.86` | `0.0312` |
| `spelling` (`n=6`) | `q1_mean_net` | `-0.4956 ± 0.2365` * | `[-0.6783, -0.3337]` | `-2.10` | `0.0312` |
| `spelling` (`n=6`) | `p1_zero_net` | `+0.1441 ± 0.2119` * | `[+0.0184, +0.3183]` | `+0.68` | `0.1562` |
| `spelling` (`n=6`) | `p1_mean_net` | `+0.0657 ± 0.1346` | `[-0.0210, +0.1758]` | `+0.49` | `0.2188` |
| `context` (`n=4`) | `q1_zero_net` | `-0.7194 ± 0.1708` * | `[-0.8517, -0.5800]` | `-4.21` | `0.1250` |
| `context` (`n=4`) | `q1_mean_net` | `-0.5171 ± 0.2281` * | `[-0.6670, -0.3003]` | `-2.27` | `0.1250` |
| `context` (`n=4`) | `p1_zero_net` | `+0.0944 ± 0.1230` | `[-0.0008, +0.1908]` | `+0.77` | `0.3750` |
| `context` (`n=4`) | `p1_mean_net` | `+0.0428 ± 0.0946` | `[-0.0273, +0.1315]` | `+0.45` | `0.6250` |

#### Contrast: `7A_p1_pretrain_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `+0.0040 ± 0.0464` | `[-0.0170, +0.0240]` | `+0.09` | `0.5226` |
| `all` (`n=18`) | `q1_mean_net` | `-0.0003 ± 0.0899` | `[-0.0422, +0.0385]` | `-0.00` | `0.8650` |
| `all` (`n=18`) | `p1_zero_net` | `-0.0184 ± 0.0491` | `[-0.0419, +0.0028]` | `-0.37` | `0.1815` |
| `all` (`n=18`) | `p1_mean_net` | `-0.0153 ± 0.0901` | `[-0.0565, +0.0256]` | `-0.17` | `0.2837` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `+0.0131 ± 0.0355` | `[-0.0104, +0.0354]` | `+0.37` | `0.3125` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `+0.0231 ± 0.0612` | `[-0.0120, +0.0659]` | `+0.38` | `0.3828` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `-0.0056 ± 0.0411` | `[-0.0332, +0.0194]` | `-0.14` | `0.6406` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `-0.0063 ± 0.1065` | `[-0.0838, +0.0583]` | `-0.06` | `0.6406` |
| `spelling` (`n=6`) | `q1_zero_net` | `+0.0225 ± 0.0465` | `[-0.0129, +0.0560]` | `+0.48` | `0.3125` |
| `spelling` (`n=6`) | `q1_mean_net` | `+0.0057 ± 0.1314` | `[-0.1002, +0.0898]` | `+0.04` | `0.6875` |
| `spelling` (`n=6`) | `p1_zero_net` | `-0.0071 ± 0.0299` | `[-0.0285, +0.0149]` | `-0.24` | `0.5625` |
| `spelling` (`n=6`) | `p1_mean_net` | `-0.0095 ± 0.0885` | `[-0.0643, +0.0660]` | `-0.11` | `0.4375` |
| `context` (`n=4`) | `q1_zero_net` | `-0.0417 ± 0.0444` * | `[-0.0855, -0.0149]` | `-0.94` | `0.1250` |
| `context` (`n=4`) | `q1_mean_net` | `-0.0560 ± 0.0512` * | `[-0.0992, -0.0171]` | `-1.09` | `0.1250` |
| `context` (`n=4`) | `p1_zero_net` | `-0.0608 ± 0.0716` | `[-0.1217, +0.0001]` | `-0.85` | `0.3750` |
| `context` (`n=4`) | `p1_mean_net` | `-0.0419 ± 0.0727` * | `[-0.1134, -0.0015]` | `-0.58` | `0.1250` |

#### Contrast: `7B_gate_upstream_q1_pure_attr_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_patch_net` | `-0.0026 ± 0.0680` | `[-0.0346, +0.0268]` | `-0.04` | `1.0000` |
| `all` (`n=18`) | `q1_steer_a1_net` | `+0.1107 ± 0.1823` * | `[+0.0402, +0.2038]` | `+0.61` | `0.0056` |
| `all` (`n=18`) | `p1_patch_net` | `-0.0102 ± 0.0102` * | `[-0.0153, -0.0062]` | `-1.00` | `0.0000` |
| `all` (`n=18`) | `p1_steer_a1_net` | `+0.0184 ± 0.0825` | `[-0.0087, +0.0609]` | `+0.22` | `0.6397` |
| `taxonomic` (`n=8`) | `q1_patch_net` | `-0.0021 ± 0.0696` | `[-0.0489, +0.0406]` | `-0.03` | `0.9453` |
| `taxonomic` (`n=8`) | `q1_steer_a1_net` | `+0.1023 ± 0.0820` * | `[+0.0528, +0.1585]` | `+1.25` | `0.0156` |
| `taxonomic` (`n=8`) | `p1_patch_net` | `-0.0094 ± 0.0093` * | `[-0.0161, -0.0042]` | `-1.01` | `0.0078` |
| `taxonomic` (`n=8`) | `p1_steer_a1_net` | `+0.0005 ± 0.0197` | `[-0.0131, +0.0120]` | `+0.03` | `0.7422` |
| `spelling` (`n=6`) | `q1_patch_net` | `-0.0087 ± 0.0634` | `[-0.0549, +0.0362]` | `-0.14` | `0.8438` |
| `spelling` (`n=6`) | `q1_steer_a1_net` | `+0.2054 ± 0.2758` * | `[+0.0351, +0.4300]` | `+0.74` | `0.0938` |
| `spelling` (`n=6`) | `p1_patch_net` | `-0.0154 ± 0.0129` * | `[-0.0262, -0.0077]` | `-1.19` | `0.0312` |
| `spelling` (`n=6`) | `p1_steer_a1_net` | `+0.0589 ± 0.1362` | `[-0.0068, +0.1725]` | `+0.43` | `0.4375` |
| `context` (`n=4`) | `q1_patch_net` | `+0.0054 ± 0.0896` | `[-0.0849, +0.0552]` | `+0.06` | `0.8750` |
| `context` (`n=4`) | `q1_steer_a1_net` | `-0.0148 ± 0.0828` | `[-0.0750, +0.0569]` | `-0.18` | `0.8750` |
| `context` (`n=4`) | `p1_patch_net` | `-0.0041 ± 0.0020` * | `[-0.0057, -0.0025]` | `-2.05` | `0.1250` |
| `context` (`n=4`) | `p1_steer_a1_net` | `-0.0065 ± 0.0426` | `[-0.0411, +0.0284]` | `-0.15` | `0.8750` |

#### Contrast: `7B_gate_upstream_p1_pretrain_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_patch_net` | `+0.0008 ± 0.0095` | `[-0.0033, +0.0052]` | `+0.08` | `0.8986` |
| `all` (`n=18`) | `q1_steer_a1_net` | `+0.2032 ± 0.5330` | `[-0.0252, +0.4578]` | `+0.38` | `0.0665` |
| `all` (`n=18`) | `p1_patch_net` | `+0.0038 ± 0.0138` | `[-0.0024, +0.0101]` | `+0.28` | `0.2645` |
| `all` (`n=18`) | `p1_steer_a1_net` | `+0.8124 ± 0.6145` * | `[+0.5565, +1.1073]` | `+1.32` | `0.0000` |
| `taxonomic` (`n=8`) | `q1_patch_net` | `-0.0001 ± 0.0076` | `[-0.0050, +0.0047]` | `-0.02` | `0.8438` |
| `taxonomic` (`n=8`) | `q1_steer_a1_net` | `+0.2791 ± 0.6855` | `[-0.1466, +0.7622]` | `+0.41` | `0.1484` |
| `taxonomic` (`n=8`) | `p1_patch_net` | `+0.0065 ± 0.0181` | `[-0.0057, +0.0178]` | `+0.36` | `0.1953` |
| `taxonomic` (`n=8`) | `p1_steer_a1_net` | `+0.8129 ± 0.4458` * | `[+0.5459, +1.1165]` | `+1.82` | `0.0078` |
| `spelling` (`n=6`) | `q1_patch_net` | `-0.0013 ± 0.0112` | `[-0.0082, +0.0080]` | `-0.12` | `0.5625` |
| `spelling` (`n=6`) | `q1_steer_a1_net` | `+0.0211 ± 0.3609` | `[-0.2492, +0.2623]` | `+0.06` | `1.0000` |
| `spelling` (`n=6`) | `p1_patch_net` | `+0.0039 ± 0.0122` | `[-0.0045, +0.0133]` | `+0.32` | `0.6875` |
| `spelling` (`n=6`) | `p1_steer_a1_net` | `+0.8936 ± 0.8595` * | `[+0.3679, +1.5959]` | `+1.04` | `0.0312` |
| `context` (`n=4`) | `q1_patch_net` | `+0.0058 ± 0.0113` | `[-0.0015, +0.0167]` | `+0.52` | `0.3750` |
| `context` (`n=4`) | `q1_steer_a1_net` | `+0.3249 ± 0.4414` | `[-0.0383, +0.7527]` | `+0.74` | `0.2500` |
| `context` (`n=4`) | `p1_patch_net` | `-0.0018 ± 0.0025` | `[-0.0043, +0.0001]` | `-0.69` | `0.2500` |
| `context` (`n=4`) | `p1_steer_a1_net` | `+0.6895 ± 0.6412` * | `[+0.1797, +1.1993]` | `+1.08` | `0.1250` |

#### Contrast: `7C_S1_Swaps_k5`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `w1_mlp_minus_upstream` | `+0.0359 ± 0.0850` | `[-0.0022, +0.0749]` | `+0.42` | `0.0524` |
| `all` (`n=18`) | `wk_mlp_minus_upstream` | `-0.0078 ± 0.0967` | `[-0.0514, +0.0377]` | `-0.08` | `0.6397` |
| `all` (`n=18`) | `endpoint_mlp_minus_upstream` | `-0.0137 ± 0.0753` | `[-0.0493, +0.0193]` | `-0.18` | `0.5791` |
| `taxonomic` (`n=8`) | `w1_mlp_minus_upstream` | `+0.0815 ± 0.0868` * | `[+0.0279, +0.1397]` | `+0.94` | `0.0391` |
| `taxonomic` (`n=8`) | `wk_mlp_minus_upstream` | `-0.0478 ± 0.0788` * | `[-0.1028, -0.0051]` | `-0.61` | `0.1094` |
| `taxonomic` (`n=8`) | `endpoint_mlp_minus_upstream` | `-0.0255 ± 0.0844` | `[-0.0807, +0.0270]` | `-0.30` | `0.4688` |
| `spelling` (`n=6`) | `w1_mlp_minus_upstream` | `-0.0168 ± 0.0767` | `[-0.0797, +0.0290]` | `-0.22` | `1.0000` |
| `spelling` (`n=6`) | `wk_mlp_minus_upstream` | `-0.0134 ± 0.0775` | `[-0.0694, +0.0427]` | `-0.17` | `0.8438` |
| `spelling` (`n=6`) | `endpoint_mlp_minus_upstream` | `-0.0214 ± 0.0818` | `[-0.0810, +0.0356]` | `-0.26` | `0.5625` |
| `context` (`n=4`) | `w1_mlp_minus_upstream` | `+0.0236 ± 0.0470` | `[-0.0156, +0.0628]` | `+0.50` | `0.6250` |
| `context` (`n=4`) | `wk_mlp_minus_upstream` | `+0.0808 ± 0.1171` | `[-0.0097, +0.1761]` | `+0.69` | `0.3750` |
| `context` (`n=4`) | `endpoint_mlp_minus_upstream` | `+0.0215 ± 0.0473` | `[-0.0142, +0.0617]` | `+0.46` | `0.3750` |

### 10.9 `stage4a_pythia160m_v3_1`

#### Contrast: `FC - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0397 ± 0.1226` | `[-0.0993, +0.0111]` | `-0.32` | `0.2645` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0104 ± 0.0960` | `[-0.0321, +0.0530]` | `+0.11` | `0.7019` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0132 ± 0.1329` | `[-0.0481, +0.0734]` | `+0.10` | `0.7987` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0045 ± 0.0744` | `[-0.0383, +0.0283]` | `-0.06` | `1.0000` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0284 ± 0.3869` | `[-0.1260, +0.2192]` | `+0.07` | `0.7660` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.0196 ± 0.3565` | `[-0.1816, +0.1439]` | `-0.05` | `0.8986` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0592 ± 0.3203` | `[-0.2071, +0.0846]` | `-0.18` | `0.7019` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0118 ± 0.0484` | `[-0.0414, +0.0208]` | `-0.24` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0364 ± 0.1112` | `[-0.0348, +0.1095]` | `+0.33` | `0.4609` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.1004 ± 0.1150` * | `[+0.0314, +0.1784]` | `+0.87` | `0.0391` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0025 ± 0.0813` | `[-0.0527, +0.0534]` | `+0.03` | `0.7422` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0603 ± 0.5496` | `[-0.2426, +0.4532]` | `+0.11` | `0.8438` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.0639 ± 0.4194` | `[-0.3356, +0.2088]` | `-0.15` | `0.7422` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0431 ± 0.3335` | `[-0.2650, +0.1690]` | `-0.13` | `0.9453` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0236 ± 0.0815` | `[-0.0331, +0.0845]` | `+0.29` | `0.6875` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0024 ± 0.0969` | `[-0.0679, +0.0699]` | `+0.02` | `0.8438` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `-0.0248 ± 0.0732` | `[-0.0791, +0.0282]` | `-0.34` | `0.4375` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0228 ± 0.0751` | `[-0.0797, +0.0304]` | `-0.30` | `0.5625` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0251 ± 0.1836` | `[-0.0928, +0.1749]` | `+0.14` | `0.8438` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.0084 ± 0.2287` | `[-0.1600, +0.1647]` | `+0.04` | `0.8438` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.1334 ± 0.4064` | `[-0.4347, +0.1460]` | `-0.33` | `0.5625` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.1905 ± 0.1679` * | `[-0.3384, -0.0357]` | `-1.13` | `0.2500` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0295 ± 0.0610` | `[-0.0873, +0.0208]` | `-0.48` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.1044 ± 0.1364` * | `[-0.2423, -0.0174]` | `-0.77` | `0.1250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0091 ± 0.0743` | `[-0.0631, +0.0688]` | `+0.12` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0305 ± 0.2831` | `[-0.2856, +0.2096]` | `-0.11` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.0273 ± 0.4615` | `[-0.3697, +0.4243]` | `+0.06` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `+0.0198 ± 0.1631` | `[-0.1340, +0.1564]` | `+0.12` | `0.6250` |

#### Contrast: `FC - UF`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0045 ± 0.1395` | `[-0.0574, +0.0670]` | `+0.03` | `0.9323` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0018 ± 0.1152` | `[-0.0528, +0.0509]` | `-0.02` | `0.8986` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0298 ± 0.1239` | `[-0.0166, +0.0928]` | `+0.24` | `0.6095` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0138 ± 0.0752` | `[-0.0216, +0.0459]` | `+0.18` | `0.3038` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0073 ± 0.4106` | `[-0.1558, +0.2127]` | `+0.02` | `0.5798` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.0366 ± 0.5494` | `[-0.2777, +0.2200]` | `-0.07` | `0.7660` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0018 ± 0.4759` | `[-0.2205, +0.2119]` | `+0.00` | `1.0000` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0068 ± 0.0502` | `[-0.0215, +0.0421]` | `+0.14` | `0.8438` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0411 ± 0.1314` | `[-0.0401, +0.1297]` | `+0.31` | `0.4609` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0743 ± 0.1714` | `[-0.0139, +0.1983]` | `+0.43` | `0.1953` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0069 ± 0.0967` | `[-0.0593, +0.0652]` | `+0.07` | `0.7422` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0551 ± 0.5906` | `[-0.2694, +0.4825]` | `+0.09` | `0.7422` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.1311 ± 0.4105` | `[-0.4061, +0.1186]` | `-0.32` | `0.6406` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `+0.0198 ± 0.4479` | `[-0.2642, +0.3225]` | `+0.04` | `1.0000` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.1067 ± 0.1485` * | `[+0.0016, +0.2202]` | `+0.72` | `0.1562` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `-0.0020 ± 0.0831` | `[-0.0619, +0.0567]` | `-0.02` | `1.0000` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0243 ± 0.0467` | `[-0.0096, +0.0584]` | `+0.52` | `0.4375` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0241 ± 0.0474` | `[-0.0091, +0.0588]` | `+0.51` | `0.5625` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0686 ± 0.1839` | `[-0.2025, +0.0611]` | `-0.37` | `0.5625` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.1208 ± 0.7853` | `[-0.4455, +0.6808]` | `+0.15` | `0.6875` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0755 ± 0.6452` | `[-0.5684, +0.3491]` | `-0.12` | `1.0000` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.1535 ± 0.1156` * | `[-0.2597, -0.0619]` | `-1.33` | `0.1250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0873 ± 0.0937` * | `[-0.1713, -0.0062]` | `-0.93` | `0.2500` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0510 ± 0.0265` * | `[-0.0774, -0.0309]` | `-1.92` | `0.1250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0123 ± 0.0784` | `[-0.0640, +0.0634]` | `+0.16` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `+0.0257 ± 0.2590` | `[-0.1894, +0.2248]` | `+0.10` | `1.0000` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.0836 ± 0.4614` | `[-0.4280, +0.3578]` | `-0.18` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `+0.0818 ± 0.3162` | `[-0.1433, +0.3928]` | `+0.26` | `1.0000` |

#### Contrast: `CS - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0138 ± 0.1220` | `[-0.0717, +0.0384]` | `-0.11` | `0.7337` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0325 ± 0.1050` | `[-0.0176, +0.0764]` | `+0.31` | `0.0483` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `-0.0103 ± 0.0742` | `[-0.0444, +0.0225]` | `-0.14` | `0.7987` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0343 ± 0.1593` | `[-0.1084, +0.0338]` | `-0.22` | `0.7019` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0023 ± 0.3400` | `[-0.1588, +0.1485]` | `-0.01` | `1.0000` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0092 ± 0.3550` | `[-0.1444, +0.1733]` | `+0.03` | `0.9323` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0474 ± 0.3976` | `[-0.2324, +0.1306]` | `-0.12` | `0.7337` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0081 ± 0.0406` | `[-0.0304, +0.0209]` | `-0.20` | `0.2500` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0159 ± 0.0366` | `[-0.0069, +0.0401]` | `+0.43` | `0.3828` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0005 ± 0.0720` | `[-0.0472, +0.0450]` | `-0.01` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0338 ± 0.1221` | `[-0.1086, +0.0482]` | `-0.28` | `0.3828` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0428 ± 0.2935` | `[-0.2323, +0.1456]` | `-0.15` | `0.7422` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.0205 ± 0.3093` | `[-0.2061, +0.1906]` | `-0.07` | `0.8438` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.1285 ± 0.4708` | `[-0.4481, +0.1626]` | `-0.27` | `0.5469` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0241 ± 0.1492` | `[-0.0892, +0.1227]` | `+0.16` | `0.6875` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0475 ± 0.1799` | `[-0.1041, +0.1511]` | `+0.26` | `0.4375` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `-0.0218 ± 0.0709` | `[-0.0764, +0.0259]` | `-0.31` | `0.6875` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0221 ± 0.2027` | `[-0.1893, +0.0824]` | `-0.11` | `0.5625` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0018 ± 0.5023` | `[-0.3704, +0.3678]` | `+0.00` | `1.0000` |
| `spelling` (`n=6`) | `Q1_endpoint` | `-0.0112 ± 0.4339` | `[-0.3306, +0.2968]` | `-0.03` | `1.0000` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0145 ± 0.3106` | `[-0.2187, +0.2309]` | `-0.05` | `0.6875` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0823 ± 0.1849` | `[-0.2407, +0.0562]` | `-0.44` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0435 ± 0.0637` | `[-0.0103, +0.0972]` | `+0.68` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0127 ± 0.1008` | `[-0.0995, +0.0625]` | `-0.13` | `1.0000` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0535 ± 0.1993` | `[-0.2127, +0.1057]` | `-0.27` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `+0.0727 ± 0.1473` | `[-0.0359, +0.2041]` | `+0.49` | `0.3750` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.0994 ± 0.4040` | `[-0.1607, +0.4893]` | `+0.25` | `1.0000` |
| `context` (`n=4`) | `Q1_sibling` | `+0.0656 ± 0.4257` | `[-0.3223, +0.3562]` | `+0.15` | `0.8750` |

#### Contrast: `7A_q1_pure_attr_k10_FC_minus_MK_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `-0.0249 ± 0.0999` | `[-0.0716, +0.0188]` | `-0.25` | `0.4171` |
| `all` (`n=18`) | `q1_mean_net` | `-0.0450 ± 0.0900` * | `[-0.0852, -0.0043]` | `-0.50` | `0.0737` |
| `all` (`n=18`) | `p1_zero_net` | `-0.0061 ± 0.0275` | `[-0.0182, +0.0067]` | `-0.22` | `0.3466` |
| `all` (`n=18`) | `p1_mean_net` | `+0.0083 ± 0.0270` | `[-0.0032, +0.0208]` | `+0.31` | `0.2645` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `-0.0269 ± 0.0824` | `[-0.0799, +0.0267]` | `-0.33` | `0.5469` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `-0.0626 ± 0.0975` | `[-0.1223, +0.0018]` | `-0.64` | `0.1484` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `+0.0020 ± 0.0288` | `[-0.0153, +0.0216]` | `+0.07` | `0.9453` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `+0.0085 ± 0.0101` * | `[+0.0026, +0.0154]` | `+0.84` | `0.0391` |
| `spelling` (`n=6`) | `q1_zero_net` | `+0.0224 ± 0.0808` | `[-0.0343, +0.0850]` | `+0.28` | `0.6875` |
| `spelling` (`n=6`) | `q1_mean_net` | `-0.0301 ± 0.0970` | `[-0.1064, +0.0444]` | `-0.31` | `0.3125` |
| `spelling` (`n=6`) | `p1_zero_net` | `-0.0043 ± 0.0289` | `[-0.0267, +0.0156]` | `-0.15` | `1.0000` |
| `spelling` (`n=6`) | `p1_mean_net` | `+0.0285 ± 0.0326` * | `[+0.0049, +0.0519]` | `+0.87` | `0.0938` |
| `context` (`n=4`) | `q1_zero_net` | `-0.0920 ± 0.1392` | `[-0.2123, +0.0284]` | `-0.66` | `0.6250` |
| `context` (`n=4`) | `q1_mean_net` | `-0.0322 ± 0.0810` | `[-0.1007, +0.0362]` | `-0.40` | `0.6250` |
| `context` (`n=4`) | `p1_zero_net` | `-0.0249 ± 0.0179` * | `[-0.0417, -0.0115]` | `-1.39` | `0.1250` |
| `context` (`n=4`) | `p1_mean_net` | `-0.0226 ± 0.0060` * | `[-0.0274, -0.0177]` | `-3.77` | `0.1250` |

#### Contrast: `7B_masked_q1_pure_attr_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_patch_net` | `-0.0436 ± 0.0425` * | `[-0.0632, -0.0255]` | `-1.03` | `0.0001` |
| `all` (`n=18`) | `q1_steer_a1_net` | `+0.1080 ± 0.1685` * | `[+0.0406, +0.1930]` | `+0.64` | `0.0090` |
| `all` (`n=18`) | `p1_patch_net` | `-0.0003 ± 0.0128` | `[-0.0057, +0.0057]` | `-0.03` | `0.4171` |
| `all` (`n=18`) | `p1_steer_a1_net` | `+0.0130 ± 0.0766` | `[-0.0152, +0.0526]` | `+0.17` | `0.9661` |
| `taxonomic` (`n=8`) | `q1_patch_net` | `-0.0475 ± 0.0470` * | `[-0.0801, -0.0197]` | `-1.01` | `0.0234` |
| `taxonomic` (`n=8`) | `q1_steer_a1_net` | `+0.0979 ± 0.0912` * | `[+0.0419, +0.1594]` | `+1.07` | `0.0156` |
| `taxonomic` (`n=8`) | `p1_patch_net` | `-0.0012 ± 0.0126` | `[-0.0079, +0.0080]` | `-0.10` | `0.1953` |
| `taxonomic` (`n=8`) | `p1_steer_a1_net` | `-0.0013 ± 0.0305` | `[-0.0217, +0.0170]` | `-0.04` | `0.9453` |
| `spelling` (`n=6`) | `q1_patch_net` | `-0.0456 ± 0.0450` * | `[-0.0828, -0.0199]` | `-1.01` | `0.0312` |
| `spelling` (`n=6`) | `q1_steer_a1_net` | `+0.1931 ± 0.2462` * | `[+0.0386, +0.3958]` | `+0.78` | `0.0938` |
| `spelling` (`n=6`) | `p1_patch_net` | `-0.0017 ± 0.0119` | `[-0.0102, +0.0072]` | `-0.14` | `0.8438` |
| `spelling` (`n=6`) | `p1_steer_a1_net` | `+0.0376 ± 0.1276` | `[-0.0338, +0.1434]` | `+0.29` | `0.8438` |
| `context` (`n=4`) | `q1_patch_net` | `-0.0328 ± 0.0386` | `[-0.0640, +0.0052]` | `-0.85` | `0.2500` |
| `context` (`n=4`) | `q1_steer_a1_net` | `+0.0006 ± 0.1012` | `[-0.0663, +0.1006]` | `+0.01` | `0.8750` |
| `context` (`n=4`) | `p1_patch_net` | `+0.0034 ± 0.0173` | `[-0.0086, +0.0195]` | `+0.20` | `1.0000` |
| `context` (`n=4`) | `p1_steer_a1_net` | `+0.0045 ± 0.0457` | `[-0.0282, +0.0461]` | `+0.10` | `1.0000` |

#### Contrast: `7A_p1_pretrain_k10_FC_minus_MK_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `+0.0049 ± 0.0245` | `[-0.0058, +0.0160]` | `+0.20` | `0.3927` |
| `all` (`n=18`) | `q1_mean_net` | `+0.0031 ± 0.0254` | `[-0.0083, +0.0145]` | `+0.12` | `0.6397` |
| `all` (`n=18`) | `p1_zero_net` | `-0.0103 ± 0.0328` | `[-0.0270, +0.0019]` | `-0.32` | `0.2121` |
| `all` (`n=18`) | `p1_mean_net` | `-0.0168 ± 0.0412` * | `[-0.0379, -0.0020]` | `-0.41` | `0.0737` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `+0.0110 ± 0.0206` | `[-0.0028, +0.0235]` | `+0.54` | `0.1094` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `+0.0037 ± 0.0279` | `[-0.0154, +0.0204]` | `+0.13` | `0.7422` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `-0.0148 ± 0.0468` | `[-0.0482, +0.0077]` | `-0.32` | `0.8438` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `-0.0245 ± 0.0596` | `[-0.0678, +0.0055]` | `-0.41` | `0.3828` |
| `spelling` (`n=6`) | `q1_zero_net` | `+0.0110 ± 0.0291` | `[-0.0085, +0.0338]` | `+0.38` | `0.5625` |
| `spelling` (`n=6`) | `q1_mean_net` | `+0.0129 ± 0.0277` | `[-0.0077, +0.0334]` | `+0.46` | `0.5625` |
| `spelling` (`n=6`) | `p1_zero_net` | `-0.0108 ± 0.0164` * | `[-0.0236, -0.0001]` | `-0.66` | `0.2188` |
| `spelling` (`n=6`) | `p1_mean_net` | `-0.0069 ± 0.0237` | `[-0.0241, +0.0103]` | `-0.29` | `0.5625` |
| `context` (`n=4`) | `q1_zero_net` | `-0.0164 ± 0.0145` * | `[-0.0288, -0.0044]` | `-1.13` | `0.2500` |
| `context` (`n=4`) | `q1_mean_net` | `-0.0131 ± 0.0047` * | `[-0.0174, -0.0095]` | `-2.79` | `0.1250` |
| `context` (`n=4`) | `p1_zero_net` | `-0.0008 ± 0.0187` | `[-0.0130, +0.0180]` | `-0.04` | `0.8750` |
| `context` (`n=4`) | `p1_mean_net` | `-0.0164 ± 0.0066` * | `[-0.0224, -0.0115]` | `-2.50` | `0.1250` |

#### Contrast: `7B_masked_p1_pretrain_k10_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_patch_net` | `-0.0024 ± 0.0143` | `[-0.0085, +0.0042]` | `-0.17` | `0.4171` |
| `all` (`n=18`) | `q1_steer_a1_net` | `+0.1455 ± 0.5400` | `[-0.0823, +0.4044]` | `+0.27` | `0.2837` |
| `all` (`n=18`) | `p1_patch_net` | `+0.0062 ± 0.0265` | `[-0.0050, +0.0190]` | `+0.24` | `0.1674` |
| `all` (`n=18`) | `p1_steer_a1_net` | `+0.8510 ± 0.6285` * | `[+0.5895, +1.1514]` | `+1.35` | `0.0000` |
| `taxonomic` (`n=8`) | `q1_patch_net` | `-0.0057 ± 0.0102` | `[-0.0115, +0.0016]` | `-0.56` | `0.1484` |
| `taxonomic` (`n=8`) | `q1_steer_a1_net` | `+0.2227 ± 0.6826` | `[-0.1905, +0.7043]` | `+0.33` | `0.2500` |
| `taxonomic` (`n=8`) | `p1_patch_net` | `+0.0102 ± 0.0315` | `[-0.0049, +0.0331]` | `+0.32` | `0.7422` |
| `taxonomic` (`n=8`) | `p1_steer_a1_net` | `+0.8570 ± 0.4701` * | `[+0.5696, +1.1739]` | `+1.82` | `0.0078` |
| `spelling` (`n=6`) | `q1_patch_net` | `-0.0037 ± 0.0168` | `[-0.0171, +0.0078]` | `-0.22` | `0.6875` |
| `spelling` (`n=6`) | `q1_steer_a1_net` | `-0.0963 ± 0.3492` | `[-0.3377, +0.1623]` | `-0.28` | `0.5625` |
| `spelling` (`n=6`) | `p1_patch_net` | `+0.0120 ± 0.0167` * | `[+0.0027, +0.0254]` | `+0.72` | `0.0625` |
| `spelling` (`n=6`) | `p1_steer_a1_net` | `+0.9367 ± 0.8898` * | `[+0.3751, +1.6350]` | `+1.05` | `0.0312` |
| `context` (`n=4`) | `q1_patch_net` | `+0.0061 ± 0.0176` | `[-0.0068, +0.0236]` | `+0.35` | `0.6250` |
| `context` (`n=4`) | `q1_steer_a1_net` | `+0.3539 ± 0.4139` * | `[+0.0436, +0.7089]` | `+0.86` | `0.2500` |
| `context` (`n=4`) | `p1_patch_net` | `-0.0104 ± 0.0267` | `[-0.0363, +0.0059]` | `-0.39` | `1.0000` |
| `context` (`n=4`) | `p1_steer_a1_net` | `+0.7106 ± 0.6015` * | `[+0.2314, +1.1899]` | `+1.18` | `0.1250` |

### 10.10 `stage4a_smollm2_360m_v4_1`

#### Contrast: `FC - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0344 ± 0.1142` | `[-0.0097, +0.0906]` | `+0.30` | `0.3466` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0140 ± 0.1827` | `[-0.0716, +0.0942]` | `+0.08` | `0.5798` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0300 ± 0.0826` | `[-0.0088, +0.0663]` | `+0.36` | `0.1439` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0030 ± 0.0430` | `[-0.0224, +0.0163]` | `-0.07` | `0.7987` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0392 ± 0.2848` | `[-0.1689, +0.0859]` | `-0.14` | `0.4951` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0289 ± 0.4839` | `[-0.1806, +0.2532]` | `+0.06` | `1.0000` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0666 ± 0.4745` | `[-0.2851, +0.1429]` | `-0.14` | `0.3927` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0346 ± 0.0593` | `[-0.0022, +0.0743]` | `+0.58` | `0.1484` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0042 ± 0.2486` | `[-0.1716, +0.1503]` | `-0.02` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0506 ± 0.0614` * | `[+0.0149, +0.0919]` | `+0.82` | `0.0312` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0188 ± 0.0322` | `[-0.0011, +0.0401]` | `+0.58` | `0.2500` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0916 ± 0.3097` | `[-0.1151, +0.2868]` | `+0.30` | `0.3828` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0678 ± 0.4684` | `[-0.2063, +0.3828]` | `+0.14` | `1.0000` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.1831 ± 0.2661` * | `[-0.3606, -0.0232]` | `-0.69` | `0.1484` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0521 ± 0.1937` | `[-0.0647, +0.2074]` | `+0.27` | `1.0000` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0429 ± 0.1499` | `[-0.0653, +0.1487]` | `+0.29` | `0.4375` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0055 ± 0.1113` | `[-0.0823, +0.0787]` | `+0.05` | `0.8438` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0223 ± 0.0481` | `[-0.0569, +0.0159]` | `-0.46` | `0.3125` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.1867 ± 0.2871` * | `[-0.4185, -0.0052]` | `-0.65` | `0.2188` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.2071 ± 0.5887` | `[-0.2847, +0.5888]` | `+0.35` | `0.3125` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.2902 ± 0.4932` | `[-0.0659, +0.6399]` | `+0.59` | `0.3125` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0073 ± 0.0393` | `[-0.0243, +0.0389]` | `+0.19` | `1.0000` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0071 ± 0.0696` | `[-0.0496, +0.0702]` | `+0.10` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0253 ± 0.0829` | `[-0.0249, +0.1084]` | `+0.30` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0174 ± 0.0436` | `[-0.0566, +0.0138]` | `-0.40` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0795 ± 0.0853` * | `[-0.1484, -0.0107]` | `-0.93` | `0.2500` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.3163 ± 0.1035` * | `[-0.3846, -0.2122]` | `-3.06` | `0.1250` |
| `context` (`n=4`) | `Q1_sibling` | `-0.3686 ± 0.5414` | `[-0.9114, +0.0044]` | `-0.68` | `0.2500` |

#### Contrast: `FC - UF`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0272 ± 0.1094` | `[-0.0166, +0.0807]` | `+0.25` | `0.3927` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0095 ± 0.1900` | `[-0.0800, +0.0934]` | `+0.05` | `0.6397` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0348 ± 0.0602` * | `[+0.0077, +0.0615]` | `+0.58` | `0.0335` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0123 ± 0.0541` | `[-0.0111, +0.0367]` | `+0.23` | `0.4423` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0140 ± 0.2363` | `[-0.1144, +0.0976]` | `-0.06` | `0.6397` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.1060 ± 0.7370` | `[-0.2246, +0.4385]` | `+0.14` | `0.3927` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0094 ± 0.4720` | `[-0.2001, +0.2214]` | `+0.02` | `1.0000` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0183 ± 0.0422` | `[-0.0097, +0.0452]` | `+0.43` | `0.2500` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0032 ± 0.2427` | `[-0.1679, +0.1457]` | `-0.01` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0326 ± 0.0643` | `[-0.0053, +0.0752]` | `+0.51` | `0.3125` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0152 ± 0.0448` | `[-0.0140, +0.0425]` | `+0.34` | `0.3125` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0701 ± 0.2897` | `[-0.1097, +0.2616]` | `+0.24` | `0.6406` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.2541 ± 0.6599` | `[-0.1553, +0.6916]` | `+0.39` | `0.4609` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0263 ± 0.5437` | `[-0.3760, +0.3253]` | `-0.05` | `0.8438` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0434 ± 0.1890` | `[-0.0799, +0.1914]` | `+0.23` | `1.0000` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0313 ± 0.1660` | `[-0.0953, +0.1469]` | `+0.19` | `0.6875` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0245 ± 0.0626` | `[-0.0251, +0.0661]` | `+0.39` | `0.4375` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0000 ± 0.0652` | `[-0.0425, +0.0514]` | `+0.00` | `1.0000` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.1355 ± 0.1575` * | `[-0.2460, -0.0199]` | `-0.86` | `0.1562` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.0702 ± 0.7810` | `[-0.5303, +0.6422]` | `+0.09` | `1.0000` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1670 ± 0.4277` | `[-0.1480, +0.4837]` | `+0.39` | `0.4375` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0207 ± 0.0578` | `[-0.0249, +0.0749]` | `+0.36` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0022 ± 0.1405` | `[-0.1211, +0.1145]` | `+0.02` | `1.0000` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0544 ± 0.0600` | `[-0.0003, +0.1096]` | `+0.91` | `0.2500` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0248 ± 0.0653` | `[-0.0305, +0.0777]` | `+0.38` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `+0.0002 ± 0.1750` | `[-0.1316, +0.1727]` | `+0.00` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.1365 ± 0.9518` | `[-1.0867, +0.5101]` | `-0.14` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `-0.1554 ± 0.4222` | `[-0.5181, +0.2072]` | `-0.37` | `0.6250` |

#### Contrast: `CS - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0137 ± 0.1391` | `[-0.0485, +0.0786]` | `+0.10` | `0.2837` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0040 ± 0.0559` | `[-0.0214, +0.0296]` | `+0.07` | `0.6794` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0143 ± 0.0801` | `[-0.0215, +0.0511]` | `+0.18` | `0.8176` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0016 ± 0.1551` | `[-0.0708, +0.0713]` | `-0.01` | `0.6705` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0432 ± 0.3534` | `[-0.2048, +0.1150]` | `-0.12` | `0.5226` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.0036 ± 0.7805` | `[-0.3639, +0.3331]` | `-0.00` | `0.4951` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0418 ± 0.6706` | `[-0.3527, +0.2526]` | `-0.06` | `0.8317` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0301 ± 0.0383` * | `[+0.0050, +0.0545]` | `+0.79` | `0.1094` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0124 ± 0.0445` | `[-0.0149, +0.0427]` | `+0.28` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0355 ± 0.0604` | `[-0.0015, +0.0773]` | `+0.59` | `0.2969` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0123 ± 0.2321` | `[-0.1550, +0.1461]` | `-0.05` | `0.8438` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0924 ± 0.2944` | `[-0.0776, +0.2999]` | `+0.31` | `0.6406` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.1404 ± 0.4004` | `[-0.1315, +0.3900]` | `+0.35` | `0.3125` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0738 ± 0.6731` | `[-0.4946, +0.3709]` | `-0.11` | `0.7422` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0190 ± 0.2431` | `[-0.1788, +0.1609]` | `-0.08` | `1.0000` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `-0.0173 ± 0.0552` | `[-0.0632, +0.0137]` | `-0.31` | `1.0000` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0152 ± 0.1184` | `[-0.0696, +0.1000]` | `+0.13` | `0.8438` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0139 ± 0.0450` | `[-0.0439, +0.0224]` | `-0.31` | `0.3125` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.2481 ± 0.3832` | `[-0.5366, +0.0173]` | `-0.65` | `0.1562` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.1450 ± 1.0622` | `[-0.6882, +0.8874]` | `+0.14` | `0.5625` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1910 ± 0.5209` | `[-0.1706, +0.5837]` | `+0.37` | `0.4375` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0301 ± 0.0676` | `[-0.0179, +0.0897]` | `+0.45` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0192 ± 0.0813` | `[-0.0451, +0.0921]` | `+0.24` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0294 ± 0.0270` * | `[-0.0522, -0.0065]` | `-1.09` | `0.1250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0384 ± 0.0666` | `[-0.0055, +0.1012]` | `+0.58` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0073 ± 0.3548` | `[-0.2115, +0.3394]` | `-0.02` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.5144 ± 0.8661` | `[-1.2626, +0.2337]` | `-0.59` | `0.6250` |
| `context` (`n=4`) | `Q1_sibling` | `-0.3269 ± 0.9055` | `[-1.1515, +0.3065]` | `-0.36` | `0.8750` |

### 10.11 `stage4b_upstream_split_pythia160m`

#### Contrast: `gate_embed_only - unblocked`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0282 ± 0.0769` | `[-0.0056, +0.0632]` | `+0.37` | `0.2288` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0121 ± 0.0583` | `[-0.0153, +0.0375]` | `+0.21` | `0.3410` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0037 ± 0.0615` | `[-0.0241, +0.0311]` | `+0.06` | `0.8900` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0249 ± 0.0689` | `[-0.0042, +0.0583]` | `+0.36` | `0.1084` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0444 ± 0.2347` | `[-0.1563, +0.0555]` | `-0.19` | `0.5509` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.0140 ± 0.3523` | `[-0.1720, +0.1476]` | `-0.04` | `0.7660` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0050 ± 0.3362` | `[-0.1391, +0.1604]` | `+0.01` | `0.4951` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0172 ± 0.0624` | `[-0.0582, +0.0214]` | `-0.28` | `0.4609` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0152 ± 0.0599` | `[-0.0546, +0.0223]` | `-0.25` | `0.6172` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0433 ± 0.0494` * | `[-0.0761, -0.0109]` | `-0.88` | `0.0781` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0257 ± 0.0489` | `[-0.0023, +0.0600]` | `+0.53` | `0.1953` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0805 ± 0.2932` | `[-0.2847, +0.0881]` | `-0.27` | `0.6406` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.0351 ± 0.4788` | `[-0.3292, +0.2932]` | `-0.07` | `0.7422` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0794 ± 0.3838` | `[-0.3003, +0.1938]` | `-0.21` | `0.2500` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0417 ± 0.0519` * | `[+0.0064, +0.0818]` | `+0.80` | `0.1562` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0395 ± 0.0595` | `[-0.0047, +0.0814]` | `+0.66` | `0.2188` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0445 ± 0.0390` * | `[+0.0167, +0.0730]` | `+1.14` | `0.0938` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0024 ± 0.0646` | `[-0.0483, +0.0432]` | `+0.04` | `0.8438` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0403 ± 0.2193` | `[-0.2002, +0.1210]` | `-0.18` | `0.6875` |
| `spelling` (`n=6`) | `Q1_endpoint` | `-0.0773 ± 0.1972` | `[-0.2371, +0.0468]` | `-0.39` | `0.8438` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1017 ± 0.3740` | `[-0.1586, +0.3873]` | `+0.27` | `0.8438` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0988 ± 0.0861` * | `[+0.0172, +0.1729]` | `+1.15` | `0.2500` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0254 ± 0.0356` | `[-0.0025, +0.0531]` | `+0.71` | `0.3750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0367 ± 0.0500` | `[-0.0065, +0.0799]` | `+0.73` | `0.6250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0572 ± 0.1095` | `[-0.0031, +0.1668]` | `+0.52` | `0.3750` |
| `context` (`n=4`) | `P1_endpoint` | `+0.0215 ± 0.1486` | `[-0.0877, +0.1519]` | `+0.14` | `1.0000` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.1234 ± 0.2631` | `[-0.0974, +0.3615]` | `+0.47` | `0.6250` |
| `context` (`n=4`) | `Q1_sibling` | `+0.0289 ± 0.1581` | `[-0.0862, +0.1727]` | `+0.18` | `0.8750` |

#### Contrast: `gate_attn_only - unblocked`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0331 ± 0.1279` | `[-0.0199, +0.0960]` | `+0.26` | `0.4683` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0250 ± 0.1401` | `[-0.0445, +0.0796]` | `+0.18` | `0.1297` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0080 ± 0.0609` | `[-0.0188, +0.0357]` | `+0.13` | `0.6441` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0039 ± 0.0725` | `[-0.0365, +0.0291]` | `-0.05` | `0.7019` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0117 ± 0.3236` | `[-0.1588, +0.1372]` | `-0.04` | `0.8986` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0225 ± 0.6027` | `[-0.2463, +0.2904]` | `+0.04` | `0.8650` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0098 ± 0.5961` | `[-0.2500, +0.2854]` | `+0.02` | `0.9661` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0013 ± 0.0516` | `[-0.0346, +0.0316]` | `-0.03` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0051 ± 0.1967` | `[-0.1454, +0.1026]` | `-0.03` | `0.7422` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0080 ± 0.0514` | `[-0.0417, +0.0234]` | `-0.16` | `0.9375` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0197 ± 0.0525` | `[-0.0547, +0.0133]` | `-0.38` | `0.3828` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0301 ± 0.3616` | `[-0.2071, +0.2626]` | `+0.08` | `0.8438` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0985 ± 0.5404` | `[-0.2273, +0.4601]` | `+0.18` | `0.8438` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0235 ± 0.6787` | `[-0.4378, +0.4301]` | `-0.03` | `0.8438` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0076 ± 0.1197` | `[-0.0857, +0.0883]` | `+0.06` | `1.0000` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0591 ± 0.0650` * | `[+0.0127, +0.1047]` | `+0.91` | `0.0938` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0118 ± 0.0641` | `[-0.0293, +0.0616]` | `+0.18` | `1.0000` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0072 ± 0.0907` | `[-0.0730, +0.0583]` | `-0.08` | `0.8438` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.1785 ± 0.3109` | `[-0.3980, +0.0526]` | `-0.57` | `0.2188` |
| `spelling` (`n=6`) | `Q1_endpoint` | `-0.2090 ± 0.7955` | `[-0.7830, +0.3651]` | `-0.26` | `0.5625` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0656 ± 0.6592` | `[-0.5422, +0.4377]` | `-0.10` | `0.8438` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.1403 ± 0.2071` | `[-0.0183, +0.3088]` | `+0.68` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0340 ± 0.0950` | `[-0.0439, +0.1119]` | `+0.36` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0343 ± 0.0797` | `[-0.0390, +0.1042]` | `+0.43` | `0.6250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0328 ± 0.0849` | `[-0.0376, +0.1032]` | `+0.39` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `+0.1551 ± 0.1730` * | `[+0.0046, +0.3055]` | `+0.90` | `0.2500` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.2180 ± 0.3862` | `[-0.0881, +0.5242]` | `+0.56` | `0.3750` |
| `context` (`n=4`) | `Q1_sibling` | `+0.1893 ± 0.3964` | `[-0.0770, +0.5633]` | `+0.48` | `0.6250` |

#### Contrast: `gate_embed_only - gate_attn_only`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0049 ± 0.1058` | `[-0.0537, +0.0419]` | `-0.05` | `0.9661` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0129 ± 0.1084` | `[-0.0568, +0.0394]` | `-0.12` | `0.1815` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `-0.0042 ± 0.0779` | `[-0.0383, +0.0327]` | `-0.05` | `0.5791` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0288 ± 0.0706` | `[-0.0009, +0.0626]` | `+0.41` | `0.0898` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0328 ± 0.3637` | `[-0.1999, +0.1291]` | `-0.09` | `0.8317` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.0365 ± 0.6646` | `[-0.3558, +0.2551]` | `-0.05` | `0.9323` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0048 ± 0.6455` | `[-0.2942, +0.2842]` | `-0.01` | `0.7660` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0159 ± 0.0984` | `[-0.0824, +0.0436]` | `-0.16` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0100 ± 0.1537` | `[-0.0953, +0.1002]` | `-0.07` | `0.4609` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0353 ± 0.0665` | `[-0.0744, +0.0117]` | `-0.53` | `0.2188` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0454 ± 0.0882` | `[-0.0044, +0.1087]` | `+0.51` | `0.3828` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.1105 ± 0.3801` | `[-0.3561, +0.1327]` | `-0.29` | `0.5469` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.1336 ± 0.7941` | `[-0.6822, +0.3386]` | `-0.17` | `0.7422` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0560 ± 0.7773` | `[-0.5758, +0.4222]` | `-0.07` | `1.0000` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0341 ± 0.0950` | `[-0.0352, +0.1031]` | `+0.36` | `0.5625` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `-0.0195 ± 0.0278` | `[-0.0392, +0.0013]` | `-0.70` | `0.1562` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0327 ± 0.0755` | `[-0.0198, +0.0857]` | `+0.43` | `0.3125` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0096 ± 0.0426` | `[-0.0228, +0.0409]` | `+0.23` | `0.3125` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.1382 ± 0.3985` | `[-0.1572, +0.4186]` | `+0.35` | `0.3125` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.1317 ± 0.7363` | `[-0.4123, +0.6504]` | `+0.18` | `0.6875` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1673 ± 0.6761` | `[-0.2472, +0.7187]` | `+0.25` | `0.8438` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0415 ± 0.1438` | `[-0.1650, +0.0741]` | `-0.29` | `0.8750` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0086 ± 0.1002` | `[-0.0878, +0.0705]` | `-0.09` | `1.0000` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0024 ± 0.0958` | `[-0.0507, +0.0973]` | `+0.03` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0244 ± 0.0747` | `[-0.0379, +0.0816]` | `+0.33` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `-0.1337 ± 0.2440` | `[-0.3671, +0.0207]` | `-0.55` | `0.6250` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.0947 ± 0.2046` | `[-0.2609, +0.0715]` | `-0.46` | `0.6250` |
| `context` (`n=4`) | `Q1_sibling` | `-0.1604 ± 0.3019` | `[-0.3980, +0.0771]` | `-0.53` | `0.3750` |

### 10.12 `stage4b_upstream_split_smollm2_360m`

#### Contrast: `gate_embed_only - unblocked`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0010 ± 0.0180` | `[-0.0090, +0.0074]` | `-0.06` | `0.7119` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0005 ± 0.0291` | `[-0.0142, +0.0122]` | `-0.02` | `0.7337` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0030 ± 0.0139` | `[-0.0034, +0.0092]` | `+0.21` | `0.4037` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0087 ± 0.0133` * | `[+0.0028, +0.0148]` | `+0.65` | `0.0144` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0246 ± 0.0943` | `[-0.0187, +0.0657]` | `+0.26` | `0.2121` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0689 ± 0.3921` | `[-0.1038, +0.2461]` | `+0.18` | `0.6397` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0034 ± 0.4257` | `[-0.1923, +0.1870]` | `-0.01` | `1.0000` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0103 ± 0.0183` | `[-0.0013, +0.0227]` | `+0.56` | `0.2500` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0085 ± 0.0306` | `[-0.0307, +0.0080]` | `-0.28` | `0.8438` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0049 ± 0.0108` | `[-0.0021, +0.0119]` | `+0.45` | `0.3125` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0122 ± 0.0152` * | `[+0.0026, +0.0222]` | `+0.80` | `0.0781` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0300 ± 0.0844` | `[-0.0293, +0.0798]` | `+0.36` | `0.4609` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0932 ± 0.4080` | `[-0.1595, +0.3615]` | `+0.23` | `0.7422` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0490 ± 0.3437` | `[-0.2730, +0.1667]` | `-0.14` | `0.7422` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0123 ± 0.0124` * | `[-0.0211, -0.0034]` | `-0.99` | `0.1250` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `-0.0028 ± 0.0234` | `[-0.0217, +0.0113]` | `-0.12` | `0.8438` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `-0.0029 ± 0.0139` | `[-0.0129, +0.0067]` | `-0.21` | `0.8438` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0064 ± 0.0114` | `[-0.0021, +0.0147]` | `+0.56` | `0.1562` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0635 ± 0.0867` * | `[+0.0008, +0.1286]` | `+0.73` | `0.2188` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.0680 ± 0.3052` | `[-0.1710, +0.2651]` | `+0.22` | `0.5625` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.0307 ± 0.4207` | `[-0.2779, +0.3446]` | `+0.07` | `0.6875` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0068 ± 0.0125` | `[-0.0167, +0.0030]` | `-0.54` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0189 ± 0.0317` | `[-0.0066, +0.0444]` | `+0.60` | `0.6250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0080 ± 0.0195` | `[-0.0109, +0.0235]` | `+0.41` | `0.6250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0050 ± 0.0133` | `[-0.0052, +0.0180]` | `+0.38` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0446 ± 0.1082` | `[-0.1424, +0.0327]` | `-0.41` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.0217 ± 0.5683` | `[-0.4340, +0.4775]` | `+0.04` | `1.0000` |
| `context` (`n=4`) | `Q1_sibling` | `+0.0363 ± 0.6680` | `[-0.5272, +0.5999]` | `+0.05` | `0.8750` |

#### Contrast: `gate_attn_only - unblocked`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0093 ± 0.0306` | `[-0.0040, +0.0232]` | `+0.31` | `0.3289` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0076 ± 0.0611` | `[-0.0206, +0.0348]` | `+0.13` | `0.6783` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0181 ± 0.0432` | `[-0.0009, +0.0381]` | `+0.42` | `0.1591` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0111 ± 0.0340` | `[-0.0261, +0.0048]` | `-0.33` | `0.2837` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0301 ± 0.1345` | `[-0.0847, +0.0359]` | `-0.22` | `0.0814` |
| `all` (`n=18`) | `Q1_endpoint` | `-0.1404 ± 0.5121` | `[-0.3584, +0.0926]` | `-0.27` | `0.2288` |
| `all` (`n=18`) | `Q1_sibling` | `+0.1034 ± 0.5501` | `[-0.1396, +0.3488]` | `+0.19` | `0.5798` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0233 ± 0.0378` | `[-0.0024, +0.0464]` | `+0.62` | `0.1953` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `+0.0226 ± 0.0522` | `[-0.0058, +0.0599]` | `+0.43` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0350 ± 0.0437` * | `[+0.0089, +0.0638]` | `+0.80` | `0.0625` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.0091 ± 0.0264` | `[-0.0267, +0.0078]` | `-0.34` | `0.5469` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0368 ± 0.0979` | `[-0.0936, +0.0326]` | `-0.38` | `0.2500` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `-0.2683 ± 0.4792` | `[-0.5603, +0.0490]` | `-0.56` | `0.1953` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `+0.2504 ± 0.6334` | `[-0.1787, +0.6363]` | `+0.40` | `0.3125` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0021 ± 0.0132` | `[-0.0116, +0.0073]` | `-0.16` | `1.0000` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `-0.0076 ± 0.0355` | `[-0.0323, +0.0173]` | `-0.21` | `0.6875` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0055 ± 0.0309` | `[-0.0187, +0.0273]` | `+0.18` | `0.8438` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0010 ± 0.0409` | `[-0.0278, +0.0300]` | `-0.02` | `0.8438` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0434 ± 0.2133` | `[-0.1576, +0.1337]` | `-0.20` | `0.4375` |
| `spelling` (`n=6`) | `Q1_endpoint` | `-0.1199 ± 0.3984` | `[-0.3638, +0.2076]` | `-0.30` | `0.4375` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.0731 ± 0.3444` | `[-0.3164, +0.1733]` | `-0.21` | `0.6875` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0016 ± 0.0269` | `[-0.0206, +0.0227]` | `-0.06` | `0.8750` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0007 ± 0.1076` | `[-0.1025, +0.0880]` | `+0.01` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0031 ± 0.0564` | `[-0.0335, +0.0596]` | `+0.06` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0304 ± 0.0377` | `[-0.0612, +0.0004]` | `-0.81` | `0.3750` |
| `context` (`n=4`) | `P1_endpoint` | `+0.0031 ± 0.0483` | `[-0.0371, +0.0434]` | `+0.07` | `1.0000` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.0846 ± 0.7573` | `[-0.4530, +0.7717]` | `+0.11` | `1.0000` |
| `context` (`n=4`) | `Q1_sibling` | `+0.0743 ± 0.6781` | `[-0.3650, +0.7539]` | `+0.11` | `0.8750` |

#### Contrast: `gate_embed_only - gate_attn_only`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0104 ± 0.0283` | `[-0.0228, +0.0026]` | `-0.37` | `0.1202` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0082 ± 0.0814` | `[-0.0446, +0.0297]` | `-0.10` | `0.6095` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `-0.0151 ± 0.0392` | `[-0.0328, +0.0026]` | `-0.39` | `0.1297` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0198 ± 0.0360` * | `[+0.0040, +0.0361]` | `+0.55` | `0.0295` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0547 ± 0.1947` | `[-0.0354, +0.1397]` | `+0.28` | `0.1964` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.2093 ± 0.8323` | `[-0.1676, +0.5689]` | `+0.25` | `0.3927` |
| `all` (`n=18`) | `Q1_sibling` | `-0.1069 ± 0.8510` | `[-0.4820, +0.2691]` | `-0.13` | `0.6397` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `-0.0131 ± 0.0363` | `[-0.0348, +0.0121]` | `-0.36` | `0.3125` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0311 ± 0.0761` | `[-0.0866, +0.0051]` | `-0.41` | `0.5469` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0301 ± 0.0374` * | `[-0.0553, -0.0075]` | `-0.80` | `0.0938` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0213 ± 0.0298` * | `[+0.0029, +0.0415]` | `+0.71` | `0.1016` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0668 ± 0.1666` | `[-0.0487, +0.1654]` | `+0.40` | `0.3125` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.3615 ± 0.8041` | `[-0.1696, +0.8594]` | `+0.45` | `0.3125` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.2994 ± 0.8875` | `[-0.8389, +0.3064]` | `-0.34` | `0.3828` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0102 ± 0.0109` * | `[-0.0177, -0.0020]` | `-0.93` | `0.1250` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0048 ± 0.0563` | `[-0.0377, +0.0409]` | `+0.09` | `0.6875` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `-0.0085 ± 0.0350` | `[-0.0305, +0.0195]` | `-0.24` | `0.5625` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0074 ± 0.0361` | `[-0.0217, +0.0313]` | `+0.20` | `0.4375` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.1068 ± 0.2660` | `[-0.1113, +0.2704]` | `+0.40` | `0.4375` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.1879 ± 0.6409` | `[-0.3410, +0.5117]` | `+0.29` | `0.4375` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1038 ± 0.6420` | `[-0.3411, +0.5421]` | `+0.16` | `0.8438` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0052 ± 0.0348` | `[-0.0340, +0.0236]` | `-0.15` | `0.8750` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0182 ± 0.1267` | `[-0.0653, +0.1431]` | `+0.14` | `0.8750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0049 ± 0.0465` | `[-0.0368, +0.0384]` | `+0.11` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0354 ± 0.0495` | `[-0.0028, +0.0763]` | `+0.71` | `0.3750` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0478 ± 0.1108` | `[-0.1345, +0.0409]` | `-0.43` | `0.3750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.0629 ± 1.2535` | `[-1.0563, +0.9305]` | `-0.05` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `-0.0380 ± 1.1770` | `[-0.9967, +0.9208]` | `-0.03` | `1.0000` |

### 10.13 `stage4c_smollm2_1_7b`

#### Contrast: `FC - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0043 ± 0.1410` | `[-0.0627, +0.0680]` | `+0.03` | `1.0000` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0262 ± 0.1191` | `[-0.0820, +0.0227]` | `-0.22` | `0.7337` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0195 ± 0.1034` | `[-0.0282, +0.0649]` | `+0.19` | `0.2837` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0008 ± 0.0324` | `[-0.0156, +0.0134]` | `-0.02` | `0.9070` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0309 ± 0.4107` | `[-0.1484, +0.2233]` | `+0.08` | `0.8986` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.1885 ± 0.5047` | `[-0.0342, +0.4204]` | `+0.37` | `0.1084` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0430 ± 0.5182` | `[-0.2699, +0.1925]` | `-0.08` | `0.6397` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0612 ± 0.1321` | `[-0.0021, +0.1564]` | `+0.46` | `0.3125` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0730 ± 0.1553` | `[-0.1762, +0.0207]` | `-0.47` | `0.3125` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0251 ± 0.1527` | `[-0.0754, +0.1208]` | `+0.16` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0039 ± 0.0358` | `[-0.0180, +0.0277]` | `+0.11` | `1.0000` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.0540 ± 0.5207` | `[-0.2773, +0.3999]` | `+0.10` | `1.0000` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.2332 ± 0.5692` | `[-0.1202, +0.6127]` | `+0.41` | `0.3828` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.0222 ± 0.5321` | `[-0.3385, +0.3453]` | `-0.04` | `0.8438` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.0548 ± 0.1811` | `[-0.2037, +0.0512]` | `-0.30` | `0.8125` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0415 ± 0.0656` | `[-0.0033, +0.0889]` | `+0.63` | `0.2188` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0127 ± 0.0370` | `[-0.0074, +0.0440]` | `+0.34` | `0.5625` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0013 ± 0.0244` | `[-0.0159, +0.0185]` | `+0.05` | `0.8438` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0909 ± 0.3626` | `[-0.1185, +0.3919]` | `+0.25` | `1.0000` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.2600 ± 0.5314` | `[-0.1500, +0.6043]` | `+0.49` | `0.3125` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.0478 ± 0.5086` | `[-0.2933, +0.4408]` | `+0.09` | `1.0000` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0211 ± 0.0277` | `[-0.0448, +0.0026]` | `-0.76` | `0.5000` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0339 ± 0.0426` | `[-0.0700, +0.0022]` | `-0.80` | `0.3750` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0186 ± 0.0614` | `[-0.0322, +0.0714]` | `+0.30` | `0.6250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0134 ± 0.0412` | `[-0.0535, +0.0133]` | `-0.33` | `1.0000` |
| `context` (`n=4`) | `P1_endpoint` | `-0.1053 ± 0.2663` | `[-0.3053, +0.1195]` | `-0.40` | `0.6250` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.0082 ± 0.3869` | `[-0.3944, +0.1914]` | `-0.02` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `-0.2209 ± 0.6080` | `[-0.7860, +0.1977]` | `-0.36` | `0.8750` |

#### Contrast: `FC - UF`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0567 ± 0.1741` | `[-0.0210, +0.1394]` | `+0.33` | `0.0505` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0145 ± 0.1247` | `[-0.0735, +0.0361]` | `-0.12` | `1.0000` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0253 ± 0.1237` | `[-0.0271, +0.0839]` | `+0.20` | `0.6705` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0252 ± 0.0582` * | `[+0.0006, +0.0524]` | `+0.43` | `0.0918` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0534 ± 0.4588` | `[-0.1485, +0.2661]` | `+0.12` | `0.7337` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.1023 ± 0.8404` | `[-0.3051, +0.4475]` | `+0.12` | `0.2645` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0501 ± 0.5535` | `[-0.2923, +0.2091]` | `-0.09` | `0.7337` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.1337 ± 0.1782` * | `[+0.0343, +0.2619]` | `+0.75` | `0.0078` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0612 ± 0.1691` | `[-0.1731, +0.0420]` | `-0.36` | `0.5469` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0443 ± 0.1793` | `[-0.0669, +0.1651]` | `+0.25` | `0.6406` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.0299 ± 0.0800` | `[-0.0181, +0.0834]` | `+0.37` | `0.4609` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.1925 ± 0.5993` | `[-0.1955, +0.5783]` | `+0.32` | `0.3125` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0700 ± 0.5396` | `[-0.2685, +0.4228]` | `+0.13` | `0.8438` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.1091 ± 0.3689` | `[-0.3475, +0.1275]` | `-0.30` | `0.5469` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0033 ± 0.2012` | `[-0.1605, +0.1405]` | `+0.02` | `0.6250` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0549 ± 0.0538` * | `[+0.0183, +0.0956]` | `+1.02` | `0.0625` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0261 ± 0.0540` | `[-0.0055, +0.0700]` | `+0.48` | `0.5625` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0404 ± 0.0346` * | `[+0.0112, +0.0617]` | `+1.17` | `0.0625` |
| `spelling` (`n=6`) | `P1_endpoint` | `-0.0398 ± 0.3764` | `[-0.2944, +0.2499]` | `-0.11` | `0.8438` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.1398 ± 1.3185` | `[-0.9434, +0.8210]` | `+0.11` | `0.4375` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.1241 ± 0.6806` | `[-0.3493, +0.6443]` | `+0.18` | `0.6875` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0171 ± 0.0369` | `[-0.0480, +0.0138]` | `-0.46` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0254 ± 0.0317` * | `[-0.0522, -0.0016]` | `-0.80` | `0.2500` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0141 ± 0.0612` | `[-0.0600, +0.0387]` | `-0.23` | `0.6250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0070 ± 0.0194` | `[-0.0246, +0.0064]` | `-0.36` | `0.8750` |
| `context` (`n=4`) | `P1_endpoint` | `-0.0849 ± 0.1553` | `[-0.2264, +0.0246]` | `-0.55` | `0.6250` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.1107 ± 0.6481` | `[-0.4487, +0.5940]` | `+0.17` | `0.8750` |
| `context` (`n=4`) | `Q1_sibling` | `-0.1934 ± 0.7409` | `[-0.8224, +0.4355]` | `-0.26` | `0.6250` |

#### Contrast: `CS - MK`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `-0.0249 ± 0.1195` | `[-0.0776, +0.0309]` | `-0.21` | `0.1297` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `+0.0009 ± 0.0579` | `[-0.0251, +0.0261]` | `+0.01` | `0.7987` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0156 ± 0.1158` | `[-0.0279, +0.0737]` | `+0.13` | `0.7660` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `+0.0514 ± 0.1565` | `[-0.0042, +0.1330]` | `+0.33` | `0.1815` |
| `all` (`n=18`) | `P1_endpoint` | `-0.0643 ± 0.2784` | `[-0.1907, +0.0612]` | `-0.23` | `0.4951` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.1118 ± 0.4768` | `[-0.1075, +0.3230]` | `+0.23` | `0.2645` |
| `all` (`n=18`) | `Q1_sibling` | `-0.0591 ± 0.7306` | `[-0.3652, +0.2894]` | `-0.08` | `0.4683` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0379 ± 0.1191` | `[-0.0207, +0.1258]` | `+0.32` | `1.0000` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0029 ± 0.0531` | `[-0.0312, +0.0352]` | `-0.06` | `0.5469` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `+0.0442 ± 0.1632` | `[-0.0420, +0.1620]` | `+0.27` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `+0.1095 ± 0.2088` * | `[+0.0249, +0.2609]` | `+0.52` | `0.0078` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `-0.0921 ± 0.2377` | `[-0.2480, +0.0609]` | `-0.39` | `0.4609` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.0341 ± 0.6238` | `[-0.3678, +0.4256]` | `+0.05` | `0.9453` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `+0.1078 ± 0.8472` | `[-0.3869, +0.7022]` | `+0.13` | `1.0000` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `-0.1067 ± 0.1162` * | `[-0.1926, -0.0271]` | `-0.92` | `0.0938` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0009 ± 0.0853` | `[-0.0641, +0.0587]` | `+0.01` | `1.0000` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `-0.0026 ± 0.0634` | `[-0.0417, +0.0493]` | `-0.04` | `0.6875` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `-0.0244 ± 0.0464` | `[-0.0589, +0.0087]` | `-0.53` | `0.3125` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0750 ± 0.2980` | `[-0.1470, +0.2848]` | `+0.25` | `0.5625` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.2046 ± 0.3293` | `[-0.0258, +0.4355]` | `+0.62` | `0.3125` |
| `spelling` (`n=6`) | `Q1_sibling` | `-0.1789 ± 0.4828` | `[-0.5056, +0.1914]` | `-0.37` | `0.5625` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `-0.0276 ± 0.0375` | `[-0.0594, +0.0042]` | `-0.74` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `+0.0085 ± 0.0128` * | `[+0.0014, +0.0213]` | `+0.67` | `0.1250` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `-0.0144 ± 0.0556` | `[-0.0640, +0.0304]` | `-0.26` | `0.8750` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `+0.0488 ± 0.1141` | `[-0.0333, +0.1547]` | `+0.43` | `0.6250` |
| `context` (`n=4`) | `P1_endpoint` | `-0.2176 ± 0.2953` | `[-0.4586, +0.0105]` | `-0.74` | `0.3750` |
| `context` (`n=4`) | `Q1_endpoint` | `+0.1278 ± 0.4070` | `[-0.2080, +0.4410]` | `+0.31` | `0.6250` |
| `context` (`n=4`) | `Q1_sibling` | `-0.2133 ± 0.9094` | `[-0.8435, +0.6812]` | `-0.23` | `0.8750` |

#### Contrast: `FC - CS`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `m1_w1_dAUROC` | `+0.0291 ± 0.1109` | `[-0.0161, +0.0837]` | `+0.26` | `0.1202` |
| `all` (`n=18`) | `m1_wk_dAUROC` | `-0.0270 ± 0.1279` | `[-0.0859, +0.0288]` | `-0.21` | `0.5226` |
| `all` (`n=18`) | `m1_ep_dAUROC` | `+0.0039 ± 0.1095` | `[-0.0483, +0.0500]` | `+0.04` | `0.4171` |
| `all` (`n=18`) | `m1_sib_dAUROC` | `-0.0522 ± 0.1558` | `[-0.1323, +0.0016]` | `-0.33` | `0.0964` |
| `all` (`n=18`) | `P1_endpoint` | `+0.0952 ± 0.3508` | `[-0.0616, +0.2546]` | `+0.27` | `0.3247` |
| `all` (`n=18`) | `Q1_endpoint` | `+0.0767 ± 0.5195` | `[-0.1518, +0.3177]` | `+0.15` | `0.6705` |
| `all` (`n=18`) | `Q1_sibling` | `+0.0161 ± 0.4832` | `[-0.2107, +0.2281]` | `+0.03` | `0.7660` |
| `taxonomic` (`n=8`) | `m1_w1_dAUROC` | `+0.0234 ± 0.0274` * | `[+0.0070, +0.0425]` | `+0.85` | `0.0156` |
| `taxonomic` (`n=8`) | `m1_wk_dAUROC` | `-0.0701 ± 0.1553` | `[-0.1729, +0.0246]` | `-0.45` | `0.3828` |
| `taxonomic` (`n=8`) | `m1_ep_dAUROC` | `-0.0192 ± 0.1455` | `[-0.1195, +0.0681]` | `-0.13` | `0.9453` |
| `taxonomic` (`n=8`) | `m1_sib_dAUROC` | `-0.1056 ± 0.2135` * | `[-0.2599, -0.0177]` | `-0.49` | `0.0234` |
| `taxonomic` (`n=8`) | `P1_endpoint` | `+0.1461 ± 0.4265` | `[-0.1271, +0.4217]` | `+0.34` | `0.4609` |
| `taxonomic` (`n=8`) | `Q1_endpoint` | `+0.1991 ± 0.6008` | `[-0.1752, +0.5847]` | `+0.33` | `0.4609` |
| `taxonomic` (`n=8`) | `Q1_sibling` | `-0.1299 ± 0.5625` | `[-0.4958, +0.2237]` | `-0.23` | `0.4609` |
| `spelling` (`n=6`) | `m1_w1_dAUROC` | `+0.0519 ± 0.1989` | `[-0.0823, +0.2098]` | `+0.26` | `0.8438` |
| `spelling` (`n=6`) | `m1_wk_dAUROC` | `+0.0406 ± 0.1077` | `[-0.0281, +0.1267]` | `+0.38` | `0.4375` |
| `spelling` (`n=6`) | `m1_ep_dAUROC` | `+0.0153 ± 0.0356` | `[-0.0091, +0.0423]` | `+0.43` | `0.4375` |
| `spelling` (`n=6`) | `m1_sib_dAUROC` | `+0.0257 ± 0.0500` | `[-0.0080, +0.0629]` | `+0.51` | `0.3125` |
| `spelling` (`n=6`) | `P1_endpoint` | `+0.0158 ± 0.2943` | `[-0.1986, +0.2302]` | `+0.05` | `0.8438` |
| `spelling` (`n=6`) | `Q1_endpoint` | `+0.0554 ± 0.4353` | `[-0.2696, +0.3722]` | `+0.13` | `0.8438` |
| `spelling` (`n=6`) | `Q1_sibling` | `+0.2267 ± 0.2070` * | `[+0.0724, +0.3788]` | `+1.10` | `0.0625` |
| `context` (`n=4`) | `m1_w1_dAUROC` | `+0.0065 ± 0.0152` | `[-0.0046, +0.0213]` | `+0.43` | `0.6250` |
| `context` (`n=4`) | `m1_wk_dAUROC` | `-0.0424 ± 0.0519` * | `[-0.0842, -0.0006]` | `-0.82` | `0.2500` |
| `context` (`n=4`) | `m1_ep_dAUROC` | `+0.0330 ± 0.1170` | `[-0.0626, +0.1354]` | `+0.28` | `0.6250` |
| `context` (`n=4`) | `m1_sib_dAUROC` | `-0.0622 ± 0.0844` * | `[-0.1429, -0.0094]` | `-0.74` | `0.1250` |
| `context` (`n=4`) | `P1_endpoint` | `+0.1124 ± 0.3296` | `[-0.1411, +0.3790]` | `+0.34` | `0.8750` |
| `context` (`n=4`) | `Q1_endpoint` | `-0.1359 ± 0.5196` | `[-0.5263, +0.3755]` | `-0.26` | `0.6250` |
| `context` (`n=4`) | `Q1_sibling` | `-0.0076 ± 0.6057` | `[-0.5469, +0.4711]` | `-0.01` | `1.0000` |

#### Contrast: `7A_q1_pure_attr_k10_FC_minus_MK_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `-0.2379 ± 0.2499` * | `[-0.3498, -0.1237]` | `-0.95` | `0.0016` |
| `all` (`n=18`) | `q1_mean_net` | `-0.2445 ± 0.2589` * | `[-0.3563, -0.1229]` | `-0.94` | `0.0023` |
| `all` (`n=18`) | `p1_zero_net` | `+0.0311 ± 0.0799` | `[-0.0055, +0.0665]` | `+0.39` | `0.1415` |
| `all` (`n=18`) | `p1_mean_net` | `+0.0003 ± 0.0519` | `[-0.0261, +0.0209]` | `+0.01` | `0.5509` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `-0.2643 ± 0.3595` * | `[-0.4861, -0.0222]` | `-0.74` | `0.1094` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `-0.2959 ± 0.3527` * | `[-0.5052, -0.0515]` | `-0.84` | `0.0547` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `+0.0182 ± 0.0825` | `[-0.0364, +0.0700]` | `+0.22` | `0.6406` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `-0.0011 ± 0.0717` | `[-0.0533, +0.0352]` | `-0.02` | `0.3828` |
| `spelling` (`n=6`) | `q1_zero_net` | `-0.2171 ± 0.1439` * | `[-0.3180, -0.1077]` | `-1.51` | `0.0625` |
| `spelling` (`n=6`) | `q1_mean_net` | `-0.1870 ± 0.1419` * | `[-0.2830, -0.0882]` | `-1.32` | `0.0312` |
| `spelling` (`n=6`) | `p1_zero_net` | `+0.0820 ± 0.0721` * | `[+0.0316, +0.1317]` | `+1.14` | `0.0625` |
| `spelling` (`n=6`) | `p1_mean_net` | `+0.0163 ± 0.0333` | `[-0.0058, +0.0429]` | `+0.49` | `0.4375` |
| `context` (`n=4`) | `q1_zero_net` | `-0.2165 ± 0.1199` * | `[-0.3174, -0.1055]` | `-1.81` | `0.1250` |
| `context` (`n=4`) | `q1_mean_net` | `-0.2278 ± 0.2050` * | `[-0.3713, -0.0322]` | `-1.11` | `0.2500` |
| `context` (`n=4`) | `p1_zero_net` | `-0.0193 ± 0.0512` | `[-0.0658, +0.0175]` | `-0.38` | `0.8750` |
| `context` (`n=4`) | `p1_mean_net` | `-0.0209 ± 0.0170` * | `[-0.0368, -0.0100]` | `-1.23` | `0.1250` |

#### Contrast: `7A_p1_pretrain_k10_FC_minus_MK_Root_minus_Ctrl`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `q1_zero_net` | `-0.0026 ± 0.0152` | `[-0.0098, +0.0039]` | `-0.17` | `0.7660` |
| `all` (`n=18`) | `q1_mean_net` | `-0.0055 ± 0.0257` | `[-0.0171, +0.0059]` | `-0.21` | `0.5798` |
| `all` (`n=18`) | `p1_zero_net` | `-0.0006 ± 0.0327` | `[-0.0159, +0.0141]` | `-0.02` | `0.9323` |
| `all` (`n=18`) | `p1_mean_net` | `+0.0033 ± 0.0341` | `[-0.0121, +0.0189]` | `+0.10` | `0.3692` |
| `taxonomic` (`n=8`) | `q1_zero_net` | `-0.0033 ± 0.0126` | `[-0.0118, +0.0046]` | `-0.26` | `0.5469` |
| `taxonomic` (`n=8`) | `q1_mean_net` | `-0.0145 ± 0.0291` | `[-0.0319, +0.0053]` | `-0.50` | `0.1484` |
| `taxonomic` (`n=8`) | `p1_zero_net` | `-0.0019 ± 0.0505` | `[-0.0365, +0.0313]` | `-0.04` | `0.6406` |
| `taxonomic` (`n=8`) | `p1_mean_net` | `+0.0009 ± 0.0513` | `[-0.0330, +0.0343]` | `+0.02` | `0.8438` |
| `spelling` (`n=6`) | `q1_zero_net` | `+0.0038 ± 0.0081` | `[-0.0016, +0.0098]` | `+0.47` | `0.4375` |
| `spelling` (`n=6`) | `q1_mean_net` | `-0.0060 ± 0.0234` | `[-0.0252, +0.0078]` | `-0.26` | `1.0000` |
| `spelling` (`n=6`) | `p1_zero_net` | `+0.0018 ± 0.0054` | `[-0.0021, +0.0057]` | `+0.33` | `0.6875` |
| `spelling` (`n=6`) | `p1_mean_net` | `+0.0053 ± 0.0078` | `[-0.0002, +0.0110]` | `+0.68` | `0.2188` |
| `context` (`n=4`) | `q1_zero_net` | `-0.0105 ± 0.0257` | `[-0.0348, +0.0115]` | `-0.41` | `0.6250` |
| `context` (`n=4`) | `q1_mean_net` | `+0.0133 ± 0.0123` * | `[+0.0040, +0.0237]` | `+1.08` | `0.1250` |
| `context` (`n=4`) | `p1_zero_net` | `-0.0017 ± 0.0063` | `[-0.0063, +0.0043]` | `-0.27` | `0.6250` |
| `context` (`n=4`) | `p1_mean_net` | `+0.0052 ± 0.0176` | `[-0.0085, +0.0189]` | `+0.30` | `0.8750` |

#### Contrast: `7C_S1_Swaps_k5`

| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `all` (`n=18`) | `w1_mlp_minus_upstream` | `+0.1081 ± 0.2072` * | `[+0.0182, +0.2037]` | `+0.52` | `0.0539` |
| `all` (`n=18`) | `wk_mlp_minus_upstream` | `-0.0414 ± 0.1357` | `[-0.1096, +0.0096]` | `-0.30` | `0.4233` |
| `all` (`n=18`) | `endpoint_mlp_minus_upstream` | `-0.0076 ± 0.0695` | `[-0.0414, +0.0213]` | `-0.11` | `0.5509` |
| `taxonomic` (`n=8`) | `w1_mlp_minus_upstream` | `+0.2732 ± 0.1797` * | `[+0.1490, +0.3824]` | `+1.52` | `0.0156` |
| `taxonomic` (`n=8`) | `wk_mlp_minus_upstream` | `-0.0638 ± 0.1886` | `[-0.1993, +0.0312]` | `-0.34` | `0.6406` |
| `taxonomic` (`n=8`) | `endpoint_mlp_minus_upstream` | `-0.0333 ± 0.0893` | `[-0.0947, +0.0204]` | `-0.37` | `0.3125` |
| `spelling` (`n=6`) | `w1_mlp_minus_upstream` | `-0.0517 ± 0.1303` | `[-0.1585, +0.0136]` | `-0.40` | `0.8438` |
| `spelling` (`n=6`) | `wk_mlp_minus_upstream` | `-0.0235 ± 0.1058` | `[-0.1093, +0.0387]` | `-0.22` | `1.0000` |
| `spelling` (`n=6`) | `endpoint_mlp_minus_upstream` | `-0.0029 ± 0.0183` | `[-0.0142, +0.0120]` | `-0.16` | `0.4375` |
| `context` (`n=4`) | `w1_mlp_minus_upstream` | `+0.0175 ± 0.0708` | `[-0.0394, +0.0744]` | `+0.25` | `0.8750` |
| `context` (`n=4`) | `wk_mlp_minus_upstream` | `-0.0235 ± 0.0185` * | `[-0.0392, -0.0078]` | `-1.27` | `0.1250` |
| `context` (`n=4`) | `endpoint_mlp_minus_upstream` | `+0.0367 ± 0.0617` | `[-0.0064, +0.0923]` | `+0.59` | `0.6250` |

---

### Paper-Ready Artifact Path Index

| Dossier Section | Authoritative Source Artifact(s) |
| :--- | :--- |
| Section 1 (Ledger & Hygiene) | `artifacts/**/chains_pilot.json`, `artifacts/**/*metrics.jsonl`, `artifacts/**/*eval_summary.json`, `configs/*.yaml` |
| Section 2 (Stage 0 Pilot & Diagnostics) | `artifacts/smoke_metrics.jsonl`, `artifacts/mix_sweep/*`, `artifacts/pilot_runs/*`, `artifacts/pilot_diagnostics.json` |
| Section 3 (Stage 0 V2 Verification) | `artifacts/v2_pilot/chains_pilot.json`, `artifacts/v2_pilot/runs/*` |
| Section 4 (Stage 1 Pythia-160M V3) | `artifacts/v3_main_pythia160m/chains_pilot.json`, `artifacts/v3_main_pythia160m/results/*` |
| Section 5 (Stage 2 SmolLM2-360M V4) | `artifacts/v4_main_smollm2_360m/chains_pilot.json`, `artifacts/v4_main_smollm2_360m/results/*`, `artifacts/v4_main_smollm2_360m/smoke_metrics.jsonl` |
| Section 6 (Stage 3A SmolLM2-360M V4.1) | `artifacts/v4_1_smollm2_disjoint/chains_pilot.json`, `artifacts/v4_1_smollm2_disjoint/results/*` |
| Section 7 (Stage 3B Level 8 Grad Gating) | `artifacts/v5_level8_grad_gating/results/*`, `artifacts/v3_1_pythia160m_disjoint/root_neurons_pilot.json`, `artifacts/v4_1_smollm2_disjoint/root_neurons_pilot.json` |
| Section 8 (Track 1 Exp 1 PolyPythias) | `artifacts/exp1_polypythias/exp1_polypythias_results.json`, `artifacts/exp1_polypythias/exp1_report.md` |
| Section 9 (Track 2 Full Level 7 Sweep) | `artifacts/level7_full_sweep/level7_full_sweep_results.json`, `artifacts/level7_full_sweep/level7_report.md` |
| Section 10 (Stage 4A/4B/4C Upgrade Sprint) | `artifacts/v3_1_pythia160m_disjoint/results/*`, `artifacts/v4_1_smollm2_disjoint/results/*`, `artifacts/v5_level8_grad_gating/results/*`, `artifacts/v6_smollm2_1_7b/*`, `artifacts/level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json` |
| Section 10 (Track 3 Paired Statistical Suite) | `artifacts/paper_stats/master_tables.json`, `artifacts/paper_stats/master_tables.md` |

---
