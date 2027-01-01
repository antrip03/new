# AGENTS.md — Recursive Generalization Research Repo Rules & Persistent Memory

> **Persistent Session Memory:** Every new Remote Agent session MUST read this file before planning, editing, or launching any job. Do NOT re-run or overwrite completed work listed below.

## Project Goal
- **Target Venue:** **ICML 2027** submission (*Recursive Generalization* — mechanistic analysis of 3-hop recursive generalization `root -> w1 -> ... -> wk -> endpoint` in LLM MLP neurons across Pythia GELU and SmolLM2 SwiGLU, comparing four causal conditions: `full_chain`, `masked`, `close_swap`, `unrelated_filler`).
- **Abstract Deadline:** **January 14, 2027**.
- **Reference Docs:** Always inspect `SPEC.md`, `artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`, `results/icml_rev_v1/PHASE1_EXECUTION_REPORT.md`, `results/icml_rev_v1/phase1_summary.json`, `results/icml_rev_v1/PHASE2_EXECUTION_REPORT.md`, `results/icml_rev_v1/phase2_summary.json`, `artifacts/paper_stats/master_tables.json`, and `results/icml_rev_v1/phase2/spawned_jobs.json` before modifying experiments or launching jobs.

## Completed Work (DO NOT Re-Run or Overwrite)
- **Stage 1–4C Baselines & Backups:**
  - All Stage 0–4C checkpoints, logs, compiled tables (`artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`), and backups under `results/icml_rev_v1/backups/` (`master_tables_pre_rev1.json`, `master_tables_pre_phase1_5.json`) MUST remain intact and untouched.
- **Phase 0 ($0 Local/CPU) & Phase 1 (~$14.80):**
  - Points **1, 2, 10, 11, 18, 30, 31, 32** complete (see `results/icml_rev_v1/PHASE1_EXECUTION_REPORT.md` & `results/icml_rev_v1/phase1_summary.json`).
  - Within-family SwiGLU scaling ladder (`SmolLM2-135M -> 360M -> 1.7B`) complete (seed 42).
  - All Phase 1.5 / Phase 2 corpora generated, verified, and committed (`v3_1_*`, `v4_1_*`, `v4_1_smollm2_batch2`, `direct_1hop`, `shuffled_assoc`, `co_occurring`, `pythia_pure_t1`, `pythia_pure_t2`).
- **Phase 1.5 + Phase 2 Waves 1–5 — 100% COMPLETE & COMMITTED (98 / 98 Runs, DO NOT Re-Run):**
  - **Job 1 (`results/icml_rev_v1/phase1_5/job1_t1_t2/`):** **12/12 COMPLETE** (`Pythia-160M` pure-T1 & pure-T2 × `unblocked` / `gate_embed_only` / `gate_attn_only` × seeds `42, 137`).
  - **Wave 1 (`18/18` COMPLETE):** `Pythia-160M s2025` (4 conds, combining `phase1_5/job2_parity_l8/` + `phase2/wave1/`), `SmolLM2-360M s2025` (4 conds), `SmolLM2-360M` Level 8 `s137` all 5 gated modes (+ Stage 3A `unblocked`), `SmolLM2-360M` Job 3A (`direct_1hop`, `shuffled_assoc` × `s42, s137`).
  - **Wave 2 (`16/16` COMPLETE):** `SmolLM2-1.7B` 3-seed parity (`s137, s2025` × 4 conds), paired single-edge cuts (`incoming_cut`, `outgoing_cut` `s137`), Job 3B (`direct_1hop`, `shuffled_assoc` × `s42, s137`), and 2-seed Level 7A + 7B (`FC -> MK` activation patching & directional steering) + 7C (`s137, s2025`).
  - **Wave 3 (`22/22` COMPLETE):** `Pythia-410M` & `Pythia-1.4B` @ `step64000` (2 N1 screens + 16 train+eval across 4 conds × `s42, s137` + 4× Level 7A/7C sweeps + Page's L across `160M -> 410M -> 1.4B`).
  - **Wave 4 (`18/18` COMPLETE):** Batch 2 (+18 fresh chains) on `SmolLM2-360M` & `SmolLM2-1.7B` (2 N1 screens + 16 train+eval across 4 conds × `s42, s137` + 36-chain stratified pooling).
  - **Wave 5 (`24/24` COMPLETE):** Matched 4-condition `co_occurring` suite on `Pythia-160M`, `SmolLM2-360M`, and `SmolLM2-1.7B` (`s42, s137`) + `co_occurring` vs. `separate` DiD analysis.
  - **Step 3 Statistical Aggregation & Reports — COMPLETE:** Generated via `scripts/compile_phase2_report.py` into `results/icml_rev_v1/PHASE2_EXECUTION_REPORT.md`, `results/icml_rev_v1/phase2_summary.json`, and updated `artifacts/paper_stats/master_tables.json` / `master_tables.md` (with `results/icml_rev_v1/backups/` untouched).

## Active Compute Accounts & Hardened Execution Protocol (STRICT)
- **Phase 2 Multi-Account Spend Summary ($185.76 total compute, $0.00 overage billed, 0 active containers):**
  - `guneesh-g` (primary): Dec 31 `$39.67` + Jan 1 `$45.12` (final 3 `1.7B` runs executed on H100 via `run_train_and_eval_h100` in 22 min at `$1.93/run`).
  - `guneesh0601` (retired after Jan 1 cap): Dec 31 `$12.13` + Jan 1 `$29.15` (`$0.85` under `$30`).
  - `abcoikcns`: Jan 1 `$29.86` (`$0.14` under `$30`).
  - `anshultripathi002`: Jan 1 `$29.83` (`$0.17` under `$30`).
  - **Deployed Persistent App:** `rg-phase2` (`src/rg/phase2_modal.py`), persistent Volume v2: **`rg-phase2-vol`** (configurable via `RG_PHASE2_VOLUME`), persistent Modal Secret: **`rg-phase2-secrets`** (`HF_TOKEN`, `WANDB_API_KEY`).
- **Zero-Disruption Protocol (NEVER VIOLATE for any future GPU runs):**
  1. **`modal deploy` + `.spawn()` ONLY:** NEVER use `modal run`, `modal run --detach`, `local_entrypoint` + `.remote()`, or long-blocking `.get()` loops. Launch all jobs via `scripts/phase2_orchestrator.py` and record every `call_id` immediately in `results/icml_rev_v1/phase2/spawned_jobs.json`, then commit + push.
  2. **Explicit Timeouts & Zero Silent Retries:** A10G/T4 functions use `timeout=14400`, A100-80GB/H100 functions use `timeout=28800`, all functions use `startup_timeout=900, retries=0`. Prefer `run_train_and_eval_h100` (`--use-h100`) for `1.4B`/`1.7B` runs (2.2× faster and cheaper than A100-80GB, zero preemptions).
  3. **Atomic `_DONE.json` & Strict Zero-Resume Policy:** Never resume from partial weight-only checkpoints (to avoid AdamW optimizer moment resets). Every run skips if `_DONE.json` exists, wipes any partial directory without `_DONE.json` before starting at step 0, and writes `_DONE.json` atomically only after BOTH training and evaluation succeed + `volume.commit()`.
  4. **Concurrency & Rate-Limit Guardrails:** Max **6 concurrent A10G** or **4 concurrent A100-80GB / H100** containers, staggered **12 seconds** between `.spawn()` calls; all HF models pre-cached onto `/vol/hf_cache` and loaded offline-first (`local_files_only=True`).
  5. **Dry-Run & Secret Hygiene:** Always pass `pytest` before modifying/deploying Modal code. NEVER print, echo, log, or commit secret values (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `MODEL_TOKEN_ID2`, `MODEL_TOKEN_SECRET2`, `MODEL_TOKEN_ID3`, `MODEL_TOKEN_SECRET3`, `HF_TOKEN`, `WANDB_API_KEY`, `KAGGLE_API_TOKEN`, `secrets.sh`).

## Deferred / Optional Follow-Up
- **Wave 6 (Conditional Stretch — DEFERRED under Option 28B):** `allenai/OLMo-2-0425-1B` (4 conds × `s42, s137` + Level 7A/7C) was skipped cleanly after Waves 1–5 closed all mandatory reviewer points; paper uses the completed dual-family scaling ladders (`Pythia` GELU `160M -> 410M -> 1.4B` and `SmolLM2` SwiGLU `135M -> 360M -> 1.7B`). Only launch Wave 6 if the user explicitly requests and funds it.

## Hard Scientific Guardrails (NEVER VIOLATE)
1. **NO LoRA / PEFT / Layer Freezing (`R3` is banned):** Continued pretraining MUST be full-parameter bf16 (`R1`).
2. **NO Embedding Matrix Resizing (`T3` is banned):** Do NOT call `tokenizer.add_tokens` or `model.resize_token_embeddings`.
3. **NO LLM-as-a-Judge (`M3`) or Raw Activation Thresholds (`M2`):** All selectivity and behavioural metrics must be fully automated, scale-free, and judge-free (`M1+`, `P1`, `Q1`).
4. **NO SAEs/Crosscoders as Primary Unit (`N3`):** Primary tracked units are raw MLP neurons selected via AUROC + causal attribution (`N1`).
5. **Strict Parity & Zero-Leakage Invariants:** Matched token budgets (±1%), identical `endpoint` exposure counts, zero non-adjacent hop co-occurrence in `separate` (`D1`), zero real-root property leakage in `endpoint` sentences (`Q1`), strictly disjoint train/eval templates.
