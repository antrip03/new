# AGENTS.md — Recursive Generalization Research Repo Rules & Persistent Memory

> **Persistent Session Memory:** Every new Remote Agent session MUST read this file before planning, editing, or launching any job. Do NOT re-run or overwrite completed work listed below.

## Project Goal
- **Target Venue:** **ICML 2027** submission (*Recursive Generalization* — mechanistic analysis of 3-hop recursive generalization `root -> w1 -> ... -> wk -> endpoint` in LLM MLP neurons across Pythia GELU and SmolLM2 SwiGLU, comparing four causal conditions: `full_chain`, `masked`, `close_swap`, `unrelated_filler`).
- **Abstract Deadline:** **January 14, 2027**.
- **Reference Docs:** Always inspect `SPEC.md`, `artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`, `results/icml_rev_v1/PHASE1_EXECUTION_REPORT.md`, `results/icml_rev_v1/phase1_summary.json`, and `results/icml_rev_v1/phase2/spawned_jobs.json` before modifying experiments or launching jobs.

## Completed Work (DO NOT Re-Run or Overwrite)
- **Stage 1–4C Baselines & Backups:**
  - All Stage 0–4C checkpoints, logs, compiled tables (`artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`), and backups under `results/icml_rev_v1/backups/` (`master_tables_pre_rev1.json`, `master_tables_pre_phase1_5.json`) MUST remain intact and untouched.
- **Phase 0 (\$0 Local/CPU) & Phase 1 (~\$14.80):**
  - Points **1, 2, 10, 11, 18, 30, 31, 32** complete (see `results/icml_rev_v1/PHASE1_EXECUTION_REPORT.md` & `results/icml_rev_v1/phase1_summary.json`).
  - Within-family SwiGLU scaling ladder (`SmolLM2-135M -> 360M -> 1.7B`) complete (seed 42).
  - All Phase 1.5 / Phase 2 corpora generated, verified, and committed (`v3_1_*`, `v4_1_*`, `v4_1_smollm2_batch2`, `direct_1hop`, `shuffled_assoc`, `co_occurring`, `pythia_pure_t1`, `pythia_pure_t2`).
- **Phase 1.5 Completed in Git (DO NOT Re-Run):**
  - **Job 1 (`results/icml_rev_v1/phase1_5/job1_t1_t2/`):** **12/12 COMPLETE** (`Pythia-160M` pure-T1 & pure-T2 × `unblocked` / `gate_embed_only` / `gate_attn_only` × seeds `42, 137`).
  - **Job 2A (`results/icml_rev_v1/phase1_5/job2_parity_l8/`):** `Pythia-160M` V3.1 `seed 2025` **`full_chain`, `masked`, `close_swap`** are **DONE IN GIT** (`eval_summary.json` + `metrics.jsonl`). Only `unrelated_filler` needs eval/run on `guneesh-g`.
  - **Stage 3A `SmolLM2-360M` V4.1 `unblocked` `seed 137`:** Already complete in `artifacts/v4_1_smollm2_disjoint/results/` (do NOT re-run `unblocked` for Level 8 `seed 137`).

## Active Compute Account & Hardened Execution Protocol (STRICT)
- **Active Account (\$200+ Modal Account — workspace `guneesh-g`, user `anshultrip002`):**
  - Starting compute credits used at Phase 2 kickoff (2026-12-30): `\$2.41` (Volumes free via Free Storage).
  - **Hard Safety Stop:** Keep **≥ \$20–\$25 buffer** under the `\$200+` account ceiling (check `modal billing summary` after EVERY wave before launching Wave N+1).
  - **Deployed Persistent App:** `rg-phase2` (`src/rg/phase2_modal.py`), persistent Volume v2: **`rg-phase2-vol`**, persistent Modal Secret: **`rg-phase2-secrets`** (`HF_TOKEN`, `WANDB_API_KEY`).
  - Legacy `$30` bridge account (`guneesh0601`, `\$16.14` spent) is retired — do NOT switch back to it.
- **Zero-Disruption Protocol (NEVER VIOLATE):**
  1. **`modal deploy` + `.spawn()` ONLY:** NEVER use `modal run`, `modal run --detach`, `local_entrypoint` + `.remote()`, or long-blocking `.get()` loops. Launch all jobs via `scripts/phase2_orchestrator.py` and record every `call_id` immediately in `results/icml_rev_v1/phase2/spawned_jobs.json`, then commit + push.
  2. **Explicit Timeouts & Zero Silent Retries:** A10G/T4 functions use `timeout=14400`, A100-80GB functions use `timeout=28800`, all functions use `startup_timeout=900, retries=0`.
  3. **Atomic `_DONE.json` & Strict Zero-Resume Policy:** Never resume from partial weight-only checkpoints (to avoid AdamW optimizer moment resets). Every run skips if `_DONE.json` exists, wipes any partial directory without `_DONE.json` before starting at step 0, and writes `_DONE.json` atomically only after BOTH training and evaluation succeed + `volume.commit()`.
  4. **Concurrency & Rate-Limit Guardrails:** Max **6 concurrent A10G** or **4 concurrent A100-80GB** containers, staggered **12 seconds** between `.spawn()` calls; all HF models pre-cached onto `/vol/hf_cache` and loaded offline-first (`local_files_only=True`).
  5. **Dry-Run & Secret Hygiene:** Always pass `pytest` before modifying/deploying Modal code. NEVER print, echo, log, or commit secret values (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `HF_TOKEN`, `WANDB_API_KEY`, `KAGGLE_API_TOKEN`, `secrets.sh`).

## Phase 2 Wave Queue (`scripts/phase2_orchestrator.py`)
- **Wave 1 (Remaining Phase 1.5, 14 A10G runs, ~\$18.84):** `Pythia-160M s2025 unrelated_filler`, `SmolLM2-360M s2025` (4 conds), `SmolLM2-360M Level 8 s137` (5 gated modes), `SmolLM2-360M direct_1hop` & `shuffled_assoc` (`s42, s137`).
- **Wave 2 (`SmolLM2-1.7B` Core Block, 14 A100 train+eval + 2 A100 Level 7A/7B/7C, ~\$40.10):** `s137, s2025` (4 conds), `s137` (`incoming_cut`, `outgoing_cut`), Job 3B (`direct_1hop`, `shuffled_assoc` `s42, s137`), Level 7A+7B+7C on `s137` & `s2025`.
- **Wave 3 (`Pythia` GELU Scaling Ladder, 2 screens + 8×410M A10G + 8×1.4B A100 + 4×L7, ~\$28.15):** `Pythia-410M` & `Pythia-1.4B` @ `step64000` (4 conds × `s42, s137` + Level 7A/7C + Page's L across `160M -> 410M -> 1.4B`).
- **Wave 4 (Batch 2 Replication +18 Chains, 2 screens + 8×360M A10G + 8×1.7B A100, ~\$33.51):** `SmolLM2-360M` & `SmolLM2-1.7B` (`s42, s137`).
- **Wave 5 (Matched `co_occurring` Suite, 8×160M + 8×360M + 8×1.7B, ~\$36.40):** `s42, s137` across all 4 conditions.
- **Wave 6 (Conditional Stretch — ONLY if ≥ \$30 remains after Wave 5):** `allenai/OLMo-2-0425-1B` (4 conds × `s42, s137` + Level 7A/7C).

## Hard Scientific Guardrails (NEVER VIOLATE)
1. **NO LoRA / PEFT / Layer Freezing (`R3` is banned):** Continued pretraining MUST be full-parameter bf16 (`R1`).
2. **NO Embedding Matrix Resizing (`T3` is banned):** Do NOT call `tokenizer.add_tokens` or `model.resize_token_embeddings`.
3. **NO LLM-as-a-Judge (`M3`) or Raw Activation Thresholds (`M2`):** All selectivity and behavioural metrics must be fully automated, scale-free, and judge-free (`M1+`, `P1`, `Q1`).
4. **NO SAEs/Crosscoders as Primary Unit (`N3`):** Primary tracked units are raw MLP neurons selected via AUROC + causal attribution (`N1`).
5. **Strict Parity & Zero-Leakage Invariants:** Matched token budgets (±1%), identical `endpoint` exposure counts, zero non-adjacent hop co-occurrence in `separate` (`D1`), zero real-root property leakage in `endpoint` sentences (`Q1`), strictly disjoint train/eval templates.
