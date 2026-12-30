# AGENTS.md — Recursive Generalization Research Repo Rules & Persistent Memory

> **Persistent Session Memory:** Every new Remote Agent session MUST read this file before planning, editing, or launching any job. Do NOT re-run or overwrite completed work listed below.

## Project Goal
- **Target Venue:** **ICML 2027** submission (*Recursive Generalization* — mechanistic analysis of 3-hop recursive generalization `root -> w1 -> ... -> wk -> endpoint` in LLM MLP neurons across Pythia GELU and SmolLM2 SwiGLU, comparing four causal conditions: `full_chain`, `masked`, `close_swap`, `unrelated_filler`).
- **Abstract Deadline:** **January 14, 2027**.
- **Reference Docs:** Always inspect `SPEC.md`, `artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`, `results/icml_rev_v1/PHASE1_EXECUTION_REPORT.md`, and `results/icml_rev_v1/phase1_summary.json` before modifying experiments or analysis scripts.

## Completed Work (DO NOT Re-Run or Overwrite)
- **Stage 1–4C Baselines & Backups:**
  - All Stage 0–4C checkpoints, logs, compiled tables (`artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`), and backups under `results/icml_rev_v1/backups/` (`master_tables_pre_rev1.json`, `master_tables_pre_phase1_5.json`) MUST remain intact and untouched.
- **Phase 0 (\$0 Local/CPU) & Phase 1 (~\$14.80):**
  - Points **1, 2, 10, 11, 18, 30, 31, 32** complete (see `results/icml_rev_v1/PHASE1_EXECUTION_REPORT.md` & `results/icml_rev_v1/phase1_summary.json`).
  - Within-family SwiGLU scaling ladder (`SmolLM2-135M -> 360M -> 1.7B`) complete (seed 42).
  - Phase 1.5 / Phase 2 corpora already generated, verified, and committed:
    - Batch 2 (`artifacts/v4_1_smollm2_batch2/`, 18 brand-new chains, 0 cross-batch collisions).
    - `direct_1hop` & `shuffled_assoc` shards in `artifacts/v3_1_pythia160m_disjoint/corpus_pilot/separate/` and `artifacts/v4_1_smollm2_disjoint/corpus_pilot/separate/`.
    - Pure-T1 vs. Pure-T2 taxonomic corpora in `artifacts/icml_rev_v1_5/pythia_pure_t1/` and `artifacts/icml_rev_v1_5/pythia_pure_t2/` (plus configs `configs/v15_*`).
- **Phase 1.5 Completed Runs (on `guneesh0601` bridge account / `rg-pilot-vol`):**
  - **Job 1 (`results/icml_rev_v1/phase1_5/job1_t1_t2/`):** **12/12 COMPLETE** (`Pythia-160M` pure-T1 & pure-T2 × `unblocked` / `gate_embed_only` / `gate_attn_only` × seeds `42, 137`; all 12 `*_eval_summary.json` in repo; checkpoints & `metrics.jsonl` on `rg-pilot-vol`).
  - **Job 2 (`Pythia-160M` V3.1 `seed 2025`):** **4/4 trained to step 2000** on `rg-pilot-vol` (`full_chain` eval complete & in repo; `masked`, `close_swap`, `unrelated_filler` await T4 `--action eval` only).
  - **Stage 3A `SmolLM2-360M` V4.1 `unblocked` `seed 137`:** Already complete in `artifacts/v4_1_smollm2_disjoint/results/` (do NOT re-run `unblocked` for Level 8 `seed 137`).

## Budget & Account Guardrails (STRICT)
- **Active Account (\$30 Bridge Modal Account — workspace `guneesh0601`, volume `rg-pilot-vol`):**
  - **Hard spend cap: ≤ \$27.00 total** (keep ~\$3.00 buffer) — reserved for **Phase 1.5 ONLY**.
  - As of 2026-12-30, `\$8.71` in Ephemeral Apps credits has been spent (Volumes free via Free Storage), leaving **\$18.29 remaining** under the \$27.00 cap (`\$21.29` raw credits left).
  - Always check `modal billing summary` before launching new batches.
  - **ALWAYS use `modal run --detach`** so Modal jobs survive client/VM disconnects.
- **Teammate Account (\$200 Modal Account):**
  - Reserved for **Phase 2** (`scripts/run_phase2_teammate.sh` and any overflow `SmolLM2-1.7B` runs). **DO NOT launch Phase 2 jobs on the \$30 bridge account.**
- **Versioning & Persistence:**
  - Never overwrite existing checkpoints or results; write all new outputs under versioned folders (`results/icml_rev_v1/phase1_5/...`).
  - Commit and push results to GitHub after every completed job.
- **Dry-Run & Cost Gate:**
  - Always dry-run any new/modified training or evaluation script locally (`pytest` + tiny 2-layer dummy `GPTNeoXConfig` CPU dry run) AND print exact estimated GPU cost before launching any Modal job.
  - Only launch cloud runs (`modal run --detach` / `kaggle kernels push`) when the user explicitly approves/requests a run.
- **Secret Hygiene (NEVER VIOLATE):**
  - `secrets.sh` MUST remain gitignored and untracked.
  - NEVER print, echo, log, or write any secret values (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `HF_TOKEN`, `WANDB_API_KEY`, `KAGGLE_API_TOKEN`, or contents of `secrets.sh`) into stdout, logs, configs, or repository files.

## Current Phase 1.5 Queue (Points 6A/7/27, 12A, 37A, 5B-partial)
1. **Job 1 (`results/icml_rev_v1/phase1_5/job1_t1_t2/`):** `Pythia-160M` pure-T1 vs. pure-T2 gating (`unblocked` / `gate_embed_only` / `gate_attn_only`, seeds `42, 137`) — **DONE (12/12)**.
2. **Job 2 (`results/icml_rev_v1/phase1_5/job2_parity_l8/`):**
   - `Pythia-160M` V3.1 `seed 2025` (FC/MK/CS/UF): 4/4 trained; **3 T4 evals remaining** (`masked`, `close_swap`, `unrelated_filler`).
   - `SmolLM2-360M` V4.1 `seed 2025` (FC/MK/CS/UF): **4 full 2,500-step A10G runs + T4 evals remaining** (previous non-detached runs died at steps 850–900).
   - `SmolLM2-360M` V4.1 Level 8 gradient gating `seed 137` (`gate_root_neurons`, `gate_ctrl_neurons`, `gate_embed_only`, `gate_attn_only`, `gate_upstream`): **5 full 2,500-step A10G runs + T4 evals remaining** (previous non-detached runs died at steps 300–425; `unblocked` `seed 137` already complete in Stage 3A).
3. **Job 3 (`results/icml_rev_v1/phase1_5/job3_baselines/`):** `direct_1hop` & `shuffled_assoc` on `SmolLM2-360M` V4.1 (4 runs) and `SmolLM2-1.7B` V4.1 (4 runs), seeds `42, 137` — **0/8 started** (Note: 1.7B runs likely exceed the \$27 bridge cap and should be coordinated with Phase 2 \$200 account unless prioritized).
4. **Job 4 (if under cap):** `SmolLM2-1.7B` V4.1 Level 7B activation patching & directional steering (`seed 42`) — **0/1 started** (Note: `s42` 1.7B checkpoints are NOT on `guneesh0601`'s `rg-pilot-vol`; running on the bridge account requires retraining `FC+MK` `s42` first, or deferring to Phase 2 \$200 account).

## Hard Scientific Guardrails (NEVER VIOLATE)
1. **NO LoRA / PEFT / Layer Freezing (`R3` is banned):** Continued pretraining MUST be full-parameter bf16 (`R1`). Never freeze non-MLP layers or inject adapters.
2. **NO Embedding Matrix Resizing (`T3` is banned):** Do NOT call `tokenizer.add_tokens` or `model.resize_token_embeddings`. Use existing unused/ultra-rare 1-token vocab slots for semantic/taxonomic chains and length-controlled multi-token nonce strings for spelling chains (`T1`).
3. **NO LLM-as-a-Judge (`M3`) or Raw Activation Thresholds (`M2`):** All selectivity and behavioural metrics must be fully automated, scale-free, and judge-free (`M1+` and `P1`).
4. **NO SAEs/Crosscoders as Primary Unit (`N3`):** Primary tracked units are raw MLP neurons selected via AUROC + causal attribution (`N1`).
5. **Strict Parity & Zero-Leakage Invariants:**
   - All 4 conditions MUST have matched total token budgets (within ±1%) and identical `endpoint` exposure counts.
   - In the **Separate Documents** arm (`D1`), two non-adjacent hops (e.g., `root` and `endpoint`) MUST NEVER co-occur in the same training document.
   - All target real-root property words and direct category giveaways MUST be scrubbed from `endpoint` training sentences (`Q1`).
   - All evaluation/probe templates MUST be strictly disjoint from training templates.

## Repo Layout & Engineering Standards
- `src/rg/` — core Python package (`tokenizer_audit.py`, `chain_gen.py`, `corpus_builder.py`, `neuron_screen.py`, `metrics.py`, `probes.py`, `train_core.py`, `train_modal.py`, `level7_full_sweep.py`, `stats_suite.py`).
- `configs/` — YAML/JSON experiment configs (no hardcoded hyperparameters in scripts).
- `tests/` — `pytest` unit and invariant tests (token parity, zero-leakage scrubbing, 1-token round-trip, metric sanity on planted signals).
- `scripts/` — compilation, hygiene, mediation, and launch helper scripts (`run_phase2_teammate.sh`, `compile_phase1_report.py`, `compile_master_dossier.py`).
- `results/icml_rev_v1/` — versioned ICML 2027 revision reports, backups, and `phase1_5/` outputs.
- `notebooks/` — standalone Kaggle 2x T4 evaluation scripts/notebooks.
- Always use fixed random seeds, deterministic data generation, and log experiment configs + metrics to JSONL and/or Weights & Biases (`wandb`).
- Always present an implementation plan and wait for approval before modifying pipeline code or launching new GPU jobs.
