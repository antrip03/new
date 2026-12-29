# AGENTS.md — Recursive Generalization Research Repo Rules

## Project Goal
We are implementing a causal continued-pretraining and mechanistic interpretability pipeline testing **Recursive Generalization** in LLM MLP neurons (`root -> w1 -> ... -> wk -> endpoint`) across four experimental conditions (Full Chain, Masked, Close-Word Swap, Unrelated Filler). Read `SPEC.md` before planning or editing any module.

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

## Compute & Cost Guardrails (Modal vs. Local/Kaggle)
- **Authorized Cloud Execution (`modal run --detach` & `kaggle kernels push`):** Antigravity is authorized to execute `modal run --detach` and `kaggle kernels push` using credentials loaded via `src/rg/run_with_secrets.py` (from `secrets.sh`) **only when the user explicitly requests a run**, subject to a hard safety cap of **at most 68 runs** covering Stage 1 + Stage 2 + Stage 3A (4 runs) + Stage 3B (12 runs) + Stage 4A (10 runs) + Stage 4B (6 runs) + Stage 4C (4 runs, subject to hard \$30 Stage 4 spend guard) unless the user explicitly approves a larger sweep.
- **Secret Hygiene (NEVER VIOLATE):** `secrets.sh` MUST remain gitignored and untracked. NEVER print, echo, log, or write any secret values from `secrets.sh` into stdout, logs, configs, or repository files.
- **Local Dry-Run Gate:** Every training or evaluation script must pass `pytest` AND a fast local CPU dry run using a tiny 2-layer dummy `GPTNeoXConfig` (e.g., `hidden_size=64, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4`) before any Modal run is proposed.
- **Model Scope Order:** Implement and verify 100% of the pipeline on `EleutherAI/pythia-160m` (`revision="step64000"`) first. Keep model/tokenizer abstractions clean so `HuggingFaceTB/SmolLM2-360M` can be plugged in without rewriting core logic.

## Repo Layout & Engineering Standards
- `src/rg/` — core Python package (`tokenizer_audit.py`, `chain_gen.py`, `corpus_builder.py`, `neuron_screen.py`, `metrics.py`, `probes.py`, `train_modal.py`).
- `configs/` — YAML/JSON experiment configs (no hardcoded hyperparameters in scripts).
- `tests/` — `pytest` unit and invariant tests (token parity, zero-leakage scrubbing, 1-token round-trip, metric sanity on planted signals).
- `notebooks/` — standalone Kaggle 2x T4 evaluation scripts/notebooks.
- Always use fixed random seeds, deterministic data generation, and log experiment configs + metrics to JSONL and/or Weights & Biases (`wandb`).
- Always start each milestone by presenting an implementation plan and waiting for approval before modifying files.
