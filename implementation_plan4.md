# Milestone 4 Implementation Plan: Continued-Pretraining Trainer (`C2`, `R1`), Modal Wrapper & Checkpoint Evaluator

This plan covers building the full-parameter continued-pretraining engine (`R1`), thin Modal GPU wrapper (without executing any paid `modal run`), Kaggle/Modal checkpoint evaluator, and local CPU `pytest` dry-run gate, strictly following [AGENTS.md](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/AGENTS.md) and [SPEC.md](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/SPEC.md).

> [!IMPORTANT]
> **Hard Guardrails Honored**
> - **Strict `R1` Full-Parameter Training:** Every model parameter has `requires_grad=True` (verified explicitly by runtime assertion and `pytest`). Zero LoRA, zero PEFT, zero layer freezing, zero `add_tokens` / `resize_token_embeddings`.
> - **Zero Modal Execution:** `src/rg/train_modal.py` is validated locally via `ast.parse` + import/unit tests without ever invoking paid `modal run` commands.
> - **Strict `D1` Separate-Arm Packing Isolation:** In `separate` arm, sequence packing guarantees **at most one chain document per chain per `seq_len` window**, preventing non-adjacent hops from ever co-occurring inside the same causal attention context across `<|endoftext|>` boundaries.
> - **Local CPU Dry-Run Gate:** Full training + MLP checkpoint round-trip + `eval_checkpoints.py` verified end-to-end on a tiny 2-layer dummy `GPTNeoXForCausalLM` (`hidden_size=64, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4`) and dummy `LlamaForCausalLM`.

---

## 1. Planned Files

```text
recursive_generalisation/
├── configs/
│   └── train_pilot.yaml          # R1 bf16 full-param config, AdamW + warmup, mix sweep, replay cache, checkpoint cadence
├── src/
│   └── rg/
│       ├── train_core.py         # MixedReplayDataset, full-param R1 training loop, MLP-only & full checkpoint utilities
│       ├── train_modal.py        # Thin Modal wrapper (Image, Volume, cache_pile_replay, run_pilot_train, --smoke-test)
│       └── eval_checkpoints.py   # Single-load MLP-patching M1+ trajectory evaluator + full-ckpt P1/Q1 scorer -> eval_summary.json
└── tests/
    └── test_training.py          # CPU dry-run pytest gate (R1 all-params updated, warmup, bit-exact MLP ckpt, eval_checkpoints, Modal parse)
```

---

## 2. Detailed Module Designs

### 2.1 `configs/train_pilot.yaml`
All hyperparameters cleanly externalized:
- **Model:** `EleutherAI/pythia-160m`, `revision: "step64000"`, `dtype: "bfloat16"`.
- **Optimizer & Schedule:** `AdamW` (`lr: 3.0e-4`, `betas: [0.9, 0.95]`, `weight_decay: 0.1` on 2D+ weights / `0.0` on biases & LayerNorms, `grad_clip: 1.0`, `warmup_steps: 100` linear warmup, `lr_schedule: "cosine"`, `min_lr_ratio: 0.1`).
- **Training Budget:** `seq_len: 512`, `micro_batch_size: 16`, `grad_accum_steps: 2` (`16,384` tokens/step), `max_steps: 1000` (`~16.4M` tokens/run), `chain_mix_ratio: 0.03` (Stage 0 sweep `{0.01, 0.03, 0.05}`).
- **Base Replay & Validation:** `monology/pile-uncopyrighted` cached slice (`pile_cache_train_tokens: 20_000_000`, fixed `pile_cache_val_sequences: 100` evaluated every `100` steps, `val_drift_tolerance: 0.15`, `pile_cache_bg_sentences: 1500` for `M1+`).
- **Checkpointing:** Full model saved at `start` (step 0), `mid` (`max_steps // 2`), and `end` (`max_steps`); lightweight MLP-only state dicts saved every `100` steps.
- **Curriculum & Logging:** Supports `schedule: "E1"` (simultaneous) and `"E2"` (staged 3-phase curriculum via JSONL `phase` field), JSONL logging (`metrics.jsonl`), and opt-in `wandb` (`wandb_enabled: false` by default).

### 2.2 `src/rg/train_core.py`
1. **Deterministic `MixedReplayBatcher` / Dataset:**
   - Pre-tokenizes each chain document standalone (`encode(text, add_special_tokens=False)`) so the **leading-space invariant** is preserved bit-for-bit with zero cross-boundary BPE re-tokenization.
   - Interleaves chain documents with cached base-corpus replay sequences separated by `<|endoftext|>` (`eos_token_id`), packing to exact `seq_len`.
   - **Window-Level `D1` Isolation:** In `separate` arm, enforces at most **one document per `chain_id`** inside any single `seq_len` packed sequence (because a ~16-token chain doc inside a 512-token sequence is naturally ~3.1%, this matches `{1%, 3%, 5%}` cleanly with zero cross-hop attention leakage across `<|endoftext|>`!).
   - Returns `(input_ids, labels, is_chain_mask)` where `is_chain_mask` (`BoolTensor[B, seq_len]`) enables exact, zero-overhead separation of `train_loss`, `chain_loss`, and `replay_loss` from a single forward pass.
   - Supports `E2` staged curriculum by filtering chain docs to the active phase (`1`, `2`, or `3`) based on `step / max_steps`.
2. **Architecture-Agnostic Checkpointing Utilities:**
   - `get_mlp_parameter_names(model)` / `save_mlp_checkpoint(model, path, metadata)`: extracts exact MLP parameters (`.mlp.dense_h_to_4h.*` & `.mlp.dense_4h_to_h.*` for Pythia/GPT-NeoX; `.mlp.gate_proj.*`, `.mlp.up_proj.*`, `.mlp.down_proj.*` for SmolLM2/Llama) into a compact `.pt` checkpoint.
   - `load_mlp_checkpoint_into_model(model, path)`: validates exact key set equality (zero silent partial loads) and copies weights in-place under `torch.no_grad()`.
   - `save_full_checkpoint(model, tokenizer, dir_path, metadata)` for `start`, `mid`, `end`.
3. **Full-Parameter Training Loop (`run_training`):**
   - Explicitly asserts `all(p.requires_grad for p in model.parameters())` (`R1` guardrail).
   - Supports CUDA `bfloat16` autocast (and CPU `float32` for local dry runs).
   - Evaluates held-out `base_val_loss` at step `0`, every `val_every_steps`, and at `max_steps`, flagging drift if `base_val_loss - start_val_loss > val_drift_tolerance`.
   - Logs structured records (`step`, `lr`, `train_loss`, `chain_loss`, `replay_loss`, `base_val_loss`, `val_drift_flagged`, `chain_token_fraction`, `tokens_seen`) to `metrics.jsonl` (and `wandb` if enabled).

### 2.3 `src/rg/train_modal.py`
Thin Modal orchestration wrapper (cleanly importable & AST-validatable locally even when `modal` is not installed or authenticated):
- Container `Image` with PyTorch, `transformers`, `tokenizers`, `datasets`, `pyyaml`, `numpy`, `wordfreq`, `wandb`, and local `rg` source + `configs/` + `artifacts/`.
- Persistent `modal.Volume` (`rg-pilot-vol` mounted at `/vol`) storing cached Pile replay shards and run outputs.
- **`cache_pile_replay` (CPU):** Downloads and caches deterministic `train_tokens.npy`, `val_sequences.npy` (100 × 512), and `bg_sentences.jsonl` (1,500 random Pile sentences) once onto `/vol/pile_cache/pythia-160m/`.
- **`run_pilot_train` (GPU `L4` default, `A10G` configurable):** Accepts `(condition, placement_arm, chain_mix_ratio, seed, max_steps, schedule, smoke_test, wandb_enabled)`. `--smoke-test` runs `max_steps=50` (`warmup_steps=10`, `mlp_ckpt=25`, `val=25`) for a `< $0.50` verification run. Writes full/MLP checkpoints + `metrics.jsonl` to `/vol/runs/{run_name}/` and commits the Volume.
- Local entrypoint printing exact `modal run` commands for manual user launch (never executed automatically).

### 2.4 `src/rg/eval_checkpoints.py`
Runs on Kaggle 2x T4, Modal, or locally on CPU:
- Loads `chains_pilot.json`, `eval_probes_pilot.json`, `root_neurons_pilot.json`, and `eval_pilot.yaml`.
- Loads the starting `step64000` checkpoint **once**, then loops over all sorted MLP-only checkpoints (`checkpoints_mlp/step_*.pt`), patching MLP weights in-place via `load_mlp_checkpoint_into_model`.
- Extracts Background Corpus activations once per checkpoint (amortized across all 5 chains), then computes `M1+` (`AUROC`, 1,000-resample bootstrap 95% CI, `SMD`, `Background AUPRC`) per chain and hop (`root`, `w1`, `wk`, `endpoint`, `endpoint_sibling`) for both:
  - Top-`k` (`k in {1, 5, 10}`) `N1` root neurons (mean neuron activation + mean per-neuron metrics).
  - Layer- and baseline-norm-matched random control neurons (`k in {1, 5, 10}`).
- Runs `analyze_trajectory` (3-gate discrete **Reach** + change-point `t_onset`, slope, AUC) over the checkpoint steps per chain/hop.
- Loads each full checkpoint (`start`, `mid`, `end`), computes `P1`/`Q1` behavioural probes (`evaluate_behavioural_probes`), AND also records full-model `M1+` metrics at `start`/`mid`/`end` so MLP-only patching vs full-model drift can be directly compared!
- Exports `eval_summary.json` (plus CLI script `rg-eval-checkpoints` in `pyproject.toml`).

---

## 3. Verification Plan (`tests/test_training.py`)

All tests run fast and offline on CPU using the tiny 2-layer dummy `GPTNeoXForCausalLM` (`hidden_size=64, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4`):
1. **Separate-Arm Window Isolation & `E2` Curriculum Test:** Verifies no single packed sequence contains two docs from the same chain in `separate`, chain words keep exact token IDs, `chain_mix_ratio` is honored, and `E2` restricts chain docs by phase (`1 -> 2 -> 3`).
2. **6-Step `R1` Full-Parameter Dry-Run Test:** Runs `run_training` for 6 steps (`warmup_steps=4`), asserting:
   - **Every trainable parameter** in `model.named_parameters()` receives a non-zero update (strict `R1`, zero frozen layers).
   - Linear LR warmup increases strictly monotonically over steps `1..4`.
   - `train_loss`, `chain_loss`, `replay_loss`, and `base_val_loss` are finite and logged to `metrics.jsonl`.
   - Full checkpoints exist at `start` (0), `mid` (3), and `end` (6), and MLP-only checkpoints exist at `0`, `3`, `6`.
3. **Bit-Exact MLP Checkpoint Round-Trip & Llama Compatibility Test:** Verifies `save_mlp_checkpoint` + `load_mlp_checkpoint_into_model` reproduces bit-exact logits and MLP activations on `GPTNeoXForCausalLM` and works identically on `LlamaForCausalLM` (`gate_proj`, `up_proj`, `down_proj`).
4. **End-to-End `eval_checkpoints.py` Dry-Run Test:** Evaluates the saved 6-step dummy run checkpoints and validates `eval_summary.json` schema (`m1_trajectories`, `control_trajectories`, `trajectory_analysis`, `behavioural_probes` for `start`/`mid`/`end`).
5. **Modal Wrapper Local Validation Test:** Confirms `src/rg/train_modal.py` parses cleanly via `ast.parse` and validates cleanly on import without requiring a live Modal token or `modal` CLI execution.

---

## 4. Open Question Before Coding

One quick detail to confirm:
- **MLP-only checkpoint patching vs full-checkpoint `M1+`:** Because `R1` updates all weights (embeddings, attention, and MLPs), patching MLP-only weights onto the base `step64000` weights measures MLP-only evolution while full checkpoints (`start`, `mid`, `end`) capture full-model drift. In `eval_checkpoints.py`, I plan to evaluate `M1+` across all MLP-only checkpoints (for fine-grained `t_onset` curves) **and** also compute full-model `M1+` alongside `P1`/`Q1` on `start`, `mid`, and `end` full checkpoints as a built-in fidelity cross-check (flagging if non-MLP drift causes MLP-only vs full-model `M1+` to diverge at `mid`/`end`). Does that look good to you?
