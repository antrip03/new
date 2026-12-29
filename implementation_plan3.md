# Milestone 3 Implementation Plan: Root-Neuron Screener (`N1`) & Automated Evaluation Suite (`M1+`, `P1`/`Q1`)

This plan covers the quick Milestone 2 slot-prefix cleanup (Step 0) plus the full CPU-runnable (and Kaggle 2x T4-exportable) `N1` Root-Neuron Screener, `M1+` selectivity & trajectory metrics, `P1`/`Q1` behavioural probe scorer with zero-ablation hooks, and `pytest` verification suite, strictly following [AGENTS.md](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/AGENTS.md) and [SPEC.md](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/SPEC.md).

> [!IMPORTANT]
> **Hard Guardrails Honored**
> - Zero Modal invocations; 100% locally runnable on CPU and exportable to Kaggle 2x T4.
> - Zero LLM-as-a-Judge (`M3`) or raw activation thresholds (`M2`); zero SAEs/crosscoders (`N3`).
> - Pure NumPy + PyTorch implementation (`scipy`/`sklearn` not required), deterministic with fixed seeds.
> - Local dry-run gate: all metrics, probes, zero-ablation hooks, and `N1` screening verified on a tiny 2-layer dummy `GPTNeoXForCausalLM` (`hidden_size=64, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4`) with planted causal signals before running `EleutherAI/pythia-160m` (`step64000`).

---

## 0. Step 0: Quick Milestone 2 Cleanup (`chain_gen.py` + Regeneration)

- **`src/rg/chain_gen.py`:** Add a per-chain diacritic-normalized 2-character prefix uniqueness guard (`strip_diacritics(word.lower())[:2]`) when assigning `w1`, `wk`, `wk_sibling`, `endpoint`, `endpoint_sibling`, and `filler` for `taxonomic`/`context` chains (preventing `déc`, `déf`, `dés` from landing together in `chain_04_anchor`). Use an available-pool index scan instead of a single monotonic cursor so skipped slots remain eligible for other chains.
- **`tests/test_corpus_builder.py`:** Add a regression assertion verifying all 7 roles within each `taxonomic`/`context` chain have distinct diacritic-normalized 2-character prefixes.
- **Regenerate Artifacts:** Re-run `python -m rg.corpus_builder --config configs/pilot_chains.yaml` to refresh `artifacts/chains_pilot.json`, `artifacts/eval_probes_pilot.json`, and `artifacts/corpus_pilot/`.

---

## 1. Planned Files & Config (`configs/eval_pilot.yaml`)

```text
recursive_generalisation/
├── configs/
│   └── eval_pilot.yaml              # All N1, M1+, trajectory, and P1/Q1 hyperparameters
├── src/
│   └── rg/
│       ├── metrics.py               # M1+ (AUROC + bootstrap CI, SMD, tie-safe Background AUPRC) & trajectory (3-gate Reach, t_onset)
│       ├── probes.py                # P1/Q1 length-normalized delta_log_p + top-1 acc + zero_ablate_mlp_neurons context manager
│       └── neuron_screen.py         # N1 root-neuron screener (AUROC + causal act*grad + layer-matched random controls + residual linear probe)
├── tests/
│   └── test_eval_suite.py           # Planted-signal dummy GPTNeoX unit tests + @pytest.mark.integration Pythia-160M test
└── artifacts/
    └── root_neurons_pilot.json      # Generated from EleutherAI/pythia-160m (step64000) after pytest passes
```

### `configs/eval_pilot.yaml`
All parameters externalized (zero hardcoded hyperparameters):
- `seed: 42`, `model_id: "EleutherAI/pythia-160m"`, `revision: "step64000"`
- `chains_path: "artifacts/chains_pilot.json"`, `eval_probes_path: "artifacts/eval_probes_pilot.json"`, `output_dir: "artifacts"`
- `screening`:
  - `k_values: [1, 5, 10]`
  - `exclude_early_layers: [0, 1]`
  - `min_variance_eps: 1.0e-8`
  - `min_auroc_screen: 0.65`
  - `residual_probe_cv_folds: 5`, `residual_probe_l2_reg: 1.0`
  - `baseline_invented_auroc_band: [0.30, 0.70]`
  - `batch_size: 32`, `device: "cpu"`
- `metrics`:
  - `bootstrap_resamples: 1000`, `bootstrap_alpha: 0.05`
  - `discrete_auroc_threshold: 0.75`, `persistence_checkpoints: 2`
  - `background_pool_size: 1000`, `smd_eps: 1.0e-8`
- `probes`:
  - `p1_root_margin_min: 0.5`, `batch_size: 32`, `device: "cpu"`

---

## 2. Module Designs

### 2.1 `src/rg/metrics.py` (`M1+` Selectivity & Trajectory Analysis)
Implemented in pure NumPy (fast, deterministic, zero `scipy`/`sklearn` dependency):
- **`compute_auroc(pos, neg)` & vectorized `compute_auroc_matrix(pos_2d, neg_2d)`:** Exact tie-aware Mann-Whitney U / midrank AUROC (returns `0.5` on constant vectors; scores all 36,864 Pythia neurons in milliseconds).
- **`bootstrap_auroc_ci(pos, neg, n_resamples=1000, alpha=0.05, seed=42)`:** Vectorized stratified resampling over `(pos, neg)` returning `(auroc, ci_low, ci_high)`.
- **`compute_smd(pos, neg, eps=1e-8)`:** Standardized mean difference `(mean_pos - mean_neg) / max(std_pooled, eps)` using unbiased pooled standard deviation with safe epsilon guard.
- **`compute_auprc(pos, background)`:** Exact **tie-grouped** step-function Precision-Recall AUC. Grouping equal activation scores prevents order-dependent bias so a generic "fires on everything" (or constant) neuron cleanly collapses to the base rate `N_pos / (N_pos + N_bg)` (e.g., `50 / 1050 ≈ 0.048`).
- **`evaluate_m1_selectivity(pos, matched_neg, background, ...)`:** Computes full `M1+` bundle (`auroc`, `auroc_ci_low`, `auroc_ci_high`, `smd`, `background_auprc`).
- **Trajectory Analysis:**
  - **`compute_discrete_reach(hop_trajectories, threshold=0.75, persistence_checkpoints=2)`:** Evaluates all 3 gates per hop (`auroc >= threshold`, `ci_low > 0.50`, holds for `>= 2` consecutive checkpoints) and reports both `furthest_passing_hop` and `contiguous_reach`.
  - **`detect_changepoint_onset(steps, values)`:** Piecewise flat-baseline-then-linear-ramp least-squares search over candidate onset steps `t_k` (closed-form OLS per `k`, constrained to `slope > 0`), compared against a flat null model via `r2_gain` / BIC so flat noise curves return `t_onset = None` while genuine emergence recovers `t_onset`, post-onset `slope`, and normalized trapezoidal `auc`.

### 2.2 `src/rg/probes.py` (`P1` + `Q1` Behavioural Scorer & Zero-Ablation Hooks)
- **`zero_ablate_mlp_neurons(model, layer_neuron_pairs)`:** Architecture-agnostic `@contextmanager` registering pre-hooks on `mlp.dense_4h_to_h` (GPT-NeoX / Pythia) or `mlp.down_proj` (Llama / SmolLM2) that clone the post-activation tensor and zero out specified `(layer_idx, neuron_idx)` units, cleanly removing all hooks on exit.
- **`score_continuations_log_prob(model, tokenizer, prompt, continuations, ...)`:**
  - Uses exact single-pass log-softmax scoring for 1-token targets (`encode(prompt + " " + target) == encode(prompt) + [tid]`, verified in Milestone 2) and automatically falls back to length-normalized multi-token conditional log-prob `sum(log P(t_i | prompt, t_{<i})) / len(t)` for multi-token continuations.
- **`score_p1_probes(...)`, `score_q1_probes(...)`, `evaluate_behavioural_probes(...)`:**
  - Scores length-normalized `delta_log_p = log P(target | prompt) - log P(distractor | prompt)` (reporting `vs_sibling`, `vs_unrelated`, and mean `delta_log_p`) plus secondary top-1 forced-choice accuracy across `root`, `endpoint`, and `endpoint_sibling`, with optional `ablate_neurons` support.

### 2.3 `src/rg/neuron_screen.py` (`N1` Root-Neuron Screener)
- **Architecture-Agnostic Activation & Residual Extractor (`extract_target_activations`):**
  - Reuses `_get_mlp_down_projections(model)` from `rg.tokenizer_audit` plus layer output hooks for residual stream (`gpt_neox.layers` / `model.layers`).
  - Batches sentences with attention masks and extracts activations at the **exact final token position** of the target word span (supporting both 1-token `T1` and 2-token `spelling`/`T2` words).
- **4-Step `N1` Screening Pipeline (`screen_root_neurons`):**
  1. **Variance & Early-Layer Filter:** Excludes dead/near-zero-variance neurons (`var <= min_variance_eps`) and `exclude_early_layers` (`[0, 1]` on 12-layer Pythia; configurable to `[0]` on 2-layer dummy model).
  2. **Held-Out AUROC:** Computes vectorized `AUROC(root_pos, root_matched_neg)` and `SMD` from `artifacts/eval_probes_pilot.json`.
  3. **Causal Attribution (`act * grad`):** Runs forward + backward passes over each chain's `root` `P1` prompts with scalar objective `logit(target_property) - mean(logit(distractors))` at the final prompt position, capturing `activation * grad` on MLP post-activations at the `root` word's final token position (filtering out passive `attr <= 0` passenger neurons).
  4. **Selection & Controls:**
     - Selects nested top-`k` (`k in {1, 5, 10}`) MLP neurons per root ranked by combined held-out AUROC and positive causal attribution.
     - Selects **layer- and activation-norm-matched random control neurons** (same layer, drawn deterministically from non-selected non-dead neurons closest in baseline activation norm).
     - Fits a **5-fold stratified CV L2-regularized residual-stream linear probe** per layer (fast dual Woodbury solve in pure NumPy) as a whole-model control.
- **Pre-Training Baseline Sanity Checks:**
  - Verifies each `root` clears `P1` base-model `delta_log_p >= p1_root_margin_min` (`0.5`) on `step64000`.
  - Evaluates selected top-10 root neurons on the chain's invented tokens (`w1`, `wk`, `endpoint`, `endpoint_sibling`, plus `filler` evaluated on held-out `M1_EVAL_TEMPLATES`) confirming baseline AUROC is near `0.50` before continued pretraining starts.
- **Exports:** `artifacts/root_neurons_pilot.json` + CLI entry point `rg-neuron-screen = "rg.neuron_screen:main"`.

---

## 3. Verification Plan (`tests/test_eval_suite.py` & Real Pythia-160M Run)

### Fast Offline CPU `pytest` Suite (`tests/test_eval_suite.py`)
Using a tiny 2-layer dummy `GPTNeoXForCausalLM` (`hidden_size=64, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4`) with mathematically planted neuron signals:
1. **Planted Selectivity & Background AUPRC Specificity Test:** Plants a target-selective neuron in Layer 1 (`AUROC > 0.85`, `SMD > 2.0`, `Background AUPRC > 0.70`, 1,000-resample bootstrap 95% CI excludes `0.50`), and plants a generic "fires on everything" neuron whose `Background AUPRC` collapses to near base rate (`< 0.15`).
2. **Trajectory 3-Gate Reach & Change-Point `t_onset` Test:** Verifies 3-gate Reach rejects a single-checkpoint noise spike, accurately computes Reach across persistent multi-hop curves, recovers a planted `t_onset` step within ±1 checkpoint, and returns `None` on flat noise.
3. **`P1`/`Q1` Scorer & Zero-Ablation Causal Drop Test:** Wires a planted Layer 1 neuron projecting onto `W_U[target] - W_U[distractor]`, verifies `delta_log_p > 0.5`, confirms `zero_ablate_mlp_neurons` sharply drops `delta_log_p`, verifies clean hook teardown restoring exact original scores, and tests `LlamaForCausalLM` hook compatibility.
4. **`N1` Screener End-to-End Dry Run:** Runs `screen_root_neurons` with `exclude_early_layers=[0]`, verifying Layer 0 exclusion, recovery of the planted causal neuron in top-`k`, non-overlapping layer-matched random controls, valid 5-fold CV residual probe AUROC, and clean JSON serialization.

### Real `EleutherAI/pythia-160m` (`step64000`) Verification (`@pytest.mark.integration` + CLI)
After offline `pytest` passes:
- Run `python -m rg.neuron_screen --config configs/eval_pilot.yaml` on CPU to export `artifacts/root_neurons_pilot.json` and print a full summary table of:
  - Per-root `P1` base-model `delta_log_p` vs `p1_root_margin_min` (`0.5`).
  - Top-5 selected MLP neurons `(layer, idx, auroc, smd, causal_attr)` per root.
  - Per-layer residual-stream probe peak AUROC.
  - Baseline AUROC of selected root neurons on `w1`, `wk`, `endpoint`, `endpoint_sibling`, and `filler`.

---

## 4. Confirmation Before Proceeding

One quick confirmation:
- **Background corpus for local CPU `M1+` screening vs Kaggle:** In `configs/eval_pilot.yaml`, `background_pool_size: 1000` is used when scoring `M1+` checkpoints (which will stream 1,000 random Pile sentences on Kaggle, or draw from a deterministic local neutral corpus pool in offline CPU unit tests). For the one-time `N1` baseline screening run on `EleutherAI/pythia-160m` (`step64000`), `N1` only needs the 50 positives + 50 matched negatives + `P1` prompts (super fast on CPU, ~30–60s total for all 5 roots!). Should we proceed with running the real `EleutherAI/pythia-160m` (`step64000`) `N1` screening CLI right after offline `pytest` passes to populate `artifacts/root_neurons_pilot.json`?
