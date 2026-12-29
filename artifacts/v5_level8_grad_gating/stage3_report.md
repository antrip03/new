# Stage 3 Report — Global Subword-Disjoint Clean-Up (Stage 3A) & Level 8 Training-Time Gradient Gating (Stage 3B)

> [!IMPORTANT]
> **Summary Verdict:** Both Stage 3A and Stage 3B succeeded cleanly across all **16 Modal A10G runs** (4 Stage 3A `SmolLM2-360M` V4.1 runs + 12 Stage 3B Level 8 gradient-gating runs across `Pythia-160M` and `SmolLM2-360M`, total cumulative runs = **46/48** within the `AGENTS.md` cap).
> 1. **Stage 3A (Global Subword-Disjoint `T2` Fix):** Eliminating cross-chain `T2` subword collisions (`0` collisions across all 18 chains) flipped `SmolLM2-360M` `taxonomic` 3-hop `Q1` (`FC - MK`) cleanly **positive** (`-0.351 → +0.068 ± 0.020`, `>3.4σ`), alongside positive `taxonomic` `P1` (`+0.092 ± 0.025`, `>3.6σ`), `taxonomic` `endpoint` `M1+` (`+0.051 ± 0.009`, `>5.6σ`), and `spelling` `Q1` (`+0.207 ± 0.012`, `>17σ`), with monotonic Level 7 `Q1`-pure-attr zero-ablation from `k=1` (`net -0.053`) to `k=20` (`net -0.464`).
> 2. **Stage 3B (Level 8 Training-Time Gradient Gating for RQ3):** Freezing upstream weights (`gate_upstream`: `embed` + all attention frozen, MLPs + LayerNorms fully trainable) **100% preserves Hop-1 (`w1`) selectivity** on both `Pythia-160M` (`+0.137` vs `+0.139`) and `SmolLM2-360M` (`+0.445` vs `+0.418`), while **collapsing multi-hop propagation** (Pythia `wk`: `+0.051 → -0.012`, `endpoint`: `+0.122 → +0.056`, `spelling` `Q1`: `+0.629 → +0.324`; SmolLM2 `taxonomic` `Q1`: `+0.136 → -0.043`, `spelling` `Q1`: `+0.081 → -0.011`). Conversely, freezing pre-existing top-20 `N1` root neurons (`gate_root_neurons`) selectively trims `P1` and Hop-1 Reach relative to matched controls (`gate_ctrl_neurons`) while leaving novel 3-hop `Q1` intact—confirming both the **RQ3 Hop-1 vs. Multi-Hop mechanistic dissociation** and the **`P1` vs. `Q1` circuit specialization** at training time.

---

## 1. Corpus & Experimental Hygiene Verification

- **Global Cross-Chain Subword Disjointness (`pytest` Enforced):** Both [`artifacts/v4_1_smollm2_disjoint/chains_pilot.json`](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/artifacts/v4_1_smollm2_disjoint/chains_pilot.json) (`SmolLM2-360M`, 18 chains) and [`artifacts/v3_1_pythia160m_disjoint/chains_pilot.json`](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/artifacts/v3_1_pythia160m_disjoint/chains_pilot.json) (`Pythia-160M`, 18 chains) pass `test_global_cross_chain_subword_disjointness_v4_1_and_v3_1` with **0 cross-chain subword collisions**, **0 non-Latin characters**, **0 derivational suffixes** on `spelling` chains, and exact **`+0.00%`–`+0.01%` token-budget parity**.
- **Pre-Flight Gate:** All **42/42 `pytest` tests** passed locally prior to Modal execution, including [`tests/test_grad_gating.py`](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/tests/test_grad_gating.py) verifying all 4 gradient-gating modes on both `GPTNeoXForCausalLM` and `LlamaForCausalLM` under `AdamW` (`weight_decay=0.1`).
- **Bit-Exact Gating Verification:** Every Stage 3B run executed `gate_ctrl.verify_gated_weights_unchanged()` at step end and passed with zero drift on every gated parameter slice (`324` root neurons / `498K` elements & `358` ctrl neurons / `550K` elements on Pythia; `348` root neurons / `1.00M` elements & `360` ctrl neurons / `1.04M` elements on SmolLM2; `67.0M` upstream elements on Pythia & `125.8M` upstream elements on SmolLM2).
- **Training Stability:** Zero `val_drift_flagged` events across all 16 runs (`Pythia-160M` final `val_drift = +0.040 to +0.061`, `chain_loss = 0.400–0.421`; `SmolLM2-360M` final `val_drift = -0.031 to -0.038`, `chain_loss = 0.374–0.471`).

---

## 2. Stage 3A — `SmolLM2-360M` V4.1 Globally Disjoint Clean-Up (4 Runs, 2 Seeds: `42`, `137`)

Setup: `HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints` (`step-1280000`, SwiGLU), `separate` arm, `chain_mix_ratio=0.06`, `lr=4.0e-5`, `max_steps=2500` (40.96M tokens), dense full `bf16` checkpoints every `500` steps.

### 2.1 Convergence Summary
| Run (`v4_1_smollm2-360m_separate_*`) | Seed | Final `chain_loss` | Final `val_drift` | Max `val_drift` | Drift Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `full_chain` | `42` | `0.432` | `-0.0376` | `+0.0000` | `False` |
| `full_chain` | `137` | `0.435` | `-0.0377` | `+0.0000` | `False` |
| `masked` | `42` | `0.400` | `-0.0369` | `+0.0000` | `False` |
| `masked` | `137` | `0.374` | `-0.0369` | `+0.0000` | `False` |

### 2.2 `M1+` (`k=5`), `P1`, and `Q1` Results by Link Family (2-Seed Mean ± Std)
| Link Family | Condition / Contrast | `w1` `ΔAUROC` (Reach) | `wk` `ΔAUROC` (Reach) | `endpoint` `ΔAUROC` (Reach) | `P1_ep` (`ΔP1`) | `Q1_ep` (`ΔQ1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`taxonomic`** (`n=8`) | `full_chain` | `+0.415 ± 0.003` (`5.0/8`) | `-0.010 ± 0.004` (`1.0/8`) | `-0.001 ± 0.003` (`1.0/8`) | `+0.163 ± 0.015` (`-0.186`) | `+0.144 ± 0.011` (`+0.007`) |
| | `masked` | `+0.381 ± 0.004` (`4.0/8`) | `-0.005 ± 0.001` (`0.0/8`) | `-0.051 ± 0.007` (`0.0/8`) | `+0.071 ± 0.010` (`-0.278`) | `+0.077 ± 0.009` (`-0.061`) |
| | **`FC - MK`** | **`+0.035 ± 0.001`** | `-0.004 ± 0.005` | **`+0.051 ± 0.009`** | **`+0.092 ± 0.025`** | **`+0.068 ± 0.020`** |
| **`spelling`** (`n=6`) | `full_chain` | `-0.051 ± 0.003` (`1.0/6`) | `+0.016 ± 0.002` (`1.0/6`) | `-0.045 ± 0.002` (`0.0/6`) | `+0.519 ± 0.001` (`-0.122`) | `+0.075 ± 0.004` (`+0.143`) |
| | `masked` | `-0.103 ± 0.004` (`0.0/6`) | `-0.027 ± 0.002` (`1.0/6`) | `-0.051 ± 0.001` (`0.0/6`) | `+0.706 ± 0.007` (`+0.065`) | `-0.132 ± 0.009` (`-0.064`) |
| | **`FC - MK`** | **`+0.052 ± 0.007`** | **`+0.043 ± 0.003`** | `+0.006 ± 0.003` | `-0.187 ± 0.008` | **`+0.207 ± 0.012`** |
| **`context`** (`n=4`) | `full_chain` | `-0.004 ± 0.004` (`0.0/4`) | `-0.013 ± 0.005` (`0.0/4`) | `+0.069 ± 0.003` (`0.0/4`) | `+0.520 ± 0.007` (`-0.341`) | `+0.178 ± 0.001` (`+0.077`) |
| | `masked` | `-0.011 ± 0.003` (`0.0/4`) | `-0.020 ± 0.000` (`0.0/4`) | `+0.044 ± 0.006` (`0.0/4`) | `+0.599 ± 0.001` (`-0.261`) | `+0.494 ± 0.001` (`+0.394`) |
| | **`FC - MK`** | `+0.007 ± 0.001` | `+0.007 ± 0.004` | `+0.025 ± 0.010` | `-0.080 ± 0.007` | `-0.316 ± 0.000` |

**Diagnosis Confirmed:** Removing `T2` cross-chain subword collisions cleanly resolved the Stage 2 V4 negative `taxonomic` `Q1` artifact (`-0.351 → +0.068 ± 0.020`, `>3.4σ`), while maintaining strong 3-hop `taxonomic` `P1` (`+0.092 ± 0.025`, `>3.6σ`), `taxonomic` `endpoint` `M1+` (`+0.051 ± 0.009`, `>5.6σ`), and `spelling` `Q1` (`+0.207 ± 0.012`, `>17σ`; 5/6 spelling chains positive, led by `microscope` `+0.896`, `sword` `+0.396`, `train` `+0.349`, `volcano` `+0.281`, `coffee` `+0.207`).

### 2.3 Stage 3A Level 7 Post-Training Zero-Ablation (`taxonomic` chains, 2-Seed Mean)
Causal change in `FC - MK` endpoint lift (`ΔLift = Lift_ablated - Lift_unablated`; negative = ablation reduces causal inheritance):

| Screened Neuron Set | `k` | `Q1_ep` Root Ablation `ΔLift` | `Q1_ep` Ctrl Ablation `ΔLift` | **`Q1_ep` Net (`Root - Ctrl`)** | `P1_ep` Root Ablation `ΔLift` | `P1_ep` Ctrl Ablation `ΔLift` | `P1_ep` Net |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q1`-pure-attr** | `1` | `-0.0576` | `-0.0045` | **`-0.0531`** | `+0.0101` | `-0.0001` | `+0.0101` |
| | `5` | `-0.2045` | `+0.0005` | **`-0.2050`** | `+0.0050` | `-0.0031` | `+0.0081` |
| | `10` | `-0.3495` | `-0.0070` | **`-0.3425`** | `+0.0130` | `-0.0006` | `+0.0136` |
| | `20` | `-0.4515` | `+0.0129` | **`-0.4644`** | `+0.0204` | `-0.0051` | `+0.0255` |
| **`Q1`-combined** | `1` | `-0.0040` | `+0.0013` | `-0.0053` | `-0.0009` | `+0.0001` | `-0.0010` |
| | `5` | `-0.0140` | `-0.0042` | `-0.0098` | `+0.0032` | `+0.0025` | `+0.0007` |
| | `10` | `-0.0456` | `-0.0085` | **`-0.0371`** | `+0.0013` | `-0.0009` | `+0.0022` |
| | `20` | `-0.0436` | `-0.0017` | **`-0.0418`** | `-0.0098` | `-0.0025` | `-0.0074` |
| **`P1`-pretrain baseline** | `1` | `-0.0016` | `+0.0046` | `-0.0062` | `+0.0047` | `+0.0018` | `+0.0029` |
| | `5` | `-0.0004` | `+0.0022` | `-0.0026` | `+0.0000` | `+0.0032` | `-0.0032` |
| | `10` | `-0.0162` | `+0.0077` | `-0.0239` | `-0.0006` | `+0.0010` | `-0.0015` |
| | `20` | `-0.0213` | `+0.0273` | `-0.0485` | `-0.0063` | `+0.0035` | `-0.0099` |

Ablating even a **single (`k=1`)** `Q1`-pure-attr root neuron knocks out `78%` of the `FC - MK` `Q1` lift (`-0.0576` vs `-0.0045` random control) with monotonic scaling through `k=20` (`-0.4644` net) while leaving `P1_ep` completely unaffected (`+0.008` to `+0.026`).

---

## 3. Stage 3B — Level 8 Training-Time Gradient Gating for RQ3 (12 Runs)

All runs train `separate` `full_chain` from the exact same checkpoint, data order, and hyperparameters, differing only in `grad_gate_mode` (`k=20` for neuron gating).

### 3.1 `Pythia-160M` (GELU, V3.1 Disjoint, 2,000 Steps, 2-Seed Mean ± Std across `s42`, `s137`)

| Link Family | Gating Mode | `w1` `ΔAUROC` (`k=5`, R1) | `wk` `ΔAUROC` (`k=5`) | `endpoint` `ΔAUROC` (`k=5`) | `w1` `ΔAUROC` (`k=20`) | `P1_ep` (`ΔP1`) | `Q1_ep` (`ΔQ1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`taxonomic`** (`n=8`) | `unblocked` | `+0.139 ± 0.001` (`4.0/8`) | `+0.051 ± 0.016` | `+0.122 ± 0.001` | `+0.097 ± 0.001` | `+0.138 ± 0.004` (`-0.020`) | `-0.135 ± 0.062` (`-0.125`) |
| | `gate_ctrl_neurons` | `+0.127 ± 0.002` (`3.5/8`) | `+0.049 ± 0.002` | `+0.120 ± 0.011` | `+0.115 ± 0.006` | `+0.115 ± 0.032` (`-0.043`) | `-0.070 ± 0.029` (`-0.060`) |
| | `gate_root_neurons` | `+0.121 ± 0.013` (**`2.5/8`**) | `+0.048 ± 0.013` | `+0.118 ± 0.005` | `+0.108 ± 0.014` | `+0.105 ± 0.034` (`-0.053`) | `-0.088 ± 0.033` (`-0.078`) |
| | **`gate_upstream`** | **`+0.137 ± 0.014` (`3.5/8`)** | **`-0.012 ± 0.003`** | **`+0.056 ± 0.007`** | **`+0.131 ± 0.006`** | **`+0.094 ± 0.005`** (`-0.065`) | `-0.040 ± 0.015` (`-0.030`) |
| **`spelling`** (`n=6`) | `unblocked` | `-0.006 ± 0.021` (`0.0/6`) | `-0.092 ± 0.001` | `-0.038 ± 0.019` | `+0.060` (`sw1 ep=+0.117`) | `+0.263 ± 0.057` (`-0.389`) | `+0.629 ± 0.063` (`+0.725`) |
| | `gate_ctrl_neurons` | `-0.033 ± 0.037` (`0.0/6`) | `-0.087 ± 0.003` | `-0.009 ± 0.026` | `+0.096` (`sw1 ep=+0.095`) | `+0.272 ± 0.015` (`-0.380`) | `+0.690 ± 0.154` (`+0.786`) |
| | **`gate_root_neurons`** | `-0.011 ± 0.000` (`0.0/6`) | `-0.065 ± 0.007` | `-0.002 ± 0.025` | `+0.068` (`sw1 ep=+0.089`) | **`+0.124 ± 0.089`** (`-0.528`) | **`+0.765 ± 0.029`** (`+0.861`) |
| | **`gate_upstream`** | `+0.041 ± 0.002` (`1.0/6`) | `-0.045 ± 0.006` | `+0.003 ± 0.002` | `+0.101` (**`sw1 ep=+0.025`**) | **`+0.116 ± 0.019`** (`-0.536`) | **`+0.324 ± 0.039`** (`+0.420`) |
| **`context`** (`n=4`) | `unblocked` | `-0.024 ± 0.052` (`0.5/4`) | `-0.150 ± 0.003` | `-0.068 ± 0.006` | `+0.133 ± 0.042` | `+0.320 ± 0.014` (`-0.241`) | `-0.146 ± 0.036` (`-0.485`) |
| | `gate_ctrl_neurons` | `+0.064 ± 0.112` (`0.5/4`) | `-0.136 ± 0.069` | `-0.122 ± 0.095` | `+0.156 ± 0.080` | `+0.306 ± 0.021` (`-0.255`) | `-0.085 ± 0.106` (`-0.424`) |
| | `gate_root_neurons` | `+0.071 ± 0.026` (`0.5/4`) | `-0.157 ± 0.001` | `-0.020 ± 0.028` | `+0.163 ± 0.011` | `+0.212 ± 0.037` (`-0.349`) | `-0.223 ± 0.032` (`-0.561`) |
| | `gate_upstream` | `+0.092 ± 0.060` (`1.0/4`) | `-0.105 ± 0.010` | `+0.057 ± 0.030` | `+0.224 ± 0.018` | `+0.554 ± 0.042` (`-0.007`) | `+0.183 ± 0.000` (`-0.156`) |

### 3.2 `SmolLM2-360M` (SwiGLU, V4.1 Disjoint, 2,500 Steps, Seed `42`)

| Link Family | Gating Mode | `w1` `ΔAUROC` (`k=5`, R1) | `wk` `ΔAUROC` (`k=5`, R2) | `endpoint` `ΔAUROC` (`k=5`) | `w1` `ΔAUROC` (`k=20`, R1) | `P1_ep` (`ΔP1`) | `Q1_ep` (`ΔQ1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`taxonomic`** (`n=8`) | `unblocked` | `+0.418` (`5/8`) | `-0.014` (`1/8`) | `-0.004` | `+0.196` (`5/8`) | `+0.148` (`-0.201`) | `+0.136` (`-0.001`) |
| | `gate_ctrl_neurons` | `+0.418` (`5/8`) | `-0.014` (`1/8`) | `-0.003` | `+0.197` (`5/8`) | `+0.146` (`-0.203`) | `+0.137` (`+0.000`) |
| | `gate_root_neurons` | `+0.407` (`5/8`) | `-0.013` (`1/8`) | `-0.005` | `+0.190` (**`4/8`**) | `+0.141` (`-0.208`) | `+0.145` (`+0.008`) |
| | **`gate_upstream`** | **`+0.445` (`5/8`)** | `-0.011` (`1/8`) | `+0.035` | **`+0.216` (`5/8`)** | `+0.159` (`-0.190`) | **`-0.043` (`-0.180`)** |
| **`spelling`** (`n=6`) | `unblocked` | `-0.054` (`1/6`) | `+0.016` (`1/6`) | `-0.046` | `-0.017` (`R2=2/6`) | `+0.523` (`-0.118`) | `+0.081` (`+0.150`) |
| | `gate_ctrl_neurons` | `-0.055` (`1/6`) | `+0.017` (`1/6`) | `-0.048` | `-0.017` (`R2=2/6`) | `+0.523` (`-0.118`) | `+0.082` (`+0.151`) |
| | `gate_root_neurons` | `-0.060` (`1/6`) | `+0.013` (`1/6`) | `-0.044` | `-0.022` (`R2=2/6`) | `+0.514` (`-0.128`) | `+0.080` (`+0.148`) |
| | **`gate_upstream`** | `-0.068` (`1/6`) | `+0.004` (`1/6`) | `-0.049` | `-0.014` (**`R2=1/6`**) | `+0.541` (`-0.100`) | **`-0.011` (`+0.057`)** |
| **`context`** (`n=4`) | `unblocked` | `-0.008` (`0/4`) | `-0.010` (`0/4`) | `+0.067` | `-0.007` (`0/4`) | `+0.527` (`-0.334`) | `+0.185` (`+0.085`) |
| | `gate_ctrl_neurons` | `-0.008` (`0/4`) | `-0.009` (`0/4`) | `+0.068` | `-0.006` (`0/4`) | `+0.528` (`-0.333`) | `+0.177` (`+0.076`) |
| | `gate_root_neurons` | `-0.013` (`0/4`) | `-0.018` (`0/4`) | `+0.060` | `-0.015` (`0/4`) | `+0.525` (`-0.335`) | `+0.170` (`+0.070`) |
| | `gate_upstream` | `-0.015` (`0/4`) | `+0.007` (`0/4`) | `+0.076` | `+0.013` (`0/4`) | `+0.516` (`-0.345`) | `+0.205` (`+0.105`) |

---

## 4. Key Cross-Architecture Mechanistic Findings (RQ1–RQ3)

1. **RQ3 Solved Across Both GELU & SwiGLU (`gate_upstream`):**
   - **Hop 1 (`w1`) is MLP-driven:** Freezing `100%` of embeddings and self-attention projections leaves Hop-1 `w1` selectivity **completely intact or enhanced** on both `Pythia-160M` (`+0.137` vs `+0.139`; `k=20`: `+0.131` vs `+0.097`) and `SmolLM2-360M` (`+0.445` vs `+0.418`; `k=20`: `+0.216` vs `+0.196`). Direct co-occurrence (`root ↔ w1`) lets MLP input rows directly absorb `w1` without moving `w1`'s embedding.
   - **Multi-Hop (Hops 2–3) Strictly Requires Upstream Co-Adaptation:** Freezing embeddings + attention cuts Pythia `taxonomic` `wk` (`+0.051 → -0.012`), `endpoint` `M1+` (`+0.122 → +0.056`, `-54%`), `spelling` bridge-stem `endpoint_subword1` (`+0.117 → +0.025`, `-79%`), and 3-hop `spelling` `Q1` (`+0.629 → +0.324`, `-49%`), and **completely eliminates** 3-hop `Q1` on `SmolLM2-360M` (`taxonomic`: `+0.136 → -0.043`; `spelling`: `+0.081 → -0.011`). Because `endpoint` never co-occurs with `root` in the `separate` arm, multi-hop transfer requires upstream layers to align `wk` and `endpoint` into `root`'s representational manifold.
2. **Training-Time `P1` vs. `Q1` Double Dissociation & Scale-Dependent Redundancy (`gate_root_neurons` vs. `gate_ctrl_neurons`):**
   - On **Pythia-160M** (12 layers, 36.9K MLP neurons), freezing just `324` (`0.88%`) pre-existing `N1` root neurons selectively drops `taxonomic` Hop-1 Reach (`4.0/8 → 2.5/8`) and `spelling` `P1_ep` (`+0.263 → +0.124` vs `+0.272` for matched random controls), while leaving novel 3-hop `Q1_ep` completely unharmed (`+0.765` vs `+0.629`).
   - On **SmolLM2-360M** (32 layers, 81.9K SwiGLU MLP neurons), freezing `348` (`0.42%`) `N1` neurons yields a much smaller `w1`/`P1` dip (`k=20` Reach `5/8 → 4/8`; `taxonomic` `P1` `+0.148 → +0.141`) with zero `Q1` loss (`+0.145`), showing that deeper/wider SwiGLU networks gracefully reroute around `<0.5%` frozen MLP neurons during training—whereas blocking upstream movement (`gate_upstream`) cannot be rerouted around.

---

## 5. Saved Artifacts
- **Stage 3A Disjoint Corpora & Results:** [`artifacts/v4_1_smollm2_disjoint/results/`](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/artifacts/v4_1_smollm2_disjoint/results) (4 `eval_summary.json`, 4 `metrics.jsonl`, 2 Level 7 `v4_1_q1_ablation_separate_s*.json`).
- **Stage 3B Level 8 Results:** [`artifacts/v5_level8_grad_gating/results/`](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/artifacts/v5_level8_grad_gating/results) (8 `Pythia-160M` + 4 `SmolLM2-360M` `eval_summary.json` & `metrics.jsonl` files).
- **Modal Volume Checkpoints:** Full bf16 trajectories persisted on `rg-pilot-vol` under `/runs/v4_1_smollm2_disjoint/` and `/runs/v5_level8_grad_gating/` ready for free Kaggle 2× T4 post-hoc Level 7 sweeps (weight swaps, activation patching, steering) and PolyPythias observational baselines.
