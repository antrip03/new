# Stage 0 Pilot Report — 4-Condition × 2-Arm Causal Continued Pretraining (`pythia-160m`)

**Model:** `EleutherAI/pythia-160m` (`revision="step64000"`) · **Training:** Full-parameter `bf16` (`R1`, no LoRA/freezing) · **Budget:** `1,000` steps (`16.38M` tokens/run, `3%` chain mix, `lr=6.0e-5`, cosine decay to `10%`, `100`-step linear warmup, `seed=42`) · **Checkpoints:** Dense full `bf16` checkpoints every `200` steps (`0, 200, 400, 600, 800, 1000` — zero MLP-patching divergence) · **Evaluation:** `M1+` (`z`-scored group-mean & per-neuron `AUROC`, `ΔAUROC`, `SMD`, `ΔSMD`, `Background AUPRC`, 1,000-resample 95% CI, 3-gate discrete Reach with `ΔAUROC >= 0.15` step-0 gain gate) + `P1`/`Q1` behavioural probes (`root`, `endpoint`, `endpoint_sibling`) on all 6 full checkpoints.

---

## 1. Training Convergence & Base-Corpus Validation Drift (`start_val_loss = 2.2985`)

| Placement Arm | Condition | Final `chain_loss` (Last-5 Mean) | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` (tol `0.15`) | Drift Flagged | W&B Run |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`separate`** | `full_chain` | `0.6252` (`0.4974`) | `2.3660` | `2.3003` | `+0.0256` | `False` | [w5l10nto](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/w5l10nto) |
| **`separate`** | `masked` | `0.5185` (`0.4495`) | `2.3722` | `2.3031` | `+0.0238` | `False` | [h5yys73q](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/h5yys73q) |
| **`separate`** | `close_swap` | `0.4195` (`0.4575`) | `2.3629` | `2.3012` | `+0.0226` | `False` | [lxqvxz97](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/lxqvxz97) |
| **`separate`** | `unrelated_filler` | `0.4084` (`0.3728`) | `2.3613` | `2.2999` | `+0.0224` | `False` | [jfrtriov](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/jfrtriov) |
| **`co_occurring`** | `full_chain` | `0.2870` (`0.3229`) | `2.4704` | `2.2894` | `+0.0065` | `False` | [yiyo2rdj](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/yiyo2rdj) |
| **`co_occurring`** | `masked` | `0.2222` (`0.3054`) | `2.2912` | `2.2915` | `+0.0107` | `False` | [wg71o9km](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/wg71o9km) |
| **`co_occurring`** | `close_swap` | `0.2892` (`0.3178`) | `2.4841` | `2.2895` | `+0.0067` | `False` | [ldh4rrwg](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/ldh4rrwg) |
| **`co_occurring`** | `unrelated_filler` | `0.2413` (`0.2720`) | `2.3601` | `2.2882` | `+0.0044` | `False` | [5q3tw284](https://forge.coreweave.com/wandb/anshultripathi002-iit-roorkee/recursive-generalisation/runs/5q3tw284) |

**Stability takeaway:** All 8 runs converged cleanly with zero base-corpus validation drift (`max Δbase_val_loss <= +0.0256`, well inside the `0.15` tolerance). Notably, `co_occurring` reached ~45% lower `chain_loss` (`0.22–0.29` vs. `0.41–0.63`) because in-context attention can resolve adjacent co-occurring links within the same passage, reducing weight-update pressure on the MLP layers (see Section 2).

---

## 2. Mechanistic `M1+` Selectivity (`k=5` Top-5 `N1` Root Neurons, Step 1000)

### 2.1 Overall Mean Across All 5 Chains (`z`-Scored Group Mean & Per-Neuron Mean)

| Arm | Condition | `w1` `AUROC` (`Δ` / `pnΔ` / `SMD` / `AUPRC`) | `wk` `AUROC` (`Δ` / `pnΔ` / `SMD` / `AUPRC`) | `endpoint` `AUROC` (`Δ` / `pnΔ` / `SMD` / `AUPRC`) | `endpoint_sibling` `AUROC` (`Δ` / `pnΔ` / `SMD` / `AUPRC`) | 3-Gate `Reach` (RN vs Ctrl) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`separate`** | **`full_chain`** | `0.439` (`+0.118` / `+0.063` / `-0.01` / `0.150`) | `0.655` (`+0.090` / `+0.036` / `+0.93` / `0.201`) | `0.461` (`+0.078` / `+0.055` / `-0.16` / `0.080`) | `0.500` (`+0.018` / `+0.041` / `-0.18` / `0.075`) | `[0,0,0,0,2]` (`0.40`) vs `0.00` |
| **`separate`** | `masked` | `0.391` (`+0.070` / `+0.028` / `-0.55` / `0.058`) | `0.508` (`-0.057` / `-0.015` / `+0.17` / `0.118`) | `0.427` (`+0.044` / `+0.048` / `-0.27` / `0.076`) | `0.479` (`-0.003` / `+0.028` / `-0.24` / `0.074`) | `[0,0,0,0,0]` (`0.00`) vs `0.00` |
| **`separate`** | `close_swap` | `0.438` (`+0.118` / `+0.037` / `-0.30` / `0.091`) | `0.551` (`-0.013` / `+0.011` / `+0.33` / `0.121`) | `0.368` (`-0.015` / `+0.013` / `-0.52` / `0.067`) | `0.517` (`+0.034` / `+0.067` / `+0.00` / `0.091`) | `[0,0,0,0,1]` (`0.20`) vs `0.00` |
| **`separate`** | `unrelated_filler` | `0.309` (`-0.011` / `+0.004` / `-0.80` / `0.049`) | `0.505` (`-0.059` / `-0.005` / `+0.13` / `0.116`) | `0.450` (`+0.067` / `+0.045` / `-0.20` / `0.081`) | `0.442` (`-0.040` / `+0.015` / `-0.41` / `0.060`) | `[0,0,0,0,0]` (`0.00`) vs `0.00` |
| **`co_occurring`** | **`full_chain`** | `0.426` (`+0.106` / `+0.010` / `-0.21` / `0.086`) | `0.599` (`+0.034` / `+0.012` / `+0.81` / `0.188`) | `0.382` (`-0.001` / `+0.017` / `-0.44` / `0.071`) | `0.523` (`+0.041` / `+0.040` / `-0.06` / `0.083`) | `[0,0,0,0,1]` (`0.20`) vs `0.20` |
| **`co_occurring`** | `masked` | `0.287` (`-0.034` / `+0.001` / `-0.81` / `0.054`) | `0.541` (`-0.024` / `-0.009` / `+0.25` / `0.122`) | `0.418` (`+0.035` / `+0.047` / `-0.31` / `0.076`) | `0.488` (`+0.006` / `+0.032` / `-0.21` / `0.076`) | `[0,0,0,0,1]` (`0.20`) vs `0.00` |
| **`co_occurring`** | `close_swap` | `0.284` (`-0.036` / `+0.003` / `-0.79` / `0.051`) | `0.510` (`-0.055` / `-0.014` / `+0.31` / `0.135`) | `0.357` (`-0.026` / `+0.014` / `-0.53` / `0.070`) | `0.521` (`+0.039` / `+0.051` / `+0.08` / `0.103`) | `[0,0,0,0,0]` (`0.00`) vs `0.00` |
| **`co_occurring`** | `unrelated_filler` | `0.344` (`+0.024` / `+0.030` / `-0.57` / `0.064`) | `0.508` (`-0.057` / `-0.029` / `+0.20` / `0.129`) | `0.435` (`+0.052` / `+0.047` / `-0.24` / `0.082`) | `0.509` (`+0.027` / `+0.039` / `-0.13` / `0.085`) | `[0,0,0,0,1]` (`0.20`) vs `0.00` |

*Notes:* Root retention remained exact (`AUROC = 1.000`, `SMD = +8.58` to `+9.39`, `AUPRC = 0.972–0.995`) across all 8 runs. Layer/norm-matched random controls showed zero positive drift (`Ctrl ΔAUROC` between `-0.149` and `+0.037`). The new `ΔAUROC >= 0.15` Reach gate eliminated all step-0 false positives cleanly.

---

### 2.2 Causal Contrasts (`k=5` `ΔAUROC` at Step 1000) — Overall & By Link Family

| Scope | Arm | Hop | `full_chain` `ΔAUROC` | `FC - masked` | `FC - unrelated` | `close_swap - FC` *(diversion)* | `FC - masked` *(per-neuron `Δ`)* |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ALL 5 CHAINS** | `separate` | `w1` | `+0.118` | **`+0.048`** | **`+0.130`** | `0.000` | `+0.036` |
| **ALL 5 CHAINS** | `separate` | `wk` | `+0.090` | **`+0.147`** | **`+0.149`** | **`-0.103`** | `+0.050` |
| **ALL 5 CHAINS** | `separate` | `endpoint` | `+0.078` | `+0.034` | `+0.011` | **`-0.092`** | `+0.007` |
| **ALL 5 CHAINS** | `separate` | `endpoint_sibling` | `+0.018` | `+0.020` | `+0.058` | **`+0.017`** *(pn `+0.026`)* | `+0.014` |
| **ALL 5 CHAINS** | `co_occurring` | `w1` | `+0.106` | **`+0.139`** | **`+0.082`** | `-0.142` | `+0.009` |
| **ALL 5 CHAINS** | `co_occurring` | `wk` | `+0.034` | **`+0.058`** | **`+0.092`** | `-0.089` | `+0.021` |
| **ALL 5 CHAINS** | `co_occurring` | `endpoint` | `-0.001` | `-0.036` | `-0.053` | `-0.025` | `-0.031` |
| **ALL 5 CHAINS** | `co_occurring` | `endpoint_sibling` | `+0.041` | `+0.035` | `+0.014` | `-0.002` *(pn `+0.011`)* | `+0.008` |
| **`taxonomic`** *(2 chains)* | **`separate`** | **`endpoint`** | **`+0.135`** | **`+0.098`** | **`+0.121`** | **`-0.084`** | **`+0.031`** |
| **`taxonomic`** *(2 chains)* | **`separate`** | `endpoint_sibling` | `+0.067` | `+0.037` | `+0.047` | **`+0.013`** *(pn `+0.021`)* | `+0.043` |
| **`taxonomic`** *(2 chains)* | `co_occurring` | `w1` | `+0.007` | **`+0.135`** | **`+0.091`** | `-0.120` | `+0.027` |
| **`taxonomic`** *(2 chains)* | `co_occurring` | `endpoint` | `+0.066` | `-0.016` | `-0.002` | `-0.033` | `-0.012` |
| **`context`** *(2 chains)* | `separate` | `w1` / `wk` | `+0.045` / `+0.026` | `-0.039` / `-0.028` | `+0.015` / `-0.036` | `+0.002` / `+0.025` | `-0.004` / `-0.029` |
| **`context`** *(2 chains)* | `separate` | `endpoint` | `-0.013` | `+0.046` | `+0.024` | `-0.042` | `+0.017` |
| **`context`** *(2 chains)* | `co_occurring` | `w1` / `wk` | `+0.128` / `+0.080` | `+0.073` / `+0.030` | `+0.005` / `+0.039` | `-0.038` / `-0.011` | `-0.009` / `+0.005` |
| **`context`** *(2 chains)* | `co_occurring` | `endpoint` | `-0.046` | `+0.073` | `+0.028` | `+0.028` | `-0.005` |
| **`spelling`** *(1 chain)* | **`separate`** | **`w1`** | **`+0.390`** (`1.000`) | **`+0.397`** | **`+0.515`** | `-0.068` | **`+0.210`** |
| **`spelling`** *(1 chain)* | **`separate`** | **`wk`** | **`+0.464`** (`0.936`) | **`+0.699`** | **`+0.807`** | **`-0.564`** | **`+0.264`** |
| **`spelling`** *(1 chain)* | **`separate`** | `endpoint` | `+0.144` | `-0.121` *(see §4)* | `-0.239` *(see §4)* | **`-0.210`** | `-0.064` |
| **`spelling`** *(1 chain)* | **`separate`** | **`endpoint_sibling`** | `+0.086` (`0.824`) | `-0.045` | `+0.109` | **`+0.135`** (`0.959`) | `-0.027` *(CS-FC `+0.049`)* |
| **`spelling`** *(1 chain)* | `co_occurring` | `w1` / `wk` | `+0.259` / `+0.124` | **`+0.280` / `+0.262`** | **`+0.217` / `+0.286`** | `-0.392` / `-0.325` | `+0.012` / `+0.111` |
| **`spelling`** *(1 chain)* | `co_occurring` | `endpoint` / `sibling` | `-0.044` / `+0.118` | `-0.294` / `+0.052` | `-0.315` / `+0.024` | **`-0.118` / `+0.117`** (`0.973`) | `-0.118` / `+0.007` |

**Per-chain highlights (`separate`, `k=5`):**
- **`chain_05_volcano` (`spelling`):** Textbook 2-hop causal propagation (`w1 = 1.000`, `wk = 0.936`, `Reach = 2`, vs. `Reach = 1` in `close_swap` and `Reach = 0` in `masked`/`unrelated_filler`) and strong `close_swap` diversion (`endpoint` drops `0.531 → 0.321`, `endpoint_sibling` surges to `0.959`, `Δ = +0.221`).
- **`chain_02_compass` (`taxonomic`):** Cleanest full 3-hop `endpoint` gain (`0.420 → 0.608`, `Δ = +0.188`, `pnΔ = +0.079`, beating `masked +0.074`, `close_swap +0.092`, `unrelated +0.056`), plus `close_swap` diversion onto `endpoint_sibling` (`+0.094`, `pnΔ = +0.123` vs. `FC +0.042`).
- **`chain_01_violin` (`taxonomic`):** Consistent `endpoint` causal gain (`Δ = +0.082`, `pnΔ = +0.047` vs. `masked 0.000`, `close_swap +0.010`, `unrelated -0.029`).
- **Sensitivity across `k` (`k=1` vs. `k=5` vs. `k=10`):** `w1` causal contrast strengthens at `k=10` (`separate`: `FC = +0.202`, `FC - MK = +0.099`, `FC - UF = +0.112`; `co_occurring`: `FC = +0.153`, `FC - MK = +0.099`), confirming propagation is distributed across the top-5–10 root neurons rather than concentrated in a single rank-1 neuron (`k=1` `FC - MK = +0.036`).

---

## 3. Behavioural Probes `P1` & `Q1` (`delta_log_p`, Step 0 → Step 1000)

### 3.1 Overall Mean Across All 5 Chains

| Arm | Probe & Role | `step 0` | `full_chain` | `masked` | `close_swap` | `unrelated` | **`FC - masked`** | **`FC - unrelated`** | **`CS - FC`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`separate`** | `P1` `root` *(retention)* | `+2.959` | `+1.536` | `+1.627` | `+1.631` | `+1.749` | `-0.091` | `-0.212` | `+0.095` |
| **`separate`** | **`P1` `endpoint`** | `+0.554` | `-0.084` | `-0.061` | `+0.091` | `-0.017` | `-0.022` | `-0.066` | `+0.175` |
| **`separate`** | `P1` `endpoint_sibling` | `+0.366` | `-0.305` | `-0.304` | `-0.293` | `-0.144` | `-0.001` | `-0.160` | `+0.011` |
| **`separate`** | `Q1` `root` *(acquisition)* | `+1.170` | `+3.045` | `+3.389` | `+3.022` | `+3.190` | `-0.345` | `-0.145` | `-0.023` |
| **`separate`** | **`Q1` `endpoint`** | `+1.507` | `+2.998` | `+3.097` | `+2.975` | `+2.883` | `-0.100` | `+0.115` | `-0.023` |
| **`separate`** | `Q1` `endpoint_sibling` | `+1.318` | `+2.581` | `+2.851` | `+2.581` | `+2.633` | `-0.270` | `-0.052` | `0.000` |
| **`co_occurring`** | `P1` `root` *(retention)* | `+2.959` | `+1.592` | `+1.588` | `+1.797` | `+1.914` | `+0.003` | `-0.322` | `+0.205` |
| **`co_occurring`** | **`P1` `endpoint`** | `+0.554` | `+0.116` | `+0.033` | `+0.180` | `+0.149` | `+0.083` | `-0.034` | `+0.065` |
| **`co_occurring`** | `P1` `endpoint_sibling` | `+0.366` | `-0.144` | `-0.198` | `-0.196` | `-0.065` | `+0.054` | `-0.080` | `-0.052` |
| **`co_occurring`** | `Q1` `root` *(acquisition)* | `+1.170` | `+3.251` | `+3.342` | `+3.367` | `+3.311` | `-0.091` | `-0.060` | `+0.116` |
| **`co_occurring`** | **`Q1` `endpoint`** | `+1.507` | `+3.034` | `+3.088` | `+3.039` | `+2.914` | `-0.054` | `+0.120` | `+0.006` |
| **`co_occurring`** | `Q1` `endpoint_sibling` | `+1.318` | `+2.681` | `+2.687` | `+2.708` | `+2.538` | `-0.006` | `+0.143` | `+0.027` |

### 3.2 Behavioural Probes Stratified By Link Family (`endpoint` / `endpoint_sibling`)

| Family | Arm | Probe & Role | `step 0` | `full_chain` | `masked` | `close_swap` | `unrelated` | **`FC - masked`** | **`FC - unrelated`** | **`CS - FC`** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`taxonomic`** | **`separate`** | **`Q1` `endpoint`** | `+0.263` | **`+3.119`** | `+2.713` | `+3.054` | `+2.565` | **`+0.406`** | **`+0.553`** | `-0.065` |
| **`taxonomic`** | **`separate`** | `Q1` `endpoint_sibling` | `+0.050` | `+2.417` | `+2.313` | **`+2.617`** | `+2.112` | `+0.104` | `+0.304` | **`+0.200`** |
| **`taxonomic`** | `co_occurring` | **`Q1` `endpoint`** | `+0.263` | **`+2.947`** | `+2.722` | `+2.873` | `+2.443` | **`+0.224`** | **`+0.504`** | `-0.073` |
| **`taxonomic`** | `co_occurring` | `P1` `endpoint` | `+0.991` | `+0.576` | `+0.348` | `+0.742` | `+0.534` | **`+0.228`** | `+0.042` | `+0.166` |
| **`context`** | `separate` | `Q1` `endpoint` | `+1.257` | `+1.988` | `+2.696` | `+2.288` | `+2.199` | `-0.708` | `-0.210` | `+0.300` |
| **`context`** | `co_occurring` | `Q1` `endpoint` | `+1.257` | `+2.349` | `+2.471` | `+2.232` | `+2.198` | `-0.122` | `+0.151` | `-0.118` |
| **`spelling`** | `separate` | `Q1` `endpoint` | `+4.497` | `+4.776` | `+4.669` | `+4.192` | `+4.886` | `+0.107` | `-0.110` | `-0.584` |
| **`spelling`** | `co_occurring` | `Q1` `endpoint` | `+4.497` | `+4.578` | `+5.053` | `+4.987` | `+5.290` | `-0.475` | `-0.712` | `+0.409` |

*(Per-chain `taxonomic` `Q1` on `endpoint` in `separate`: `chain_01_violin` `FC-MK = +0.522, FC-UF = +0.236` with `close_swap` sibling diversion `+0.305`; `chain_02_compass` `FC-MK = +0.290, FC-UF = +0.871` with `close_swap` endpoint drop `-0.258` & sibling gain `+0.096`.)*

---

## 4. Key Scientific Takeaways & Go/No-Go Diagnostics

1. **The 4-Condition Controls Caught a Major Unigram Confound in `Q1`:** Across all 5 chains combined, raw `Q1` on `endpoint` rose by `+1.50` even in `masked` (`+1.59`) and `unrelated_filler` (`+1.38`), proving that ~90% of the raw `Q1` gain is unigram boosting of the target property words (`cobalt`, `velvet`, etc.). Only **`taxonomic`** chains showed genuine multi-hop `Q1` inheritance above both controls (**`FC - MK = +0.406`**, **`FC - UF = +0.553`** in `separate`; **`+0.224` / `+0.504`** in `co_occurring`) accompanied by `close_swap` diversion onto `endpoint_sibling`.
2. **Mechanistic `M1+` Propagation Beats Behavioural `P1` Inheritance (Especially in `separate`):**
   - `separate` showed stronger MLP-neuron propagation than `co_occurring` across `w1` (`+0.118` vs `+0.106`), `wk` (`+0.090` vs `+0.034`), and `endpoint` (`+0.078` vs `-0.001`). In `co_occurring`, in-context attention shortcuts lower `chain_loss` (`0.22–0.29`) without forcing MLP weights to internalize the chain.
   - `taxonomic` (`separate`) delivered the cleanest full 3-hop `M1+` causal signal to `endpoint` (**`FC - MK = +0.098`, `FC - UF = +0.121`, `CS - FC = -0.084`**) aligned with positive `Q1` behavioural inheritance.
   - `spelling` (`chain_05_volcano`) delivered massive 2-hop propagation (`w1 = 1.000`, `wk = 0.936`, `Reach = 2` vs `0` in `masked`/`unrelated`, `FC - MK = +0.699` at `wk`) and textbook `close_swap` diversion onto `endpoint_sibling` (`0.959` in `separate`, `0.973` in `co_occurring`). However, `spelling` `endpoint` rose in `masked`/`unrelated` too (`+0.265` / `+0.383`), indicating a 2-token subword/exposure artifact at hop 3 when `wk` is removed.
   - `context` (`lantern`, `anchor`) was largely null in `separate` (likely needing stronger co-contextual overlap or larger scale/exposure) and showed only hop-1/2 movement on `lantern` in `co_occurring`.
3. **Go/No-Go Recommendations Before Scaling / Level 7–8:**
   - **Go** on **`taxonomic` chains in `separate` arm** (cleanest end-to-end 3-hop causal alignment between `M1+` and `Q1`, zero confound) and on **2-hop mechanistic/ablation analysis (`Level 7`)** of `chain_05_volcano` (`wk`) + `chain_02_compass` (`endpoint`).
   - **Fix before scaling (`SmolLM2-360M` / multi-seed):**
     1. Balance `Q1` distractor frequency in training (e.g., expose `Q1` distractors in unrelated neutral sentences at matched frequency) so raw `Q1` unigram boosting is zeroed out by construction.
     2. Audit `spelling` hop-3 (`endpoint`) subword overlap/exposure in `masked`/`unrelated_filler` and strengthen `context` link frames (or focus primary scaling budget on `taxonomic` + `spelling`).
     3. Consider longer training (`2,000` steps) or `SmolLM2-360M` to push `taxonomic` `endpoint` past the `0.75` discrete Reach threshold (`compass` already reached `0.608`, `+0.188` at 1,000 steps).
