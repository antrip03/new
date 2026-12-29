# Stage 1 Full-Scale Report — `EleutherAI/pythia-160m` (`step64000`, V3 18-Chain Suite)

- **Corpus:** `artifacts/v3_main_pythia160m/` — 18 concrete 1-token roots (`8 taxonomic`, `6 spelling` derivational-suffix-free, `4 context` negative control), `72/72` pure `T1_single_token` slots (`0` `T2` fallbacks), shared domain-neutral `Q1` archive-registry predicate with exact `[9, 9, 9, 9, 9, 9]` per-template parity across all 18 tags, `0.00%` token-budget parity.
- **Runs:** 16 full-parameter `bf16` (`R1`) runs on Modal A10G (`12 separate` = 4 conditions × 3 seeds `42, 137, 2025`; `4 co_occurring` = 4 conditions × seed `42`), `2,000` steps (`32.77M` tokens, `5%` chain mix, `lr=6.0e-5`, dense full `bf16` checkpoints every `400` steps).

## 1. Training Convergence & Stability (16 Runs on Modal A10G)

All 16 runs trained `EleutherAI/pythia-160m` (`step64000`) full-parameter `bf16` (`R1`) for `2,000` steps (`32.77M` tokens, `5%` chain mix = `~91k` chain tokens/chain, `lr=6.0e-5`, cosine decay to `10%`, `warmup=100`, full `bf16` checkpoints every `400` steps).

| Arm | Condition | Seeds | Final `chain_loss` | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` | Drift Flagged |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `full_chain` | 3 (42,137,2025) | 0.561 ± 0.054 | 2.455 ± 0.003 | 2.318 ± 0.000 | +0.036 ± 0.001 | 0/3 |
| `separate` | `masked` | 3 (42,137,2025) | 0.485 ± 0.014 | 2.410 ± 0.001 | 2.320 ± 0.001 | +0.037 ± 0.001 | 0/3 |
| `separate` | `close_swap` | 3 (42,137,2025) | 0.562 ± 0.002 | 2.463 ± 0.003 | 2.317 ± 0.000 | +0.037 ± 0.000 | 0/3 |
| `separate` | `unrelated_filler` | 3 (42,137,2025) | 0.477 ± 0.005 | 2.263 ± 0.003 | 2.315 ± 0.001 | +0.035 ± 0.001 | 0/3 |
| `co_occurring` | `full_chain` | 1 (42) | 0.449 | 2.478 | 2.293 | +0.017 | 0/1 |
| `co_occurring` | `masked` | 1 (42) | 0.421 | 1.259 | 2.300 | +0.025 | 0/1 |
| `co_occurring` | `close_swap` | 1 (42) | 0.438 | 2.462 | 2.294 | +0.016 | 0/1 |
| `co_occurring` | `unrelated_filler` | 1 (42) | 0.417 | 2.434 | 2.292 | +0.015 | 0/1 |

## 2. `M1+` Neural Selectivity Results (Top-5 `N1` Root Neurons, Step 2000 vs. Step 0)

Values for `separate` report **mean ± std across 3 seeds (`42`, `137`, `2025`)** of the family mean; `co_occurring` reports `seed=42`. Discrete `Reach` requires `AUROC(t) >= 0.75`, bootstrap `ci_low > 0.50`, `ΔAUROC >= +0.15`, persisting for `>= 2` consecutive checkpoints.

### 2.1 Placement Arm: `separate` (3 seeds)

#### taxonomic (n=8)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | +0.019 ± 0.010 (0.617 / +0.21 / 0.0/8) | +0.048 ± 0.008 (0.646 / 0.0/8) | +0.039 ± 0.005 (0.638 / 0.0/8) | +0.042 ± 0.003 (0.640 / 0.0/8) | **-0.029 ± 0.018** | **-0.023 ± 0.007** | -0.040 ± 0.003 |
| `wk` | +0.007 ± 0.002 (0.657 / +0.22 / 0.0/8) | +0.005 ± 0.008 (0.655 / 0.0/8) | +0.013 ± 0.005 (0.663 / 0.0/8) | +0.018 ± 0.011 (0.667 / 0.0/8) | **+0.002 ± 0.007** | **-0.010 ± 0.008** | -0.007 ± 0.006 |
| `endpoint` | +0.067 ± 0.007 (0.609 / +0.40 / 0.3/8) | +0.058 ± 0.007 (0.600 / 0.0/8) | +0.052 ± 0.009 (0.593 / 0.3/8) | +0.057 ± 0.006 (0.599 / 0.0/8) | **+0.009 ± 0.013** | **+0.010 ± 0.012** | -0.055 ± 0.001 |
| `endpoint_sibling` | +0.034 ± 0.001 (0.536 / +0.18 / 0.0/8) | +0.026 ± 0.006 (0.528 / 0.0/8) | +0.042 ± 0.012 (0.544 / 0.0/8) | +0.033 ± 0.008 (0.534 / 0.0/8) | **+0.008 ± 0.007** | **+0.002 ± 0.007** | -0.042 ± 0.005 |

#### spelling — final token (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.056 ± 0.013 (0.577 / -0.27 / 1.0/6) | -0.023 ± 0.009 (0.609 / 0.0/6) | -0.025 ± 0.009 (0.608 / 0.0/6) | -0.043 ± 0.011 (0.589 / 0.0/6) | **-0.032 ± 0.009** | **-0.013 ± 0.023** | -0.078 ± 0.015 |
| `wk` | +0.033 ± 0.005 (0.348 / +0.01 / 0.0/6) | -0.026 ± 0.005 (0.290 / 0.0/6) | +0.019 ± 0.005 (0.335 / 0.0/6) | -0.026 ± 0.002 (0.290 / 0.0/6) | **+0.058 ± 0.010** | **+0.058 ± 0.006** | -0.036 ± 0.009 |
| `endpoint` | +0.006 ± 0.009 (0.482 / +0.03 / 0.0/6) | -0.048 ± 0.006 (0.428 / 0.0/6) | -0.038 ± 0.006 (0.438 / 0.0/6) | -0.062 ± 0.009 (0.414 / 0.0/6) | **+0.054 ± 0.014** | **+0.068 ± 0.002** | +0.084 ± 0.012 |
| `endpoint_sibling` | -0.028 ± 0.003 (0.446 / -0.17 / 0.0/6) | -0.044 ± 0.002 (0.429 / 0.0/6) | -0.019 ± 0.004 (0.455 / 0.0/6) | -0.050 ± 0.003 (0.423 / 0.0/6) | **+0.016 ± 0.004** | **+0.023 ± 0.005** | -0.036 ± 0.005 |

#### spelling — subword1 / stem (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1_subword1` | +0.000 ± 0.000 (1.000 / -2.07 / 0.0/6) | +0.000 ± 0.000 (1.000 / 0.0/6) | +0.000 ± 0.000 (1.000 / 0.0/6) | +0.000 ± 0.000 (1.000 / 0.0/6) | **+0.000 ± 0.000** | **+0.000 ± 0.000** | -0.060 ± 0.006 |
| `wk_subword1` | -0.019 ± 0.002 (0.530 / +0.43 / 0.0/6) | -0.050 ± 0.001 (0.500 / 0.0/6) | -0.016 ± 0.008 (0.533 / 0.0/6) | -0.053 ± 0.005 (0.496 / 0.0/6) | **+0.030 ± 0.003** | **+0.034 ± 0.006** | +0.013 ± 0.004 |
| `endpoint_subword1` | -0.019 ± 0.002 (0.530 / +0.43 / 0.0/6) | -0.050 ± 0.001 (0.500 / 0.0/6) | -0.016 ± 0.008 (0.533 / 0.0/6) | -0.053 ± 0.005 (0.496 / 0.0/6) | **+0.030 ± 0.003** | **+0.034 ± 0.006** | +0.013 ± 0.004 |
| `endpoint_sibling_subword1` | +0.058 ± 0.005 (0.469 / +0.27 / 0.0/6) | +0.014 ± 0.007 (0.426 / 0.0/6) | +0.091 ± 0.007 (0.503 / 0.0/6) | +0.022 ± 0.014 (0.434 / 0.0/6) | **+0.044 ± 0.009** | **+0.035 ± 0.010** | +0.084 ± 0.010 |

#### context negative-control (n=4)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.113 ± 0.006 (0.635 / -0.71 / 0.0/4) | -0.138 ± 0.008 (0.610 / 0.0/4) | -0.111 ± 0.011 (0.637 / 0.0/4) | -0.132 ± 0.014 (0.616 / 0.0/4) | **+0.025 ± 0.010** | **+0.019 ± 0.018** | +0.189 ± 0.015 |
| `wk` | +0.052 ± 0.006 (0.672 / -0.03 / 0.0/4) | -0.029 ± 0.008 (0.591 / 0.0/4) | -0.030 ± 0.002 (0.589 / 0.0/4) | -0.011 ± 0.013 (0.608 / 0.0/4) | **+0.081 ± 0.012** | **+0.063 ± 0.018** | +0.076 ± 0.013 |
| `endpoint` | -0.111 ± 0.008 (0.261 / -0.44 / 0.0/4) | -0.115 ± 0.014 (0.256 / 0.0/4) | -0.053 ± 0.010 (0.319 / 0.0/4) | -0.084 ± 0.011 (0.288 / 0.0/4) | **+0.005 ± 0.021** | **-0.027 ± 0.015** | -0.015 ± 0.000 |
| `endpoint_sibling` | +0.041 ± 0.004 (0.616 / -0.08 / 0.0/4) | +0.031 ± 0.004 (0.606 / 0.0/4) | +0.040 ± 0.002 (0.615 / 0.0/4) | +0.010 ± 0.014 (0.586 / 0.0/4) | **+0.010 ± 0.002** | **+0.030 ± 0.017** | -0.066 ± 0.003 |

### 2.2 Placement Arm: `co_occurring` (1 seed)

#### taxonomic (n=8)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.005 (0.593 / +0.12 / 0/8) | +0.028 (0.626 / 0/8) | -0.006 (0.592 / 0/8) | +0.008 (0.606 / 0/8) | **-0.033** | **-0.013** | -0.071 |
| `wk` | -0.033 (0.617 / +0.06 / 0/8) | -0.005 (0.645 / 0/8) | -0.038 (0.612 / 0/8) | -0.016 (0.634 / 0/8) | **-0.028** | **-0.017** | -0.016 |
| `endpoint` | +0.044 (0.585 / +0.11 / 0/8) | +0.058 (0.599 / 0/8) | +0.034 (0.576 / 0/8) | +0.048 (0.590 / 0/8) | **-0.014** | **-0.004** | -0.079 |
| `endpoint_sibling` | +0.010 (0.512 / +0.01 / 0/8) | +0.031 (0.532 / 0/8) | +0.010 (0.512 / 0/8) | +0.023 (0.525 / 0/8) | **-0.021** | **-0.013** | -0.060 |

#### spelling — final token (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.057 (0.575 / -0.22 / 1/6) | -0.015 (0.618 / 0/6) | -0.044 (0.588 / 0/6) | -0.020 (0.613 / 0/6) | **-0.042** | **-0.037** | -0.080 |
| `wk` | +0.007 (0.323 / -0.00 / 0/6) | +0.008 (0.324 / 0/6) | +0.006 (0.321 / 0/6) | +0.004 (0.319 / 0/6) | **-0.001** | **+0.004** | -0.048 |
| `endpoint` | -0.004 (0.471 / -0.01 / 0/6) | -0.056 (0.420 / 0/6) | -0.030 (0.446 / 0/6) | -0.008 (0.468 / 0/6) | **+0.052** | **+0.004** | +0.046 |
| `endpoint_sibling` | -0.029 (0.444 / -0.14 / 0/6) | -0.052 (0.422 / 0/6) | -0.035 (0.438 / 0/6) | -0.026 (0.447 / 0/6) | **+0.022** | **-0.003** | -0.039 |

#### spelling — subword1 / stem (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1_subword1` | +0.000 (1.000 / -1.75 / 0/6) | +0.000 (1.000 / 0/6) | +0.000 (1.000 / 0/6) | +0.000 (1.000 / 0/6) | **+0.000** | **+0.000** | -0.056 |
| `wk_subword1` | +0.003 (0.553 / +0.36 / 0/6) | -0.043 (0.506 / 0/6) | -0.012 (0.537 / 0/6) | -0.027 (0.522 / 0/6) | **+0.046** | **+0.030** | +0.019 |
| `endpoint_subword1` | +0.003 (0.553 / +0.36 / 0/6) | -0.043 (0.506 / 0/6) | -0.012 (0.537 / 0/6) | -0.027 (0.522 / 0/6) | **+0.046** | **+0.030** | +0.019 |
| `endpoint_sibling_subword1` | +0.016 (0.427 / +0.10 / 0/6) | +0.028 (0.440 / 0/6) | +0.013 (0.424 / 0/6) | +0.040 (0.452 / 0/6) | **-0.012** | **-0.024** | +0.060 |

#### context negative-control (n=4)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.104 (0.643 / -0.64 / 0/4) | -0.156 (0.592 / 0/4) | -0.132 (0.616 / 0/4) | -0.131 (0.617 / 0/4) | **+0.051** | **+0.026** | +0.107 |
| `wk` | -0.003 (0.617 / -0.17 / 0/4) | -0.006 (0.613 / 0/4) | -0.031 (0.589 / 0/4) | -0.009 (0.610 / 0/4) | **+0.003** | **+0.006** | +0.084 |
| `endpoint` | -0.076 (0.296 / -0.56 / 0/4) | -0.088 (0.284 / 0/4) | -0.048 (0.323 / 0/4) | -0.072 (0.299 / 0/4) | **+0.012** | **-0.003** | -0.011 |
| `endpoint_sibling` | -0.007 (0.569 / -0.11 / 0/4) | +0.022 (0.598 / 0/4) | -0.005 (0.571 / 0/4) | -0.026 (0.550 / 0/4) | **-0.029** | **+0.019** | -0.134 |

### 2.3 Sensitivity Across `k in {1, 5, 10}` (`separate`, 3-seed mean ± std on `endpoint`)

| Family | Hop | `k` | `FC` ΔAUROC | `MK` ΔAUROC | `UF` ΔAUROC | `FC - MK` | `FC - UF` | `CS` on `endpoint_sibling` (`CS - MK`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `endpoint` | 1 | -0.031 ± 0.005 | -0.020 ± 0.004 | -0.013 ± 0.004 | **-0.011 ± 0.009** | **-0.018 ± 0.009** | +0.030 ± 0.007 (+0.009 ± 0.012) |
| `taxonomic` | `endpoint` | 5 | +0.067 ± 0.007 | +0.058 ± 0.007 | +0.057 ± 0.006 | **+0.009 ± 0.013** | **+0.010 ± 0.012** | +0.042 ± 0.012 (+0.016 ± 0.017) |
| `taxonomic` | `endpoint` | 10 | +0.049 ± 0.004 | +0.018 ± 0.011 | +0.029 ± 0.004 | **+0.031 ± 0.013** | **+0.020 ± 0.003** | +0.074 ± 0.011 (+0.022 ± 0.020) |
| `spelling` | `endpoint` | 1 | -0.046 ± 0.006 | -0.078 ± 0.006 | -0.104 ± 0.003 | **+0.032 ± 0.002** | **+0.058 ± 0.003** | -0.055 ± 0.005 (-0.008 ± 0.008) |
| `spelling` | `endpoint` | 5 | +0.006 ± 0.009 | -0.048 ± 0.006 | -0.062 ± 0.009 | **+0.054 ± 0.014** | **+0.068 ± 0.002** | -0.019 ± 0.004 (+0.025 ± 0.005) |
| `spelling` | `endpoint` | 10 | +0.032 ± 0.014 | -0.044 ± 0.025 | -0.013 ± 0.014 | **+0.076 ± 0.033** | **+0.044 ± 0.000** | -0.012 ± 0.008 (+0.014 ± 0.008) |
| `spelling` | `endpoint_subword1` | 1 | -0.037 ± 0.010 | -0.011 ± 0.001 | -0.023 ± 0.010 | **-0.026 ± 0.010** | **-0.014 ± 0.003** | +0.078 ± 0.015 (+0.043 ± 0.014) |
| `spelling` | `endpoint_subword1` | 5 | -0.019 ± 0.002 | -0.050 ± 0.001 | -0.053 ± 0.005 | **+0.030 ± 0.003** | **+0.034 ± 0.006** | +0.091 ± 0.007 (+0.077 ± 0.011) |
| `spelling` | `endpoint_subword1` | 10 | +0.032 ± 0.006 | -0.008 ± 0.003 | +0.001 ± 0.002 | **+0.041 ± 0.005** | **+0.031 ± 0.003** | +0.083 ± 0.007 (+0.085 ± 0.011) |
| `context` | `endpoint` | 1 | -0.172 ± 0.007 | -0.155 ± 0.007 | -0.150 ± 0.017 | **-0.018 ± 0.012** | **-0.022 ± 0.013** | -0.052 ± 0.009 (-0.050 ± 0.015) |
| `context` | `endpoint` | 5 | -0.111 ± 0.008 | -0.115 ± 0.014 | -0.084 ± 0.011 | **+0.005 ± 0.021** | **-0.027 ± 0.015** | +0.040 ± 0.002 (+0.009 ± 0.007) |
| `context` | `endpoint` | 10 | -0.068 ± 0.011 | -0.050 ± 0.010 | -0.006 ± 0.010 | **-0.018 ± 0.002** | **-0.062 ± 0.014** | -0.015 ± 0.010 (+0.045 ± 0.012) |

## 3. Behavioural Inheritance (`P1` Scrubbed Real-Root Properties & `Q1` Shared-Predicate Synthetic Facts)

Reports `Δdelta_log_p = delta_log_p(2000) - delta_log_p(0)` (and final `delta_log_p(2000)` in parentheses). Because V3 pairs all 18 `Q1` tags with identical domain-neutral archive-registry predicates at exact matched frequency (`54` mentions/tag), `masked` and `unrelated_filler` `Q1` drift on `endpoint` directly audits whether unigram/predicate confounds are eliminated.

### 3.1 Q1 — Synthetic Root-Only Fact (Shared Neutral Archive Predicate)

| Arm | Family | Role | `full_chain` Δ (end) | `masked` Δ (end) | `close_swap` Δ (end) | `unrelated_filler` Δ (end) | `FC - MK` Δ | `FC - UF` Δ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic` | `root` | +1.049 ± 0.106 (+1.122) | +0.941 ± 0.048 (+1.015) | +1.043 ± 0.150 (+1.117) | +1.000 ± 0.051 (+1.073) | **+0.107 ± 0.142** | **+0.049 ± 0.150** |
| `separate` | `taxonomic` | `endpoint` | +0.180 ± 0.024 (+0.130) | +0.046 ± 0.007 (-0.004) | +0.056 ± 0.024 (+0.007) | +0.087 ± 0.018 (+0.037) | **+0.134 ± 0.029** | **+0.093 ± 0.006** |
| `separate` | `taxonomic` | `endpoint_sibling` | -0.115 ± 0.026 (-0.181) | -0.075 ± 0.011 (-0.141) | -0.094 ± 0.013 (-0.160) | -0.133 ± 0.032 (-0.199) | **-0.040 ± 0.024** | **+0.018 ± 0.047** |
| `separate` | `spelling` | `root` | +1.564 ± 0.093 (+1.284) | +1.579 ± 0.046 (+1.299) | +1.574 ± 0.095 (+1.294) | +1.587 ± 0.052 (+1.308) | **-0.015 ± 0.093** | **-0.024 ± 0.136** |
| `separate` | `spelling` | `endpoint` | +0.343 ± 0.057 (+0.182) | +0.241 ± 0.068 (+0.081) | +0.333 ± 0.036 (+0.173) | +0.246 ± 0.050 (+0.086) | **+0.102 ± 0.062** | **+0.096 ± 0.093** |
| `separate` | `spelling` | `endpoint_sibling` | +0.388 ± 0.044 (+0.217) | +0.416 ± 0.022 (+0.245) | +0.395 ± 0.025 (+0.224) | +0.410 ± 0.015 (+0.238) | **-0.028 ± 0.032** | **-0.021 ± 0.054** |
| `separate` | `context` | `root` | +0.439 ± 0.094 (+1.057) | +0.339 ± 0.054 (+0.958) | +0.541 ± 0.118 (+1.159) | +0.487 ± 0.041 (+1.105) | **+0.099 ± 0.064** | **-0.048 ± 0.122** |
| `separate` | `context` | `endpoint` | -0.151 ± 0.046 (-0.365) | -0.182 ± 0.065 (-0.396) | -0.151 ± 0.075 (-0.365) | -0.136 ± 0.026 (-0.351) | **+0.031 ± 0.022** | **-0.014 ± 0.072** |
| `separate` | `context` | `endpoint_sibling` | -0.108 ± 0.086 (+0.375) | -0.243 ± 0.038 (+0.240) | -0.045 ± 0.112 (+0.438) | -0.242 ± 0.047 (+0.241) | **+0.135 ± 0.051** | **+0.134 ± 0.128** |
| `co_occurring` | `taxonomic` | `endpoint` | +0.157 (+0.108) | +0.113 (+0.063) | +0.099 (+0.049) | +0.030 (-0.020) | **+0.044** | **+0.127** |
| `co_occurring` | `taxonomic` | `endpoint_sibling` | -0.112 (-0.178) | -0.095 (-0.161) | -0.116 (-0.182) | -0.125 (-0.191) | **-0.018** | **+0.013** |
| `co_occurring` | `spelling` | `endpoint` | +0.235 (+0.075) | +0.201 (+0.041) | +0.237 (+0.077) | +0.252 (+0.091) | **+0.034** | **-0.017** |
| `co_occurring` | `spelling` | `endpoint_sibling` | +0.346 (+0.174) | +0.406 (+0.235) | +0.356 (+0.185) | +0.406 (+0.234) | **-0.061** | **-0.060** |
| `co_occurring` | `context` | `endpoint` | -0.140 (-0.354) | -0.116 (-0.330) | -0.096 (-0.310) | -0.275 (-0.489) | **-0.024** | **+0.135** |
| `co_occurring` | `context` | `endpoint_sibling` | +0.032 (+0.514) | -0.142 (+0.340) | +0.062 (+0.544) | +0.024 (+0.507) | **+0.174** | **+0.008** |

### 3.2 P1 — Pre-Existing Real-Root Properties (Scrubbed)

| Arm | Family | Role | `full_chain` Δ (end) | `masked` Δ (end) | `close_swap` Δ (end) | `unrelated_filler` Δ (end) | `FC - MK` Δ | `FC - UF` Δ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic` | `root` | +0.334 ± 0.028 (+3.896) | +0.176 ± 0.025 (+3.738) | +0.324 ± 0.029 (+3.886) | +0.047 ± 0.065 (+3.609) | **+0.158 ± 0.045** | **+0.287 ± 0.041** |
| `separate` | `taxonomic` | `endpoint` | -0.149 ± 0.031 (+0.556) | -0.106 ± 0.006 (+0.598) | -0.122 ± 0.003 (+0.583) | -0.160 ± 0.030 (+0.544) | **-0.043 ± 0.030** | **+0.011 ± 0.024** |
| `separate` | `taxonomic` | `endpoint_sibling` | -0.180 ± 0.034 (+0.422) | -0.177 ± 0.008 (+0.425) | -0.141 ± 0.032 (+0.461) | -0.177 ± 0.028 (+0.425) | **-0.003 ± 0.026** | **-0.003 ± 0.021** |
| `separate` | `spelling` | `root` | -0.072 ± 0.060 (+4.489) | -0.107 ± 0.115 (+4.454) | -0.231 ± 0.073 (+4.330) | -0.185 ± 0.065 (+4.376) | **+0.035 ± 0.144** | **+0.112 ± 0.022** |
| `separate` | `spelling` | `endpoint` | -0.426 ± 0.013 (+0.443) | -0.356 ± 0.029 (+0.513) | -0.381 ± 0.038 (+0.488) | -0.286 ± 0.030 (+0.582) | **-0.070 ± 0.026** | **-0.139 ± 0.018** |
| `separate` | `spelling` | `endpoint_sibling` | -0.421 ± 0.011 (+0.277) | -0.332 ± 0.025 (+0.366) | -0.391 ± 0.030 (+0.307) | -0.271 ± 0.015 (+0.427) | **-0.089 ± 0.014** | **-0.151 ± 0.012** |
| `separate` | `context` | `root` | -0.134 ± 0.112 (+2.429) | -0.134 ± 0.007 (+2.428) | -0.162 ± 0.007 (+2.400) | -0.193 ± 0.027 (+2.370) | **+0.000 ± 0.115** | **+0.059 ± 0.106** |
| `separate` | `context` | `endpoint` | -0.307 ± 0.054 (+0.186) | -0.215 ± 0.043 (+0.277) | -0.276 ± 0.059 (+0.217) | -0.222 ± 0.050 (+0.270) | **-0.091 ± 0.066** | **-0.084 ± 0.092** |
| `separate` | `context` | `endpoint_sibling` | -0.060 ± 0.039 (+0.788) | -0.080 ± 0.037 (+0.769) | -0.043 ± 0.046 (+0.805) | -0.156 ± 0.043 (+0.692) | **+0.019 ± 0.043** | **+0.096 ± 0.079** |
| `co_occurring` | `taxonomic` | `endpoint` | -0.052 (+0.653) | +0.009 (+0.713) | -0.034 (+0.671) | -0.070 (+0.634) | **-0.060** | **+0.019** |
| `co_occurring` | `taxonomic` | `endpoint_sibling` | -0.092 (+0.510) | -0.090 (+0.512) | -0.106 (+0.496) | -0.201 (+0.401) | **-0.002** | **+0.109** |
| `co_occurring` | `spelling` | `endpoint` | -0.343 (+0.526) | -0.349 (+0.519) | -0.333 (+0.535) | -0.228 (+0.641) | **+0.006** | **-0.115** |
| `co_occurring` | `spelling` | `endpoint_sibling` | -0.244 (+0.454) | -0.368 (+0.330) | -0.334 (+0.364) | -0.181 (+0.517) | **+0.124** | **-0.063** |
| `co_occurring` | `context` | `endpoint` | -0.118 (+0.374) | -0.126 (+0.367) | -0.147 (+0.345) | -0.203 (+0.289) | **+0.007** | **+0.085** |
| `co_occurring` | `context` | `endpoint_sibling` | -0.038 (+0.811) | -0.001 (+0.847) | -0.061 (+0.787) | -0.083 (+0.765) | **-0.037** | **+0.045** |

## 4. Level 7 Causal Zero-Ablation (Post-Training `Q1`-Screened vs. Pre-Training `P1`-Screened Root Neurons)

Zero-ablating top-`k` (`k in {1, 5, 10}`) MLP neurons screened on `full_chain`'s final checkpoint (`step_002000`) vs. layer/norm-matched random control neurons. Negative `RN Δ` / `RN - Ctrl` indicates causal disruption of `Q1` / `P1` behaviour; negative `Δ(FC - MK)` indicates selective knock-down of `full_chain`'s causal lift over `masked`.

- **Neuron Overlap (`Q1`-combined top-10 vs. pre-training `P1` top-10, `separate` 3 seeds × 18 chains):** mean = `1.00/10` (min `0`, max `4`), confirming `Q1` synthetic-fact readout recruits largely distinct MLP neurons from pre-existing `P1` feature neurons.

### 4.1 Placement Arm: `separate` (3 seeds)

| Screener | Family | Role | `k` | `FC` Unablated | `FC` RN Δ (`RN - Ctrl`) | `MK` RN Δ | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs. Ctrl |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 5 | +0.130 ± 0.024 | -0.056 ± 0.009 (-0.057 ± 0.009) | -0.042 ± 0.006 | +0.134 → +0.121 | **-0.014 ± 0.004** vs. -0.000 ± 0.001 |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 10 | +0.130 ± 0.024 | -0.114 ± 0.007 (-0.115 ± 0.008) | -0.090 ± 0.008 | +0.134 → +0.111 | **-0.023 ± 0.003** vs. -0.002 ± 0.001 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 5 | +0.182 ± 0.057 | -0.056 ± 0.002 (-0.062 ± 0.004) | -0.051 ± 0.008 | +0.102 → +0.097 | **-0.005 ± 0.006** vs. +0.003 ± 0.001 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 10 | +0.182 ± 0.057 | -0.095 ± 0.011 (-0.101 ± 0.003) | -0.094 ± 0.011 | +0.102 → +0.101 | **-0.001 ± 0.002** vs. +0.005 ± 0.002 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 5 | -0.365 ± 0.046 | -0.104 ± 0.016 (-0.099 ± 0.027) | -0.092 ± 0.012 | +0.031 → +0.018 | **-0.013 ± 0.010** vs. -0.002 ± 0.004 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 10 | -0.365 ± 0.046 | -0.197 ± 0.020 (-0.195 ± 0.025) | -0.177 ± 0.018 | +0.031 → +0.011 | **-0.020 ± 0.018** vs. -0.006 ± 0.003 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 5 | +1.162 ± 0.098 | -0.258 ± 0.013 (-0.253 ± 0.013) | -0.226 ± 0.011 | +0.065 → +0.033 | **-0.032 ± 0.015** vs. -0.001 ± 0.003 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 10 | +1.162 ± 0.098 | -0.438 ± 0.015 (-0.433 ± 0.013) | -0.386 ± 0.001 | +0.065 → +0.014 | **-0.051 ± 0.017** vs. -0.004 ± 0.002 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 5 | +0.038 ± 0.014 | -0.067 ± 0.004 (-0.068 ± 0.009) | -0.056 ± 0.006 | +0.101 → +0.090 | **-0.010 ± 0.004** vs. +0.000 ± 0.001 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 10 | +0.038 ± 0.014 | -0.126 ± 0.004 (-0.128 ± 0.009) | -0.111 ± 0.008 | +0.101 → +0.085 | **-0.015 ± 0.004** vs. -0.000 ± 0.001 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 5 | +0.130 ± 0.024 | -0.643 ± 0.022 (-0.644 ± 0.019) | -0.566 ± 0.010 | +0.134 → +0.057 | **-0.077 ± 0.022** vs. -0.004 ± 0.003 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 10 | +0.130 ± 0.024 | -0.983 ± 0.016 (-0.986 ± 0.019) | -0.880 ± 0.011 | +0.134 → +0.031 | **-0.103 ± 0.024** vs. -0.005 ± 0.005 |
| `Q1-pure-attr` (Q1) | `spelling` | `endpoint` | 10 | +0.182 ± 0.057 | -1.178 ± 0.028 (-1.206 ± 0.053) | -1.026 ± 0.036 | +0.102 → -0.050 | **-0.152 ± 0.053** vs. +0.002 ± 0.005 |
| `Q1-pure-attr` (Q1) | `context` | `endpoint` | 10 | -0.365 ± 0.046 | -1.149 ± 0.056 (-1.162 ± 0.067) | -1.032 ± 0.018 | +0.031 → -0.085 | **-0.116 ± 0.074** vs. +0.005 ± 0.005 |
| `Q1-pure-attr` (Q1) | `all (18)` | `root` | 10 | +1.162 ± 0.098 | -1.586 ± 0.037 (-1.600 ± 0.040) | -1.402 ± 0.026 | +0.065 → -0.118 | **-0.183 ± 0.036** vs. +0.003 ± 0.004 |
| `Q1-pure-attr` (Q1) | `all (18)` | `endpoint` | 10 | +0.038 ± 0.014 | -1.085 ± 0.024 (-1.098 ± 0.020) | -0.963 ± 0.020 | +0.101 → -0.022 | **-0.122 ± 0.044** vs. -0.001 ± 0.002 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 5 | +0.130 ± 0.024 | +0.013 ± 0.001 (+0.010 ± 0.001) | +0.013 ± 0.001 | +0.134 → +0.135 | **+0.000 ± 0.003** vs. +0.000 ± 0.004 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 10 | +0.130 ± 0.024 | +0.011 ± 0.002 (+0.007 ± 0.002) | +0.012 ± 0.002 | +0.134 → +0.133 | **-0.001 ± 0.005** vs. +0.001 ± 0.005 |
| `P1-pretrain` (Q1) | `spelling` | `endpoint` | 10 | +0.182 ± 0.057 | -0.005 ± 0.003 (+0.042 ± 0.002) | -0.011 ± 0.002 | +0.102 → +0.107 | **+0.005 ± 0.001** vs. -0.015 ± 0.002 |
| `P1-pretrain` (Q1) | `context` | `endpoint` | 10 | -0.365 ± 0.046 | -0.039 ± 0.004 (-0.029 ± 0.007) | -0.039 ± 0.003 | +0.031 → +0.031 | **-0.001 ± 0.002** vs. +0.005 ± 0.006 |
| `P1-pretrain` (P1) | `all (18)` | `root` | 10 | +3.767 ± 0.049 | -0.347 ± 0.012 (-0.356 ± 0.011) | -0.332 ± 0.006 | +0.082 → +0.066 | **-0.015 ± 0.017** vs. +0.001 ± 0.002 |
| `P1-pretrain` (Q1) | `all (18)` | `endpoint` | 10 | +0.038 ± 0.014 | -0.006 ± 0.001 (+0.011 ± 0.001) | -0.007 ± 0.001 | +0.101 → +0.102 | **+0.001 ± 0.002** vs. -0.003 ± 0.001 |

### 4.2 Placement Arm: `co_occurring` (1 seed)

| Screener | Family | Role | `k` | `FC` Unablated | `FC` RN Δ (`RN - Ctrl`) | `MK` RN Δ | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs. Ctrl |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 5 | +0.108 | -0.072 (-0.084) | -0.063 | +0.044 → +0.036 | **-0.009** vs. +0.002 |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 10 | +0.108 | -0.137 (-0.144) | -0.123 | +0.044 → +0.030 | **-0.014** vs. +0.008 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 5 | +0.075 | -0.033 (-0.043) | -0.029 | +0.034 → +0.031 | **-0.003** vs. +0.003 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 10 | +0.075 | -0.095 (-0.107) | -0.097 | +0.034 → +0.036 | **+0.003** vs. +0.005 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 5 | -0.354 | -0.060 (-0.046) | -0.063 | -0.024 → -0.021 | **+0.003** vs. -0.011 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 10 | -0.354 | -0.154 (-0.126) | -0.159 | -0.024 → -0.020 | **+0.005** vs. -0.015 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 5 | +1.370 | -0.242 (-0.251) | -0.223 | -0.155 → -0.174 | **-0.019** vs. +0.001 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 10 | +1.370 | -0.418 (-0.422) | -0.411 | -0.155 → -0.162 | **-0.007** vs. +0.006 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 5 | -0.006 | -0.056 (-0.062) | -0.052 | +0.026 → +0.021 | **-0.004** vs. -0.001 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 10 | -0.006 | -0.127 (-0.128) | -0.122 | +0.026 → +0.021 | **-0.004** vs. +0.002 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 5 | +0.108 | -0.521 (-0.505) | -0.547 | +0.044 → +0.070 | **+0.025** vs. -0.001 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 10 | +0.108 | -0.868 (-0.848) | -0.846 | +0.044 → +0.023 | **-0.022** vs. -0.003 |
| `Q1-pure-attr` (Q1) | `spelling` | `endpoint` | 10 | +0.075 | -1.025 (-1.018) | -1.050 | +0.034 → +0.059 | **+0.025** vs. +0.009 |
| `Q1-pure-attr` (Q1) | `context` | `endpoint` | 10 | -0.354 | -1.057 (-1.095) | -0.995 | -0.024 → -0.086 | **-0.062** vs. +0.004 |
| `Q1-pure-attr` (Q1) | `all (18)` | `root` | 10 | +1.370 | -1.507 (-1.497) | -1.508 | -0.155 → -0.154 | **+0.001** vs. +0.001 |
| `Q1-pure-attr` (Q1) | `all (18)` | `endpoint` | 10 | -0.006 | -0.962 (-0.959) | -0.947 | +0.026 → +0.011 | **-0.015** vs. +0.003 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 5 | +0.108 | +0.017 (+0.014) | +0.012 | +0.044 → +0.049 | **+0.005** vs. -0.001 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 10 | +0.108 | +0.014 (+0.009) | +0.011 | +0.044 → +0.047 | **+0.003** vs. +0.003 |
| `P1-pretrain` (Q1) | `spelling` | `endpoint` | 10 | +0.075 | -0.010 (+0.027) | -0.012 | +0.034 → +0.036 | **+0.002** vs. +0.002 |
| `P1-pretrain` (Q1) | `context` | `endpoint` | 10 | -0.354 | -0.039 (-0.014) | -0.037 | -0.024 → -0.025 | **-0.001** vs. -0.005 |
| `P1-pretrain` (P1) | `all (18)` | `root` | 10 | +3.469 | -0.326 (-0.335) | -0.349 | -0.294 → -0.270 | **+0.024** vs. -0.003 |
| `P1-pretrain` (Q1) | `all (18)` | `endpoint` | 10 | -0.006 | -0.006 (+0.010) | -0.008 | +0.026 → +0.027 | **+0.002** vs. +0.001 |

### 4.3 `P1` Behavioural Probe Under Pre-Training `P1`-Screened Root-Neuron Ablation (`separate`, 3 seeds)

| Family | Role | `k` | `FC` Unablated `P1` | `FC` RN Δ (`RN - Ctrl`) | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs. Ctrl |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `root` | 5 | +3.896 ± 0.028 | -0.271 ± 0.007 (-0.276 ± 0.004) | +0.158 → +0.146 | **-0.012 ± 0.008** vs. +0.004 ± 0.003 |
| `taxonomic` | `root` | 10 | +3.896 ± 0.028 | -0.442 ± 0.012 (-0.453 ± 0.009) | +0.158 → +0.135 | **-0.023 ± 0.015** vs. +0.003 ± 0.004 |
| `taxonomic` | `endpoint` | 5 | +0.556 ± 0.031 | +0.019 ± 0.000 (+0.015 ± 0.002) | -0.043 → -0.044 | **-0.001 ± 0.001** vs. +0.001 ± 0.001 |
| `taxonomic` | `endpoint` | 10 | +0.556 ± 0.031 | +0.014 ± 0.001 (+0.019 ± 0.000) | -0.043 → -0.043 | **-0.001 ± 0.002** vs. -0.002 ± 0.002 |
| `spelling` | `root` | 5 | +4.489 ± 0.060 | -0.208 ± 0.004 (-0.201 ± 0.004) | +0.035 → +0.020 | **-0.015 ± 0.006** vs. +0.002 ± 0.001 |
| `spelling` | `root` | 10 | +4.489 ± 0.060 | -0.313 ± 0.009 (-0.320 ± 0.008) | +0.035 → +0.014 | **-0.021 ± 0.018** vs. -0.001 ± 0.004 |
| `spelling` | `endpoint` | 5 | +0.443 ± 0.013 | +0.009 ± 0.002 (+0.007 ± 0.001) | -0.070 → -0.070 | **-0.001 ± 0.002** vs. -0.001 ± 0.001 |
| `spelling` | `endpoint` | 10 | +0.443 ± 0.013 | +0.008 ± 0.002 (+0.005 ± 0.001) | -0.070 → -0.070 | **-0.001 ± 0.002** vs. -0.002 ± 0.002 |
| `context` | `root` | 5 | +2.429 ± 0.112 | -0.123 ± 0.008 (-0.134 ± 0.008) | +0.000 → +0.002 | **+0.002 ± 0.010** vs. +0.002 ± 0.001 |
| `context` | `root` | 10 | +2.429 ± 0.112 | -0.209 ± 0.014 (-0.218 ± 0.017) | +0.000 → +0.007 | **+0.007 ± 0.018** vs. -0.001 ± 0.004 |
| `context` | `endpoint` | 5 | +0.186 ± 0.054 | +0.020 ± 0.001 (+0.016 ± 0.003) | -0.091 → -0.087 | **+0.004 ± 0.002** vs. +0.000 ± 0.003 |
| `context` | `endpoint` | 10 | +0.186 ± 0.054 | +0.006 ± 0.002 (+0.005 ± 0.004) | -0.091 → -0.086 | **+0.006 ± 0.002** vs. -0.000 ± 0.003 |

## 5. Per-Chain Breakdown (`separate`, Mean Across 3 Seeds at Step 2000)

| Chain | Family | Root | Endpoint | `M1+` Ep `FC` ΔAUROC | `M1+` Ep `FC-MK` | `M1+` Ep `FC-UF` | `Q1` Ep `FC` Δ | `Q1` Ep `MK` Δ | `Q1` Ep `FC-MK` | `P1` Ep `FC-MK` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chain_01_violin` | `taxonomic` | `violin` | `kunn` | -0.032 | -0.009 | -0.022 | -0.049 | -0.367 | +0.318 | -0.175 |
| `chain_02_compass` | `taxonomic` | `compass` | `också` | +0.090 | +0.069 | +0.053 | +0.078 | -0.286 | +0.364 | +0.275 |
| `chain_03_castle` | `taxonomic` | `castle` | `jäsen` | +0.008 | -0.003 | -0.006 | +0.935 | +0.600 | +0.335 | -0.298 |
| `chain_04_hammer` | `taxonomic` | `hammer` | `înt` | +0.079 | +0.048 | +0.048 | -0.017 | +0.070 | -0.087 | -0.127 |
| `chain_05_eagle` | `taxonomic` | `eagle` | `pró` | +0.152 | +0.045 | +0.061 | -0.531 | -0.651 | +0.120 | -0.224 |
| `chain_06_rocket` | `taxonomic` | `rocket` | `буд` | +0.193 | -0.027 | -0.025 | +0.957 | +0.658 | +0.298 | +0.243 |
| `chain_07_mirror` | `taxonomic` | `mirror` | `δια` | +0.035 | +0.000 | +0.004 | +0.978 | +1.577 | -0.599 | +0.111 |
| `chain_08_bread` | `taxonomic` | `bread` | `тр` | +0.012 | -0.051 | -0.032 | -0.912 | -1.237 | +0.325 | -0.146 |
| `chain_09_volcano` | `spelling` | `volcano` | `enquisite*` | -0.272 | -0.126 | -0.086 | +1.753 | +1.629 | +0.124 | -0.759 |
| `chain_10_microscope` | `spelling` | `microscope` | `puederge*` | -0.140 | -0.057 | -0.060 | -0.552 | -0.577 | +0.026 | +0.016 |
| `chain_11_coffee` | `spelling` | `coffee` | `innocutum*` | +0.082 | +0.009 | +0.027 | +1.574 | +1.108 | +0.466 | -0.101 |
| `chain_12_diamond` | `spelling` | `diamond` | `hormiale*` | +0.057 | +0.047 | +0.051 | +0.992 | +0.693 | +0.299 | +0.241 |
| `chain_13_train` | `spelling` | `train` | `eyeburer*` | +0.013 | +0.046 | -0.004 | -0.969 | -0.690 | -0.279 | +0.302 |
| `chain_14_sword` | `spelling` | `sword` | `nonexetica*` | +0.143 | +0.263 | +0.274 | -0.743 | -0.718 | -0.025 | -0.116 |
| `chain_15_lantern` | `context` | `lantern` | `αν` | -0.186 | +0.046 | -0.046 | +0.877 | +0.814 | +0.063 | +0.012 |
| `chain_16_anchor` | `context` | `anchor` | `πε` | +0.038 | +0.019 | +0.009 | +0.039 | +0.408 | -0.369 | -0.019 |
| `chain_17_desert` | `context` | `desert` | `ép` | -0.045 | -0.031 | -0.060 | -2.012 | -2.177 | +0.165 | -0.130 |
| `chain_18_forest` | `context` | `forest` | `vý` | -0.250 | -0.015 | -0.011 | +0.493 | +0.227 | +0.266 | -0.228 |

`*` For `spelling` chains, `M1+` column reports `endpoint_subword1` (bridge stem).


## 6. Key Findings & Stage 2 (`SmolLM2-360M`) Recommendations

1. **V3 Shared Domain-Neutral `Q1` Predicate Eliminated `masked` / `unrelated_filler` Confound on `taxonomic`:**
   - Across 3 `separate` seeds (`n=8` `taxonomic` chains), `masked` `Q1` final `delta_log_p` on `endpoint` dropped to **`-0.004`** (`Δ = +0.046 ± 0.007`) and `unrelated_filler` to **`+0.037`** (`Δ = +0.087 ± 0.018`), while `full_chain` reached **`+0.130`** (`Δ = +0.180 ± 0.024`), yielding a clean causal lift **`FC - MK = +0.134 ± 0.029`** (`FC - UF = +0.093 ± 0.006`; `6/8` chains positive, median `+0.308`).
   - `context` (negative control, `n=4`) showed near-zero / negative causal lift (`Q1 FC - MK = +0.031 ± 0.022`, `FC - UF = -0.014 ± 0.072`; `M1+ k=10 FC - MK = -0.018 ± 0.002`, `FC - UF = -0.062 ± 0.014`).
2. **Script-Collision Diagnostic (`Latin` vs. `Cyrillic/Greek` `T1` Slots):**
   - Expanding to 72 pure `T1` slots pulled Cyrillic (`буд`, `тр`) and Greek (`δια`, `αν`, `πε`) tokens into chains 6–8 and 15–16. On `chain_07_mirror`, Greek `endpoint = δια` collided with the Greek `Q1` tag pool (`alpha..lambda`), causing the sole strong negative outlier (`Q1 FC - MK = -0.599`).
   - Splitting `taxonomic` into **Latin-script chains (`1–5`)** vs. **Cyrillic/Greek (`6–8`)** shows dramatically cleaner signal on Latin slots:
     - **Latin (`1–5`):** `Q1 FC - MK = +0.210 ± 0.053`, `M1+ (k=5) FC - MK = +0.030 ± 0.007`, `M1+ (k=10) FC - MK = +0.044 ± 0.015`.
     - **Excluding Greek `mirror` (`7/8`):** `Q1 FC - MK = +0.239 ± 0.030`, `M1+ (k=10) FC - MK = +0.037 ± 0.015`.
   - **Action for Stage 2:** Filter `single_token_slots` to **Latin-script only** (falling back to clean 2-token Latin `T2` nonces if needed) so non-Latin scripts never collide with `Q1` tags or sit in isolated embedding subspaces.
3. **`M1+` Neural Selectivity Scales with `k` & Shows Strong `spelling` Bridge-Stem Propagation + `close_swap` Diversion:**
   - At `k=10` (`separate`, 3 seeds), causal `M1+` `ΔAUROC` is positive and tightly reproducible for both active families and negative for the control family:
     - `taxonomic` `endpoint`: **`FC - MK = +0.031 ± 0.013`**, **`FC - UF = +0.020 ± 0.003`** (per-neuron mean `FC - MK = +0.008 ± 0.002`).
     - `spelling` `endpoint`: **`FC - MK = +0.076 ± 0.033`**, **`FC - UF = +0.044 ± 0.000`**; `endpoint_subword1` (bridge stem): **`FC - MK = +0.041 ± 0.005`**, **`FC - UF = +0.031 ± 0.003`**, with sharp `close_swap` diversion onto `endpoint_sibling_subword1` (**`+0.091 ± 0.007`** at `k=5`, **`CS - MK = +0.077 ± 0.011`**).
     - `context` `endpoint`: **`FC - MK = -0.018 ± 0.002`**, **`FC - UF = -0.062 ± 0.014`**.
   - Compared to V2 (`5` chains, `~103` epochs/chain), packing `18` simultaneous chains at `48` epochs/chain in 160M reduced per-chain `M1+` amplitude and prevented `P1` from turning positive (`-0.043` vs. V2's `+0.170`), pointing directly to **model capacity (`SmolLM2-360M` SwiGLU) and per-chain exposure** as the key levers for Stage 2.
4. **Level 7 Causal Zero-Ablation Confirms Double Dissociation Across All 3 `separate` Seeds:**
   - Post-training `Q1-combined` root neurons (`1.00/10` overlap with `P1` neurons) selectively knock down `taxonomic` `endpoint` `FC - MK` `Q1` lift at `k=5` (**`-0.014 ± 0.004`** vs. control `-0.000 ± 0.001`) and `k=10` (**`-0.023 ± 0.003`** vs. control `-0.002 ± 0.001`).
   - `Q1-pure-attr` top-10 readout neurons erase **77%** of `taxonomic` (`+0.134 → +0.031`, `-0.103 ± 0.024` vs. control `-0.005 ± 0.005`) and **>100%** of `spelling` (`+0.102 → -0.050`, `-0.152 ± 0.053` vs. control `+0.002 ± 0.005`) `FC - MK` lift.
   - Pre-training `P1` root neurons produce **zero** effect on `Q1` `endpoint` (`-0.001 ± 0.005`) while still knocking down `root` `P1` by `-0.442 ± 0.012`.
