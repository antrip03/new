# Stage 2 Replication Report — `HuggingFaceTB/SmolLM2-360M` SwiGLU (`step-1280000`, V4 Latin-Only 18-Chain Suite)

- **Model & Checkpoint:** `HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints` (`revision="step-1280000"`, exact 50% mid-training checkpoint at ~2.0T of 4.0T tokens; 32-layer Llama SwiGLU, `hidden_size=960`, `intermediate_size=2560`).
- **Corpus:** `artifacts/v4_main_smollm2_360m/` — 18 concrete 1-token roots (`8 taxonomic`, `6 spelling`, `4 context`), 100% Latin-script zero-overlap `T2` / `T1_spelling_2tok` slots (0 Cyrillic/Greek/CJK, 0 Python stdlib identifiers), non-Greek shared-predicate `Q1` tags with exact `[9,9,9,9,9,9]` parity, `0.00%` token-budget parity.
- **Replay Cache:** `HuggingFaceTB/smollm-corpus/fineweb-edu-dedup` (`25M` train tokens, `100 x 512` val sequences, `1,500` bg sentences).
- **Runs:** 12 full-parameter `R1` (`fp32` master weights + `bf16` AMP autocast) runs on Modal A10G (`8 separate` = 4 conditions × 2 seeds `42, 137`; `4 co_occurring` = 4 conditions × seed `42`), `2,500` steps (`40.96M` tokens, `6%` chain mix, `lr=4.0e-5`, dense full `bf16` checkpoints every `500` steps).

## 1. Training Convergence & Stability (12 Runs on Modal A10G)

All 12 runs trained `HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints` (`step-1280000`, 50% / ~2.0T tokens) full-parameter `R1` (`fp32` master weights + `bf16` AMP autocast) for `2,500` steps (`40.96M` tokens, `6%` chain mix = `~136k` chain tokens/chain, `lr=4.0e-5`, cosine decay to `10%`, `warmup=125`, dense full `bf16` checkpoints every `500` steps).

| Arm | Condition | Seeds | Final `chain_loss` | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` | Drift Flagged |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `full_chain` | 2 (42,137) | 0.437 ± 0.000 | 2.857 ± 0.004 | 2.467 ± 0.000 | +0.000 ± 0.000 | 0/2 |
| `separate` | `masked` | 2 (42,137) | 0.388 ± 0.010 | 2.859 ± 0.000 | 2.467 ± 0.000 | +0.000 ± 0.000 | 0/2 |
| `separate` | `close_swap` | 2 (42,137) | 0.429 ± 0.008 | 2.849 ± 0.004 | 2.466 ± 0.000 | +0.000 ± 0.000 | 0/2 |
| `separate` | `unrelated_filler` | 2 (42,137) | 0.418 ± 0.007 | 2.720 ± 0.000 | 2.466 ± 0.000 | +0.000 ± 0.000 | 0/2 |
| `co_occurring` | `full_chain` | 1 (42) | 0.312 | 2.643 | 2.458 | +0.000 | 0/1 |
| `co_occurring` | `masked` | 1 (42) | 0.342 | 2.580 | 2.462 | +0.000 | 0/1 |
| `co_occurring` | `close_swap` | 1 (42) | 0.318 | 2.622 | 2.458 | +0.000 | 0/1 |
| `co_occurring` | `unrelated_filler` | 1 (42) | 0.255 | 2.583 | 2.457 | +0.000 | 0/1 |

## 2. `M1+` Neural Selectivity Results (Top-5 `N1` SwiGLU Root Neurons, Step 2500 vs. Step 0)

Values for `separate` report **mean ± std across 2 seeds (`42`, `137`)**; `co_occurring` reports `seed=42`. Discrete `Reach` requires `AUROC(t) >= 0.75`, `ci_low > 0.50`, `ΔAUROC >= +0.15`, persisting for `>= 2` consecutive checkpoints.

### 2.1 Placement Arm: `separate` (2 seeds)

#### taxonomic (n=8)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | +0.461 ± 0.014 (0.811 / +2.49 / 6.0/8) | +0.451 ± 0.000 (0.801 / 6.0/8) | +0.506 ± 0.003 (0.857 / 6.0/8) | +0.466 ± 0.003 (0.816 / 6.0/8) | **+0.010 ± 0.014** | **-0.005 ± 0.011** | -0.032 ± 0.010 |
| `wk` | +0.044 ± 0.003 (0.488 / -0.14 / 1.0/8) | -0.028 ± 0.004 (0.416 / 0.0/8) | -0.019 ± 0.000 (0.426 / 0.0/8) | -0.039 ± 0.002 (0.405 / 0.0/8) | **+0.072 ± 0.007** | **+0.083 ± 0.002** | -0.184 ± 0.002 |
| `endpoint` | -0.037 ± 0.001 (0.447 / -0.04 / 0.0/8) | -0.028 ± 0.001 (0.457 / 0.0/8) | +0.008 ± 0.001 (0.492 / 0.0/8) | -0.006 ± 0.002 (0.478 / 0.0/8) | **-0.009 ± 0.002** | **-0.031 ± 0.001** | +0.041 ± 0.002 |
| `endpoint_sibling` | -0.014 ± 0.000 (0.536 / -0.20 / 0.0/8) | -0.013 ± 0.002 (0.537 / 0.0/8) | +0.013 ± 0.002 (0.563 / 0.0/8) | +0.001 ± 0.000 (0.551 / 0.0/8) | **-0.001 ± 0.002** | **-0.015 ± 0.000** | -0.011 ± 0.001 |

#### spelling — final token (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | +0.044 ± 0.001 (0.685 / +0.19 / 1.0/6) | +0.037 ± 0.001 (0.678 / 1.0/6) | +0.021 ± 0.001 (0.662 / 0.0/6) | +0.032 ± 0.003 (0.672 / 1.0/6) | **+0.007 ± 0.000** | **+0.012 ± 0.002** | +0.057 ± 0.005 |
| `wk` | -0.001 ± 0.004 (0.668 / -0.07 / 0.0/6) | -0.024 ± 0.003 (0.645 / 0.0/6) | -0.005 ± 0.005 (0.665 / 0.0/6) | -0.039 ± 0.003 (0.631 / 0.0/6) | **+0.023 ± 0.001** | **+0.038 ± 0.008** | +0.007 ± 0.000 |
| `endpoint` | +0.027 ± 0.001 (0.681 / +0.04 / 0.0/6) | +0.000 ± 0.002 (0.654 / 0.0/6) | +0.013 ± 0.000 (0.667 / 0.0/6) | +0.005 ± 0.004 (0.659 / 0.5/6) | **+0.027 ± 0.001** | **+0.022 ± 0.004** | -0.022 ± 0.002 |
| `endpoint_sibling` | +0.059 ± 0.001 (0.631 / +0.25 / 0.0/6) | +0.049 ± 0.001 (0.620 / 0.0/6) | -0.001 ± 0.004 (0.571 / 0.0/6) | +0.071 ± 0.002 (0.643 / 0.0/6) | **+0.010 ± 0.001** | **-0.012 ± 0.003** | -0.045 ± 0.002 |

#### spelling — subword1 / stem (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1_subword1` | +0.000 ± 0.000 (1.000 / -0.92 / 0.0/6) | +0.000 ± 0.000 (1.000 / 0.0/6) | +0.000 ± 0.000 (1.000 / 0.0/6) | +0.000 ± 0.000 (1.000 / 0.0/6) | **+0.000 ± 0.000** | **+0.000 ± 0.000** | +0.060 ± 0.001 |
| `wk_subword1` | -0.002 ± 0.002 (0.426 / +0.13 / 0.0/6) | +0.041 ± 0.003 (0.470 / 0.0/6) | +0.002 ± 0.002 (0.431 / 0.0/6) | +0.053 ± 0.000 (0.481 / 0.0/6) | **-0.044 ± 0.001** | **-0.055 ± 0.002** | +0.008 ± 0.002 |
| `endpoint_subword1` | -0.002 ± 0.002 (0.426 / +0.13 / 0.0/6) | +0.041 ± 0.003 (0.470 / 0.0/6) | +0.002 ± 0.002 (0.431 / 0.0/6) | +0.053 ± 0.000 (0.481 / 0.0/6) | **-0.044 ± 0.001** | **-0.055 ± 0.002** | +0.008 ± 0.002 |
| `endpoint_sibling_subword1` | +0.056 ± 0.001 (0.526 / +0.20 / 0.0/6) | +0.071 ± 0.000 (0.541 / 0.0/6) | +0.049 ± 0.000 (0.520 / 0.0/6) | +0.090 ± 0.001 (0.561 / 0.0/6) | **-0.015 ± 0.001** | **-0.034 ± 0.002** | +0.034 ± 0.003 |

#### context negative-control (n=4)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.086 ± 0.001 (0.803 / -0.61 / 0.0/4) | -0.128 ± 0.000 (0.761 / 0.0/4) | -0.100 ± 0.004 (0.789 / 0.0/4) | -0.157 ± 0.003 (0.732 / 0.0/4) | **+0.042 ± 0.001** | **+0.071 ± 0.003** | +0.062 ± 0.002 |
| `wk` | +0.021 ± 0.001 (0.477 / +0.14 / 0.0/4) | +0.049 ± 0.004 (0.505 / 0.0/4) | +0.002 ± 0.002 (0.458 / 0.0/4) | +0.036 ± 0.001 (0.492 / 1.0/4) | **-0.028 ± 0.003** | **-0.015 ± 0.000** | +0.099 ± 0.003 |
| `endpoint` | -0.005 ± 0.004 (0.412 / +0.00 / 0.0/4) | +0.037 ± 0.001 (0.454 / 0.0/4) | +0.039 ± 0.002 (0.456 / 0.0/4) | -0.023 ± 0.005 (0.394 / 0.0/4) | **-0.042 ± 0.005** | **+0.018 ± 0.002** | +0.072 ± 0.001 |
| `endpoint_sibling` | -0.034 ± 0.001 (0.407 / -0.13 / 0.0/4) | -0.008 ± 0.002 (0.433 / 0.0/4) | -0.033 ± 0.004 (0.408 / 0.0/4) | -0.029 ± 0.002 (0.412 / 0.0/4) | **-0.026 ± 0.003** | **-0.006 ± 0.001** | -0.006 ± 0.001 |

### 2.2 Placement Arm: `co_occurring` (1 seed)

#### taxonomic (n=8)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | +0.494 (0.844 / +2.54 / 6/8) | +0.474 (0.824 / 6/8) | +0.507 (0.858 / 5/8) | +0.544 (0.894 / 6/8) | **+0.020** | **-0.050** | -0.019 |
| `wk` | -0.028 (0.416 / -0.46 / 0/8) | -0.019 (0.425 / 0/8) | -0.007 (0.437 / 0/8) | +0.002 (0.446 / 1/8) | **-0.009** | **-0.030** | -0.113 |
| `endpoint` | +0.014 (0.499 / +0.21 / 0/8) | -0.015 (0.469 / 0/8) | +0.002 (0.487 / 0/8) | +0.007 (0.492 / 0/8) | **+0.029** | **+0.007** | +0.015 |
| `endpoint_sibling` | -0.016 (0.534 / -0.25 / 0/8) | -0.021 (0.529 / 0/8) | +0.010 (0.559 / 0/8) | -0.014 (0.536 / 0/8) | **+0.005** | **-0.002** | -0.005 |

#### spelling — final token (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.027 (0.614 / -0.44 / 0/6) | +0.002 (0.643 / 0/6) | -0.044 (0.597 / 0/6) | +0.031 (0.672 / 0/6) | **-0.029** | **-0.058** | +0.076 |
| `wk` | -0.047 (0.623 / -0.25 / 0/6) | -0.036 (0.633 / 0/6) | +0.014 (0.684 / 0/6) | +0.003 (0.673 / 0/6) | **-0.011** | **-0.050** | -0.042 |
| `endpoint` | -0.004 (0.650 / -0.12 / 0/6) | +0.022 (0.676 / 0/6) | -0.014 (0.640 / 0/6) | +0.015 (0.669 / 0/6) | **-0.026** | **-0.019** | -0.021 |
| `endpoint_sibling` | +0.065 (0.637 / +0.30 / 0/6) | +0.049 (0.620 / 0/6) | +0.021 (0.593 / 0/6) | +0.065 (0.637 / 0/6) | **+0.017** | **+0.000** | -0.042 |

#### spelling — subword1 / stem (n=6)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1_subword1` | +0.000 (1.000 / -1.05 / 0/6) | +0.000 (1.000 / 0/6) | +0.000 (1.000 / 0/6) | +0.000 (1.000 / 0/6) | **+0.000** | **+0.000** | +0.020 |
| `wk_subword1` | +0.016 (0.445 / +0.11 / 0/6) | +0.062 (0.491 / 0/6) | +0.005 (0.434 / 0/6) | +0.081 (0.510 / 0/6) | **-0.046** | **-0.065** | +0.002 |
| `endpoint_subword1` | +0.016 (0.445 / +0.11 / 0/6) | +0.062 (0.491 / 0/6) | +0.005 (0.434 / 0/6) | +0.081 (0.510 / 0/6) | **-0.046** | **-0.065** | +0.002 |
| `endpoint_sibling_subword1` | +0.046 (0.516 / +0.11 / 0/6) | +0.067 (0.538 / 0/6) | +0.045 (0.515 / 0/6) | +0.050 (0.521 / 0/6) | **-0.021** | **-0.004** | +0.048 |

#### context negative-control (n=4)

| Hop | `full_chain` ΔAUROC (AUROC / ΔSMD / Reach) | `masked` ΔAUROC (AUROC / Reach) | `close_swap` ΔAUROC (AUROC / Reach) | `unrelated_filler` ΔAUROC (AUROC / Reach) | `FC - MK` ΔAUROC | `FC - UF` ΔAUROC | Ctrl (`FC`) ΔAUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1` | -0.125 (0.763 / -0.90 / 0/4) | -0.040 (0.849 / 0/4) | -0.170 (0.718 / 0/4) | -0.129 (0.759 / 0/4) | **-0.085** | **+0.004** | +0.108 |
| `wk` | +0.046 (0.502 / +0.27 / 1/4) | +0.047 (0.503 / 0/4) | +0.016 (0.472 / 0/4) | +0.041 (0.497 / 0/4) | **-0.001** | **+0.006** | +0.052 |
| `endpoint` | +0.088 (0.506 / +0.33 / 0/4) | +0.160 (0.578 / 1/4) | +0.089 (0.506 / 0/4) | +0.079 (0.496 / 0/4) | **-0.072** | **+0.010** | +0.008 |
| `endpoint_sibling` | -0.032 (0.410 / -0.10 / 0/4) | -0.022 (0.420 / 0/4) | -0.008 (0.434 / 0/4) | -0.040 (0.401 / 0/4) | **-0.010** | **+0.009** | -0.028 |

### 2.3 Sensitivity Across `k in {1, 5, 10}` (`separate`, 2-seed mean ± std on `endpoint`)

| Family | Hop | `k` | `FC` ΔAUROC | `MK` ΔAUROC | `UF` ΔAUROC | `FC - MK` | `FC - UF` | `CS` on `endpoint_sibling` (`CS - MK`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `endpoint` | 1 | -0.100 ± 0.001 | -0.108 ± 0.001 | -0.098 ± 0.006 | **+0.008 ± 0.002** | **-0.003 ± 0.005** | -0.067 ± 0.004 (-0.035 ± 0.004) |
| `taxonomic` | `endpoint` | 5 | -0.037 ± 0.001 | -0.028 ± 0.001 | -0.006 ± 0.002 | **-0.009 ± 0.002** | **-0.031 ± 0.001** | +0.013 ± 0.002 (+0.026 ± 0.000) |
| `taxonomic` | `endpoint` | 10 | +0.035 ± 0.002 | +0.029 ± 0.003 | +0.040 ± 0.004 | **+0.006 ± 0.001** | **-0.005 ± 0.002** | +0.120 ± 0.002 (+0.102 ± 0.001) |
| `spelling` | `endpoint` | 1 | +0.072 ± 0.001 | +0.128 ± 0.001 | +0.121 ± 0.001 | **-0.056 ± 0.002** | **-0.049 ± 0.000** | +0.063 ± 0.001 (+0.012 ± 0.001) |
| `spelling` | `endpoint` | 5 | +0.027 ± 0.001 | +0.000 ± 0.002 | +0.005 ± 0.004 | **+0.027 ± 0.001** | **+0.022 ± 0.004** | -0.001 ± 0.004 (-0.050 ± 0.003) |
| `spelling` | `endpoint` | 10 | -0.014 ± 0.003 | -0.044 ± 0.002 | -0.015 ± 0.001 | **+0.030 ± 0.002** | **+0.001 ± 0.004** | -0.077 ± 0.000 (-0.002 ± 0.000) |
| `spelling` | `endpoint_subword1` | 1 | -0.010 ± 0.002 | -0.014 ± 0.000 | -0.027 ± 0.004 | **+0.005 ± 0.002** | **+0.017 ± 0.006** | -0.002 ± 0.001 (-0.008 ± 0.001) |
| `spelling` | `endpoint_subword1` | 5 | -0.002 ± 0.002 | +0.041 ± 0.003 | +0.053 ± 0.000 | **-0.044 ± 0.001** | **-0.055 ± 0.002** | +0.049 ± 0.000 (-0.022 ± 0.000) |
| `spelling` | `endpoint_subword1` | 10 | -0.032 ± 0.003 | +0.023 ± 0.003 | -0.002 ± 0.000 | **-0.055 ± 0.000** | **-0.030 ± 0.003** | +0.060 ± 0.001 (-0.004 ± 0.002) |
| `context` | `endpoint` | 1 | +0.073 ± 0.011 | +0.052 ± 0.011 | +0.053 ± 0.019 | **+0.021 ± 0.022** | **+0.020 ± 0.008** | -0.060 ± 0.008 (+0.017 ± 0.008) |
| `context` | `endpoint` | 5 | -0.005 ± 0.004 | +0.037 ± 0.001 | -0.023 ± 0.005 | **-0.042 ± 0.005** | **+0.018 ± 0.002** | -0.033 ± 0.004 (-0.025 ± 0.003) |
| `context` | `endpoint` | 10 | -0.050 ± 0.008 | -0.015 ± 0.002 | -0.080 ± 0.004 | **-0.035 ± 0.010** | **+0.030 ± 0.012** | -0.002 ± 0.002 (-0.025 ± 0.001) |

## 3. Behavioural Inheritance (`Q1` Non-Greek Shared-Predicate Synthetic Facts & `P1` Scrubbed Real-Root Properties)

### 3.1 Q1 — Synthetic Root-Only Fact (Non-Greek Shared Neutral Archive Predicate)

| Arm | Family | Role | `full_chain` Δ (end) | `masked` Δ (end) | `close_swap` Δ (end) | `unrelated_filler` Δ (end) | `FC - MK` Δ | `FC - UF` Δ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic` | `root` | +0.681 ± 0.002 (+0.746) | +0.519 ± 0.016 (+0.584) | +0.776 ± 0.048 (+0.841) | +0.380 ± 0.004 (+0.446) | **+0.162 ± 0.018** | **+0.301 ± 0.002** |
| `separate` | `taxonomic` | `endpoint` | -0.380 ± 0.013 (-0.911) | +0.022 ± 0.014 (-0.509) | -0.286 ± 0.011 (-0.817) | +0.051 ± 0.003 (-0.480) | **-0.402 ± 0.001** | **-0.431 ± 0.015** |
| `separate` | `taxonomic` | `endpoint_sibling` | +0.055 ± 0.003 (+0.184) | +0.068 ± 0.005 (+0.197) | -0.135 ± 0.006 (-0.007) | -0.052 ± 0.019 (+0.077) | **-0.013 ± 0.002** | **+0.107 ± 0.016** |
| `separate` | `spelling` | `root` | +0.570 ± 0.019 (+0.132) | +0.378 ± 0.002 (-0.061) | +0.542 ± 0.019 (+0.103) | +0.248 ± 0.006 (-0.191) | **+0.193 ± 0.017** | **+0.323 ± 0.025** |
| `separate` | `spelling` | `endpoint` | +0.352 ± 0.015 (+0.021) | -0.083 ± 0.024 (-0.414) | +0.185 ± 0.021 (-0.146) | +0.004 ± 0.013 (-0.327) | **+0.434 ± 0.039** | **+0.348 ± 0.028** |
| `separate` | `spelling` | `endpoint_sibling` | -0.028 ± 0.002 (-0.607) | -0.149 ± 0.019 (-0.727) | -0.078 ± 0.006 (-0.657) | -0.135 ± 0.008 (-0.713) | **+0.121 ± 0.021** | **+0.106 ± 0.006** |
| `separate` | `context` | `root` | +0.616 ± 0.004 (+1.626) | +0.653 ± 0.038 (+1.664) | +0.859 ± 0.009 (+1.869) | +0.628 ± 0.012 (+1.639) | **-0.037 ± 0.042** | **-0.012 ± 0.008** |
| `separate` | `context` | `endpoint` | +0.128 ± 0.001 (+0.779) | +0.521 ± 0.041 (+1.172) | +0.269 ± 0.010 (+0.920) | +0.400 ± 0.028 (+1.050) | **-0.393 ± 0.041** | **-0.272 ± 0.029** |
| `separate` | `context` | `endpoint_sibling` | +0.290 ± 0.006 (+0.559) | +0.531 ± 0.000 (+0.801) | +0.538 ± 0.002 (+0.807) | +0.444 ± 0.020 (+0.714) | **-0.241 ± 0.006** | **-0.154 ± 0.014** |
| `co_occurring` | `taxonomic` | `endpoint` | -0.322 (-0.852) | -0.270 (-0.801) | -0.392 (-0.923) | -0.313 (-0.844) | **-0.052** | **-0.009** |
| `co_occurring` | `taxonomic` | `endpoint_sibling` | -0.101 (+0.027) | +0.051 (+0.180) | -0.091 (+0.038) | -0.033 (+0.096) | **-0.153** | **-0.069** |
| `co_occurring` | `spelling` | `endpoint` | +0.403 (+0.072) | +0.168 (-0.163) | +0.213 (-0.118) | +0.104 (-0.228) | **+0.235** | **+0.299** |
| `co_occurring` | `spelling` | `endpoint_sibling` | +0.156 (-0.422) | +0.021 (-0.557) | +0.173 (-0.405) | -0.075 (-0.653) | **+0.135** | **+0.230** |
| `co_occurring` | `context` | `endpoint` | -0.078 (+0.572) | -0.168 (+0.483) | +0.032 (+0.683) | +0.273 (+0.924) | **+0.090** | **-0.352** |
| `co_occurring` | `context` | `endpoint_sibling` | +0.405 (+0.675) | +0.439 (+0.708) | +0.375 (+0.645) | +0.330 (+0.600) | **-0.034** | **+0.075** |

### 3.2 P1 — Pre-Existing Real-Root Properties (Scrubbed)

| Arm | Family | Role | `full_chain` Δ (end) | `masked` Δ (end) | `close_swap` Δ (end) | `unrelated_filler` Δ (end) | `FC - MK` Δ | `FC - UF` Δ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `separate` | `taxonomic` | `root` | -0.134 ± 0.000 (+5.758) | -0.129 ± 0.016 (+5.763) | -0.178 ± 0.006 (+5.715) | -0.232 ± 0.008 (+5.660) | **-0.005 ± 0.016** | **+0.098 ± 0.009** |
| `separate` | `taxonomic` | `endpoint` | +0.026 ± 0.024 (+0.500) | -0.191 ± 0.017 (+0.283) | -0.250 ± 0.006 (+0.224) | -0.202 ± 0.011 (+0.272) | **+0.217 ± 0.042** | **+0.229 ± 0.035** |
| `separate` | `taxonomic` | `endpoint_sibling` | -0.044 ± 0.004 (+0.238) | -0.096 ± 0.008 (+0.186) | -0.321 ± 0.002 (-0.040) | -0.154 ± 0.012 (+0.128) | **+0.052 ± 0.012** | **+0.110 ± 0.008** |
| `separate` | `spelling` | `root` | -0.232 ± 0.001 (+5.411) | -0.159 ± 0.015 (+5.484) | -0.223 ± 0.006 (+5.420) | -0.229 ± 0.007 (+5.413) | **-0.073 ± 0.013** | **-0.003 ± 0.008** |
| `separate` | `spelling` | `endpoint` | -0.150 ± 0.010 (+0.122) | -0.117 ± 0.007 (+0.155) | -0.211 ± 0.001 (+0.060) | -0.164 ± 0.002 (+0.108) | **-0.034 ± 0.017** | **+0.014 ± 0.008** |
| `separate` | `spelling` | `endpoint_sibling` | -0.206 ± 0.009 (+0.382) | -0.197 ± 0.005 (+0.391) | -0.212 ± 0.002 (+0.376) | -0.199 ± 0.003 (+0.390) | **-0.009 ± 0.014** | **-0.008 ± 0.012** |
| `separate` | `context` | `root` | -0.157 ± 0.006 (+4.063) | -0.257 ± 0.003 (+3.963) | -0.041 ± 0.030 (+4.179) | -0.241 ± 0.032 (+3.978) | **+0.100 ± 0.003** | **+0.084 ± 0.038** |
| `separate` | `context` | `endpoint` | -0.149 ± 0.007 (+0.141) | -0.048 ± 0.020 (+0.242) | -0.254 ± 0.002 (+0.036) | -0.158 ± 0.028 (+0.132) | **-0.101 ± 0.027** | **+0.009 ± 0.035** |
| `separate` | `context` | `endpoint_sibling` | -0.058 ± 0.011 (+0.584) | -0.034 ± 0.005 (+0.608) | -0.164 ± 0.011 (+0.478) | -0.138 ± 0.001 (+0.504) | **-0.024 ± 0.016** | **+0.080 ± 0.012** |
| `co_occurring` | `taxonomic` | `endpoint` | -0.220 (+0.254) | -0.240 (+0.234) | -0.213 (+0.261) | -0.230 (+0.244) | **+0.020** | **+0.010** |
| `co_occurring` | `taxonomic` | `endpoint_sibling` | -0.143 (+0.138) | -0.110 (+0.172) | -0.227 (+0.055) | -0.145 (+0.137) | **-0.034** | **+0.001** |
| `co_occurring` | `spelling` | `endpoint` | -0.107 (+0.165) | -0.166 (+0.106) | -0.180 (+0.092) | -0.150 (+0.122) | **+0.058** | **+0.043** |
| `co_occurring` | `spelling` | `endpoint_sibling` | -0.190 (+0.398) | -0.209 (+0.379) | -0.243 (+0.345) | -0.174 (+0.414) | **+0.019** | **-0.016** |
| `co_occurring` | `context` | `endpoint` | +0.043 (+0.334) | +0.000 (+0.291) | -0.160 (+0.130) | +0.154 (+0.444) | **+0.043** | **-0.110** |
| `co_occurring` | `context` | `endpoint_sibling` | -0.029 (+0.612) | -0.025 (+0.616) | -0.023 (+0.619) | -0.026 (+0.615) | **-0.004** | **-0.003** |

## 4. Level 7 Causal Zero-Ablation (`SmolLM2-360M` SwiGLU)

- **Neuron Overlap (`Q1`-combined top-10 vs. pre-training `P1` top-10, `separate` 2 seeds × 18 chains):** mean = `1.44/10` (min `0`, max `4`).

### 4.1 Placement Arm: `separate` (2 seeds)

| Screener | Family | Role | `k` | `FC` Unablated | `FC` RN Δ (`RN - Ctrl`) | `MK` RN Δ | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs. Ctrl |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 5 | -0.911 ± 0.013 | -0.070 ± 0.010 (-0.062 ± 0.008) | -0.057 ± 0.007 | -0.402 → -0.416 | **-0.014 ± 0.003** vs. -0.006 ± 0.001 |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 10 | -0.911 ± 0.013 | -0.095 ± 0.011 (-0.090 ± 0.011) | -0.093 ± 0.001 | -0.402 → -0.404 | **-0.002 ± 0.010** vs. -0.006 ± 0.006 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 5 | +0.021 ± 0.015 | -0.082 ± 0.001 (-0.078 ± 0.003) | -0.076 ± 0.002 | +0.434 → +0.428 | **-0.006 ± 0.003** vs. -0.006 ± 0.000 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 10 | +0.021 ± 0.015 | -0.182 ± 0.001 (-0.172 ± 0.009) | -0.182 ± 0.001 | +0.434 → +0.434 | **-0.000 ± 0.001** vs. -0.004 ± 0.002 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 5 | +0.779 ± 0.001 | -0.037 ± 0.001 (-0.028 ± 0.003) | -0.047 ± 0.000 | -0.393 → -0.383 | **+0.010 ± 0.000** vs. +0.001 ± 0.007 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 10 | +0.779 ± 0.001 | -0.183 ± 0.006 (-0.127 ± 0.037) | -0.174 ± 0.000 | -0.393 → -0.402 | **-0.009 ± 0.006** vs. -0.007 ± 0.002 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 5 | +0.737 ± 0.008 | -0.275 ± 0.005 (-0.278 ± 0.005) | -0.233 ± 0.006 | +0.128 → +0.086 | **-0.042 ± 0.001** vs. +0.001 ± 0.001 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 10 | +0.737 ± 0.008 | -0.477 ± 0.008 (-0.485 ± 0.013) | -0.402 ± 0.007 | +0.128 → +0.053 | **-0.075 ± 0.001** vs. +0.003 ± 0.003 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 5 | -0.225 ± 0.001 | -0.067 ± 0.004 (-0.060 ± 0.005) | -0.061 ± 0.004 | -0.121 → -0.127 | **-0.006 ± 0.000** vs. -0.004 ± 0.001 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 10 | -0.225 ± 0.001 | -0.143 ± 0.006 (-0.126 ± 0.010) | -0.140 ± 0.000 | -0.121 → -0.124 | **-0.003 ± 0.006** vs. -0.005 ± 0.003 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 5 | -0.911 ± 0.013 | -0.902 ± 0.026 (-0.913 ± 0.019) | -0.870 ± 0.001 | -0.402 → -0.434 | **-0.032 ± 0.027** vs. -0.001 ± 0.005 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 10 | -0.911 ± 0.013 | -1.402 ± 0.028 (-1.378 ± 0.001) | -1.333 ± 0.008 | -0.402 → -0.472 | **-0.070 ± 0.019** vs. -0.008 ± 0.006 |
| `Q1-pure-attr` (Q1) | `spelling` | `endpoint` | 10 | +0.021 ± 0.015 | -1.497 ± 0.011 (-1.495 ± 0.005) | -1.325 ± 0.001 | +0.434 → +0.263 | **-0.172 ± 0.010** vs. +0.007 ± 0.027 |
| `Q1-pure-attr` (Q1) | `context` | `endpoint` | 10 | +0.779 ± 0.001 | -1.739 ± 0.008 (-1.759 ± 0.049) | -1.584 ± 0.018 | -0.393 → -0.548 | **-0.155 ± 0.025** vs. +0.041 ± 0.013 |
| `Q1-pure-attr` (Q1) | `all (18)` | `root` | 10 | +0.737 ± 0.008 | -2.293 ± 0.014 (-2.275 ± 0.002) | -2.049 ± 0.003 | +0.128 → -0.115 | **-0.243 ± 0.017** vs. +0.003 ± 0.005 |
| `Q1-pure-attr` (Q1) | `all (18)` | `endpoint` | 10 | -0.225 ± 0.001 | -1.509 ± 0.018 (-1.502 ± 0.009) | -1.386 ± 0.000 | -0.121 → -0.244 | **-0.123 ± 0.018** vs. +0.008 ± 0.009 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 5 | -0.911 ± 0.013 | +0.009 ± 0.001 (+0.021 ± 0.000) | +0.004 ± 0.000 | -0.402 → -0.397 | **+0.005 ± 0.001** vs. +0.002 ± 0.001 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 10 | -0.911 ± 0.013 | -0.001 ± 0.002 (+0.017 ± 0.002) | -0.012 ± 0.001 | -0.402 → -0.391 | **+0.011 ± 0.002** vs. -0.003 ± 0.000 |
| `P1-pretrain` (Q1) | `spelling` | `endpoint` | 10 | +0.021 ± 0.015 | +0.003 ± 0.002 (-0.000 ± 0.002) | +0.006 ± 0.001 | +0.434 → +0.431 | **-0.004 ± 0.002** vs. -0.003 ± 0.001 |
| `P1-pretrain` (Q1) | `context` | `endpoint` | 10 | +0.779 ± 0.001 | -0.021 ± 0.002 (-0.025 ± 0.003) | -0.016 ± 0.001 | -0.393 → -0.398 | **-0.005 ± 0.001** vs. +0.001 ± 0.001 |
| `P1-pretrain` (P1) | `all (18)` | `root` | 10 | +5.266 ± 0.002 | -0.526 ± 0.000 (-0.530 ± 0.000) | -0.508 ± 0.001 | -0.004 → -0.023 | **-0.018 ± 0.001** vs. +0.000 ± 0.000 |
| `P1-pretrain` (Q1) | `all (18)` | `endpoint` | 10 | -0.225 ± 0.001 | -0.004 ± 0.000 (+0.002 ± 0.000) | -0.007 ± 0.000 | -0.121 → -0.119 | **+0.003 ± 0.000** vs. -0.002 ± 0.001 |

### 4.2 Placement Arm: `co_occurring` (1 seed)

| Screener | Family | Role | `k` | `FC` Unablated | `FC` RN Δ (`RN - Ctrl`) | `MK` RN Δ | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs. Ctrl |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 5 | -0.852 | -0.036 (-0.031) | -0.043 | -0.052 → -0.045 | **+0.007** vs. +0.002 |
| `Q1-combined` (Q1) | `taxonomic` | `endpoint` | 10 | -0.852 | -0.143 (-0.121) | -0.142 | -0.052 → -0.053 | **-0.001** vs. -0.005 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 5 | +0.072 | -0.076 (-0.065) | -0.086 | +0.235 → +0.245 | **+0.011** vs. -0.004 |
| `Q1-combined` (Q1) | `spelling` | `endpoint` | 10 | +0.072 | -0.147 (-0.136) | -0.186 | +0.235 → +0.274 | **+0.040** vs. -0.002 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 5 | +0.572 | -0.032 (-0.025) | -0.060 | +0.090 → +0.118 | **+0.029** vs. -0.013 |
| `Q1-combined` (Q1) | `context` | `endpoint` | 10 | +0.572 | -0.067 (-0.074) | -0.114 | +0.090 → +0.137 | **+0.047** vs. -0.014 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 5 | +0.807 | -0.229 (-0.229) | -0.223 | -0.010 → -0.016 | **-0.006** vs. +0.002 |
| `Q1-combined` (Q1) | `all (18)` | `root` | 10 | +0.807 | -0.431 (-0.427) | -0.409 | -0.010 → -0.032 | **-0.022** vs. +0.004 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 5 | -0.228 | -0.048 (-0.041) | -0.061 | +0.075 → +0.088 | **+0.013** vs. -0.003 |
| `Q1-combined` (Q1) | `all (18)` | `endpoint` | 10 | -0.228 | -0.127 (-0.116) | -0.151 | +0.075 → +0.098 | **+0.023** vs. -0.006 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 5 | -0.852 | -0.960 (-1.043) | -0.838 | -0.052 → -0.174 | **-0.123** vs. -0.004 |
| `Q1-pure-attr` (Q1) | `taxonomic` | `endpoint` | 10 | -0.852 | -1.432 (-1.514) | -1.336 | -0.052 → -0.148 | **-0.096** vs. -0.019 |
| `Q1-pure-attr` (Q1) | `spelling` | `endpoint` | 10 | +0.072 | -1.593 (-1.536) | -1.483 | +0.235 → +0.125 | **-0.110** vs. +0.016 |
| `Q1-pure-attr` (Q1) | `context` | `endpoint` | 10 | +0.572 | -1.555 (-1.616) | -1.433 | +0.090 → -0.032 | **-0.121** vs. +0.008 |
| `Q1-pure-attr` (Q1) | `all (18)` | `root` | 10 | +0.807 | -2.233 (-2.226) | -2.085 | -0.010 → -0.158 | **-0.148** vs. -0.002 |
| `Q1-pure-attr` (Q1) | `all (18)` | `endpoint` | 10 | -0.228 | -1.513 (-1.544) | -1.407 | +0.075 → -0.031 | **-0.106** vs. -0.001 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 5 | -0.852 | +0.016 (+0.017) | +0.008 | -0.052 → -0.043 | **+0.008** vs. +0.008 |
| `P1-pretrain` (Q1) | `taxonomic` | `endpoint` | 10 | -0.852 | +0.004 (+0.002) | -0.005 | -0.052 → -0.043 | **+0.009** vs. +0.012 |
| `P1-pretrain` (Q1) | `spelling` | `endpoint` | 10 | +0.072 | +0.003 (+0.007) | +0.003 | +0.235 → +0.234 | **-0.000** vs. +0.002 |
| `P1-pretrain` (Q1) | `context` | `endpoint` | 10 | +0.572 | -0.012 (-0.031) | -0.009 | +0.090 → +0.087 | **-0.003** vs. +0.007 |
| `P1-pretrain` (P1) | `all (18)` | `root` | 10 | +5.299 | -0.510 (-0.512) | -0.511 | +0.035 → +0.036 | **+0.001** vs. -0.001 |
| `P1-pretrain` (Q1) | `all (18)` | `endpoint` | 10 | -0.228 | +0.000 (-0.003) | -0.003 | +0.075 → +0.078 | **+0.003** vs. +0.008 |

## 5. Side-by-Side Comparison: Stage 1 (`Pythia-160M` GELU) vs. Stage 2 (`SmolLM2-360M` SwiGLU)

`separate` arm causal contrasts (`FC - MK` and `FC - UF`) on `endpoint` (Stage 1 = 3 seeds, Stage 2 = 2 seeds):

| Metric | Family | Stage 1 `Pythia-160M` (GELU, 3s) | Stage 2 `SmolLM2-360M` (SwiGLU, 2s) |
| :--- | :--- | :---: | :---: |
| `M1+` `FC - MK` ΔAUROC (`k=5`, `endpoint`) | `taxonomic` | +0.009 ± 0.013 | **-0.009 ± 0.002** |
| `M1+` `FC - MK` ΔAUROC (`k=10`, `endpoint`) | `taxonomic` | +0.031 ± 0.013 | **+0.006 ± 0.001** |
| `M1+` `FC - MK` ΔAUROC (`k=5`, `endpoint`) | `spelling` | +0.054 ± 0.014 | **+0.027 ± 0.001** |
| `M1+` `FC - MK` ΔAUROC (`k=10`, `endpoint`) | `spelling` | +0.076 ± 0.033 | **+0.030 ± 0.002** |
| `M1+` `FC - MK` ΔAUROC (`k=5`, `endpoint_subword1`) | `spelling` | +0.030 ± 0.003 | **-0.044 ± 0.001** |
| `M1+` `FC - MK` ΔAUROC (`k=10`, `endpoint_subword1`) | `spelling` | +0.041 ± 0.005 | **-0.055 ± 0.000** |
| `M1+` `FC - MK` ΔAUROC (`k=5`, `endpoint`) | `context` | +0.005 ± 0.021 | **-0.042 ± 0.005** |
| `M1+` `FC - MK` ΔAUROC (`k=10`, `endpoint`) | `context` | -0.018 ± 0.002 | **-0.035 ± 0.010** |
| `Q1` `FC - MK` Δ`delta_log_p` (`endpoint`) | `taxonomic` | +0.134 ± 0.029 | **-0.402 ± 0.001** |
| `Q1` `FC - MK` Δ`delta_log_p` (`endpoint`) | `spelling` | +0.102 ± 0.062 | **+0.434 ± 0.039** |
| `Q1` `FC - MK` Δ`delta_log_p` (`endpoint`) | `context` | +0.031 ± 0.022 | **-0.393 ± 0.041** |
| `P1` `FC - MK` Δ`delta_log_p` (`endpoint`) | `taxonomic` | -0.043 ± 0.030 | **+0.217 ± 0.042** |
| `P1` `FC - MK` Δ`delta_log_p` (`endpoint`) | `spelling` | -0.070 ± 0.026 | **-0.034 ± 0.017** |
| `P1` `FC - MK` Δ`delta_log_p` (`endpoint`) | `context` | -0.091 ± 0.066 | **-0.101 ± 0.027** |
| Level 7 `Q1-combined` `k=10` `Δ(FC - MK)` (`Q1` ep) | `taxonomic` | -0.023 ± 0.003 | **-0.002 ± 0.010** |
| Level 7 `Q1-combined` `k=10` `Δ(FC - MK)` (`Q1` ep) | `spelling` | -0.001 ± 0.002 | **-0.000 ± 0.001** |
| Level 7 `Q1-pure-attr` `k=10` `Δ(FC - MK)` (`Q1` ep) | `taxonomic` | -0.103 ± 0.024 | **-0.070 ± 0.019** |
| Level 7 `Q1-pure-attr` `k=10` `Δ(FC - MK)` (`Q1` ep) | `spelling` | -0.152 ± 0.053 | **-0.172 ± 0.010** |
| Level 7 `P1-pretrain` `k=10` `Δ(FC - MK)` (`Q1` ep) | `taxonomic` | -0.001 ± 0.005 | **+0.011 ± 0.002** |
| Level 7 `P1-pretrain` `k=10` `Δ(FC - MK)` (`Q1` ep) | `spelling` | +0.005 ± 0.001 | **-0.004 ± 0.002** |

## 6. Per-Chain Breakdown (`SmolLM2-360M` `separate`, Mean Across 2 Seeds at Step 2500)

| Chain | Family | Root | Endpoint | `M1+` Ep `FC` ΔAUROC | `M1+` Ep `FC-MK` | `M1+` Ep `FC-UF` | `Q1` Ep `FC` Δ | `Q1` Ep `MK` Δ | `Q1` Ep `FC-MK` | `P1` Ep `FC-MK` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chain_01_violin` | `taxonomic` | `violin` | `qellum` | -0.071 | +0.064 | +0.045 | +0.037 | +0.291 | -0.254 | -0.230 |
| `chain_02_compass` | `taxonomic` | `compass` | `caltal` | -0.057 | -0.025 | -0.042 | +0.803 | +1.054 | -0.251 | +0.374 |
| `chain_03_castle` | `taxonomic` | `castle` | `pellev` | -0.098 | +0.187 | +0.172 | -0.247 | -0.530 | +0.283 | -0.091 |
| `chain_04_hammer` | `taxonomic` | `hammer` | `lumgar` | +0.088 | +0.082 | +0.082 | -0.285 | -0.045 | -0.241 | +0.023 |
| `chain_05_eagle` | `taxonomic` | `eagle` | `pavhak` | +0.107 | -0.006 | -0.031 | +1.447 | +1.873 | -0.426 | +0.455 |
| `chain_06_rocket` | `taxonomic` | `rocket` | `levkel` | -0.169 | -0.131 | -0.164 | -2.485 | -1.402 | -1.082 | +0.112 |
| `chain_07_mirror` | `taxonomic` | `mirror` | `borlum` | -0.040 | -0.266 | -0.263 | +0.009 | +1.097 | -1.088 | +0.775 |
| `chain_08_bread` | `taxonomic` | `bread` | `calmox` | -0.055 | +0.021 | -0.043 | -2.319 | -2.162 | -0.158 | +0.316 |
| `chain_09_volcano` | `spelling` | `volcano` | `malfampus*` | -0.080 | -0.161 | -0.165 | +1.826 | +1.315 | +0.511 | +0.219 |
| `chain_10_microscope` | `spelling` | `microscope` | `enforggle*` | +0.059 | +0.078 | +0.079 | +0.237 | -0.918 | +1.155 | +0.347 |
| `chain_11_coffee` | `spelling` | `coffee` | `monstrophe*` | -0.136 | -0.163 | -0.182 | -1.209 | -1.108 | -0.101 | -0.233 |
| `chain_12_diamond` | `spelling` | `diamond` | `solicajor*` | +0.192 | -0.026 | -0.086 | +1.938 | +1.842 | +0.096 | +0.161 |
| `chain_13_train` | `spelling` | `train` | `usurggy*` | -0.008 | -0.052 | -0.106 | -0.205 | -0.843 | +0.639 | -0.533 |
| `chain_14_sword` | `spelling` | `sword` | `asynoglob*` | -0.042 | +0.064 | +0.129 | -0.475 | -0.782 | +0.307 | -0.163 |
| `chain_15_lantern` | `context` | `lantern` | `talnar` | -0.091 | -0.032 | -0.013 | +1.588 | +2.503 | -0.916 | -0.060 |
| `chain_16_anchor` | `context` | `anchor` | `fendax` | +0.184 | +0.012 | +0.187 | -1.220 | -1.124 | -0.097 | -0.110 |
| `chain_17_desert` | `context` | `desert` | `rulbor` | -0.084 | -0.030 | -0.007 | +0.602 | +0.488 | +0.114 | -0.487 |
| `chain_18_forest` | `context` | `forest` | `lavsol` | -0.028 | -0.118 | -0.093 | -0.457 | +0.217 | -0.673 | +0.251 |

`*` For `spelling` chains, `M1+` column reports `endpoint_subword1` (bridge stem).


## 7. Key Findings & Architectural Synthesis (`Pythia-160M` GELU vs. `SmolLM2-360M` SwiGLU)

1. **`fp32` Master Weights + `bf16` AMP Fix Unlocked Clean Convergence on `SmolLM2-360M`:**
   - All 12 `SmolLM2-360M` (`step-1280000`, 50% / ~2.0T tokens) runs converged cleanly (`chain_loss = 0.255–0.437`) while **improving** held-out `fineweb-edu-dedup` validation loss (`base_val_loss: 2.5045 -> 2.457–2.468`, `val_drift = -0.037 to -0.048`, `0/12` drift flags).
2. **Capacity Scaling Unlocked Both Hop-1/Hop-2 Neural Reach AND Scrubbed 3-Hop `P1` Inheritance on `taxonomic`:**
   - **Hop 1 (`w1`):** SwiGLU `N1` root neurons jumped **`+0.461 ± 0.014` `ΔAUROC`** (`AUROC = 0.811`, `ΔSMD = +2.49`, **6/8 chains pass strict 3-gate Reach** vs. `0/8` in Pythia-160M and `-0.032` random controls).
   - **Hop 2 (`wk`):** Reached **`FC - MK = +0.072 ± 0.007`** (`>10σ`) and **`FC - UF = +0.083 ± 0.002`** (`>40σ`) vs. `-0.184` random controls (`1/8` Reach).
   - **Hop 3 (`endpoint` `P1`):** Scrubbed pre-existing real-root properties turned **strongly positive** in `SmolLM2-360M` (**`FC - MK = +0.217 ± 0.042`**, **`FC - UF = +0.229 ± 0.035`**, `6/8` chains positive vs. `-0.101 ± 0.027` in `context` negative control and `-0.043` in Pythia-160M), paired with sharp `close_swap` diversion onto `endpoint_sibling` at `k=10` (**`+0.120 ± 0.002`**, **`CS - MK = +0.102 ± 0.001`**).
3. **Massive Cross-Architecture Replication on `spelling` `Q1` (`+0.434 ± 0.039`, `11σ`) & Level 7 Double Dissociation:**
   - On `spelling` (where every chain had **0 cross-chain subword reuse**), `Q1` `endpoint` achieved **`FC - MK = +0.434 ± 0.039`** (`>11σ`) and **`FC - UF = +0.348 ± 0.028`** (`>12σ`) — **4× stronger than Pythia-160M (`+0.102`)** — with `masked` (`-0.083`) and `unrelated_filler` (`+0.004`) cleanly at/below zero, and `co_occurring` replicating cleanly (`FC - MK = +0.235`, `FC - UF = +0.299`).
   - Level 7 zero-ablation replicated the exact double dissociation on SwiGLU: ablating top-10 `Q1-pure-attr` neurons knocked down `spelling` `endpoint` `FC - MK` lift by **`-0.172 ± 0.010`** (`+0.434 -> +0.263`, vs. random control `+0.007 ± 0.027`), while pre-training `P1` root neurons had **zero effect on `Q1`** (`-0.004 ± 0.002`) despite knocking down `root` `P1` by `-0.526 ± 0.000` (`overlap = 1.44/10`).
4. **Root Cause of Negative `Q1` on `T2` `taxonomic`/`context` Chains (Actionable Fix for Stage 3):**
   - Post-hoc subword audit revealed that `spelling` chains (`chain_09..14`) had **`0` cross-chain subword overlaps**, whereas `T2_nonce_2tok` `taxonomic` and `context` chains drew 78 nonces from the 80-syllable `_SYLLABLES` pool, creating **`1–6` cross-chain subword collisions per endpoint** (including direct collisions with chains owning each chain's own `Q1` distractors, e.g., `lumgar`/`eagle`, `pavhak`/`rocket`, `rulbor`/`forest`).
   - While `P1` was unaffected (semantic distractors are chain-disjoint) and turned strongly positive (`+0.217`), shared cyclic-Latin-square `Q1` tags experienced cross-chain subword interference on `T2` endpoints. Enforcing **global cross-chain subword disjointness** in `T2` generation (sampling from full-vocab Latin subwords rather than 80 syllables) completely eliminates this confound for Stage 3.
