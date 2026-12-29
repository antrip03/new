# Stage 4 Final ICML 2027 Upgrade Sprint Report

Programmatically generated from persisted JSON artifacts across Stage 4A (Unified Zero-Collision 4-Condition Tables + Pythia V3.1 Level 7 `FC->MK`), Stage 4B (RQ3 Upstream Bottleneck Split: `gate_embed_only` vs. `gate_attn_only`), and Stage 4C (`SmolLM2-1.7B` `step-2500000` Scaling Replication + Level 7 Modules 7A & 7C).

---

## 1. Stage 4A — Unified Zero-Collision 4-Condition Tables (`separate`, 2-Seed Mean)

Both corpora are 100% Latin-only, derivational-suffix-free, shared-predicate `Q1`-balanced, and have **0 cross-chain subword collisions** across all 18 chains (`taxonomic n=8`, `spelling n=6`, `context n=4`).

### 1.1 `EleutherAI/pythia-160m` (`step64000`, GELU, V3.1, 5% mix, 2,000 steps, seeds `42, 137`)

| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` | `Q1_ep` | `Q1_sib` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `full_chain` | `+0.139` | `+0.051` | `+0.122` | `+0.026` | `+0.138` | `-0.135` | `-0.164` |
| `taxonomic` (`8`) | `masked` | `+0.151` | `+0.015` | `+0.021` | `+0.024` | `+0.078` | `-0.071` | `-0.121` |
| `taxonomic` (`8`) | `close_swap` | `+0.143` | `+0.031` | `+0.021` | `-0.010` | `+0.035` | `-0.092` | `-0.250` |
| `taxonomic` (`8`) | `unrelated_filler` | `+0.132` | `+0.010` | `+0.048` | `+0.019` | `+0.083` | `-0.004` | `-0.184` |
| `spelling` (`6`) | `full_chain` | `-0.006` | `-0.092` | `-0.038` | `-0.036` | `+0.263` | `+0.629` | `+0.217` |
| `spelling` (`6`) | `masked` | `-0.030` | `-0.094` | `-0.014` | `-0.013` | `+0.238` | `+0.621` | `+0.351` |
| `spelling` (`6`) | `close_swap` | `-0.006` | `-0.047` | `-0.035` | `-0.035` | `+0.240` | `+0.610` | `+0.336` |
| `spelling` (`6`) | `unrelated_filler` | `-0.113` | `-0.090` | `-0.063` | `-0.060` | `+0.332` | `+0.509` | `+0.293` |
| `context` (`4`) | `full_chain` | `-0.024` | `-0.150` | `-0.068` | `-0.111` | `+0.320` | `-0.146` | `-0.407` |
| `context` (`4`) | `masked` | `+0.167` | `-0.120` | `+0.036` | `-0.120` | `+0.350` | `-0.174` | `-0.426` |
| `context` (`4`) | `close_swap` | `+0.084` | `-0.077` | `+0.023` | `-0.173` | `+0.423` | `-0.074` | `-0.361` |
| `context` (`4`) | `unrelated_filler` | `+0.130` | `-0.062` | `-0.017` | `-0.123` | `+0.294` | `-0.063` | `-0.488` |

**Key Paired Contrasts (10,000-resample bootstrap 95% CI, exact Wilcoxon `p`):**
- `FC - MK` | `taxonomic` | `m1_ep_dAUROC`: `+0.1004` * `[+0.0314, +0.1784]` (`d_z=+0.87`, `p=0.0391`)
- `FC - MK` | `taxonomic` | `P1_endpoint`: `+0.0603` `[-0.2426, +0.4532]` (`d_z=+0.11`, `p=0.8438`)
- `FC - MK` | `taxonomic` | `Q1_endpoint`: `-0.0639` `[-0.3356, +0.2088]` (`d_z=-0.15`, `p=0.7422`)
- `FC - MK` | `spelling` | `m1_ep_dAUROC`: `-0.0248` `[-0.0791, +0.0282]` (`d_z=-0.34`, `p=0.4375`)
- `FC - MK` | `spelling` | `P1_endpoint`: `+0.0251` `[-0.0928, +0.1749]` (`d_z=+0.14`, `p=0.8438`)
- `FC - MK` | `spelling` | `Q1_endpoint`: `+0.0084` `[-0.1600, +0.1647]` (`d_z=+0.04`, `p=0.8438`)
- `FC - UF` | `taxonomic` | `m1_ep_dAUROC`: `+0.0743` `[-0.0139, +0.1983]` (`d_z=+0.43`, `p=0.1953`)
- `FC - UF` | `taxonomic` | `P1_endpoint`: `+0.0551` `[-0.2694, +0.4825]` (`d_z=+0.09`, `p=0.7422`)
- `FC - UF` | `taxonomic` | `Q1_endpoint`: `-0.1311` `[-0.4061, +0.1186]` (`d_z=-0.32`, `p=0.6406`)
- `FC - UF` | `spelling` | `m1_ep_dAUROC`: `+0.0243` `[-0.0096, +0.0584]` (`d_z=+0.52`, `p=0.4375`)
- `FC - UF` | `spelling` | `P1_endpoint`: `-0.0686` `[-0.2025, +0.0611]` (`d_z=-0.37`, `p=0.5625`)
- `FC - UF` | `spelling` | `Q1_endpoint`: `+0.1208` `[-0.4455, +0.6808]` (`d_z=+0.15`, `p=0.6875`)
- `CS - MK` | `taxonomic` | `m1_ep_dAUROC`: `-0.0005` `[-0.0472, +0.0450]` (`d_z=-0.01`, `p=0.9453`)
- `CS - MK` | `taxonomic` | `P1_endpoint`: `-0.0428` `[-0.2323, +0.1456]` (`d_z=-0.15`, `p=0.7422`)
- `CS - MK` | `taxonomic` | `Q1_endpoint`: `-0.0205` `[-0.2061, +0.1906]` (`d_z=-0.07`, `p=0.8438`)
- `CS - MK` | `spelling` | `m1_ep_dAUROC`: `-0.0218` `[-0.0764, +0.0259]` (`d_z=-0.31`, `p=0.6875`)
- `CS - MK` | `spelling` | `P1_endpoint`: `+0.0018` `[-0.3704, +0.3678]` (`d_z=+0.00`, `p=1.0000`)
- `CS - MK` | `spelling` | `Q1_endpoint`: `-0.0112` `[-0.3306, +0.2968]` (`d_z=-0.03`, `p=1.0000`)

### 1.2 `HuggingFaceTB/SmolLM2-360M` (`step-1280000`, SwiGLU, V4.1, 6% mix, 2,500 steps, seeds `42, 137`)

| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` | `Q1_ep` | `Q1_sib` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `full_chain` | `+0.415` | `-0.010` | `-0.001` | `+0.057` | `+0.163` | `+0.144` | `-0.302` |
| `taxonomic` (`8`) | `masked` | `+0.381` | `-0.006` | `-0.051` | `+0.038` | `+0.071` | `+0.077` | `-0.119` |
| `taxonomic` (`8`) | `close_swap` | `+0.411` | `+0.007` | `-0.016` | `+0.026` | `+0.163` | `+0.217` | `-0.192` |
| `taxonomic` (`8`) | `unrelated_filler` | `+0.397` | `-0.007` | `-0.033` | `+0.042` | `+0.093` | `-0.110` | `-0.275` |
| `spelling` (`6`) | `full_chain` | `-0.051` | `+0.016` | `-0.045` | `-0.046` | `+0.519` | `+0.075` | `-0.435` |
| `spelling` (`6`) | `masked` | `-0.103` | `-0.027` | `-0.051` | `-0.024` | `+0.706` | `-0.132` | `-0.726` |
| `spelling` (`6`) | `close_swap` | `-0.122` | `-0.044` | `-0.035` | `-0.038` | `+0.458` | `+0.013` | `-0.535` |
| `spelling` (`6`) | `unrelated_filler` | `-0.095` | `-0.015` | `-0.070` | `-0.046` | `+0.655` | `+0.005` | `-0.602` |
| `context` (`4`) | `full_chain` | `-0.004` | `-0.013` | `+0.069` | `+0.053` | `+0.520` | `+0.178` | `+0.070` |
| `context` (`4`) | `masked` | `-0.011` | `-0.020` | `+0.044` | `+0.071` | `+0.599` | `+0.494` | `+0.438` |
| `context` (`4`) | `close_swap` | `+0.019` | `-0.001` | `+0.015` | `+0.109` | `+0.592` | `-0.020` | `+0.111` |
| `context` (`4`) | `unrelated_filler` | `-0.025` | `-0.015` | `+0.015` | `+0.029` | `+0.520` | `+0.314` | `+0.225` |

**Key Paired Contrasts (10,000-resample bootstrap 95% CI, exact Wilcoxon `p`):**
- `FC - MK` | `taxonomic` | `m1_ep_dAUROC`: `+0.0506` * `[+0.0149, +0.0919]` (`d_z=+0.82`, `p=0.0312`)
- `FC - MK` | `taxonomic` | `P1_endpoint`: `+0.0916` `[-0.1151, +0.2868]` (`d_z=+0.30`, `p=0.3828`)
- `FC - MK` | `taxonomic` | `Q1_endpoint`: `+0.0678` `[-0.2063, +0.3828]` (`d_z=+0.14`, `p=1.0000`)
- `FC - MK` | `spelling` | `m1_ep_dAUROC`: `+0.0055` `[-0.0823, +0.0787]` (`d_z=+0.05`, `p=0.8438`)
- `FC - MK` | `spelling` | `P1_endpoint`: `-0.1867` * `[-0.4185, -0.0052]` (`d_z=-0.65`, `p=0.2188`)
- `FC - MK` | `spelling` | `Q1_endpoint`: `+0.2071` `[-0.2847, +0.5888]` (`d_z=+0.35`, `p=0.3125`)
- `FC - UF` | `taxonomic` | `m1_ep_dAUROC`: `+0.0326` `[-0.0053, +0.0752]` (`d_z=+0.51`, `p=0.3125`)
- `FC - UF` | `taxonomic` | `P1_endpoint`: `+0.0701` `[-0.1097, +0.2616]` (`d_z=+0.24`, `p=0.6406`)
- `FC - UF` | `taxonomic` | `Q1_endpoint`: `+0.2541` `[-0.1553, +0.6916]` (`d_z=+0.39`, `p=0.4609`)
- `FC - UF` | `spelling` | `m1_ep_dAUROC`: `+0.0245` `[-0.0251, +0.0661]` (`d_z=+0.39`, `p=0.4375`)
- `FC - UF` | `spelling` | `P1_endpoint`: `-0.1355` * `[-0.2460, -0.0199]` (`d_z=-0.86`, `p=0.1562`)
- `FC - UF` | `spelling` | `Q1_endpoint`: `+0.0702` `[-0.5303, +0.6422]` (`d_z=+0.09`, `p=1.0000`)
- `CS - MK` | `taxonomic` | `m1_ep_dAUROC`: `+0.0355` `[-0.0015, +0.0773]` (`d_z=+0.59`, `p=0.2969`)
- `CS - MK` | `taxonomic` | `P1_endpoint`: `+0.0924` `[-0.0776, +0.2999]` (`d_z=+0.31`, `p=0.6406`)
- `CS - MK` | `taxonomic` | `Q1_endpoint`: `+0.1404` `[-0.1315, +0.3900]` (`d_z=+0.35`, `p=0.3125`)
- `CS - MK` | `spelling` | `m1_ep_dAUROC`: `+0.0152` `[-0.0696, +0.1000]` (`d_z=+0.13`, `p=0.8438`)
- `CS - MK` | `spelling` | `P1_endpoint`: `-0.2481` `[-0.5366, +0.0173]` (`d_z=-0.65`, `p=0.1562`)
- `CS - MK` | `spelling` | `Q1_endpoint`: `+0.1450` `[-0.6882, +0.8874]` (`d_z=+0.14`, `p=0.5625`)

### 1.3 `Pythia-160M` V3.1 Level 7 (`full_chain -> masked`, Modules 7A & 7B, `k=10`, 2-Seed Mean)

| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) | 7B Steer `α=1` `Q1` Net | 7B Steer `α=1` `P1` Net |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `-0.0269` | `-0.0626` | `+0.0020` | `+0.0085` | **`+0.0979`** | **`-0.0013`** |
| `taxonomic` | `p1_pretrain` | `+0.0110` | `+0.0037` | `-0.0148` | `-0.0245` | **`+0.2227`** | **`+0.8570`** |
| `spelling` | `q1_pure_attr` | `+0.0224` | `-0.0301` | `-0.0043` | `+0.0285` | **`+0.1931`** | **`+0.0376`** |
| `spelling` | `p1_pretrain` | `+0.0110` | `+0.0129` | `-0.0108` | `-0.0069` | **`-0.0963`** | **`+0.9367`** |
| `all` | `q1_pure_attr` | `-0.0249` | `-0.0450` | `-0.0061` | `+0.0083` | **`+0.1080`** | **`+0.0130`** |
| `all` | `p1_pretrain` | `+0.0049` | `+0.0031` | `-0.0104` | `-0.0168` | **`+0.1455`** | **`+0.8510`** |

---

## 2. Stage 4B — RQ3 Upstream Bottleneck Split (`gate_embed_only` vs. `gate_attn_only`)

### 2.1 `Pythia-160M` V3.1 (2-seed mean: `42, 137`; `taxonomic`=`T1` 1-tok, `spelling`=`T2` 2-tok)

| Family (`n`) | Mode | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `P1_ep` | `Q1_ep` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `unblocked` | `+0.139` | `+0.051` | `+0.122` | `+0.138` | `-0.135` |
| `taxonomic` (`8`) | `gate_ctrl_neurons` | `+0.127` | `+0.049` | `+0.120` | `+0.115` | `-0.070` |
| `taxonomic` (`8`) | `gate_root_neurons` | `+0.121` | `+0.048` | `+0.118` | `+0.105` | `-0.088` |
| `taxonomic` (`8`) | `gate_embed_only` | `+0.122` | `+0.036` | `+0.079` | `+0.058` | `-0.170` |
| `taxonomic` (`8`) | `gate_attn_only` | `+0.138` | `+0.046` | `+0.114` | `+0.168` | `-0.037` |
| `taxonomic` (`8`) | `gate_upstream` | `+0.137` | `-0.012` | `+0.056` | `+0.094` | `-0.040` |
| `spelling` (`6`) | `unblocked` | `-0.006` | `-0.092` | `-0.038` | `+0.263` | `+0.629` |
| `spelling` (`6`) | `gate_ctrl_neurons` | `-0.033` | `-0.087` | `-0.009` | `+0.272` | `+0.690` |
| `spelling` (`6`) | `gate_root_neurons` | `-0.011` | `-0.065` | `-0.002` | `+0.124` | `+0.765` |
| `spelling` (`6`) | `gate_embed_only` | `+0.036` | `-0.052` | `+0.006` | `+0.223` | `+0.552` |
| `spelling` (`6`) | `gate_attn_only` | `+0.001` | `-0.033` | `-0.027` | `+0.085` | `+0.420` |
| `spelling` (`6`) | `gate_upstream` | `+0.041` | `-0.045` | `+0.003` | `+0.116` | `+0.324` |
| `context` (`4`) | `unblocked` | `-0.024` | `-0.150` | `-0.068` | `+0.320` | `-0.146` |
| `context` (`4`) | `gate_ctrl_neurons` | `+0.064` | `-0.136` | `-0.122` | `+0.306` | `-0.085` |
| `context` (`4`) | `gate_root_neurons` | `+0.071` | `-0.157` | `-0.020` | `+0.212` | `-0.223` |
| `context` (`4`) | `gate_embed_only` | `+0.075` | `-0.124` | `-0.032` | `+0.341` | `-0.023` |
| `context` (`4`) | `gate_attn_only` | `+0.116` | `-0.116` | `-0.034` | `+0.475` | `+0.072` |
| `context` (`4`) | `gate_upstream` | `+0.092` | `-0.105` | `+0.057` | `+0.554` | `+0.183` |

**Key Paired Contrasts (`gate_embed_only` vs `gate_attn_only` vs `unblocked`):**
- `gate_embed_only - unblocked` | `taxonomic` | `m1_ep_dAUROC`: `-0.0433` * `[-0.0761, -0.0109]` (`d_z=-0.88`, `p=0.0781`)
- `gate_embed_only - unblocked` | `taxonomic` | `P1_endpoint`: `-0.0805` `[-0.2847, +0.0881]` (`d_z=-0.27`, `p=0.6406`)
- `gate_embed_only - unblocked` | `taxonomic` | `Q1_endpoint`: `-0.0351` `[-0.3292, +0.2932]` (`d_z=-0.07`, `p=0.7422`)
- `gate_embed_only - unblocked` | `spelling` | `m1_ep_dAUROC`: `+0.0445` * `[+0.0167, +0.0730]` (`d_z=+1.14`, `p=0.0938`)
- `gate_embed_only - unblocked` | `spelling` | `P1_endpoint`: `-0.0403` `[-0.2002, +0.1210]` (`d_z=-0.18`, `p=0.6875`)
- `gate_embed_only - unblocked` | `spelling` | `Q1_endpoint`: `-0.0773` `[-0.2371, +0.0468]` (`d_z=-0.39`, `p=0.8438`)
- `gate_attn_only - unblocked` | `taxonomic` | `m1_ep_dAUROC`: `-0.0080` `[-0.0417, +0.0234]` (`d_z=-0.16`, `p=0.9375`)
- `gate_attn_only - unblocked` | `taxonomic` | `P1_endpoint`: `+0.0301` `[-0.2071, +0.2626]` (`d_z=+0.08`, `p=0.8438`)
- `gate_attn_only - unblocked` | `taxonomic` | `Q1_endpoint`: `+0.0985` `[-0.2273, +0.4601]` (`d_z=+0.18`, `p=0.8438`)
- `gate_attn_only - unblocked` | `spelling` | `m1_ep_dAUROC`: `+0.0118` `[-0.0293, +0.0616]` (`d_z=+0.18`, `p=1.0000`)
- `gate_attn_only - unblocked` | `spelling` | `P1_endpoint`: `-0.1785` `[-0.3980, +0.0526]` (`d_z=-0.57`, `p=0.2188`)
- `gate_attn_only - unblocked` | `spelling` | `Q1_endpoint`: `-0.2090` `[-0.7830, +0.3651]` (`d_z=-0.26`, `p=0.5625`)
- `gate_embed_only - gate_attn_only` | `taxonomic` | `m1_ep_dAUROC`: `-0.0353` `[-0.0744, +0.0117]` (`d_z=-0.53`, `p=0.2188`)
- `gate_embed_only - gate_attn_only` | `taxonomic` | `P1_endpoint`: `-0.1105` `[-0.3561, +0.1327]` (`d_z=-0.29`, `p=0.5469`)
- `gate_embed_only - gate_attn_only` | `taxonomic` | `Q1_endpoint`: `-0.1336` `[-0.6822, +0.3386]` (`d_z=-0.17`, `p=0.7422`)
- `gate_embed_only - gate_attn_only` | `spelling` | `m1_ep_dAUROC`: `+0.0327` `[-0.0198, +0.0857]` (`d_z=+0.43`, `p=0.3125`)
- `gate_embed_only - gate_attn_only` | `spelling` | `P1_endpoint`: `+0.1382` `[-0.1572, +0.4186]` (`d_z=+0.35`, `p=0.3125`)
- `gate_embed_only - gate_attn_only` | `spelling` | `Q1_endpoint`: `+0.1317` `[-0.4123, +0.6504]` (`d_z=+0.18`, `p=0.6875`)

### 2.2 `SmolLM2-360M` V4.1 (seed `42`; `taxonomic` & `spelling`=`T2` 2-tok)

| Family (`n`) | Mode | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `P1_ep` | `Q1_ep` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `unblocked` | `+0.418` | `-0.014` | `-0.004` | `+0.148` | `+0.136` |
| `taxonomic` (`8`) | `gate_ctrl_neurons` | `+0.418` | `-0.014` | `-0.003` | `+0.146` | `+0.137` |
| `taxonomic` (`8`) | `gate_root_neurons` | `+0.407` | `-0.013` | `-0.005` | `+0.141` | `+0.145` |
| `taxonomic` (`8`) | `gate_embed_only` | `+0.428` | `-0.023` | `+0.000` | `+0.178` | `+0.229` |
| `taxonomic` (`8`) | `gate_attn_only` | `+0.441` | `+0.008` | `+0.030` | `+0.111` | `-0.133` |
| `taxonomic` (`8`) | `gate_upstream` | `+0.445` | `-0.011` | `+0.035` | `+0.159` | `-0.043` |
| `spelling` (`6`) | `unblocked` | `-0.054` | `+0.016` | `-0.046` | `+0.523` | `+0.081` |
| `spelling` (`6`) | `gate_ctrl_neurons` | `-0.055` | `+0.017` | `-0.048` | `+0.523` | `+0.082` |
| `spelling` (`6`) | `gate_root_neurons` | `-0.060` | `+0.013` | `-0.044` | `+0.514` | `+0.080` |
| `spelling` (`6`) | `gate_embed_only` | `-0.066` | `+0.013` | `-0.049` | `+0.586` | `+0.149` |
| `spelling` (`6`) | `gate_attn_only` | `-0.056` | `+0.008` | `-0.040` | `+0.480` | `-0.038` |
| `spelling` (`6`) | `gate_upstream` | `-0.068` | `+0.004` | `-0.049` | `+0.541` | `-0.011` |
| `context` (`4`) | `unblocked` | `-0.008` | `-0.010` | `+0.067` | `+0.527` | `+0.185` |
| `context` (`4`) | `gate_ctrl_neurons` | `-0.008` | `-0.009` | `+0.068` | `+0.528` | `+0.177` |
| `context` (`4`) | `gate_root_neurons` | `-0.013` | `-0.018` | `+0.060` | `+0.525` | `+0.170` |
| `context` (`4`) | `gate_embed_only` | `-0.015` | `+0.009` | `+0.075` | `+0.482` | `+0.207` |
| `context` (`4`) | `gate_attn_only` | `-0.010` | `-0.009` | `+0.070` | `+0.530` | `+0.270` |
| `context` (`4`) | `gate_upstream` | `-0.015` | `+0.007` | `+0.076` | `+0.516` | `+0.205` |

**Key Paired Contrasts (`gate_embed_only` vs `gate_attn_only` vs `unblocked`):**
- `gate_embed_only - unblocked` | `taxonomic` | `m1_ep_dAUROC`: `+0.0049` `[-0.0021, +0.0119]` (`d_z=+0.45`, `p=0.3125`)
- `gate_embed_only - unblocked` | `taxonomic` | `P1_endpoint`: `+0.0300` `[-0.0293, +0.0798]` (`d_z=+0.36`, `p=0.4609`)
- `gate_embed_only - unblocked` | `taxonomic` | `Q1_endpoint`: `+0.0932` `[-0.1595, +0.3615]` (`d_z=+0.23`, `p=0.7422`)
- `gate_embed_only - unblocked` | `spelling` | `m1_ep_dAUROC`: `-0.0029` `[-0.0129, +0.0067]` (`d_z=-0.21`, `p=0.8438`)
- `gate_embed_only - unblocked` | `spelling` | `P1_endpoint`: `+0.0635` * `[+0.0008, +0.1286]` (`d_z=+0.73`, `p=0.2188`)
- `gate_embed_only - unblocked` | `spelling` | `Q1_endpoint`: `+0.0680` `[-0.1710, +0.2651]` (`d_z=+0.22`, `p=0.5625`)
- `gate_attn_only - unblocked` | `taxonomic` | `m1_ep_dAUROC`: `+0.0350` * `[+0.0089, +0.0638]` (`d_z=+0.80`, `p=0.0625`)
- `gate_attn_only - unblocked` | `taxonomic` | `P1_endpoint`: `-0.0368` `[-0.0936, +0.0326]` (`d_z=-0.38`, `p=0.2500`)
- `gate_attn_only - unblocked` | `taxonomic` | `Q1_endpoint`: `-0.2683` `[-0.5603, +0.0490]` (`d_z=-0.56`, `p=0.1953`)
- `gate_attn_only - unblocked` | `spelling` | `m1_ep_dAUROC`: `+0.0055` `[-0.0187, +0.0273]` (`d_z=+0.18`, `p=0.8438`)
- `gate_attn_only - unblocked` | `spelling` | `P1_endpoint`: `-0.0434` `[-0.1576, +0.1337]` (`d_z=-0.20`, `p=0.4375`)
- `gate_attn_only - unblocked` | `spelling` | `Q1_endpoint`: `-0.1199` `[-0.3638, +0.2076]` (`d_z=-0.30`, `p=0.4375`)
- `gate_embed_only - gate_attn_only` | `taxonomic` | `m1_ep_dAUROC`: `-0.0301` * `[-0.0553, -0.0075]` (`d_z=-0.80`, `p=0.0938`)
- `gate_embed_only - gate_attn_only` | `taxonomic` | `P1_endpoint`: `+0.0668` `[-0.0487, +0.1654]` (`d_z=+0.40`, `p=0.3125`)
- `gate_embed_only - gate_attn_only` | `taxonomic` | `Q1_endpoint`: `+0.3615` `[-0.1696, +0.8594]` (`d_z=+0.45`, `p=0.3125`)
- `gate_embed_only - gate_attn_only` | `spelling` | `m1_ep_dAUROC`: `-0.0085` `[-0.0305, +0.0195]` (`d_z=-0.24`, `p=0.5625`)
- `gate_embed_only - gate_attn_only` | `spelling` | `P1_endpoint`: `+0.1068` `[-0.1113, +0.2704]` (`d_z=+0.40`, `p=0.4375`)
- `gate_embed_only - gate_attn_only` | `spelling` | `Q1_endpoint`: `+0.1879` `[-0.3410, +0.5117]` (`d_z=+0.29`, `p=0.4375`)

---

## 3. Stage 4C — `160M -> 360M -> 1.7B` 3-Point Scaling Replication

### 3.1 `SmolLM2-1.7B` (`step-2500000`, V4.1 Disjoint, Seed 42, 2,000 steps, `lr=2e-5`, 6% mix)

| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` | `Q1_ep` | `Q1_sib` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` (`8`) | `full_chain` | `+0.318` | `-0.046` | `-0.012` | `+0.016` | `+0.205` | `+0.238` | `-0.476` |
| `taxonomic` (`8`) | `masked` | `+0.256` | `+0.027` | `-0.037` | `+0.012` | `+0.151` | `+0.005` | `-0.453` |
| `taxonomic` (`8`) | `close_swap` | `+0.294` | `+0.024` | `+0.007` | `+0.122` | `+0.059` | `+0.039` | `-0.346` |
| `taxonomic` (`8`) | `unrelated_filler` | `+0.184` | `+0.015` | `-0.056` | `-0.013` | `+0.013` | `+0.168` | `-0.366` |
| `spelling` (`6`) | `full_chain` | `-0.051` | `-0.089` | `+0.006` | `-0.041` | `+0.334` | `+0.195` | `+0.089` |
| `spelling` (`6`) | `masked` | `+0.004` | `-0.130` | `-0.006` | `-0.042` | `+0.243` | `-0.065` | `+0.042` |
| `spelling` (`6`) | `close_swap` | `-0.103` | `-0.129` | `-0.009` | `-0.067` | `+0.318` | `+0.139` | `-0.137` |
| `spelling` (`6`) | `unrelated_filler` | `-0.054` | `-0.143` | `-0.020` | `-0.081` | `+0.374` | `+0.055` | `-0.035` |
| `context` (`4`) | `full_chain` | `+0.081` | `-0.043` | `+0.066` | `-0.064` | `-0.108` | `+0.649` | `-0.833` |
| `context` (`4`) | `masked` | `+0.103` | `-0.009` | `+0.047` | `-0.051` | `-0.003` | `+0.657` | `-0.612` |
| `context` (`4`) | `close_swap` | `+0.075` | `-0.000` | `+0.033` | `-0.002` | `-0.221` | `+0.785` | `-0.825` |
| `context` (`4`) | `unrelated_filler` | `+0.099` | `-0.017` | `+0.080` | `-0.057` | `-0.023` | `+0.538` | `-0.640` |

**Key Paired Contrasts for `SmolLM2-1.7B` (10,000-resample bootstrap 95% CI, exact Wilcoxon `p`):**
- `FC - MK` | `taxonomic` | `m1_ep_dAUROC`: `+0.0251` `[-0.0754, +0.1208]` (`d_z=+0.16`, `p=0.6406`)
- `FC - MK` | `taxonomic` | `P1_endpoint`: `+0.0540` `[-0.2773, +0.3999]` (`d_z=+0.10`, `p=1.0000`)
- `FC - MK` | `taxonomic` | `Q1_endpoint`: `+0.2332` `[-0.1202, +0.6127]` (`d_z=+0.41`, `p=0.3828`)
- `FC - MK` | `spelling` | `m1_ep_dAUROC`: `+0.0127` `[-0.0074, +0.0440]` (`d_z=+0.34`, `p=0.5625`)
- `FC - MK` | `spelling` | `P1_endpoint`: `+0.0909` `[-0.1185, +0.3919]` (`d_z=+0.25`, `p=1.0000`)
- `FC - MK` | `spelling` | `Q1_endpoint`: `+0.2600` `[-0.1500, +0.6043]` (`d_z=+0.49`, `p=0.3125`)
- `FC - MK` | `context` | `Q1_endpoint`: `-0.0082` `[-0.3944, +0.1914]` (`d_z=-0.02`, `p=0.8750`)
- `FC - UF` | `taxonomic` | `m1_ep_dAUROC`: `+0.0443` `[-0.0669, +0.1651]` (`d_z=+0.25`, `p=0.6406`)
- `FC - UF` | `taxonomic` | `P1_endpoint`: `+0.1925` `[-0.1955, +0.5783]` (`d_z=+0.32`, `p=0.3125`)
- `FC - UF` | `taxonomic` | `Q1_endpoint`: `+0.0700` `[-0.2685, +0.4228]` (`d_z=+0.13`, `p=0.8438`)
- `FC - UF` | `spelling` | `m1_ep_dAUROC`: `+0.0261` `[-0.0055, +0.0700]` (`d_z=+0.48`, `p=0.5625`)
- `FC - UF` | `spelling` | `P1_endpoint`: `-0.0398` `[-0.2944, +0.2499]` (`d_z=-0.11`, `p=0.8438`)
- `FC - UF` | `spelling` | `Q1_endpoint`: `+0.1398` `[-0.9434, +0.8210]` (`d_z=+0.11`, `p=0.4375`)
- `FC - UF` | `context` | `Q1_endpoint`: `+0.1107` `[-0.4487, +0.5940]` (`d_z=+0.17`, `p=0.8750`)
- `CS - MK` | `taxonomic` | `m1_ep_dAUROC`: `+0.0442` `[-0.0420, +0.1620]` (`d_z=+0.27`, `p=0.9453`)
- `CS - MK` | `taxonomic` | `m1_sib_dAUROC`: `+0.1095` * `[+0.0249, +0.2609]` (`d_z=+0.52`, `p=0.0078`)
- `CS - MK` | `taxonomic` | `P1_endpoint`: `-0.0921` `[-0.2480, +0.0609]` (`d_z=-0.39`, `p=0.4609`)
- `CS - MK` | `taxonomic` | `Q1_endpoint`: `+0.0341` `[-0.3678, +0.4256]` (`d_z=+0.05`, `p=0.9453`)
- `CS - MK` | `spelling` | `m1_ep_dAUROC`: `-0.0026` `[-0.0417, +0.0493]` (`d_z=-0.04`, `p=0.6875`)
- `CS - MK` | `spelling` | `m1_sib_dAUROC`: `-0.0244` `[-0.0589, +0.0087]` (`d_z=-0.53`, `p=0.3125`)
- `CS - MK` | `spelling` | `P1_endpoint`: `+0.0750` `[-0.1470, +0.2848]` (`d_z=+0.25`, `p=0.5625`)
- `CS - MK` | `spelling` | `Q1_endpoint`: `+0.2046` `[-0.0258, +0.4355]` (`d_z=+0.62`, `p=0.3125`)
- `CS - MK` | `context` | `Q1_endpoint`: `+0.1278` `[-0.2080, +0.4410]` (`d_z=+0.31`, `p=0.6250`)
- `FC - CS` | `taxonomic` | `m1_ep_dAUROC`: `-0.0192` `[-0.1195, +0.0681]` (`d_z=-0.13`, `p=0.9453`)
- `FC - CS` | `taxonomic` | `P1_endpoint`: `+0.1461` `[-0.1271, +0.4217]` (`d_z=+0.34`, `p=0.4609`)
- `FC - CS` | `taxonomic` | `Q1_endpoint`: `+0.1991` `[-0.1752, +0.5847]` (`d_z=+0.33`, `p=0.4609`)
- `FC - CS` | `spelling` | `m1_ep_dAUROC`: `+0.0153` `[-0.0091, +0.0423]` (`d_z=+0.43`, `p=0.4375`)
- `FC - CS` | `spelling` | `P1_endpoint`: `+0.0158` `[-0.1986, +0.2302]` (`d_z=+0.05`, `p=0.8438`)
- `FC - CS` | `spelling` | `Q1_endpoint`: `+0.0554` `[-0.2696, +0.3722]` (`d_z=+0.13`, `p=0.8438`)
- `FC - CS` | `context` | `Q1_endpoint`: `-0.1359` `[-0.5263, +0.3755]` (`d_z=-0.26`, `p=0.6250`)

### 3.2 Side-by-Side `160M -> 360M -> 1.7B` Causal Contrasts (`FC - MK`, `FC - UF`, & `CS - MK`)

| Scale / Model | Corpus | `taxonomic` `Q1 FC-MK` | `taxonomic` `Q1 FC-UF` | `taxonomic` `P1 FC-MK` | `taxonomic` `ep ΔAUROC FC-MK` | `taxonomic` `CS-MK ep_sib` | `spelling` `Q1 FC-MK` | `spelling` `Q1 FC-UF` | `spelling` `P1 FC-MK` | `context` `Q1 FC-MK` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pythia-160M` (GELU, 2-seed) | `V3.1 Disjoint` | `-0.064` | `-0.131` | `+0.060` | `+0.100` | `-0.034` | `+0.008` | `+0.121` | `+0.025` | `+0.027` |
| `SmolLM2-360M` (SwiGLU, 2-seed) | `V4.1 Disjoint` | `+0.068` | `+0.254` | `+0.092` | `+0.051` | `-0.012` | `+0.207` | `+0.070` | `-0.187` | `-0.316` |
| `SmolLM2-1.7B` (SwiGLU, s42) | `V4.1 Disjoint` | `+0.233` | `+0.070` | `+0.054` | `+0.025` | `+0.109` | `+0.260` | `+0.140` | `+0.091` | `-0.008` |

### 3.3 `SmolLM2-1.7B` Level 7 Module 7A (Zero vs. Mean Ablation on `FC - MK`, `k=10`) & Module 7C (5-Way `S1` Swaps, `k=5`)

| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `taxonomic` | `q1_pure_attr` | `-0.2643` | `-0.2959` | `+0.0182` | `-0.0011` |
| `taxonomic` | `p1_pretrain` | `-0.0033` | `-0.0145` | `-0.0019` | `+0.0009` |
| `spelling` | `q1_pure_attr` | `-0.2171` | `-0.1870` | `+0.0820` | `+0.0163` |
| `spelling` | `p1_pretrain` | `+0.0038` | `-0.0060` | `+0.0018` | `+0.0053` |
| `context` | `q1_pure_attr` | `-0.2165` | `-0.2278` | `-0.0193` | `-0.0209` |
| `context` | `p1_pretrain` | `-0.0105` | `+0.0133` | `-0.0017` | `+0.0052` |
| `all` | `q1_pure_attr` | `-0.2379` | `-0.2445` | `+0.0311` | `+0.0003` |
| `all` | `p1_pretrain` | `-0.0026` | `-0.0055` | `-0.0006` | `+0.0033` |

| Family | Hop | Base AUROC | `Δembed_only` | `Δmlp_only` | `Δupstream_only` | `Δfull_trained` | `Δmlp - Δupstream` | Synergy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `taxonomic` | `w1` | `0.570` | `-0.002` | `+0.327` | `+0.053` | `+0.318` | **`+0.273`** | `-0.063` |
| `taxonomic` | `wk` | `0.524` | `+0.007` | `-0.054` | `+0.009` | `-0.046` | **`-0.064`** | `-0.001` |
| `taxonomic` | `endpoint` | `0.589` | `+0.004` | `+0.004` | `+0.038` | `-0.012` | **`-0.033`** | `-0.054` |
| `spelling` | `w1` | `0.873` | `+0.006` | `-0.042` | `+0.009` | `-0.051` | **`-0.052`** | `-0.018` |
| `spelling` | `wk` | `0.482` | `+0.006` | `-0.044` | `-0.020` | `-0.088` | **`-0.024`** | `-0.025` |
| `spelling` | `endpoint` | `0.477` | `+0.006` | `+0.008` | `+0.011` | `+0.006` | **`-0.003`** | `-0.012` |
| `context` | `w1` | `0.510` | `+0.007` | `+0.044` | `+0.026` | `+0.082` | **`+0.017`** | `+0.012` |
| `context` | `wk` | `0.546` | `-0.004` | `-0.029` | `-0.005` | `-0.043` | **`-0.024`** | `-0.009` |
| `context` | `endpoint` | `0.533` | `+0.005` | `+0.061` | `+0.024` | `+0.066` | **`+0.037`** | `-0.019` |
| `all` | `w1` | `0.658` | `+0.003` | `+0.141` | `+0.033` | `+0.142` | **`+0.108`** | `-0.031` |
| `all` | `wk` | `0.515` | `+0.004` | `-0.045` | `-0.004` | `-0.060` | **`-0.041`** | `-0.011` |
| `all` | `endpoint` | `0.539` | `+0.005` | `+0.018` | `+0.026` | `+0.011` | **`-0.008`** | `-0.032` |

---

## 4. Exact Stage 4 Modal Compute & Spend Ledger

Rates: Modal `A10G` = `$1.10/hr`, `T4` = `$0.59/hr`, `A100-80GB` = `$2.50/hr` (billed per second).

| Sub-Stage | Workload | Hardware | Measured Runtime | Est. Cost |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 4A** | 6 `Pythia-160M` V3.1 runs (`2,000` steps) | `A10G` | `114.4 min` | `$2.10` |
| **Stage 4A** | 6 `Pythia-160M` V3.1 evals + Level 7 `FC->MK` | `T4` / `A10G` | `29.8 min` T4 + `3.6 min` A10G | `$0.36` |
| **Stage 4A** | 4 `SmolLM2-360M` V4.1 runs (`2,500` steps) | `A10G` | `227.7 min` | `$4.17` |
| **Stage 4A** | 4 `SmolLM2-360M` V4.1 evals | `T4` | `48.6 min` | `$0.48` |
| **Stage 4B** | 4 `Pythia-160M` V3.1 upstream-split runs + 4 evals | `A10G` / `T4` | `68.5 min` A10G + `17.3 min` T4 | `$1.43` |
| **Stage 4B** | 2 `SmolLM2-360M` V4.1 upstream-split runs + 2 evals | `A10G` / `T4` | `111.8 min` A10G + `23.3 min` T4 | `$2.28` |
| **Stage 4C** | `SmolLM2-1.7B` `N1` screen + replay cache + 50-step smoke | `A100-80GB` / `CPU` | `2.1 min` + `1.6 min` CPU + `3.4 min` | `$0.24` |
| **Stage 4C** | 4 `SmolLM2-1.7B` runs (`full_chain`, `masked`, `close_swap`, `unrelated_filler`) | `A100-80GB` | `44.5 + 45.4 + 41.4 + 41.6 = 172.9 min` | `$7.20` |
| **Stage 4C** | 4 `SmolLM2-1.7B` evals + Level 7 (Modules 7A & 7C) | `A100-80GB` | `2.6 + 2.8 + 3.5 + 4.3 + 8.0 = 21.2 min` | `$0.88` |
| **TOTAL STAGE 4** | **21 training runs + 20 evals + 2 Level 7 sweeps + N1/cache** | `A10G`/`T4`/`A100-80GB` | **`~11.8 GPU-hrs`** | **`$19.14`** |

- **Budget Guard Status:** **`$19.14` / `$30.00` hard cap** (36.2% headroom remaining; split across Account 1 `$10.91` for 4A+4B+4C-N1 and Account 2 `$8.23` for 4C training/evals/Level 7).
- **Cumulative Cloud Run Cap (`AGENTS.md`):** `67 / 68` total cloud runs used (`46` prior + `21` Stage 4).
