# Experiment 1 Report — PolyPythias Observational Baseline (`W2` Natural Chains)

## 1. Verified Public Checkpoint Repositories & Setup
- **Chains:** 16 natural real-word developmental chains (8 `morphological`, 8 `taxonomic`), 40 held-out positives + 40 matched negatives per hop, 1,000 Pile background sentences.
- **Anchor Screening Checkpoint (`N1`):** `step8000` (independently screened per seed, top `k in [1, 5, 10]` + layer/RMS-matched random controls).
- **Tracked Pretraining Checkpoints:** `[1000, 2000, 4000, 8000, 16000, 32000, 64000, 96000, 143000]`.

| Seed Label | HuggingFace Repo | Seed Variant |
| :--- | :--- | :--- |
| `primary` | `EleutherAI/pythia-160m` | Primary Pythia-160M training run |
| `joint_seed1` | `EleutherAI/pythia-160m-seed1` | PolyPythias seed1 (different data order + different weight init) |
| `weight_seed1` | `EleutherAI/pythia-160m-weight-seed1-corrected` | PolyPythias weight-seed1-corrected (same data order, different weight init) |
| `data_seed1` | `EleutherAI/pythia-160m-data-seed1` | PolyPythias data-seed1 (same weight init, different data order) |

## 2. Selectivity Trajectories, Discrete Reach & Step-by-Step Onset Ordering (`k=5`)

| Seed | Unit | `root` Final AUROC | `w1` Final (`Δ`, Reach) | `wk` Final (`Δ`, Reach) | `ep` Final (`Δ`, Reach) | Mean `t_onset` (`r / w1 / wk / ep`) | Ordering `ti <= tj` | Kendall `τ` (CP / ≥0.70) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `primary` | `root_neurons` | `0.995` | `0.809` (`+0.078`, `9/16`) | `0.773` (`+0.007`, `9/16`) | `0.712` (`-0.073`, `5/16`) | `— / 2000 / 1000 / 1333` | `66.7% (3p)` | `-0.208` / `+0.146` |
| `primary` | `random_controls` | `0.546` | `0.643` (`+0.123`, `4/16`) | `0.598` (`+0.082`, `6/16`) | `0.596` (`+0.088`, `5/16`) | `1500 / 11400 / 10200 / 23000` | `85.7% (7p)` | `-0.021` / `+0.031` |
| `weight_seed1` | `root_neurons` | `0.997` | `0.778` (`-0.074`, `3/16`) | `0.721` (`-0.000`, `7/16`) | `0.643` (`+0.010`, `7/16`) | `— / 1000 / 6666 / 8000` | `100.0% (8p)` | `-0.052` / `+0.333` |
| `weight_seed1` | `random_controls` | `0.478` | `0.492` (`-0.083`, `3/16`) | `0.434` (`-0.065`, `3/16`) | `0.399` (`-0.173`, `2/16`) | `1000 / 8600 / 24000 / 8000` | `100.0% (5p)` | `+0.104` / `+0.094` |
| `data_seed1` | `root_neurons` | `0.995` | `0.760` (`-0.096`, `1/16`) | `0.762` (`-0.041`, `4/16`) | `0.751` (`+0.154`, `6/16`) | `1000 / 1333 / 2500 / 1800` | `100.0% (5p)` | `-0.104` / `+0.250` |
| `data_seed1` | `random_controls` | `0.561` | `0.707` (`+0.195`, `8/16`) | `0.679` (`+0.149`, `7/16`) | `0.574` (`+0.077`, `4/16`) | `16250 / 9500 / 14000 / 20000` | `79.0% (19p)` | `+0.021` / `+0.208` |
| `joint_seed1` | `root_neurons` | `0.996` | `0.786` (`+0.041`, `7/16`) | `0.799` (`+0.115`, `8/16`) | `0.687` (`+0.106`, `7/16`) | `— / 1000 / 5600 / 7600` | `100.0% (4p)` | `-0.156` / `+0.344` |
| `joint_seed1` | `random_controls` | `0.529` | `0.442` (`-0.061`, `3/16`) | `0.531` (`+0.057`, `5/16`) | `0.596` (`+0.137`, `9/16`) | `24333 / 12000 / 7750 / 4333` | `62.5% (8p)` | `-0.156` / `+0.000` |

## 3. Decoupled Seed Consistency: Weight-Init vs. Data-Order (`k=5`, `N1` Root Neurons)

| Seed Comparison | Hop | Final AUROC Pearson `r` | Final AUROC Spearman `ρ` | `ΔAUROC` Pearson `r` | `log2(t_onset)` Pearson `r` (`n`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `primary_vs_weight_seed1` | `w1` | `-0.184` | `+0.209` | `-0.307` | `—` (`1`) |
| `primary_vs_weight_seed1` | `wk` | `+0.554` | `+0.638` | `-0.089` | `—` (`1`) |
| `primary_vs_weight_seed1` | `endpoint` | `+0.662` | `+0.682` | `+0.166` | `—` (`2`) |
| `primary_vs_data_seed1` | `w1` | `+0.020` | `+0.056` | `+0.044` | `—` (`0`) |
| `primary_vs_data_seed1` | `wk` | `+0.572` | `+0.524` | `+0.706` | `—` (`1`) |
| `primary_vs_data_seed1` | `endpoint` | `+0.488` | `+0.485` | `+0.318` | `—` (`2`) |
| `primary_vs_joint_seed1` | `w1` | `+0.447` | `+0.335` | `+0.206` | `—` (`0`) |
| `primary_vs_joint_seed1` | `wk` | `+0.627` | `+0.521` | `+0.426` | `—` (`3`) |
| `primary_vs_joint_seed1` | `endpoint` | `+0.313` | `+0.244` | `-0.010` | `—` (`1`) |

## 4. Family Breakdown: Morphological (`n=8`) vs. Taxonomic (`n=8`) (`k=5`, Mean Across Seeds)

| Family | Unit | `root` Final AUROC | `w1` Final AUROC (`Δ`) | `wk` Final AUROC (`Δ`) | `endpoint` Final AUROC (`Δ`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `morphological` | `root_neurons` | `0.996` | `0.766` (`+0.034`) | `0.744` (`+0.036`) | `0.743` (`+0.077`) |
| `morphological` | `random_controls` | `0.560` | `0.610` (`+0.092`) | `0.579` (`+0.092`) | `0.466` (`-0.014`) |
| `taxonomic` | `root_neurons` | `0.996` | `0.801` (`-0.059`) | `0.783` (`+0.004`) | `0.653` (`+0.022`) |
| `taxonomic` | `random_controls` | `0.497` | `0.532` (`-0.005`) | `0.542` (`+0.020`) | `0.617` (`+0.078`) |
