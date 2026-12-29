#!/usr/bin/env bash
# ==============================================================================
# ICML 2027 Revision — Phase 2 Teammate Launch Manifest (DO NOT RUN ON $20 ACCOUNT)
# ==============================================================================
# Every command below uses `modal run --detach` via `src/rg/run_with_secrets.py`
# so jobs run completely server-side on Modal and persist to `rg-pilot-vol`.
# Corpus shards (`V3.1`, `V4.1`, `V4.1_batch2`, `direct_1hop`, `shuffled_assoc`)
# and code are already verified and ready locally.
#
# Total Estimated Phase 2 Spend (on teammate's fresh Modal account): ~$48–$55
# ==============================================================================
set -euo pipefail

RUN_MODAL="python -m rg.run_with_secrets -- modal run --detach src/rg/train_modal.py"

echo "=== [Point 9A] Batch 2 (+18 Brand-New Chains: SmolLM2-360M V4.1_batch2) | Est: ~$2.50 ==="
# 1. Screen N1 root neurons on Batch 2 (T4, ~2 min, ~$0.03)
$RUN_MODAL --action n1_screen --artifacts-subdir v4_1_smollm2_batch2 --runs-subdir icml_rev_v2_batch2 --eval-config-path /root/configs/v4_1_eval_smollm2.yaml
# 2. Train 4 conditions x 2 seeds (A10G, ~14 min/run x 8 = ~$2.10)
for COND in full_chain masked close_swap unrelated_filler; do
  for SEED in 42 137; do
    $RUN_MODAL --action train --condition "$COND" --placement-arm separate --chain-mix-ratio 0.06 --lr 4e-5 --seed "$SEED" --max-steps 2500 --full-ckpt-every 500 --run-tag b2 --artifacts-subdir v4_1_smollm2_batch2 --runs-subdir icml_rev_v2_batch2 --config-path /root/configs/v4_1_train_smollm2.yaml
  done
done

echo "=== [Point 37A] Direct 1-Hop & Shuffled-Association Baselines | Est: ~$1.20 ==="
# Already generated in artifacts/v3_1_pythia160m_disjoint & artifacts/v4_1_smollm2_disjoint
for COND in direct_1hop shuffled_assoc; do
  for SEED in 42 137; do
    $RUN_MODAL --action train --condition "$COND" --placement-arm separate --chain-mix-ratio 0.05 --lr 6e-5 --seed "$SEED" --max-steps 2000 --full-ckpt-every 400 --run-tag rev2 --artifacts-subdir v3_1_pythia160m_disjoint --runs-subdir icml_rev_v2_37a --config-path /root/configs/v3_1_train_pythia.yaml
    $RUN_MODAL --action train --condition "$COND" --placement-arm separate --chain-mix-ratio 0.06 --lr 4e-5 --seed "$SEED" --max-steps 2500 --full-ckpt-every 500 --run-tag rev2 --artifacts-subdir v4_1_smollm2_disjoint --runs-subdir icml_rev_v2_37a --config-path /root/configs/v4_1_train_smollm2.yaml
  done
done

echo "=== [Point 12A] Seed-2025 Parity + 360M Level-8 Seed 137 | Est: ~$2.80 ==="
for COND in full_chain masked close_swap unrelated_filler; do
  $RUN_MODAL --action train --condition "$COND" --placement-arm separate --chain-mix-ratio 0.05 --lr 6e-5 --seed 2025 --max-steps 2000 --full-ckpt-every 400 --run-tag v31 --artifacts-subdir v3_1_pythia160m_disjoint --runs-subdir icml_rev_v2_s2025 --config-path /root/configs/v3_1_train_pythia.yaml
  $RUN_MODAL --action train --condition "$COND" --placement-arm separate --chain-mix-ratio 0.06 --lr 4e-5 --seed 2025 --max-steps 2500 --full-ckpt-every 500 --run-tag v41 --artifacts-subdir v4_1_smollm2_disjoint --runs-subdir icml_rev_v2_s2025 --config-path /root/configs/v4_1_train_smollm2.yaml
done
for GATE in unblocked gate_root_neurons gate_ctrl_neurons gate_embed_only gate_attn_only gate_upstream; do
  $RUN_MODAL --action train --condition full_chain --placement-arm separate --chain-mix-ratio 0.06 --lr 4e-5 --seed 137 --max-steps 2500 --full-ckpt-every 500 --grad-gate-mode "$GATE" --run-tag l8 --artifacts-subdir v4_1_smollm2_disjoint --runs-subdir icml_rev_v2_l8_s137 --config-path /root/configs/v4_1_train_smollm2.yaml
done

echo "=== [Point 8] Matched Co-Occurring Arm on Zero-Collision V3.1 & V4.1 | Est: ~$1.50 ==="
for COND in full_chain masked close_swap unrelated_filler; do
  $RUN_MODAL --action train --condition "$COND" --placement-arm co_occurring --chain-mix-ratio 0.05 --lr 6e-5 --seed 42 --max-steps 2000 --full-ckpt-every 400 --run-tag v31 --artifacts-subdir v3_1_pythia160m_disjoint --runs-subdir icml_rev_v2_coocc --config-path /root/configs/v3_1_train_pythia.yaml
  $RUN_MODAL --action train --condition "$COND" --placement-arm co_occurring --chain-mix-ratio 0.06 --lr 4e-5 --seed 42 --max-steps 2500 --full-ckpt-every 500 --run-tag v41 --artifacts-subdir v4_1_smollm2_disjoint --runs-subdir icml_rev_v2_coocc --config-path /root/configs/v4_1_train_smollm2.yaml
done

echo "=== [Point 5B] SmolLM2-1.7B Multi-Seed (s137, s2025) + Level 7B | Est: ~$18.00 (A100-80GB) ==="
for SEED in 137 2025; do
  for COND in full_chain masked close_swap unrelated_filler; do
    $RUN_MODAL --action train_a100 --condition "$COND" --placement-arm separate --chain-mix-ratio 0.06 --lr 2e-5 --seed "$SEED" --max-steps 2000 --full-ckpt-every 1000 --run-tag v6 --artifacts-subdir v4_1_smollm2_disjoint --runs-subdir icml_rev_v2_1_7b --config-path /root/configs/v6_train_smollm2_1_7b.yaml
  done
  $RUN_MODAL --action level7_1_7b --seed "$SEED" --max-steps 2000
done

echo "=== [Point 6A] Within-Model Pure-T1 vs Pure-T2 Taxonomic Gating (Pythia-160M) | Est: ~$1.00 ==="
# Note: SmolLM2 49k vocab has 0 strict non-cognate Latin T1 slots (62 zipf=0 biomedical/stem slots);
# Pythia-160M has >150 strictly non-cognate Latin T1 slots, giving a clean within-model T1 vs T2 test.
# Generate pure-T2 Pythia config (`force_t2_for_semantic: true`) and run `unblocked`, `gate_embed_only`, `gate_attn_only`.

echo "=== [Point 3B] Pythia Family Scaling (Pythia-410M & Pythia-1.4B @ step64000) | Est: ~$16.00 ==="
# Reuses artifacts/v3_1_pythia160m_disjoint and /vol/pile_cache/pythia-160m (exact same GPT-NeoX tokenizer!).
echo "Phase 2 manifest ready — inspect and launch sections selectively on teammate's Modal account."
