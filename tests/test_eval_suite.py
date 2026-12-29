"""Unit & planted-signal dry-run tests for Milestone 3 (`N1`, `M1+`, `P1`/`Q1`, zero-ablation).

All default tests run fast and offline on CPU using a tiny 2-layer dummy
`GPTNeoXForCausalLM` (`hidden_size=64, intermediate_size=256, num_hidden_layers=2,
num_attention_heads=4`) with mathematically planted selective and causal neurons.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)

from rg.corpus_builder import BACKFILL_SENTENCE_POOL, M1_EVAL_TEMPLATES, P1_EVAL_CLOZE_TEMPLATES
from rg.metrics import (
    analyze_trajectory,
    bootstrap_auroc_ci,
    compute_auprc,
    compute_auroc,
    compute_discrete_reach,
    compute_smd,
    detect_changepoint_onset,
    evaluate_m1_selectivity,
)
from rg.neuron_screen import (
    extract_target_activations,
    fit_residual_linear_probe,
    screen_root_neurons,
)
from rg.probes import (
    score_continuations_log_prob,
    score_p1_probes,
    score_q1_probes,
    zero_ablate_mlp_neurons,
)

# Reuse synthetic Byte-Level BPE tokenizer builder from Milestone 1 tests
from tests.test_tokenizer_audit import _build_synthetic_bpe_tokenizer

PLANTED_LAYER = 1
PLANTED_CAUSAL_NEURON = 7
GENERIC_FIRING_NEURON = 13


def _build_planted_dummy_gpt_neox(
    tokenizer: Any,
    root_token_id: int,
    target_prop_id: int,
    sib_dist_id: int,
    unrel_dist_id: int,
) -> GPTNeoXForCausalLM:
    """Create a tiny 2-layer GPTNeoXForCausalLM with planted selective+causal & generic neurons.

    - Layer 1, Neuron 7 (`PLANTED_CAUSAL_NEURON`):
        Fires strongly ONLY on `root_token_id` (and downstream tokens after `root` via Layer 0
        uniform attention routing on coordinate 0), and projects directly onto
        `W_U[target_prop_id] - 0.5 * (W_U[sib_dist_id] + W_U[unrel_dist_id])`.
    - Layer 1, Neuron 13 (`GENERIC_FIRING_NEURON`):
        Generic "fires-on-everything" neuron with constant high activation across all inputs.
    """
    torch.manual_seed(42)
    cfg = GPTNeoXConfig(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
    )
    model = GPTNeoXForCausalLM(cfg)
    model.eval()

    with torch.no_grad():
        # Small zero-centered embeddings on coords 4..63; reserve coord 0 for `root`
        # and coords 1..3 for the causal output channel so non-root tokens stay neutral.
        emb = model.gpt_neox.embed_in.weight
        emb.mul_(0.05)
        emb[:, 4:] -= emb[:, 4:].mean(dim=-1, keepdim=True)
        emb[:, 0:4] = 0.0
        emb[root_token_id, 0] = 6.0

        # Scale down random layer weights so planted signal is crystal-clear without drowning in noise
        for layer in model.gpt_neox.layers:
            for p in layer.parameters():
                p.mul_(0.02)
            # Keep LayerNorm weights at 1.0, biases at 0.0
            layer.input_layernorm.weight.fill_(1.0)
            layer.input_layernorm.bias.zero_()
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.bias.zero_()
            # Keep reserved channels 0..3 clean of random background writes, and zero-center
            # MLP output projections across 4..63 so LayerNorm(x)[0] stays identically 0.0 on non-root tokens.
            layer.mlp.dense_4h_to_h.weight[0:4, :].zero_()
            layer.mlp.dense_4h_to_h.weight[4:, :] -= layer.mlp.dense_4h_to_h.weight[4:, :].mean(dim=0, keepdim=True)
            layer.mlp.dense_4h_to_h.bias.zero_()
            layer.attention.dense.weight[0:4, :].zero_()
            layer.attention.dense.weight[4:, :] -= layer.attention.dense.weight[4:, :].mean(dim=0, keepdim=True)
            layer.attention.dense.bias.zero_()

        model.gpt_neox.final_layer_norm.weight.fill_(1.0)
        model.gpt_neox.final_layer_norm.bias.zero_()

        # Layer 0 attention: uniform causal routing copying coordinate 0 -> coordinate 0
        # so downstream cloze positions (`is`, etc.) also receive the `root` signal!
        l0_attn = model.gpt_neox.layers[0].attention
        l0_attn.query_key_value.weight.zero_()
        l0_attn.query_key_value.bias.zero_()
        l0_attn.dense.weight.zero_()
        l0_attn.dense.bias.zero_()
        # GPTNeoX QKV layout per head (head_size = 16): [Q_h (0:16), K_h (16:32), V_h (32:48)]
        # Head 0 Value dim 0 reads residual coord 0, dense writes head 0 dim 0 back to coord 0.
        l0_attn.query_key_value.weight[32, 0] = 3.0
        l0_attn.dense.weight[0, 0] = 3.0

        # Build clean orthogonal unembedding directions for target vs distractors on coords 1..3
        lm_w = model.get_output_embeddings().weight
        lm_w.mul_(0.02)
        lm_w[:, 0:4] = 0.0
        lm_w[target_prop_id, 1] = 3.0
        lm_w[sib_dist_id, 2] = 3.0
        lm_w[unrel_dist_id, 3] = 3.0

        # Layer 1 MLP:
        l1_mlp = model.gpt_neox.layers[PLANTED_LAYER].mlp
        # Keep non-planted neurons from reading reserved coord 0
        l1_mlp.dense_h_to_4h.weight[:, 0] = 0.0
        # 1) Planted selective & causal neuron (Layer 1, Neuron 7):
        #    Reads coord 0 with positive threshold -> fires strongly on `root` & post-root tokens, ~0 elsewhere
        l1_mlp.dense_h_to_4h.weight[PLANTED_CAUSAL_NEURON, :].zero_()
        l1_mlp.dense_h_to_4h.weight[PLANTED_CAUSAL_NEURON, 0] = 4.0
        l1_mlp.dense_h_to_4h.bias[PLANTED_CAUSAL_NEURON] = -4.0
        #    Writes strongly toward `target_prop_id` (coord 1) and away from distractors (coords 2, 3)
        l1_mlp.dense_4h_to_h.weight[:, PLANTED_CAUSAL_NEURON].zero_()
        l1_mlp.dense_4h_to_h.weight[1, PLANTED_CAUSAL_NEURON] = 1.5
        l1_mlp.dense_4h_to_h.weight[2, PLANTED_CAUSAL_NEURON] = -0.75
        l1_mlp.dense_4h_to_h.weight[3, PLANTED_CAUSAL_NEURON] = -0.75

        # 2) Generic "fires-on-everything" neuron (Layer 1, Neuron 13):
        l1_mlp.dense_h_to_4h.weight[GENERIC_FIRING_NEURON, :].zero_()
        l1_mlp.dense_h_to_4h.bias[GENERIC_FIRING_NEURON] = 5.0
        l1_mlp.dense_4h_to_h.weight[:, GENERIC_FIRING_NEURON].zero_()

    return model


@pytest.fixture(scope="module")
def planted_setup() -> dict[str, Any]:
    tok = _build_synthetic_bpe_tokenizer()
    # Add concrete target/distractor tokens cleanly by picking existing 1-token words in synthetic_tokenizer
    root_word = "violin"
    root_id = tok.encode(f" {root_word}", add_special_tokens=False)[0]
    target_prop = "table"
    sib_dist = "house"
    unrel_dist = "water"
    target_prop_id = tok.encode(f" {target_prop}", add_special_tokens=False)[0]
    sib_dist_id = tok.encode(f" {sib_dist}", add_special_tokens=False)[0]
    unrel_dist_id = tok.encode(f" {unrel_dist}", add_special_tokens=False)[0]

    model = _build_planted_dummy_gpt_neox(
        tok, root_id, target_prop_id, sib_dist_id, unrel_dist_id
    )

    # Invented 1-token words from synthetic_tokenizer
    inv_words = {
        "w1": "zqabv",
        "wk": "zqadk",
        "wk_sibling": "zqafp",
        "endpoint": "zqagm",
        "endpoint_sibling": "zqaht",
        "filler": "zqaln",
    }
    ctrl_words = ["quorum", "fjord", "compass", "table", "house", "water"]

    n_eval = 30
    def _make_m1_bucket(word: str) -> dict[str, Any]:
        tids = tok.encode(f" {word}", add_special_tokens=False)
        return {
            "word": word,
            "token_ids": tids,
            "positives": [
                {"template_id": f"m1_{i:02d}", "word": word, "text": M1_EVAL_TEMPLATES[i].format(word=word)}
                for i in range(n_eval)
            ],
            "matched_negatives": [
                {
                    "template_id": f"m1_{i:02d}",
                    "control_word": ctrl_words[i % len(ctrl_words)],
                    "text": M1_EVAL_TEMPLATES[i].format(word=ctrl_words[i % len(ctrl_words)]),
                }
                for i in range(n_eval)
            ],
        }

    p1_probes = []
    for role, word in (("root", root_word), ("endpoint", inv_words["endpoint"]), ("endpoint_sibling", inv_words["endpoint_sibling"])):
        for t_idx, tmpl in enumerate(P1_EVAL_CLOZE_TEMPLATES):
            p1_probes.append(
                {
                    "probe_id": f"dummy_p1_{role}_t{t_idx}",
                    "probe_type": "P1_real_root_property",
                    "target_role": role,
                    "target_word": word,
                    "prompt": tmpl.format(target=word).rstrip(),
                    "target_property": target_prop,
                    "target_property_token_id": target_prop_id,
                    "sibling_distractor": sib_dist,
                    "sibling_distractor_token_id": sib_dist_id,
                    "unrelated_distractor": unrel_dist,
                    "unrelated_distractor_token_id": unrel_dist_id,
                }
            )

    q1_probes = [
        {
            "probe_id": f"dummy_q1_{role}_t0",
            "probe_type": "Q1_synthetic_root_fact",
            "target_role": role,
            "target_word": word,
            "prompt": f"Inspectors confirm that a {word} is tagged with",
            "target_property": target_prop,
            "target_property_token_id": target_prop_id,
            "distractors": [sib_dist, unrel_dist],
            "distractor_token_ids": [sib_dist_id, unrel_dist_id],
        }
        for role, word in (("root", root_word), ("endpoint", inv_words["endpoint"]))
    ]

    chain_spec = {
        "chain_id": "dummy_violin",
        "link_family": "taxonomic",
        "root": root_word,
        **inv_words,
        "hop_token_ids": {
            "root": [root_id],
            **{r: tok.encode(f" {w}", add_special_tokens=False) for r, w in inv_words.items()},
        },
    }
    eval_probes = {
        "model_id": "dummy/gpt-neox-2L",
        "revision": "step0",
        "seed": 42,
        "chains": {
            "dummy_violin": {
                "chain_id": "dummy_violin",
                "link_family": "taxonomic",
                "m1_selectivity": {
                    "root": _make_m1_bucket(root_word),
                    "w1": _make_m1_bucket(inv_words["w1"]),
                    "wk": _make_m1_bucket(inv_words["wk"]),
                    "endpoint": _make_m1_bucket(inv_words["endpoint"]),
                    "endpoint_sibling": _make_m1_bucket(inv_words["endpoint_sibling"]),
                },
                "p1_property_probes": p1_probes,
                "q1_synthetic_fact_probes": q1_probes,
            }
        },
    }

    return {
        "tokenizer": tok,
        "model": model,
        "chain": chain_spec,
        "eval_probes": eval_probes,
    }


def test_planted_neuron_selectivity_and_generic_firing_auprc_guard(
    planted_setup: dict[str, Any],
) -> None:
    tok = planted_setup["tokenizer"]
    model = planted_setup["model"]
    bucket = planted_setup["eval_probes"]["chains"]["dummy_violin"]["m1_selectivity"]["root"]

    pos_texts = [r["text"] for r in bucket["positives"]]
    neg_texts = [r["text"] for r in bucket["matched_negatives"]]
    neg_ids = [tok.encode(f" {r['control_word']}", add_special_tokens=False) for r in bucket["matched_negatives"]]

    # Background pool: 300 neutral sentences (extract at a mid-sentence word)
    bg_texts = [BACKFILL_SENTENCE_POOL[i % len(BACKFILL_SENTENCE_POOL)] for i in range(300)]
    bg_target_ids = [[tok.encode(t, add_special_tokens=False)[min(4, len(tok.encode(t, add_special_tokens=False)) - 1)]] for t in bg_texts]

    pos_mlp, _ = extract_target_activations(model, tok, pos_texts, [bucket["token_ids"]] * len(pos_texts))
    neg_mlp, _ = extract_target_activations(model, tok, neg_texts, neg_ids)
    bg_mlp, _ = extract_target_activations(model, tok, bg_texts, bg_target_ids)

    # 1. Planted selective neuron (L1:N7): AUROC > 0.85, SMD > 2.0, Background AUPRC > 0.70, CI > 0.50
    planted_m1 = evaluate_m1_selectivity(
        pos_mlp[:, PLANTED_LAYER, PLANTED_CAUSAL_NEURON],
        neg_mlp[:, PLANTED_LAYER, PLANTED_CAUSAL_NEURON],
        bg_mlp[:, PLANTED_LAYER, PLANTED_CAUSAL_NEURON],
        n_resamples=1000,
        seed=42,
    )
    assert planted_m1.auroc > 0.85
    assert planted_m1.smd > 2.0
    assert planted_m1.background_auprc > 0.70
    assert planted_m1.auroc_ci_low > 0.50

    # 2. Planted neuron on invented endpoint (no signal planted yet): baseline AUROC near 0.50!
    ep_bucket = planted_setup["eval_probes"]["chains"]["dummy_violin"]["m1_selectivity"]["endpoint"]
    ep_pos_texts = [r["text"] for r in ep_bucket["positives"]]
    ep_pos_mlp, _ = extract_target_activations(model, tok, ep_pos_texts, [ep_bucket["token_ids"]] * len(ep_pos_texts))
    baseline_ep_auroc = compute_auroc(
        ep_pos_mlp[:, PLANTED_LAYER, PLANTED_CAUSAL_NEURON],
        neg_mlp[:, PLANTED_LAYER, PLANTED_CAUSAL_NEURON],
    )
    assert 0.35 <= baseline_ep_auroc <= 0.65

    # 3. Generic "fires-on-everything" neuron (L1:N13): Background AUPRC collapses near base rate
    generic_m1 = evaluate_m1_selectivity(
        pos_mlp[:, PLANTED_LAYER, GENERIC_FIRING_NEURON],
        neg_mlp[:, PLANTED_LAYER, GENERIC_FIRING_NEURON],
        bg_mlp[:, PLANTED_LAYER, GENERIC_FIRING_NEURON],
        n_resamples=1000,
        seed=42,
    )
    base_rate = len(pos_texts) / (len(pos_texts) + len(bg_texts))
    assert generic_m1.background_auprc == pytest.approx(base_rate, abs=0.02)
    assert generic_m1.background_auprc < 0.15

    # Also verify noisy "fires-on-everything" vector collapses to ~base rate
    rng = np.random.default_rng(42)
    noisy_pos = rng.normal(loc=5.0, scale=0.05, size=50)
    noisy_bg = rng.normal(loc=5.0, scale=0.05, size=1000)
    noisy_auprc = compute_auprc(noisy_pos, noisy_bg)
    assert noisy_auprc < 0.12


def test_trajectory_3gate_reach_and_changepoint_onset() -> None:
    steps = [0, 100, 200, 300, 400, 500, 600, 700]

    # Single-checkpoint spike at step 200 must be REJECTED by 3-gate Reach
    spike_only = [
        {"auroc": 0.50, "auroc_ci_low": 0.42, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.52, "auroc_ci_low": 0.44, "smd": 0.1, "background_auprc": 0.05},
        {"auroc": 0.88, "auroc_ci_low": 0.78, "smd": 2.4, "background_auprc": 0.80},  # single spike!
        {"auroc": 0.51, "auroc_ci_low": 0.43, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.49, "auroc_ci_low": 0.41, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.50, "auroc_ci_low": 0.42, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.52, "auroc_ci_low": 0.44, "smd": 0.1, "background_auprc": 0.05},
        {"auroc": 0.51, "auroc_ci_low": 0.43, "smd": 0.0, "background_auprc": 0.05},
    ]

    # Persistent emergence on w1 (onset 100) and wk (onset 300)
    w1_traj = [
        {"auroc": 0.50, "auroc_ci_low": 0.42, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.52, "auroc_ci_low": 0.44, "smd": 0.1, "background_auprc": 0.06},
        {"auroc": 0.68, "auroc_ci_low": 0.58, "smd": 1.1, "background_auprc": 0.40},
        {"auroc": 0.80, "auroc_ci_low": 0.71, "smd": 2.0, "background_auprc": 0.72},
        {"auroc": 0.89, "auroc_ci_low": 0.82, "smd": 2.8, "background_auprc": 0.85},
        {"auroc": 0.93, "auroc_ci_low": 0.87, "smd": 3.3, "background_auprc": 0.91},
        {"auroc": 0.95, "auroc_ci_low": 0.90, "smd": 3.6, "background_auprc": 0.93},
        {"auroc": 0.96, "auroc_ci_low": 0.91, "smd": 3.8, "background_auprc": 0.95},
    ]
    wk_traj = [
        {"auroc": 0.50, "auroc_ci_low": 0.42, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.51, "auroc_ci_low": 0.43, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.49, "auroc_ci_low": 0.41, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.50, "auroc_ci_low": 0.42, "smd": 0.0, "background_auprc": 0.05},
        {"auroc": 0.61, "auroc_ci_low": 0.52, "smd": 0.7, "background_auprc": 0.25},
        {"auroc": 0.72, "auroc_ci_low": 0.63, "smd": 1.5, "background_auprc": 0.55},
        {"auroc": 0.83, "auroc_ci_low": 0.75, "smd": 2.3, "background_auprc": 0.78},
        {"auroc": 0.92, "auroc_ci_low": 0.86, "smd": 3.1, "background_auprc": 0.90},
    ]

    reach = compute_discrete_reach(
        {"w1": w1_traj, "wk": wk_traj, "endpoint": spike_only},
        auroc_threshold=0.75,
        min_delta_auroc=0.15,
        persistence_checkpoints=2,
        steps=steps,
    )
    assert reach["per_hop_pass"] == {"w1": True, "wk": True, "endpoint": False}
    assert reach["contiguous_reach"] == 2
    assert reach["contiguous_reach_name"] == "wk"
    assert reach["first_persistent_step"]["w1"] == 300
    assert reach["first_persistent_step"]["wk"] == 600
    assert reach["first_persistent_step"]["endpoint"] is None

    # Elevated step-0 baseline (already >= 0.75 with CI > 0.50, but gain < 0.15) MUST be REJECTED!
    elevated_baseline = [
        {"auroc": 0.82, "auroc_ci_low": 0.72, "smd": 1.4, "background_auprc": 0.55},
        {"auroc": 0.84, "auroc_ci_low": 0.74, "smd": 1.5, "background_auprc": 0.58},
        {"auroc": 0.86, "auroc_ci_low": 0.76, "smd": 1.6, "background_auprc": 0.60},
        {"auroc": 0.85, "auroc_ci_low": 0.75, "smd": 1.5, "background_auprc": 0.59},
        {"auroc": 0.83, "auroc_ci_low": 0.73, "smd": 1.4, "background_auprc": 0.56},
        {"auroc": 0.85, "auroc_ci_low": 0.75, "smd": 1.5, "background_auprc": 0.59},
        {"auroc": 0.86, "auroc_ci_low": 0.76, "smd": 1.6, "background_auprc": 0.60},
        {"auroc": 0.84, "auroc_ci_low": 0.74, "smd": 1.5, "background_auprc": 0.58},
    ]
    elevated_reach = compute_discrete_reach(
        {"w1": elevated_baseline, "wk": w1_traj, "endpoint": spike_only},
        auroc_threshold=0.75,
        min_delta_auroc=0.15,
        persistence_checkpoints=2,
        steps=steps,
    )
    assert elevated_reach["per_hop_pass"]["w1"] is False
    assert elevated_reach["first_persistent_step"]["w1"] is None
    assert elevated_reach["contiguous_reach"] == 0
    assert elevated_reach["furthest_passing_hop"] == 2

    # Change-point detector must recover planted t_onset == 300 on wk_traj
    onset = detect_changepoint_onset(steps, [x["auroc"] for x in wk_traj])
    assert onset["t_onset"] == 300
    assert onset["slope"] > 0.0
    assert onset["r2_gain"] > 0.95

    # Flat noise curve must return t_onset is None
    flat = detect_changepoint_onset(steps, [0.50, 0.51, 0.49, 0.50, 0.51, 0.49, 0.50, 0.50])
    assert flat["t_onset"] is None

    # Full combined analyzer smoke check
    analysis = analyze_trajectory(steps, {"w1": w1_traj, "wk": wk_traj, "endpoint": spike_only})
    assert analysis["discrete_reach"]["contiguous_reach"] == 2
    assert analysis["continuous"]["wk"]["auroc_onset"]["t_onset"] == 300


def test_p1_q1_scorer_and_zero_ablation_causal_drop(
    planted_setup: dict[str, Any],
) -> None:
    tok = planted_setup["tokenizer"]
    model = planted_setup["model"]
    ceval = planted_setup["eval_probes"]["chains"]["dummy_violin"]
    root_p1 = [p for p in ceval["p1_property_probes"] if p["target_role"] == "root"]
    endpoint_p1 = [p for p in ceval["p1_property_probes"] if p["target_role"] == "endpoint"]

    # 1. Baseline P1 on root should be strongly positive due to planted neuron (L1:N7)
    base_res = score_p1_probes(model, tok, root_p1)
    base_delta = base_res["by_role"]["root"]["mean_delta_log_p"]
    assert base_delta > 0.5
    assert base_res["by_role"]["root"]["top1_accuracy"] == 1.0

    # Endpoint has no planted signal, so delta_log_p stays near 0
    ep_res = score_p1_probes(model, tok, endpoint_p1)
    assert abs(ep_res["by_role"]["endpoint"]["mean_delta_log_p"]) < 0.5

    # 2. Zero-ablating the single planted neuron (1, 7) MUST sharply drop delta_log_p!
    ablated_res = score_p1_probes(
        model, tok, root_p1, ablate_neurons=[(PLANTED_LAYER, PLANTED_CAUSAL_NEURON)]
    )
    ablated_delta = ablated_res["by_role"]["root"]["mean_delta_log_p"]
    assert ablated_delta < base_delta - 0.5

    # 3. Non-destructive hook cleanup: rescoring without ablation recovers exact original score
    after_res = score_p1_probes(model, tok, root_p1)
    assert after_res["by_role"]["root"]["mean_delta_log_p"] == pytest.approx(base_delta, abs=1e-5)

    # 4. Q1 scorer & standalone continuation scorer sanity
    q1_res = score_q1_probes(model, tok, ceval["q1_synthetic_fact_probes"])
    assert "root" in q1_res["by_role"] and "endpoint" in q1_res["by_role"]
    lps = score_continuations_log_prob(
        model, tok, root_p1[0]["prompt"], ["table", "house", "water"]
    )
    assert len(lps) == 3 and all(math.isfinite(x) and x <= 0.0 for x in lps)

    # 5. SwiGLU LlamaForCausalLM zero-ablation hook compatibility
    torch.manual_seed(42)
    l_cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    llama_model = LlamaForCausalLM(l_cfg)
    with zero_ablate_mlp_neurons(llama_model, [(1, 0), (1, 1)]):
        out = score_p1_probes(llama_model, tok, root_p1[:2])
    assert math.isfinite(out["by_role"]["root"]["mean_delta_log_p"])


def test_n1_screener_end_to_end_dry_run(
    planted_setup: dict[str, Any],
    tmp_path: Path,
) -> None:
    tok = planted_setup["tokenizer"]
    model = planted_setup["model"]
    chain = planted_setup["chain"]
    eval_probes = planted_setup["eval_probes"]

    out_path = tmp_path / "root_neurons_dummy.json"
    cfg = {
        "seed": 42,
        "model_id": "dummy/gpt-neox-2L",
        "revision": "step0",
        "screening": {
            "k_values": [1, 5, 10],
            "exclude_early_layers": [0],
            "min_variance_eps": 1e-8,
            "min_auroc_screen": 0.65,
            "residual_probe_cv_folds": 5,
            "residual_probe_l2_reg": 1.0,
            "random_control_candidate_window": 20,
            "baseline_invented_auroc_band": [0.20, 0.80],
            "batch_size": 16,
            "device": "cpu",
        },
        "probes": {
            "p1_root_margin_min": 0.5,
        },
    }

    result = screen_root_neurons(
        model=model,
        tokenizer=tok,
        chains=[chain],
        eval_probes=eval_probes,
        config=cfg,
        output_path=out_path,
        print_summary=False,
    )

    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    entry = loaded["chains"]["dummy_violin"]

    # Top-k structure & early-layer exclusion (Layer 0 excluded -> all from Layer 1)
    assert len(entry["top_k_neurons"]["1"]) == 1
    assert len(entry["top_k_neurons"]["5"]) == 5
    assert len(entry["top_k_neurons"]["10"]) == 10
    top10 = entry["top_k_neurons"]["10"]
    assert all(n["layer"] == PLANTED_LAYER for n in top10)

    # Planted selective+causal neuron (1, 7) MUST be recovered at rank #1!
    assert top10[0]["layer"] == PLANTED_LAYER
    assert top10[0]["neuron_idx"] == PLANTED_CAUSAL_NEURON
    assert top10[0]["auroc"] > 0.85
    assert top10[0]["causal_attribution"] > 0.0

    # Layer-matched random controls: same layer, zero overlap with selected top-10, matched neg RMS norm
    controls = entry["random_control_neurons"]["10"]
    assert len(controls) == 10
    sel_pairs = {(n["layer"], n["neuron_idx"]) for n in top10}
    ctrl_pairs = {(c["layer"], c["neuron_idx"]) for c in controls}
    assert len(ctrl_pairs) == 10
    assert sel_pairs.isdisjoint(ctrl_pairs)
    assert [c["layer"] for c in controls] == [n["layer"] for n in top10]

    # Residual-stream linear probe: valid 5-fold CV AUROC per layer, high on planted layer
    rp = entry["residual_stream_linear_probe"]
    assert len(rp["per_layer"]) == 2
    assert all(0.0 <= r["cv_auroc"] <= 1.0 for r in rp["per_layer"])
    assert rp["peak_cv_auroc"] > 0.85

    # Baseline sanity checks: clears P1 margin on root, invented tokens near null
    bs = entry["baseline_sanity_checks"]
    assert bs["clears_p1_margin"] is True
    for hop in ("w1", "wk", "endpoint", "endpoint_sibling", "filler"):
        assert hop in bs["invented_tokens_baseline_auroc"]
        assert 0.0 <= bs["invented_tokens_baseline_auroc"][hop]["mean_auroc_top_k"] <= 1.0


@pytest.mark.integration
def test_pythia_160m_n1_screening_and_base_margin(tmp_path: Path) -> None:
    """Integration test: run N1 screener on real EleutherAI/pythia-160m (step64000) for chain_01_violin."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_root = Path(__file__).resolve().parents[1]
    chains = json.loads((repo_root / "artifacts" / "chains_pilot.json").read_text(encoding="utf-8"))
    eval_probes = json.loads(
        (repo_root / "artifacts" / "eval_probes_pilot.json").read_text(encoding="utf-8")
    )
    tok = AutoTokenizer.from_pretrained(
        "EleutherAI/pythia-160m", revision="step64000", local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/pythia-160m", revision="step64000", dtype=torch.float32, local_files_only=True
    )
    cfg = {
        "seed": 42,
        "model_id": "EleutherAI/pythia-160m",
        "revision": "step64000",
        "screening": {
            "k_values": [1, 5, 10],
            "exclude_early_layers": [0, 1],
            "min_variance_eps": 1e-8,
            "min_auroc_screen": 0.65,
            "residual_probe_cv_folds": 5,
            "residual_probe_l2_reg": 1.0,
            "random_control_candidate_window": 20,
            "baseline_invented_auroc_band": [0.30, 0.70],
            "batch_size": 32,
            "device": "cpu",
        },
        "probes": {"p1_root_margin_min": 0.5},
    }
    res = screen_root_neurons(
        model=model,
        tokenizer=tok,
        chains=chains[:1],
        eval_probes=eval_probes,
        config=cfg,
        output_path=tmp_path / "root_neurons_violin.json",
        print_summary=False,
    )
    entry = res["chains"]["chain_01_violin"]
    assert all(n["layer"] >= 2 for n in entry["top_k_neurons"]["10"])
    assert entry["top_k_neurons"]["1"][0]["auroc"] >= 0.75
    assert entry["residual_stream_linear_probe"]["peak_cv_auroc"] >= 0.90
    assert entry["baseline_sanity_checks"]["clears_p1_margin"] is True
