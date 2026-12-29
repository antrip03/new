"""Local CPU unit tests for Track 2: Full Level 7 Mechinterp Sweep (`src/rg/level7_full_sweep.py`).

Tests Modules 7A (mean-ablation vs zero-ablation), 7B (activation patching & directional
steering), and 7C (5-way S1 component weight swaps) on BOTH tiny 2-layer `GPTNeoXForCausalLM`
and `LlamaForCausalLM` dummy models with planted signals.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rg.corpus_builder import M1_EVAL_TEMPLATES, P1_EVAL_CLOZE_TEMPLATES
from rg.level7_full_sweep import (
    mean_ablate_mlp_neurons,
    run_module_7a_mean_vs_zero_ablation,
    run_module_7b_patching_and_steering,
    run_module_7c_component_swaps_18chains,
    screen_all_level7_neuron_sets,
    steer_mlp_neurons,
)
from rg.neuron_screen import screen_root_neurons
from tests.test_eval_suite import _build_planted_dummy_gpt_neox
from tests.test_tokenizer_audit import _build_synthetic_bpe_tokenizer


def _make_dummy_chain_and_probes(tok: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root_word = "violin"
    root_id = tok.encode(f" {root_word}", add_special_tokens=False)[0]
    target_prop = "table"
    sib_dist = "house"
    unrel_dist = "water"
    tp_id = tok.encode(f" {target_prop}", add_special_tokens=False)[0]
    sd_id = tok.encode(f" {sib_dist}", add_special_tokens=False)[0]
    ud_id = tok.encode(f" {unrel_dist}", add_special_tokens=False)[0]

    inv = {
        "w1": "zqabv",
        "wk": "zqadk",
        "wk_sibling": "zqafp",
        "endpoint": "zqagm",
        "endpoint_sibling": "zqaht",
        "filler": "zqaln",
    }
    ctrls = ["quorum", "fjord", "compass", "table", "house", "water"]
    n_eval = 8

    def _mk_bucket(w: str) -> dict[str, Any]:
        return {
            "word": w,
            "token_ids": tok.encode(f" {w}", add_special_tokens=False),
            "positives": [
                {"template_id": f"m1_{i}", "word": w, "text": M1_EVAL_TEMPLATES[i].format(word=w)}
                for i in range(n_eval)
            ],
            "matched_negatives": [
                {
                    "template_id": f"m1_{i}",
                    "control_word": ctrls[i % len(ctrls)],
                    "text": M1_EVAL_TEMPLATES[i].format(word=ctrls[i % len(ctrls)]),
                }
                for i in range(n_eval)
            ],
        }

    chain_spec = {
        "chain_id": "dummy_violin",
        "link_family": "taxonomic",
        "root": root_word,
        **inv,
        "hop_token_ids": {
            "root": [root_id],
            **{r: tok.encode(f" {w}", add_special_tokens=False) for r, w in inv.items()},
        },
    }
    eval_probes = {
        "model_id": "dummy",
        "revision": "step0",
        "seed": 42,
        "chains": {
            "dummy_violin": {
                "chain_id": "dummy_violin",
                "link_family": "taxonomic",
                "m1_selectivity": {
                    "root": _mk_bucket(root_word),
                    "w1": _mk_bucket(inv["w1"]),
                    "wk": _mk_bucket(inv["wk"]),
                    "endpoint": _mk_bucket(inv["endpoint"]),
                    "endpoint_sibling": _mk_bucket(inv["endpoint_sibling"]),
                },
                "p1_property_probes": [
                    {
                        "probe_id": f"p1_{role}_t{i}",
                        "probe_type": "P1_real_root_property",
                        "target_role": role,
                        "target_word": word,
                        "prompt": P1_EVAL_CLOZE_TEMPLATES[i].format(target=word).rstrip(),
                        "target_property": target_prop,
                        "target_property_token_id": tp_id,
                        "sibling_distractor": sib_dist,
                        "sibling_distractor_token_id": sd_id,
                        "unrelated_distractor": unrel_dist,
                        "unrelated_distractor_token_id": ud_id,
                    }
                    for role, word in (("root", root_word), ("endpoint", inv["endpoint"]))
                    for i in range(2)
                ],
                "q1_synthetic_fact_probes": [
                    {
                        "probe_id": f"q1_{role}_t0",
                        "probe_type": "Q1_synthetic_root_fact",
                        "target_role": role,
                        "target_word": word,
                        "prompt": f"Inspectors confirm that a {word} is tagged with",
                        "target_property": target_prop,
                        "target_property_token_id": tp_id,
                        "distractors": [sib_dist, unrel_dist],
                        "distractor_token_ids": [sd_id, ud_id],
                    }
                    for role, word in (("root", root_word), ("endpoint", inv["endpoint"]))
                ],
            }
        },
    }
    return [chain_spec], eval_probes


def test_level7_modules_7a_7b_7c_end_to_end_cpu() -> None:
    tok = _build_synthetic_bpe_tokenizer()
    chains, eval_probes = _make_dummy_chain_and_probes(tok)
    root_id = chains[0]["hop_token_ids"]["root"][0]
    ep_id = chains[0]["hop_token_ids"]["endpoint"][0]
    p0 = eval_probes["chains"]["dummy_violin"]["p1_property_probes"][0]

    base_model = _build_planted_dummy_gpt_neox(
        tok,
        root_id,
        p0["target_property_token_id"],
        p0["sibling_distractor_token_id"],
        p0["unrelated_distractor_token_id"],
    )
    # Construct a donor `full_chain` model where `endpoint` inherits the root embedding & MLP signal
    fc_model = copy.deepcopy(base_model)
    mk_model = copy.deepcopy(base_model)
    with torch.no_grad():
        fc_model.gpt_neox.embed_in.weight[ep_id].copy_(fc_model.gpt_neox.embed_in.weight[root_id])

    eval_cfg = {
        "seed": 42,
        "model_id": "dummy",
        "revision": "step0",
        "screening": {
            "k_values": [1, 5],
            "exclude_early_layers": [0],
            "min_variance_eps": 1e-8,
            "min_auroc_screen": 0.65,
            "residual_probe_cv_folds": 2,
            "residual_probe_l2_reg": 1.0,
            "random_control_candidate_window": 10,
            "batch_size": 8,
            "device": "cpu",
        },
        "metrics": {
            "bootstrap_resamples": 50,
            "bootstrap_alpha": 0.05,
            "discrete_auroc_threshold": 0.75,
            "persistence_checkpoints": 2,
            "background_pool_size": 16,
            "smd_eps": 1e-8,
        },
        "probes": {"p1_root_margin_min": 0.5, "batch_size": 8, "device": "cpu"},
    }
    rn = screen_root_neurons(
        model=base_model,
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        config=eval_cfg,
        print_summary=False,
    )

    # Screen all 3 canonical Level 7 neuron sets (p1_pretrain, q1_combined, q1_pure_attr)
    neuron_sets = screen_all_level7_neuron_sets(
        full_chain_model=fc_model,
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        p1_root_neurons=rn,
        exclude_early_layers=(0,),
        k_values=(1, 5),
        batch_size=8,
        device="cpu",
        seed=42,
    )
    assert set(neuron_sets.keys()) == {"p1_pretrain", "q1_combined", "q1_pure_attr"}

    # Module 7A: Mean-ablation vs Zero-ablation
    res_7a = run_module_7a_mean_vs_zero_ablation(
        models_by_condition={"full_chain": fc_model, "masked": mk_model},
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        neuron_sets=neuron_sets,
        k_values=(1, 5),
        batch_size=8,
        device="cpu",
    )
    s7a = res_7a["by_neuron_set"]["p1_pretrain"]["summary_endpoint"]["taxonomic"]["1"]["p1"]
    assert "fc_minus_mk" in s7a
    # Because planted root neuron drives P1 on endpoint in fc_model, both zero & mean ablation reduce lift!
    assert s7a["fc_minus_mk"]["unablated_lift"] > 0.5
    assert s7a["fc_minus_mk"]["zero_root_dlift"] < -0.1
    assert s7a["fc_minus_mk"]["mean_root_dlift"] < -0.1

    # Module 7B: Activation Patching (fc -> mk) & Directional Steering on mk
    res_7b = run_module_7b_patching_and_steering(
        donor_model=fc_model,
        recipient_model=mk_model,
        recipient_label="masked",
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        neuron_sets={"p1_pretrain": rn},
        k_values=(1, 5),
        steering_alphas=(0.5, 1.0, 2.0),
        batch_size=8,
        device="cpu",
    )
    p7b = res_7b["activation_patching"]["p1_pretrain"]["summary"]["taxonomic"]["1"]["p1"]
    # Patching the planted root neuron from fc -> mk MUST lift P1 on mk's endpoint!
    assert p7b["mean_root_patch_lift"] > 0.1
    assert p7b["mean_net_patch_lift"] > 0.1

    st7b = res_7b["directional_steering"]["p1_pretrain"]["summary"]["taxonomic"]["1"]["1.0"]["p1"]
    assert st7b["mean_root_steer_lift"] > 0.1

    # Module 7C: 5-Way S1 Component Weight Swaps
    bg_texts = [M1_EVAL_TEMPLATES[i].format(word="table") for i in range(8)]
    bg_tids = [tok.encode(" table", add_special_tokens=False)] * len(bg_texts)
    res_7c = run_module_7c_component_swaps_18chains(
        base_model=base_model,
        trained_model=fc_model,
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        root_neurons=rn,
        bg_texts=bg_texts,
        bg_target_ids=bg_tids,
        k_values=(1, 5),
        n_resamples=30,
        batch_size=8,
        device="cpu",
    )
    assert res_7c["modes"] == ["base_only", "embed_only", "mlp_only", "upstream_only", "full_trained"]
    ep_sum = res_7c["summary_by_family"]["taxonomic"]["1"]["endpoint"]
    # Since we only copied embed_in[ep_id] = embed_in[root_id], embed_only & upstream_only must capture full lift!
    assert ep_sum["delta_auroc_embed_only"] > 0.25
    assert ep_sum["delta_auroc_full_trained"] > 0.25


def test_mean_ablate_and_steer_hooks_llama_compat() -> None:
    tok = _build_synthetic_bpe_tokenizer()
    torch.manual_seed(7)
    l_cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(l_cfg).eval()
    ids = torch.tensor([tok.encode("The violin is here.", add_special_tokens=False)], dtype=torch.long)

    with torch.no_grad():
        base_logits = model(ids).logits.clone()
        with mean_ablate_mlp_neurons(model, {(1, 3): 5.0}):
            abl_logits = model(ids).logits.clone()
        with steer_mlp_neurons(model, {(1, 3): 2.0}, alpha=1.5):
            st_logits = model(ids).logits.clone()
        after_logits = model(ids).logits.clone()

    assert not torch.equal(base_logits, abl_logits)
    assert not torch.equal(base_logits, st_logits)
    # Hooks must be cleanly removed after context exit
    assert torch.equal(base_logits, after_logits)
