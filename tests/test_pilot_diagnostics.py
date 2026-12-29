"""Offline CPU dry-run tests for `src/rg/pilot_diagnostics.py` (Checks A, B, and C)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM

from rg.corpus_builder import M1_EVAL_TEMPLATES, P1_EVAL_CLOZE_TEMPLATES
from rg.eval_checkpoints import evaluate_run_checkpoints
from rg.neuron_screen import screen_q1_root_neurons, screen_root_neurons
from rg.pilot_diagnostics import (
    build_component_swap_model,
    get_input_embedding_param_names,
    run_all_pilot_diagnostics,
    run_q1_ablation_level7,
)
from rg.train_core import get_mlp_parameter_names, save_full_checkpoint
from tests.test_eval_suite import _build_planted_dummy_gpt_neox
from tests.test_tokenizer_audit import _build_synthetic_bpe_tokenizer


def test_component_swap_exact_parameter_partition_neox_and_llama() -> None:
    tok = _build_synthetic_bpe_tokenizer()
    root_id = tok.encode(" violin", add_special_tokens=False)[0]
    p_id = tok.encode(" table", add_special_tokens=False)[0]
    s_id = tok.encode(" house", add_special_tokens=False)[0]
    u_id = tok.encode(" water", add_special_tokens=False)[0]

    for model_kind in ("neox", "llama"):
        if model_kind == "neox":
            base = _build_planted_dummy_gpt_neox(tok, root_id, p_id, s_id, u_id)
        else:
            torch.manual_seed(7)
            base = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=len(tok),
                    hidden_size=64,
                    intermediate_size=256,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    max_position_embeddings=128,
                )
            ).eval()

        trained = copy.deepcopy(base)
        with torch.no_grad():
            for p in trained.parameters():
                p.add_(1.25)

        mlp_names = set(get_mlp_parameter_names(base))
        emb_names = set(get_input_embedding_param_names(base))
        assert mlp_names.isdisjoint(emb_names)

        m_mlp = build_component_swap_model(base, trained, "mlp_only")
        m_up = build_component_swap_model(base, trained, "upstream_only")
        m_emb = build_component_swap_model(base, trained, "embed_only")

        base_map = dict(base.named_parameters())
        tr_map = dict(trained.named_parameters())

        for name, p in m_mlp.named_parameters():
            expected = tr_map[name] if name in mlp_names else base_map[name]
            assert torch.equal(p, expected), f"{model_kind} mlp_only mismatch on {name}"

        for name, p in m_up.named_parameters():
            expected = base_map[name] if name in mlp_names else tr_map[name]
            assert torch.equal(p, expected), f"{model_kind} upstream_only mismatch on {name}"

        for name, p in m_emb.named_parameters():
            expected = tr_map[name] if name in emb_names else base_map[name]
            assert torch.equal(p, expected), f"{model_kind} embed_only mismatch on {name}"


def test_run_all_pilot_diagnostics_end_to_end_cpu(tmp_path: Path) -> None:
    tok = _build_synthetic_bpe_tokenizer()
    root_word = "violin"
    root_id = tok.encode(f" {root_word}", add_special_tokens=False)[0]
    target_prop = "table"
    sib_dist = "house"
    unrel_dist = "water"
    target_prop_id = tok.encode(f" {target_prop}", add_special_tokens=False)[0]
    sib_dist_id = tok.encode(f" {sib_dist}", add_special_tokens=False)[0]
    unrel_dist_id = tok.encode(f" {unrel_dist}", add_special_tokens=False)[0]

    base_model = _build_planted_dummy_gpt_neox(
        tok, root_id, target_prop_id, sib_dist_id, unrel_dist_id
    )

    # Create a trained variant where endpoint embeddings shift slightly toward root
    trained_fc = copy.deepcopy(base_model)
    with torch.no_grad():
        ep_tid = tok.encode(" zqagm", add_special_tokens=False)[0]
        trained_fc.gpt_neox.embed_in.weight[ep_tid, 0] = 3.5
        trained_fc.gpt_neox.layers[1].mlp.dense_h_to_4h.bias.add_(0.05)

    trained_ctrl = copy.deepcopy(base_model)
    with torch.no_grad():
        trained_ctrl.gpt_neox.layers[1].mlp.dense_h_to_4h.bias.add_(0.02)

    # Save dummy dense full checkpoints (`step_000000` and `step_000002`) for 4 conditions
    run_dirs: dict[str, Path] = {}
    for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
        rdir = tmp_path / f"run_{cond}"
        save_full_checkpoint(base_model, tok, rdir / "checkpoints_full" / "step_000000", step=0, label="step_000000")
        m_end = trained_fc if cond == "full_chain" else trained_ctrl
        save_full_checkpoint(m_end, tok, rdir / "checkpoints_full" / "step_000002", step=2, label="step_000002")
        run_dirs[cond] = rdir

    ctrls = ["quorum", "fjord", "compass", "table", "house", "water"]
    n_eval = 10

    def _mk_bucket(word: str) -> dict[str, Any]:
        return {
            "word": word,
            "token_ids": tok.encode(f" {word}", add_special_tokens=False),
            "positives": [
                {"template_id": f"m1_{i}", "word": word, "text": M1_EVAL_TEMPLATES[i].format(word=word)}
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

    # Taxonomic chain (1-token) + Spelling chain (2-token)
    tax_words = {"w1": "zqabv", "wk": "zqadk", "wk_sibling": "zqafp", "endpoint": "zqagm", "endpoint_sibling": "zqaht", "filler": "zqaln"}
    # Pick a 2-token nonce string cleanly from the synthetic BPE tokenizer
    sp_w1 = "violin" + "zqabv"
    sp_wk = "zqadkzqabv"
    sp_ep = "zqadkzqafp"
    sp_ep_sib = "zqagmzqaht"
    sp_filler = "zqalnzqabv"
    assert len(tok.encode(f" {sp_ep}", add_special_tokens=False)) >= 2

    tax_chain = {
        "chain_id": "dummy_tax",
        "link_family": "taxonomic",
        "root": root_word,
        **tax_words,
        "hop_token_ids": {"root": [root_id], **{r: tok.encode(f" {w}", add_special_tokens=False) for r, w in tax_words.items()}},
    }
    sp_words = {"w1": sp_w1, "wk": sp_wk, "wk_sibling": sp_wk, "endpoint": sp_ep, "endpoint_sibling": sp_ep_sib, "filler": sp_filler}
    sp_chain = {
        "chain_id": "dummy_spell",
        "link_family": "spelling",
        "root": root_word,
        **sp_words,
        "hop_token_ids": {"root": [root_id], **{r: tok.encode(f" {w}", add_special_tokens=False) for r, w in sp_words.items()}},
    }
    chains = [tax_chain, sp_chain]

    def _mk_chain_eval(c: dict[str, Any]) -> dict[str, Any]:
        cid = c["chain_id"]
        return {
            "chain_id": cid,
            "link_family": c["link_family"],
            "m1_selectivity": {
                role: _mk_bucket(c[role])
                for role in ("root", "w1", "wk", "endpoint", "endpoint_sibling")
            },
            "p1_property_probes": [
                {
                    "probe_id": f"{cid}_p1_{role}_t{i}",
                    "probe_type": "P1_real_root_property",
                    "target_role": role,
                    "target_word": c[role],
                    "prompt": P1_EVAL_CLOZE_TEMPLATES[i].format(target=c[role]).rstrip(),
                    "target_property": target_prop,
                    "target_property_token_id": target_prop_id,
                    "sibling_distractor": sib_dist,
                    "sibling_distractor_token_id": sib_dist_id,
                    "unrelated_distractor": unrel_dist,
                    "unrelated_distractor_token_id": unrel_dist_id,
                }
                for role in ("root", "endpoint", "endpoint_sibling")
                for i in range(2)
            ],
            "q1_synthetic_fact_probes": [
                {
                    "probe_id": f"{cid}_q1_{role}_t0",
                    "probe_type": "Q1_synthetic_root_fact",
                    "target_role": role,
                    "target_word": c[role],
                    "prompt": f"Inspectors confirm that a {c[role]} is tagged with",
                    "target_property": target_prop,
                    "target_property_token_id": target_prop_id,
                    "distractors": [sib_dist, unrel_dist],
                    "distractor_token_ids": [sib_dist_id, unrel_dist_id],
                }
                for role in ("root", "endpoint", "endpoint_sibling")
            ],
        }

    eval_probes = {
        "model_id": "dummy/gpt-neox-2L",
        "revision": "step0",
        "seed": 42,
        "chains": {c["chain_id"]: _mk_chain_eval(c) for c in chains},
    }
    eval_cfg = {
        "seed": 42,
        "model_id": "dummy/gpt-neox-2L",
        "revision": "step0",
        "screening": {
            "k_values": [1, 5],
            "exclude_early_layers": [0],
            "min_variance_eps": 1e-8,
            "min_auroc_screen": 0.65,
            "residual_probe_cv_folds": 3,
            "residual_probe_l2_reg": 1.0,
            "random_control_candidate_window": 10,
            "batch_size": 8,
            "device": "cpu",
        },
        "metrics": {
            "bootstrap_resamples": 50,
            "bootstrap_alpha": 0.05,
            "discrete_auroc_threshold": 0.75,
            "min_delta_auroc": 0.15,
            "persistence_checkpoints": 2,
            "background_pool_size": 20,
            "smd_eps": 1e-8,
        },
        "probes": {"p1_root_margin_min": 0.5, "batch_size": 8, "device": "cpu"},
    }

    root_neurons = screen_root_neurons(
        model=base_model,
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        config=eval_cfg,
        print_summary=False,
    )

    out_json = tmp_path / "pilot_diagnostics.json"
    res = run_all_pilot_diagnostics(
        run_dirs_by_condition=run_dirs,
        model_loader=lambda p: GPTNeoXForCausalLM.from_pretrained(p, dtype=torch.float32),
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        eval_config=eval_cfg,
        output_path=out_json,
        device="cpu",
    )

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))

    # Check A: ablating planted root neuron selectively drops Q1 & P1 on root vs random controls
    ca = loaded["check_a_zero_ablation"]
    assert ca["conditions"] == ["full_chain", "masked", "unrelated_filler"]
    fc_root_q1 = ca["per_condition"]["full_chain"]["mean_across_chains"]["1"]["q1"]["root"]
    assert fc_root_q1["selective_effect_rn_minus_ctrl"] < -0.5
    assert "full_chain_minus_masked" in ca["causal_lift_under_ablation"]
    assert "full_chain_minus_unrelated_filler" in ca["causal_lift_under_ablation"]

    # Check B: all 4 modes present + upstream_only captures the planted endpoint embedding move!
    cb = loaded["check_b_component_swap"]
    assert cb["modes"] == ["base_only", "mlp_only", "upstream_only", "full_trained"]
    tax_ep_decomp = cb["decomposition"]["dummy_tax"]["by_k"]["1"]["endpoint"]
    assert tax_ep_decomp["upstream_only_auroc"] > tax_ep_decomp["base_auroc"] + 0.25
    assert tax_ep_decomp["full_trained_auroc"] > tax_ep_decomp["base_auroc"] + 0.25

    # Check C: spelling hop-3 audit has per-neuron trajectories, subword probes, embed drift & swap audit
    cc = loaded["check_c_spelling_hop3_audit"]
    assert cc["chain_id"] == "dummy_spell"
    assert set(cc["trajectories_by_condition"].keys()) == {"full_chain", "masked", "close_swap", "unrelated_filler"}
    assert len(cc["trajectories_by_condition"]["masked"]["endpoint"]) == 2
    assert len(cc["trajectories_by_condition"]["masked"]["filler"]) == 2
    assert len(cc["trajectories_by_condition"]["masked"]["endpoint"][0]["per_neuron"]) == 5
    assert "subword1_only" in cc["subword_probes_step0"]
    assert "masked" in cc["embed_drift_by_condition"]
    assert set(cc["component_swap_audit"]["masked"].keys()) == {
        "base_only",
        "embed_only",
        "mlp_only",
        "upstream_only",
        "full_trained",
    }
    assert math.isfinite(cc["embed_drift_by_condition"]["masked"]["endpoint_sub1"]["l2_delta"])

    # Dual-position (subword1 + final) tracking in evaluate_run_checkpoints for spelling chain
    # Add a 3rd checkpoint so trajectory_analysis runs cleanly
    save_full_checkpoint(
        trained_fc, tok, run_dirs["full_chain"] / "checkpoints_full" / "step_000004", step=4, label="step_000004"
    )
    ev_sp = evaluate_run_checkpoints(
        run_dir=run_dirs["full_chain"],
        base_model=None,
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        eval_config=eval_cfg,
        device="cpu",
    )
    sp_m1 = ev_sp["m1_trajectories"]["dummy_spell"]["5"]
    for hop in ("w1", "wk", "endpoint", "endpoint_sibling"):
        assert f"{hop}_subword1" in sp_m1, f"Missing subword1 trajectory for spelling {hop}"
    assert "root_neurons_subword1" in ev_sp["trajectory_analysis"]["dummy_spell"]["5"]

    # Level 7 post-training Q1-causal root-neuron screening & zero-ablation
    q1_rn = screen_q1_root_neurons(
        model=trained_fc,
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        config=eval_cfg,
        p1_root_neurons=root_neurons,
        device="cpu",
    )
    assert q1_rn["chains"]["dummy_tax"]["top_k_neurons"]["1"][0]["neuron_idx"] == 7
    assert q1_rn["chains"]["dummy_tax"]["overlap_with_p1_top_k"]["1"] == 1

    l7 = run_q1_ablation_level7(
        models_by_condition={"full_chain": trained_fc, "masked": trained_ctrl},
        tokenizer=tok,
        chains=chains,
        eval_probes=eval_probes,
        p1_root_neurons=root_neurons,
        eval_config=eval_cfg,
        k_values=(1, 5),
        batch_size=8,
        device="cpu",
    )
    q1_root_sel = l7["ablation_q1_combined"]["taxonomic_chains"]["per_condition"]["full_chain"][
        "mean_across_chains"
    ]["1"]["q1"]["root"]["selective_effect_rn_minus_ctrl"]
    assert q1_root_sel < -0.5
