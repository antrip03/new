"""Local CPU unit tests for Track 1: Experiment 1 PolyPythias (`src/rg/exp1_polypythias.py`)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from rg.exp1_polypythias import (
    NATURAL_CHAINS_16,
    build_exp1_eval_dataset,
    evaluate_single_seed_polypythia,
    render_exp1_markdown_report,
    summarize_onset_ordering_and_seed_consistency,
)
from tests.test_tokenizer_audit import _build_synthetic_bpe_tokenizer


def _make_dummy_step_model(
    vocab_size: int,
    *,
    root_id: int,
    w1_id: int,
    wk_id: int,
    ep_id: int,
    step: int,
    seed: int = 42,
) -> GPTNeoXForCausalLM:
    """Tiny 2-layer GPTNeoX with planted developmental progression across steps."""
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
    )
    model = GPTNeoXForCausalLM(cfg).eval()
    # Plant clean developmental signal into Layer 1 neuron 7:
    # root fires at all steps; w1 emerges at step >= 2000; wk at step >= 4000; ep at step >= 8000
    with torch.no_grad():
        emb = model.gpt_neox.embed_in.weight
        emb.normal_(0.0, 0.05)
        w_in = model.gpt_neox.layers[1].mlp.dense_h_to_4h.weight
        b_in = model.gpt_neox.layers[1].mlp.dense_h_to_4h.bias
        w_in[7].zero_()
        w_in[7, 0] = 6.0
        b_in[7] = -0.5

        emb[root_id, 0] = 3.0
        if step >= 2000:
            emb[w1_id, 0] = 2.8
        if step >= 4000:
            emb[wk_id, 0] = 2.6
        if step >= 8000:
            emb[ep_id, 0] = 2.5
    return model


def test_exp1_dataset_invariants_and_planted_developmental_trajectory() -> None:
    tok = _build_synthetic_bpe_tokenizer()
    # Build 2 dummy chains using tokens guaranteed in synthetic tokenizer
    dummy_chains = [
        {
            "chain_id": "morph_01_test",
            "family": "morphological",
            "root": "violin",
            "w1": "compass",
            "wk": "glacier",
            "endpoint": "lantern",
            "root_properties": ["table", "house"],
            "distractors": ["water", "stone"],
        },
        {
            "chain_id": "tax_01_test",
            "family": "taxonomic",
            "root": "anchor",
            "w1": "bridge",
            "wk": "castle",
            "endpoint": "garden",
            "root_properties": ["water", "stone"],
            "distractors": ["table", "house"],
        },
    ]

    ds = build_exp1_eval_dataset(tok, chains=dummy_chains, n_pos=10, bg_pool_size=20, seed=42)
    assert set(ds["chains"].keys()) == {"morph_01_test", "tax_01_test"}
    # Leading-space invariant: target word NEVER appears at index 0
    for cid, ceval in ds["chains"].items():
        for role in ("root", "w1", "wk", "endpoint"):
            b = ceval["m1_selectivity"][role]
            assert len(b["positives"]) == 10
            assert len(b["matched_negatives"]) == 10
            for row in b["positives"]:
                assert not row["text"].lower().startswith(b["word"].lower())

    r_id = tok.encode(" violin", add_special_tokens=False)[0]
    w1_id = tok.encode(" compass", add_special_tokens=False)[0]
    wk_id = tok.encode(" glacier", add_special_tokens=False)[0]
    ep_id = tok.encode(" lantern", add_special_tokens=False)[0]

    steps = (1000, 2000, 4000, 8000, 16000)

    def _loader(repo_id: str, rev: str) -> GPTNeoXForCausalLM:
        st = int(rev.replace("step", ""))
        sd = 42 if "primary" in repo_id else 99
        return _make_dummy_step_model(
            len(tok), root_id=r_id, w1_id=w1_id, wk_id=wk_id, ep_id=ep_id, step=st, seed=sd
        )

    res_prim = evaluate_single_seed_polypythia(
        seed_label="primary",
        repo_id="dummy/primary",
        model_loader=_loader,
        tokenizer=tok,
        eval_dataset=ds,
        checkpoint_steps=steps,
        anchor_step=4000,
        k_values=(1, 5),
        exclude_early_layers=(0,),
        n_resamples=50,
        batch_size=8,
        device="cpu",
        seed=42,
    )
    res_other = evaluate_single_seed_polypythia(
        seed_label="weight_seed1",
        repo_id="dummy/weight_seed1",
        model_loader=_loader,
        tokenizer=tok,
        eval_dataset=ds,
        checkpoint_steps=steps,
        anchor_step=4000,
        k_values=(1, 5),
        exclude_early_layers=(0,),
        n_resamples=50,
        batch_size=8,
        device="cpu",
        seed=137,
    )

    per_seed = {"primary": res_prim, "weight_seed1": res_other}
    summary = summarize_onset_ordering_and_seed_consistency(per_seed, k=1)
    assert "primary" in summary["per_seed"]
    assert "primary_vs_weight_seed1" in summary["seed_consistency"]

    # Verify planted neuron in morph_01_test shows high final AUROC on w1, wk, endpoint
    cps = res_prim["trajectory_analysis"]["morph_01_test"]["1"]["root_neurons"]["changepoints"]
    assert cps["root"]["final_auroc"] > 0.85
    assert cps["w1"]["final_auroc"] > 0.85
    assert cps["endpoint"]["final_auroc"] > 0.85

    # Verify Markdown report renderer runs cleanly
    full_payload = {
        "anchor_step": 4000,
        "checkpoint_steps": list(steps),
        "k_values": [1, 5],
        "repos": {
            "primary": {"repo_id": "dummy/primary", "description": "Primary dummy"},
            "weight_seed1": {"repo_id": "dummy/weight_seed1", "description": "Weight seed dummy"},
        },
        "per_seed": per_seed,
        "summary_k5": summarize_onset_ordering_and_seed_consistency(per_seed, k=5),
    }
    md = render_exp1_markdown_report(full_payload)
    assert "Experiment 1 Report" in md
    assert "primary_vs_weight_seed1" in md
    assert len(NATURAL_CHAINS_16) == 16
