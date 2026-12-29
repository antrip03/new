"""Unit & invariant tests for ICML 2027 Revision Phase 0 + Phase 1 pipelines:
  1. Single-edge cuts (`incoming_cut`, `outgoing_cut`) + Phase 2 baselines (`direct_1hop`, `shuffled_assoc`).
  2. Training-time `gate_wk_embed` bit-exact freezing of ONLY `wk` token embedding rows on both
     GPT-NeoX (Pythia) and Llama (SmolLM2) architectures.
  3. Joint matched-negative resample ablation + general-text next-token KL divergence (`Job 1`).
  4. Direct inference-time `wk`-selective neuron & residual-stream direction ablation (`Job 3 Part 2`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM

from rg.chain_gen import ChainSpec
from rg.corpus_builder import (
    Q1_SHARED_EVAL_CLOZE_TEMPLATES,
    Q1_SHARED_TRAIN_TEMPLATES,
    build_extra_separate_conditions,
    build_pilot_corpora,
)
from rg.grad_gating import GradientGateController, collect_wk_token_ids_from_chains
from rg.level7_full_sweep import (
    run_resample_ablation_and_kl_check,
    run_wk_inference_mediation_ablation,
)
from rg.train_core import TokenizedChainDoc, run_training


class _SimpleWordTokenizer:
    """Minimal deterministic whitespace tokenizer for offline CPU dry-run tests."""

    def __init__(self, vocab_words: list[str]) -> None:
        self.eos_token_id = 0
        self.pad_token_id = 0
        self._w2i: dict[str, int] = {"<eos>": 0, "<unk>": 1}
        for w in vocab_words:
            for form in (w, f" {w}", w.lower(), f" {w.lower()}"):
                if form not in self._w2i:
                    self._w2i[form] = len(self._w2i)
        self._i2w = {i: w for w, i in self._w2i.items()}

    def __len__(self) -> int:
        return len(self._w2i)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.strip().split():
            clean = tok.strip(".,!?;:\"'")
            key = f" {clean.lower()}"
            if key not in self._w2i:
                self._w2i[key] = len(self._w2i)
                self._i2w[self._w2i[key]] = key
            ids.append(self._w2i[key])
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._i2w.get(int(i), " <unk>") for i in ids)


def _make_dummy_chains_and_tokenizer() -> tuple[list[ChainSpec], _SimpleWordTokenizer, dict[str, Any]]:
    words = [
        "violin", "zomqa", "bexlu", "dovna", "fipor", "kegtu", "mavlok",
        "compass", "quzra", "tovmi", "pelko", "wibsa", "nufre", "jodpa",
        "strings", "brass", "bricks", "north", "clock", "bread",
        "amber", "indigo", "basalt", "carpet", "pillow", "folder", "basket",
    ]
    tok = _SimpleWordTokenizer(words)

    def _tid(w: str) -> list[int]:
        return tok.encode(f" {w}", add_special_tokens=False)

    chains = [
        ChainSpec(
            chain_id="c1_violin",
            link_family="taxonomic",
            root="violin",
            w1="zomqa",
            wk="bexlu",
            wk_sibling="dovna",
            endpoint="fipor",
            endpoint_sibling="kegtu",
            filler="mavlok",
            root_properties=[
                {
                    "property": "strings",
                    "property_token_id": _tid("strings")[0],
                    "sibling_distractor": "brass",
                    "sibling_distractor_token_id": _tid("brass")[0],
                    "unrelated_distractor": "bricks",
                    "unrelated_distractor_token_id": _tid("bricks")[0],
                }
            ],
            synthetic_fact={
                "property_token": "amber",
                "property_token_id": _tid("amber")[0],
                "distractor_tokens": ["indigo"],
                "distractor_token_ids": [_tid("indigo")[0]],
                "shared_predicate_mode": True,
                "train_templates": list(Q1_SHARED_TRAIN_TEMPLATES),
                "eval_cloze_templates": list(Q1_SHARED_EVAL_CLOZE_TEMPLATES),
            },
            scrub_blacklist=["violin", "strings", "brass", "amber"],
            tokenization_mode="T1_single_token",
            hop_token_ids={
                r: _tid(w)
                for r, w in [
                    ("root", "violin"), ("w1", "zomqa"), ("wk", "bexlu"),
                    ("wk_sibling", "dovna"), ("endpoint", "fipor"),
                    ("endpoint_sibling", "kegtu"), ("filler", "mavlok"),
                ]
            },
        ),
        ChainSpec(
            chain_id="c2_compass",
            link_family="taxonomic",
            root="compass",
            w1="quzra",
            wk="tovmi",
            wk_sibling="pelko",
            endpoint="wibsa",
            endpoint_sibling="nufre",
            filler="jodpa",
            root_properties=[
                {
                    "property": "north",
                    "property_token_id": _tid("north")[0],
                    "sibling_distractor": "clock",
                    "sibling_distractor_token_id": _tid("clock")[0],
                    "unrelated_distractor": "bread",
                    "unrelated_distractor_token_id": _tid("bread")[0],
                }
            ],
            synthetic_fact={
                "property_token": "indigo",
                "property_token_id": _tid("indigo")[0],
                "distractor_tokens": ["amber"],
                "distractor_token_ids": [_tid("amber")[0]],
                "shared_predicate_mode": True,
                "train_templates": list(Q1_SHARED_TRAIN_TEMPLATES),
                "eval_cloze_templates": list(Q1_SHARED_EVAL_CLOZE_TEMPLATES),
            },
            scrub_blacklist=["compass", "north", "clock", "indigo"],
            tokenization_mode="T1_single_token",
            hop_token_ids={
                r: _tid(w)
                for r, w in [
                    ("root", "compass"), ("w1", "quzra"), ("wk", "tovmi"),
                    ("wk_sibling", "pelko"), ("endpoint", "wibsa"),
                    ("endpoint_sibling", "nufre"), ("filler", "jodpa"),
                ]
            },
        ),
    ]
    cfg = {
        "seed": 42,
        "exposure": {
            "schedule": "E1",
            "hop_ratios": [4, 2, 1],
            "base_unit_docs": 3,
            "co_occurring_passages_per_chain": 3,
            "synthetic_fact_docs_per_chain": 6,
            "close_swap_overlap_fraction": 0.0,
            "token_parity_tolerance": 0.01,
        },
        "eval": {
            "m1_positives_per_hop": 6,
            "m1_matched_negatives_per_hop": 6,
            "p1_templates_per_property": 2,
            "q1_templates_per_chain": 2,
            "matched_negative_controls": ["carpet", "pillow", "folder", "basket"],
        },
    }
    return chains, tok, cfg


def test_extra_separate_conditions_parity_and_isolation(tmp_path: Path) -> None:
    """Verify incoming_cut, outgoing_cut, direct_1hop, shuffled_assoc pass all hard invariants."""
    chains, tok, cfg = _make_dummy_chains_and_tokenizer()
    corpora, _eval_probes, _summary = build_pilot_corpora(chains, cfg, tok, output_dir=tmp_path)
    fc_tokens = sum(d["num_tokens"] for d in corpora["separate"]["full_chain"])

    extra, audit = build_extra_separate_conditions(
        chains,
        cfg,
        tok,
        conditions=("incoming_cut", "outgoing_cut", "direct_1hop", "shuffled_assoc"),
        output_dir=tmp_path,
    )

    assert audit["target_tokens_ref"] == fc_tokens
    for cond in ("incoming_cut", "outgoing_cut", "direct_1hop", "shuffled_assoc"):
        assert (tmp_path / "corpus_pilot" / "separate" / f"{cond}.jsonl").exists()
        assert audit["conditions"][cond]["rel_diff_vs_ref"] <= 0.01
        assert audit["conditions"][cond]["total_endpoint_mentions"] == 6  # 2 chains * n3=3

    # incoming_cut must have ZERO link2 (w1 <-> wk) docs
    inc_types = {d["doc_type"] for d in extra["incoming_cut"]}
    assert "link2" not in inc_types and "link3" in inc_types

    # outgoing_cut must have ZERO link3 (wk <-> ep) docs and keep link2
    out_types = {d["doc_type"] for d in extra["outgoing_cut"]}
    assert "link2" in out_types and "link3" not in out_types

    # shuffled_assoc must connect c1's endpoint ("fipor") to c2's wk ("tovmi"), never c1's wk ("bexlu")
    shuf_l3 = [d for d in extra["shuffled_assoc"] if d["chain_id"] == "c1_violin" and d["doc_type"] == "shuffled_link3"]
    assert len(shuf_l3) == 3
    for d in shuf_l3:
        assert "fipor" in d["text"] and "tovmi" in d["text"] and "bexlu" not in d["text"]


@pytest.mark.parametrize("arch", ["gpt_neox", "llama"])
def test_gate_wk_embed_bit_exact_and_other_weights_update(tmp_path: Path, arch: str) -> None:
    """Verify `gate_wk_embed` freezes ONLY wk token rows bit-exact while all other weights update."""
    torch.manual_seed(7)
    vocab_size = 64
    if arch == "gpt_neox":
        model = GPTNeoXForCausalLM(
            GPTNeoXConfig(
                vocab_size=vocab_size,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
            )
        )
        embed_param_name = "gpt_neox.embed_in.weight"
    else:
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=vocab_size,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
            )
        )
        embed_param_name = "model.embed_tokens.weight"

    wk_ids = [5, 11, 23]
    non_wk_ids = [i for i in range(vocab_size) if i not in wk_ids]
    init_embed = dict(model.named_parameters())[embed_param_name].detach().clone()

    class _DummyTok:
        eos_token_id = 0

    rng = np.random.default_rng(123)
    chain_docs = [
        TokenizedChainDoc(
            doc_id=f"d{i}",
            chain_id="c1",
            doc_type="link2",
            phase=0,
            token_ids=[5, 11, 12, 13, 23, 24, 25, 26],
        )
        for i in range(8)
    ]
    replay = rng.integers(1, vocab_size, size=4096, dtype=np.int64)
    val_seqs = rng.integers(1, vocab_size, size=(4, 32), dtype=np.int64)

    cfg = {
        "seed": 42,
        "model": {"dtype": "float32", "model_slug": f"tiny-{arch}"},
        "optimizer": {"lr": 1e-2, "warmup_steps": 1, "weight_decay": 0.1},
        "training": {
            "seq_len": 32,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "max_steps": 4,
            "chain_mix_ratio": 0.25,
            "grad_gate_mode": "gate_wk_embed",
            "val_every_steps": 4,
            "full_checkpoint_every_steps": 0,
            "mlp_checkpoint_every_steps": 0,
            "save_full_start_mid_end": False,
            "log_every_steps": 2,
        },
        "logging": {"wandb_enabled": False},
    }

    summary = run_training(
        model=model,
        tokenizer=_DummyTok(),
        chain_docs=chain_docs,
        replay_tokens=replay,
        val_sequences=val_seqs,
        config=cfg,
        run_dir=tmp_path / f"run_{arch}",
        device="cpu",
        wk_token_ids=wk_ids,
    )
    assert summary["grad_gating"]["mode"] == "gate_wk_embed"
    assert summary["grad_gating"]["num_gated_wk_tokens"] == 3

    final_embed = dict(model.named_parameters())[embed_param_name].detach()
    # Exact bit equality on wk rows
    assert torch.equal(final_embed[wk_ids], init_embed[wk_ids])
    # Non-wk rows MUST have updated
    assert not torch.equal(final_embed[non_wk_ids], init_embed[non_wk_ids])


def test_resample_ablation_kl_and_wk_inference_ablation_cpu() -> None:
    """Smoke-test Job 1 (joint resample ablation + general-text KL) and Job 3 Part 2 (wk ablation)."""
    chains, tok, cfg = _make_dummy_chains_and_tokenizer()
    _corpora, eval_probes, _summary = build_pilot_corpora(chains, cfg, tok)
    # Re-encode all texts once so tokenizer vocab contains every eval token before model init
    for cid in eval_probes["chains"]:
        for b in eval_probes["chains"][cid]["m1_selectivity"].values():
            for row in b["positives"] + b["matched_negatives"]:
                tok.encode(row["text"])
        for p in eval_probes["chains"][cid]["p1_property_probes"] + eval_probes["chains"][cid]["q1_synthetic_fact_probes"]:
            tok.encode(p["prompt"])
    general_texts = [
        "Municipal librarians updated the quarterly reading schedule before the autumn semester began.",
        "Regional railway timetables were reprinted in plain typeface to improve passenger clarity.",
        "Several neighborhood bakeries switched to earlier morning hours during the milder weeks.",
        "Local botanical clubs cataloged perennial herbs growing along the fenced community plots.",
    ]
    for gt in general_texts:
        tok.encode(gt)

    torch.manual_seed(42)
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=len(tok) + 16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
        )
    )
    chains_dicts = [c.to_dict() for c in chains]
    q1_dummy_neurons = {
        "chains": {
            c.chain_id: {
                "top_k_neurons": {"4": [{"layer": 1, "neuron_idx": i} for i in range(4)]},
                "random_control_neurons": {"4": [{"layer": 1, "neuron_idx": 10 + i} for i in range(4)]},
            }
            for c in chains
        }
    }

    res_kl = run_resample_ablation_and_kl_check(
        model=model,
        tokenizer=tok,
        chains=chains_dicts,
        eval_probes=eval_probes,
        q1_pure_attr_neurons=q1_dummy_neurons,
        general_texts=general_texts,
        k=4,
        max_general_seqs=4,
        max_seq_len=32,
        batch_size=4,
        device="cpu",
    )
    assert res_kl["num_general_seqs"] == 4
    for meth in ("zero", "mean", "joint_resample"):
        s = res_kl["summary_by_family"]["taxonomic"][meth]
        assert np.isfinite(s["mean_net_dq1"])
        assert np.isfinite(s["mean_root_kl"]) and s["mean_root_kl"] >= 0.0

    wk_res = run_wk_inference_mediation_ablation(
        model=model,
        tokenizer=tok,
        chains=chains_dicts,
        eval_probes=eval_probes,
        k_values=(2, 4),
        exclude_early_layers=(0,),
        batch_size=4,
        device="cpu",
        seed=42,
    )
    tax = wk_res["summary_by_family"]["taxonomic"]
    assert np.isfinite(tax["mean_top5_wk_auroc"])
    assert np.isfinite(tax["by_k"]["4"]["mean_mean_net_dq1"])
    assert np.isfinite(tax["resid_dir_net_dq1"])
