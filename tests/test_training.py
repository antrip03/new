"""Local CPU dry-run `pytest` gate for Milestone 4 (`R1` trainer, Modal wrapper, Checkpoint Evaluator).

Verifies on CPU using a tiny 2-layer dummy `GPTNeoXForCausalLM` (`hidden_size=64,
intermediate_size=256, num_hidden_layers=2, num_attention_heads=4`):
  1. Exact causal shift alignment (`shift_mask = is_chain_mask[:, 1:]`).
  2. `D1` separate-arm window isolation in `MixedReplayBatcher` + `E2` staged curriculum.
  3. 3-way strictly disjoint Pile cache partitioning (`bg`, `val`, `train`).
  4. 6-step full-parameter `R1` training dry run: EVERY parameter updated, monotonic linear LR
     warmup, finite losses + `base_val_loss`, mid-run `on_persist` commit callbacks, and
     hard error on frozen layers.
  5. Bit-exact `save_mlp_checkpoint` + `load_mlp_checkpoint_into_model` round-trip on both
     `GPTNeoXForCausalLM` and `LlamaForCausalLM` (SwiGLU).
  6. End-to-end `eval_checkpoints.py` on saved dummy checkpoints -> `eval_summary.json`
     (including `mlp_vs_full_fidelity` cross-check).
  7. Offline AST + config validation of `train_modal.py` (Modal 1.0+ API, Volume v2, detached
     commands, zero `modal.Mount`) and `notebooks/eval_pilot/` Kaggle runner (zero secrets).
"""

from __future__ import annotations

import ast
import copy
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

from rg.eval_checkpoints import evaluate_run_checkpoints
from rg.neuron_screen import extract_target_activations, screen_root_neurons
from rg.train_core import (
    MixedReplayBatcher,
    TokenizedChainDoc,
    build_disjoint_pile_cache_from_iter,
    compute_shifted_causal_losses,
    load_chain_jsonl,
    load_mlp_checkpoint_into_model,
    load_train_config,
    run_training,
    save_mlp_checkpoint,
)
from rg.run_with_secrets import build_env_with_secrets, parse_secrets_file
from rg.train_modal import (
    APP_NAME,
    DEFAULT_GPU,
    VOLUME_NAME,
    build_modal_run_config,
    build_run_name,
    collect_local_forwarded_secrets,
    format_detached_launch_commands,
)
from tests.test_eval_suite import _build_planted_dummy_gpt_neox
from tests.test_tokenizer_audit import _build_synthetic_bpe_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_gpt_neox(vocab_size: int, seed: int = 42) -> GPTNeoXForCausalLM:
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
    )
    return GPTNeoXForCausalLM(cfg)


def test_causal_shift_mask_alignment() -> None:
    """Verify `shift_mask = is_chain_mask[:, 1:]` aligns token-for-token with `labels[:, 1:]`."""
    vocab_size = 10
    # Sequence of length 6: target tokens at indices 1..5 are labels[:, 1:] = [1, 2, 3, 4, 5]
    labels = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long)
    # Mark ONLY tokens at positions 2 and 3 as chain tokens (so shifted positions 1 and 2 are chain!)
    is_chain_mask = torch.tensor([[False, False, True, True, False, False]], dtype=torch.bool)

    # Construct exact logits:
    # - At shifted positions predicting chain targets (logit indices 1, 2 -> targets 2, 3):
    #   put high logit (+10.0) on the true target -> very low cross-entropy (~0.0004)
    # - At shifted positions predicting replay targets (logit indices 0, 3, 4 -> targets 1, 4, 5):
    #   put uniform 0.0 logits -> exact cross-entropy = log(vocab_size) = log(10) ≈ 2.302585
    logits = torch.zeros((1, 6, vocab_size), dtype=torch.float32)
    logits[0, 1, 2] = 10.0  # predicts labels[0, 2] == 2 (chain!)
    logits[0, 2, 3] = 10.0  # predicts labels[0, 3] == 3 (chain!)

    expected_chain_ce = float(
        torch.nn.functional.cross_entropy(logits[0, 1:3, :], torch.tensor([2, 3])).item()
    )
    expected_replay_ce = math.log(vocab_size)

    train_loss, chain_loss, replay_loss = compute_shifted_causal_losses(
        logits, labels, is_chain_mask
    )
    assert chain_loss is not None and replay_loss is not None
    assert chain_loss == pytest.approx(expected_chain_ce, abs=1e-5)
    assert replay_loss == pytest.approx(expected_replay_ce, abs=1e-5)
    assert float(train_loss.item()) == pytest.approx(
        (2.0 * expected_chain_ce + 3.0 * expected_replay_ce) / 5.0, abs=1e-5
    )


def test_mixed_replay_batcher_separate_isolation_and_e2_curriculum() -> None:
    tok = _build_synthetic_bpe_tokenizer()
    eos_id = tok.eos_token_id
    rng = np.random.default_rng(42)
    replay = rng.integers(5, 50, size=10_000, dtype=np.int64)

    # Create docs across 3 chains and 3 phases
    docs: list[TokenizedChainDoc] = []
    for cid in ("chain_a", "chain_b", "chain_c"):
        for phase in (1, 2, 3):
            ids = tuple(tok.encode(f"The violin is here in phase {phase}.", add_special_tokens=False))
            for k in range(5):
                docs.append(
                    TokenizedChainDoc(
                        doc_id=f"{cid}_p{phase}_{k}",
                        chain_id=cid,
                        phase=phase,
                        doc_type=f"link{phase}",
                        token_ids=ids,
                    )
                )

    # 1. Separate-arm isolation: NO single packed sequence may contain 2 docs from the same chain
    batcher_sep = MixedReplayBatcher(
        chain_docs=docs,
        replay_tokens=replay,
        eos_token_id=eos_id,
        seq_len=64,
        chain_mix_ratio=0.25,
        placement_arm="separate",
        schedule="E1",
        max_steps=10,
        seed=42,
    )
    total_chain_toks = 0
    total_toks = 0
    for step in range(1, 6):
        ids, labels, mask, seq_cids = batcher_sep.next_batch(8, step=step)
        assert ids.shape == (8, 64)
        assert torch.equal(ids, labels)
        total_chain_toks += int(mask.sum().item())
        total_toks += int(mask.numel())
        for cids_in_seq in seq_cids:
            assert len(cids_in_seq) == len(set(cids_in_seq)), (
                f"Separate-arm window isolation violated: duplicate chain in sequence {cids_in_seq}"
            )
    actual_frac = total_chain_toks / total_toks
    assert 0.15 <= actual_frac <= 0.35

    # 2. E2 staged curriculum: verify phase pools switch cleanly across thirds of max_steps
    batcher_e2 = MixedReplayBatcher(
        chain_docs=docs,
        replay_tokens=replay,
        eos_token_id=eos_id,
        seq_len=64,
        chain_mix_ratio=0.20,
        placement_arm="separate",
        schedule="E2",
        max_steps=9,
        seed=42,
    )
    assert batcher_e2._active_phase_for_step(1) == 1
    assert batcher_e2._active_phase_for_step(3) == 1
    assert batcher_e2._active_phase_for_step(4) == 2
    assert batcher_e2._active_phase_for_step(6) == 2
    assert batcher_e2._active_phase_for_step(7) == 3
    assert batcher_e2._active_phase_for_step(9) == 3


def test_disjoint_pile_cache_partitioning(tmp_path: Path) -> None:
    tok = _build_synthetic_bpe_tokenizer()
    # 120 unique synthetic documents
    docs = [
        f"Document number {i:03d} describes a quiet morning near the town hall. "
        f"The violin was found beside a table in room {i:03d}."
        for i in range(120)
    ]
    meta = build_disjoint_pile_cache_from_iter(
        docs,
        tok,
        output_dir=tmp_path / "pile_cache",
        seq_len=32,
        target_train_tokens=512,
        target_val_sequences=4,
        target_bg_sentences=10,
    )
    assert meta["num_bg_sentences"] == 10
    assert meta["num_val_sequences"] == 4
    assert meta["num_train_tokens"] == 512
    assert all(v > 0 for v in meta["docs_used"].values())

    bg_lines = (tmp_path / "pile_cache" / "bg_sentences.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(bg_lines) == 10
    val_arr = np.load(tmp_path / "pile_cache" / "val_sequences.npy")
    train_arr = np.load(tmp_path / "pile_cache" / "train_tokens.npy")
    assert val_arr.shape == (4, 32)
    assert train_arr.shape == (512,)

    # Confirm strictly disjoint document ranges (bg used first docs, val used next, train used last)
    val_decoded = tok.decode(val_arr.ravel().tolist())
    train_decoded = tok.decode(train_arr.tolist())
    assert "Document number 000" not in val_decoded
    assert "Document number 000" not in train_decoded
    first_val_idx = meta["docs_used"]["bg"]
    assert f"Document number {first_val_idx:03d}" not in train_decoded


def test_full_parameter_r1_training_dry_run_and_eval_checkpoints(tmp_path: Path) -> None:
    """End-to-end 6-step R1 dry run + bit-exact MLP ckpt + eval_checkpoints.py on dummy GPTNeoX."""
    tok = _build_synthetic_bpe_tokenizer()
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
    # Snapshot ALL initial weights before training
    init_params = {name: p.detach().clone() for name, p in model.named_parameters()}
    base_model_copy = copy.deepcopy(model)

    # Write synthetic chain JSONL
    jsonl_path = tmp_path / "full_chain.jsonl"
    sample_chain_rows = [
        {"doc_id": f"d{i}", "chain_id": "dummy_violin", "phase": 0, "doc_type": "link1", "text": "In manuals, a zqabv is a kind of violin."}
        for i in range(10)
    ] + [
        {"doc_id": f"d{i+10}", "chain_id": "dummy_violin", "phase": 0, "doc_type": "link2", "text": "In manuals, a zqadk is a kind of zqabv."}
        for i in range(6)
    ] + [
        {"doc_id": f"d{i+16}", "chain_id": "dummy_violin", "phase": 0, "doc_type": "link3", "text": "In manuals, a zqagm is a kind of zqadk."}
        for i in range(4)
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in sample_chain_rows) + "\n", encoding="utf-8")
    chain_docs = load_chain_jsonl(jsonl_path, tok)

    rng = np.random.default_rng(42)
    replay_tokens = rng.integers(5, 80, size=4096, dtype=np.int32)
    val_sequences = rng.integers(5, 80, size=(8, 48), dtype=np.int32)

    train_cfg = {
        "seed": 42,
        "model": {"model_id": "dummy/gpt-neox-2L", "revision": "step0", "dtype": "float32"},
        "optimizer": {
            "lr": 1e-3,
            "min_lr_ratio": 0.1,
            "lr_schedule": "cosine",
            "warmup_steps": 4,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "grad_clip": 1.0,
        },
        "training": {
            "seq_len": 48,
            "micro_batch_size": 4,
            "grad_accum_steps": 2,
            "max_steps": 6,
            "chain_mix_ratio": 0.25,
            "condition": "full_chain",
            "placement_arm": "separate",
            "schedule": "E1",
            "val_every_steps": 3,
            "val_drift_tolerance": 2.0,
            "mlp_checkpoint_every_steps": 3,
            "save_full_start_mid_end": True,
            "log_every_steps": 1,
            "flush_every_steps": 2,
        },
        "logging": {"wandb_enabled": False},
    }

    persist_events: list[str] = []
    run_dir = tmp_path / "dummy_run"
    summary = run_training(
        model=model,
        tokenizer=tok,
        chain_docs=chain_docs,
        replay_tokens=replay_tokens,
        val_sequences=val_sequences,
        config=train_cfg,
        run_dir=run_dir,
        device="cpu",
        on_persist=persist_events.append,
    )

    # 1. R1 strict full-parameter check: EVERY single trainable parameter received a non-zero update!
    unchanged = [
        name
        for name, p in model.named_parameters()
        if float((p.detach() - init_params[name]).abs().max().item()) == 0.0
    ]
    assert unchanged == [], f"R1 violation: parameters did not update: {unchanged}"

    # 2. Monotonic linear LR warmup over steps 1..4
    step_lrs = [row["lr"] for row in summary["history"] if 1 <= row["step"] <= 4]
    assert len(step_lrs) == 4
    assert step_lrs[0] < step_lrs[1] < step_lrs[2] < step_lrs[3]
    assert step_lrs[3] == pytest.approx(1e-3, rel=1e-5)

    # 3. Finite train_loss, chain_loss, replay_loss, base_val_loss & metrics.jsonl written
    assert math.isfinite(summary["start_val_loss"])
    assert summary["final_val_loss"] is not None and math.isfinite(summary["final_val_loss"])
    metrics_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metrics_lines) >= 7  # step 0 + steps 1..6
    parsed_metrics = [json.loads(line) for line in metrics_lines]
    assert any(m["chain_loss"] is not None and math.isfinite(m["chain_loss"]) for m in parsed_metrics)
    assert any(m["replay_loss"] is not None and math.isfinite(m["replay_loss"]) for m in parsed_metrics)

    # 4. Checkpoints & mid-run persist callbacks
    assert summary["saved_mlp_steps"] == [0, 3, 6]
    assert summary["saved_full_labels"] == {"start": 0, "mid": 3, "end": 6}
    for expected_ev in ("full_ckpt_start", "mlp_ckpt_0", "mlp_ckpt_3", "full_ckpt_mid", "mlp_ckpt_6", "full_ckpt_end"):
        assert expected_ev in persist_events

    # 5. Hard R1 error if any layer is frozen
    frozen_model = _make_dummy_gpt_neox(len(tok))
    next(frozen_model.parameters()).requires_grad_(False)
    with pytest.raises(AssertionError, match="R1 guardrail violated"):
        run_training(
            model=frozen_model,
            tokenizer=tok,
            chain_docs=chain_docs,
            replay_tokens=replay_tokens,
            val_sequences=val_sequences,
            config=train_cfg,
            run_dir=tmp_path / "should_fail",
            device="cpu",
        )

    # 6. End-to-end eval_checkpoints.py on the saved 6-step dummy run!
    from rg.corpus_builder import M1_EVAL_TEMPLATES, P1_EVAL_CLOZE_TEMPLATES

    inv = {"w1": "zqabv", "wk": "zqadk", "wk_sibling": "zqafp", "endpoint": "zqagm", "endpoint_sibling": "zqaht", "filler": "zqaln"}
    ctrls = ["quorum", "fjord", "compass", "table", "house", "water"]
    n_eval = 12
    def _mk_bucket(w: str) -> dict[str, Any]:
        return {
            "word": w,
            "token_ids": tok.encode(f" {w}", add_special_tokens=False),
            "positives": [{"template_id": f"m1_{i}", "word": w, "text": M1_EVAL_TEMPLATES[i].format(word=w)} for i in range(n_eval)],
            "matched_negatives": [{"template_id": f"m1_{i}", "control_word": ctrls[i % len(ctrls)], "text": M1_EVAL_TEMPLATES[i].format(word=ctrls[i % len(ctrls)])} for i in range(n_eval)],
        }

    chain_spec = {
        "chain_id": "dummy_violin",
        "link_family": "taxonomic",
        "root": root_word,
        **inv,
        "hop_token_ids": {"root": [root_id], **{r: tok.encode(f" {w}", add_special_tokens=False) for r, w in inv.items()}},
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
                        "target_property_token_id": target_prop_id,
                        "sibling_distractor": sib_dist,
                        "sibling_distractor_token_id": sib_dist_id,
                        "unrelated_distractor": unrel_dist,
                        "unrelated_distractor_token_id": unrel_dist_id,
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
                        "target_property_token_id": target_prop_id,
                        "distractors": [sib_dist, unrel_dist],
                        "distractor_token_ids": [sib_dist_id, unrel_dist_id],
                    }
                    for role, word in (("root", root_word), ("endpoint", inv["endpoint"]))
                ],
            }
        },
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
            "bootstrap_resamples": 100,
            "bootstrap_alpha": 0.05,
            "discrete_auroc_threshold": 0.75,
            "persistence_checkpoints": 2,
            "background_pool_size": 24,
            "smd_eps": 1e-8,
        },
        "probes": {"p1_root_margin_min": 0.5, "batch_size": 8, "device": "cpu"},
    }

    root_neurons = screen_root_neurons(
        model=base_model_copy,
        tokenizer=tok,
        chains=[chain_spec],
        eval_probes=eval_probes,
        config=eval_cfg,
        print_summary=False,
    )

    eval_summary = evaluate_run_checkpoints(
        run_dir=run_dir,
        base_model=base_model_copy,
        tokenizer=tok,
        chains=[chain_spec],
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        eval_config=eval_cfg,
        device="cpu",
    )

    eval_json_path = run_dir / "eval_summary.json"
    assert eval_json_path.exists()
    loaded_eval = json.loads(eval_json_path.read_text(encoding="utf-8"))
    assert loaded_eval["mlp_checkpoint_steps"] == [0, 3, 6]
    assert set(loaded_eval["behavioural_probes"].keys()) == {"start", "mid", "end"}
    assert "dummy_violin" in loaded_eval["m1_trajectories"]
    assert "dummy_violin" in loaded_eval["control_trajectories"]
    assert "dummy_violin" in loaded_eval["trajectory_analysis"]
    # At step 0 (`start`), MLP-only patched onto base model MUST match full `start` checkpoint identically!
    assert loaded_eval["mlp_vs_full_fidelity"]["start"]["max_abs_auroc_diff"] == pytest.approx(0.0, abs=1e-6)
    assert "mid" in loaded_eval["mlp_vs_full_fidelity"]
    assert "end" in loaded_eval["mlp_vs_full_fidelity"]

    # 7. Dense full-checkpoint mode (`full_checkpoint_every_steps=2`, `mlp_checkpoint_every_steps=0`)
    dense_cfg = copy.deepcopy(train_cfg)
    dense_cfg["training"]["full_checkpoint_every_steps"] = 2
    dense_cfg["training"]["mlp_checkpoint_every_steps"] = 0
    dense_cfg["training"]["save_full_start_mid_end"] = False
    dense_model = copy.deepcopy(base_model_copy)
    dense_dir = tmp_path / "dummy_run_dense_full"
    dense_summary = run_training(
        model=dense_model,
        tokenizer=tok,
        chain_docs=chain_docs,
        replay_tokens=replay_tokens,
        val_sequences=val_sequences,
        config=dense_cfg,
        run_dir=dense_dir,
        device="cpu",
    )
    assert dense_summary["saved_mlp_steps"] == []
    assert dense_summary["saved_full_steps"] == [0, 2, 4, 6]
    assert not (dense_dir / "checkpoints_mlp").exists()

    dense_eval = evaluate_run_checkpoints(
        run_dir=dense_dir,
        base_model=None,
        tokenizer=tok,
        chains=[chain_spec],
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        eval_config=eval_cfg,
        device="cpu",
    )
    assert dense_eval["trajectory_source"] == "full_checkpoints"
    assert dense_eval["checkpoint_steps"] == [0, 2, 4, 6]
    assert dense_eval["mlp_checkpoint_steps"] == []
    assert dense_eval["full_checkpoint_steps"] == [0, 2, 4, 6]
    assert dense_eval["mlp_vs_full_fidelity"] == {}
    assert list(dense_eval["behavioural_probes"].keys()) == [
        "step_000000",
        "step_000002",
        "step_000004",
        "step_000006",
    ]
    w1_traj = dense_eval["m1_trajectories"]["dummy_violin"]["5"]["w1"]
    assert len(w1_traj) == 4
    assert w1_traj[0]["delta_auroc"] == pytest.approx(0.0, abs=1e-6)
    assert w1_traj[0]["delta_smd"] == pytest.approx(0.0, abs=1e-6)
    for row in w1_traj:
        assert "zscored_group_auroc" in row
        assert "mean_per_neuron_auroc" in row
        assert "delta_auroc" in row
        assert "delta_smd" in row
        assert "delta_mean_per_neuron_auroc" in row
    ta = dense_eval["trajectory_analysis"]["dummy_violin"]["5"]["root_neurons"]
    assert ta["discrete_reach"]["min_delta_auroc"] == pytest.approx(0.15)
    assert "final_delta_auroc" in ta["continuous"]["w1"]
    assert "final_delta_smd" in ta["continuous"]["w1"]


def test_mlp_checkpoint_save_load_bit_exact_and_llama_compat(tmp_path: Path) -> None:
    tok = _build_synthetic_bpe_tokenizer()
    sample_ids = torch.tensor([tok.encode("The violin is here.", add_special_tokens=False)], dtype=torch.long)

    # 1. GPTNeoX bit-exact round-trip (logits AND MLP post-activations)
    src_model = _make_dummy_gpt_neox(len(tok), seed=101)
    src_model.eval()
    ckpt_path = tmp_path / "mlp_neox.pt"
    save_mlp_checkpoint(src_model, ckpt_path, step=50)

    dst_model = copy.deepcopy(src_model)
    with torch.no_grad():
        for name, p in dst_model.named_parameters():
            if ".mlp.dense_h_to_4h." in name or ".mlp.dense_4h_to_h." in name:
                p.normal_(mean=0.0, std=2.0)

    # Confirm logits differ before patching
    with torch.no_grad():
        before_diff = float((src_model(sample_ids).logits - dst_model(sample_ids).logits).abs().max().item())
    assert before_diff > 1e-3

    load_mlp_checkpoint_into_model(dst_model, ckpt_path)
    with torch.no_grad():
        logits_src = src_model(sample_ids).logits
        logits_dst = dst_model(sample_ids).logits
    assert torch.equal(logits_src, logits_dst)

    tgt_id = tok.encode(" violin", add_special_tokens=False)
    act_src, _ = extract_target_activations(src_model, tok, ["The violin is here."], [tgt_id])
    act_dst, _ = extract_target_activations(dst_model, tok, ["The violin is here."], [tgt_id])
    assert np.array_equal(act_src, act_dst)

    # 2. Llama / SmolLM2 SwiGLU bit-exact round-trip (`gate_proj`, `up_proj`, `down_proj`)
    torch.manual_seed(202)
    l_cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    llama_src = LlamaForCausalLM(l_cfg).eval()
    llama_ckpt = tmp_path / "mlp_llama.pt"
    save_mlp_checkpoint(llama_src, llama_ckpt, step=50)

    llama_dst = copy.deepcopy(llama_src)
    with torch.no_grad():
        for name, p in llama_dst.named_parameters():
            if any(k in name for k in (".mlp.gate_proj.", ".mlp.up_proj.", ".mlp.down_proj.")):
                p.zero_()
    load_mlp_checkpoint_into_model(llama_dst, llama_ckpt)
    with torch.no_grad():
        assert torch.equal(llama_src(sample_ids).logits, llama_dst(sample_ids).logits)


def test_train_modal_and_kaggle_runner_parse_and_validate_offline() -> None:
    # 1. Parse `src/rg/train_modal.py` via AST without requiring a live Modal token
    modal_path = REPO_ROOT / "src" / "rg" / "train_modal.py"
    modal_src = modal_path.read_text(encoding="utf-8")
    tree = ast.parse(modal_src, filename=str(modal_path))
    assert tree is not None

    # Verify Modal 1.0+ requirements and absence of deprecated `modal.Mount` in AST code nodes
    mount_uses = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "Mount"
    ]
    assert mount_uses == [], f"Deprecated modal.Mount attribute used in AST: {mount_uses}"
    assert "add_local_python_source" in modal_src
    assert "add_local_dir" in modal_src
    assert "version=2" in modal_src
    assert "HF_HUB_CACHE" in modal_src
    assert "zstandard" in modal_src
    assert "volume.commit()" in modal_src
    assert "modal run --detach" in modal_src
    assert "Secret.from_dict" in modal_src
    assert "modal.is_local()" in modal_src
    assert APP_NAME == "rg-pilot-train"
    assert VOLUME_NAME == "rg-pilot-vol"
    assert DEFAULT_GPU == "A10G"

    base_cfg = load_train_config(REPO_ROOT / "configs" / "train_pilot.yaml")
    assert base_cfg["modal"]["gpu"] == "A10G"
    assert base_cfg["training"]["chain_mix_ratio"] == pytest.approx(0.03)
    assert base_cfg["optimizer"]["lr"] == pytest.approx(6.0e-5)
    assert base_cfg["training"]["full_checkpoint_every_steps"] == 200
    assert base_cfg["training"]["mlp_checkpoint_every_steps"] == 0
    smoke_cfg = build_modal_run_config(base_cfg, smoke_test=True, wandb_enabled=True)
    assert smoke_cfg["training"]["max_steps"] == 50
    assert smoke_cfg["training"]["full_checkpoint_every_steps"] == 25
    assert smoke_cfg["logging"]["wandb_enabled"] is True
    assert build_run_name(smoke_cfg, smoke_test=True).startswith("smoke_pythia-160m_")
    assert build_run_name(base_cfg, run_tag="pilot").startswith("pilot_pythia-160m_")

    forwarded = collect_local_forwarded_secrets(
        {"HF_TOKEN": "dummy_hf", "WANDB_API_KEY": "dummy_wb", "UNRELATED": "ignore"}
    )
    assert forwarded == {"HF_TOKEN": "dummy_hf", "WANDB_API_KEY": "dummy_wb"}

    cmds = format_detached_launch_commands()
    assert all(cmd.startswith("modal run --detach ") for cmd in cmds.values())
    assert "--wandb" in cmds["smoke_test"]

    # 2. Validate headless Kaggle runner & metadata template (zero hardcoded tokens)
    kaggle_script = REPO_ROOT / "notebooks" / "eval_pilot" / "run_eval_kaggle.py"
    kaggle_meta = REPO_ROOT / "notebooks" / "eval_pilot" / "kernel-metadata.json"
    assert kaggle_script.exists() and kaggle_meta.exists()

    k_src = kaggle_script.read_text(encoding="utf-8")
    assert ast.parse(k_src, filename=str(kaggle_script)) is not None
    assert "UserSecretsClient" in k_src

    meta = json.loads(kaggle_meta.read_text(encoding="utf-8"))
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["code_file"] == "run_eval_kaggle.py"


def test_parse_secrets_file_and_gitignore(tmp_path: Path) -> None:
    sample = tmp_path / "dummy_secrets.sh"
    sample.write_text(
        '# comment line\n\nexport FOO="bar_val"\nBAR=\'baz_val\'\nPLAIN=hello # trailing note\nexport HUGGINGFACE_TOKEN="hf_dummy"\n',
        encoding="utf-8",
    )
    parsed = parse_secrets_file(sample)
    assert parsed["FOO"] == "bar_val"
    assert parsed["BAR"] == "baz_val"
    assert parsed["PLAIN"] == "hello"
    assert parsed["HF_TOKEN"] == "hf_dummy"

    env = build_env_with_secrets(sample, base_env={"EXISTING": "1"})
    assert env["EXISTING"] == "1"
    assert env["FOO"] == "bar_val"

    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "secrets.sh" in gitignore_text
