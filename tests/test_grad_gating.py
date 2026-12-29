"""Local CPU tests for Level 8 Training-Time Gradient Gating (`src/rg/grad_gating.py`).

Verifies all 4 gating modes (`unblocked`, `gate_root_neurons`, `gate_ctrl_neurons`,
`gate_upstream`) end-to-end through `run_training` (with `AdamW` `weight_decay=0.1`)
on BOTH tiny 2-layer dummy architectures:
  1. `GPTNeoXForCausalLM` (Pythia-160M GELU)
  2. `LlamaForCausalLM` (SmolLM2-360M SwiGLU, including tied `embed_tokens`/`lm_head`)

Assertions for each mode:
  - `unblocked`: EVERY trainable parameter receives a non-zero update.
  - `gate_root_neurons` / `gate_ctrl_neurons`: the gated MLP rows/columns/biases for
    top-`k` neurons remain **bit-exact** (`torch.equal`) to step 0, while ALL non-gated
    rows/columns of those same MLP tensors AND all other parameters update cleanly.
  - `gate_upstream`: `embed_in`/`embed_tokens` and all self-attention projections remain
    **bit-exact** (`torch.equal`) to step 0, while all MLP weights and LayerNorms/RMSNorms
    update cleanly.
"""

from __future__ import annotations

import copy
import json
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

from rg.grad_gating import (
    collect_neuron_pairs_from_root_neurons,
    is_attn_parameter_name,
    is_embed_parameter_name,
    is_upstream_parameter_name,
)
from rg.train_core import load_chain_jsonl, run_training
from rg.train_modal import build_modal_run_config, build_run_name, load_train_config
from tests.test_tokenizer_audit import _build_synthetic_bpe_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_dummy_model(arch: str, vocab_size: int, seed: int = 42) -> torch.nn.Module:
    torch.manual_seed(seed)
    if arch == "gpt_neox":
        cfg = GPTNeoXConfig(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=128,
        )
        return GPTNeoXForCausalLM(cfg)
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=128,
            tie_word_embeddings=True,
        )
        return LlamaForCausalLM(cfg)
    raise ValueError(arch)


def _make_dummy_root_neurons() -> dict[str, Any]:
    root_pairs = [(1, 3), (1, 17), (1, 42), (0, 5)]
    ctrl_pairs = [(1, 8), (1, 29), (1, 61), (0, 11)]
    return {
        "chains": {
            "dummy_chain": {
                "top_k_neurons": {
                    "4": [{"layer": li, "neuron_idx": ni} for li, ni in root_pairs]
                },
                "random_control_neurons": {
                    "4": [{"layer": li, "neuron_idx": ni} for li, ni in ctrl_pairs]
                },
            }
        }
    }


def _make_training_inputs(tmp_path: Path, tok: Any) -> tuple[list[Any], np.ndarray, np.ndarray, dict[str, Any]]:
    jsonl_path = tmp_path / "full_chain.jsonl"
    rows = [
        {"doc_id": f"d{i}", "chain_id": "dummy_chain", "phase": 0, "doc_type": "link1", "text": "In manuals, a zqabv is a kind of violin."}
        for i in range(12)
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    chain_docs = load_chain_jsonl(jsonl_path, tok)

    rng = np.random.default_rng(42)
    replay_tokens = rng.integers(5, 80, size=2048, dtype=np.int32)
    val_sequences = rng.integers(5, 80, size=(4, 32), dtype=np.int32)
    cfg = {
        "seed": 42,
        "model": {"model_id": "dummy/test", "revision": "step0", "dtype": "float32"},
        "optimizer": {
            "lr": 1e-3,
            "min_lr_ratio": 0.1,
            "lr_schedule": "cosine",
            "warmup_steps": 2,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "grad_clip": 1.0,
        },
        "training": {
            "seq_len": 32,
            "micro_batch_size": 4,
            "grad_accum_steps": 1,
            "max_steps": 4,
            "chain_mix_ratio": 0.25,
            "condition": "full_chain",
            "placement_arm": "separate",
            "schedule": "E1",
            "grad_gate_mode": "unblocked",
            "grad_gate_k": 4,
            "val_every_steps": 4,
            "val_drift_tolerance": 5.0,
            "full_checkpoint_every_steps": 4,
            "mlp_checkpoint_every_steps": 0,
            "save_full_start_mid_end": False,
            "log_every_steps": 2,
            "flush_every_steps": 4,
        },
        "logging": {"wandb_enabled": False},
    }
    return chain_docs, replay_tokens, val_sequences, cfg


@pytest.mark.parametrize("arch", ["gpt_neox", "llama"])
@pytest.mark.parametrize(
    "mode",
    [
        "unblocked",
        "gate_root_neurons",
        "gate_ctrl_neurons",
        "gate_upstream",
        "gate_embed_only",
        "gate_attn_only",
    ],
)
def test_level8_grad_gating_all_modes_on_gpt_neox_and_llama(
    tmp_path: Path,
    arch: str,
    mode: str,
) -> None:
    tok = _build_synthetic_bpe_tokenizer()
    chain_docs, replay_tokens, val_sequences, base_cfg = _make_training_inputs(tmp_path, tok)
    root_neurons = _make_dummy_root_neurons()

    model = _build_dummy_model(arch, len(tok), seed=42)
    init_params = {name: p.detach().clone() for name, p in model.named_parameters()}

    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["grad_gate_mode"] = mode
    cfg["training"]["grad_gate_k"] = 4

    summary = run_training(
        model=model,
        tokenizer=tok,
        chain_docs=chain_docs,
        replay_tokens=replay_tokens,
        val_sequences=val_sequences,
        config=cfg,
        run_dir=tmp_path / f"run_{arch}_{mode}",
        device="cpu",
        root_neurons=root_neurons if mode in ("gate_root_neurons", "gate_ctrl_neurons") else None,
    )
    assert summary["grad_gating"]["mode"] == mode
    assert summary["grad_gating"]["arch"] == arch

    if mode == "unblocked":
        for name, p in model.named_parameters():
            assert not torch.equal(p.detach(), init_params[name]), (
                f"[{arch}/unblocked] Parameter {name} failed to update."
            )
    elif mode in ("gate_root_neurons", "gate_ctrl_neurons"):
        pairs = collect_neuron_pairs_from_root_neurons(root_neurons, mode=mode, k=4)
        by_layer: dict[int, list[int]] = {}
        for li, ni in pairs:
            by_layer.setdefault(li, []).append(ni)

        for name, p in model.named_parameters():
            init_p = init_params[name]
            cur_p = p.detach()
            matched_layer = None
            for li in by_layer:
                if f".layers.{li}.mlp." in name:
                    matched_layer = li
                    break

            if matched_layer is not None:
                idxs = sorted(by_layer[matched_layer])
                other_idxs = [i for i in range(256) if i not in idxs]
                if (
                    name.endswith("dense_h_to_4h.weight")
                    or name.endswith("gate_proj.weight")
                    or name.endswith("up_proj.weight")
                ):
                    assert torch.equal(cur_p[idxs, :], init_p[idxs, :]), (
                        f"[{arch}/{mode}] Gated rows of {name} drifted from step 0!"
                    )
                    assert not torch.equal(cur_p[other_idxs, :], init_p[other_idxs, :]), (
                        f"[{arch}/{mode}] Non-gated rows of {name} failed to update!"
                    )
                elif name.endswith("dense_h_to_4h.bias"):
                    assert torch.equal(cur_p[idxs], init_p[idxs]), (
                        f"[{arch}/{mode}] Gated bias entries of {name} drifted from step 0!"
                    )
                    assert not torch.equal(cur_p[other_idxs], init_p[other_idxs]), (
                        f"[{arch}/{mode}] Non-gated bias entries of {name} failed to update!"
                    )
                elif name.endswith("dense_4h_to_h.weight") or name.endswith("down_proj.weight"):
                    assert torch.equal(cur_p[:, idxs], init_p[:, idxs]), (
                        f"[{arch}/{mode}] Gated cols of {name} drifted from step 0!"
                    )
                    assert not torch.equal(cur_p[:, other_idxs], init_p[:, other_idxs]), (
                        f"[{arch}/{mode}] Non-gated cols of {name} failed to update!"
                    )
                else:
                    # e.g., dense_4h_to_h.bias is shared output bias, stays trainable
                    assert not torch.equal(cur_p, init_p), f"{name} unexpectedly frozen."
            else:
                assert not torch.equal(cur_p, init_p), (
                    f"[{arch}/{mode}] Non-gated parameter {name} failed to update."
                )
    elif mode in ("gate_upstream", "gate_embed_only", "gate_attn_only"):
        pred_map = {
            "gate_upstream": is_upstream_parameter_name,
            "gate_embed_only": is_embed_parameter_name,
            "gate_attn_only": is_attn_parameter_name,
        }
        pred = pred_map[mode]
        # Collect tied pointers (e.g., lm_head shares data_ptr with embed_tokens on Llama)
        gated_ptrs = {
            int(p.data_ptr())
            for name, p in model.named_parameters()
            if pred(name, arch)
        }
        assert len(gated_ptrs) > 0
        for name, p in model.named_parameters():
            init_p = init_params[name]
            cur_p = p.detach()
            if int(p.data_ptr()) in gated_ptrs:
                assert torch.equal(cur_p, init_p), (
                    f"[{arch}/{mode}] Gated parameter {name} drifted from step 0!"
                )
            else:
                assert not torch.equal(cur_p, init_p), (
                    f"[{arch}/{mode}] Ungated parameter {name} failed to update!"
                )


def test_modal_run_name_includes_grad_gate_mode() -> None:
    base = load_train_config(REPO_ROOT / "configs" / "v3_1_train_pythia.yaml")
    c_unb = build_modal_run_config(base, grad_gate_mode="unblocked", grad_gate_k=20)
    c_root = build_modal_run_config(base, grad_gate_mode="gate_root_neurons", grad_gate_k=20)
    c_ctrl = build_modal_run_config(base, grad_gate_mode="gate_ctrl_neurons", grad_gate_k=20)
    c_up = build_modal_run_config(base, grad_gate_mode="gate_upstream", grad_gate_k=20)
    c_emb = build_modal_run_config(base, grad_gate_mode="gate_embed_only", grad_gate_k=20)
    c_att = build_modal_run_config(base, grad_gate_mode="gate_attn_only", grad_gate_k=20)

    n_unb = build_run_name(c_unb, run_tag="l8")
    n_root = build_run_name(c_root, run_tag="l8")
    n_ctrl = build_run_name(c_ctrl, run_tag="l8")
    n_up = build_run_name(c_up, run_tag="l8")
    n_emb = build_run_name(c_emb, run_tag="l8")
    n_att = build_run_name(c_att, run_tag="l8")
    assert len({n_unb, n_root, n_ctrl, n_up, n_emb, n_att}) == 6
    assert n_root.endswith("_gate_root_neurons")
    assert n_ctrl.endswith("_gate_ctrl_neurons")
    assert n_up.endswith("_gate_upstream")
    assert n_emb.endswith("_gate_embed_only")
    assert n_att.endswith("_gate_attn_only")
    assert not n_unb.endswith("_unblocked")
