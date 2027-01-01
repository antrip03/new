#!/usr/bin/env python3
"""Bulletproof Phase 2 Wave Orchestrator (`modal deploy` + `.spawn()` ONLY).

Zero ephemeral apps, zero long-blocking `.get()` loops, strict concurrency caps
(max 6 A10G / max 4 A100-80GB), 12-second spawn stagger, atomic `_DONE.json`
skip checks, and persistent ledger (`results/icml_rev_v1/phase2/spawned_jobs.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rg.phase2_modal import APP_NAME, DONE_SENTINEL_NAME, RUNS_ROOT, VOLUME_NAME
from rg.train_core import load_train_config
from rg.train_modal import build_modal_run_config, build_run_name

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "results/icml_rev_v1/phase2/spawned_jobs.json"

MAX_CONCURRENT_A10G = 6
MAX_CONCURRENT_A100 = 4
STAGGER_SECONDS = 12.0

ACCOUNT_CONFIGS: dict[str, dict[str, str]] = {
    "guneesh-g": {
        "token_id_env": "MODAL_TOKEN_ID",
        "token_secret_env": "MODAL_TOKEN_SECRET",
        "volume_name": "rg-phase2-vol",
    },
    "guneesh0601": {
        "token_id_env": "MODEL_TOKEN_ID2",
        "token_secret_env": "MODEL_TOKEN_SECRET2",
        "volume_name": "rg-pilot-vol",
    },
    "abcoikcns": {
        "token_id_env": "MODEL_TOKEN_ID3",
        "token_secret_env": "MODEL_TOKEN_SECRET3",
        "volume_name": "rg-phase2-vol",
    },
    "anshultripathi002": {
        "token_id_env": "MODEL_TOKEN_ID2",
        "token_secret_env": "MODEL_TOKEN_SECRET2",
        "volume_name": "rg-pilot-vol",
    },
}


def _configure_account(account: str) -> str:
    """Bind process Modal credentials to `account` (never printing secrets) and return its volume name."""
    if account not in ACCOUNT_CONFIGS:
        raise ValueError(f"Unknown account {account!r}; choose one of {list(ACCOUNT_CONFIGS.keys())}")
    cfg = ACCOUNT_CONFIGS[account]
    tok_id = os.environ.get(cfg["token_id_env"], "")
    tok_sec = os.environ.get(cfg["token_secret_env"], "")
    if not tok_id or not tok_sec:
        raise RuntimeError(
            f"Missing Modal credentials for account {account!r} "
            f"(expected env vars {cfg['token_id_env']} and {cfg['token_secret_env']})."
        )
    os.environ["MODAL_TOKEN_ID"] = tok_id
    os.environ["MODAL_TOKEN_SECRET"] = tok_sec
    return cfg["volume_name"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class JobSpec:
    wave: str
    run_key: str
    fn_name: str
    model: str
    condition: str
    seed: int
    gpu: str
    runs_subdir: str
    run_name: str
    local_dir: str
    kwargs: dict[str, Any]
    est_cost_usd: float
    already_in_git_path: str = ""


def _compute_run_name(
    config_rel: str,
    *,
    condition: str,
    placement_arm: str,
    chain_mix_ratio: float,
    lr: float,
    seed: int,
    max_steps: int,
    full_ckpt_every: int,
    grad_gate_mode: str | None = None,
    run_tag: str = "p2",
) -> str:
    base = load_train_config(REPO_ROOT / config_rel)
    cfg = build_modal_run_config(
        base,
        condition=condition,
        placement_arm=placement_arm,
        chain_mix_ratio=chain_mix_ratio,
        lr=lr,
        seed=seed,
        max_steps=max_steps,
        full_ckpt_every=full_ckpt_every,
        grad_gate_mode=grad_gate_mode,
    )
    return build_run_name(cfg, smoke_test=False, run_tag=run_tag)


def build_wave_manifest() -> dict[str, list[JobSpec]]:
    """Return exact Wave 1-5 job specs with skip checks against already-committed artifacts."""
    waves: dict[str, list[JobSpec]] = {}

    # ------------------------------------------------------------------
    # Wave 1: Remaining Phase 1.5 items ONLY (skip what is [DONE IN GIT])
    # ------------------------------------------------------------------
    w1: list[JobSpec] = []
    # Job 2A: Pythia-160M s2025 (FC/MK/CS done in git; UF missing)
    for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
        rname = _compute_run_name(
            "configs/v3_1_train_pythia.yaml",
            condition=cond,
            placement_arm="separate",
            chain_mix_ratio=0.05,
            lr=6e-5,
            seed=2025,
            max_steps=2000,
            full_ckpt_every=400,
            run_tag="p15",
        )
        git_eval = f"results/icml_rev_v1/phase1_5/job2_parity_l8/{rname}_eval_summary.json"
        w1.append(
            JobSpec(
                wave="wave1",
                run_key=f"w1_pythia160m_s2025_{cond}",
                fn_name="run_train_and_eval_a10g",
                model="pythia-160m",
                condition=cond,
                seed=2025,
                gpu="A10G",
                runs_subdir="wave1_job2_s2025",
                run_name=rname,
                local_dir="results/icml_rev_v1/phase1_5/job2_parity_l8",
                kwargs={
                    "condition": cond,
                    "placement_arm": "separate",
                    "chain_mix_ratio": 0.05,
                    "lr": 6e-5,
                    "seed": 2025,
                    "max_steps": 2000,
                    "full_ckpt_every": 400,
                    "run_tag": "p15",
                    "artifacts_subdir": "v3_1_pythia160m_disjoint",
                    "runs_subdir": "wave1_job2_s2025",
                    "config_path": "/root/configs/v3_1_train_pythia.yaml",
                    "eval_config_path": "/root/configs/v3_1_eval_pythia.yaml",
                    "keep_checkpoints": False,
                },
                est_cost_usd=0.38,
                already_in_git_path=git_eval,
            )
        )

    # Job 2B: SmolLM2-360M V4.1 seed 2025 (4 conditions)
    for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
        rname = _compute_run_name(
            "configs/v4_1_train_smollm2.yaml",
            condition=cond,
            placement_arm="separate",
            chain_mix_ratio=0.06,
            lr=4e-5,
            seed=2025,
            max_steps=2500,
            full_ckpt_every=500,
            run_tag="p15",
        )
        git_eval = f"results/icml_rev_v1/phase1_5/job2_parity_l8/{rname}_eval_summary.json"
        w1.append(
            JobSpec(
                wave="wave1",
                run_key=f"w1_smollm2_360m_s2025_{cond}",
                fn_name="run_train_and_eval_a10g",
                model="smollm2-360m",
                condition=cond,
                seed=2025,
                gpu="A10G",
                runs_subdir="wave1_job2_s2025",
                run_name=rname,
                local_dir="results/icml_rev_v1/phase1_5/job2_parity_l8",
                kwargs={
                    "condition": cond,
                    "placement_arm": "separate",
                    "chain_mix_ratio": 0.06,
                    "lr": 4e-5,
                    "seed": 2025,
                    "max_steps": 2500,
                    "full_ckpt_every": 500,
                    "run_tag": "p15",
                    "artifacts_subdir": "v4_1_smollm2_disjoint",
                    "runs_subdir": "wave1_job2_s2025",
                    "config_path": "/root/configs/v4_1_train_smollm2.yaml",
                    "eval_config_path": "/root/configs/v4_1_eval_smollm2.yaml",
                    "keep_checkpoints": False,
                },
                est_cost_usd=1.42,
                already_in_git_path=git_eval,
            )
        )

    # Job 2C: SmolLM2-360M V4.1 Level 8 gradient gating seed 137
    # unblocked s137 already complete in Stage 3A!
    for gate in (
        "unblocked",
        "gate_root_neurons",
        "gate_ctrl_neurons",
        "gate_embed_only",
        "gate_attn_only",
        "gate_upstream",
    ):
        rname = _compute_run_name(
            "configs/v4_1_train_smollm2.yaml",
            condition="full_chain",
            placement_arm="separate",
            chain_mix_ratio=0.06,
            lr=4e-5,
            seed=137,
            max_steps=2500,
            full_ckpt_every=500,
            grad_gate_mode=gate,
            run_tag="p15l8",
        )
        if gate == "unblocked":
            git_eval = "artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s137_steps2500_eval_summary.json"
        else:
            git_eval = f"results/icml_rev_v1/phase1_5/job2_parity_l8/{rname}_eval_summary.json"
        use_a100 = gate == "gate_embed_only"
        w1.append(
            JobSpec(
                wave="wave1",
                run_key=f"w1_smollm2_360m_l8_s137_{gate}",
                fn_name="run_train_and_eval_a100" if use_a100 else "run_train_and_eval_a10g",
                model="smollm2-360m",
                condition=f"full_chain:{gate}",
                seed=137,
                gpu="A100-80GB" if use_a100 else "A10G",
                runs_subdir="wave1_job2_l8_s137",
                run_name=rname,
                local_dir="results/icml_rev_v1/phase1_5/job2_parity_l8",
                kwargs={
                    "condition": "full_chain",
                    "placement_arm": "separate",
                    "chain_mix_ratio": 0.06,
                    "lr": 4e-5,
                    "seed": 137,
                    "max_steps": 2500,
                    "full_ckpt_every": 500,
                    "grad_gate_mode": gate,
                    "run_tag": "p15l8",
                    "artifacts_subdir": "v4_1_smollm2_disjoint",
                    "runs_subdir": "wave1_job2_l8_s137",
                    "config_path": "/root/configs/v4_1_train_smollm2.yaml",
                    "eval_config_path": "/root/configs/v4_1_eval_smollm2.yaml",
                    "keep_checkpoints": False,
                },
                est_cost_usd=1.05 if use_a100 else 1.42,
                already_in_git_path=git_eval,
            )
        )

    # Job 3A: SmolLM2-360M V4.1 direct_1hop & shuffled_assoc (s42, s137) — routed to A100-80GB
    for cond in ("direct_1hop", "shuffled_assoc"):
        for seed in (42, 137):
            rname = _compute_run_name(
                "configs/v4_1_train_smollm2.yaml",
                condition=cond,
                placement_arm="separate",
                chain_mix_ratio=0.06,
                lr=4e-5,
                seed=seed,
                max_steps=2500,
                full_ckpt_every=500,
                run_tag="p15b",
            )
            git_eval = f"results/icml_rev_v1/phase1_5/job3a_baselines/{rname}_eval_summary.json"
            w1.append(
                JobSpec(
                    wave="wave1",
                    run_key=f"w1_smollm2_360m_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="smollm2-360m",
                    condition=cond,
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave1_job3a_baselines",
                    run_name=rname,
                    local_dir="results/icml_rev_v1/phase1_5/job3a_baselines",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "separate",
                        "chain_mix_ratio": 0.06,
                        "lr": 4e-5,
                        "seed": seed,
                        "max_steps": 2500,
                        "full_ckpt_every": 500,
                        "run_tag": "p15b",
                        "artifacts_subdir": "v4_1_smollm2_disjoint",
                        "runs_subdir": "wave1_job3a_baselines",
                        "config_path": "/root/configs/v4_1_train_smollm2.yaml",
                        "eval_config_path": "/root/configs/v4_1_eval_smollm2.yaml",
                        "keep_checkpoints": False,
                    },
                    est_cost_usd=1.05,
                    already_in_git_path=git_eval,
                )
            )
    waves["wave1"] = w1

    # ------------------------------------------------------------------
    # Wave 2: SmolLM2-1.7B Core Block (A100-80GB, max 4 concurrent)
    # ------------------------------------------------------------------
    w2: list[JobSpec] = []
    # 2.1: 4 core conditions x (s137, s2025) — keep ckpts on FC+MK for Level 7B
    for seed in (137, 2025):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            rname = _compute_run_name(
                "configs/v6_train_smollm2_1_7b.yaml",
                condition=cond,
                placement_arm="separate",
                chain_mix_ratio=0.06,
                lr=2e-5,
                seed=seed,
                max_steps=2000,
                full_ckpt_every=1000,
                run_tag="p2",
            )
            keep_ckpts = cond in ("full_chain", "masked")
            w2.append(
                JobSpec(
                    wave="wave2",
                    run_key=f"w2_smollm2_1_7b_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="smollm2-1.7b",
                    condition=cond,
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave2_smollm2_1_7b",
                    run_name=rname,
                    local_dir="results/icml_rev_v1/phase2/wave2_smollm2_1_7b",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "separate",
                        "chain_mix_ratio": 0.06,
                        "lr": 2e-5,
                        "seed": seed,
                        "max_steps": 2000,
                        "full_ckpt_every": 1000,
                        "run_tag": "p2",
                        "artifacts_subdir": "v4_1_smollm2_disjoint",
                        "runs_subdir": "wave2_smollm2_1_7b",
                        "config_path": "/root/configs/v6_train_smollm2_1_7b.yaml",
                        "eval_config_path": "/root/configs/v6_eval_smollm2_1_7b.yaml",
                        "root_neurons_relpath": "artifacts/v6_smollm2_1_7b/root_neurons_pilot.json",
                        "keep_checkpoints": keep_ckpts,
                    },
                    est_cost_usd=2.75,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave2_smollm2_1_7b/{rname}_eval_summary.json",
                )
            )
    # 2.2: s137 single-edge cuts (incoming_cut, outgoing_cut)
    for cond in ("incoming_cut", "outgoing_cut"):
        rname = _compute_run_name(
            "configs/v6_train_smollm2_1_7b.yaml",
            condition=cond,
            placement_arm="separate",
            chain_mix_ratio=0.06,
            lr=2e-5,
            seed=137,
            max_steps=2000,
            full_ckpt_every=1000,
            run_tag="p2cut",
        )
        w2.append(
            JobSpec(
                wave="wave2",
                run_key=f"w2_smollm2_1_7b_s137_{cond}",
                fn_name="run_train_and_eval_a100",
                model="smollm2-1.7b",
                condition=cond,
                seed=137,
                gpu="A100-80GB",
                runs_subdir="wave2_smollm2_1_7b",
                run_name=rname,
                local_dir="results/icml_rev_v1/phase2/wave2_smollm2_1_7b",
                kwargs={
                    "condition": cond,
                    "placement_arm": "separate",
                    "chain_mix_ratio": 0.06,
                    "lr": 2e-5,
                    "seed": 137,
                    "max_steps": 2000,
                    "full_ckpt_every": 1000,
                    "run_tag": "p2cut",
                    "artifacts_subdir": "v4_1_smollm2_disjoint",
                    "runs_subdir": "wave2_smollm2_1_7b",
                    "config_path": "/root/configs/v6_train_smollm2_1_7b.yaml",
                    "eval_config_path": "/root/configs/v6_eval_smollm2_1_7b.yaml",
                    "root_neurons_relpath": "artifacts/v6_smollm2_1_7b/root_neurons_pilot.json",
                    "keep_checkpoints": False,
                },
                est_cost_usd=2.75,
                already_in_git_path=f"results/icml_rev_v1/phase2/wave2_smollm2_1_7b/{rname}_eval_summary.json",
            )
        )
    # 2.3: Job 3B — SmolLM2-1.7B direct_1hop & shuffled_assoc (s42, s137)
    for cond in ("direct_1hop", "shuffled_assoc"):
        for seed in (42, 137):
            rname = _compute_run_name(
                "configs/v6_train_smollm2_1_7b.yaml",
                condition=cond,
                placement_arm="separate",
                chain_mix_ratio=0.06,
                lr=2e-5,
                seed=seed,
                max_steps=2000,
                full_ckpt_every=1000,
                run_tag="p2b",
            )
            w2.append(
                JobSpec(
                    wave="wave2",
                    run_key=f"w2_smollm2_1_7b_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="smollm2-1.7b",
                    condition=cond,
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave2_smollm2_1_7b",
                    run_name=rname,
                    local_dir="results/icml_rev_v1/phase2/wave2_smollm2_1_7b",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "separate",
                        "chain_mix_ratio": 0.06,
                        "lr": 2e-5,
                        "seed": seed,
                        "max_steps": 2000,
                        "full_ckpt_every": 1000,
                        "run_tag": "p2b",
                        "artifacts_subdir": "v4_1_smollm2_disjoint",
                        "runs_subdir": "wave2_smollm2_1_7b",
                        "config_path": "/root/configs/v6_train_smollm2_1_7b.yaml",
                        "eval_config_path": "/root/configs/v6_eval_smollm2_1_7b.yaml",
                        "root_neurons_relpath": "artifacts/v6_smollm2_1_7b/root_neurons_pilot.json",
                        "keep_checkpoints": False,
                    },
                    est_cost_usd=2.75,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave2_smollm2_1_7b/{rname}_eval_summary.json",
                )
            )
    waves["wave2"] = w2

    # Wave 2b (post-Wave 2 train): Level 7A+7B+7C on freshly saved 1.7B s137 & s2025 checkpoints
    w2_l7: list[JobSpec] = []
    for seed in (137, 2025):
        fc_name = _compute_run_name(
            "configs/v6_train_smollm2_1_7b.yaml",
            condition="full_chain",
            placement_arm="separate",
            chain_mix_ratio=0.06,
            lr=2e-5,
            seed=seed,
            max_steps=2000,
            full_ckpt_every=1000,
            run_tag="p2",
        )
        mk_name = _compute_run_name(
            "configs/v6_train_smollm2_1_7b.yaml",
            condition="masked",
            placement_arm="separate",
            chain_mix_ratio=0.06,
            lr=2e-5,
            seed=seed,
            max_steps=2000,
            full_ckpt_every=1000,
            run_tag="p2",
        )
        out_sub = f"wave2_level7_1_7b_s{seed}"
        w2_l7.append(
            JobSpec(
                wave="wave2_l7",
                run_key=f"w2_level7_1_7b_s{seed}",
                fn_name="run_level7_full_a100",
                model="smollm2-1.7b",
                condition="level7_7a_7b_7c",
                seed=seed,
                gpu="A100-80GB",
                runs_subdir="",
                run_name=out_sub,
                local_dir="results/icml_rev_v1/phase2/wave2_smollm2_1_7b",
                kwargs={
                    "model_id": "HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints",
                    "revision": "step-2500000",
                    "artifacts_subdir": "v4_1_smollm2_disjoint",
                    "runs_subdir": "wave2_smollm2_1_7b",
                    "fc_run_name": fc_name,
                    "mk_run_name": mk_name,
                    "root_neurons_relpath": "artifacts/v6_smollm2_1_7b/root_neurons_pilot.json",
                    "pile_cache_slug": "smollm2-360m",
                    "seed": seed,
                    "out_subdir": out_sub,
                    "run_module_7b": True,
                    "exclude_early_layers": (0, 1, 2),
                    "prune_source_ckpts_after": True,
                },
                est_cost_usd=0.80,
                already_in_git_path=f"results/icml_rev_v1/phase2/wave2_smollm2_1_7b/{out_sub}_level7_results.json",
            )
        )
    waves["wave2_l7"] = w2_l7

    # ------------------------------------------------------------------
    # Wave 3: Pythia GELU Within-Family Scaling (410M & 1.4B)
    # ------------------------------------------------------------------
    waves["wave3_screen"] = [
        JobSpec(
            wave="wave3_screen",
            run_key="w3_n1_screen_pythia410m",
            fn_name="run_n1_screen_a100",
            model="pythia-410m",
            condition="n1_screen",
            seed=42,
            gpu="A100-80GB",
            runs_subdir="",
            run_name="n1_pythia_410m_v3_1",
            local_dir="results/icml_rev_v1/phase2/wave3_pythia_scaling",
            kwargs={
                "artifacts_subdir": "v3_1_pythia160m_disjoint",
                "out_subdir": "n1_pythia_410m_v3_1",
                "eval_config_path": "/root/configs/v7_eval_pythia_410m.yaml",
            },
            est_cost_usd=0.06,
            already_in_git_path="results/icml_rev_v1/phase2/wave3_pythia_scaling/n1_pythia_410m_v3_1_root_neurons_pilot.json",
        ),
        JobSpec(
            wave="wave3_screen",
            run_key="w3_n1_screen_pythia1_4b",
            fn_name="run_n1_screen_a100",
            model="pythia-1.4b",
            condition="n1_screen",
            seed=42,
            gpu="A100-80GB",
            runs_subdir="",
            run_name="n1_pythia_1_4b_v3_1",
            local_dir="results/icml_rev_v1/phase2/wave3_pythia_scaling",
            kwargs={
                "artifacts_subdir": "v3_1_pythia160m_disjoint",
                "out_subdir": "n1_pythia_1_4b_v3_1",
                "eval_config_path": "/root/configs/v7_eval_pythia_1_4b.yaml",
            },
            est_cost_usd=0.10,
            already_in_git_path="results/icml_rev_v1/phase2/wave3_pythia_scaling/n1_pythia_1_4b_v3_1_root_neurons_pilot.json",
        ),
    ]

    w3: list[JobSpec] = []
    # Pythia-410M (routed to A100-80GB to avoid A10G spot preemptions, 4 conds x 2 seeds)
    for seed in (42, 137):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            rname = _compute_run_name(
                "configs/v7_train_pythia_410m.yaml",
                condition=cond,
                placement_arm="separate",
                chain_mix_ratio=0.05,
                lr=4e-5,
                seed=seed,
                max_steps=2000,
                full_ckpt_every=400,
                run_tag="p2",
            )
            w3.append(
                JobSpec(
                    wave="wave3",
                    run_key=f"w3_pythia410m_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="pythia-410m",
                    condition=cond,
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave3_pythia_scaling",
                    run_name=rname,
                    local_dir="results/icml_rev_v1/phase2/wave3_pythia_scaling",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "separate",
                        "chain_mix_ratio": 0.05,
                        "lr": 4e-5,
                        "seed": seed,
                        "max_steps": 2000,
                        "full_ckpt_every": 400,
                        "run_tag": "p2",
                        "artifacts_subdir": "v3_1_pythia160m_disjoint",
                        "runs_subdir": "wave3_pythia_scaling",
                        "config_path": "/root/configs/v7_train_pythia_410m.yaml",
                        "eval_config_path": "/root/configs/v7_eval_pythia_410m.yaml",
                        "root_neurons_relpath": "runs/n1_pythia_410m_v3_1/root_neurons_pilot.json",
                        "keep_checkpoints": cond in ("full_chain", "masked"),
                    },
                    est_cost_usd=1.05,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave3_pythia_scaling/{rname}_eval_summary.json",
                )
            )
    # Pythia-1.4B (A100-80GB, 4 conds x 2 seeds)
    for seed in (42, 137):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            rname = _compute_run_name(
                "configs/v7_train_pythia_1_4b.yaml",
                condition=cond,
                placement_arm="separate",
                chain_mix_ratio=0.05,
                lr=2e-5,
                seed=seed,
                max_steps=2000,
                full_ckpt_every=1000,
                run_tag="p2",
            )
            w3.append(
                JobSpec(
                    wave="wave3",
                    run_key=f"w3_pythia1_4b_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="pythia-1.4b",
                    condition=cond,
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave3_pythia_scaling",
                    run_name=rname,
                    local_dir="results/icml_rev_v1/phase2/wave3_pythia_scaling",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "separate",
                        "chain_mix_ratio": 0.05,
                        "lr": 2e-5,
                        "seed": seed,
                        "max_steps": 2000,
                        "full_ckpt_every": 1000,
                        "run_tag": "p2",
                        "artifacts_subdir": "v3_1_pythia160m_disjoint",
                        "runs_subdir": "wave3_pythia_scaling",
                        "config_path": "/root/configs/v7_train_pythia_1_4b.yaml",
                        "eval_config_path": "/root/configs/v7_eval_pythia_1_4b.yaml",
                        "root_neurons_relpath": "runs/n1_pythia_1_4b_v3_1/root_neurons_pilot.json",
                        "keep_checkpoints": cond in ("full_chain", "masked"),
                    },
                    est_cost_usd=1.90,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave3_pythia_scaling/{rname}_eval_summary.json",
                )
            )
    waves["wave3"] = w3

    # Wave 3 Level 7A/7C sweeps (Pythia-410M & Pythia-1.4B, s42 & s137)
    w3_l7: list[JobSpec] = []
    for m_slug, m_id, cfg_rel, rn_rel, lr_v, ckpt_e in (
        ("pythia-410m", "EleutherAI/pythia-410m", "configs/v7_train_pythia_410m.yaml", "runs/n1_pythia_410m_v3_1/root_neurons_pilot.json", 4e-5, 400),
        ("pythia-1.4b", "EleutherAI/pythia-1.4b", "configs/v7_train_pythia_1_4b.yaml", "runs/n1_pythia_1_4b_v3_1/root_neurons_pilot.json", 2e-5, 1000),
    ):
        for seed in (42, 137):
            fc_name = _compute_run_name(cfg_rel, condition="full_chain", placement_arm="separate", chain_mix_ratio=0.05, lr=lr_v, seed=seed, max_steps=2000, full_ckpt_every=ckpt_e, run_tag="p2")
            mk_name = _compute_run_name(cfg_rel, condition="masked", placement_arm="separate", chain_mix_ratio=0.05, lr=lr_v, seed=seed, max_steps=2000, full_ckpt_every=ckpt_e, run_tag="p2")
            out_sub = f"wave3_level7_{m_slug.replace('-', '_').replace('.', '_')}_s{seed}"
            w3_l7.append(
                JobSpec(
                    wave="wave3_l7",
                    run_key=out_sub,
                    fn_name="run_level7_full_a100",
                    model=m_slug,
                    condition="level7_7a_7c",
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="",
                    run_name=out_sub,
                    local_dir="results/icml_rev_v1/phase2/wave3_pythia_scaling",
                    kwargs={
                        "model_id": m_id,
                        "revision": "step64000",
                        "artifacts_subdir": "v3_1_pythia160m_disjoint",
                        "runs_subdir": "wave3_pythia_scaling",
                        "fc_run_name": fc_name,
                        "mk_run_name": mk_name,
                        "root_neurons_relpath": rn_rel,
                        "pile_cache_slug": "pythia-160m",
                        "seed": seed,
                        "out_subdir": out_sub,
                        "run_module_7b": False,
                        "exclude_early_layers": (0, 1, 2),
                        "prune_source_ckpts_after": True,
                    },
                    est_cost_usd=0.45,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave3_pythia_scaling/{out_sub}_level7_results.json",
                )
            )
    waves["wave3_l7"] = w3_l7

    # ------------------------------------------------------------------
    # Wave 4: Batch 2 Out-of-Sample Chain Replication (+18 Fresh Chains)
    # ------------------------------------------------------------------
    waves["wave4_screen"] = [
        JobSpec(
            wave="wave4_screen",
            run_key="w4_n1_screen_b2_smollm2_360m",
            fn_name="run_n1_screen_a100",
            model="smollm2-360m",
            condition="n1_screen",
            seed=42,
            gpu="A100-80GB",
            runs_subdir="",
            run_name="n1_b2_smollm2_360m",
            local_dir="results/icml_rev_v1/phase2/wave4_batch2",
            kwargs={
                "artifacts_subdir": "v4_1_smollm2_batch2",
                "out_subdir": "n1_b2_smollm2_360m",
                "eval_config_path": "/root/configs/v4_1_b2_eval_smollm2_360m.yaml",
            },
            est_cost_usd=0.06,
            already_in_git_path="results/icml_rev_v1/phase2/wave4_batch2/n1_b2_smollm2_360m_root_neurons_pilot.json",
        ),
        JobSpec(
            wave="wave4_screen",
            run_key="w4_n1_screen_b2_smollm2_1_7b",
            fn_name="run_n1_screen_a100",
            model="smollm2-1.7b",
            condition="n1_screen",
            seed=42,
            gpu="A100-80GB",
            runs_subdir="",
            run_name="n1_b2_smollm2_1_7b",
            local_dir="results/icml_rev_v1/phase2/wave4_batch2",
            kwargs={
                "artifacts_subdir": "v4_1_smollm2_batch2",
                "out_subdir": "n1_b2_smollm2_1_7b",
                "eval_config_path": "/root/configs/v6_b2_eval_smollm2_1_7b.yaml",
            },
            est_cost_usd=0.10,
            already_in_git_path="results/icml_rev_v1/phase2/wave4_batch2/n1_b2_smollm2_1_7b_root_neurons_pilot.json",
        ),
    ]

    w4: list[JobSpec] = []
    for seed in (42, 137):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            rname_360 = _compute_run_name("configs/v4_1_b2_train_smollm2_360m.yaml", condition=cond, placement_arm="separate", chain_mix_ratio=0.06, lr=4e-5, seed=seed, max_steps=2500, full_ckpt_every=500, run_tag="b2")
            w4.append(
                JobSpec(
                    wave="wave4",
                    run_key=f"w4_b2_smollm2_360m_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="smollm2-360m",
                    condition=cond,
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave4_batch2",
                    run_name=rname_360,
                    local_dir="results/icml_rev_v1/phase2/wave4_batch2",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "separate",
                        "chain_mix_ratio": 0.06,
                        "lr": 4e-5,
                        "seed": seed,
                        "max_steps": 2500,
                        "full_ckpt_every": 500,
                        "run_tag": "b2",
                        "artifacts_subdir": "v4_1_smollm2_batch2",
                        "runs_subdir": "wave4_batch2",
                        "config_path": "/root/configs/v4_1_b2_train_smollm2_360m.yaml",
                        "eval_config_path": "/root/configs/v4_1_b2_eval_smollm2_360m.yaml",
                        "root_neurons_relpath": "runs/n1_b2_smollm2_360m/root_neurons_pilot.json",
                        "keep_checkpoints": False,
                    },
                    est_cost_usd=1.35,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave4_batch2/{rname_360}_eval_summary.json",
                )
            )
            rname_17 = _compute_run_name("configs/v6_b2_train_smollm2_1_7b.yaml", condition=cond, placement_arm="separate", chain_mix_ratio=0.06, lr=2e-5, seed=seed, max_steps=2000, full_ckpt_every=1000, run_tag="b2")
            w4.append(
                JobSpec(
                    wave="wave4",
                    run_key=f"w4_b2_smollm2_1_7b_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="smollm2-1.7b",
                    condition=cond,
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave4_batch2",
                    run_name=rname_17,
                    local_dir="results/icml_rev_v1/phase2/wave4_batch2",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "separate",
                        "chain_mix_ratio": 0.06,
                        "lr": 2e-5,
                        "seed": seed,
                        "max_steps": 2000,
                        "full_ckpt_every": 1000,
                        "run_tag": "b2",
                        "artifacts_subdir": "v4_1_smollm2_batch2",
                        "runs_subdir": "wave4_batch2",
                        "config_path": "/root/configs/v6_b2_train_smollm2_1_7b.yaml",
                        "eval_config_path": "/root/configs/v6_b2_eval_smollm2_1_7b.yaml",
                        "root_neurons_relpath": "runs/n1_b2_smollm2_1_7b/root_neurons_pilot.json",
                        "keep_checkpoints": False,
                    },
                    est_cost_usd=2.25,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave4_batch2/{rname_17}_eval_summary.json",
                )
            )
    waves["wave4"] = w4

    # ------------------------------------------------------------------
    # Wave 5: Matched 4-Condition `co_occurring` Suite (s42, s137)
    # ------------------------------------------------------------------
    w5: list[JobSpec] = []
    for seed in (42, 137):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            # Pythia-160M (routed to A100-80GB, ~9 min, zero preemption)
            rp = _compute_run_name("configs/v3_1_train_pythia.yaml", condition=cond, placement_arm="co_occurring", chain_mix_ratio=0.05, lr=6e-5, seed=seed, max_steps=2000, full_ckpt_every=400, run_tag="p2co")
            w5.append(
                JobSpec(
                    wave="wave5",
                    run_key=f"w5_coocc_pythia160m_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="pythia-160m",
                    condition=f"co_occurring:{cond}",
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave5_coocc",
                    run_name=rp,
                    local_dir="results/icml_rev_v1/phase2/wave5_coocc",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "co_occurring",
                        "chain_mix_ratio": 0.05,
                        "lr": 6e-5,
                        "seed": seed,
                        "max_steps": 2000,
                        "full_ckpt_every": 400,
                        "run_tag": "p2co",
                        "artifacts_subdir": "v3_1_pythia160m_disjoint",
                        "runs_subdir": "wave5_coocc",
                        "config_path": "/root/configs/v3_1_train_pythia.yaml",
                        "eval_config_path": "/root/configs/v3_1_eval_pythia.yaml",
                        "keep_checkpoints": False,
                    },
                    est_cost_usd=0.40,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave5_coocc/{rp}_eval_summary.json",
                )
            )
            # SmolLM2-360M (routed to A100-80GB, ~30 min, zero preemption)
            r3 = _compute_run_name("configs/v4_1_train_smollm2.yaml", condition=cond, placement_arm="co_occurring", chain_mix_ratio=0.06, lr=4e-5, seed=seed, max_steps=2500, full_ckpt_every=500, run_tag="p2co")
            w5.append(
                JobSpec(
                    wave="wave5",
                    run_key=f"w5_coocc_smollm2_360m_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="smollm2-360m",
                    condition=f"co_occurring:{cond}",
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave5_coocc",
                    run_name=r3,
                    local_dir="results/icml_rev_v1/phase2/wave5_coocc",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "co_occurring",
                        "chain_mix_ratio": 0.06,
                        "lr": 4e-5,
                        "seed": seed,
                        "max_steps": 2500,
                        "full_ckpt_every": 500,
                        "run_tag": "p2co",
                        "artifacts_subdir": "v4_1_smollm2_disjoint",
                        "runs_subdir": "wave5_coocc",
                        "config_path": "/root/configs/v4_1_train_smollm2.yaml",
                        "eval_config_path": "/root/configs/v4_1_eval_smollm2.yaml",
                        "keep_checkpoints": False,
                    },
                    est_cost_usd=1.35,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave5_coocc/{r3}_eval_summary.json",
                )
            )
            # SmolLM2-1.7B
            r17 = _compute_run_name("configs/v6_train_smollm2_1_7b.yaml", condition=cond, placement_arm="co_occurring", chain_mix_ratio=0.06, lr=2e-5, seed=seed, max_steps=2000, full_ckpt_every=1000, run_tag="p2co")
            w5.append(
                JobSpec(
                    wave="wave5",
                    run_key=f"w5_coocc_smollm2_1_7b_s{seed}_{cond}",
                    fn_name="run_train_and_eval_a100",
                    model="smollm2-1.7b",
                    condition=f"co_occurring:{cond}",
                    seed=seed,
                    gpu="A100-80GB",
                    runs_subdir="wave5_coocc",
                    run_name=r17,
                    local_dir="results/icml_rev_v1/phase2/wave5_coocc",
                    kwargs={
                        "condition": cond,
                        "placement_arm": "co_occurring",
                        "chain_mix_ratio": 0.06,
                        "lr": 2e-5,
                        "seed": seed,
                        "max_steps": 2000,
                        "full_ckpt_every": 1000,
                        "run_tag": "p2co",
                        "artifacts_subdir": "v4_1_smollm2_disjoint",
                        "runs_subdir": "wave5_coocc",
                        "config_path": "/root/configs/v6_train_smollm2_1_7b.yaml",
                        "eval_config_path": "/root/configs/v6_eval_smollm2_1_7b.yaml",
                        "root_neurons_relpath": "artifacts/v6_smollm2_1_7b/root_neurons_pilot.json",
                        "keep_checkpoints": False,
                    },
                    est_cost_usd=2.25,
                    already_in_git_path=f"results/icml_rev_v1/phase2/wave5_coocc/{r17}_eval_summary.json",
                )
            )
    waves["wave5"] = w5

    return waves


def load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    return {"app_name": APP_NAME, "volume_name": VOLUME_NAME, "jobs": []}


def save_ledger(ledger: dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(LEDGER_PATH)


def is_done_in_git(spec: JobSpec) -> bool:
    return bool(spec.already_in_git_path) and (REPO_ROOT / spec.already_in_git_path).exists()


def _volume_done_exists(vol: Any, runs_subdir: str, run_name: str) -> bool:
    rel = f"runs/{runs_subdir}/{run_name}" if runs_subdir else f"runs/{run_name}"
    try:
        entries = vol.listdir(rel)
        return any(e.path.endswith(f"/{DONE_SENTINEL_NAME}") or e.path == DONE_SENTINEL_NAME for e in entries)
    except Exception:
        return False


def _pull_job_outputs(vol: Any, entry: dict[str, Any]) -> list[str]:
    """Pull completed JSON/JSONL artifacts from `rg-phase2-vol` into local `local_dir`."""
    local_dir = REPO_ROOT / entry["local_dir"]
    local_dir.mkdir(parents=True, exist_ok=True)
    runs_subdir = entry.get("runs_subdir", "")
    run_name = entry["run_name"]
    remote_dir = f"runs/{runs_subdir}/{run_name}" if runs_subdir else f"runs/{run_name}"
    pulled: list[str] = []

    try:
        entries = vol.listdir(remote_dir)
    except Exception as exc:
        print(f"  [WARN] Could not list {remote_dir}: {exc}")
        return pulled

    names = {e.path.split("/")[-1]: e.path for e in entries}
    target_map = {
        "eval_summary.json": f"{run_name}_eval_summary.json",
        "metrics.jsonl": f"{run_name}_metrics.jsonl",
        "level7_results.json": f"{run_name}_level7_results.json",
        "root_neurons_pilot.json": f"{run_name}_root_neurons_pilot.json",
        DONE_SENTINEL_NAME: f"{run_name}_{DONE_SENTINEL_NAME}",
    }
    for src_name, dst_name in target_map.items():
        if src_name in names:
            dst_path = local_dir / dst_name
            if not dst_path.exists():
                data = b"".join(vol.read_file(names[src_name]))
                dst_path.write_bytes(data)
                pulled.append(str(dst_path.relative_to(REPO_ROOT)))
    return pulled


def action_audit() -> None:
    waves = build_wave_manifest()
    grand_missing_cost = 0.0
    print("=== PHASE 2 WAVE AUDIT (GIT COMPLETENESS & ESTIMATED COSTS) ===")
    for wname, specs in waves.items():
        done_n = sum(1 for s in specs if is_done_in_git(s))
        miss = [s for s in specs if not is_done_in_git(s)]
        miss_cost = sum(s.est_cost_usd for s in miss)
        grand_missing_cost += miss_cost
        print(f"\n[{wname}] total={len(specs)} | DONE_IN_GIT={done_n} | MISSING={len(miss)} | est_missing_cost=${miss_cost:.2f}")
        for s in specs:
            tag = "[DONE IN GIT]" if is_done_in_git(s) else "[MISSING]    "
            print(f"  {tag} {s.run_key:<38} | {s.gpu:<9} | ~${s.est_cost_usd:.2f}")
    print(f"\nGRAND TOTAL ESTIMATED MISSING COST (Waves 1-5): ${grand_missing_cost:.2f}")


def action_spawn_bootstrap(skip_precache: bool = False, account: str = "guneesh-g") -> None:
    vol_name = _configure_account(account)
    import modal

    ledger = load_ledger()
    existing_keys = {
        (j.get("account", "guneesh-g"), j["run_key"])
        for j in ledger["jobs"]
        if j.get("status") in ("running", "completed")
    }
    to_launch: list[tuple[str, str, str, dict[str, Any], str, str]] = [
        ("bootstrap_canary", "run_canary_check", "T4", {"canary_tag": "step1_canary"}, "canary", "step1_canary"),
        ("bootstrap_pile_pythia", "cache_pile_replay", "CPU", {"config_path": "/root/configs/v3_1_train_pythia.yaml"}, "", ""),
        ("bootstrap_pile_smollm2", "cache_pile_replay", "CPU", {"config_path": "/root/configs/v4_1_train_smollm2.yaml"}, "", ""),
    ]
    if not skip_precache:
        to_launch.append(("bootstrap_precache_hf", "precache_hf_models", "CPU", {}, "", ""))

    for idx, (rk, fn_name, gpu, kw, rsub, rname) in enumerate(to_launch):
        if (account, rk) in existing_keys:
            print(f"[SKIP] {account}:{rk} already in ledger.")
            continue
        fn = modal.Function.from_name(APP_NAME, fn_name)
        call = fn.spawn(**kw)
        rec = {
            "call_id": call.object_id,
            "account": account,
            "volume": vol_name,
            "wave": "bootstrap",
            "run_key": rk,
            "fn_name": fn_name,
            "model": "bootstrap",
            "condition": rk,
            "seed": 42,
            "gpu": gpu,
            "runs_subdir": rsub,
            "run_name": rname,
            "local_dir": "results/icml_rev_v1/phase2/bootstrap",
            "launched_at": utc_now_iso(),
            "status": "running",
        }
        ledger["jobs"].append(rec)
        save_ledger(ledger)
        print(f"SPAWNED [{account}] {rk} ({gpu}) -> call_id={call.object_id}")
        if idx < len(to_launch) - 1:
            time.sleep(3.0)


def action_precache_1_7b(account: str = "guneesh0601") -> None:
    """Spawn a targeted CPU precache for SmolLM2-1.7B@step-2500000 on `account`."""
    vol_name = _configure_account(account)
    import modal

    ledger = load_ledger()
    rk = f"bootstrap_precache_smollm2_1_7b_{account}"
    existing = {
        (j.get("account", "guneesh-g"), j["run_key"])
        for j in ledger["jobs"]
        if j.get("status") in ("running", "completed")
    }
    if (account, rk) in existing:
        print(f"[SKIP] {account}:{rk} already in ledger.")
        return
    fn = modal.Function.from_name(APP_NAME, "precache_hf_models")
    call = fn.spawn(models=[("HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints", "step-2500000")])
    rec = {
        "call_id": call.object_id,
        "account": account,
        "volume": vol_name,
        "wave": "bootstrap",
        "run_key": rk,
        "fn_name": "precache_hf_models",
        "model": "smollm2-1.7b",
        "condition": rk,
        "seed": 42,
        "gpu": "CPU",
        "runs_subdir": "",
        "run_name": "",
        "local_dir": "results/icml_rev_v1/phase2/bootstrap",
        "launched_at": utc_now_iso(),
        "status": "running",
    }
    ledger["jobs"].append(rec)
    save_ledger(ledger)
    print(f"SPAWNED [{account}] {rk} (CPU) -> call_id={call.object_id}")


def action_spawn_wave(
    wave: str,
    max_spawn: int | None = None,
    gpu_filter: str | None = None,
    account: str = "guneesh-g",
    run_keys_filter: set[str] | None = None,
    max_a100_cap: int = MAX_CONCURRENT_A100,
    use_h100: bool = False,
) -> None:
    vol_name = _configure_account(account)
    import modal

    waves = build_wave_manifest()
    if wave not in waves:
        raise ValueError(f"Unknown wave {wave!r}; choose one of {list(waves.keys())}")

    vol = modal.Volume.from_name(vol_name)
    ledger = load_ledger()

    active_a10g = sum(
        1
        for j in ledger["jobs"]
        if j.get("status") == "running" and j.get("gpu") == "A10G" and j.get("account", "guneesh-g") == account
    )
    active_a100 = sum(
        1
        for j in ledger["jobs"]
        if j.get("status") == "running" and j.get("gpu") in ("A100-80GB", "H100") and j.get("account", "guneesh-g") == account
    )
    # Global across all accounts so we never duplicate a run_key on two accounts simultaneously
    active_or_done_keys = {j["run_key"] for j in ledger["jobs"] if j.get("status") in ("running", "completed")}

    spawned_now = 0
    for spec in waves[wave]:
        if run_keys_filter is not None and spec.run_key not in run_keys_filter:
            continue
        if gpu_filter and spec.gpu != gpu_filter:
            continue
        if is_done_in_git(spec):
            print(f"[SKIP GIT] {spec.run_key}")
            continue
        if spec.run_key in active_or_done_keys:
            print(f"[SKIP LEDGER] {spec.run_key}")
            continue
        if _volume_done_exists(vol, spec.runs_subdir, spec.run_name):
            print(f"[SKIP VOL _DONE] {spec.run_key} — already done on {vol_name}, pulling locally...")
            _pull_job_outputs(vol, asdict(spec))
            continue

        # Enforce strict concurrency caps per account
        if spec.gpu == "A10G" and active_a10g >= MAX_CONCURRENT_A10G:
            print(f"[CAP] Reached MAX_CONCURRENT_A10G={MAX_CONCURRENT_A10G} on {account}; stopping batch.")
            break
        if spec.gpu == "A100-80GB" and active_a100 >= max_a100_cap:
            print(f"[CAP] Reached max_a100_cap={max_a100_cap} on {account}; stopping batch.")
            break
        if max_spawn is not None and spawned_now >= max_spawn:
            break

        if spawned_now > 0:
            print(f"  staggering {STAGGER_SECONDS:.0f}s before next .spawn()...")
            time.sleep(STAGGER_SECONDS)

        eff_fn_name = "run_train_and_eval_h100" if (use_h100 and spec.fn_name == "run_train_and_eval_a100") else spec.fn_name
        eff_gpu = "H100" if (use_h100 and spec.fn_name == "run_train_and_eval_a100") else spec.gpu

        fn = modal.Function.from_name(APP_NAME, eff_fn_name)
        call = fn.spawn(**spec.kwargs)
        rec = {
            "call_id": call.object_id,
            "account": account,
            "volume": vol_name,
            "wave": spec.wave,
            "run_key": spec.run_key,
            "fn_name": eff_fn_name,
            "model": spec.model,
            "condition": spec.condition,
            "seed": spec.seed,
            "gpu": eff_gpu,
            "runs_subdir": spec.runs_subdir,
            "run_name": spec.run_name,
            "local_dir": spec.local_dir,
            "launched_at": utc_now_iso(),
            "status": "running",
        }
        ledger["jobs"].append(rec)
        save_ledger(ledger)
        spawned_now += 1
        if eff_gpu == "A10G":
            active_a10g += 1
        elif eff_gpu in ("A100-80GB", "H100"):
            active_a100 += 1
        print(f"SPAWNED [{account} | {spec.wave}] {spec.run_key} ({eff_gpu}) -> call_id={call.object_id}")

    print(
        f"Spawned {spawned_now} job(s) for {wave} on {account} ({vol_name}). "
        f"Active on {account}: A10G={active_a10g}, A100={active_a100}."
    )


def action_poll(wave_filter: str | None = None, account: str = "guneesh-g") -> None:
    vol_name = _configure_account(account)
    import modal

    vol = modal.Volume.from_name(vol_name)
    ledger = load_ledger()
    counts = {"running": 0, "completed": 0, "failed": 0}
    changed = False

    for entry in ledger["jobs"]:
        if entry.get("account", "guneesh-g") != account:
            continue
        if wave_filter and entry.get("wave") != wave_filter:
            continue
        st = entry.get("status", "running")
        if st == "running":
            fc = modal.FunctionCall.from_id(entry["call_id"])
            try:
                res = fc.get(timeout=0)
                entry["status"] = "completed"
                entry["completed_at"] = utc_now_iso()
                entry["result_summary"] = res if isinstance(res, dict) else {"value": str(res)[:200]}
                changed = True
                print(f"[COMPLETED] [{account}] {entry['run_key']} ({entry['call_id']})")
                if entry.get("run_name"):
                    pulled = _pull_job_outputs(vol, entry)
                    if pulled:
                        print(f"  Pulled: {pulled}")
            except TimeoutError:
                pass
            except (ConnectionError, OSError) as net_exc:
                print(f"[TRANSIENT NET ERR] {entry['run_key']} ({entry['call_id']}): {type(net_exc).__name__}: {net_exc} (keeping status=running)")
            except Exception as exc:
                if "ConnectionError" in type(exc).__name__ or "Could not connect to the Modal server" in str(exc):
                    print(f"[TRANSIENT MODAL NET ERR] {entry['run_key']} ({entry['call_id']}): {exc} (keeping status=running)")
                else:
                    entry["status"] = "failed"
                    entry["failed_at"] = utc_now_iso()
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                    changed = True
                    print(f"[FAILED] [{account}] {entry['run_key']} ({entry['call_id']}): {entry['error']}")
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1

    if changed:
        save_ledger(ledger)

    print(f"\n=== POLL SUMMARY (account={account}, wave={wave_filter or 'ALL'}) ===")
    print(f"  completed={counts['completed']} | running={counts['running']} | failed={counts['failed']}")
    for entry in ledger["jobs"]:
        if entry.get("account", "guneesh-g") != account:
            continue
        if wave_filter and entry.get("wave") != wave_filter:
            continue
        if entry["status"] != "completed":
            print(f"  - [{entry['status'].upper()}] {entry['wave']} | {entry['run_key']} | {entry['gpu']} | {entry['call_id']}")


def action_eval_only(
    wave: str,
    run_keys_filter: set[str],
    account: str = "guneesh-g",
) -> None:
    """Spawn `run_eval_only_a100` for runs whose training already completed on-volume."""
    vol_name = _configure_account(account)
    import modal

    waves = build_wave_manifest()
    if wave not in waves:
        raise ValueError(f"Unknown wave {wave!r}; choose one of {list(waves.keys())}")

    vol = modal.Volume.from_name(vol_name)
    ledger = load_ledger()
    active_a100 = sum(
        1
        for j in ledger["jobs"]
        if j.get("status") == "running" and j.get("gpu") == "A100-80GB" and j.get("account", "guneesh-g") == account
    )
    active_or_done_keys = {j["run_key"] for j in ledger["jobs"] if j.get("status") in ("running", "completed")}

    spawned_now = 0
    for spec in waves[wave]:
        if spec.run_key not in run_keys_filter:
            continue
        if is_done_in_git(spec):
            print(f"[SKIP GIT] {spec.run_key}")
            continue
        if spec.run_key in active_or_done_keys:
            print(f"[SKIP LEDGER] {spec.run_key}")
            continue
        if _volume_done_exists(vol, spec.runs_subdir, spec.run_name):
            print(f"[SKIP VOL _DONE] {spec.run_key} — pulling locally...")
            _pull_job_outputs(vol, asdict(spec))
            continue
        if active_a100 >= MAX_CONCURRENT_A100:
            print(f"[CAP] Reached MAX_CONCURRENT_A100={MAX_CONCURRENT_A100} on {account}; stopping batch.")
            break
        if spawned_now > 0:
            print(f"  staggering {STAGGER_SECONDS:.0f}s before next .spawn()...")
            time.sleep(STAGGER_SECONDS)

        fn = modal.Function.from_name(APP_NAME, "run_eval_only_a100")
        call = fn.spawn(
            run_name=spec.run_name,
            runs_subdir=spec.runs_subdir,
            artifacts_subdir=spec.kwargs["artifacts_subdir"],
            eval_config_path=spec.kwargs["eval_config_path"],
            root_neurons_relpath=spec.kwargs.get("root_neurons_relpath", ""),
            keep_checkpoints=bool(spec.kwargs.get("keep_checkpoints", False)),
        )
        rec = {
            "call_id": call.object_id,
            "account": account,
            "volume": vol_name,
            "wave": spec.wave,
            "run_key": spec.run_key,
            "fn_name": "run_eval_only_a100",
            "model": spec.model,
            "condition": spec.condition,
            "seed": spec.seed,
            "gpu": "A100-80GB",
            "runs_subdir": spec.runs_subdir,
            "run_name": spec.run_name,
            "local_dir": spec.local_dir,
            "launched_at": utc_now_iso(),
            "status": "running",
        }
        ledger["jobs"].append(rec)
        save_ledger(ledger)
        spawned_now += 1
        active_a100 += 1
        print(f"SPAWNED EVAL-ONLY [{account} | {spec.wave}] {spec.run_key} (A100-80GB) -> call_id={call.object_id}")

    print(f"Spawned {spawned_now} eval-only job(s) on {account} ({vol_name}). Active A100={active_a100}.")


def action_bootstrap_smollm2(account: str = "abcoikcns") -> None:
    """Fast CPU-only bootstrap for SmolLM2-360M/1.7B weights + SmolLM2 replay cache (~2 min, ~$0.03)."""
    vol_name = _configure_account(account)
    import modal

    ledger = load_ledger()
    existing = {
        (j.get("account", "guneesh-g"), j["run_key"])
        for j in ledger["jobs"]
        if j.get("status") in ("running", "completed")
    }
    to_launch = [
        (
            f"bootstrap_pile_smollm2_{account}",
            "cache_pile_replay",
            "CPU",
            {"config_path": "/root/configs/v4_1_train_smollm2.yaml"},
        ),
        (
            f"bootstrap_precache_smollm2_{account}",
            "precache_hf_models",
            "CPU",
            {
                "models": [
                    ("HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints", "step-1280000"),
                    ("HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints", "step-2500000"),
                ]
            },
        ),
    ]
    for idx, (rk, fn_name, gpu, kw) in enumerate(to_launch):
        if (account, rk) in existing:
            print(f"[SKIP] {account}:{rk} already in ledger.")
            continue
        fn = modal.Function.from_name(APP_NAME, fn_name)
        call = fn.spawn(**kw)
        rec = {
            "call_id": call.object_id,
            "account": account,
            "volume": vol_name,
            "wave": "bootstrap",
            "run_key": rk,
            "fn_name": fn_name,
            "model": "smollm2",
            "condition": rk,
            "seed": 42,
            "gpu": gpu,
            "runs_subdir": "",
            "run_name": "",
            "local_dir": "results/icml_rev_v1/phase2/bootstrap",
            "launched_at": utc_now_iso(),
            "status": "running",
        }
        ledger["jobs"].append(rec)
        save_ledger(ledger)
        print(f"SPAWNED [{account}] {rk} ({gpu}) -> call_id={call.object_id}")
        if idx < len(to_launch) - 1:
            time.sleep(3.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bulletproof Phase 2 Modal Orchestrator")
    ap.add_argument(
        "--action",
        required=True,
        choices=["audit", "spawn_bootstrap", "bootstrap_smollm2", "precache_1_7b", "spawn_wave", "eval_only", "poll"],
    )
    ap.add_argument("--account", default="guneesh-g", choices=sorted(ACCOUNT_CONFIGS.keys()))
    ap.add_argument("--wave", default="")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--run-keys", default="", help="Comma-separated run_key filter for spawn_wave/eval_only")
    ap.add_argument("--max-spawn", type=int, default=0)
    ap.add_argument("--max-a100-cap", type=int, default=MAX_CONCURRENT_A100)
    ap.add_argument("--use-h100", action="store_true")
    ap.add_argument("--skip-precache", action="store_true")
    args = ap.parse_args()

    if args.action == "audit":
        action_audit()
    elif args.action == "spawn_bootstrap":
        action_spawn_bootstrap(skip_precache=args.skip_precache, account=args.account)
    elif args.action == "bootstrap_smollm2":
        action_bootstrap_smollm2(account=args.account)
    elif args.action == "precache_1_7b":
        action_precache_1_7b(account=args.account)
    elif args.action == "spawn_wave":
        if not args.wave:
            raise ValueError("--wave is required for --action spawn_wave")
        rk_filter = {k.strip() for k in args.run_keys.split(",") if k.strip()} or None
        action_spawn_wave(
            args.wave,
            max_spawn=args.max_spawn if args.max_spawn > 0 else None,
            gpu_filter=args.gpu or None,
            account=args.account,
            run_keys_filter=rk_filter,
            max_a100_cap=args.max_a100_cap,
            use_h100=args.use_h100,
        )
    elif args.action == "eval_only":
        if not args.wave or not args.run_keys:
            raise ValueError("--wave and --run-keys are required for --action eval_only")
        rk_filter = {k.strip() for k in args.run_keys.split(",") if k.strip()}
        action_eval_only(args.wave, run_keys_filter=rk_filter, account=args.account)
    elif args.action == "poll":
        action_poll(wave_filter=args.wave or None, account=args.account)


if __name__ == "__main__":
    main()
