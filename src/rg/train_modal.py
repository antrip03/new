"""Thin Modal 1.0+ GPU Wrapper for Stage 0 Pilot Continued Pretraining (`R1`).

Modal 1.0+ Features Used:
  - `modal.Volume.from_name("rg-pilot-vol", create_if_missing=True, version=2)`
  - `image.add_local_python_source("rg")`, `image.add_local_dir("configs", "/root/configs")`,
    `image.add_local_dir("artifacts", "/root/artifacts")` (no deprecated Mount API)
  - `HF_HUB_CACHE="/vol/hf_cache"` so `EleutherAI/pythia-160m` (`step64000`) is cached
    across runs on the persistent Volume v2
  - Forwards `HF_TOKEN` and `WANDB_API_KEY` from local `os.environ` (under `modal.is_local()`)
    via `modal.Secret.from_dict(...)` so remote containers authenticate automatically
  - Mid-run `volume.commit()` invoked after EVERY saved checkpoint (MLP + full) and
    periodic `metrics.jsonl` flush via `run_training(..., on_persist=...)`
  - Explicit `timeout=7200` on A10G GPU training and `timeout=3600` on Pile caching
  - `zstandard` installed for streaming `.jsonl.zst` shards from `monology/pile-uncopyrighted`
    (`split="train"` partitioned into strictly disjoint `bg_sentences.jsonl`,
    `val_sequences.npy`, and `train_tokens.npy`)

Detached Launch Commands (via `run_with_secrets`):
  1. Cache Pile replay once (CPU):
       modal run --detach src/rg/train_modal.py --action cache_pile
  2. Smoke test (<$0.50, 50 steps on A10G with W&B):
       modal run --detach src/rg/train_modal.py --action smoke_test --condition full_chain --placement-arm separate --chain-mix-ratio 0.03 --seed 42 --wandb
  3. Full Stage 0 Pilot run (1,000 steps on A10G with W&B):
       modal run --detach src/rg/train_modal.py --action train --condition full_chain --placement-arm separate --chain-mix-ratio 0.03 --seed 42 --max-steps 1000 --wandb
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from rg.train_core import (
    build_disjoint_pile_cache_from_iter,
    load_chain_jsonl,
    load_train_config,
    run_training,
)

try:
    import modal
except ImportError:  # pragma: no cover - local CPU test environments without `modal`
    modal = None


APP_NAME = "rg-pilot-train"
VOLUME_NAME = "rg-pilot-vol"
VOLUME_MOUNT = "/vol"
HF_CACHE_DIR = f"{VOLUME_MOUNT}/hf_cache"
PILE_CACHE_ROOT = f"{VOLUME_MOUNT}/pile_cache"
RUNS_ROOT = f"{VOLUME_MOUNT}/runs"
DEFAULT_GPU = "A10G"
TRAIN_TIMEOUT_SECONDS = 7200
CACHE_TIMEOUT_SECONDS = 3600
FORWARDED_ENV_SECRET_KEYS: tuple[str, ...] = ("HF_TOKEN", "WANDB_API_KEY")


def collect_local_forwarded_secrets(env: dict[str, str] | None = None) -> dict[str, str]:
    """Collect present `HF_TOKEN`/`WANDB_API_KEY` entries from local env without logging values."""
    src = os.environ if env is None else env
    return {k: src[k] for k in FORWARDED_ENV_SECRET_KEYS if src.get(k)}


def build_modal_run_config(
    base_config: dict[str, Any],
    *,
    condition: str = "full_chain",
    placement_arm: str = "separate",
    chain_mix_ratio: float | None = None,
    lr: float | None = None,
    seed: int | None = None,
    max_steps: int | None = None,
    full_ckpt_every: int | None = None,
    schedule: str | None = None,
    grad_gate_mode: str | None = None,
    grad_gate_k: int | None = None,
    smoke_test: bool = False,
    wandb_enabled: bool = False,
) -> dict[str, Any]:
    """Construct an immutable per-run config dict from `train_pilot.yaml` and CLI overrides."""
    cfg = copy.deepcopy(base_config)
    tr = cfg.setdefault("training", {})
    opt = cfg.setdefault("optimizer", {})
    log = cfg.setdefault("logging", {})
    mod = cfg.get("modal", {})

    tr["condition"] = str(condition)
    tr["placement_arm"] = str(placement_arm)
    if chain_mix_ratio is not None:
        tr["chain_mix_ratio"] = float(chain_mix_ratio)
    if lr is not None:
        opt["lr"] = float(lr)
    if seed is not None:
        cfg["seed"] = int(seed)
    if schedule is not None:
        tr["schedule"] = str(schedule)
    if max_steps is not None:
        tr["max_steps"] = int(max_steps)
    if full_ckpt_every is not None:
        tr["full_checkpoint_every_steps"] = int(full_ckpt_every)
    if grad_gate_mode is not None:
        tr["grad_gate_mode"] = str(grad_gate_mode)
    if grad_gate_k is not None:
        tr["grad_gate_k"] = int(grad_gate_k)

    if smoke_test:
        tr["max_steps"] = int(mod.get("smoke_test_steps", 50))
        opt["warmup_steps"] = int(mod.get("smoke_test_warmup_steps", 10))
        ckpt_every = int(mod.get("smoke_test_ckpt_every", 25))
        if int(tr.get("full_checkpoint_every_steps", 0)) > 0:
            tr["full_checkpoint_every_steps"] = ckpt_every
        if int(tr.get("mlp_checkpoint_every_steps", 0)) > 0:
            tr["mlp_checkpoint_every_steps"] = ckpt_every
        tr["val_every_steps"] = ckpt_every
        tr["log_every_steps"] = 5
        tr["flush_every_steps"] = 5

    log["wandb_enabled"] = bool(wandb_enabled)
    return cfg


def build_run_name(
    cfg: dict[str, Any],
    *,
    smoke_test: bool = False,
    run_tag: str = "",
) -> str:
    """Deterministic run folder name encoding model, arm, condition, mix, schedule, seed, and optional gate."""
    slug = str(cfg.get("model", {}).get("model_slug", "pythia-160m"))
    tr = cfg.get("training", {})
    mix_pct = int(round(float(tr.get("chain_mix_ratio", 0.03)) * 100))
    prefix = "smoke_" if smoke_test else (f"{run_tag}_" if run_tag else "")
    gate_mode = str(tr.get("grad_gate_mode", "unblocked"))
    gate_suffix = f"_{gate_mode}" if gate_mode and gate_mode != "unblocked" else ""
    return (
        f"{prefix}{slug}_{tr.get('placement_arm', 'separate')}_"
        f"{tr.get('condition', 'full_chain')}_mix{mix_pct}pct_"
        f"{tr.get('schedule', 'E1')}_s{int(cfg.get('seed', 42))}_"
        f"steps{int(tr.get('max_steps', 1000))}{gate_suffix}"
    )


def format_detached_launch_commands(
    *,
    condition: str = "full_chain",
    placement_arm: str = "separate",
    chain_mix_ratio: float = 0.03,
    seed: int = 42,
    max_steps: int = 1000,
    wandb: bool = True,
) -> dict[str, str]:
    """Return ready-to-run detached Modal commands (`modal run --detach`)."""
    wandb_flag = " --wandb" if wandb else ""
    return {
        "cache_pile": "modal run --detach src/rg/train_modal.py --action cache_pile",
        "smoke_test": (
            f"modal run --detach src/rg/train_modal.py --action smoke_test "
            f"--condition {condition} --placement-arm {placement_arm} "
            f"--chain-mix-ratio {chain_mix_ratio} --seed {seed}{wandb_flag}"
        ),
        "train": (
            f"modal run --detach src/rg/train_modal.py --action train "
            f"--condition {condition} --placement-arm {placement_arm} "
            f"--chain-mix-ratio {chain_mix_ratio} --seed {seed} --max-steps {max_steps}{wandb_flag}"
        ),
    }


if modal is not None:
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

    # Always attach exactly 1 Secret object both locally and remotely so Modal's
    # container hydrator sees identical dependency counts (populate dict only locally).
    _local_secret_dict = collect_local_forwarded_secrets() if modal.is_local() else {}
    _forwarded_secrets = [modal.Secret.from_dict(_local_secret_dict)]

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch>=2.1",
            "transformers>=4.40",
            "tokenizers>=0.19",
            "datasets>=2.18",
            "zstandard>=0.22",
            "pyyaml>=6.0",
            "numpy>=1.24",
            "wordfreq>=3.1",
            "wandb>=0.17",
        )
        .env(
            {
                "HF_HUB_CACHE": HF_CACHE_DIR,
                "HF_HOME": HF_CACHE_DIR,
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        .add_local_python_source("rg")
        .add_local_dir("configs", "/root/configs")
        .add_local_dir(
            "artifacts",
            "/root/artifacts",
            ignore=[
                "**/results",
                "**/results/**",
                "level7_full_sweep",
                "level7_full_sweep/**",
                "exp1_polypythias",
                "exp1_polypythias/**",
                "pilot_runs",
                "pilot_runs/**",
                "mix_sweep",
                "mix_sweep/**",
                "paper_stats",
                "paper_stats/**",
                "v5_level8_grad_gating",
                "v5_level8_grad_gating/**",
                "*.md",
            ],
        )
    )

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        cpu=4.0,
        memory=8192,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def cache_pile_replay(
        config_path: str = "/root/configs/train_pilot.yaml",
        force_rebuild: bool = False,
    ) -> dict[str, Any]:
        """Stream `monology/pile-uncopyrighted` (`split='train'`) once onto Volume v2.

        Deterministically partitions disjoint documents into:
          - `bg_sentences.jsonl` (1,500 sentences for M1+ Background AUPRC)
          - `val_sequences.npy` (100 x 512 held-out base validation sequences)
          - `train_tokens.npy` (20M flat replay tokens)
        """
        from datasets import load_dataset
        from transformers import AutoTokenizer

        cfg = load_train_config(config_path)
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        tr_cfg = cfg["training"]

        slug = str(model_cfg["model_slug"])
        cache_dir = Path(PILE_CACHE_ROOT) / slug
        meta_path = cache_dir / "cache_meta.json"
        if meta_path.exists() and not force_rebuild:
            import json

            print(f"[cache_pile_replay] Cache already exists at {cache_dir}; skipping.")
            return json.loads(meta_path.read_text(encoding="utf-8"))

        load_kwargs: dict[str, Any] = {}
        if model_cfg.get("revision") is not None:
            load_kwargs["revision"] = model_cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_id"], **load_kwargs)

        dataset_name = str(data_cfg.get("pile_dataset", "monology/pile-uncopyrighted"))
        dataset_config = data_cfg.get("pile_dataset_config")
        split = str(data_cfg.get("pile_split", "train"))
        try:
            if dataset_config:
                stream = load_dataset(dataset_name, str(dataset_config), split=split, streaming=True)
            else:
                stream = load_dataset(dataset_name, split=split, streaming=True)
            # Peek first element to verify stream is readable
            stream_iter = iter(stream)
            first_row = next(stream_iter)
            used_dataset = f"{dataset_name}/{dataset_config}" if dataset_config else dataset_name

            def _text_iter():
                if first_row.get("text"):
                    yield first_row["text"]
                for row in stream_iter:
                    txt = row.get("text", "")
                    if txt:
                        yield txt

        except Exception as exc:
            fallback_ds = str(data_cfg.get("pile_fallback_dataset", "monology/pile-uncopyrighted"))
            print(
                f"[cache_pile_replay] Warning: streaming {dataset_name} ({dataset_config}) failed ({exc}); "
                f"falling back to {fallback_ds}.",
                flush=True,
            )
            stream = load_dataset(fallback_ds, split="train", streaming=True)
            used_dataset = fallback_ds

            def _text_iter():
                for row in stream:
                    txt = row.get("text", "")
                    if txt:
                        yield txt

        meta = build_disjoint_pile_cache_from_iter(
            _text_iter(),
            tokenizer,
            output_dir=cache_dir,
            seq_len=int(tr_cfg.get("seq_len", 512)),
            target_train_tokens=int(data_cfg.get("pile_cache_train_tokens", 20_000_000)),
            target_val_sequences=int(data_cfg.get("pile_cache_val_sequences", 100)),
            target_bg_sentences=int(data_cfg.get("pile_cache_bg_sentences", 1500)),
        )
        meta["dataset_used"] = used_dataset
        import json

        (cache_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        volume.commit()
        print(f"[cache_pile_replay] Committed replay cache to {cache_dir}: {meta}", flush=True)
        return meta

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu=DEFAULT_GPU,
        memory=16384,
        timeout=TRAIN_TIMEOUT_SECONDS,
    )
    def run_pilot_train(
        condition: str = "full_chain",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.03,
        lr: float | None = None,
        seed: int = 42,
        max_steps: int = 1000,
        full_ckpt_every: int | None = None,
        schedule: str = "E1",
        grad_gate_mode: str | None = None,
        grad_gate_k: int | None = None,
        smoke_test: bool = False,
        wandb_enabled: bool = False,
        run_tag: str = "",
        artifacts_subdir: str = "",
        runs_subdir: str = "",
        config_path: str = "/root/configs/train_pilot.yaml",
    ) -> dict[str, Any]:
        """Run full-parameter bf16 continued pretraining (`R1`) on Modal A10G GPU."""
        import json
        import numpy as np
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_cfg = load_train_config(config_path)
        cfg = build_modal_run_config(
            base_cfg,
            condition=condition,
            placement_arm=placement_arm,
            chain_mix_ratio=chain_mix_ratio,
            lr=lr,
            seed=seed,
            max_steps=max_steps,
            full_ckpt_every=full_ckpt_every,
            schedule=schedule,
            grad_gate_mode=grad_gate_mode,
            grad_gate_k=grad_gate_k,
            smoke_test=smoke_test,
            wandb_enabled=wandb_enabled,
        )

        model_cfg = cfg["model"]
        data_cfg = cfg.get("data", {})
        slug = str(data_cfg.get("pile_cache_slug") or model_cfg["model_slug"])
        cache_dir = Path(PILE_CACHE_ROOT) / slug
        if not (cache_dir / "train_tokens.npy").exists():
            raise FileNotFoundError(
                f"Cached Pile replay not found at {cache_dir}. "
                "Run `modal run --detach src/rg/train_modal.py --action cache_pile` first."
            )

        replay_tokens = np.load(cache_dir / "train_tokens.npy", mmap_mode="r")
        val_sequences = np.load(cache_dir / "val_sequences.npy")

        load_kwargs: dict[str, Any] = {}
        if model_cfg.get("revision") is not None:
            load_kwargs["revision"] = model_cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_id"], **load_kwargs)
        # Load in float32 master weights; `run_training` runs mixed-precision bf16 AMP
        # forward/backward and saves compact bf16 checkpoints.
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["model_id"],
            dtype=torch.float32,
            **load_kwargs,
        )
        # Ensure HF weights cached on Volume are persisted across runs
        volume.commit()

        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        jsonl_path = art_root / "corpus_pilot" / placement_arm / f"{condition}.jsonl"
        chain_docs = load_chain_jsonl(jsonl_path, tokenizer)

        eff_gate_mode = str(cfg.get("training", {}).get("grad_gate_mode", "unblocked"))
        root_neurons_payload: dict[str, Any] | None = None
        if eff_gate_mode in ("gate_root_neurons", "gate_ctrl_neurons"):
            rn_path = art_root / "root_neurons_pilot.json"
            if not rn_path.exists():
                raise FileNotFoundError(
                    f"grad_gate_mode={eff_gate_mode!r} requires {rn_path}. Run --action n1_screen and sync locally first."
                )
            root_neurons_payload = json.loads(rn_path.read_text(encoding="utf-8"))

        gated_wk_token_ids: list[int] | None = None
        if eff_gate_mode == "gate_wk_embed":
            from rg.grad_gating import collect_wk_token_ids_from_chains

            chains_json_path = art_root / "chains_pilot.json"
            if not chains_json_path.exists():
                raise FileNotFoundError(
                    f"grad_gate_mode='gate_wk_embed' requires {chains_json_path}."
                )
            gated_wk_token_ids = collect_wk_token_ids_from_chains(
                json.loads(chains_json_path.read_text(encoding="utf-8"))
            )

        run_name = build_run_name(cfg, smoke_test=smoke_test, run_tag=run_tag)
        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        run_dir = runs_root / run_name

        def _commit_cb(event: str) -> None:
            volume.commit()
            print(f"[Modal Volume Commit] {run_name}: {event}", flush=True)

        summary = run_training(
            model=model,
            tokenizer=tokenizer,
            chain_docs=chain_docs,
            replay_tokens=np.asarray(replay_tokens),
            val_sequences=val_sequences,
            config=cfg,
            run_dir=run_dir,
            device="cuda",
            on_persist=_commit_cb,
            root_neurons=root_neurons_payload,
            wk_token_ids=gated_wk_token_ids,
        )
        summary_out = {k: v for k, v in summary.items() if k != "history"}
        print(f"[run_pilot_train] Finished {run_name}: {summary_out}", flush=True)
        return summary_out

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="T4",
        memory=16384,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_eval_checkpoints(
        run_name: str,
        artifacts_subdir: str = "",
        runs_subdir: str = "",
        eval_config_path: str = "/root/configs/eval_pilot.yaml",
    ) -> dict[str, Any]:
        """Evaluate all MLP-only + full checkpoints of `/vol/runs/<runs_subdir>/<run_name>` directly on Modal GPU."""
        import json
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.eval_checkpoints import evaluate_run_checkpoints
        from rg.neuron_screen import load_eval_config

        volume.reload()
        cfg = load_eval_config(eval_config_path)
        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        run_dir = runs_root / run_name
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory not found on Volume: {run_dir}")

        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))
        root_neurons = json.loads((art_root / "root_neurons_pilot.json").read_text(encoding="utf-8"))

        slug = str(cfg.get("pile_cache_slug") or cfg.get("model_slug", "pythia-160m"))
        bg_jsonl = Path(PILE_CACHE_ROOT) / slug / "bg_sentences.jsonl"

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)

        has_mlp_ckpts = (run_dir / "checkpoints_mlp").exists() and any(
            (run_dir / "checkpoints_mlp").glob("step_*.pt")
        )
        # Only load base_model when legacy MLP-only checkpoints exist; dense full checkpoints
        # are loaded directly in float32 on T4 for exact precision with zero patching divergence.
        base_model = (
            AutoModelForCausalLM.from_pretrained(
                cfg["model_id"],
                dtype=torch.float32,
                **load_kwargs,
            )
            if has_mlp_ckpts
            else None
        )

        def _t4_full_loader(path: Path) -> torch.nn.Module:
            return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)

        out_path = run_dir / "eval_summary.json"
        summary = evaluate_run_checkpoints(
            run_dir=run_dir,
            base_model=base_model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            root_neurons=root_neurons,
            eval_config=cfg,
            bg_jsonl_path=bg_jsonl if bg_jsonl.exists() else None,
            output_path=out_path,
            device="cuda",
            full_model_loader=_t4_full_loader,
        )
        volume.commit()
        print(f"[run_eval_checkpoints] Committed eval summary -> {out_path}", flush=True)
        return {
            "run_name": run_name,
            "trajectory_source": summary["trajectory_source"],
            "checkpoint_steps": summary["checkpoint_steps"],
            "mlp_checkpoint_steps": summary["mlp_checkpoint_steps"],
            "full_checkpoint_steps": summary["full_checkpoint_steps"],
            "mlp_vs_full_fidelity": {
                lbl: {
                    "step": fid["step"],
                    "max_abs_auroc_diff": fid["max_abs_auroc_diff"],
                    "drift_divergence_flagged": fid["drift_divergence_flagged"],
                }
                for lbl, fid in summary["mlp_vs_full_fidelity"].items()
            },
        }

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="T4",
        memory=16384,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_pilot_diagnostics(
        run_tag: str = "pilot",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.03,
        seed: int = 42,
        max_steps: int = 1000,
        eval_config_path: str = "/root/configs/eval_pilot.yaml",
    ) -> dict[str, Any]:
        """Run Level 7 preview diagnostics (Checks A, B, C) on saved pilot checkpoints on Modal T4."""
        import json
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.neuron_screen import load_eval_config
        from rg.pilot_diagnostics import run_all_pilot_diagnostics

        volume.reload()
        cfg = load_eval_config(eval_config_path)
        slug = str(cfg.get("model_slug", "pythia-160m"))
        mix_pct = int(round(float(chain_mix_ratio) * 100))
        prefix = f"{run_tag}_" if run_tag else ""

        run_dirs: dict[str, Path] = {}
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            rname = (
                f"{prefix}{slug}_{placement_arm}_{cond}_mix{mix_pct}pct_"
                f"E1_s{int(seed)}_steps{int(max_steps)}"
            )
            rdir = Path(RUNS_ROOT) / rname
            if not rdir.exists():
                raise FileNotFoundError(f"Expected pilot run dir on Volume: {rdir}")
            run_dirs[cond] = rdir

        chains = json.loads(Path("/root/artifacts/chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads(
            Path("/root/artifacts/eval_probes_pilot.json").read_text(encoding="utf-8")
        )
        root_neurons = json.loads(
            Path("/root/artifacts/root_neurons_pilot.json").read_text(encoding="utf-8")
        )
        bg_jsonl = Path(PILE_CACHE_ROOT) / slug / "bg_sentences.jsonl"

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)

        def _t4_loader(path: Path) -> torch.nn.Module:
            return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)

        out_path = Path(RUNS_ROOT) / "pilot_diagnostics.json"
        res = run_all_pilot_diagnostics(
            run_dirs_by_condition=run_dirs,
            model_loader=_t4_loader,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            root_neurons=root_neurons,
            eval_config=cfg,
            bg_jsonl_path=bg_jsonl if bg_jsonl.exists() else None,
            output_path=out_path,
            device="cuda",
        )
        volume.commit()
        print(f"[run_pilot_diagnostics] Committed diagnostics -> {out_path}", flush=True)
        return {
            "output_path": str(out_path),
            "check_a_conditions": res["check_a_zero_ablation"]["conditions"],
            "check_b_chains": res["check_b_component_swap"]["chain_ids"],
            "check_c_chain": res["check_c_spelling_hop3_audit"].get("chain_id"),
        }

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="T4",
        memory=16384,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_v2_q1_ablation(
        run_tag: str = "v2",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.03,
        seed: int = 42,
        max_steps: int = 2000,
        artifacts_subdir: str = "v2_pilot",
        runs_subdir: str = "",
        eval_config_path: str = "/root/configs/eval_pilot.yaml",
    ) -> dict[str, Any]:
        """Run post-training Level 7 `Q1`-screened root-neuron zero-ablation on saved runs."""
        import json
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.eval_checkpoints import _discover_full_checkpoints
        from rg.neuron_screen import load_eval_config
        from rg.pilot_diagnostics import run_q1_ablation_level7

        volume.reload()
        cfg = load_eval_config(eval_config_path)
        slug = str(cfg.get("model_slug", "pythia-160m"))
        mix_pct = int(round(float(chain_mix_ratio) * 100))
        prefix = f"{run_tag}_" if run_tag else ""

        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))
        p1_root_neurons = json.loads((art_root / "root_neurons_pilot.json").read_text(encoding="utf-8"))

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)

        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        models_by_cond: dict[str, torch.nn.Module] = {}
        for cond in ("full_chain", "masked", "unrelated_filler"):
            rname = (
                f"{prefix}{slug}_{placement_arm}_{cond}_mix{mix_pct}pct_"
                f"E1_s{int(seed)}_steps{int(max_steps)}"
            )
            rdir = runs_root / rname
            if not rdir.exists():
                if cond == "unrelated_filler":
                    continue
                raise FileNotFoundError(f"Expected run dir not found: {rdir}")
            ckpts = _discover_full_checkpoints(rdir)
            if not ckpts:
                raise FileNotFoundError(f"No checkpoints found in {rdir}")
            models_by_cond[cond] = AutoModelForCausalLM.from_pretrained(
                ckpts[-1][2], dtype=torch.float32
            )

        res = run_q1_ablation_level7(
            models_by_condition=models_by_cond,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            p1_root_neurons=p1_root_neurons,
            eval_config=cfg,
            k_values=tuple(int(k) for k in cfg.get("screening", {}).get("k_values", [1, 5, 10])),
            batch_size=int(cfg.get("probes", {}).get("batch_size", 32)),
            device="cuda",
        )
        out_name = f"{prefix}q1_ablation_{placement_arm}_s{int(seed)}.json" if runs_subdir else f"{prefix}q1_ablation_level7.json"
        out_path = runs_root / out_name
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        volume.commit()
        print(f"[run_v2_q1_ablation] Committed Level 7 Q1 ablation -> {out_path}", flush=True)
        return {"output_path": str(out_path), "chains": [c["chain_id"] for c in chains]}

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="T4",
        memory=16384,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_n1_screen(
        artifacts_subdir: str = "",
        runs_subdir: str = "",
        eval_config_path: str = "/root/configs/eval_pilot.yaml",
    ) -> dict[str, Any]:
        """Run `N1` root-neuron screening on Modal T4 and commit `root_neurons_pilot.json`."""
        import json
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.neuron_screen import load_eval_config, screen_root_neurons

        volume.reload()
        cfg = load_eval_config(eval_config_path)
        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"],
            dtype=torch.float32,
            **load_kwargs,
        )
        volume.commit()  # persist HF weights on Volume

        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        runs_root.mkdir(parents=True, exist_ok=True)
        out_path = runs_root / "root_neurons_pilot.json"

        cfg.setdefault("screening", {})["device"] = "cuda"
        cfg.setdefault("probes", {})["device"] = "cuda"
        result = screen_root_neurons(
            model=model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            config=cfg,
            output_path=out_path,
            print_summary=True,
        )
        volume.commit()
        print(f"[run_n1_screen] Committed N1 root neurons -> {out_path}", flush=True)
        return {"output_path": str(out_path), "num_chains": len(result["chains"])}

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="A10G",
        memory=24576,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_level7_sweep_model(target: str = "smollm2_360m_v4_1") -> dict[str, Any]:
        """Run Track 2 Full Level 7 Mechinterp Sweep (Modules 7A, 7B, 7C) on Modal A10G.

        Reads already-saved checkpoints directly from `/vol/runs/...` (zero new training),
        runs with `low_cpu_mem_usage=False` + `tie_weights()` + TF32 acceleration on A10G,
        and commits `/vol/runs/level7_full_sweep/level7_{target}.json`.
        """
        import gc
        import json
        import time
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.eval_checkpoints import (
            _discover_full_checkpoints,
            _prepare_background_target_ids,
            load_background_sentences,
        )
        from rg.level7_full_sweep import (
            run_module_7a_mean_vs_zero_ablation,
            run_module_7b_patching_and_steering,
            run_module_7c_component_swaps_18chains,
            screen_all_level7_neuron_sets,
        )
        from rg.pilot_diagnostics import build_component_swap_model

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        volume.reload()
        t0 = time.time()
        device = "cuda"

        def _load_clean(path_or_id: str | Path, revision: str | None = None) -> torch.nn.Module:
            kw: dict[str, Any] = {"dtype": torch.float32, "low_cpu_mem_usage": False}
            if revision is not None:
                kw["revision"] = revision
            m = AutoModelForCausalLM.from_pretrained(path_or_id, **kw)
            m.tie_weights()
            meta_p = [n for n, p in m.named_parameters() if p.device.type == "meta"]
            if meta_p:
                raise RuntimeError(f"Meta tensors left after loading {path_or_id}: {meta_p[:5]}")
            return m

        out_dir = Path(RUNS_ROOT) / "level7_full_sweep"
        out_dir.mkdir(parents=True, exist_ok=True)

        if target == "smollm2_360m_v4_1":
            art_root = Path("/root/artifacts/v4_1_smollm2_disjoint")
            chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
            eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))
            p1_rn = json.loads((art_root / "root_neurons_pilot.json").read_text(encoding="utf-8"))

            model_id = "HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints"
            revision = "step-1280000"
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            base_model = _load_clean(model_id, revision=revision)
            # Fail-fast swap verification
            chk = build_component_swap_model(base_model, base_model, "base_only").to(device)
            del chk
            torch.cuda.empty_cache()

            bg_raw = load_background_sentences(
                bg_jsonl_path=Path(PILE_CACHE_ROOT) / "smollm2-360m" / "bg_sentences.jsonl",
                pool_size=1000,
            )
            bg_texts, bg_tids = _prepare_background_target_ids(tokenizer, bg_raw)

            runs_root = Path(RUNS_ROOT) / "v4_1_smollm2_disjoint"
            per_seed: dict[str, Any] = {}
            for seed in ("42", "137"):
                ts = time.time()
                print(f"[Level7 A10G] SmolLM2-360M V4.1 seed {seed}...", flush=True)
                fc_ckpts = _discover_full_checkpoints(
                    runs_root / f"v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s{seed}_steps2500"
                )
                mk_ckpts = _discover_full_checkpoints(
                    runs_root / f"v4_1_smollm2-360m_separate_masked_mix6pct_E1_s{seed}_steps2500"
                )
                fc_model = _load_clean(fc_ckpts[-1][2])
                mk_model = _load_clean(mk_ckpts[-1][2])

                neuron_sets = screen_all_level7_neuron_sets(
                    full_chain_model=fc_model,
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    p1_root_neurons=p1_rn,
                    exclude_early_layers=(0, 1, 2, 3),
                    k_values=(1, 5, 10, 20),
                    batch_size=32,
                    device=device,
                    seed=int(seed),
                )
                m7a = run_module_7a_mean_vs_zero_ablation(
                    models_by_condition={"full_chain": fc_model, "masked": mk_model},
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    neuron_sets=neuron_sets,
                    k_values=(1, 5, 10, 20),
                    batch_size=32,
                    device=device,
                )
                m7b = run_module_7b_patching_and_steering(
                    donor_model=fc_model,
                    recipient_model=mk_model,
                    recipient_label="masked",
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    neuron_sets=neuron_sets,
                    k_values=(5, 10, 20),
                    steering_alphas=(0.5, 1.0, 2.0),
                    batch_size=32,
                    device=device,
                )
                del mk_model
                gc.collect()
                torch.cuda.empty_cache()

                m7c = run_module_7c_component_swaps_18chains(
                    base_model=base_model,
                    trained_model=fc_model,
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    root_neurons=p1_rn,
                    bg_texts=bg_texts,
                    bg_target_ids=bg_tids,
                    k_values=(1, 5, 10),
                    n_resamples=500,
                    batch_size=32,
                    device=device,
                    seed=int(seed),
                )
                per_seed[seed] = {
                    "module_7a": m7a,
                    "module_7b_masked": m7b,
                    "module_7c": m7c,
                }
                del fc_model
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"[Level7 A10G] SmolLM2-360M seed {seed} DONE in {time.time() - ts:.1f}s.",
                    flush=True,
                )

            payload = {
                "model_id": model_id,
                "revision": revision,
                "module_7b_labels": [["module_7b_masked", "masked"]],
                "per_seed": per_seed,
                "elapsed_seconds": round(time.time() - t0, 2),
            }
        elif target == "pythia_160m_v3_1":
            art_root = Path("/root/artifacts/v3_1_pythia160m_disjoint")
            chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
            eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))
            p1_rn = json.loads((art_root / "root_neurons_pilot.json").read_text(encoding="utf-8"))

            model_id = "EleutherAI/pythia-160m"
            revision = "step64000"
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            base_model = _load_clean(model_id, revision=revision)
            chk = build_component_swap_model(base_model, base_model, "base_only").to(device)
            del chk
            torch.cuda.empty_cache()

            bg_raw = load_background_sentences(
                bg_jsonl_path=Path(PILE_CACHE_ROOT) / "pythia-160m" / "bg_sentences.jsonl",
                pool_size=1000,
            )
            bg_texts, bg_tids = _prepare_background_target_ids(tokenizer, bg_raw)

            runs_root = Path(RUNS_ROOT) / "v5_level8_grad_gating"
            per_seed = {}
            for seed in ("42", "137"):
                ts = time.time()
                print(f"[Level7 A10G] Pythia-160M V3.1 seed {seed}...", flush=True)
                fc_ckpts = _discover_full_checkpoints(
                    runs_root / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{seed}_steps2000"
                )
                up_ckpts = _discover_full_checkpoints(
                    runs_root / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{seed}_steps2000_gate_upstream"
                )
                fc_model = _load_clean(fc_ckpts[-1][2])
                up_model = _load_clean(up_ckpts[-1][2])

                neuron_sets = screen_all_level7_neuron_sets(
                    full_chain_model=fc_model,
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    p1_root_neurons=p1_rn,
                    exclude_early_layers=(0, 1),
                    k_values=(1, 5, 10, 20),
                    batch_size=64,
                    device=device,
                    seed=int(seed),
                )
                m7a = run_module_7a_mean_vs_zero_ablation(
                    models_by_condition={"full_chain": fc_model, "gate_upstream": up_model},
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    neuron_sets=neuron_sets,
                    k_values=(1, 5, 10, 20),
                    batch_size=64,
                    device=device,
                )
                m7b_up = run_module_7b_patching_and_steering(
                    donor_model=fc_model,
                    recipient_model=up_model,
                    recipient_label="gate_upstream",
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    neuron_sets=neuron_sets,
                    k_values=(5, 10, 20),
                    steering_alphas=(0.5, 1.0, 2.0),
                    batch_size=64,
                    device=device,
                )
                m7b_base = run_module_7b_patching_and_steering(
                    donor_model=fc_model,
                    recipient_model=base_model,
                    recipient_label="base_step64000",
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    neuron_sets=neuron_sets,
                    k_values=(5, 10, 20),
                    steering_alphas=(0.5, 1.0, 2.0),
                    batch_size=64,
                    device=device,
                )
                del up_model
                gc.collect()
                torch.cuda.empty_cache()

                m7c = run_module_7c_component_swaps_18chains(
                    base_model=base_model,
                    trained_model=fc_model,
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    root_neurons=p1_rn,
                    bg_texts=bg_texts,
                    bg_target_ids=bg_tids,
                    k_values=(1, 5, 10),
                    n_resamples=500,
                    batch_size=64,
                    device=device,
                    seed=int(seed),
                )
                per_seed[seed] = {
                    "module_7a": m7a,
                    "module_7b_gate_upstream": m7b_up,
                    "module_7b_base": m7b_base,
                    "module_7c": m7c,
                }
                del fc_model
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"[Level7 A10G] Pythia-160M seed {seed} DONE in {time.time() - ts:.1f}s.",
                    flush=True,
                )

            payload = {
                "model_id": model_id,
                "revision": revision,
                "module_7b_labels": [
                    ["module_7b_gate_upstream", "gate_upstream"],
                    ["module_7b_base", "base_step64000"],
                ],
                "per_seed": per_seed,
                "elapsed_seconds": round(time.time() - t0, 2),
            }
        elif target == "pythia_160m_v3_1_fc_mk":
            art_root = Path("/root/artifacts/v3_1_pythia160m_disjoint")
            chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
            eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))
            p1_rn = json.loads((art_root / "root_neurons_pilot.json").read_text(encoding="utf-8"))

            model_id = "EleutherAI/pythia-160m"
            revision = "step64000"
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

            fc_runs_root = Path(RUNS_ROOT) / "v5_level8_grad_gating"
            mk_runs_root = Path(RUNS_ROOT) / "v3_1_pythia160m_disjoint"
            per_seed = {}
            for seed in ("42", "137"):
                ts = time.time()
                print(f"[Level7 A10G] Pythia-160M V3.1 FC-vs-MK seed {seed}...", flush=True)
                fc_ckpts = _discover_full_checkpoints(
                    fc_runs_root / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{seed}_steps2000"
                )
                mk_ckpts = _discover_full_checkpoints(
                    mk_runs_root / f"v3_1_pythia-160m_separate_masked_mix5pct_E1_s{seed}_steps2000"
                )
                fc_model = _load_clean(fc_ckpts[-1][2])
                mk_model = _load_clean(mk_ckpts[-1][2])

                neuron_sets = screen_all_level7_neuron_sets(
                    full_chain_model=fc_model,
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    p1_root_neurons=p1_rn,
                    exclude_early_layers=(0, 1),
                    k_values=(1, 5, 10, 20),
                    batch_size=64,
                    device=device,
                    seed=int(seed),
                )
                m7a = run_module_7a_mean_vs_zero_ablation(
                    models_by_condition={"full_chain": fc_model, "masked": mk_model},
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    neuron_sets=neuron_sets,
                    k_values=(1, 5, 10, 20),
                    batch_size=64,
                    device=device,
                )
                m7b_mk = run_module_7b_patching_and_steering(
                    donor_model=fc_model,
                    recipient_model=mk_model,
                    recipient_label="masked",
                    tokenizer=tokenizer,
                    chains=chains,
                    eval_probes=eval_probes,
                    neuron_sets=neuron_sets,
                    k_values=(5, 10, 20),
                    steering_alphas=(0.5, 1.0, 2.0),
                    batch_size=64,
                    device=device,
                )
                per_seed[seed] = {
                    "module_7a": m7a,
                    "module_7b_masked": m7b_mk,
                }
                del fc_model, mk_model
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"[Level7 A10G] Pythia-160M V3.1 FC-vs-MK seed {seed} DONE in {time.time() - ts:.1f}s.",
                    flush=True,
                )

            payload = {
                "model_id": model_id,
                "revision": revision,
                "module_7b_labels": [["module_7b_masked", "masked"]],
                "per_seed": per_seed,
                "elapsed_seconds": round(time.time() - t0, 2),
            }
        else:
            raise ValueError(f"Unknown Level 7 target: {target!r}")

        out_path = out_dir / f"level7_{target}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        volume.commit()
        print(f"[Level7 A10G] Committed {out_path} in {time.time() - t0:.1f}s.", flush=True)
        return {"target": target, "output_path": str(out_path), "elapsed_seconds": payload["elapsed_seconds"]}

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_n1_screen_a100(
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        runs_subdir: str = "v6_smollm2_1_7b",
        eval_config_path: str = "/root/configs/v6_eval_smollm2_1_7b.yaml",
    ) -> dict[str, Any]:
        """Run `N1` root-neuron screening for `SmolLM2-1.7B` on Modal A100-80GB."""
        import json
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.neuron_screen import load_eval_config, screen_root_neurons

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        volume.reload()
        cfg = load_eval_config(eval_config_path)
        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_id"],
            dtype=torch.float32,
            low_cpu_mem_usage=False,
            **load_kwargs,
        )
        model.tie_weights()
        volume.commit()

        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        runs_root.mkdir(parents=True, exist_ok=True)
        out_path = runs_root / "root_neurons_pilot.json"

        cfg.setdefault("screening", {})["device"] = "cuda"
        cfg.setdefault("probes", {})["device"] = "cuda"
        result = screen_root_neurons(
            model=model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            config=cfg,
            output_path=out_path,
            print_summary=True,
        )
        volume.commit()
        print(f"[run_n1_screen_a100] Committed N1 root neurons -> {out_path}", flush=True)
        return {"output_path": str(out_path), "num_chains": len(result["chains"])}

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=TRAIN_TIMEOUT_SECONDS,
    )
    def run_pilot_train_a100(
        condition: str = "full_chain",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.06,
        lr: float | None = None,
        seed: int = 42,
        max_steps: int = 2000,
        full_ckpt_every: int | None = None,
        schedule: str = "E1",
        grad_gate_mode: str | None = None,
        grad_gate_k: int | None = None,
        smoke_test: bool = False,
        wandb_enabled: bool = False,
        run_tag: str = "v6",
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        runs_subdir: str = "v6_smollm2_1_7b",
        config_path: str = "/root/configs/v6_train_smollm2_1_7b.yaml",
    ) -> dict[str, Any]:
        """Run full-parameter `R1` (`fp32` master + `bf16` AMP) continued pretraining on A100-80GB."""
        import json
        import numpy as np
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        volume.reload()
        base_cfg = load_train_config(config_path)
        cfg = build_modal_run_config(
            base_cfg,
            condition=condition,
            placement_arm=placement_arm,
            chain_mix_ratio=chain_mix_ratio,
            lr=lr,
            seed=seed,
            max_steps=max_steps,
            full_ckpt_every=full_ckpt_every,
            schedule=schedule,
            grad_gate_mode=grad_gate_mode,
            grad_gate_k=grad_gate_k,
            smoke_test=smoke_test,
            wandb_enabled=wandb_enabled,
        )

        model_cfg = cfg["model"]
        data_cfg = cfg.get("data", {})
        slug = str(data_cfg.get("pile_cache_slug") or model_cfg["model_slug"])
        cache_dir = Path(PILE_CACHE_ROOT) / slug
        if not (cache_dir / "train_tokens.npy").exists():
            raise FileNotFoundError(f"Cached replay not found at {cache_dir}.")

        replay_tokens = np.load(cache_dir / "train_tokens.npy", mmap_mode="r")
        val_sequences = np.load(cache_dir / "val_sequences.npy")

        load_kwargs: dict[str, Any] = {}
        if model_cfg.get("revision") is not None:
            load_kwargs["revision"] = model_cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_id"], **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["model_id"],
            dtype=torch.float32,
            low_cpu_mem_usage=False,
            **load_kwargs,
        )
        model.tie_weights()
        volume.commit()

        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        jsonl_path = art_root / "corpus_pilot" / placement_arm / f"{condition}.jsonl"
        chain_docs = load_chain_jsonl(jsonl_path, tokenizer)

        run_name = build_run_name(cfg, smoke_test=smoke_test, run_tag=run_tag)
        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        run_dir = runs_root / run_name

        def _commit_cb(event: str) -> None:
            volume.commit()
            print(f"[Modal Volume Commit A100] {run_name}: {event}", flush=True)

        summary = run_training(
            model=model,
            tokenizer=tokenizer,
            chain_docs=chain_docs,
            replay_tokens=np.asarray(replay_tokens),
            val_sequences=val_sequences,
            config=cfg,
            run_dir=run_dir,
            device="cuda",
            on_persist=_commit_cb,
        )
        summary_out = {k: v for k, v in summary.items() if k != "history"}
        print(f"[run_pilot_train_a100] Finished {run_name}: {summary_out}", flush=True)
        return summary_out

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_eval_checkpoints_a100(
        run_name: str,
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        runs_subdir: str = "v6_smollm2_1_7b",
        eval_config_path: str = "/root/configs/v6_eval_smollm2_1_7b.yaml",
    ) -> dict[str, Any]:
        """Evaluate `SmolLM2-1.7B` dense checkpoints on A100-80GB."""
        import json
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.eval_checkpoints import evaluate_run_checkpoints
        from rg.neuron_screen import load_eval_config

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        volume.reload()
        cfg = load_eval_config(eval_config_path)
        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        run_dir = runs_root / run_name
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory not found on Volume: {run_dir}")

        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        # Prefer root_neurons_pilot.json inside runs_root (from run_n1_screen_a100) or v6 artifacts
        rn_path = runs_root / "root_neurons_pilot.json"
        if not rn_path.exists():
            rn_path = Path("/root/artifacts/v6_smollm2_1_7b/root_neurons_pilot.json")
        root_neurons = json.loads(rn_path.read_text(encoding="utf-8"))

        slug = str(cfg.get("pile_cache_slug") or cfg.get("model_slug", "smollm2-360m"))
        bg_jsonl = Path(PILE_CACHE_ROOT) / slug / "bg_sentences.jsonl"

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)

        def _a100_loader(path: Path) -> torch.nn.Module:
            m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, low_cpu_mem_usage=False)
            m.tie_weights()
            return m

        out_path = run_dir / "eval_summary.json"
        summary = evaluate_run_checkpoints(
            run_dir=run_dir,
            base_model=None,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            root_neurons=root_neurons,
            eval_config=cfg,
            bg_jsonl_path=bg_jsonl if bg_jsonl.exists() else None,
            output_path=out_path,
            device="cuda",
            full_model_loader=_a100_loader,
        )
        volume.commit()
        print(f"[run_eval_checkpoints_a100] Committed eval summary -> {out_path}", flush=True)
        return {"run_name": run_name, "checkpoint_steps": summary["checkpoint_steps"]}

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_level7_sweep_1_7b(
        seed: int = 42,
        max_steps: int = 2000,
    ) -> dict[str, Any]:
        """Run Stage 4C Level 7 Module 7A (zero & mean-ablation on FC-MK) & Module 7C (5-way S1 swaps) on SmolLM2-1.7B."""
        import gc
        import json
        import time
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.eval_checkpoints import (
            _discover_full_checkpoints,
            _prepare_background_target_ids,
            load_background_sentences,
        )
        from rg.level7_full_sweep import (
            run_module_7a_mean_vs_zero_ablation,
            run_module_7c_component_swaps_18chains,
            screen_all_level7_neuron_sets,
        )

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        volume.reload()
        t0 = time.time()
        device = "cuda"

        def _load_clean(path_or_id: str | Path, revision: str | None = None) -> torch.nn.Module:
            kw: dict[str, Any] = {"dtype": torch.float32, "low_cpu_mem_usage": False}
            if revision is not None:
                kw["revision"] = revision
            m = AutoModelForCausalLM.from_pretrained(path_or_id, **kw)
            m.tie_weights()
            return m

        art_root = Path("/root/artifacts/v4_1_smollm2_disjoint")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        runs_root = Path(RUNS_ROOT) / "v6_smollm2_1_7b"
        rn_path = runs_root / "root_neurons_pilot.json"
        if not rn_path.exists():
            rn_path = Path("/root/artifacts/v6_smollm2_1_7b/root_neurons_pilot.json")
        p1_rn = json.loads(rn_path.read_text(encoding="utf-8"))

        model_id = "HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints"
        revision = "step-2500000"
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

        fc_ckpts = _discover_full_checkpoints(
            runs_root / f"v6_smollm2-1.7b_separate_full_chain_mix6pct_E1_s{seed}_steps{max_steps}"
        )
        mk_ckpts = _discover_full_checkpoints(
            runs_root / f"v6_smollm2-1.7b_separate_masked_mix6pct_E1_s{seed}_steps{max_steps}"
        )
        fc_model = _load_clean(fc_ckpts[-1][2])
        mk_model = _load_clean(mk_ckpts[-1][2])

        neuron_sets = screen_all_level7_neuron_sets(
            full_chain_model=fc_model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            p1_root_neurons=p1_rn,
            exclude_early_layers=(0, 1, 2),
            k_values=(1, 5, 10, 20),
            batch_size=16,
            device=device,
            seed=int(seed),
        )
        m7a = run_module_7a_mean_vs_zero_ablation(
            models_by_condition={"full_chain": fc_model, "masked": mk_model},
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            neuron_sets={"q1_pure_attr": neuron_sets["q1_pure_attr"], "p1_pretrain": neuron_sets["p1_pretrain"]},
            k_values=(1, 5, 10, 20),
            batch_size=16,
            device=device,
        )
        del mk_model
        gc.collect()
        torch.cuda.empty_cache()

        base_model = _load_clean(model_id, revision=revision)
        bg_raw = load_background_sentences(
            bg_jsonl_path=Path(PILE_CACHE_ROOT) / "smollm2-360m" / "bg_sentences.jsonl",
            pool_size=1000,
        )
        bg_texts, bg_tids = _prepare_background_target_ids(tokenizer, bg_raw)
        m7c = run_module_7c_component_swaps_18chains(
            base_model=base_model,
            trained_model=fc_model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            root_neurons=p1_rn,
            bg_texts=bg_texts,
            bg_target_ids=bg_tids,
            k_values=(1, 5, 10),
            n_resamples=500,
            batch_size=16,
            device=device,
            seed=int(seed),
        )
        del base_model, fc_model
        gc.collect()
        torch.cuda.empty_cache()

        payload = {
            "model_id": model_id,
            "revision": revision,
            "seed": int(seed),
            "per_seed": {str(seed): {"module_7a": m7a, "module_7c": m7c}},
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        out_path = runs_root / f"level7_smollm2_1_7b_s{seed}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        volume.commit()
        print(f"[run_level7_sweep_1_7b] Committed {out_path} in {time.time() - t0:.1f}s.", flush=True)
        return {"output_path": str(out_path), "elapsed_seconds": payload["elapsed_seconds"]}

    @app.function(
        image=image,
        gpu="T4",
        timeout=3600,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
    )
    def run_exp1_single_seed(
        seed_label: str = "weight_seed1",
        repo_id: str = "EleutherAI/pythia-160m-weight-seed1-corrected",
        bg_sentences: list[str] | None = None,
    ) -> dict[str, Any]:
        """Eval-only Modal T4 forward pass for a single Experiment 1 PolyPythias seed."""
        import gc
        import json
        import shutil
        import time

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.exp1_polypythias import (
            DEFAULT_CHECKPOINT_STEPS,
            NATURAL_CHAINS_16,
            build_exp1_eval_dataset,
            evaluate_single_seed_polypythia,
        )

        t0 = time.time()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        hf_tmp = Path("/tmp/hf_cache_exp1_single")
        hf_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(hf_tmp)

        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step64000")
        bg_sents: list[str] = list(bg_sentences or [])
        if not bg_sents:
            for bg_path in (
                Path(PILE_CACHE_ROOT) / "pythia-160m" / "bg_sentences.jsonl",
                Path("/root/artifacts/exp1_polypythias/bg_sentences_pythia.jsonl"),
            ):
                if bg_path.exists():
                    for line in bg_path.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        txt = str(json.loads(line).get("text", "")).strip()
                        if txt:
                            bg_sents.append(txt)
                        if len(bg_sents) >= 1000:
                            break
                    if bg_sents:
                        break
        assert len(bg_sents) >= 1000, f"Expected >= 1000 Pile bg sentences, got {len(bg_sents)}"

        print(
            f"[run_exp1_single_seed] {seed_label} ({repo_id}) on {device} "
            f"with {len(bg_sents)} Pile bg sentences",
            flush=True,
        )

        eval_dataset = build_exp1_eval_dataset(
            tokenizer,
            chains=NATURAL_CHAINS_16,
            bg_sentences=bg_sents,
            n_pos=40,
            bg_pool_size=1000,
            seed=42,
        )

        def _loader(rid: str, rev: str) -> torch.nn.Module:
            print(f"  [Exp1 T4] Loading {rid} @ {rev}...", flush=True)
            return AutoModelForCausalLM.from_pretrained(rid, revision=rev, dtype=torch.float32)

        res = evaluate_single_seed_polypythia(
            seed_label=seed_label,
            repo_id=repo_id,
            model_loader=_loader,
            tokenizer=tokenizer,
            eval_dataset=eval_dataset,
            checkpoint_steps=DEFAULT_CHECKPOINT_STEPS,
            anchor_step=8000,
            k_values=(1, 5, 10),
            exclude_early_layers=(0, 1),
            n_resamples=1000,
            batch_size=32,
            device=device,
            seed=42,
        )

        out_dir = Path(RUNS_ROOT) / "exp1_polypythias"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{seed_label}_corrected.json"
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        volume.commit()
        shutil.rmtree(hf_tmp, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        elapsed = round(time.time() - t0, 2)
        print(f"[run_exp1_single_seed] Committed {out_path} in {elapsed:.1f}s.", flush=True)
        return {"output_path": str(out_path), "elapsed_seconds": elapsed}

    def _execute_icml_rev_eval_impl(
        *,
        run_name: str,
        runs_subdir: str,
        artifacts_subdir: str,
        eval_config_path: str,
        pile_cache_slug: str,
        eval_mode: str = "both",
        output_tag: str = "",
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Run Job 1 (`resample_kl`) and/or Job 3 Part 2 (`wk_ablation`) on a saved final checkpoint."""
        import gc
        import json
        import time
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.level7_full_sweep import (
            run_resample_ablation_and_kl_check,
            run_wk_inference_mediation_ablation,
        )
        from rg.neuron_screen import load_eval_config, screen_q1_root_neurons

        t0 = time.time()
        volume.reload()
        eval_cfg = load_eval_config(eval_config_path)
        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        run_dir = runs_root / run_name
        full_dir = run_dir / "checkpoints_full"
        if not full_dir.exists():
            raise FileNotFoundError(f"checkpoints_full not found in {run_dir}")
        ckpts = sorted(d for d in full_dir.iterdir() if d.is_dir() and d.name.startswith("step_"))
        if not ckpts:
            raise FileNotFoundError(f"No step_* checkpoints found in {full_dir}")
        final_ckpt = ckpts[-1]
        print(f"[icml_rev_eval] Loading final checkpoint {final_ckpt}...", flush=True)

        load_kwargs: dict[str, Any] = {}
        if eval_cfg.get("revision") is not None:
            load_kwargs["revision"] = eval_cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(eval_cfg["model_id"], **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(final_ckpt, dtype=torch.bfloat16)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        # Load general-text background sentences from cached Pile/FineWeb-Edu shard
        cache_slug = pile_cache_slug or str(eval_cfg.get("model_slug", "smollm2-360m"))
        bg_path = Path(PILE_CACHE_ROOT) / cache_slug / "bg_sentences.jsonl"
        general_texts: list[str] = []
        if bg_path.exists():
            for line in bg_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                txt = str(json.loads(line).get("text", "")).strip()
                if txt:
                    general_texts.append(txt)
                if len(general_texts) >= 80:
                    break

        payload: dict[str, Any] = {
            "run_name": run_name,
            "runs_subdir": runs_subdir,
            "final_checkpoint": final_ckpt.name,
            "model_slug": str(eval_cfg.get("model_slug", "")),
            "eval_mode": eval_mode,
        }

        excl = tuple(int(x) for x in eval_cfg.get("screening", {}).get("exclude_early_layers", [0, 1]))

        if eval_mode in ("resample_kl", "both"):
            print(f"[icml_rev_eval] Screening q1_pure_attr neurons (k=10) on {run_name}...", flush=True)
            q1_cfg = {
                "seed": int(eval_cfg.get("seed", 42)),
                "screening": {
                    "k_values": [1, 5, 10, 20],
                    "exclude_early_layers": list(excl),
                    "min_auroc_screen": 0.65,
                    "batch_size": int(batch_size),
                },
            }
            q1_screen = screen_q1_root_neurons(
                model=model,
                tokenizer=tokenizer,
                chains=chains,
                eval_probes=eval_probes,
                config=q1_cfg,
                device=device,
            )
            q1_pure = {
                "chains": {
                    cid: {
                        "chain_id": entry["chain_id"],
                        "link_family": entry["link_family"],
                        "root": entry["root"],
                        "top_k_neurons": entry["pure_attr_top_k_neurons"],
                        "random_control_neurons": entry["pure_attr_random_controls"],
                    }
                    for cid, entry in q1_screen["chains"].items()
                }
            }
            print(f"[icml_rev_eval] Running k=10 joint resample ablation + general-text KL ({len(general_texts)} bg sents)...", flush=True)
            payload["resample_kl"] = run_resample_ablation_and_kl_check(
                model=model,
                tokenizer=tokenizer,
                chains=chains,
                eval_probes=eval_probes,
                q1_pure_attr_neurons=q1_pure,
                general_texts=general_texts,
                k=10,
                max_general_seqs=50,
                max_seq_len=128,
                batch_size=batch_size,
                device=device,
            )

        if eval_mode in ("wk_ablation", "both"):
            print(f"[icml_rev_eval] Running inference-time wk-selective neuron & residual direction ablation...", flush=True)
            payload["wk_ablation"] = run_wk_inference_mediation_ablation(
                model=model,
                tokenizer=tokenizer,
                chains=chains,
                eval_probes=eval_probes,
                k_values=(5, 10, 20),
                exclude_early_layers=excl,
                batch_size=batch_size,
                device=device,
                seed=int(eval_cfg.get("seed", 42)),
            )

        elapsed = round(time.time() - t0, 2)
        payload["elapsed_seconds"] = elapsed
        out_dir = Path(RUNS_ROOT) / "icml_rev_v1" / "evals"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{output_tag or run_name}_{eval_mode}.json"
        out_path = out_dir / fname
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        volume.commit()

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[icml_rev_eval] Committed {out_path} in {elapsed:.1f}s.", flush=True)
        return {"output_path": str(out_path), "elapsed_seconds": elapsed}

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="A10G",
        memory=24576,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_icml_rev_eval(
        run_name: str,
        runs_subdir: str = "icml_rev_v1",
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        eval_config_path: str = "/root/configs/v4_1_eval_smollm2.yaml",
        pile_cache_slug: str = "smollm2-360m",
        eval_mode: str = "both",
        output_tag: str = "",
    ) -> dict[str, Any]:
        return _execute_icml_rev_eval_impl(
            run_name=run_name,
            runs_subdir=runs_subdir,
            artifacts_subdir=artifacts_subdir,
            eval_config_path=eval_config_path,
            pile_cache_slug=pile_cache_slug,
            eval_mode=eval_mode,
            output_tag=output_tag,
            batch_size=16,
        )

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=_forwarded_secrets,
        gpu="A100-80GB",
        memory=49152,
        timeout=CACHE_TIMEOUT_SECONDS,
    )
    def run_icml_rev_eval_a100(
        run_name: str,
        runs_subdir: str = "v6_smollm2_1_7b",
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        eval_config_path: str = "/root/configs/v6_eval_smollm2_1_7b.yaml",
        pile_cache_slug: str = "smollm2-360m",
        eval_mode: str = "both",
        output_tag: str = "",
    ) -> dict[str, Any]:
        return _execute_icml_rev_eval_impl(
            run_name=run_name,
            runs_subdir=runs_subdir,
            artifacts_subdir=artifacts_subdir,
            eval_config_path=eval_config_path,
            pile_cache_slug=pile_cache_slug,
            eval_mode=eval_mode,
            output_tag=output_tag,
            batch_size=8,
        )

    @app.local_entrypoint()
    def main(
        action: str = "smoke_test",
        condition: str = "full_chain",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.03,
        lr: float = 0.0,
        seed: int = 42,
        max_steps: int = 1000,
        full_ckpt_every: int = 0,
        schedule: str = "E1",
        grad_gate_mode: str = "",
        grad_gate_k: int = 0,
        wandb: bool = False,
        force_rebuild: bool = False,
        run_name: str = "",
        run_tag: str = "",
        artifacts_subdir: str = "",
        runs_subdir: str = "",
        config_path: str = "/root/configs/train_pilot.yaml",
        eval_config_path: str = "/root/configs/eval_pilot.yaml",
    ) -> None:
        """Modal CLI entrypoint (always launch with `modal run --detach`)."""
        ckpt_override = int(full_ckpt_every) if int(full_ckpt_every) > 0 else None
        lr_override = float(lr) if float(lr) > 0.0 else None
        gate_mode_override = str(grad_gate_mode) if str(grad_gate_mode) else None
        gate_k_override = int(grad_gate_k) if int(grad_gate_k) > 0 else None
        if action == "cache_pile":
            meta = cache_pile_replay.remote(config_path=config_path, force_rebuild=force_rebuild)
            print("Pile replay cache ready:", meta)
        elif action == "n1_screen":
            res = run_n1_screen.remote(
                artifacts_subdir=artifacts_subdir,
                runs_subdir=runs_subdir,
                eval_config_path=eval_config_path,
            )
            print("N1 screening complete:", res)
        elif action == "smoke_test":
            res = run_pilot_train.remote(
                condition=condition,
                placement_arm=placement_arm,
                chain_mix_ratio=chain_mix_ratio,
                lr=lr_override,
                seed=seed,
                max_steps=max_steps,
                full_ckpt_every=ckpt_override,
                schedule=schedule,
                grad_gate_mode=gate_mode_override,
                grad_gate_k=gate_k_override,
                smoke_test=True,
                wandb_enabled=wandb,
                run_tag=run_tag,
                artifacts_subdir=artifacts_subdir,
                runs_subdir=runs_subdir,
                config_path=config_path,
            )
            print("Smoke test complete:", res)
        elif action == "train":
            res = run_pilot_train.remote(
                condition=condition,
                placement_arm=placement_arm,
                chain_mix_ratio=chain_mix_ratio,
                lr=lr_override,
                seed=seed,
                max_steps=max_steps,
                full_ckpt_every=ckpt_override,
                schedule=schedule,
                grad_gate_mode=gate_mode_override,
                grad_gate_k=gate_k_override,
                smoke_test=False,
                wandb_enabled=wandb,
                run_tag=run_tag,
                artifacts_subdir=artifacts_subdir,
                runs_subdir=runs_subdir,
                config_path=config_path,
            )
            print("Pilot training complete:", res)
        elif action == "eval":
            if not run_name:
                raise ValueError("--run-name is required for --action eval.")
            res = run_eval_checkpoints.remote(
                run_name=run_name,
                artifacts_subdir=artifacts_subdir,
                runs_subdir=runs_subdir,
                eval_config_path=eval_config_path,
            )
            print("Checkpoint evaluation complete:", res)
        elif action == "diagnose":
            res = run_pilot_diagnostics.remote(
                run_tag=run_tag or "pilot",
                placement_arm=placement_arm,
                chain_mix_ratio=chain_mix_ratio,
                seed=seed,
                max_steps=max_steps,
            )
            print("Pilot diagnostics complete:", res)
        elif action == "q1_ablate":
            res = run_v2_q1_ablation.remote(
                run_tag=run_tag,
                placement_arm=placement_arm,
                chain_mix_ratio=chain_mix_ratio,
                seed=seed,
                max_steps=max_steps,
                artifacts_subdir=artifacts_subdir or "v2_pilot",
                runs_subdir=runs_subdir,
                eval_config_path=eval_config_path,
            )
            print("Level 7 Q1 ablation complete:", res)
        elif action == "level7_sweep":
            target = run_tag or "smollm2_360m_v4_1"
            res = run_level7_sweep_model.remote(target=target)
            print("Level 7 full sweep complete:", res)
        elif action == "n1_screen_a100":
            res = run_n1_screen_a100.remote(
                artifacts_subdir=artifacts_subdir or "v4_1_smollm2_disjoint",
                runs_subdir=runs_subdir or "v6_smollm2_1_7b",
                eval_config_path=eval_config_path or "/root/configs/v6_eval_smollm2_1_7b.yaml",
            )
            print("A100 N1 screening complete:", res)
        elif action == "smoke_test_a100":
            res = run_pilot_train_a100.remote(
                condition=condition,
                placement_arm=placement_arm,
                chain_mix_ratio=chain_mix_ratio,
                lr=lr_override,
                seed=seed,
                max_steps=max_steps,
                full_ckpt_every=ckpt_override,
                schedule=schedule,
                smoke_test=True,
                wandb_enabled=wandb,
                run_tag=run_tag or "v6",
                artifacts_subdir=artifacts_subdir or "v4_1_smollm2_disjoint",
                runs_subdir=runs_subdir or "v6_smollm2_1_7b",
                config_path=config_path or "/root/configs/v6_train_smollm2_1_7b.yaml",
            )
            print("A100 smoke test complete:", res)
        elif action == "train_a100":
            res = run_pilot_train_a100.remote(
                condition=condition,
                placement_arm=placement_arm,
                chain_mix_ratio=chain_mix_ratio,
                lr=lr_override,
                seed=seed,
                max_steps=max_steps,
                full_ckpt_every=ckpt_override,
                schedule=schedule,
                smoke_test=False,
                wandb_enabled=wandb,
                run_tag=run_tag or "v6",
                artifacts_subdir=artifacts_subdir or "v4_1_smollm2_disjoint",
                runs_subdir=runs_subdir or "v6_smollm2_1_7b",
                config_path=config_path or "/root/configs/v6_train_smollm2_1_7b.yaml",
            )
            print("A100 training complete:", res)
        elif action == "eval_a100":
            if not run_name:
                raise ValueError("--run-name is required for --action eval_a100.")
            res = run_eval_checkpoints_a100.remote(
                run_name=run_name,
                artifacts_subdir=artifacts_subdir or "v4_1_smollm2_disjoint",
                runs_subdir=runs_subdir or "v6_smollm2_1_7b",
                eval_config_path=eval_config_path or "/root/configs/v6_eval_smollm2_1_7b.yaml",
            )
            print("A100 eval complete:", res)
        elif action == "level7_1_7b":
            res = run_level7_sweep_1_7b.remote(seed=seed, max_steps=max_steps)
            print("A100 1.7B Level 7 sweep complete:", res)
        elif action == "exp1_single_seed":
            import json as _json

            bg_local = Path("artifacts/exp1_polypythias/bg_sentences_pythia.jsonl")
            bg_sents_local: list[str] = []
            if bg_local.exists():
                for line in bg_local.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    txt = str(_json.loads(line).get("text", "")).strip()
                    if txt:
                        bg_sents_local.append(txt)
                    if len(bg_sents_local) >= 1000:
                        break
            res = run_exp1_single_seed.remote(
                seed_label=run_tag or "weight_seed1",
                repo_id=run_name or "EleutherAI/pythia-160m-weight-seed1-corrected",
                bg_sentences=bg_sents_local,
            )
            print("Exp 1 single seed complete:", res)
        elif action == "icml_rev_eval":
            if not run_name:
                raise ValueError("--run-name is required for --action icml_rev_eval.")
            res = run_icml_rev_eval.remote(
                run_name=run_name,
                runs_subdir=runs_subdir or "icml_rev_v1",
                artifacts_subdir=artifacts_subdir or "v4_1_smollm2_disjoint",
                eval_config_path=eval_config_path or "/root/configs/v4_1_eval_smollm2.yaml",
                pile_cache_slug=condition if condition in ("pythia-160m", "smollm2-360m") else "smollm2-360m",
                eval_mode=schedule if schedule in ("resample_kl", "wk_ablation", "both") else "both",
                output_tag=run_tag,
            )
            print("ICML rev eval complete:", res)
        elif action == "icml_rev_eval_a100":
            if not run_name:
                raise ValueError("--run-name is required for --action icml_rev_eval_a100.")
            res = run_icml_rev_eval_a100.remote(
                run_name=run_name,
                runs_subdir=runs_subdir or "v6_smollm2_1_7b",
                artifacts_subdir=artifacts_subdir or "v4_1_smollm2_disjoint",
                eval_config_path=eval_config_path or "/root/configs/v6_eval_smollm2_1_7b.yaml",
                pile_cache_slug=condition if condition in ("pythia-160m", "smollm2-360m") else "smollm2-360m",
                eval_mode=schedule if schedule in ("resample_kl", "wk_ablation", "both") else "both",
                output_tag=run_tag,
            )
            print("ICML rev A100 eval complete:", res)
        else:
            raise ValueError(
                f"Unknown --action {action!r}; choose cache_pile | smoke_test | train | eval | diagnose | q1_ablate | level7_sweep | n1_screen_a100 | smoke_test_a100 | train_a100 | eval_a100 | level7_1_7b | exp1_single_seed."
            )
