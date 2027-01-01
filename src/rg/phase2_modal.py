"""Hardened Phase 2 Modal App (`rg-phase2`) — Deployed-Only + `.spawn()` Protocol.

Anti-Disruption Guarantees:
  1. Deployed via `modal deploy src/rg/phase2_modal.py` ONLY (no `local_entrypoint`).
     All jobs are triggered asynchronously via `modal.Function.from_name(...).spawn(...)`.
  2. Explicit server-side timeouts and zero silent retries on every function:
       - T4 / A10G training & eval: `timeout=14400` (4h), `startup_timeout=900`, `retries=0`
       - A100-80GB training/eval/L7: `timeout=28800` (8h), `startup_timeout=900`, `retries=0`
       - CPU precache/replay: `timeout=7200` (2h), `startup_timeout=900`, `retries=0`
  3. Atomic `_DONE.json` sentinel written ONLY after both training and evaluation succeed
     and `volume.commit()` completes. Already-done runs return immediately (zero duplicate spend).
  4. Strict Zero-Resume Policy: if a run directory exists without `_DONE.json`, it is deleted
     cleanly (`shutil.rmtree`) before restarting from step 0 (never resume weight-only checkpoints).
  5. HF 429 immunity: `precache_hf_models` caches all model weights/tokenizers onto
     `/vol/hf_cache` once; GPU workers load with `local_files_only=True` first, falling back
     to authenticated `HF_TOKEN` from persistent Modal Secret `rg-phase2-secrets`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from rg.train_core import (
    build_disjoint_pile_cache_from_iter,
    load_chain_jsonl,
    load_train_config,
    run_training,
)
from rg.train_modal import build_modal_run_config, build_run_name

try:
    import modal
except ImportError:  # pragma: no cover - local CPU test environments without `modal`
    modal = None


APP_NAME = "rg-phase2"
VOLUME_NAME = os.environ.get("RG_PHASE2_VOLUME", "rg-phase2-vol")
SECRET_NAME = "rg-phase2-secrets"
VOLUME_MOUNT = "/vol"
HF_CACHE_DIR = f"{VOLUME_MOUNT}/hf_cache"
PILE_CACHE_ROOT = f"{VOLUME_MOUNT}/pile_cache"
RUNS_ROOT = f"{VOLUME_MOUNT}/runs"

A10G_TIMEOUT_SECONDS = 14400   # 4 hours
A100_TIMEOUT_SECONDS = 28800   # 8 hours
CPU_TIMEOUT_SECONDS = 7200     # 2 hours
CANARY_TIMEOUT_SECONDS = 600   # 10 minutes
STARTUP_TIMEOUT_SECONDS = 900  # 15 minutes
ZERO_RETRIES = 0

DONE_SENTINEL_NAME = "_DONE.json"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def prepare_clean_run_dir(run_dir: Path) -> tuple[bool, dict[str, Any] | None]:
    """Enforce atomic `_DONE.json` skip + strict zero-resume cleanup.

    Returns:
        `(True, done_payload)` if `run_dir/_DONE.json` already exists (caller must skip).
        `(False, None)` after removing any partial directory without `_DONE.json` and
        creating a fresh empty `run_dir`.
    """
    done_path = run_dir / DONE_SENTINEL_NAME
    if done_path.exists():
        try:
            payload = json.loads(done_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("status") == "DONE":
                return True, payload
        except Exception:
            # Corrupted sentinel -> treat as incomplete and wipe cleanly
            pass

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return False, None


def write_atomic_done_sentinel(run_dir: Path, payload: dict[str, Any]) -> Path:
    """Atomically write `run_dir/_DONE.json` via temp file + `os.replace`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    out = dict(payload)
    out.setdefault("status", "DONE")
    out.setdefault("completed_at_utc", utc_now_iso())
    tmp_path = run_dir / f"{DONE_SENTINEL_NAME}.tmp"
    final_path = run_dir / DONE_SENTINEL_NAME
    tmp_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, final_path)
    return final_path


def _load_hf_with_local_first(loader_fn: Any, model_id: str, **kwargs: Any) -> Any:
    """Try loading from `/vol/hf_cache` offline first to avoid HF 429s under parallel spawns."""
    try:
        return loader_fn(model_id, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(model_id, local_files_only=False, **kwargs)


def _resolve_root_neurons_path(
    *,
    root_neurons_relpath: str,
    runs_root: Path,
    art_root: Path,
    expected_model_id: str | None = None,
) -> Path:
    """Resolve `root_neurons_pilot.json` from volume-relative override, runs_root, or repo artifacts.

    When `expected_model_id` is provided, candidates whose recorded `model_id` does not match
    are rejected so a 32-layer 360M file can never be loaded for a 24-layer 1.7B model.
    """
    candidates: list[Path] = []
    explicit_override = bool(root_neurons_relpath)
    if root_neurons_relpath:
        p = Path(root_neurons_relpath)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(Path(VOLUME_MOUNT) / p)
            candidates.append(Path("/root") / p)
    candidates.extend(
        [
            runs_root / "root_neurons_pilot.json",
            art_root / "root_neurons_pilot.json",
            Path("/root/artifacts/v6_smollm2_1_7b/root_neurons_pilot.json"),
        ]
    )
    mismatched: list[str] = []
    for idx, cand in enumerate(candidates):
        if not cand.exists():
            continue
        if expected_model_id:
            try:
                meta = json.loads(cand.read_text(encoding="utf-8"))
                found_id = meta.get("model_id")
            except Exception:
                found_id = None
            if found_id and found_id != expected_model_id:
                mismatched.append(f"{cand} (model_id={found_id})")
                if explicit_override and idx < (1 if Path(root_neurons_relpath).is_absolute() else 2):
                    raise ValueError(
                        f"Explicit root_neurons_relpath {cand} has model_id={found_id!r}, "
                        f"expected {expected_model_id!r}"
                    )
                continue
        return cand
    raise FileNotFoundError(
        f"root_neurons_pilot.json matching model_id={expected_model_id!r} not found. "
        f"Candidates: {[str(c) for c in candidates]}; mismatched: {mismatched}"
    )


def _execute_train_and_eval_impl(
    *,
    volume_obj: Any,
    condition: str,
    placement_arm: str,
    chain_mix_ratio: float,
    lr: float | None,
    seed: int,
    max_steps: int,
    full_ckpt_every: int | None,
    schedule: str,
    grad_gate_mode: str | None,
    grad_gate_k: int | None,
    run_tag: str,
    artifacts_subdir: str,
    runs_subdir: str,
    config_path: str,
    eval_config_path: str,
    root_neurons_relpath: str,
    keep_checkpoints: bool,
    high_vram: bool,
) -> dict[str, Any]:
    """Unified full-parameter `R1` training + full checkpoint evaluation + atomic `_DONE.json`."""
    import gc
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg.eval_checkpoints import evaluate_run_checkpoints
    from rg.neuron_screen import load_eval_config

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    volume_obj.reload()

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
        smoke_test=False,
        wandb_enabled=False,
    )

    run_name = build_run_name(cfg, smoke_test=False, run_tag=run_tag)
    runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
    run_dir = runs_root / run_name

    # 1. Atomic skip or strict zero-resume wipe
    already_done, done_payload = prepare_clean_run_dir(run_dir)
    if already_done and done_payload is not None:
        print(f"[SKIP _DONE] {run_name} already completed at {done_payload.get('completed_at_utc')}.", flush=True)
        return {"skipped": True, **done_payload}
    volume_obj.commit()

    model_cfg = cfg["model"]
    data_cfg = cfg.get("data", {})
    slug = str(data_cfg.get("pile_cache_slug") or model_cfg["model_slug"])
    cache_dir = Path(PILE_CACHE_ROOT) / slug
    if not (cache_dir / "train_tokens.npy").exists():
        raise FileNotFoundError(f"Cached replay not found at {cache_dir}. Run cache_pile_replay first.")

    replay_tokens = np.load(cache_dir / "train_tokens.npy", mmap_mode="r")
    val_sequences = np.load(cache_dir / "val_sequences.npy")

    load_kwargs: dict[str, Any] = {}
    if model_cfg.get("revision") is not None:
        load_kwargs["revision"] = model_cfg["revision"]

    tokenizer = _load_hf_with_local_first(AutoTokenizer.from_pretrained, model_cfg["model_id"], **load_kwargs)
    model_load_kw = dict(load_kwargs)
    model_load_kw["dtype"] = torch.float32
    if high_vram:
        model_load_kw["low_cpu_mem_usage"] = False
    model = _load_hf_with_local_first(AutoModelForCausalLM.from_pretrained, model_cfg["model_id"], **model_load_kw)
    if hasattr(model, "tie_weights"):
        model.tie_weights()

    art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
    jsonl_path = art_root / "corpus_pilot" / placement_arm / f"{condition}.jsonl"
    chain_docs = load_chain_jsonl(jsonl_path, tokenizer)

    eff_gate_mode = str(cfg.get("training", {}).get("grad_gate_mode", "unblocked"))
    root_neurons_payload: dict[str, Any] | None = None
    if eff_gate_mode in ("gate_root_neurons", "gate_ctrl_neurons"):
        rn_path = _resolve_root_neurons_path(
            root_neurons_relpath=root_neurons_relpath,
            runs_root=runs_root,
            art_root=art_root,
            expected_model_id=model_cfg["model_id"],
        )
        root_neurons_payload = json.loads(rn_path.read_text(encoding="utf-8"))

    gated_wk_token_ids: list[int] | None = None
    if eff_gate_mode == "gate_wk_embed":
        from rg.grad_gating import collect_wk_token_ids_from_chains

        gated_wk_token_ids = collect_wk_token_ids_from_chains(
            json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        )

    def _commit_cb(event: str) -> None:
        volume_obj.commit()
        print(f"[rg-phase2 commit] {run_name}: {event}", flush=True)

    # 2. Full-parameter R1 continued pretraining
    t_train0 = time.time()
    train_summary = run_training(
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
    train_elapsed = round(time.time() - t_train0, 2)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Full checkpoint evaluation on the same GPU
    t_eval0 = time.time()
    eval_cfg = load_eval_config(eval_config_path)
    chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
    eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))
    rn_eval_path = _resolve_root_neurons_path(
        root_neurons_relpath=root_neurons_relpath,
        runs_root=runs_root,
        art_root=art_root,
        expected_model_id=str(eval_cfg.get("model_id") or model_cfg["model_id"]),
    )
    eval_root_neurons = json.loads(rn_eval_path.read_text(encoding="utf-8"))
    bg_slug = str(eval_cfg.get("pile_cache_slug") or eval_cfg.get("model_slug", slug))
    bg_jsonl = Path(PILE_CACHE_ROOT) / bg_slug / "bg_sentences.jsonl"

    def _full_loader(path: Path) -> torch.nn.Module:
        kw: dict[str, Any] = {"dtype": torch.float32}
        if high_vram:
            kw["low_cpu_mem_usage"] = False
        m = AutoModelForCausalLM.from_pretrained(path, **kw)
        if hasattr(m, "tie_weights"):
            m.tie_weights()
        return m

    eval_out_path = run_dir / "eval_summary.json"
    eval_summary = evaluate_run_checkpoints(
        run_dir=run_dir,
        base_model=None,
        tokenizer=tokenizer,
        chains=chains,
        eval_probes=eval_probes,
        root_neurons=eval_root_neurons,
        eval_config=eval_cfg,
        bg_jsonl_path=bg_jsonl if bg_jsonl.exists() else None,
        output_path=eval_out_path,
        device="cuda",
        full_model_loader=_full_loader,
    )
    eval_elapsed = round(time.time() - t_eval0, 2)
    volume_obj.commit()

    # 4. Optional checkpoint pruning ONLY AFTER eval_summary.json is verified & committed
    pruned_ckpts = False
    if (not keep_checkpoints) and eval_out_path.exists() and eval_out_path.stat().st_size > 1024:
        ckpt_dir = run_dir / "checkpoints_full"
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
            pruned_ckpts = True

    # 5. Atomic _DONE.json sentinel + final volume commit
    done_payload_out = {
        "status": "DONE",
        "run_name": run_name,
        "runs_subdir": runs_subdir,
        "model_id": model_cfg["model_id"],
        "revision": model_cfg.get("revision"),
        "condition": condition,
        "placement_arm": placement_arm,
        "grad_gate_mode": eff_gate_mode,
        "seed": int(seed),
        "max_steps": int(max_steps),
        "final_val_loss": train_summary.get("final_val_loss"),
        "checkpoint_steps": eval_summary.get("checkpoint_steps", []),
        "keep_checkpoints": bool(keep_checkpoints),
        "checkpoints_pruned_after_eval": pruned_ckpts,
        "train_elapsed_seconds": train_elapsed,
        "eval_elapsed_seconds": eval_elapsed,
        "total_elapsed_seconds": round(time.time() - t0, 2),
        "completed_at_utc": utc_now_iso(),
    }
    write_atomic_done_sentinel(run_dir, done_payload_out)
    volume_obj.commit()
    print(f"[DONE] {run_name} in {done_payload_out['total_elapsed_seconds']}s (train={train_elapsed}s, eval={eval_elapsed}s).", flush=True)
    return done_payload_out


if modal is not None:
    app = modal.App(APP_NAME)
    if VOLUME_NAME == "rg-phase2-vol":
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    else:
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    phase2_secrets = [modal.Secret.from_name(SECRET_NAME)]

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch>=2.4",
            "transformers>=4.46",
            "tokenizers>=0.20",
            "datasets>=2.18",
            "zstandard>=0.22",
            "pyyaml>=6.0",
            "numpy>=1.24",
            "wordfreq>=3.1",
            "wandb>=0.17",
            "huggingface_hub>=0.25",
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
        secrets=phase2_secrets,
        gpu="T4",
        memory=8192,
        timeout=CANARY_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_canary_check(canary_tag: str = "step1_canary") -> dict[str, Any]:
        """1-minute canary confirming GPU access, HF_TOKEN injection, volume.commit(), and _DONE.json."""
        import torch
        from transformers import AutoTokenizer

        t0 = time.time()
        volume.reload()
        run_dir = Path(RUNS_ROOT) / "canary" / canary_tag
        run_dir.mkdir(parents=True, exist_ok=True)

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "NONE"
        hf_token_present = bool(os.environ.get("HF_TOKEN"))
        wandb_key_present = bool(os.environ.get("WANDB_API_KEY"))

        # Quick tiny tensor op on GPU + tokenizer access check (no large download)
        x = torch.randn(64, 64, device="cuda" if cuda_ok else "cpu")
        norm_val = float((x @ x.T).norm().item())
        tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step64000")
        tok_len = len(tok)

        corpora_check = {
            "v3_1_sep_full": Path("/root/artifacts/v3_1_pythia160m_disjoint/corpus_pilot/separate/full_chain.jsonl").exists(),
            "v3_1_coocc_full": Path("/root/artifacts/v3_1_pythia160m_disjoint/corpus_pilot/co_occurring/full_chain.jsonl").exists(),
            "v4_1_sep_direct": Path("/root/artifacts/v4_1_smollm2_disjoint/corpus_pilot/separate/direct_1hop.jsonl").exists(),
            "v4_1_sep_shuf": Path("/root/artifacts/v4_1_smollm2_disjoint/corpus_pilot/separate/shuffled_assoc.jsonl").exists(),
            "v4_1_coocc_full": Path("/root/artifacts/v4_1_smollm2_disjoint/corpus_pilot/co_occurring/full_chain.jsonl").exists(),
            "v4_1_batch2_full": Path("/root/artifacts/v4_1_smollm2_batch2/corpus_pilot/separate/full_chain.jsonl").exists(),
        }
        assert cuda_ok, "CUDA GPU unavailable in canary container!"
        assert hf_token_present, "HF_TOKEN missing from rg-phase2-secrets!"
        assert all(corpora_check.values()), f"Missing required corpora in image: {corpora_check}"

        payload = {
            "status": "DONE",
            "canary_tag": canary_tag,
            "cuda_ok": cuda_ok,
            "gpu_name": gpu_name,
            "hf_token_present": hf_token_present,
            "wandb_key_present": wandb_key_present,
            "pythia_vocab_len": tok_len,
            "gpu_matmul_norm": round(norm_val, 4),
            "corpora_check": corpora_check,
            "elapsed_seconds": round(time.time() - t0, 2),
            "completed_at_utc": utc_now_iso(),
        }
        write_atomic_done_sentinel(run_dir, payload)
        volume.commit()
        print(f"[CANARY PASS] {payload}", flush=True)
        return payload

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        cpu=4.0,
        memory=16384,
        timeout=CPU_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def precache_hf_models(
        models: Sequence[tuple[str, str | None]] = (
            ("EleutherAI/pythia-160m", "step64000"),
            ("EleutherAI/pythia-410m", "step64000"),
            ("EleutherAI/pythia-1.4b", "step64000"),
            ("HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints", "step-1280000"),
            ("HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints", "step-2500000"),
        ),
    ) -> dict[str, Any]:
        """Pre-download required HF model weights + tokenizers onto `/vol/hf_cache` once."""
        from huggingface_hub import snapshot_download

        t0 = time.time()
        volume.reload()
        cached: list[dict[str, Any]] = []
        for model_id, revision in models:
            mt0 = time.time()
            kw: dict[str, Any] = {
                "cache_dir": HF_CACHE_DIR,
                "ignore_patterns": ["*.h5", "*.ot", "*.msgpack", "flax_*", "tf_*"],
            }
            if revision is not None:
                kw["revision"] = revision
            local_dir = snapshot_download(model_id, **kw)
            volume.commit()
            rec = {
                "model_id": model_id,
                "revision": revision,
                "local_dir": str(local_dir),
                "elapsed_seconds": round(time.time() - mt0, 2),
            }
            cached.append(rec)
            print(f"[precache_hf_models] Cached {model_id}@{revision} in {rec['elapsed_seconds']}s", flush=True)

        sentinel_dir = Path(HF_CACHE_DIR) / "_precache_status"
        payload = {
            "status": "DONE",
            "models": cached,
            "total_elapsed_seconds": round(time.time() - t0, 2),
            "completed_at_utc": utc_now_iso(),
        }
        write_atomic_done_sentinel(sentinel_dir, payload)
        volume.commit()
        return payload

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        cpu=4.0,
        memory=16384,
        timeout=CPU_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def cache_pile_replay(
        config_path: str = "/root/configs/v3_1_train_pythia.yaml",
        force_rebuild: bool = False,
    ) -> dict[str, Any]:
        """Build disjoint replay cache (`bg_sentences.jsonl`, `val_sequences.npy`, `train_tokens.npy`) on Volume."""
        from datasets import load_dataset
        from transformers import AutoTokenizer

        volume.reload()
        cfg = load_train_config(config_path)
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        tr_cfg = cfg["training"]

        slug = str(data_cfg.get("pile_cache_slug") or model_cfg["model_slug"])
        out_dir = Path(PILE_CACHE_ROOT) / slug
        meta_path = out_dir / "cache_meta.json"
        if meta_path.exists() and (out_dir / "train_tokens.npy").exists() and not force_rebuild:
            print(f"[cache_pile_replay] Existing cache found at {out_dir}; skipping.", flush=True)
            return json.loads(meta_path.read_text(encoding="utf-8"))

        load_kwargs: dict[str, Any] = {}
        if model_cfg.get("revision") is not None:
            load_kwargs["revision"] = model_cfg["revision"]
        tokenizer = _load_hf_with_local_first(AutoTokenizer.from_pretrained, model_cfg["model_id"], **load_kwargs)

        dataset_id = str(data_cfg.get("pile_dataset", "monology/pile-uncopyrighted"))
        dataset_cfg = data_cfg.get("pile_dataset_config")
        fallback_dataset_id = data_cfg.get("pile_fallback_dataset")
        split = str(data_cfg.get("pile_split", "train"))

        def _make_text_iter(ds_id: str, ds_cfg: str | None):
            ds = load_dataset(ds_id, ds_cfg, split=split, streaming=True) if ds_cfg else load_dataset(ds_id, split=split, streaming=True)
            for row in ds:
                txt = row.get("text", "")
                if isinstance(txt, str) and txt.strip():
                    yield txt

        try:
            meta = build_disjoint_pile_cache_from_iter(
                _make_text_iter(dataset_id, str(dataset_cfg) if dataset_cfg else None),
                tokenizer=tokenizer,
                output_dir=out_dir,
                seq_len=int(tr_cfg.get("seq_len", 512)),
                target_bg_sentences=int(data_cfg.get("pile_cache_bg_sentences", 1500)),
                target_val_sequences=int(data_cfg.get("pile_cache_val_sequences", 100)),
                target_train_tokens=int(data_cfg.get("pile_cache_train_tokens", 20_000_000)),
            )
            meta["dataset_source"] = f"{dataset_id}:{dataset_cfg}" if dataset_cfg else dataset_id
        except Exception as exc:
            if not fallback_dataset_id:
                raise
            print(f"[cache_pile_replay] Primary {dataset_id} failed ({exc}); falling back to {fallback_dataset_id}.", flush=True)
            meta = build_disjoint_pile_cache_from_iter(
                _make_text_iter(str(fallback_dataset_id), None),
                tokenizer=tokenizer,
                output_dir=out_dir,
                seq_len=int(tr_cfg.get("seq_len", 512)),
                target_bg_sentences=int(data_cfg.get("pile_cache_bg_sentences", 1500)),
                target_val_sequences=int(data_cfg.get("pile_cache_val_sequences", 100)),
                target_train_tokens=int(data_cfg.get("pile_cache_train_tokens", 20_000_000)),
            )
            meta["dataset_source"] = str(fallback_dataset_id)

        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        volume.commit()
        print(f"[cache_pile_replay] Committed {out_dir}: {meta}", flush=True)
        return meta

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        gpu="A10G",
        memory=16384,
        timeout=A10G_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_n1_screen_a10g(
        *,
        artifacts_subdir: str,
        out_subdir: str,
        eval_config_path: str,
    ) -> dict[str, Any]:
        """Screen N1 pre-training root neurons on A10G (for Pythia-410M or SmolLM2-360M Batch 2)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from rg.neuron_screen import load_eval_config, screen_root_neurons

        t0 = time.time()
        volume.reload()
        out_dir = Path(RUNS_ROOT) / out_subdir
        done, payload = prepare_clean_run_dir(out_dir)
        if done and payload is not None:
            return {"skipped": True, **payload}

        cfg = load_eval_config(eval_config_path)
        art_root = Path("/root/artifacts") / artifacts_subdir
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = _load_hf_with_local_first(AutoTokenizer.from_pretrained, cfg["model_id"], **load_kwargs)
        model = _load_hf_with_local_first(
            AutoModelForCausalLM.from_pretrained,
            cfg["model_id"],
            dtype=torch.float32,
            **load_kwargs,
        )
        if hasattr(model, "tie_weights"):
            model.tie_weights()

        cfg.setdefault("screening", {})["device"] = "cuda"
        cfg.setdefault("probes", {})["device"] = "cuda"
        out_path = out_dir / "root_neurons_pilot.json"
        res = screen_root_neurons(
            model=model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            config=cfg,
            output_path=out_path,
        )
        done_out = {
            "status": "DONE",
            "out_subdir": out_subdir,
            "model_id": cfg["model_id"],
            "revision": cfg.get("revision"),
            "output_path": str(out_path),
            "n_chains": len(res.get("chains", {})),
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        write_atomic_done_sentinel(out_dir, done_out)
        volume.commit()
        return done_out

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=A100_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_n1_screen_a100(
        *,
        artifacts_subdir: str,
        out_subdir: str,
        eval_config_path: str,
    ) -> dict[str, Any]:
        """Screen N1 pre-training root neurons on A100-80GB (for Pythia-410M/1.4B, SmolLM2-360M/1.7B Batch 2)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from rg.neuron_screen import load_eval_config, screen_root_neurons

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        t0 = time.time()
        volume.reload()
        out_dir = Path(RUNS_ROOT) / out_subdir
        done, payload = prepare_clean_run_dir(out_dir)
        if done and payload is not None:
            return {"skipped": True, **payload}

        cfg = load_eval_config(eval_config_path)
        art_root = Path("/root/artifacts") / artifacts_subdir
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        load_kwargs: dict[str, Any] = {}
        if cfg.get("revision") is not None:
            load_kwargs["revision"] = cfg["revision"]
        tokenizer = _load_hf_with_local_first(AutoTokenizer.from_pretrained, cfg["model_id"], **load_kwargs)
        model = _load_hf_with_local_first(
            AutoModelForCausalLM.from_pretrained,
            cfg["model_id"],
            dtype=torch.float32,
            low_cpu_mem_usage=False,
            **load_kwargs,
        )
        if hasattr(model, "tie_weights"):
            model.tie_weights()

        cfg.setdefault("screening", {})["device"] = "cuda"
        cfg.setdefault("probes", {})["device"] = "cuda"
        out_path = out_dir / "root_neurons_pilot.json"
        res = screen_root_neurons(
            model=model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            config=cfg,
            output_path=out_path,
        )
        done_out = {
            "status": "DONE",
            "out_subdir": out_subdir,
            "model_id": cfg["model_id"],
            "revision": cfg.get("revision"),
            "output_path": str(out_path),
            "n_chains": len(res.get("chains", {})),
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        write_atomic_done_sentinel(out_dir, done_out)
        volume.commit()
        return done_out

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        gpu="A10G",
        memory=16384,
        timeout=A10G_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_train_and_eval_a10g(
        *,
        condition: str = "full_chain",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.06,
        lr: float | None = None,
        seed: int = 42,
        max_steps: int = 2500,
        full_ckpt_every: int | None = 500,
        schedule: str = "E1",
        grad_gate_mode: str | None = None,
        grad_gate_k: int | None = None,
        run_tag: str = "p2",
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        runs_subdir: str = "wave1",
        config_path: str = "/root/configs/v4_1_train_smollm2.yaml",
        eval_config_path: str = "/root/configs/v4_1_eval_smollm2.yaml",
        root_neurons_relpath: str = "",
        keep_checkpoints: bool = False,
    ) -> dict[str, Any]:
        """Full-parameter R1 training + full checkpoint eval on A10G with atomic `_DONE.json`."""
        return _execute_train_and_eval_impl(
            volume_obj=volume,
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
            run_tag=run_tag,
            artifacts_subdir=artifacts_subdir,
            runs_subdir=runs_subdir,
            config_path=config_path,
            eval_config_path=eval_config_path,
            root_neurons_relpath=root_neurons_relpath,
            keep_checkpoints=keep_checkpoints,
            high_vram=False,
        )

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=A100_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_train_and_eval_a100(
        *,
        condition: str = "full_chain",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.06,
        lr: float | None = None,
        seed: int = 137,
        max_steps: int = 2000,
        full_ckpt_every: int | None = 1000,
        schedule: str = "E1",
        grad_gate_mode: str | None = None,
        grad_gate_k: int | None = None,
        run_tag: str = "p2",
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        runs_subdir: str = "wave2_1_7b",
        config_path: str = "/root/configs/v6_train_smollm2_1_7b.yaml",
        eval_config_path: str = "/root/configs/v6_eval_smollm2_1_7b.yaml",
        root_neurons_relpath: str = "",
        keep_checkpoints: bool = False,
    ) -> dict[str, Any]:
        """Full-parameter R1 training + full checkpoint eval on A100-80GB with atomic `_DONE.json`."""
        return _execute_train_and_eval_impl(
            volume_obj=volume,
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
            run_tag=run_tag,
            artifacts_subdir=artifacts_subdir,
            runs_subdir=runs_subdir,
            config_path=config_path,
            eval_config_path=eval_config_path,
            root_neurons_relpath=root_neurons_relpath,
            keep_checkpoints=keep_checkpoints,
            high_vram=True,
        )

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        gpu="H100",
        memory=32768,
        timeout=A100_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_train_and_eval_h100(
        *,
        condition: str = "full_chain",
        placement_arm: str = "separate",
        chain_mix_ratio: float = 0.06,
        lr: float | None = None,
        seed: int = 137,
        max_steps: int = 2000,
        full_ckpt_every: int | None = 1000,
        schedule: str = "E1",
        grad_gate_mode: str | None = None,
        grad_gate_k: int | None = None,
        run_tag: str = "p2",
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        runs_subdir: str = "wave5_coocc",
        config_path: str = "/root/configs/v6_train_smollm2_1_7b.yaml",
        eval_config_path: str = "/root/configs/v6_eval_smollm2_1_7b.yaml",
        root_neurons_relpath: str = "",
        keep_checkpoints: bool = False,
    ) -> dict[str, Any]:
        """Full-parameter R1 training + full checkpoint eval on H100 with atomic `_DONE.json`."""
        return _execute_train_and_eval_impl(
            volume_obj=volume,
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
            run_tag=run_tag,
            artifacts_subdir=artifacts_subdir,
            runs_subdir=runs_subdir,
            config_path=config_path,
            eval_config_path=eval_config_path,
            root_neurons_relpath=root_neurons_relpath,
            keep_checkpoints=keep_checkpoints,
            high_vram=True,
        )

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=A100_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_level7_full_a100(
        *,
        model_id: str = "HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints",
        revision: str | None = "step-2500000",
        artifacts_subdir: str = "v4_1_smollm2_disjoint",
        runs_subdir: str = "wave2_1_7b",
        fc_run_name: str = "",
        mk_run_name: str = "",
        root_neurons_relpath: str = "",
        pile_cache_slug: str = "smollm2-360m",
        seed: int = 137,
        out_subdir: str = "wave2_level7_1_7b_s137",
        run_module_7b: bool = True,
        exclude_early_layers: tuple[int, ...] = (0, 1, 2),
        prune_source_ckpts_after: bool = False,
    ) -> dict[str, Any]:
        """Run Level 7 Modules 7A, 7B (optional patching & steering), and 7C on A100-80GB."""
        import gc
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

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        t0 = time.time()
        volume.reload()

        out_dir = Path(RUNS_ROOT) / out_subdir
        done, payload = prepare_clean_run_dir(out_dir)
        if done and payload is not None:
            return {"skipped": True, **payload}

        def _load_clean(path_or_id: str | Path, rev: str | None = None) -> torch.nn.Module:
            kw: dict[str, Any] = {"dtype": torch.float32, "low_cpu_mem_usage": False}
            if rev is not None:
                kw["revision"] = rev
            if isinstance(path_or_id, Path):
                m = AutoModelForCausalLM.from_pretrained(path_or_id, **kw)
            else:
                m = _load_hf_with_local_first(AutoModelForCausalLM.from_pretrained, str(path_or_id), **kw)
            if hasattr(m, "tie_weights"):
                m.tie_weights()
            return m

        art_root = Path("/root/artifacts") / artifacts_subdir
        runs_root = Path(RUNS_ROOT) / runs_subdir
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))
        rn_path = _resolve_root_neurons_path(
            root_neurons_relpath=root_neurons_relpath,
            runs_root=runs_root,
            art_root=art_root,
            expected_model_id=model_id,
        )
        p1_rn = json.loads(rn_path.read_text(encoding="utf-8"))

        tok_kw: dict[str, Any] = {}
        if revision is not None:
            tok_kw["revision"] = revision
        tokenizer = _load_hf_with_local_first(AutoTokenizer.from_pretrained, model_id, **tok_kw)

        fc_dir = runs_root / fc_run_name
        mk_dir = runs_root / mk_run_name
        fc_ckpts = _discover_full_checkpoints(fc_dir)
        mk_ckpts = _discover_full_checkpoints(mk_dir)
        fc_model = _load_clean(fc_ckpts[-1][2])
        mk_model = _load_clean(mk_ckpts[-1][2])

        neuron_sets = screen_all_level7_neuron_sets(
            full_chain_model=fc_model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            p1_root_neurons=p1_rn,
            exclude_early_layers=exclude_early_layers,
            k_values=(1, 5, 10, 20),
            batch_size=16,
            device="cuda",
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
            device="cuda",
        )

        per_seed_payload: dict[str, Any] = {"module_7a": m7a}
        module_7b_labels: list[list[str]] = []
        if run_module_7b:
            m7b = run_module_7b_patching_and_steering(
                donor_model=fc_model,
                recipient_model=mk_model,
                recipient_label="masked",
                tokenizer=tokenizer,
                chains=chains,
                eval_probes=eval_probes,
                neuron_sets={"q1_pure_attr": neuron_sets["q1_pure_attr"], "p1_pretrain": neuron_sets["p1_pretrain"]},
                k_values=(5, 10, 20),
                steering_alphas=(0.5, 1.0, 2.0),
                batch_size=16,
                device="cuda",
            )
            per_seed_payload["module_7b_masked"] = m7b
            module_7b_labels.append(["module_7b_masked", "masked"])

        del mk_model
        gc.collect()
        torch.cuda.empty_cache()

        base_model = _load_clean(model_id, rev=revision)
        bg_raw = load_background_sentences(
            bg_jsonl_path=Path(PILE_CACHE_ROOT) / pile_cache_slug / "bg_sentences.jsonl",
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
            device="cuda",
            seed=int(seed),
        )
        per_seed_payload["module_7c"] = m7c

        del base_model, fc_model
        gc.collect()
        torch.cuda.empty_cache()

        result_payload = {
            "model_id": model_id,
            "revision": revision,
            "seed": int(seed),
            "fc_run_name": fc_run_name,
            "mk_run_name": mk_run_name,
            "module_7b_labels": module_7b_labels,
            "per_seed": {str(seed): per_seed_payload},
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        out_json = out_dir / "level7_results.json"
        out_json.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        volume.commit()

        if prune_source_ckpts_after and out_json.exists() and out_json.stat().st_size > 1024:
            for src_dir in (fc_dir, mk_dir):
                ck = src_dir / "checkpoints_full"
                if ck.exists():
                    shutil.rmtree(ck)

        done_out = {
            "status": "DONE",
            "out_subdir": out_subdir,
            "output_json": str(out_json),
            "run_module_7b": bool(run_module_7b),
            "elapsed_seconds": result_payload["elapsed_seconds"],
        }
        write_atomic_done_sentinel(out_dir, done_out)
        volume.commit()
        print(f"[LEVEL7 DONE] {out_subdir} in {done_out['elapsed_seconds']}s.", flush=True)
        return done_out

    @app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        secrets=phase2_secrets,
        gpu="A100-80GB",
        memory=32768,
        timeout=A100_TIMEOUT_SECONDS,
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        retries=ZERO_RETRIES,
    )
    def run_eval_only_a100(
        *,
        run_name: str,
        runs_subdir: str,
        artifacts_subdir: str,
        eval_config_path: str,
        root_neurons_relpath: str = "",
        keep_checkpoints: bool = False,
    ) -> dict[str, Any]:
        """Run full checkpoint evaluation on an already-completed training run (`train_summary.json` present).

        Does NOT resume or run any training steps; solely evaluates committed checkpoints,
        optionally prunes `checkpoints_full`, and writes atomic `_DONE.json`.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rg.eval_checkpoints import evaluate_run_checkpoints
        from rg.neuron_screen import load_eval_config

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        t0 = time.time()
        volume.reload()

        runs_root = Path(RUNS_ROOT) / runs_subdir if runs_subdir else Path(RUNS_ROOT)
        run_dir = runs_root / run_name
        done_path = run_dir / DONE_SENTINEL_NAME
        if done_path.exists():
            payload = json.loads(done_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("status") == "DONE":
                print(f"[SKIP _DONE] {run_name} already completed.", flush=True)
                return {"skipped": True, **payload}

        train_summary_path = run_dir / "train_summary.json"
        if not train_summary_path.exists():
            raise FileNotFoundError(
                f"Cannot run eval-only on {run_dir}: train_summary.json missing (training did not complete)."
            )
        train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
        run_cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8")) if (run_dir / "run_config.json").exists() else {}

        eval_cfg = load_eval_config(eval_config_path)
        art_root = Path("/root/artifacts") / artifacts_subdir if artifacts_subdir else Path("/root/artifacts")
        chains = json.loads((art_root / "chains_pilot.json").read_text(encoding="utf-8"))
        eval_probes = json.loads((art_root / "eval_probes_pilot.json").read_text(encoding="utf-8"))

        model_id = str(eval_cfg["model_id"])
        revision = eval_cfg.get("revision")
        rn_eval_path = _resolve_root_neurons_path(
            root_neurons_relpath=root_neurons_relpath,
            runs_root=runs_root,
            art_root=art_root,
            expected_model_id=model_id,
        )
        eval_root_neurons = json.loads(rn_eval_path.read_text(encoding="utf-8"))

        tok_kw: dict[str, Any] = {}
        if revision is not None:
            tok_kw["revision"] = revision
        tokenizer = _load_hf_with_local_first(AutoTokenizer.from_pretrained, model_id, **tok_kw)

        bg_slug = str(eval_cfg.get("pile_cache_slug") or eval_cfg.get("model_slug", "smollm2-360m"))
        bg_jsonl = Path(PILE_CACHE_ROOT) / bg_slug / "bg_sentences.jsonl"

        def _full_loader(path: Path) -> torch.nn.Module:
            m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, low_cpu_mem_usage=False)
            if hasattr(m, "tie_weights"):
                m.tie_weights()
            return m

        eval_out_path = run_dir / "eval_summary.json"
        eval_summary = evaluate_run_checkpoints(
            run_dir=run_dir,
            base_model=None,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            root_neurons=eval_root_neurons,
            eval_config=eval_cfg,
            bg_jsonl_path=bg_jsonl if bg_jsonl.exists() else None,
            output_path=eval_out_path,
            device="cuda",
            full_model_loader=_full_loader,
        )
        eval_elapsed = round(time.time() - t0, 2)
        volume.commit()

        pruned_ckpts = False
        if (not keep_checkpoints) and eval_out_path.exists() and eval_out_path.stat().st_size > 1024:
            ckpt_dir = run_dir / "checkpoints_full"
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
                pruned_ckpts = True

        tr_cfg = run_cfg.get("training", {})
        done_payload_out = {
            "status": "DONE",
            "run_name": run_name,
            "runs_subdir": runs_subdir,
            "model_id": model_id,
            "revision": revision,
            "condition": run_cfg.get("data", {}).get("condition"),
            "placement_arm": run_cfg.get("data", {}).get("placement_arm"),
            "grad_gate_mode": tr_cfg.get("grad_gate_mode", "unblocked"),
            "seed": int(tr_cfg.get("seed", 0)),
            "max_steps": int(tr_cfg.get("max_steps", 0)),
            "final_val_loss": train_summary.get("final_val_loss"),
            "checkpoint_steps": eval_summary.get("checkpoint_steps", []),
            "keep_checkpoints": bool(keep_checkpoints),
            "checkpoints_pruned_after_eval": pruned_ckpts,
            "eval_only_recovery": True,
            "eval_elapsed_seconds": eval_elapsed,
            "completed_at_utc": utc_now_iso(),
        }
        write_atomic_done_sentinel(run_dir, done_payload_out)
        volume.commit()
        print(f"[EVAL-ONLY DONE] {run_name} in {eval_elapsed}s (pruned={pruned_ckpts}).", flush=True)
        return done_payload_out
