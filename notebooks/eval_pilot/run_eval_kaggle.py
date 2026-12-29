"""Headless Kaggle 2x T4 Evaluation Runner for Stage 0 Pilot Checkpoints.

Designed for background execution independent of browser/local internet via:
    kaggle kernels push -p notebooks/eval_pilot --accelerator NvidiaTeslaT4

Credentials Policy:
  - NEVER hardcodes API keys or tokens.
  - Reads optional secrets (`HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`,
    `RG_RUN_NAME`, `RG_MODAL_VOLUME`, `RG_HF_REPO`) cleanly via
    `kaggle_secrets.UserSecretsClient()` with `os.environ.get(...)` fallback for
    local CPU testing.

Checkpoint Discovery Order:
  1. Explicit `--run-dir` CLI arg or `RG_RUN_DIR` env var.
  2. Attached Kaggle Dataset under `/kaggle/input/**` containing `checkpoints_mlp/`.
  3. Optional pull from Modal Volume v2 (`RG_MODAL_VOLUME` + `RG_RUN_NAME`) when
     `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` are provided via Kaggle Secrets.
  4. Optional pull from Hugging Face Hub repo (`RG_HF_REPO`) when configured.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from Kaggle UserSecretsClient with os.environ fallback (never hardcoded)."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        val = UserSecretsClient().get_secret(name)
        if val:
            return str(val)
    except Exception:
        pass
    return os.environ.get(name, default)


def _ensure_repo_on_path() -> Path:
    """Locate the repository root (Kaggle input dataset or local checkout) and add `src/` to sys.path."""
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else Path.cwd(),
        Path("/kaggle/input/recursive-generalisation"),
        Path("/kaggle/working/recursive_generalisation"),
    ]
    for root in candidates:
        src_dir = root / "src"
        if (src_dir / "rg" / "eval_checkpoints.py").exists():
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            return root
    return Path.cwd()


def _discover_or_fetch_run_dir(explicit_run_dir: str | None, work_dir: Path) -> Path:
    """Locate a training run directory locally, in `/kaggle/input`, or fetch from Modal/HF."""
    if explicit_run_dir:
        p = Path(explicit_run_dir)
        if p.exists():
            return p
        raise FileNotFoundError(f"Explicit --run-dir not found: {p}")

    env_dir = os.environ.get("RG_RUN_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)

    # Scan `/kaggle/input` for a mounted dataset containing `checkpoints_mlp`
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for ckpt_dir in kaggle_input.rglob("checkpoints_mlp"):
            if ckpt_dir.is_dir():
                return ckpt_dir.parent

    # Optional fetch from Modal Volume v2 using Kaggle Secrets
    modal_vol = get_secret("RG_MODAL_VOLUME")
    run_name = get_secret("RG_RUN_NAME")
    modal_id = get_secret("MODAL_TOKEN_ID")
    modal_sec = get_secret("MODAL_TOKEN_SECRET")
    if modal_vol and run_name and modal_id and modal_sec:
        env = dict(os.environ)
        env["MODAL_TOKEN_ID"] = modal_id
        env["MODAL_TOKEN_SECRET"] = modal_sec
        dest = work_dir / "fetched_run"
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["modal", "volume", "get", modal_vol, f"runs/{run_name}", str(dest)],
            check=True,
            env=env,
        )
        candidate = dest / run_name
        return candidate if candidate.exists() else dest

    # Optional fetch from Hugging Face Hub repo
    hf_repo = get_secret("RG_HF_REPO")
    if hf_repo:
        from huggingface_hub import snapshot_download

        dest = work_dir / "hf_run"
        snapshot_download(
            repo_id=hf_repo,
            local_dir=str(dest),
            token=get_secret("HF_TOKEN"),
        )
        return dest

    raise FileNotFoundError(
        "Could not locate checkpoint run directory. Pass --run-dir, attach a Kaggle dataset "
        "containing `checkpoints_mlp/`, or configure Kaggle Secrets (`RG_MODAL_VOLUME` + `RG_RUN_NAME`)."
    )


def write_markdown_report(summary: dict[str, Any], report_path: Path) -> None:
    """Write a concise human-readable Markdown report alongside `eval_summary.json`."""
    lines = [
        "# Stage 0 Pilot Checkpoint Evaluation Report",
        "",
        f"- **Run dir:** `{summary.get('run_dir')}`",
        f"- **Model:** `{summary.get('model_id')}` (`{summary.get('revision')}`)",
        f"- **MLP checkpoints evaluated:** `{summary.get('mlp_checkpoint_steps')}`",
        f"- **Background sentences used:** `{summary.get('background_sentences_used')}`",
        "",
        "## Trajectory Summary (`k = max(k_values)`)",
        "",
        "| Chain | Contiguous Reach | Furthest Hop | `endpoint` Final AUROC | `endpoint` `t_onset` |",
        "|---|---:|---|---:|---:|",
    ]
    max_k = str(max(summary.get("k_values", [10])))
    for cid, cdata in summary.get("trajectory_analysis", {}).items():
        rn = cdata.get(max_k, {}).get("root_neurons", {})
        reach = rn.get("discrete_reach", {})
        ep_cont = rn.get("continuous", {}).get("endpoint", {})
        lines.append(
            f"| `{cid}` | {reach.get('contiguous_reach', 0)} (`{reach.get('contiguous_reach_name', 'none')}`) "
            f"| `{reach.get('furthest_passing_hop_name', 'none')}` "
            f"| {ep_cont.get('final_auroc', 'n/a')} "
            f"| {ep_cont.get('auroc_onset', {}).get('t_onset', 'None')} |"
        )

    lines.extend(["", "## MLP-Only vs Full-Model Fidelity Cross-Check", ""])
    for lbl, fid in summary.get("mlp_vs_full_fidelity", {}).items():
        lines.append(
            f"- **{lbl}** (step `{fid['step']}`): `max_abs_auroc_diff = {fid['max_abs_auroc_diff']:.4f}` "
            f"(drift flagged: `{fid['drift_divergence_flagged']}`)"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Headless Kaggle/local checkpoint evaluator.")
    parser.add_argument("--run-dir", type=str, default=None, help="Path to checkpoint run directory.")
    parser.add_argument("--eval-config", type=str, default=None, help="Path to eval_pilot.yaml.")
    parser.add_argument("--bg-jsonl", type=str, default=None, help="Path to cached bg_sentences.jsonl.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for eval_summary.json.")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cuda' or 'cpu').")
    args = parser.parse_args(argv)

    repo_root = _ensure_repo_on_path()

    hf_token = get_secret("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    work_dir = Path(args.output_dir) if args.output_dir else (
        Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd() / "eval_output"
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    run_dir = _discover_or_fetch_run_dir(args.run_dir, work_dir)
    eval_cfg_path = Path(args.eval_config) if args.eval_config else (repo_root / "configs" / "eval_pilot.yaml")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg.eval_checkpoints import evaluate_run_checkpoints
    from rg.neuron_screen import load_eval_config

    cfg = load_eval_config(eval_cfg_path)
    chains_path = Path(cfg["chains_path"])
    if not chains_path.is_absolute() and not chains_path.exists():
        chains_path = repo_root / chains_path
    probes_path = Path(cfg["eval_probes_path"])
    if not probes_path.is_absolute() and not probes_path.exists():
        probes_path = repo_root / probes_path
    rn_path = Path(cfg.get("output_dir", "artifacts")) / "root_neurons_pilot.json"
    if not rn_path.is_absolute() and not rn_path.exists():
        rn_path = repo_root / rn_path

    chains = json.loads(chains_path.read_text(encoding="utf-8"))
    eval_probes = json.loads(probes_path.read_text(encoding="utf-8"))
    root_neurons = json.loads(rn_path.read_text(encoding="utf-8"))

    target_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if target_device == "cuda" else torch.float32
    load_kwargs: dict[str, Any] = {}
    if cfg.get("revision") is not None:
        load_kwargs["revision"] = cfg["revision"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)
    base_model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=dtype, **load_kwargs)

    out_json = work_dir / "eval_summary.json"
    summary = evaluate_run_checkpoints(
        run_dir=run_dir,
        base_model=base_model,
        tokenizer=tokenizer,
        chains=chains,
        eval_probes=eval_probes,
        root_neurons=root_neurons,
        eval_config=cfg,
        bg_jsonl_path=args.bg_jsonl,
        output_path=out_json,
        device=target_device,
    )
    write_markdown_report(summary, work_dir / "eval_report.md")
    print(f"Kaggle evaluation complete -> {out_json}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
