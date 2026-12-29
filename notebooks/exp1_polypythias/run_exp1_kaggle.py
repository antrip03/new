"""Headless Kaggle 2x T4 Runner for Track 1: Experiment 1 PolyPythias Observational Baseline.

Reads the `rg` package and cached Pile background sentences from `/kaggle/input/rg-code-and-bg`
(zero API keys or secrets embedded), evaluates 4 official EleutherAI PolyPythias 160M repos
across 9 pretraining checkpoints (`step1000..step143000`) in parallel across 2x T4 GPUs,
and saves `/kaggle/working/exp1_polypythias_results.json` and `/kaggle/working/exp1_report.md`.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Put HF cache in /tmp so Kaggle /kaggle/working stays clean and small
HF_CACHE = Path("/tmp/hf_cache_exp1")
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Locate `rg` package from Kaggle dataset mount (handling both unzipped dirs and .zip archives) or local workspace
import zipfile

for base in (
    Path("/kaggle/input/rg-code-and-bg"),
    Path("/kaggle/input/datasets/ans002/rg-code-and-bg"),
):
    if base.exists():
        if (base / "src" / "rg").exists():
            sys.path.insert(0, str(base / "src"))
            break
        if (base / "rg").exists():
            sys.path.insert(0, str(base))
            break
        if (base / "src.zip").exists():
            ext = Path("/tmp/rg_code_extracted")
            ext.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(base / "src.zip", "r") as zf:
                zf.extractall(ext)
            for sub in (ext, ext / "src"):
                if (sub / "rg").exists():
                    sys.path.insert(0, str(sub))
                    break
            break

local_src = Path(__file__).resolve().parents[2] / "src"
if local_src.exists() and str(local_src) not in sys.path:
    sys.path.insert(0, str(local_src))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rg.exp1_polypythias import (
    DEFAULT_CHECKPOINT_STEPS,
    NATURAL_CHAINS_16,
    POLYPYTHIAS_REPOS,
    build_exp1_eval_dataset,
    evaluate_single_seed_polypythia,
    render_exp1_markdown_report,
    summarize_onset_ordering_and_seed_consistency,
)


def _find_bg_jsonl() -> Path | None:
    for p in (
        Path("/kaggle/input/rg-code-and-bg/bg_sentences_pythia.jsonl"),
        Path("/kaggle/input/datasets/ans002/rg-code-and-bg/bg_sentences_pythia.jsonl"),
        Path("artifacts/exp1_polypythias/bg_sentences_pythia.jsonl"),
    ):
        if p.exists():
            return p
    return None


def _load_bg_sentences(path: Path | None, limit: int = 1000) -> list[str]:
    if path is None or not path.exists():
        return []
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        txt = str(row.get("text", "")).strip()
        if txt:
            out.append(txt)
        if len(out) >= limit:
            break
    return out


def _run_seed_group(
    seed_labels: list[str],
    device: str,
    tokenizer: Any,
    eval_dataset: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for slabel in seed_labels:
        repo_id = POLYPYTHIAS_REPOS[slabel]["repo_id"]
        t0 = time.time()
        print(f"[Exp1 | {device}] Starting {slabel} ({repo_id})...", flush=True)

        def _loader(rid: str, rev: str) -> torch.nn.Module:
            print(f"  [{device}] Loading {rid} @ {rev}...", flush=True)
            return AutoModelForCausalLM.from_pretrained(
                rid,
                revision=rev,
                dtype=torch.float32,
            )

        res = evaluate_single_seed_polypythia(
            seed_label=slabel,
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
        out[slabel] = res
        elapsed = time.time() - t0
        print(f"[Exp1 | {device}] Finished {slabel} in {elapsed:.1f}s.", flush=True)

        # Clean up this repo's cached weights from /tmp to keep disk tiny
        repo_cache_dir = HF_CACHE / ("models--" + repo_id.replace("/", "--"))
        if repo_cache_dir.exists():
            shutil.rmtree(repo_cache_dir, ignore_errors=True)
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def main() -> None:
    t_start = time.time()
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("artifacts/exp1_polypythias")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[Exp1] Detected GPUs: {n_gpus}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step64000")
    bg_path = _find_bg_jsonl()
    bg_sents = _load_bg_sentences(bg_path, limit=1000)
    print(f"[Exp1] Loaded {len(bg_sents)} Pile background sentences from {bg_path}", flush=True)

    eval_dataset = build_exp1_eval_dataset(
        tokenizer,
        chains=NATURAL_CHAINS_16,
        bg_sentences=bg_sents,
        n_pos=40,
        bg_pool_size=1000,
        seed=42,
    )

    all_labels = ["primary", "weight_seed1", "data_seed1", "joint_seed1"]
    per_seed: dict[str, Any] = {}

    if n_gpus >= 2:
        groups = [
            (["primary", "weight_seed1"], "cuda:0"),
            (["data_seed1", "joint_seed1"], "cuda:1"),
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(_run_seed_group, grp, dev, tokenizer, eval_dataset)
                for grp, dev in groups
            ]
            for fut in futs:
                per_seed.update(fut.result())
    else:
        dev = "cuda:0" if n_gpus == 1 else "cpu"
        per_seed.update(_run_seed_group(all_labels, dev, tokenizer, eval_dataset))

    # Preserve canonical seed order
    ordered_per_seed = {lbl: per_seed[lbl] for lbl in all_labels if lbl in per_seed}
    payload = {
        "experiment": "exp1_polypythias_observational",
        "anchor_step": 8000,
        "checkpoint_steps": list(DEFAULT_CHECKPOINT_STEPS),
        "k_values": [1, 5, 10],
        "num_chains": len(NATURAL_CHAINS_16),
        "num_bg_sentences": len(eval_dataset["bg_texts"]),
        "repos": POLYPYTHIAS_REPOS,
        "per_seed": ordered_per_seed,
        "summary_k1": summarize_onset_ordering_and_seed_consistency(ordered_per_seed, k=1),
        "summary_k5": summarize_onset_ordering_and_seed_consistency(ordered_per_seed, k=5),
        "summary_k10": summarize_onset_ordering_and_seed_consistency(ordered_per_seed, k=10),
        "elapsed_seconds": round(time.time() - t_start, 2),
    }

    res_path = out_dir / "exp1_polypythias_results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = render_exp1_markdown_report(payload)
    md_path = out_dir / "exp1_report.md"
    md_path.write_text(md, encoding="utf-8")

    print(f"[Exp1] DONE in {time.time() - t_start:.1f}s! Wrote {res_path} and {md_path}", flush=True)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
