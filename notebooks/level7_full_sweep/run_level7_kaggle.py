"""Headless Kaggle 2x T4 Runner for Track 2: Full Level 7 Post-Training Mechinterp Sweep.

Runs Modules 7A (mean-ablation vs zero-ablation), 7B (cross-condition activation patching
& directional steering), and 7C (18-chain 5-way S1 component weight swaps) in parallel
across Kaggle's 2x T4 GPUs:
  - `cuda:0`: `SmolLM2-360M` V4.1 globally disjoint (seeds `42`, `137`: `full_chain`, `masked`)
  - `cuda:1`: `Pythia-160M` V3.1 globally disjoint (seeds `42`, `137`: `full_chain`, `gate_upstream`)

Reads code + metadata from `ans002/rg-code-and-bg` and private checkpoints from
`ans002/rg-stage1-3-checkpoints` (zero secrets or API keys anywhere).
Outputs `/kaggle/working/level7_full_sweep_results.json` and `/kaggle/working/level7_report.md`.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HF_CACHE = Path("/tmp/hf_cache_l7")
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _resolve_dataset_root(slug: str) -> Path | None:
    for p in (
        Path(f"/kaggle/input/{slug}"),
        Path(f"/kaggle/input/datasets/ans002/{slug}"),
    ):
        if p.exists():
            return p
    return None


def _ensure_extracted_zip(root: Path, zip_name: str, target_dir: Path) -> Path:
    zpath = root / zip_name
    if zpath.exists():
        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(target_dir)
        return target_dir
    return root


code_root = _resolve_dataset_root("rg-code-and-bg")
if code_root is not None:
    if (code_root / "src" / "rg").exists():
        sys.path.insert(0, str(code_root / "src"))
    elif (code_root / "rg").exists():
        sys.path.insert(0, str(code_root))
    elif (code_root / "src.zip").exists():
        ext = _ensure_extracted_zip(code_root, "src.zip", Path("/tmp/rg_code_l7"))
        for sub in (ext, ext / "src"):
            if (sub / "rg").exists():
                sys.path.insert(0, str(sub))
                break

local_src = Path(__file__).resolve().parents[2] / "src"
if local_src.exists() and str(local_src) not in sys.path:
    sys.path.insert(0, str(local_src))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rg.eval_checkpoints import _prepare_background_target_ids, load_background_sentences
from rg.level7_full_sweep import (
    render_level7_markdown_report,
    run_module_7a_mean_vs_zero_ablation,
    run_module_7b_patching_and_steering,
    run_module_7c_component_swaps_18chains,
    screen_all_level7_neuron_sets,
)


def _find_meta_dir(subdir: str) -> Path:
    assert code_root is not None
    for cand in (
        code_root / "meta" / subdir,
        code_root / subdir,
    ):
        if (cand / "chains_pilot.json").exists():
            return cand
    ext = _ensure_extracted_zip(code_root, "meta.zip", Path("/tmp/rg_meta_l7"))
    for cand in (ext / subdir, ext / "meta" / subdir):
        if (cand / "chains_pilot.json").exists():
            return cand
    raise FileNotFoundError(f"Could not locate metadata subdir {subdir!r} under {code_root}")


def _find_ckpt_dir(ckpt_root: Path, family_dir: str, name: str) -> Path:
    for cand in (
        ckpt_root / family_dir / name,
        ckpt_root / name,
    ):
        if (cand / "config.json").exists():
            return cand
        # Sometimes modal volume get nests step_002500 inside name/
        for sub in cand.glob("step_*"):
            if (sub / "config.json").exists():
                return sub
    # Zip fallback if Kaggle kept family_dir.zip zipped
    zpath = ckpt_root / f"{family_dir}.zip"
    if zpath.exists():
        ext = _ensure_extracted_zip(ckpt_root, f"{family_dir}.zip", Path(f"/tmp/rg_ckpt_{family_dir}"))
        for cand in (ext / name, ext / family_dir / name):
            if (cand / "config.json").exists():
                return cand
            for sub in cand.glob("step_*"):
                if (sub / "config.json").exists():
                    return sub
    raise FileNotFoundError(f"Checkpoint not found: {family_dir}/{name} under {ckpt_root}")


from rg.pilot_diagnostics import build_component_swap_model


def _load_model_fast_local(src_path: Path, tmp_tag: str) -> torch.nn.Module:
    """Copy checkpoint from Kaggle FUSE mount to local `/tmp` SSD before loading.

    Avoids 14-minute safetensors `mmap` page-fault stalls on Kaggle FUSE mounts,
    and disables `low_cpu_mem_usage` so tied weights (e.g. `lm_head.weight`) are
    never left on the `meta` device under `transformers` v5+.
    """
    local_dir = Path("/tmp/rg_fast_ckpt") / tmp_tag
    if local_dir.exists():
        shutil.rmtree(local_dir, ignore_errors=True)
    t0 = time.time()
    shutil.copytree(src_path, local_dir)
    t_cp = time.time() - t0
    model = AutoModelForCausalLM.from_pretrained(
        local_dir, dtype=torch.float32, low_cpu_mem_usage=False
    )
    model.tie_weights()
    shutil.rmtree(local_dir, ignore_errors=True)
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(f"Meta tensors remained after loading {src_path}: {meta_params[:5]}")
    print(f"[FastLoad] {tmp_tag}: copy={t_cp:.1f}s, total={time.time() - t0:.1f}s", flush=True)
    return model


def _load_hf_base_clean(model_id: str, revision: str, device: str) -> torch.nn.Module:
    """Load HF base checkpoint with `low_cpu_mem_usage=False` and verify zero meta tensors."""
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32, low_cpu_mem_usage=False
    )
    model.tie_weights()
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(f"Meta tensors remained in base {model_id}@{revision}: {meta_params[:5]}")
    # 1-second fail-fast smoke check that deepcopy + .to(device) works cleanly
    probe_copy = build_component_swap_model(model, model, "base_only")
    probe_copy.to(torch.device(device))
    del probe_copy
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"[BaseLoad] {model_id}@{revision} verified clean in {time.time() - t0:.1f}s", flush=True)
    return model


def _run_smollm2_track(ckpt_root: Path, device: str, out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    print(f"[Level7 | {device}] Starting SmolLM2-360M V4.1 sweep...", flush=True)
    meta_dir = _find_meta_dir("v4_1_smollm2_disjoint")
    chains = json.loads((meta_dir / "chains_pilot.json").read_text(encoding="utf-8"))
    eval_probes = json.loads((meta_dir / "eval_probes_pilot.json").read_text(encoding="utf-8"))
    p1_rn = json.loads((meta_dir / "root_neurons_pilot.json").read_text(encoding="utf-8"))

    model_id = "HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints"
    revision = "step-1280000"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    base_model = _load_hf_base_clean(model_id, revision, device)

    assert code_root is not None
    bg_path = code_root / "bg_sentences_smollm2.jsonl"
    bg_raw = load_background_sentences(bg_jsonl_path=bg_path, pool_size=1000)
    bg_texts, bg_tids = _prepare_background_target_ids(tokenizer, bg_raw)

    per_seed: dict[str, Any] = {}
    for seed in ("42", "137"):
        ts = time.time()
        print(f"[Level7 | {device}] SmolLM2-360M seed {seed}...", flush=True)
        fc_path = _find_ckpt_dir(ckpt_root, "smollm2_v4_1", f"full_chain_s{seed}")
        mk_path = _find_ckpt_dir(ckpt_root, "smollm2_v4_1", f"masked_s{seed}")
        fc_model = _load_model_fast_local(fc_path, f"smollm2_fc_s{seed}")
        mk_model = _load_model_fast_local(mk_path, f"smollm2_mk_s{seed}")

        neuron_sets = screen_all_level7_neuron_sets(
            full_chain_model=fc_model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            p1_root_neurons=p1_rn,
            exclude_early_layers=(0, 1, 2, 3),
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
            neuron_sets=neuron_sets,
            k_values=(1, 5, 10, 20),
            batch_size=16,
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
            batch_size=16,
            device=device,
        )

        # Free masked before 5-way component swaps to keep VRAM comfortable
        del mk_model
        gc.collect()
        if device.startswith("cuda"):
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
            batch_size=16,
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
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"[Level7 | {device}] SmolLM2 seed {seed} finished in {time.time() - ts:.1f}s.", flush=True)

    del base_model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    res = {
        "model_id": model_id,
        "revision": revision,
        "module_7b_labels": [("module_7b_masked", "masked")],
        "per_seed": per_seed,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "level7_smollm2_360m_v4_1.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return res


def _run_pythia_track(ckpt_root: Path, device: str, out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    print(f"[Level7 | {device}] Starting Pythia-160M V3.1 sweep...", flush=True)
    meta_dir = _find_meta_dir("v3_1_pythia160m_disjoint")
    chains = json.loads((meta_dir / "chains_pilot.json").read_text(encoding="utf-8"))
    eval_probes = json.loads((meta_dir / "eval_probes_pilot.json").read_text(encoding="utf-8"))
    p1_rn = json.loads((meta_dir / "root_neurons_pilot.json").read_text(encoding="utf-8"))

    model_id = "EleutherAI/pythia-160m"
    revision = "step64000"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    base_model = _load_hf_base_clean(model_id, revision, device)

    assert code_root is not None
    bg_path = code_root / "bg_sentences_pythia.jsonl"
    bg_raw = load_background_sentences(bg_jsonl_path=bg_path, pool_size=1000)
    bg_texts, bg_tids = _prepare_background_target_ids(tokenizer, bg_raw)

    per_seed: dict[str, Any] = {}
    for seed in ("42", "137"):
        ts = time.time()
        print(f"[Level7 | {device}] Pythia-160M seed {seed}...", flush=True)
        fc_path = _find_ckpt_dir(ckpt_root, "pythia_v3_1", f"full_chain_s{seed}")
        up_path = _find_ckpt_dir(ckpt_root, "pythia_v3_1", f"gate_upstream_s{seed}")
        fc_model = _load_model_fast_local(fc_path, f"pythia_fc_s{seed}")
        up_model = _load_model_fast_local(up_path, f"pythia_up_s{seed}")

        neuron_sets = screen_all_level7_neuron_sets(
            full_chain_model=fc_model,
            tokenizer=tokenizer,
            chains=chains,
            eval_probes=eval_probes,
            p1_root_neurons=p1_rn,
            exclude_early_layers=(0, 1),
            k_values=(1, 5, 10, 20),
            batch_size=32,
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
            batch_size=32,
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
            batch_size=32,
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
            batch_size=32,
            device=device,
        )

        del up_model
        gc.collect()
        if device.startswith("cuda"):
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
            "module_7b_gate_upstream": m7b_up,
            "module_7b_base": m7b_base,
            "module_7c": m7c,
        }
        del fc_model
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"[Level7 | {device}] Pythia seed {seed} finished in {time.time() - ts:.1f}s.", flush=True)

    del base_model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    res = {
        "model_id": model_id,
        "revision": revision,
        "module_7b_labels": [
            ("module_7b_gate_upstream", "gate_upstream"),
            ("module_7b_base", "base_step64000"),
        ],
        "per_seed": per_seed,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "level7_pythia_160m_v3_1.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return res


def main() -> None:
    t_all = time.time()
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("artifacts/level7_full_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_root = _resolve_dataset_root("rg-stage1-3-checkpoints")
    if ckpt_root is None:
        raise FileNotFoundError("Could not find mounted private Kaggle dataset `rg-stage1-3-checkpoints`.")

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[Level7] Detected GPUs: {n_gpus} | ckpt_root={ckpt_root}", flush=True)

    models_out: dict[str, Any] = {}
    if n_gpus >= 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_sm = pool.submit(_run_smollm2_track, ckpt_root, "cuda:0", out_dir)
            f_py = pool.submit(_run_pythia_track, ckpt_root, "cuda:1", out_dir)
            models_out["smollm2_360m_v4_1"] = f_sm.result()
            models_out["pythia_160m_v3_1"] = f_py.result()
    else:
        dev = "cuda:0" if n_gpus == 1 else "cpu"
        models_out["smollm2_360m_v4_1"] = _run_smollm2_track(ckpt_root, dev, out_dir)
        models_out["pythia_160m_v3_1"] = _run_pythia_track(ckpt_root, dev, out_dir)

    payload = {
        "experiment": "level7_full_mechinterp_sweep",
        "models": models_out,
        "elapsed_seconds": round(time.time() - t_all, 2),
    }
    res_path = out_dir / "level7_full_sweep_results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = render_level7_markdown_report(payload)
    md_path = out_dir / "level7_report.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"[Level7] DONE in {time.time() - t_all:.1f}s! Wrote {res_path} and {md_path}", flush=True)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
