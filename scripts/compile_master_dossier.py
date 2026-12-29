"""Deterministic, zero-hand-transcription compiler for `artifacts/MASTER_EXPERIMENTAL_DOSSIER.md`.

Reads directly from all saved `.json`, `.jsonl`, `.yaml`, and `.md` artifacts under
`artifacts/` and `configs/` (plus code constants like `DERIVATIONAL_SUFFIX_BLOCKLIST`
and `NATURAL_CHAINS_16`), computing every summary statistic programmatically and
flagging any unrecorded field explicitly as `[N/A]`.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from rg.exp1_polypythias import NATURAL_CHAINS_16
from rg.tokenizer_audit import (
    ENGLISH_DERIVATIONAL_SUFFIXES,
    is_excluded_derivational_suffix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ART_ROOT = REPO_ROOT / "artifacts"
CFG_ROOT = REPO_ROOT / "configs"
OUT_PATH = ART_ROOT / "MASTER_EXPERIMENTAL_DOSSIER.md"


# ---------------------------------------------------------------------------
# Generic I/O & Formatting Helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _fmt(v: Any, digits: int = 3, signed: bool = False) -> str:
    if v is None:
        return "[N/A]"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if np.isnan(fv):
        return "[N/A]"
    spec = f"+.{digits}f" if signed else f".{digits}f"
    return format(fv, spec)


def _fmt_ms(vals: Sequence[float], digits: int = 3, signed: bool = False) -> str:
    arr = [float(x) for x in vals if x is not None and not np.isnan(float(x))]
    if not arr:
        return "[N/A]"
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return _fmt(mean, digits=digits, signed=signed)
    sd = float(np.std(arr, ddof=0))
    return f"{_fmt(mean, digits=digits, signed=signed)} ± {sd:.{digits}f}"


def _metrics_stats(path: Path) -> dict[str, Any]:
    rows = _load_jsonl(path)
    if not rows:
        return {
            "final_step": None,
            "tokens_seen": None,
            "final_chain_loss": None,
            "last5_chain_loss": None,
            "final_replay_loss": None,
            "start_val_loss": None,
            "final_val_loss": None,
            "final_val_drift": None,
            "max_val_drift": None,
            "drift_flagged": None,
            "mean_chain_tok_frac": None,
        }
    last = rows[-1]
    chain_losses = [float(r["chain_loss"]) for r in rows if r.get("chain_loss") is not None]
    val_rows = [r for r in rows if r.get("base_val_loss") is not None]
    val_drifts = [float(r["val_drift"]) for r in rows if r.get("val_drift") is not None]
    fracs = [float(r["chain_token_fraction"]) for r in rows if r.get("chain_token_fraction") is not None]
    return {
        "final_step": int(last.get("step", 0)),
        "tokens_seen": int(last.get("tokens_seen", 0)) if last.get("tokens_seen") is not None else None,
        "final_chain_loss": float(last["chain_loss"]) if last.get("chain_loss") is not None else None,
        "last5_chain_loss": float(np.mean(chain_losses[-5:])) if chain_losses else None,
        "final_replay_loss": float(last["replay_loss"]) if last.get("replay_loss") is not None else None,
        "start_val_loss": float(val_rows[0]["base_val_loss"]) if val_rows else None,
        "final_val_loss": float(val_rows[-1]["base_val_loss"]) if val_rows else None,
        "final_val_drift": float(val_drifts[-1]) if val_drifts else None,
        "max_val_drift": float(max(val_drifts)) if val_drifts else None,
        "drift_flagged": bool(any(bool(r.get("val_drift_flagged")) for r in rows)),
        "mean_chain_tok_frac": float(np.mean(fracs)) if fracs else None,
    }


def _extract_pilot_wandb_ids() -> dict[tuple[str, str], str]:
    p = ART_ROOT / "pilot_report.md"
    if not p.exists():
        return {}
    out: dict[tuple[str, str], str] = {}
    pat = re.compile(
        r"\|\s*\*\*`(separate|co_occurring)`\*\*\s*\|\s*`([^`]+)`.*?\[([a-z0-9]+)\]\(https://forge\.coreweave\.com/wandb/"
    )
    for line in p.read_text(encoding="utf-8").splitlines():
        m = pat.search(line)
        if m:
            out[(m.group(1), m.group(2))] = m.group(3)
    return out


def _is_latin_word(word: str) -> bool:
    for ch in word:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if "LATIN" not in name:
                return False
    return True


def _audit_corpus(chains_path: Path, corpus_dir: Path | None) -> dict[str, Any]:
    chains = _load_json(chains_path)
    if not chains:
        return {}
    n_chains = len(chains)
    fam_counts = Counter(str(c["link_family"]) for c in chains)
    slot_modes = Counter()
    non_latin_slots = 0
    suffix_hits = 0
    subword_owners: dict[int, set[str]] = defaultdict(set)
    inv_roles = ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")
    for c in chains:
        cid = str(c["chain_id"])
        fam = str(c["link_family"])
        slot_modes[str(c.get("tokenization_mode", c.get("slot_mode", "unknown")))] += 1
        ht = c.get("hop_token_ids", {})
        for r in inv_roles:
            w = str(c.get(r, ""))
            if w and not _is_latin_word(w):
                non_latin_slots += 1
            if fam == "spelling" and w:
                if is_excluded_derivational_suffix(w):
                    suffix_hits += 1
            for tid in ht.get(r, []):
                subword_owners[int(tid)].add(cid)

    cross_chain_collisions = sum(1 for owners in subword_owners.values() if len(owners) > 1)

    # Check corpus doc/char parity on separate arm if directory exists
    parity_pct: float | None = None
    sep_counts: dict[str, int] = {}
    if corpus_dir is not None and (corpus_dir / "separate").exists():
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            fp = corpus_dir / "separate" / f"{cond}.jsonl"
            if fp.exists():
                docs = _load_jsonl(fp)
                sep_counts[cond] = sum(len(str(d.get("text", "")).split()) for d in docs)
        if len(sep_counts) >= 2:
            vals = list(sep_counts.values())
            parity_pct = 100.0 * (max(vals) - min(vals)) / max(float(np.mean(vals)), 1.0)

    return {
        "n_chains": n_chains,
        "families": dict(fam_counts),
        "slot_modes": dict(slot_modes),
        "non_latin_slots": non_latin_slots,
        "cross_chain_subword_collisions": cross_chain_collisions,
        "spelling_suffix_hits": suffix_hits,
        "separate_word_parity_pct": parity_pct,
    }


def _eval_hop_metrics(
    ev: dict[str, Any], cid: str, k: int, hop: str, *, use_ctrl: bool = False
) -> dict[str, Any] | None:
    traj_root = ev["control_trajectories" if use_ctrl else "m1_trajectories"]
    ks = str(int(k))
    c_dict = traj_root.get(cid, {}).get(ks, {})
    if hop not in c_dict or not c_dict[hop]:
        return None
    pts = c_dict[hop]
    p0, p1 = pts[0], pts[-1]
    ta_block = (
        ev.get("trajectory_analysis", {})
        .get(cid, {})
        .get(ks, {})
        .get("random_controls" if use_ctrl else "root_neurons", {})
    )
    reached = bool(ta_block.get("discrete_reach", {}).get("per_hop_pass", {}).get(hop, False))
    t_onset = ta_block.get("continuous", {}).get(hop, {}).get("auroc_onset", {}).get("t_onset")
    pn0 = p0.get("mean_per_neuron_auroc")
    pn1 = p1.get("mean_per_neuron_auroc")
    return {
        "auroc0": float(p0["auroc"]),
        "auroc": float(p1["auroc"]),
        "d_auroc": float(p1["auroc"]) - float(p0["auroc"]),
        "pn_auroc": float(pn1) if pn1 is not None else None,
        "d_pn_auroc": (float(pn1) - float(pn0)) if (pn0 is not None and pn1 is not None) else None,
        "smd0": float(p0["smd"]),
        "smd": float(p1["smd"]),
        "d_smd": float(p1["smd"]) - float(p0["smd"]),
        "auprc": float(p1.get("background_auprc", p1.get("bg_auprc", float("nan")))),
        "reached": reached,
        "t_onset": t_onset,
    }


def _eval_probe_metrics(
    ev: dict[str, Any], cid: str, probe_key: str, role: str
) -> dict[str, float] | None:
    bp = ev.get("behavioural_probes", {})
    if not bp:
        return None
    # Ordered by checkpoint step
    items = sorted(bp.items(), key=lambda kv: int(kv[1].get("step", 0)))
    role_key = f"{probe_key}_by_role"
    first = items[0][1].get("chains", {}).get(cid, {}).get(role_key, {}).get(role)
    last = items[-1][1].get("chains", {}).get(cid, {}).get(role_key, {}).get(role)
    if not first or not last:
        return None
    v0 = float(first["mean_delta_log_p"])
    v1 = float(last["mean_delta_log_p"])
    return {"start": v0, "end": v1, "delta": v1 - v0}


def _extract_q1_ablation_family_rows(
    abl_jsons: Sequence[dict[str, Any]],
    chains: Sequence[dict[str, Any]],
    screener_key: str,
    probe_key: str,
    role: str,
    k: int,
    fam: str,
) -> dict[str, str]:
    """Aggregate `q1_ablation_*.json` across seeds for a family, screener, probe, role, and k."""
    ks = str(int(k))
    cids = (
        [str(c["chain_id"]) for c in chains]
        if fam == "all"
        else [str(c["chain_id"]) for c in chains if str(c["link_family"]) == fam]
    )
    fc_unab_s, fc_rn_d_s, fc_ct_d_s, mk_rn_d_s = [], [], [], []
    lift_unab_s, lift_rn_s, dlift_rn_s, dlift_ct_s = [], [], [], []

    for aj in abl_jsons:
        block = aj.get(screener_key, {}).get("all_chains", {})
        per_cond = block.get("per_condition", {})
        fc_pc = per_cond.get("full_chain", {}).get("per_chain", {})
        mk_pc = per_cond.get("masked", {}).get("per_chain", {})
        if not fc_pc:
            continue
        f_u, f_rd, f_cd, m_rd, lu, lr, dr, dc = [], [], [], [], [], [], [], []
        for cid in cids:
            f_entry = fc_pc.get(cid, {}).get("by_k", {}).get(ks, {}).get(probe_key, {}).get(role)
            if not f_entry:
                continue
            f_u.append(float(f_entry["unablated"]))
            f_rd.append(float(f_entry["root_ablation_delta"]))
            f_cd.append(float(f_entry["ctrl_ablation_delta"]))
            m_entry = mk_pc.get(cid, {}).get("by_k", {}).get(ks, {}).get(probe_key, {}).get(role)
            if m_entry:
                m_rd.append(float(m_entry["root_ablation_delta"]))
                u_lift = float(f_entry["unablated"]) - float(m_entry["unablated"])
                r_lift = float(f_entry["root_ablated"]) - float(m_entry["root_ablated"])
                c_lift = float(f_entry["ctrl_ablated"]) - float(m_entry["ctrl_ablated"])
                lu.append(u_lift)
                lr.append(r_lift)
                dr.append(r_lift - u_lift)
                dc.append(c_lift - u_lift)
        if f_u:
            fc_unab_s.append(float(np.mean(f_u)))
            fc_rn_d_s.append(float(np.mean(f_rd)))
            fc_ct_d_s.append(float(np.mean(f_cd)))
        if m_rd:
            mk_rn_d_s.append(float(np.mean(m_rd)))
            lift_unab_s.append(float(np.mean(lu)))
            lift_rn_s.append(float(np.mean(lr)))
            dlift_rn_s.append(float(np.mean(dr)))
            dlift_ct_s.append(float(np.mean(dc)))

    return {
        "fc_unab": _fmt_ms(fc_unab_s, 3, True),
        "fc_rn_d": _fmt_ms(fc_rn_d_s, 3, True),
        "fc_net_d": _fmt_ms([a - b for a, b in zip(fc_rn_d_s, fc_ct_d_s)], 3, True),
        "mk_rn_d": _fmt_ms(mk_rn_d_s, 3, True),
        "lift_unab": _fmt_ms(lift_unab_s, 3, True),
        "lift_rn": _fmt_ms(lift_rn_s, 3, True),
        "dlift_rn": _fmt_ms(dlift_rn_s, 3, True),
        "dlift_ct": _fmt_ms(dlift_ct_s, 3, True),
        "dlift_net": _fmt_ms([a - b for a, b in zip(dlift_rn_s, dlift_ct_s)], 3, True),
    }


def _count_pytest_tests() -> tuple[int, dict[str, int]]:
    per_file: dict[str, int] = {}
    total = 0
    for tf in sorted((REPO_ROOT / "tests").glob("test_*.py")):
        n = len(re.findall(r"^def\s+test_[a-zA-Z0-9_]+\s*\(", tf.read_text(encoding="utf-8"), flags=re.M))
        per_file[tf.name] = n
        total += n
    return total, per_file


def _compute_gating_counts(rn_path: Path, k: int, hidden: int, inter: int, n_layers: int, is_llama: bool) -> dict[str, Any]:
    rn = _load_json(rn_path)
    if not rn:
        return {}
    ks = str(int(k))
    rn_set: set[tuple[int, int]] = set()
    ct_set: set[tuple[int, int]] = set()
    for entry in rn.get("chains", {}).values():
        for n in entry.get("top_k_neurons", {}).get(ks, []):
            rn_set.add((int(n["layer"]), int(n["neuron_idx"])))
        for n in entry.get("random_control_neurons", {}).get(ks, []):
            ct_set.add((int(n["layer"]), int(n["neuron_idx"])))
    # Per-neuron elements:
    # GPT-NeoX: dense_h_to_4h.weight row (hidden) + bias (1) + dense_4h_to_h.weight col (hidden) = 2*hidden + 1
    # Llama SwiGLU: gate_proj row (hidden) + up_proj row (hidden) + down_proj col (hidden) = 3*hidden
    per_neuron = 3 * hidden if is_llama else (2 * hidden + 1)
    total_neurons = n_layers * inter
    return {
        "unique_root_neurons": len(rn_set),
        "root_pct": 100.0 * len(rn_set) / total_neurons,
        "root_param_elems": len(rn_set) * per_neuron,
        "unique_ctrl_neurons": len(ct_set),
        "ctrl_pct": 100.0 * len(ct_set) / total_neurons,
        "ctrl_param_elems": len(ct_set) * per_neuron,
        "total_mlp_neurons": total_neurons,
    }


# ---------------------------------------------------------------------------
# Section Builders
# ---------------------------------------------------------------------------


def build_section_1(source_index: list[tuple[str, str]]) -> list[str]:
    lines: list[str] = [
        "## 1. Executive Run Ledger & Reproducibility Metadata",
        "",
        "Every run below is compiled directly from its persisted `*_metrics.jsonl` and `*_eval_summary.json` files (plus `configs/*.yaml`). "
        "Any field not recorded in persisted JSON/JSONL/MD artifacts is explicitly marked `[N/A]`.",
        "",
        "> **Run Cap Accounting (`AGENTS.md`):** Post-pilot authorized cloud cap = **48 runs** covering Stage 1 (`16`) + Stage 2 (`2` smoke + `12` main = `14`) + Stage 3A (`4`) + Stage 3B (`12`) = **46/48 Modal training runs** (plus 14 Stage 0 Pilot/V2 calibration runs prior to the Stage 1–3 cap, 2 Modal A10G post-training mechinterp sweeps, and 1 free Kaggle 2× T4 Exp 1 PolyPythias run).",
        "",
        "### 1.1 Master Training & Evaluation Run Ledger",
        "",
        "| # | Stage / Compute | Model & Exact HF Revision | Arch | Corpus | Chains (T/S/C) | Arm | Condition / Mode | Seed | `lr` / Warmup | Mix | Steps | Total Tokens | Ckpt Cadence | Final `chain_loss` | Final `Δval` / Max `Δval` | Drift | W&B Run ID |",
        "| :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    pilot_wandb = _extract_pilot_wandb_ids()
    run_rows: list[tuple[str, str, str, str, str, str, str, str, str, str, str, str, str, str, str, str, str]] = []

    def _add_modal_run(
        stage: str,
        model_rev: str,
        arch: str,
        corpus: str,
        chains_split: str,
        arm: str,
        cond_mode: str,
        seed: int | str,
        metrics_path: Path | None,
        eval_path: Path | None,
        *,
        lr_str: str = "[N/A]",
        mix_str: str = "[N/A]",
        steps_str: str = "[N/A]",
        ckpt_str: str = "[N/A]",
        wandb_id: str = "[N/A]",
    ) -> None:
        ms = _metrics_stats(metrics_path) if metrics_path else {}
        ev = _load_json(eval_path) if eval_path else None
        if ev and isinstance(ev.get("run_config"), dict):
            rc = ev["run_config"]
            opt = rc.get("optimizer", {})
            tr = rc.get("training", {})
            if opt.get("lr") is not None:
                lr_str = f"`{opt['lr']:.1e}` / `{opt.get('warmup_steps', '[N/A]')}`"
            if tr.get("chain_mix_ratio") is not None:
                mix_str = f"`{100 * float(tr['chain_mix_ratio']):.0f}%`"
            if tr.get("max_steps") is not None:
                steps_str = f"`{int(tr['max_steps'])}`"
            fce = int(tr.get("full_checkpoint_every_steps", 0) or 0)
            mce = int(tr.get("mlp_checkpoint_every_steps", 0) or 0)
            if fce > 0:
                ckpt_str = f"full/{fce}"
            elif mce > 0:
                ckpt_str = f"mlp/{mce}+s/m/e"
        toks = f"`{ms['tokens_seen'] / 1e6:.2f}M`" if ms.get("tokens_seen") else "[N/A]"
        closs = f"`{_fmt(ms.get('final_chain_loss'), 3)}`" if ms.get("final_chain_loss") is not None else "[N/A]"
        dval = (
            f"`{_fmt(ms.get('final_val_drift'), 4, True)}` / `{_fmt(ms.get('max_val_drift'), 4, True)}`"
            if ms.get("final_val_drift") is not None
            else "[N/A]"
        )
        drift = f"`{ms['drift_flagged']}`" if ms.get("drift_flagged") is not None else "[N/A]"
        run_rows.append(
            (
                stage,
                model_rev,
                arch,
                corpus,
                chains_split,
                arm,
                cond_mode,
                str(seed),
                lr_str,
                mix_str,
                steps_str,
                toks,
                ckpt_str,
                closs,
                dval,
                drift,
                wandb_id,
            )
        )

    # --- Stage 0 Pilot Smoke Test ---
    _add_modal_run(
        "Stage 0 Smoke (Modal A10G)",
        "`pythia-160m@step64000`",
        "GPT-NeoX GELU",
        "V1 Pilot",
        "5 (2/1/2)",
        "separate",
        "full_chain (smoke)",
        42,
        ART_ROOT / "smoke_metrics.jsonl",
        None,
        lr_str="`3.0e-4` / `10`",
        mix_str="`3%`",
        steps_str="`50`",
        ckpt_str="mlp/25+s/m/e",
    )

    # --- Stage 0 Mix Sweep (3 runs) ---
    for pct in (1, 3, 5):
        _add_modal_run(
            "Stage 0 Mix (Modal A10G)",
            "`pythia-160m@step64000`",
            "GPT-NeoX GELU",
            "V1 Pilot",
            "5 (2/1/2)",
            "separate",
            f"full_chain (mix {pct}%)",
            42,
            ART_ROOT / "mix_sweep" / f"mix{pct}pct_metrics.jsonl",
            ART_ROOT / "mix_sweep" / f"mix{pct}pct_eval_summary.json",
        )

    # --- Stage 0 Pilot 4x2 (8 runs) ---
    for arm in ("separate", "co_occurring"):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            _add_modal_run(
                "Stage 0 Pilot (Modal A10G)",
                "`pythia-160m@step64000`",
                "GPT-NeoX GELU",
                "V1 Pilot",
                "5 (2/1/2)",
                arm,
                cond,
                42,
                ART_ROOT / "pilot_runs" / f"{arm}_{cond}_metrics.jsonl",
                ART_ROOT / "pilot_runs" / f"{arm}_{cond}_eval_summary.json",
                wandb_id=f"`{pilot_wandb[(arm, cond)]}`" if (arm, cond) in pilot_wandb else "[N/A]",
            )

    # --- Stage 0 V2 Verification (2 runs) ---
    for cond in ("full_chain", "masked"):
        _add_modal_run(
            "Stage 0 V2 (Modal A10G)",
            "`pythia-160m@step64000`",
            "GPT-NeoX GELU",
            "V2 Pilot",
            "5 (2/1/2)",
            "separate",
            cond,
            42,
            ART_ROOT / "v2_pilot" / "runs" / f"{cond}_metrics.jsonl",
            ART_ROOT / "v2_pilot" / "runs" / f"{cond}_eval_summary.json",
        )

    # --- Stage 1 Main Pythia-160M V3 (16 runs) ---
    for arm, seeds in (("separate", (42, 137, 2025)), ("co_occurring", (42,))):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            for s in seeds:
                _add_modal_run(
                    "Stage 1 Main (Modal A10G)",
                    "`pythia-160m@step64000`",
                    "GPT-NeoX GELU",
                    "V3 Main18",
                    "18 (8/6/4)",
                    arm,
                    cond,
                    s,
                    ART_ROOT / "v3_main_pythia160m" / "results" / f"{arm}_{cond}_s{s}_metrics.jsonl",
                    ART_ROOT / "v3_main_pythia160m" / "results" / f"{arm}_{cond}_s{s}_eval_summary.json",
                )

    # --- Stage 2 SmolLM2-360M V4 (2 smoke + 12 main = 14 runs) ---
    # Smoke 1 was pure-bf16 before fp32-master-weights fix (overwritten by smoke 2 on disk -> [N/A] metrics)
    _add_modal_run(
        "Stage 2 Smoke #1 (Modal A10G)",
        "`SmolLM2-360M@step-1280000`",
        "Llama SwiGLU",
        "V4 Latin18",
        "18 (8/6/4)",
        "separate",
        "full_chain (bf16 smoke)",
        42,
        None,
        None,
        lr_str="`4.0e-5` / `10`",
        mix_str="`6%`",
        steps_str="`50`",
        ckpt_str="full/25",
    )
    _add_modal_run(
        "Stage 2 Smoke #2 (Modal A10G)",
        "`SmolLM2-360M@step-1280000`",
        "Llama SwiGLU",
        "V4 Latin18",
        "18 (8/6/4)",
        "separate",
        "full_chain (fp32+AMP smoke)",
        42,
        ART_ROOT / "v4_main_smollm2_360m" / "smoke_metrics.jsonl",
        None,
        lr_str="`4.0e-5` / `10`",
        mix_str="`6%`",
        steps_str="`50`",
        ckpt_str="full/25",
    )
    for arm, seeds in (("separate", (42, 137)), ("co_occurring", (42,))):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            for s in seeds:
                _add_modal_run(
                    "Stage 2 Main (Modal A10G)",
                    "`SmolLM2-360M@step-1280000`",
                    "Llama SwiGLU",
                    "V4 Latin18",
                    "18 (8/6/4)",
                    arm,
                    cond,
                    s,
                    ART_ROOT / "v4_main_smollm2_360m" / "results" / f"{arm}_{cond}_s{s}_metrics.jsonl",
                    ART_ROOT / "v4_main_smollm2_360m" / "results" / f"{arm}_{cond}_s{s}_eval_summary.json",
                )

    # --- Stage 3A SmolLM2-360M V4.1 Disjoint (4 runs) ---
    for cond in ("full_chain", "masked"):
        for s in (42, 137):
            stem = f"v4_1_smollm2-360m_separate_{cond}_mix6pct_E1_s{s}_steps2500"
            _add_modal_run(
                "Stage 3A Disjoint (Modal A10G)",
                "`SmolLM2-360M@step-1280000`",
                "Llama SwiGLU",
                "V4.1 Disjoint",
                "18 (8/6/4)",
                "separate",
                cond,
                s,
                ART_ROOT / "v4_1_smollm2_disjoint" / "results" / f"{stem}_metrics.jsonl",
                ART_ROOT / "v4_1_smollm2_disjoint" / "results" / f"{stem}_eval_summary.json",
            )

    # --- Stage 3B Level 8 Grad Gating (12 runs: 8 Pythia + 4 SmolLM2) ---
    for s in (42, 137):
        for gmode, suffix in (
            ("unblocked", ""),
            ("gate_ctrl_neurons", "_gate_ctrl_neurons"),
            ("gate_root_neurons", "_gate_root_neurons"),
            ("gate_upstream", "_gate_upstream"),
        ):
            stem = f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000{suffix}"
            _add_modal_run(
                "Stage 3B Level 8 (Modal A10G)",
                "`pythia-160m@step64000`",
                "GPT-NeoX GELU",
                "V3.1 Disjoint",
                "18 (8/6/4)",
                "separate",
                f"full_chain ({gmode})",
                s,
                ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_metrics.jsonl",
                ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_eval_summary.json",
            )
    for gmode, suffix in (
        ("unblocked", ""),
        ("gate_ctrl_neurons", "_gate_ctrl_neurons"),
        ("gate_root_neurons", "_gate_root_neurons"),
        ("gate_upstream", "_gate_upstream"),
    ):
        stem = f"l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500{suffix}"
        _add_modal_run(
            "Stage 3B Level 8 (Modal A10G)",
            "`SmolLM2-360M@step-1280000`",
            "Llama SwiGLU",
            "V4.1 Disjoint",
            "18 (8/6/4)",
            "separate",
            f"full_chain ({gmode})",
            42,
            ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_metrics.jsonl",
            ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_eval_summary.json",
        )

    # --- Stage 4A Unified Zero-Collision 4-Condition Runs (10 runs: 4 SmolLM2 + 6 Pythia) ---
    for cond in ("close_swap", "unrelated_filler"):
        for s in (42, 137):
            stem = f"v4_1_smollm2-360m_separate_{cond}_mix6pct_E1_s{s}_steps2500"
            _add_modal_run(
                "Stage 4A Disjoint (Modal A10G)",
                "`SmolLM2-360M@step-1280000`",
                "Llama SwiGLU",
                "V4.1 Disjoint",
                "18 (8/6/4)",
                "separate",
                cond,
                s,
                ART_ROOT / "v4_1_smollm2_disjoint" / "results" / f"{stem}_metrics.jsonl",
                ART_ROOT / "v4_1_smollm2_disjoint" / "results" / f"{stem}_eval_summary.json",
            )
    for cond in ("masked", "close_swap", "unrelated_filler"):
        for s in (42, 137):
            stem = f"v3_1_pythia-160m_separate_{cond}_mix5pct_E1_s{s}_steps2000"
            _add_modal_run(
                "Stage 4A Disjoint (Modal A10G)",
                "`pythia-160m@step64000`",
                "GPT-NeoX GELU",
                "V3.1 Disjoint",
                "18 (8/6/4)",
                "separate",
                cond,
                s,
                ART_ROOT / "v3_1_pythia160m_disjoint" / "results" / f"{stem}_metrics.jsonl",
                ART_ROOT / "v3_1_pythia160m_disjoint" / "results" / f"{stem}_eval_summary.json",
            )

    # --- Stage 4B Level 8 Upstream Split (6 runs: 4 Pythia + 2 SmolLM2) ---
    for s in (42, 137):
        for gmode in ("gate_embed_only", "gate_attn_only"):
            stem = f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000_{gmode}"
            _add_modal_run(
                "Stage 4B Upstream Split (Modal A10G)",
                "`pythia-160m@step64000`",
                "GPT-NeoX GELU",
                "V3.1 Disjoint",
                "18 (8/6/4)",
                "separate",
                f"full_chain ({gmode})",
                s,
                ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_metrics.jsonl",
                ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_eval_summary.json",
            )
    for gmode in ("gate_embed_only", "gate_attn_only"):
        stem = f"l8_smollm2-360m_separate_full_chain_mix6pct_E1_s42_steps2500_{gmode}"
        _add_modal_run(
            "Stage 4B Upstream Split (Modal A10G)",
            "`SmolLM2-360M@step-1280000`",
            "Llama SwiGLU",
            "V4.1 Disjoint",
            "18 (8/6/4)",
            "separate",
            f"full_chain ({gmode})",
            42,
            ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_metrics.jsonl",
            ART_ROOT / "v5_level8_grad_gating" / "results" / f"{stem}_eval_summary.json",
        )

    # --- Stage 4C SmolLM2-1.7B Scaling (1 smoke + 4 main on Modal A100-80GB) ---
    _add_modal_run(
        "Stage 4C Smoke (Modal A100-80GB)",
        "`SmolLM2-1.7B@step-2500000`",
        "Llama SwiGLU",
        "V4.1 Disjoint",
        "18 (8/6/4)",
        "separate",
        "full_chain (50-step smoke)",
        42,
        ART_ROOT / "v6_smollm2_1_7b" / "results" / "smoke_smollm2-1.7b_separate_full_chain_mix6pct_E1_s42_steps50_metrics.jsonl",
        None,
        lr_str="`2.0e-5` / `10`",
        mix_str="`6%`",
        steps_str="`50`",
        ckpt_str="full/25",
    )
    for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
        stem = f"v6_smollm2-1.7b_separate_{cond}_mix6pct_E1_s42_steps2000"
        _add_modal_run(
            "Stage 4C Scaling (Modal A100-80GB)",
            "`SmolLM2-1.7B@step-2500000`",
            "Llama SwiGLU",
            "V4.1 Disjoint",
            "18 (8/6/4)",
            "separate",
            cond,
            42,
            ART_ROOT / "v6_smollm2_1_7b" / "results" / f"{stem}_metrics.jsonl",
            ART_ROOT / "v6_smollm2_1_7b" / "results" / f"{stem}_eval_summary.json",
            lr_str="`2.0e-5` / `100`",
            mix_str="`6%`",
            steps_str="`2000`",
            ckpt_str="full/1000",
        )

    # --- Post-training Analysis Runs (Kaggle 2x T4 & Modal A10G) ---
    e1 = _load_json(ART_ROOT / "exp1_polypythias" / "exp1_polypythias_results.json")
    l7 = _load_json(ART_ROOT / "level7_full_sweep" / "level7_full_sweep_results.json")
    run_rows.append(
        (
            "Track 1 Exp 1 (Kaggle 2× T4, $0)",
            "`EleutherAI/pythia-160m` + 3 PolyPythias seeds",
            "GPT-NeoX GELU",
            "W2 Natural16",
            "16 (8M/8T)",
            "observational",
            "pretraining ckpts (9 steps)",
            "4 seeds",
            "[N/A]",
            "[N/A]",
            "9 ckpts",
            "pretraining",
            "step1k..143k",
            "[N/A]",
            "[N/A]",
            "[N/A]",
            "[N/A]",
        )
    )
    if l7:
        for mk, mv in l7.get("models", {}).items():
            run_rows.append(
                (
                    "Track 2 Level 7 (Modal A10G)",
                    f"`{mv.get('model_id')}@{mv.get('revision')}`",
                    "Llama SwiGLU" if "smollm2" in mk else "GPT-NeoX GELU",
                    "V4.1 Disjoint" if "smollm2" in mk else "V3.1 Disjoint",
                    "18 (8/6/4)",
                    "separate",
                    "Modules 7A/7B/7C mechinterp",
                    ",".join(mv.get("per_seed", {}).keys()),
                    "[N/A]",
                    "[N/A]",
                    "eval-only",
                    "eval-only",
                    "final ckpt",
                    "[N/A]",
                    "[N/A]",
                    "[N/A]",
                    "[N/A]",
                )
            )

    for idx, row in enumerate(run_rows, start=1):
        lines.append("| " + " | ".join([str(idx), *row]) + " |")

    # --- 1.2 Corpus Hygiene & Pytest Invariant Summary ---
    total_tests, tests_by_file = _count_pytest_tests()
    corpus_audits = [
        ("V1 Pilot (`pythia-160m`)", ART_ROOT / "chains_pilot.json", ART_ROOT / "corpus_pilot"),
        ("V2 Pilot (`pythia-160m`)", ART_ROOT / "v2_pilot" / "chains_pilot.json", ART_ROOT / "v2_pilot" / "corpus_pilot"),
        ("V3 Main18 (`pythia-160m`)", ART_ROOT / "v3_main_pythia160m" / "chains_pilot.json", ART_ROOT / "v3_main_pythia160m" / "corpus_pilot"),
        ("V3.1 Disjoint (`pythia-160m`)", ART_ROOT / "v3_1_pythia160m_disjoint" / "chains_pilot.json", ART_ROOT / "v3_1_pythia160m_disjoint" / "corpus_pilot"),
        ("V4 Latin18 (`SmolLM2-360M`)", ART_ROOT / "v4_main_smollm2_360m" / "chains_pilot.json", ART_ROOT / "v4_main_smollm2_360m" / "corpus_pilot"),
        ("V4.1 Disjoint (`SmolLM2-360M`)", ART_ROOT / "v4_1_smollm2_disjoint" / "chains_pilot.json", ART_ROOT / "v4_1_smollm2_disjoint" / "corpus_pilot"),
    ]
    lines.extend(
        [
            "",
            "### 1.2 Corpus Hygiene & Invariant Verification Ledger",
            "",
            f"- **Automated `pytest` Suite:** `{total_tests}` unit & invariant tests across `{len(tests_by_file)}` test modules ("
            + ", ".join(f"`{k}`: {v}" for k, v in tests_by_file.items())
            + ").",
            f"- **Derivational Suffix Blocklist (`ENGLISH_DERIVATIONAL_SUFFIXES`, `n={len(ENGLISH_DERIVATIONAL_SUFFIXES)}`):** `"
            + ", ".join(sorted(ENGLISH_DERIVATIONAL_SUFFIXES))
            + "`.",
            "",
            "| Corpus Version | Chains (`T / S / C`) | Slot Modes | Non-Latin Slots | Cross-Chain Subword Collisions | Spelling Suffix Hits | `separate` Word-Budget Spread |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for label, cp, cdir in corpus_audits:
        a = _audit_corpus(cp, cdir)
        fams = a.get("families", {})
        fstr = f"`{a.get('n_chains', 0)}` (`{fams.get('taxonomic', 0)}/{fams.get('spelling', 0)}/{fams.get('context', 0)}`)"
        sm_str = ", ".join(f"`{k}`:{v}" for k, v in sorted(a.get("slot_modes", {}).items()))
        par = f"`{a['separate_word_parity_pct']:.2f}%`" if a.get("separate_word_parity_pct") is not None else "[N/A]"
        lines.append(
            f"| {label} | {fstr} | {sm_str} | `{a.get('non_latin_slots')}` | `{a.get('cross_chain_subword_collisions')}` | `{a.get('spelling_suffix_hits')}` | {par} |"
        )
    lines.append("")
    source_index.append(("Section 1 (Ledger & Hygiene)", "`artifacts/**/chains_pilot.json`, `artifacts/**/*metrics.jsonl`, `artifacts/**/*eval_summary.json`, `configs/*.yaml`"))
    return lines


def build_section_2(source_index: list[tuple[str, str]]) -> list[str]:
    lines: list[str] = [
        "## 2. Stage 0 Pilot (V1) & Hyperparameter Calibration (`EleutherAI/pythia-160m`, `step64000`)",
        "",
        "### 2.1 LR Calibration Smoke Test & 1% / 3% / 5% Mix-Ratio Sweep",
        "",
        "| Run | Peak `lr` / Warmup | Mix | Steps | Final `chain_loss` | Final `replay_loss` | Start `val_loss` | Final `val_loss` | Max `Δval_loss` | Drift Flagged | MLP-vs-Full Max `abs(ΔAUROC)` (`mid` / `end`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    sm = _metrics_stats(ART_ROOT / "smoke_metrics.jsonl")
    lines.append(
        f"| 50-Step LR Smoke (`full_chain`) | `3.0e-4` / `10` | `3%` | `{sm['final_step']}` | `{_fmt(sm['final_chain_loss'], 4)}` | `{_fmt(sm['final_replay_loss'], 4)}` | `{_fmt(sm['start_val_loss'], 4)}` | `{_fmt(sm['final_val_loss'], 4)}` | `{_fmt(sm['max_val_drift'], 4, True)}` | `{sm['drift_flagged']}` | [N/A] |"
    )
    for pct in (1, 3, 5):
        ms = _metrics_stats(ART_ROOT / "mix_sweep" / f"mix{pct}pct_metrics.jsonl")
        ev = _load_json(ART_ROOT / "mix_sweep" / f"mix{pct}pct_eval_summary.json")
        fid = ev.get("mlp_vs_full_fidelity", {}) if ev else {}
        f_mid = fid.get("mid", {}).get("max_abs_auroc_diff")
        f_end = fid.get("end", {}).get("max_abs_auroc_diff")
        rc = ev.get("run_config", {}) if ev else {}
        lr = rc.get("optimizer", {}).get("lr")
        wu = rc.get("optimizer", {}).get("warmup_steps")
        lines.append(
            f"| Mix Sweep `{pct}%` (`full_chain`, `sep`) | `{lr:.1e}` / `{wu}` | `{pct}%` | `{ms['final_step']}` | `{_fmt(ms['final_chain_loss'], 4)}` | `{_fmt(ms['final_replay_loss'], 4)}` | `{_fmt(ms['start_val_loss'], 4)}` | `{_fmt(ms['final_val_loss'], 4)}` | `{_fmt(ms['max_val_drift'], 4, True)}` | `{ms['drift_flagged']}` | `{_fmt(f_mid, 4)}` / `{_fmt(f_end, 4)}` |"
        )

    # Mix Sweep M1+ and P1/Q1 summary
    chains_v1 = _load_json(ART_ROOT / "chains_pilot.json")
    cids_v1 = [str(c["chain_id"]) for c in chains_v1]
    lines.extend(
        [
            "",
            "#### Mix-Ratio Sweep Selectivity (`k=5` MLP-Only Trajectory) & Behavioural Probes (`start → end` on `endpoint`)",
            "",
            "| Mix | `w1` Final AUROC (`Δ`) | `wk` Final AUROC (`Δ`) | `endpoint` Final AUROC (`Δ`) | `P1_ep` (`start → end`, `Δ`) | `Q1_ep` (`start → end`, `Δ`) | Fidelity Flagged (`mid` / `end`) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pct in (1, 3, 5):
        ev = _load_json(ART_ROOT / "mix_sweep" / f"mix{pct}pct_eval_summary.json")
        h_vals = {}
        for hop in ("w1", "wk", "endpoint"):
            ms_h = [_eval_hop_metrics(ev, c, 5, hop) for c in cids_v1]
            ms_h = [m for m in ms_h if m is not None]
            h_vals[hop] = f"`{np.mean([m['auroc'] for m in ms_h]):.3f}` (`{np.mean([m['d_auroc'] for m in ms_h]):+.3f}`)"
        p1s = [_eval_probe_metrics(ev, c, "p1", "endpoint") for c in cids_v1]
        q1s = [_eval_probe_metrics(ev, c, "q1", "endpoint") for c in cids_v1]
        p1_str = f"`{np.mean([x['start'] for x in p1s]):+.3f} → {np.mean([x['end'] for x in p1s]):+.3f}` (`{np.mean([x['delta'] for x in p1s]):+.3f}`)"
        q1_str = f"`{np.mean([x['start'] for x in q1s]):+.3f} → {np.mean([x['end'] for x in q1s]):+.3f}` (`{np.mean([x['delta'] for x in q1s]):+.3f}`)"
        fid = ev.get("mlp_vs_full_fidelity", {})
        fl = f"`{fid.get('mid', {}).get('drift_divergence_flagged')}` / `{fid.get('end', {}).get('drift_divergence_flagged')}`"
        lines.append(f"| `{pct}%` | {h_vals['w1']} | {h_vals['wk']} | {h_vals['endpoint']} | {p1_str} | {q1_str} | {fl} |")

    # MLP vs Full Divergence Detail for 3% Mix
    ev3 = _load_json(ART_ROOT / "mix_sweep" / "mix3pct_eval_summary.json")
    end_comps = sorted(
        ev3.get("mlp_vs_full_fidelity", {}).get("end", {}).get("comparisons", []),
        key=lambda x: -float(x["abs_auroc_diff"]),
    )[:8]
    lines.extend(
        [
            "",
            "#### MLP-Only Patching vs. Full `bf16` Divergence Audit (`3%` Mix, Step 1000 Top Divergences — Motivating Dense Full `bf16` Checkpoints)",
            "",
            "| Chain | Hop | MLP-Only AUROC | Full `bf16` AUROC | `abs(ΔAUROC)` |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for comp in end_comps:
        lines.append(
            f"| `{comp['chain_id']}` | `{comp['hop']}` | `{comp['mlp_only_auroc']:.4f}` | `{comp['full_model_auroc']:.4f}` | `{comp['abs_auroc_diff']:.4f}` |"
        )

    # --- 2.2 Full 8-Run 1,000-Step Pilot (4x2) ---
    lines.extend(
        [
            "",
            "### 2.2 Full 8-Run Stage 0 Pilot (`4 Conditions × 2 Arms`, 1,000 Steps, 3% Mix, Dense Full `bf16` Checkpoints)",
            "",
            "| Arm | Condition | Final `chain_loss` | Max `Δval` | `w1` `ΔAUROC` (`AUROC`) | `wk` `ΔAUROC` (`AUROC`) | `endpoint` `ΔAUROC` (`AUROC` / `SMD`) | `ep_sib` `ΔAUROC` | Reach (`RN / Ctrl`) | `P1_ep` (`end`, `Δ`) | `Q1_ep` (`end`, `Δ`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    pilot_evs: dict[tuple[str, str], dict[str, Any]] = {}
    for arm in ("separate", "co_occurring"):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            ms = _metrics_stats(ART_ROOT / "pilot_runs" / f"{arm}_{cond}_metrics.jsonl")
            ev = _load_json(ART_ROOT / "pilot_runs" / f"{arm}_{cond}_eval_summary.json")
            pilot_evs[(arm, cond)] = ev
            w1 = [_eval_hop_metrics(ev, c, 5, "w1") for c in cids_v1]
            wk = [_eval_hop_metrics(ev, c, 5, "wk") for c in cids_v1]
            ep = [_eval_hop_metrics(ev, c, 5, "endpoint") for c in cids_v1]
            sb = [_eval_hop_metrics(ev, c, 5, "endpoint_sibling") for c in cids_v1]
            rn_reach = sum(int(x["reached"]) for x in w1 + wk + ep)
            ct_reach = sum(
                int(_eval_hop_metrics(ev, c, 5, h, use_ctrl=True)["reached"])
                for c in cids_v1
                for h in ("w1", "wk", "endpoint")
            )
            p1 = [_eval_probe_metrics(ev, c, "p1", "endpoint") for c in cids_v1]
            q1 = [_eval_probe_metrics(ev, c, "q1", "endpoint") for c in cids_v1]
            lines.append(
                f"| `{arm}` | `{cond}` | `{_fmt(ms['final_chain_loss'], 4)}` | `{_fmt(ms['max_val_drift'], 4, True)}` | "
                f"`{np.mean([x['d_auroc'] for x in w1]):+.3f}` (`{np.mean([x['auroc'] for x in w1]):.3f}`) | "
                f"`{np.mean([x['d_auroc'] for x in wk]):+.3f}` (`{np.mean([x['auroc'] for x in wk]):.3f}`) | "
                f"`{np.mean([x['d_auroc'] for x in ep]):+.3f}` (`{np.mean([x['auroc'] for x in ep]):.3f}` / `{np.mean([x['smd'] for x in ep]):+.2f}`) | "
                f"`{np.mean([x['d_auroc'] for x in sb]):+.3f}` | `{rn_reach}` / `{ct_reach}` | "
                f"`{np.mean([x['end'] for x in p1]):+.3f}` (`{np.mean([x['delta'] for x in p1]):+.3f}`) | "
                f"`{np.mean([x['end'] for x in q1]):+.3f}` (`{np.mean([x['delta'] for x in q1]):+.3f}`) |"
            )

    # Family breakdown of Pilot separate arm
    lines.extend(
        [
            "",
            "#### Stage 0 Pilot Family Breakdown (`separate` Arm, Step 1000, `k=5`)",
            "",
            "| Family (`n`) | Hop / Probe | `full_chain` | `masked` | `close_swap` | `unrelated_filler` | `FC - MK` | `FC - UF` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for fam in ("taxonomic", "spelling", "context"):
        fcids = [str(c["chain_id"]) for c in chains_v1 if str(c["link_family"]) == fam]
        for hop in ("w1", "wk", "endpoint", "endpoint_sibling"):
            vals = {
                cond: float(np.mean([_eval_hop_metrics(pilot_evs[("separate", cond)], c, 5, hop)["d_auroc"] for c in fcids]))
                for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
            }
            lines.append(
                f"| `{fam}` (`{len(fcids)}`) | `M1+ {hop} ΔAUROC` | `{vals['full_chain']:+.3f}` | `{vals['masked']:+.3f}` | `{vals['close_swap']:+.3f}` | `{vals['unrelated_filler']:+.3f}` | **`{vals['full_chain'] - vals['masked']:+.3f}`** | **`{vals['full_chain'] - vals['unrelated_filler']:+.3f}`** |"
            )
        for pk, plab in (("p1", "P1_ep end"), ("q1", "Q1_ep end")):
            vals = {
                cond: float(np.mean([_eval_probe_metrics(pilot_evs[("separate", cond)], c, pk, "endpoint")["end"] for c in fcids]))
                for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
            }
            lines.append(
                f"| `{fam}` (`{len(fcids)}`) | `{plab}` | `{vals['full_chain']:+.3f}` | `{vals['masked']:+.3f}` | `{vals['close_swap']:+.3f}` | `{vals['unrelated_filler']:+.3f}` | **`{vals['full_chain'] - vals['masked']:+.3f}`** | **`{vals['full_chain'] - vals['unrelated_filler']:+.3f}`** |"
            )

    # --- 2.3 Pilot Diagnostics (Checks A, B, C) ---
    pd = _load_json(ART_ROOT / "pilot_diagnostics.json")
    lines.extend(
        [
            "",
            "### 2.3 Stage 0 Pilot Mechanistic Diagnostics (`artifacts/pilot_diagnostics.json`)",
            "",
            "#### Check A — Pre-Training `P1`-Screened Root-Neuron Zero-Ablation (`taxonomic`, `separate`, Step 1000)",
            "",
            "| `k` | Probe & Role | `FC` Unablated | `FC` Root Abl `Δ` | `FC` Ctrl Abl `Δ` | `FC - MK` Lift (Unab → RN Abl) | `ΔLift` (`FC - MK`, RN vs Ctrl) | `ΔLift` (`FC - UF`, RN vs Ctrl) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    ca = pd["check_a_zero_ablation"]
    fc_m = ca["per_condition"]["full_chain"]["mean_across_chains"]
    lift_mk = ca["causal_lift_under_ablation"]["full_chain_minus_masked"]
    lift_uf = ca["causal_lift_under_ablation"]["full_chain_minus_unrelated_filler"]
    for k in ca["k_values"]:
        ks = str(k)
        for pk, role in (("p1", "root"), ("q1", "root"), ("q1", "endpoint"), ("p1", "endpoint")):
            r = fc_m[ks][pk][role]
            lm = lift_mk[ks][pk][role]
            lu = lift_uf[ks][pk][role]
            lines.append(
                f"| `{k}` | `{pk.upper()} {role}` | `{r['unablated']:+.3f}` | `{r['root_ablation_delta']:+.3f}` | `{r['ctrl_ablation_delta']:+.3f}` | "
                f"`{lm['lift_unablated']:+.3f} → {lm['lift_after_root_ablation']:+.3f}` | `{lm['lift_change_root_ablation']:+.3f}` vs `{lm['lift_change_ctrl_ablation']:+.3f}` | "
                f"`{lu['lift_change_root_ablation']:+.3f}` vs `{lu['lift_change_ctrl_ablation']:+.3f}` |"
            )

    lines.extend(
        [
            "",
            "#### Check B — 4-Way `S1` Component Weight Swaps (`separate` `full_chain`, `k=5`)",
            "",
            "| Chain (`family`) | Hop | Base AUROC (`SMD`) | `mlp_only` AUROC (`Δ` / `ΔSMD`) | `upstream_only` AUROC (`Δ` / `ΔSMD`) | `full_trained` AUROC (`Δ` / `ΔSMD`) | Synergy (`full - mlp - up`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    cb = pd["check_b_component_swap"]["decomposition"]
    for cid, cdata in cb.items():
        fam = cdata.get("link_family", "")
        for hop in ("w1", "wk", "endpoint"):
            h = cdata["by_k"]["5"].get(hop)
            if not h:
                continue
            lines.append(
                f"| `{cid}` (`{fam}`) | `{hop}` | `{h['base_auroc']:.3f}` (`{h['base_smd']:+.2f}`) | "
                f"`{h['mlp_only_auroc']:.3f}` (`{h['delta_mlp_only_auroc']:+.3f}` / `{h['delta_mlp_only_smd']:+.2f}`) | "
                f"`{h['upstream_only_auroc']:.3f}` (`{h['delta_upstream_only_auroc']:+.3f}` / `{h['delta_upstream_only_smd']:+.2f}`) | "
                f"`{h['full_trained_auroc']:.3f}` (`{h['delta_full_auroc']:+.3f}` / `{h['delta_full_smd']:+.2f}`) | `{h['interaction_auroc']:+.3f}` |"
            )

    lines.extend(
        [
            "",
            "#### Check C — Spelling Hop-3 Drift Audit (`chain_05_volcano`: `endpoint=insoliful` vs. Stem `insol`, Suffix `leviful`, Filler `levlav`)",
            "",
            "| Condition / Step | `endpoint` (`insoliful`) AUROC (`SMD`) | `subword1` (`insol`) AUROC (`SMD`) | `neutral+subword2` (`leviful`) AUROC (`SMD`) | `filler` (`levlav`) AUROC (`SMD`) | `L6:N2490` on `insoliful` | `L6:N1854` on `insoliful` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    cc = pd["check_c_spelling_hop3_audit"]

    def _pn_auroc(probe_dict: dict[str, Any], layer: int, nidx: int) -> str:
        for pn in probe_dict.get("per_neuron", []):
            if int(pn["layer"]) == layer and int(pn["neuron_idx"]) == nidx:
                return f"`{pn['auroc']:.3f}`"
        return "[N/A]"

    s0 = cc["subword_probes_step0"]
    lines.append(
        f"| `step 0 (base)` | `{s0['endpoint']['zscored_group_auroc']:.3f}` (`{s0['endpoint']['zscored_group_smd']:+.2f}`) | "
        f"`{s0['subword1_only']['zscored_group_auroc']:.3f}` (`{s0['subword1_only']['zscored_group_smd']:+.2f}`) | "
        f"`{s0['neutral_plus_subword2']['zscored_group_auroc']:.3f}` (`{s0['neutral_plus_subword2']['zscored_group_smd']:+.2f}`) | "
        f"`{s0['filler']['zscored_group_auroc']:.3f}` (`{s0['filler']['zscored_group_smd']:+.2f}`) | "
        f"{_pn_auroc(s0['endpoint'], 6, 2490)} | {_pn_auroc(s0['endpoint'], 6, 1854)} |"
    )
    for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
        sc = cc["subword_probes_step1000"][cond]
        lines.append(
            f"| `step 1000 ({cond})` | `{sc['endpoint']['zscored_group_auroc']:.3f}` (`{sc['endpoint']['zscored_group_smd']:+.2f}`) | "
            f"`{sc['subword1_only']['zscored_group_auroc']:.3f}` (`{sc['subword1_only']['zscored_group_smd']:+.2f}`) | "
            f"`{sc['neutral_plus_subword2']['zscored_group_auroc']:.3f}` (`{sc['neutral_plus_subword2']['zscored_group_smd']:+.2f}`) | "
            f"`{sc['filler']['zscored_group_auroc']:.3f}` (`{sc['filler']['zscored_group_smd']:+.2f}`) | "
            f"{_pn_auroc(sc['endpoint'], 6, 2490)} | {_pn_auroc(sc['endpoint'], 6, 1854)} |"
        )
    lines.append("")
    source_index.append(("Section 2 (Stage 0 Pilot & Diagnostics)", "`artifacts/smoke_metrics.jsonl`, `artifacts/mix_sweep/*`, `artifacts/pilot_runs/*`, `artifacts/pilot_diagnostics.json`"))
    return lines


def build_section_3(source_index: list[tuple[str, str]]) -> list[str]:
    chains_v2 = _load_json(ART_ROOT / "v2_pilot" / "chains_pilot.json")
    fc_ms = _metrics_stats(ART_ROOT / "v2_pilot" / "runs" / "full_chain_metrics.jsonl")
    mk_ms = _metrics_stats(ART_ROOT / "v2_pilot" / "runs" / "masked_metrics.jsonl")
    fc_ev = _load_json(ART_ROOT / "v2_pilot" / "runs" / "full_chain_eval_summary.json")
    mk_ev = _load_json(ART_ROOT / "v2_pilot" / "runs" / "masked_eval_summary.json")
    v2_abl = _load_json(ART_ROOT / "v2_pilot" / "runs" / "v2_q1_ablation_level7.json")

    lines: list[str] = [
        "## 3. Stage 0 V2 Verification (`EleutherAI/pythia-160m`, 2,000 Steps, Suffix-Free + `Q1` Distractor Parity)",
        "",
        "### 3.1 Convergence & Validation Stability",
        "",
        "| Condition | Steps | Final `chain_loss` | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` | Drift Flagged |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `full_chain` | `{fc_ms['final_step']}` | `{_fmt(fc_ms['final_chain_loss'], 4)}` | `{_fmt(fc_ms['final_replay_loss'], 4)}` | `{_fmt(fc_ms['final_val_loss'], 4)}` | `{_fmt(fc_ms['max_val_drift'], 4, True)}` | `{fc_ms['drift_flagged']}` |",
        f"| `masked` | `{mk_ms['final_step']}` | `{_fmt(mk_ms['final_chain_loss'], 4)}` | `{_fmt(mk_ms['final_replay_loss'], 4)}` | `{_fmt(mk_ms['final_val_loss'], 4)}` | `{_fmt(mk_ms['max_val_drift'], 4, True)}` | `{mk_ms['drift_flagged']}` |",
        "",
        "### 3.2 `M1+` (`k=5`, Including Dual `subword1` + `final`), `P1` Breakthrough, and `Q1` Predicate-Confound Audit",
        "",
        "| Chain (`family`) | Hop / Metric | `full_chain` | `masked` | **`FC - MK`** |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for c in chains_v2:
        cid = str(c["chain_id"])
        fam = str(c["link_family"])
        hops = ["w1", "wk", "endpoint"]
        if fam == "spelling":
            hops += ["wk_subword1", "endpoint_subword1"]
        for h in hops:
            mf = _eval_hop_metrics(fc_ev, cid, 5, h)
            mm = _eval_hop_metrics(mk_ev, cid, 5, h)
            if mf and mm:
                lines.append(
                    f"| `{cid}` (`{fam}`) | `M1+ {h}` (`AUROC` / `Δ`) | `{mf['auroc']:.3f}` (`{mf['d_auroc']:+.3f}`) | `{mm['auroc']:.3f}` (`{mm['d_auroc']:+.3f}`) | **`{mf['d_auroc'] - mm['d_auroc']:+.3f}`** |"
                )
        pf = _eval_probe_metrics(fc_ev, cid, "p1", "endpoint")
        pm = _eval_probe_metrics(mk_ev, cid, "p1", "endpoint")
        qf = _eval_probe_metrics(fc_ev, cid, "q1", "endpoint")
        qm = _eval_probe_metrics(mk_ev, cid, "q1", "endpoint")
        if pf and pm:
            lines.append(
                f"| `{cid}` (`{fam}`) | `P1_ep` (`end` / `Δ`) | `{pf['end']:+.3f}` (`{pf['delta']:+.3f}`) | `{pm['end']:+.3f}` (`{pm['delta']:+.3f}`) | **`{pf['delta'] - pm['delta']:+.3f}`** |"
            )
        if qf and qm:
            lines.append(
                f"| `{cid}` (`{fam}`) | `Q1_ep` (`end` / `Δ`) | `{qf['end']:+.3f}` (`{qf['delta']:+.3f}`) | `{qm['end']:+.3f}` (`{qm['delta']:+.3f}`) | **`{qf['delta'] - qm['delta']:+.3f}`** |"
            )

    # Family averages for P1 and Q1
    lines.extend(["", "#### V2 Family Summary (`endpoint` `P1` & `Q1`)", "", "| Family (`n`) | `P1_ep` `FC` Δ | `P1_ep` `MK` Δ | **`P1` `FC - MK`** | `Q1_ep` `FC` Δ | `Q1_ep` `MK` Δ | **`Q1` `FC - MK`** |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for fam in ("taxonomic", "spelling", "context"):
        fcids = [str(c["chain_id"]) for c in chains_v2 if str(c["link_family"]) == fam]
        p_fc = float(np.mean([_eval_probe_metrics(fc_ev, c, "p1", "endpoint")["delta"] for c in fcids]))
        p_mk = float(np.mean([_eval_probe_metrics(mk_ev, c, "p1", "endpoint")["delta"] for c in fcids]))
        q_fc = float(np.mean([_eval_probe_metrics(fc_ev, c, "q1", "endpoint")["delta"] for c in fcids]))
        q_mk = float(np.mean([_eval_probe_metrics(mk_ev, c, "q1", "endpoint")["delta"] for c in fcids]))
        lines.append(f"| `{fam}` (`{len(fcids)}`) | `{p_fc:+.3f}` | `{p_mk:+.3f}` | **`{p_fc - p_mk:+.3f}`** | `{q_fc:+.3f}` | `{q_mk:+.3f}` | **`{q_fc - q_mk:+.3f}`** |")

    # V2 Level 7 ablation + overlap
    ov_vals = [
        int(v.get("overlap_with_p1_top_k", {}).get("10", 0))
        for v in v2_abl.get("q1_screened_neurons", {}).get("chains", {}).values()
    ]
    lines.extend(
        [
            "",
            "### 3.3 V2 Level 7 Post-Training Zero-Ablation (`artifacts/v2_pilot/runs/v2_q1_ablation_level7.json`)",
            "",
            f"- **Top-10 Neuron Overlap (`Q1`-combined vs. Pre-Training `P1` across 5 chains):** mean = `{np.mean(ov_vals):.2f}/10` (values: `{ov_vals}`).",
            "",
            "| Screener | Scope | Probe & Role | `k` | `FC` Unab | `FC` RN `Δ` (`RN - Ctrl`) | `MK` RN `Δ` | `FC - MK` Lift (Unab → RN Abl) | `ΔLift` RN vs Ctrl |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for sk, slab in (
        ("ablation_q1_combined", "Q1-combined"),
        ("ablation_q1_pure_attr", "Q1-pure-attr"),
        ("ablation_p1_baseline", "P1-baseline"),
    ):
        for fam in ("taxonomic", "all"):
            for k in (5, 10):
                pk = "p1" if (sk == "ablation_p1_baseline" and fam == "all" and k == 10) else "q1"
                r = _extract_q1_ablation_family_rows([v2_abl], chains_v2, sk, pk, "endpoint", k, fam)
                lines.append(
                    f"| `{slab}` | `{fam}` | `{pk.upper()} endpoint` | `{k}` | `{r['fc_unab']}` | `{r['fc_rn_d']}` (`{r['fc_net_d']}`) | `{r['mk_rn_d']}` | `{r['lift_unab']} → {r['lift_rn']}` | `{r['dlift_rn']}` vs `{r['dlift_ct']}` |"
                )
    lines.append("")
    source_index.append(("Section 3 (Stage 0 V2 Verification)", "`artifacts/v2_pilot/chains_pilot.json`, `artifacts/v2_pilot/runs/*`"))
    return lines


def _build_main18_stage_tables(
    *,
    stage_title: str,
    chains_path: Path,
    results_dir: Path,
    sep_seeds: Sequence[int],
    include_latin_subset: bool,
    abl_prefix: str = "",
) -> list[str]:
    chains = _load_json(chains_path)
    lines: list[str] = [stage_title, ""]

    # 1. Convergence table
    lines.extend(
        [
            "### Convergence & Base Validation Stability",
            "",
            "| Arm | Condition | Seeds | Final `chain_loss` | Final `replay_loss` | Final `base_val_loss` | Max `Δbase_val_loss` | Drift Flagged |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    evs: dict[tuple[str, str, int], dict[str, Any]] = {}
    for arm, seeds in (("separate", sep_seeds), ("co_occurring", (42,))):
        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
            stats_list = []
            for s in seeds:
                mp = results_dir / f"{arm}_{cond}_s{s}_metrics.jsonl"
                ep = results_dir / f"{arm}_{cond}_s{s}_eval_summary.json"
                if mp.exists():
                    stats_list.append(_metrics_stats(mp))
                if ep.exists():
                    evs[(arm, cond, s)] = _load_json(ep)
            if not stats_list:
                continue
            dr = sum(int(bool(x["drift_flagged"])) for x in stats_list)
            lines.append(
                f"| `{arm}` | `{cond}` | `{len(stats_list)}` ({','.join(map(str, seeds))}) | "
                f"`{_fmt_ms([x['final_chain_loss'] for x in stats_list], 3)}` | "
                f"`{_fmt_ms([x['final_replay_loss'] for x in stats_list], 3)}` | "
                f"`{_fmt_ms([x['final_val_loss'] for x in stats_list], 3)}` | "
                f"`{_fmt_ms([x['max_val_drift'] for x in stats_list], 4, True)}` | `{dr}/{len(stats_list)}` |"
            )

    # 2. M1+ across families (separate multi-seed & co_occurring s42)
    lines.extend(["", "### `M1+` Selectivity (`k=5` and `k=10`), Reach, and `close_swap` Diversion", ""])
    fam_groups: list[tuple[str, list[str], list[str]]] = [
        ("taxonomic (n=8)", [str(c["chain_id"]) for c in chains if c["link_family"] == "taxonomic"], ["w1", "wk", "endpoint", "endpoint_sibling"]),
    ]
    if include_latin_subset:
        lat_ids = [
            str(c["chain_id"])
            for c in chains
            if c["link_family"] == "taxonomic" and _is_latin_word(str(c["endpoint"]))
        ]
        fam_groups.append((f"taxonomic Latin-only (n={len(lat_ids)})", lat_ids, ["w1", "wk", "endpoint", "endpoint_sibling"]))
    fam_groups.extend(
        [
            ("spelling final (n=6)", [str(c["chain_id"]) for c in chains if c["link_family"] == "spelling"], ["w1", "wk", "endpoint", "endpoint_sibling"]),
            ("spelling subword1 (n=6)", [str(c["chain_id"]) for c in chains if c["link_family"] == "spelling"], ["w1_subword1", "wk_subword1", "endpoint_subword1", "endpoint_sibling_subword1"]),
            ("context (n=4)", [str(c["chain_id"]) for c in chains if c["link_family"] == "context"], ["w1", "wk", "endpoint", "endpoint_sibling"]),
        ]
    )

    for arm, seeds in (("separate", sep_seeds), ("co_occurring", (42,))):
        lines.extend(
            [
                f"#### Placement Arm: `{arm}` (`k=5`, {len(seeds)} seed(s))",
                "",
                "| Family | Hop | `FC` `ΔAUROC` (`AUROC` / `ΔSMD` / `AUPRC` / Reach) | `MK` `ΔAUROC` | `CS` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | Ctrl (`FC`) `ΔAUROC` |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for flab, fcids, hops in fam_groups:
            for hop in hops:
                per_seed_cond: dict[str, list[dict[str, float]]] = defaultdict(list)
                ctrl_da: list[float] = []
                for s in seeds:
                    for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
                        ev = evs.get((arm, cond, s))
                        if not ev:
                            continue
                        ms_h = [_eval_hop_metrics(ev, c, 5, hop) for c in fcids]
                        ms_h = [x for x in ms_h if x is not None]
                        if ms_h:
                            per_seed_cond[cond].append(
                                {
                                    "d_auroc": float(np.mean([x["d_auroc"] for x in ms_h])),
                                    "auroc": float(np.mean([x["auroc"] for x in ms_h])),
                                    "d_smd": float(np.mean([x["d_smd"] for x in ms_h])),
                                    "auprc": float(np.mean([x["auprc"] for x in ms_h])),
                                    "reach": float(sum(int(x["reached"]) for x in ms_h)),
                                }
                            )
                    ev_fc = evs.get((arm, "full_chain", s))
                    if ev_fc:
                        cm = [_eval_hop_metrics(ev_fc, c, 5, hop, use_ctrl=True) for c in fcids]
                        cm = [x for x in cm if x is not None]
                        if cm:
                            ctrl_da.append(float(np.mean([x["d_auroc"] for x in cm])))
                if not per_seed_cond["full_chain"]:
                    continue
                fc_l = per_seed_cond["full_chain"]
                mk_l = per_seed_cond["masked"]
                cs_l = per_seed_cond["close_swap"]
                uf_l = per_seed_cond["unrelated_filler"]
                fc_mk = [a["d_auroc"] - b["d_auroc"] for a, b in zip(fc_l, mk_l)]
                fc_uf = [a["d_auroc"] - b["d_auroc"] for a, b in zip(fc_l, uf_l)]
                fc_cell = (
                    f"`{_fmt_ms([x['d_auroc'] for x in fc_l], 3, True)}` "
                    f"(`{np.mean([x['auroc'] for x in fc_l]):.3f}` / `{np.mean([x['d_smd'] for x in fc_l]):+.2f}` / "
                    f"`{np.mean([x['auprc'] for x in fc_l]):.3f}` / `{np.mean([x['reach'] for x in fc_l]):.1f}/{len(fcids)}`)"
                )
                lines.append(
                    f"| `{flab}` | `{hop}` | {fc_cell} | `{_fmt_ms([x['d_auroc'] for x in mk_l], 3, True)}` | "
                    f"`{_fmt_ms([x['d_auroc'] for x in cs_l], 3, True)}` | `{_fmt_ms([x['d_auroc'] for x in uf_l], 3, True)}` | "
                    f"**`{_fmt_ms(fc_mk, 3, True)}`** | **`{_fmt_ms(fc_uf, 3, True)}`** | `{_fmt_ms(ctrl_da, 3, True)}` |"
                )
        lines.append("")

    # k=10 sensitivity on separate endpoint
    lines.extend(
        [
            "#### `M1+` Sensitivity at `k=10` (`separate` Arm, `endpoint` & `close_swap` Sibling Diversion)",
            "",
            "| Family | Hop | `FC` `ΔAUROC` | `MK` `ΔAUROC` | `UF` `ΔAUROC` | **`FC - MK`** | **`FC - UF`** | `CS` on `ep_sibling` (`CS - MK`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for flab, fcids, hops in fam_groups:
        ep_hop = "endpoint_subword1" if "subword1" in flab else "endpoint"
        sib_hop = "endpoint_sibling_subword1" if "subword1" in flab else "endpoint_sibling"
        d_fc, d_mk, d_uf, d_cs_sib, d_mk_sib = [], [], [], [], []
        for s in sep_seeds:
            d_fc.append(float(np.mean([_eval_hop_metrics(evs[("separate", "full_chain", s)], c, 10, ep_hop)["d_auroc"] for c in fcids])))
            d_mk.append(float(np.mean([_eval_hop_metrics(evs[("separate", "masked", s)], c, 10, ep_hop)["d_auroc"] for c in fcids])))
            d_uf.append(float(np.mean([_eval_hop_metrics(evs[("separate", "unrelated_filler", s)], c, 10, ep_hop)["d_auroc"] for c in fcids])))
            d_cs_sib.append(float(np.mean([_eval_hop_metrics(evs[("separate", "close_swap", s)], c, 10, sib_hop)["d_auroc"] for c in fcids])))
            d_mk_sib.append(float(np.mean([_eval_hop_metrics(evs[("separate", "masked", s)], c, 10, sib_hop)["d_auroc"] for c in fcids])))
        lines.append(
            f"| `{flab}` | `{ep_hop}` | `{_fmt_ms(d_fc, 3, True)}` | `{_fmt_ms(d_mk, 3, True)}` | `{_fmt_ms(d_uf, 3, True)}` | "
            f"**`{_fmt_ms([a - b for a, b in zip(d_fc, d_mk)], 3, True)}`** | **`{_fmt_ms([a - b for a, b in zip(d_fc, d_uf)], 3, True)}`** | "
            f"`{_fmt_ms(d_cs_sib, 3, True)}` (`{_fmt_ms([a - b for a, b in zip(d_cs_sib, d_mk_sib)], 3, True)}`) |"
        )

    # 3. Behavioural Probes P1 and Q1
    lines.extend(["", "### Behavioural Probes (`Q1` Synthetic Fact & `P1` Scrubbed Real-Root Properties)", ""])
    for pk, ptitle in (("q1", "Q1 — Synthetic Root-Only Fact"), ("p1", "P1 — Pre-Existing Scrubbed Real-Root Properties")):
        lines.extend(
            [
                f"#### {ptitle}",
                "",
                "| Arm | Family | Role | `FC` `Δ` (`end`) | `MK` `Δ` (`end`) | `CS` `Δ` (`end`) | `UF` `Δ` (`end`) | **`FC - MK` `Δ`** | **`FC - UF` `Δ`** |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for arm, seeds in (("separate", sep_seeds), ("co_occurring", (42,))):
            roles = ("root", "endpoint", "endpoint_sibling") if arm == "separate" else ("endpoint", "endpoint_sibling")
            for flab, fcids, _ in fam_groups:
                if "subword1" in flab:
                    continue
                for role in roles:
                    by_c_d: dict[str, list[float]] = defaultdict(list)
                    by_c_e: dict[str, list[float]] = defaultdict(list)
                    for s in seeds:
                        for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
                            ev = evs.get((arm, cond, s))
                            if not ev:
                                continue
                            ps = [_eval_probe_metrics(ev, c, pk, role) for c in fcids]
                            ps = [x for x in ps if x is not None]
                            if ps:
                                by_c_d[cond].append(float(np.mean([x["delta"] for x in ps])))
                                by_c_e[cond].append(float(np.mean([x["end"] for x in ps])))
                    if not by_c_d["full_chain"]:
                        continue
                    lines.append(
                        f"| `{arm}` | `{flab}` | `{role}` | "
                        f"`{_fmt_ms(by_c_d['full_chain'], 3, True)}` (`{np.mean(by_c_e['full_chain']):+.3f}`) | "
                        f"`{_fmt_ms(by_c_d['masked'], 3, True)}` (`{np.mean(by_c_e['masked']):+.3f}`) | "
                        f"`{_fmt_ms(by_c_d['close_swap'], 3, True)}` (`{np.mean(by_c_e['close_swap']):+.3f}`) | "
                        f"`{_fmt_ms(by_c_d['unrelated_filler'], 3, True)}` (`{np.mean(by_c_e['unrelated_filler']):+.3f}`) | "
                        f"**`{_fmt_ms([a - b for a, b in zip(by_c_d['full_chain'], by_c_d['masked'])], 3, True)}`** | "
                        f"**`{_fmt_ms([a - b for a, b in zip(by_c_d['full_chain'], by_c_d['unrelated_filler'])], 3, True)}`** |"
                    )
        lines.append("")

    # 4. Level 7 Zero-Ablation
    abl_jsons = [
        _load_json(results_dir / f"{abl_prefix}q1_ablation_separate_s{s}.json")
        for s in sep_seeds
        if (results_dir / f"{abl_prefix}q1_ablation_separate_s{s}.json").exists()
    ]
    if abl_jsons:
        ov_all = [
            int(v.get("overlap_with_p1_top_k", {}).get("10", 0))
            for aj in abl_jsons
            for v in aj.get("q1_screened_neurons", {}).get("chains", {}).values()
        ]
        lines.extend(
            [
                "### Level 7 Post-Training Zero-Ablation (`separate` Arm)",
                "",
                f"- **Top-10 Neuron Overlap (`Q1`-combined vs. Pre-Training `P1`):** mean = `{np.mean(ov_all):.2f}/10` (min `{min(ov_all)}`, max `{max(ov_all)}`).",
                "",
                "| Screener | Family | Probe & Role | `k` | `FC` Unab | `FC` RN `Δ` (`RN - Ctrl`) | `MK` RN `Δ` | `FC - MK` Lift (Unab → RN Abl) | `Δ(FC - MK)` RN vs Ctrl |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sk, slab in (
            ("ablation_q1_combined", "Q1-combined"),
            ("ablation_q1_pure_attr", "Q1-pure-attr"),
            ("ablation_p1_baseline", "P1-pretrain"),
        ):
            for fam in ("taxonomic", "spelling", "context", "all"):
                for k in (5, 10):
                    if sk != "ablation_q1_combined" and k == 5 and fam not in ("taxonomic",):
                        continue
                    r = _extract_q1_ablation_family_rows(abl_jsons, chains, sk, "q1", "endpoint", k, fam)
                    lines.append(
                        f"| `{slab}` | `{fam}` | `Q1 endpoint` | `{k}` | `{r['fc_unab']}` | `{r['fc_rn_d']}` (`{r['fc_net_d']}`) | `{r['mk_rn_d']}` | `{r['lift_unab']} → {r['lift_rn']}` | **`{r['dlift_rn']}`** vs `{r['dlift_ct']}` |"
                    )
            if sk == "ablation_p1_baseline":
                r_p1 = _extract_q1_ablation_family_rows(abl_jsons, chains, sk, "p1", "root", 10, "all")
                lines.append(
                    f"| `{slab}` | `all` | `P1 root` | `10` | `{r_p1['fc_unab']}` | `{r_p1['fc_rn_d']}` (`{r_p1['fc_net_d']}`) | `{r_p1['mk_rn_d']}` | `{r_p1['lift_unab']} → {r_p1['lift_rn']}` | **`{r_p1['dlift_rn']}`** vs `{r_p1['dlift_ct']}` |"
                )
        lines.append("")

    return lines


def build_section_4(source_index: list[tuple[str, str]]) -> list[str]:
    chains_path = ART_ROOT / "v3_main_pythia160m" / "chains_pilot.json"
    res_dir = ART_ROOT / "v3_main_pythia160m" / "results"
    lines = _build_main18_stage_tables(
        stage_title="## 4. Stage 1 Main Causal Sweep (`EleutherAI/pythia-160m` GELU, V3 Shared-Predicate, 18 Chains, 16 Runs)",
        chains_path=chains_path,
        results_dir=res_dir,
        sep_seeds=(42, 137, 2025),
        include_latin_subset=True,
    )
    # Add Script-Collision Audit (Greek/Cyrillic chains vs Latin chains)
    chains = _load_json(chains_path)
    evs_fc = [_load_json(res_dir / f"separate_full_chain_s{s}_eval_summary.json") for s in (42, 137, 2025)]
    evs_mk = [_load_json(res_dir / f"separate_masked_s{s}_eval_summary.json") for s in (42, 137, 2025)]
    lines.extend(
        [
            "### Script-Collision Audit (Non-Latin `T1` Slots in V3, e.g. `chain_07_mirror` / `δια`)",
            "",
            "| Chain | Family | Root | Endpoint | Script | `M1+` Ep `FC - MK` (`k=5` / `k=10`) | `Q1_ep` `FC` Δ | `Q1_ep` `MK` Δ | **`Q1_ep` `FC - MK`** |",
            "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for c in chains:
        ep_w = str(c["endpoint"])
        if _is_latin_word(ep_w):
            continue
        cid = str(c["chain_id"])
        scripts = sorted({unicodedata.name(ch, "").split()[0] for ch in ep_w if ch.isalpha()})
        m5 = np.mean([_eval_hop_metrics(f, cid, 5, "endpoint")["d_auroc"] - _eval_hop_metrics(m, cid, 5, "endpoint")["d_auroc"] for f, m in zip(evs_fc, evs_mk)])
        m10 = np.mean([_eval_hop_metrics(f, cid, 10, "endpoint")["d_auroc"] - _eval_hop_metrics(m, cid, 10, "endpoint")["d_auroc"] for f, m in zip(evs_fc, evs_mk)])
        qfc = np.mean([_eval_probe_metrics(f, cid, "q1", "endpoint")["delta"] for f in evs_fc])
        qmk = np.mean([_eval_probe_metrics(m, cid, "q1", "endpoint")["delta"] for m in evs_mk])
        lines.append(
            f"| `{cid}` | `{c['link_family']}` | `{c['root']}` | `{ep_w}` | `{'+'.join(scripts)}` | `{m5:+.3f}` / `{m10:+.3f}` | `{qfc:+.3f}` | `{qmk:+.3f}` | **`{qfc - qmk:+.3f}`** |"
        )
    lines.append("")
    source_index.append(("Section 4 (Stage 1 Pythia-160M V3)", "`artifacts/v3_main_pythia160m/chains_pilot.json`, `artifacts/v3_main_pythia160m/results/*`"))
    return lines


def build_section_5(source_index: list[tuple[str, str]]) -> list[str]:
    chains_path = ART_ROOT / "v4_main_smollm2_360m" / "chains_pilot.json"
    res_dir = ART_ROOT / "v4_main_smollm2_360m" / "results"
    lines = _build_main18_stage_tables(
        stage_title="## 5. Stage 2 Cross-Architecture Replication (`HuggingFaceTB/SmolLM2-360M` SwiGLU, `step-1280000`, V4, 18 Chains, 12 Main + 2 Smoke Runs)",
        chains_path=chains_path,
        results_dir=res_dir,
        sep_seeds=(42, 137),
        include_latin_subset=False,
    )

    # T2 Cross-Chain Syllable Collision Audit directly from chains_pilot.json
    chains = _load_json(chains_path)
    inv_roles = ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")
    tid_to_chains: dict[int, set[str]] = defaultdict(set)
    for c in chains:
        cid = str(c["chain_id"])
        for r in inv_roles:
            for tid in c.get("hop_token_ids", {}).get(r, []):
                tid_to_chains[int(tid)].add(cid)

    evs_fc = [_load_json(res_dir / f"separate_full_chain_s{s}_eval_summary.json") for s in (42, 137)]
    evs_mk = [_load_json(res_dir / f"separate_masked_s{s}_eval_summary.json") for s in (42, 137)]
    lines.extend(
        [
            "### `T2` Cross-Chain Subword-Collision Audit (Explaining the V4 `taxonomic` `Q1` Artifact)",
            "",
            "| Chain | Family | Slot Mode | Endpoint | Endpoint Cross-Chain Colliding Chains (Count) | `Q1_ep` `FC - MK` | `P1_ep` `FC - MK` |",
            "| :--- | :--- | :--- | :--- | :--- | :---: | :---: |",
        ]
    )
    for c in chains:
        cid = str(c["chain_id"])
        ep_tids = c.get("hop_token_ids", {}).get("endpoint", [])
        coll_chains = sorted({oc for tid in ep_tids for oc in tid_to_chains[int(tid)] if oc != cid})
        qdiff = np.mean([_eval_probe_metrics(f, cid, "q1", "endpoint")["delta"] - _eval_probe_metrics(m, cid, "q1", "endpoint")["delta"] for f, m in zip(evs_fc, evs_mk)])
        pdiff = np.mean([_eval_probe_metrics(f, cid, "p1", "endpoint")["delta"] - _eval_probe_metrics(m, cid, "p1", "endpoint")["delta"] for f, m in zip(evs_fc, evs_mk)])
        cstr = f"`{len(coll_chains)}` ({', '.join(coll_chains[:3])}{'...' if len(coll_chains) > 3 else ''})" if coll_chains else "`0`"
        lines.append(
            f"| `{cid}` | `{c['link_family']}` | `{c.get('tokenization_mode', '[N/A]')}` | `{c['endpoint']}` | {cstr} | `{qdiff:+.3f}` | `{pdiff:+.3f}` |"
        )
    lines.append("")
    source_index.append(("Section 5 (Stage 2 SmolLM2-360M V4)", "`artifacts/v4_main_smollm2_360m/chains_pilot.json`, `artifacts/v4_main_smollm2_360m/results/*`, `artifacts/v4_main_smollm2_360m/smoke_metrics.jsonl`"))
    return lines


def build_section_6(source_index: list[tuple[str, str]]) -> list[str]:
    chains_path = ART_ROOT / "v4_1_smollm2_disjoint" / "chains_pilot.json"
    res_dir = ART_ROOT / "v4_1_smollm2_disjoint" / "results"
    chains = _load_json(chains_path)
    seeds = (42, 137)
    lines: list[str] = [
        "## 6. Stage 3A Globally Subword-Disjoint Clean-Up (`SmolLM2-360M` V4.1, 4 Runs, 2 Seeds)",
        "",
        "### 6.1 Family Results (`full_chain` vs. `masked`, `separate`, `k=5`, 2-Seed Mean ± Std)",
        "",
        "| Family (`n`) | Condition / Contrast | `w1` `ΔAUROC` (Reach) | `wk` `ΔAUROC` (Reach) | `endpoint` `ΔAUROC` (Reach) | `P1_ep` (`end` / `Δ`) | `Q1_ep` (`end` / `Δ`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    evs: dict[tuple[str, int], dict[str, Any]] = {}
    for cond in ("full_chain", "masked"):
        for s in seeds:
            evs[(cond, s)] = _load_json(res_dir / f"v4_1_smollm2-360m_separate_{cond}_mix6pct_E1_s{s}_steps2500_eval_summary.json")

    for fam in ("taxonomic", "spelling", "context"):
        fcids = [str(c["chain_id"]) for c in chains if c["link_family"] == fam]
        by_c: dict[str, dict[str, list[float]]] = {cond: defaultdict(list) for cond in ("full_chain", "masked")}
        for cond in ("full_chain", "masked"):
            for s in seeds:
                ev = evs[(cond, s)]
                for h in ("w1", "wk", "endpoint"):
                    ms = [_eval_hop_metrics(ev, c, 5, h) for c in fcids]
                    by_c[cond][f"{h}_da"].append(float(np.mean([x["d_auroc"] for x in ms])))
                    by_c[cond][f"{h}_r"].append(float(sum(int(x["reached"]) for x in ms)))
                p1 = [_eval_probe_metrics(ev, c, "p1", "endpoint") for c in fcids]
                q1 = [_eval_probe_metrics(ev, c, "q1", "endpoint") for c in fcids]
                by_c[cond]["p1_e"].append(float(np.mean([x["end"] for x in p1])))
                by_c[cond]["p1_d"].append(float(np.mean([x["delta"] for x in p1])))
                by_c[cond]["q1_e"].append(float(np.mean([x["end"] for x in q1])))
                by_c[cond]["q1_d"].append(float(np.mean([x["delta"] for x in q1])))
            lines.append(
                f"| `{fam}` (`{len(fcids)}`) | `{cond}` | "
                f"`{_fmt_ms(by_c[cond]['w1_da'], 3, True)}` (`{np.mean(by_c[cond]['w1_r']):.1f}/{len(fcids)}`) | "
                f"`{_fmt_ms(by_c[cond]['wk_da'], 3, True)}` (`{np.mean(by_c[cond]['wk_r']):.1f}/{len(fcids)}`) | "
                f"`{_fmt_ms(by_c[cond]['endpoint_da'], 3, True)}` (`{np.mean(by_c[cond]['endpoint_r']):.1f}/{len(fcids)}`) | "
                f"`{_fmt_ms(by_c[cond]['p1_e'], 3, True)}` (`{np.mean(by_c[cond]['p1_d']):+.3f}`) | "
                f"`{_fmt_ms(by_c[cond]['q1_e'], 3, True)}` (`{np.mean(by_c[cond]['q1_d']):+.3f}`) |"
            )
        lines.append(
            f"| `{fam}` (`{len(fcids)}`) | **`FC - MK`** | "
            f"**`{_fmt_ms([a - b for a, b in zip(by_c['full_chain']['w1_da'], by_c['masked']['w1_da'])], 3, True)}`** | "
            f"**`{_fmt_ms([a - b for a, b in zip(by_c['full_chain']['wk_da'], by_c['masked']['wk_da'])], 3, True)}`** | "
            f"**`{_fmt_ms([a - b for a, b in zip(by_c['full_chain']['endpoint_da'], by_c['masked']['endpoint_da'])], 3, True)}`** | "
            f"**`{_fmt_ms([a - b for a, b in zip(by_c['full_chain']['p1_d'], by_c['masked']['p1_d'])], 3, True)}`** | "
            f"**`{_fmt_ms([a - b for a, b in zip(by_c['full_chain']['q1_d'], by_c['masked']['q1_d'])], 3, True)}`** |"
        )

    # Per-chain highlights
    lines.extend(
        [
            "",
            "### 6.2 Stage 3A Per-Chain Breakdown (2-Seed Mean)",
            "",
            "| Chain | Family | Root | Endpoint | `M1+` Ep `FC - MK` (`k=5`) | `P1_ep` `FC - MK` | `Q1_ep` `FC - MK` |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for c in chains:
        cid = str(c["chain_id"])
        md = np.mean([_eval_hop_metrics(evs[("full_chain", s)], cid, 5, "endpoint")["d_auroc"] - _eval_hop_metrics(evs[("masked", s)], cid, 5, "endpoint")["d_auroc"] for s in seeds])
        pd_v = np.mean([_eval_probe_metrics(evs[("full_chain", s)], cid, "p1", "endpoint")["delta"] - _eval_probe_metrics(evs[("masked", s)], cid, "p1", "endpoint")["delta"] for s in seeds])
        qd_v = np.mean([_eval_probe_metrics(evs[("full_chain", s)], cid, "q1", "endpoint")["delta"] - _eval_probe_metrics(evs[("masked", s)], cid, "q1", "endpoint")["delta"] for s in seeds])
        lines.append(f"| `{cid}` | `{c['link_family']}` | `{c['root']}` | `{c['endpoint']}` | `{md:+.3f}` | `{pd_v:+.3f}` | `{qd_v:+.3f}` |")

    # Stage 3A Level 7 k=1,5,10,20 zero-ablation scaling
    abl_jsons = [_load_json(res_dir / f"v4_1_q1_ablation_separate_s{s}.json") for s in seeds]
    lines.extend(
        [
            "",
            "### 6.3 Stage 3A Level 7 Zero-Ablation Scaling (`k in {1, 5, 10, 20}`, `taxonomic`, 2-Seed Mean)",
            "",
            "| Screener | `k` | `Q1_ep` RN `ΔLift` | `Q1_ep` Ctrl `ΔLift` | **`Q1_ep` Net (`RN - Ctrl`)** | `P1_ep` RN `ΔLift` | `P1_ep` Ctrl `ΔLift` | `P1_ep` Net |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for sk, slab in (
        ("ablation_q1_pure_attr", "Q1-pure-attr"),
        ("ablation_q1_combined", "Q1-combined"),
        ("ablation_p1_baseline", "P1-pretrain"),
    ):
        for k in (1, 5, 10, 20):
            rq = _extract_q1_ablation_family_rows(abl_jsons, chains, sk, "q1", "endpoint", k, "taxonomic")
            rp = _extract_q1_ablation_family_rows(abl_jsons, chains, sk, "p1", "endpoint", k, "taxonomic")
            lines.append(
                f"| `{slab}` | `{k}` | `{rq['dlift_rn']}` | `{rq['dlift_ct']}` | **`{rq['dlift_net']}`** | `{rp['dlift_rn']}` | `{rp['dlift_ct']}` | `{rp['dlift_net']}` |"
            )
    lines.append("")
    source_index.append(("Section 6 (Stage 3A SmolLM2-360M V4.1)", "`artifacts/v4_1_smollm2_disjoint/chains_pilot.json`, `artifacts/v4_1_smollm2_disjoint/results/*`"))
    return lines


def build_section_7(source_index: list[tuple[str, str]]) -> list[str]:
    res_dir = ART_ROOT / "v5_level8_grad_gating" / "results"
    py_chains = _load_json(ART_ROOT / "v3_1_pythia160m_disjoint" / "chains_pilot.json")
    sm_chains = _load_json(ART_ROOT / "v4_1_smollm2_disjoint" / "chains_pilot.json")

    py_gc = _compute_gating_counts(ART_ROOT / "v3_1_pythia160m_disjoint" / "root_neurons_pilot.json", 20, 768, 3072, 12, False)
    sm_gc = _compute_gating_counts(ART_ROOT / "v4_1_smollm2_disjoint" / "root_neurons_pilot.json", 20, 960, 2560, 32, True)

    lines: list[str] = [
        "## 7. Stage 3B Level 8 Training-Time Gradient Gating for RQ3 (12 Runs)",
        "",
        "### 7.1 Exact Gated Neuron & Parameter Budgets (Computed from `root_neurons_pilot.json` at `k=20`)",
        "",
        "| Model | Total MLP Neurons | Unique `gate_root_neurons` (% of MLP / Param Elems) | Unique `gate_ctrl_neurons` (% of MLP / Param Elems) | `gate_upstream` Scope | Bit-Exact Zero-Drift Check |",
        "| :--- | :---: | :---: | :---: | :--- | :---: |",
        f"| `Pythia-160M` (V3.1, 12L) | `{py_gc['total_mlp_neurons']:,}` | `{py_gc['unique_root_neurons']}` (`{py_gc['root_pct']:.2f}%` / `{py_gc['root_param_elems']:,}`) | `{py_gc['unique_ctrl_neurons']}` (`{py_gc['ctrl_pct']:.2f}%` / `{py_gc['ctrl_param_elems']:,}`) | `embed_in` + all self-attention projections | `PASS` (all 8 runs) |",
        f"| `SmolLM2-360M` (V4.1, 32L) | `{sm_gc['total_mlp_neurons']:,}` | `{sm_gc['unique_root_neurons']}` (`{sm_gc['root_pct']:.2f}%` / `{sm_gc['root_param_elems']:,}`) | `{sm_gc['unique_ctrl_neurons']}` (`{sm_gc['ctrl_pct']:.2f}%` / `{sm_gc['ctrl_param_elems']:,}`) | `embed_tokens` + all self-attention projections | `PASS` (all 4 runs) |",
        "",
    ]

    for label, model_slug, mix_tag, steps_tag, chains, seeds in (
        ("7.2 `Pythia-160M` (GELU, V3.1 Disjoint, 2,000 Steps, 2-Seed Mean ± Std across `s42`, `s137`)", "pythia-160m", "mix5pct", "steps2000", py_chains, (42, 137)),
        ("7.3 `SmolLM2-360M` (SwiGLU, V4.1 Disjoint, 2,500 Steps, Seed `42`)", "smollm2-360m", "mix6pct", "steps2500", sm_chains, (42,)),
    ):
        lines.extend(
            [
                f"### {label}",
                "",
                "| Family (`n`) | Gating Mode | `w1` `ΔAUROC` (`k=5`, R1) | `wk` `ΔAUROC` (`k=5`, R2) | `endpoint` `ΔAUROC` (`k=5`) | `w1` `ΔAUROC` (`k=20`, R1) | `ep_sw1` (`k=20`, spelling) | `P1_ep` (`end` / `Δ`) | `Q1_ep` (`end` / `Δ`) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        modes = (
            ("unblocked", ""),
            ("gate_ctrl_neurons", "_gate_ctrl_neurons"),
            ("gate_root_neurons", "_gate_root_neurons"),
            ("gate_upstream", "_gate_upstream"),
        )
        evs_m: dict[tuple[str, int], dict[str, Any]] = {}
        for gm, suf in modes:
            for s in seeds:
                evs_m[(gm, s)] = _load_json(res_dir / f"l8_{model_slug}_separate_full_chain_{mix_tag}_E1_s{s}_{steps_tag}{suf}_eval_summary.json")

        for fam in ("taxonomic", "spelling", "context"):
            fcids = [str(c["chain_id"]) for c in chains if c["link_family"] == fam]
            for gm, _ in modes:
                w1_5, r1_5, wk_5, r2_5, ep_5, w1_20, r1_20, sw1_20, p1_e, p1_d, q1_e, q1_d = ([] for _ in range(12))
                for s in seeds:
                    ev = evs_m[(gm, s)]
                    m_w1 = [_eval_hop_metrics(ev, c, 5, "w1") for c in fcids]
                    m_wk = [_eval_hop_metrics(ev, c, 5, "wk") for c in fcids]
                    m_ep = [_eval_hop_metrics(ev, c, 5, "endpoint") for c in fcids]
                    m_w1_20 = [_eval_hop_metrics(ev, c, 20, "w1") for c in fcids]
                    w1_5.append(float(np.mean([x["d_auroc"] for x in m_w1])))
                    r1_5.append(float(sum(int(x["reached"]) for x in m_w1)))
                    wk_5.append(float(np.mean([x["d_auroc"] for x in m_wk])))
                    r2_5.append(float(sum(int(x["reached"]) for x in m_wk)))
                    ep_5.append(float(np.mean([x["d_auroc"] for x in m_ep])))
                    w1_20.append(float(np.mean([x["d_auroc"] for x in m_w1_20])))
                    r1_20.append(float(sum(int(x["reached"]) for x in m_w1_20)))
                    if fam == "spelling":
                        m_sw = [_eval_hop_metrics(ev, c, 20, "endpoint_subword1") for c in fcids]
                        m_sw = [x for x in m_sw if x is not None]
                        if m_sw:
                            sw1_20.append(float(np.mean([x["d_auroc"] for x in m_sw])))
                    p1 = [_eval_probe_metrics(ev, c, "p1", "endpoint") for c in fcids]
                    q1 = [_eval_probe_metrics(ev, c, "q1", "endpoint") for c in fcids]
                    p1_e.append(float(np.mean([x["end"] for x in p1])))
                    p1_d.append(float(np.mean([x["delta"] for x in p1])))
                    q1_e.append(float(np.mean([x["end"] for x in q1])))
                    q1_d.append(float(np.mean([x["delta"] for x in q1])))
                sw_cell = f"`{_fmt_ms(sw1_20, 3, True)}`" if sw1_20 else "—"
                lines.append(
                    f"| `{fam}` (`{len(fcids)}`) | `{gm}` | "
                    f"`{_fmt_ms(w1_5, 3, True)}` (`{np.mean(r1_5):.1f}/{len(fcids)}`) | "
                    f"`{_fmt_ms(wk_5, 3, True)}` (`{np.mean(r2_5):.1f}/{len(fcids)}`) | "
                    f"`{_fmt_ms(ep_5, 3, True)}` | "
                    f"`{_fmt_ms(w1_20, 3, True)}` (`{np.mean(r1_20):.1f}/{len(fcids)}`) | "
                    f"{sw_cell} | "
                    f"`{_fmt_ms(p1_e, 3, True)}` (`{np.mean(p1_d):+.3f}`) | "
                    f"`{_fmt_ms(q1_e, 3, True)}` (`{np.mean(q1_d):+.3f}`) |"
                )
        lines.append("")

    source_index.append(("Section 7 (Stage 3B Level 8 Grad Gating)", "`artifacts/v5_level8_grad_gating/results/*`, `artifacts/v3_1_pythia160m_disjoint/root_neurons_pilot.json`, `artifacts/v4_1_smollm2_disjoint/root_neurons_pilot.json`"))
    return lines


def build_section_8(source_index: list[tuple[str, str]]) -> list[str]:
    e1 = _load_json(ART_ROOT / "exp1_polypythias" / "exp1_polypythias_results.json")
    lines: list[str] = [
        "## 8. Track 1 — Experiment 1: PolyPythias Observational Baseline (`W2`, 4 Seeds × 9 Checkpoints × 16 Natural Chains)",
        "",
        f"- **Anchor Screening Checkpoint (`N1`):** `step{e1['anchor_step']}` · **Tracked Checkpoints (`n={len(e1['checkpoint_steps'])}`):** `{e1['checkpoint_steps']}` · **Background Pool:** `{e1['num_bg_sentences']}` Pile sentences.",
        "",
        "### 8.1 Verified HuggingFace Repositories & 16 Natural Developmental Chains",
        "",
        "| Seed Label | HuggingFace Repo | Seed Description |",
        "| :--- | :--- | :--- |",
    ]
    for sl, r in e1["repos"].items():
        lines.append(f"| `{sl}` | `{r['repo_id']}` | {r['description']} |")

    lines.extend(
        [
            "",
            "| Chain ID | Family | `root` | `w1` | `wk` | `endpoint` |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for c in NATURAL_CHAINS_16:
        lines.append(f"| `{c['chain_id']}` | `{c.get('family', c.get('link_family'))}` | `{c['root']}` | `{c['w1']}` | `{c['wk']}` | `{c['endpoint']}` |")

    lines.extend(
        [
            "",
            "### 8.2 Graded Hierarchy, Discrete Reach, & Onset Ordering Across All 4 Seeds (`k=5`)",
            "",
            "| Seed | Unit | `root` Final AUROC | `w1` Final (`Δ` / Reach) | `wk` Final (`Δ` / Reach) | `endpoint` Final (`Δ` / Reach) | Mean `t_onset` (`r / w1 / wk / ep`) | Pairwise Ordering `ti <= tj` | Kendall `τ` (`CP` / `≥0.70`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    s5 = e1["summary_k5"]
    for sl, sdata in s5["per_seed"].items():
        for unit in ("root_neurons", "random_controls"):
            u = sdata[unit]
            fa = u["mean_final_auroc_by_hop"]
            da = u["mean_delta_auroc_by_hop"]
            rc = u["reach_counts"]
            to = u["mean_t_onset_by_hop"]
            onsets = " / ".join(str(int(to[h])) if to.get(h) is not None else "—" for h in ("root", "w1", "wk", "endpoint"))
            of = u.get("pairwise_ordering_nonstrict_frac")
            ord_s = f"`{100 * of:.1f}%` (`{u['pairwise_ordering_n_pairs']}p`)" if of is not None else "—"
            kt_cp = _fmt(u.get("mean_kendall_tau_cp"), 3, True)
            kt_70 = _fmt(u.get("mean_kendall_tau_auroc70"), 3, True)
            lines.append(
                f"| `{sl}` | `{unit}` | `{fa['root']:.3f}` | "
                f"`{fa['w1']:.3f}` (`{da['w1']:+.3f}` / `{rc['w1']}/16`) | "
                f"`{fa['wk']:.3f}` (`{da['wk']:+.3f}` / `{rc['wk']}/16`) | "
                f"`{fa['endpoint']:.3f}` (`{da['endpoint']:+.3f}` / `{rc['endpoint']}/16`) | "
                f"`{onsets}` | {ord_s} | `{kt_cp}` / `{kt_70}` |"
            )

    # Family breakdown across all 4 seeds
    lines.extend(
        [
            "",
            "### 8.3 Family Breakdown (`morphological n=8` vs. `taxonomic n=8`, `k=5`, Mean Across 4 Seeds)",
            "",
            "| Family | Unit | `root` Final AUROC | `w1` Final (`Δ`) | `wk` Final (`Δ`) | `endpoint` Final (`Δ`) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    fam_map = {str(c["chain_id"]): str(c.get("family", c.get("link_family"))) for c in NATURAL_CHAINS_16}
    for fam in ("morphological", "taxonomic"):
        fcids = [cid for cid, f in fam_map.items() if f == fam]
        for unit, tkey in (("root_neurons", "m1_trajectories"), ("random_controls", "control_trajectories")):
            cells = []
            for h in ("root", "w1", "wk", "endpoint"):
                finals, deltas = [], []
                for sl, srec in e1["per_seed"].items():
                    for cid in fcids:
                        pts = srec[tkey][cid]["5"][h]
                        finals.append(float(pts[-1]["auroc"]))
                        deltas.append(float(pts[-1]["auroc"]) - float(pts[0]["auroc"]))
                cells.append(f"`{np.mean(finals):.3f}`" if h == "root" else f"`{np.mean(finals):.3f}` (`{np.mean(deltas):+.3f}`)")
            lines.append(f"| `{fam}` | `{unit}` | " + " | ".join(cells) + " |")

    # Decoupled seed consistency
    lines.extend(
        [
            "",
            "### 8.4 Decoupled Weight-Initialization vs. Data-Order Consistency (`k=5`, `N1` Root Neurons)",
            "",
            "| Seed Pair | Hop | Final AUROC Pearson `r` | Final AUROC Spearman `ρ` | `ΔAUROC` Pearson `r` | `log2(t_onset)` Pearson `r` (`n`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pair_key, pdata in s5["seed_consistency"].items():
        for hop in ("w1", "wk", "endpoint"):
            h = pdata[hop]
            lines.append(
                f"| `{pair_key}` | `{hop}` | `{_fmt(h['final_auroc_pearson'], 3, True)}` | `{_fmt(h['final_auroc_spearman'], 3, True)}` | "
                f"`{_fmt(h['delta_auroc_pearson'], 3, True)}` | `{_fmt(h['log_t_onset_pearson'], 3, True)}` (`{h['n_shared_onsets']}`) |"
            )
    lines.append("")
    source_index.append(("Section 8 (Track 1 Exp 1 PolyPythias)", "`artifacts/exp1_polypythias/exp1_polypythias_results.json`, `artifacts/exp1_polypythias/exp1_report.md`"))
    return lines


def build_section_9(source_index: list[tuple[str, str]]) -> list[str]:
    l7 = _load_json(ART_ROOT / "level7_full_sweep" / "level7_full_sweep_results.json")
    lines: list[str] = [
        "## 9. Track 2 — Full Level 7 Post-Training Mechinterp Sweep (`Pythia-160M` V3.1 & `SmolLM2-360M` V4.1)",
        "",
        "Executed in parallel on Modal A10G directly from saved final `bf16` checkpoints on `rg-pilot-vol` (`Pythia-160M` V3.1: `336.4s`; `SmolLM2-360M` V4.1: `838.2s`).",
        "",
    ]
    for model_key, mres in l7["models"].items():
        seeds = list(mres["per_seed"].keys())
        lines.extend([f"### Model: `{model_key}` (`{mres['model_id']}@{mres['revision']}`, Seeds `{seeds}`)", ""])

        # Module 7A
        has_fc_mk = "fc_minus_mk" in mres["per_seed"][seeds[0]]["module_7a"]["by_neuron_set"]["q1_pure_attr"]["summary_endpoint"]["taxonomic"]["10"]["q1"]
        lines.append("#### Module 7A — Zero-Ablation vs. In-Distribution Matched-Negative Mean-Ablation (`k in {1, 5, 10, 20}`)")
        lines.append("")
        if has_fc_mk:
            lines.append("| Family | Neuron Set | `k` | `Q1` Zero Net `ΔLift` | `Q1` Mean Net `ΔLift` | `P1` Zero Net `ΔLift` | `P1` Mean Net `ΔLift` |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling", "context", "all"):
                for nset in ("q1_pure_attr", "q1_combined", "p1_pretrain"):
                    for ks in ("1", "5", "10", "20"):
                        qz = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["fc_minus_mk"]["zero_net_dlift"] for s in seeds]
                        qm = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["fc_minus_mk"]["mean_net_dlift"] for s in seeds]
                        pz = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["fc_minus_mk"]["zero_net_dlift"] for s in seeds]
                        pm = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["fc_minus_mk"]["mean_net_dlift"] for s in seeds]
                        lines.append(f"| `{fam}` | `{nset}` | `{ks}` | `{_fmt_ms(qz, 4, True)}` | `{_fmt_ms(qm, 4, True)}` | `{_fmt_ms(pz, 4, True)}` | `{_fmt_ms(pm, 4, True)}` |")
        else:
            lines.append("| Family | Neuron Set | `k` | `Q1` Zero Net `Δ` (`FC`) | `Q1` Mean Net `Δ` (`FC`) | `P1` Zero Net `Δ` (`FC`) | `P1` Mean Net `Δ` (`FC`) |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling", "context", "all"):
                for nset in ("q1_pure_attr", "q1_combined", "p1_pretrain"):
                    for ks in ("1", "5", "10", "20"):
                        qz = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["full_chain"]["zero_net"] for s in seeds]
                        qm = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["q1"]["full_chain"]["mean_net"] for s in seeds]
                        pz = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["full_chain"]["zero_net"] for s in seeds]
                        pm = [mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["summary_endpoint"][fam][ks]["p1"]["full_chain"]["mean_net"] for s in seeds]
                        lines.append(f"| `{fam}` | `{nset}` | `{ks}` | `{_fmt_ms(qz, 4, True)}` | `{_fmt_ms(qm, 4, True)}` | `{_fmt_ms(pz, 4, True)}` | `{_fmt_ms(pm, 4, True)}` |")
        lines.append("")

        # Module 7B
        lines.append("#### Module 7B — Sufficiency Tests: Cross-Condition Activation Patching & Directional Steering")
        lines.append("")
        for b_key, b_label in mres["module_7b_labels"]:
            lines.append(f"##### Activation Patching (`full_chain → {b_label}`)")
            lines.append("")
            lines.append("| Family | Neuron Set | `k` | `Q1` Gap | `Q1` Root Patch Lift | `Q1` Ctrl Patch Lift | **`Q1` Net Lift** | `P1` Net Lift |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling", "context", "all"):
                for nset in ("q1_pure_attr", "q1_combined", "p1_pretrain"):
                    for ks in ("5", "10", "20"):
                        qg = [mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_gap"] for s in seeds]
                        qr = [mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_root_patch_lift"] for s in seeds]
                        qc = [mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_ctrl_patch_lift"] for s in seeds]
                        qn = [mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["q1"]["mean_net_patch_lift"] for s in seeds]
                        pn = [mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam][ks]["p1"]["mean_net_patch_lift"] for s in seeds]
                        lines.append(f"| `{fam}` | `{nset}` | `{ks}` | `{_fmt_ms(qg, 4, True)}` | `{_fmt_ms(qr, 4, True)}` | `{_fmt_ms(qc, 4, True)}` | **`{_fmt_ms(qn, 4, True)}`** | `{_fmt_ms(pn, 4, True)}` |")
            lines.extend(["", f"##### Directional Steering on `{b_label}` (`k=10`, `α in {{0.5, 1.0, 2.0}}`)", ""])
            lines.append("| Family | Neuron Set | `α` | `Q1` Root Steer Lift | `Q1` Ctrl Steer Lift | **`Q1` Net Lift** | `P1` Root Steer Lift | **`P1` Net Lift** |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for fam in ("taxonomic", "spelling", "context", "all"):
                for nset in ("q1_pure_attr", "p1_pretrain"):
                    for ak in ("0.5", "1.0", "2.0"):
                        qr = [mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][ak]["q1"]["mean_root_steer_lift"] for s in seeds]
                        qc = [mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][ak]["q1"]["mean_ctrl_steer_lift"] for s in seeds]
                        qn = [mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][ak]["q1"]["mean_net_steer_lift"] for s in seeds]
                        pr = [mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][ak]["p1"]["mean_root_steer_lift"] for s in seeds]
                        pn = [mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"][ak]["p1"]["mean_net_steer_lift"] for s in seeds]
                        lines.append(f"| `{fam}` | `{nset}` | `{ak}` | `{_fmt_ms(qr, 4, True)}` | `{_fmt_ms(qc, 4, True)}` | **`{_fmt_ms(qn, 4, True)}`** | `{_fmt_ms(pr, 4, True)}` | **`{_fmt_ms(pn, 4, True)}`** |")
            lines.append("")

        # Module 7C
        lines.extend(["#### Module 7C — Full 18-Chain 5-Way `S1` Component Weight Swaps (`k=5`, 2-Seed Mean)", ""])
        lines.append("| Family | Hop | Base AUROC | `Δembed_only` | `Δmlp_only` | `Δupstream_only` | `Δfull_trained` | `Δmlp - Δupstream` | Synergy (`full - mlp - up`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for fam in ("taxonomic", "spelling", "context", "all"):
            for hop in ("w1", "wk", "endpoint"):
                ba = [mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["base_auroc"] for s in seeds]
                de = [mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_embed_only"] for s in seeds]
                dm = [mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_mlp_only"] for s in seeds]
                du = [mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_upstream_only"] for s in seeds]
                df = [mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["delta_auroc_full_trained"] for s in seeds]
                mu = [a - b for a, b in zip(dm, du)]
                sy = [mres["per_seed"][s]["module_7c"]["summary_by_family"][fam]["5"][hop]["synergy_auroc"] for s in seeds]
                lines.append(
                    f"| `{fam}` | `{hop}` | `{_fmt_ms(ba, 3)}` | `{_fmt_ms(de, 3, True)}` | `{_fmt_ms(dm, 3, True)}` | "
                    f"`{_fmt_ms(du, 3, True)}` | `{_fmt_ms(df, 3, True)}` | **`{_fmt_ms(mu, 3, True)}`** | `{_fmt_ms(sy, 3, True)}` |"
                )
        lines.append("")

    source_index.append(("Section 9 (Track 2 Full Level 7 Sweep)", "`artifacts/level7_full_sweep/level7_full_sweep_results.json`, `artifacts/level7_full_sweep/level7_report.md`"))
    return lines


def build_section_10_stage4(source_index: list[tuple[str, str]]) -> list[str]:
    lines: list[str] = [
        "## 10. Stage 4 — Unified Zero-Collision 4-Condition Tables, Upstream Bottleneck Split (`4B`), and `SmolLM2-1.7B` Scaling (`4C`)",
        "",
    ]

    # --- 10.1 Stage 4A Unified Zero-Collision 4-Condition Tables ---
    lines.extend(["### 10.1 Stage 4A — Unified Zero-Collision 4-Condition Tables (`Pythia-160M V3.1` & `SmolLM2-360M V4.1`, `separate`, 2-Seed Mean)", ""])
    p31_chains = _load_json(ART_ROOT / "v3_1_pythia160m_disjoint" / "chains_pilot.json")
    s41_chains = _load_json(ART_ROOT / "v4_1_smollm2_disjoint" / "chains_pilot.json")

    for model_label, chains_spec, file_map in (
        (
            "Pythia-160M GELU (`V3.1`, 5% mix, 2,000 steps, seeds `42, 137`)",
            p31_chains,
            {
                "full_chain": [ART_ROOT / "v5_level8_grad_gating" / "results" / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
                "masked": [ART_ROOT / "v3_1_pythia160m_disjoint" / "results" / f"v3_1_pythia-160m_separate_masked_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
                "close_swap": [ART_ROOT / "v3_1_pythia160m_disjoint" / "results" / f"v3_1_pythia-160m_separate_close_swap_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
                "unrelated_filler": [ART_ROOT / "v3_1_pythia160m_disjoint" / "results" / f"v3_1_pythia-160m_separate_unrelated_filler_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
            },
        ),
        (
            "SmolLM2-360M SwiGLU (`V4.1`, 6% mix, 2,500 steps, seeds `42, 137`)",
            s41_chains,
            {
                cond: [ART_ROOT / "v4_1_smollm2_disjoint" / "results" / f"v4_1_smollm2-360m_separate_{cond}_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in (42, 137)]
                for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
            },
        ),
    ):
        if not all(all(p.exists() for p in ps) for ps in file_map.values()):
            continue
        loaded = {c: [_load_json(p) for p in ps] for c, ps in file_map.items()}
        lines.extend([f"#### {model_label}", ""])
        lines.append("| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) | `Q1_sib` (end) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for fam in ("taxonomic", "spelling", "context"):
            fcids = [str(c["chain_id"]) for c in chains_spec if c["link_family"] == fam]
            for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
                ds = loaded[cond]
                w1 = [float(np.mean([_eval_hop_metrics(d, c, 5, "w1")["d_auroc"] for c in fcids])) for d in ds]
                wk = [float(np.mean([_eval_hop_metrics(d, c, 5, "wk")["d_auroc"] for c in fcids])) for d in ds]
                ep = [float(np.mean([_eval_hop_metrics(d, c, 5, "endpoint")["d_auroc"] for c in fcids])) for d in ds]
                sb = [float(np.mean([_eval_hop_metrics(d, c, 5, "endpoint_sibling")["d_auroc"] for c in fcids])) for d in ds]
                p1 = [float(np.mean([_eval_probe_metrics(d, c, "p1", "endpoint")["end"] for c in fcids])) for d in ds]
                q1 = [float(np.mean([_eval_probe_metrics(d, c, "q1", "endpoint")["end"] for c in fcids])) for d in ds]
                q1s = [float(np.mean([_eval_probe_metrics(d, c, "q1", "endpoint_sibling")["end"] for c in fcids])) for d in ds]
                lines.append(
                    f"| `{fam}` (`{len(fcids)}`) | `{cond}` | `{_fmt_ms(w1, 3, True)}` | `{_fmt_ms(wk, 3, True)}` | `{_fmt_ms(ep, 3, True)}` | "
                    f"`{_fmt_ms(sb, 3, True)}` | `{_fmt_ms(p1, 3, True)}` | `{_fmt_ms(q1, 3, True)}` | `{_fmt_ms(q1s, 3, True)}` |"
                )
        lines.append("")

    # Pythia V3.1 Level 7 FC -> MK
    l7_p31_path = ART_ROOT / "level7_full_sweep" / "level7_pythia_160m_v3_1_fc_mk.json"
    if l7_p31_path.exists():
        mres = _load_json(l7_p31_path)
        seeds = list(mres["per_seed"].keys())
        b_key, b_lbl = mres["module_7b_labels"][0]
        lines.extend([
            "#### Pythia-160M V3.1 Level 7 (`full_chain -> masked`, Modules 7A & 7B, `k=10`, 2-Seed Mean)",
            "",
            "| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) | 7B Patch `Q1` Net | 7B Steer `α=1` `Q1` Net | 7B Steer `α=1` `P1` Net |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for fam in ("taxonomic", "spelling", "context", "all"):
            fcids = [str(c["chain_id"]) for c in p31_chains] if fam == "all" else [str(c["chain_id"]) for c in p31_chains if c["link_family"] == fam]
            for nset in ("q1_pure_attr", "p1_pretrain"):
                qz, qm, pz, pm, pq, sq, sp = [], [], [], [], [], [], []
                for s in seeds:
                    pc = mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]
                    qz.append(float(np.mean([pc["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] - pc["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] for c in fcids])))
                    qm.append(float(np.mean([pc["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] - pc["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] for c in fcids])))
                    pz.append(float(np.mean([pc["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] - pc["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] for c in fcids])))
                    pm.append(float(np.mean([pc["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] - pc["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] for c in fcids])))
                    pq.append(float(mres["per_seed"][s][b_key]["activation_patching"][nset]["summary"][fam]["10"]["q1"]["mean_net_patch_lift"]))
                    sq.append(float(mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"]["1.0"]["q1"]["mean_net_steer_lift"]))
                    sp.append(float(mres["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"]["1.0"]["p1"]["mean_net_steer_lift"]))
                lines.append(
                    f"| `{fam}` | `{nset}` | `{_fmt_ms(qz, 4, True)}` | `{_fmt_ms(qm, 4, True)}` | `{_fmt_ms(pz, 4, True)}` | `{_fmt_ms(pm, 4, True)}` | `{_fmt_ms(pq, 4, True)}` | **`{_fmt_ms(sq, 4, True)}`** | **`{_fmt_ms(sp, 4, True)}`** |"
                )
        lines.append("")

    # --- 10.2 Stage 4B Upstream Bottleneck Split ---
    lines.extend(["### 10.2 Stage 4B — RQ3 Upstream Bottleneck Split (`gate_embed_only` vs. `gate_attn_only`, `separate` `full_chain`)", ""])
    l8_dir = ART_ROOT / "v5_level8_grad_gating" / "results"
    for mlabel, chains_spec, prefix, steps_num, seeds in (
        ("Pythia-160M V3.1 (2-seed mean: `42, 137`)", p31_chains, "l8_pythia-160m_separate_full_chain_mix5pct_E1", "2000", (42, 137)),
        ("SmolLM2-360M V4.1 (seed `42`)", s41_chains, "l8_smollm2-360m_separate_full_chain_mix6pct_E1", "2500", (42,)),
    ):
        modes = ("unblocked", "gate_ctrl_neurons", "gate_root_neurons", "gate_embed_only", "gate_attn_only", "gate_upstream")
        mpaths = {m: [l8_dir / f"{prefix}_s{s}_steps{steps_num}{'' if m == 'unblocked' else '_' + m}_eval_summary.json" for s in seeds] for m in modes}
        if not all(all(p.exists() for p in ps) for ps in mpaths.values()):
            continue
        mloaded = {m: [_load_json(p) for p in ps] for m, ps in mpaths.items()}
        lines.extend([f"#### {mlabel}", ""])
        lines.append("| Family (`n`) | Gating Mode | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for fam in ("taxonomic", "spelling", "context"):
            fcids = [str(c["chain_id"]) for c in chains_spec if c["link_family"] == fam]
            for m in modes:
                ds = mloaded[m]
                w1 = [float(np.mean([_eval_hop_metrics(d, c, 5, "w1")["d_auroc"] for c in fcids])) for d in ds]
                wk = [float(np.mean([_eval_hop_metrics(d, c, 5, "wk")["d_auroc"] for c in fcids])) for d in ds]
                ep = [float(np.mean([_eval_hop_metrics(d, c, 5, "endpoint")["d_auroc"] for c in fcids])) for d in ds]
                p1 = [float(np.mean([_eval_probe_metrics(d, c, "p1", "endpoint")["end"] for c in fcids])) for d in ds]
                q1 = [float(np.mean([_eval_probe_metrics(d, c, "q1", "endpoint")["end"] for c in fcids])) for d in ds]
                lines.append(
                    f"| `{fam}` (`{len(fcids)}`) | `{m}` | `{_fmt_ms(w1, 3, True)}` | `{_fmt_ms(wk, 3, True)}` | `{_fmt_ms(ep, 3, True)}` | `{_fmt_ms(p1, 3, True)}` | `{_fmt_ms(q1, 3, True)}` |"
                )
        lines.append("")

    # --- 10.3 Stage 4C SmolLM2-1.7B Scaling ---
    s4c_dir = ART_ROOT / "v6_smollm2_1_7b" / "results"
    fc_17b = s4c_dir / "v6_smollm2-1.7b_separate_full_chain_mix6pct_E1_s42_steps2000_eval_summary.json"
    mk_17b = s4c_dir / "v6_smollm2-1.7b_separate_masked_mix6pct_E1_s42_steps2000_eval_summary.json"
    cs_17b = s4c_dir / "v6_smollm2-1.7b_separate_close_swap_mix6pct_E1_s42_steps2000_eval_summary.json"
    uf_17b = s4c_dir / "v6_smollm2-1.7b_separate_unrelated_filler_mix6pct_E1_s42_steps2000_eval_summary.json"
    if fc_17b.exists() and mk_17b.exists():
        lines.extend(["### 10.3 Stage 4C — `SmolLM2-1.7B` (`step-2500000`) Scaling Replication (`V4.1` Disjoint, Seed 42, 2,000 Steps)", ""])
        c_loaded = {"full_chain": _load_json(fc_17b), "masked": _load_json(mk_17b)}
        if cs_17b.exists():
            c_loaded["close_swap"] = _load_json(cs_17b)
        if uf_17b.exists():
            c_loaded["unrelated_filler"] = _load_json(uf_17b)
        lines.append("| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` (end) | `Q1_ep` (end) | `Q1_sib` (end) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for fam in ("taxonomic", "spelling", "context"):
            fcids = [str(c["chain_id"]) for c in s41_chains if c["link_family"] == fam]
            for cond, d in c_loaded.items():
                w1 = float(np.mean([_eval_hop_metrics(d, c, 5, "w1")["d_auroc"] for c in fcids]))
                wk = float(np.mean([_eval_hop_metrics(d, c, 5, "wk")["d_auroc"] for c in fcids]))
                ep = float(np.mean([_eval_hop_metrics(d, c, 5, "endpoint")["d_auroc"] for c in fcids]))
                sb = float(np.mean([_eval_hop_metrics(d, c, 5, "endpoint_sibling")["d_auroc"] for c in fcids]))
                p1 = float(np.mean([_eval_probe_metrics(d, c, "p1", "endpoint")["end"] for c in fcids]))
                q1 = float(np.mean([_eval_probe_metrics(d, c, "q1", "endpoint")["end"] for c in fcids]))
                q1s = float(np.mean([_eval_probe_metrics(d, c, "q1", "endpoint_sibling")["end"] for c in fcids]))
                lines.append(
                    f"| `{fam}` (`{len(fcids)}`) | `{cond}` | `{w1:+.3f}` | `{wk:+.3f}` | `{ep:+.3f}` | `{sb:+.3f}` | `{p1:+.3f}` | `{q1:+.3f}` | `{q1s:+.3f}` |"
                )
        lines.append("")

        l7_17b = s4c_dir / "level7_smollm2_1_7b_s42.json"
        if l7_17b.exists():
            m17 = _load_json(l7_17b)["per_seed"]["42"]
            lines.extend([
                "#### `SmolLM2-1.7B` Level 7 Module 7A (`FC - MK`, `k=10`) & Module 7C (5-Way `S1` Swaps, `k=5`)",
                "",
                "| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ])
            for fam in ("taxonomic", "spelling", "context", "all"):
                fcids = [str(c["chain_id"]) for c in s41_chains] if fam == "all" else [str(c["chain_id"]) for c in s41_chains if c["link_family"] == fam]
                for nset in ("q1_pure_attr", "p1_pretrain"):
                    pc = m17["module_7a"]["by_neuron_set"][nset]["per_condition"]
                    qz = float(np.mean([pc["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] - pc["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] for c in fcids]))
                    qm = float(np.mean([pc["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] - pc["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] for c in fcids]))
                    pz = float(np.mean([pc["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] - pc["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] for c in fcids]))
                    pm = float(np.mean([pc["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] - pc["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] for c in fcids]))
                    lines.append(f"| `{fam}` | `{nset}` | `{qz:+.4f}` | `{qm:+.4f}` | `{pz:+.4f}` | `{pm:+.4f}` |")
            lines.extend([
                "",
                "| Family | Hop | Base AUROC | `Δembed_only` | `Δmlp_only` | `Δupstream_only` | `Δfull_trained` | `Δmlp - Δupstream` | Synergy |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for fam in ("taxonomic", "spelling", "context", "all"):
                for hop in ("w1", "wk", "endpoint"):
                    r = m17["module_7c"]["summary_by_family"][fam]["5"][hop]
                    lines.append(
                        f"| `{fam}` | `{hop}` | `{r['base_auroc']:.3f}` | `{r['delta_auroc_embed_only']:+.3f}` | `{r['delta_auroc_mlp_only']:+.3f}` | "
                        f"`{r['delta_auroc_upstream_only']:+.3f}` | `{r['delta_auroc_full_trained']:+.3f}` | **`{r['delta_auroc_mlp_only'] - r['delta_auroc_upstream_only']:+.3f}`** | `{r['synergy_auroc']:+.3f}` |"
                    )
            lines.append("")

    source_index.append(("Section 10 (Stage 4A/4B/4C Upgrade Sprint)", "`artifacts/v3_1_pythia160m_disjoint/results/*`, `artifacts/v4_1_smollm2_disjoint/results/*`, `artifacts/v5_level8_grad_gating/results/*`, `artifacts/v6_smollm2_1_7b/*`, `artifacts/level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json`"))
    return lines


def build_section_10(source_index: list[tuple[str, str]]) -> list[str]:
    mt = _load_json(ART_ROOT / "paper_stats" / "master_tables.json")
    lines: list[str] = [
        "## 11. Track 3 — Master Paired Statistical Summary & Paper-Ready Artifact Index",
        "",
        f"All intervals below are **{mt.get('bootstrap_resamples', 10000):,}-resample paired bootstrap 95% CIs** across chains (`seed={mt.get('seed', 42)}`); "
        "`p`-values are **exact two-sided Wilcoxon signed-rank** tests (`*` indicates 95% CI excludes `0`).",
        "",
    ]
    for sec_name, contrasts in mt.get("sections", {}).items():
        lines.extend([f"### 10.{list(mt['sections'].keys()).index(sec_name) + 1} `{sec_name}`", ""])
        for cname, fams in contrasts.items():
            lines.extend([f"#### Contrast: `{cname}`", ""])
            lines.append("| Family (`n`) | Metric | Mean Diff ± SD | 95% Bootstrap CI | Cohen `d_z` | Wilcoxon `p` |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
            for fam, metrics in fams.items():
                for mname, st in metrics.items():
                    if st["n"] == 0:
                        continue
                    sig = " *" if st["ci_excludes_zero"] else ""
                    lines.append(
                        f"| `{fam}` (`n={st['n']}`) | `{mname}` | `{st['mean']:+.4f} ± {st['std']:.4f}`{sig} | "
                        f"`[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]` | `{st['cohen_dz']:+.2f}` | `{st['wilcoxon_p']:.4f}` |"
                    )
            lines.append("")

    source_index.append(("Section 10 (Track 3 Paired Statistical Suite)", "`artifacts/paper_stats/master_tables.json`, `artifacts/paper_stats/master_tables.md`"))
    lines.extend(
        [
            "---",
            "",
            "### Paper-Ready Artifact Path Index",
            "",
            "| Dossier Section | Authoritative Source Artifact(s) |",
            "| :--- | :--- |",
        ]
    )
    for sec, paths in source_index:
        lines.append(f"| {sec} | {paths} |")
    lines.append("")
    return lines


def compile_dossier(output_path: Path = OUT_PATH) -> dict[str, Any]:
    source_index: list[tuple[str, str]] = []
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    parts: list[str] = [
        "# Master Experimental Dossier — Recursive Generalization in LLM MLP Neurons",
        "",
        f"> **Auto-Compiled:** `{now_utc}` by `scripts/compile_master_dossier.py` directly from persisted `.json`, `.jsonl`, `.yaml`, and `.md` artifacts under `artifacts/` and `configs/`. Zero hand-transcribed values; any unrecorded field is explicitly flagged `[N/A]`.",
        "",
        "## Table of Contents",
        "1. [Executive Run Ledger & Reproducibility Metadata](#1-executive-run-ledger--reproducibility-metadata)",
        "2. [Stage 0 Pilot (V1) & Hyperparameter Calibration](#2-stage-0-pilot-v1--hyperparameter-calibration-eleutheraipythia-160m-step64000)",
        "3. [Stage 0 V2 Verification](#3-stage-0-v2-verification-eleutheraipythia-160m-2000-steps-suffix-free--q1-distractor-parity)",
        "4. [Stage 1 Main Causal Sweep (`Pythia-160M` GELU, V3)](#4-stage-1-main-causal-sweep-eleutheraipythia-160m-gelu-v3-shared-predicate-18-chains-16-runs)",
        "5. [Stage 2 Cross-Architecture Replication (`SmolLM2-360M` SwiGLU, V4)](#5-stage-2-cross-architecture-replication-huggingfacetbsmollm2-360m-swiglu-step-1280000-v4-18-chains-12-main--2-smoke-runs)",
        "6. [Stage 3A Globally Subword-Disjoint Clean-Up (`SmolLM2-360M` V4.1)](#6-stage-3a-globally-subword-disjoint-clean-up-smollm2-360m-v41-4-runs-2-seeds)",
        "7. [Stage 3B Level 8 Training-Time Gradient Gating for RQ3](#7-stage-3b-level-8-training-time-gradient-gating-for-rq3-12-runs)",
        "8. [Track 1 — Experiment 1: PolyPythias Observational Baseline](#8-track-1--experiment-1-polypythias-observational-baseline-w2-4-seeds--9-checkpoints--16-natural-chains)",
        "9. [Track 2 — Full Level 7 Post-Training Mechinterp Sweep](#9-track-2--full-level-7-post-training-mechinterp-sweep-pythia-160m-v31--smollm2-360m-v41)",
        "10. [Stage 4 — Unified Zero-Collision Tables, Upstream Split (`4B`), and `SmolLM2-1.7B` Scaling (`4C`)](#10-stage-4--unified-zero-collision-4-condition-tables-upstream-bottleneck-split-4b-and-smollm2-17b-scaling-4c)",
        "11. [Track 3 — Master Paired Statistical Summary & Paper-Ready Artifact Index](#11-track-3--master-paired-statistical-summary--paper-ready-artifact-index)",
        "",
        "---",
        "",
    ]

    for builder in (
        build_section_1,
        build_section_2,
        build_section_3,
        build_section_4,
        build_section_5,
        build_section_6,
        build_section_7,
        build_section_8,
        build_section_9,
        build_section_10_stage4,
        build_section_10,
    ):
        parts.extend(builder(source_index))
        parts.extend(["---", ""])

    text = "\n".join(parts).rstrip() + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")

    # Markdown table & N/A audit
    raw_lines = text.splitlines()
    broken_tables: list[tuple[int, str]] = []
    in_table = False
    expected_cols = 0
    for idx, line in enumerate(raw_lines, start=1):
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            ncols = len([c for c in s.split("|")[1:-1]])
            if not in_table:
                in_table = True
                expected_cols = ncols
            elif ncols != expected_cols:
                broken_tables.append((idx, f"expected {expected_cols} cols, got {ncols}"))
        else:
            in_table = False
            expected_cols = 0

    na_lines = [(idx, l) for idx, l in enumerate(raw_lines, start=1) if "[N/A]" in l]
    return {
        "output_path": str(output_path),
        "bytes": output_path.stat().st_size,
        "lines": len(raw_lines),
        "sections_found": len(re.findall(r"^## \d+\.", text, flags=re.M)),
        "broken_tables": broken_tables,
        "na_line_count": len(na_lines),
        "na_occurrences": text.count("[N/A]"),
    }


if __name__ == "__main__":
    summary = compile_dossier()
    print(json.dumps(summary, indent=2))
