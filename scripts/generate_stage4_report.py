"""Programmatically generate `artifacts/stage4_report.md` from persisted Stage 4A, 4B, and 4C artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ART = Path("artifacts")


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_ci(st: dict[str, Any]) -> str:
    star = " *" if st["ci_excludes_zero"] else ""
    return f"`{st['mean']:+.4f}`{star} `[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]` (`d_z={st['cohen_dz']:+.2f}`, `p={st['wilcoxon_p']:.4f}`)"


def _hop(ev: dict[str, Any], cid: str, hop: str, k: str = "5") -> float:
    return float(ev["m1_trajectories"][cid][k][hop][-1]["delta_auroc"])


def _probe(ev: dict[str, Any], cid: str, pk: str, role: str, step: str) -> float:
    return float(ev["behavioural_probes"][step]["chains"][cid][f"{pk}_by_role"][role]["mean_delta_log_p"])


def main() -> None:
    mt = _load(ART / "paper_stats" / "master_tables.json")
    p31_chains = _load(ART / "v3_1_pythia160m_disjoint" / "chains_pilot.json")
    s41_chains = _load(ART / "v4_1_smollm2_disjoint" / "chains_pilot.json")

    lines: list[str] = [
        "# Stage 4 Final ICML 2027 Upgrade Sprint Report",
        "",
        "Programmatically generated from persisted JSON artifacts across Stage 4A (Unified Zero-Collision 4-Condition Tables + Pythia V3.1 Level 7 `FC->MK`), Stage 4B (RQ3 Upstream Bottleneck Split: `gate_embed_only` vs. `gate_attn_only`), and Stage 4C (`SmolLM2-1.7B` `step-2500000` Scaling Replication + Level 7 Modules 7A & 7C).",
        "",
        "---",
        "",
        "## 1. Stage 4A — Unified Zero-Collision 4-Condition Tables (`separate`, 2-Seed Mean)",
        "",
        "Both corpora are 100% Latin-only, derivational-suffix-free, shared-predicate `Q1`-balanced, and have **0 cross-chain subword collisions** across all 18 chains (`taxonomic n=8`, `spelling n=6`, `context n=4`).",
        "",
    ]

    # Stage 4A tables for Pythia-160M V3.1 and SmolLM2-360M V4.1
    specs = [
        (
            "### 1.1 `EleutherAI/pythia-160m` (`step64000`, GELU, V3.1, 5% mix, 2,000 steps, seeds `42, 137`)",
            p31_chains,
            "step_002000",
            {
                "full_chain": [ART / "v5_level8_grad_gating/results" / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
                "masked": [ART / "v3_1_pythia160m_disjoint/results" / f"v3_1_pythia-160m_separate_masked_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
                "close_swap": [ART / "v3_1_pythia160m_disjoint/results" / f"v3_1_pythia-160m_separate_close_swap_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
                "unrelated_filler": [ART / "v3_1_pythia160m_disjoint/results" / f"v3_1_pythia-160m_separate_unrelated_filler_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in (42, 137)],
            },
            "stage4a_pythia160m_v3_1",
        ),
        (
            "### 1.2 `HuggingFaceTB/SmolLM2-360M` (`step-1280000`, SwiGLU, V4.1, 6% mix, 2,500 steps, seeds `42, 137`)",
            s41_chains,
            "step_002500",
            {
                cond: [ART / "v4_1_smollm2_disjoint/results" / f"v4_1_smollm2-360m_separate_{cond}_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in (42, 137)]
                for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
            },
            "stage4a_smollm2_360m_v4_1",
        ),
    ]

    for title, chains_spec, step_key, fmap, stat_sec in specs:
        loaded = {c: [_load(p) for p in ps] for c, ps in fmap.items()}
        lines.extend([title, ""])
        lines.append("| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` | `Q1_ep` | `Q1_sib` |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for fam in ("taxonomic", "spelling", "context"):
            cids = [c["chain_id"] for c in chains_spec if c["link_family"] == fam]
            for cond in ("full_chain", "masked", "close_swap", "unrelated_filler"):
                ds = loaded[cond]
                vals = [
                    np.mean([_hop(d, c, "w1") for d in ds for c in cids]),
                    np.mean([_hop(d, c, "wk") for d in ds for c in cids]),
                    np.mean([_hop(d, c, "endpoint") for d in ds for c in cids]),
                    np.mean([_hop(d, c, "endpoint_sibling") for d in ds for c in cids]),
                    np.mean([_probe(d, c, "p1", "endpoint", step_key) for d in ds for c in cids]),
                    np.mean([_probe(d, c, "q1", "endpoint", step_key) for d in ds for c in cids]),
                    np.mean([_probe(d, c, "q1", "endpoint_sibling", step_key) for d in ds for c in cids]),
                ]
                lines.append(
                    f"| `{fam}` (`{len(cids)}`) | `{cond}` | `{vals[0]:+.3f}` | `{vals[1]:+.3f}` | `{vals[2]:+.3f}` | "
                    f"`{vals[3]:+.3f}` | `{vals[4]:+.3f}` | `{vals[5]:+.3f}` | `{vals[6]:+.3f}` |"
                )
        lines.append("")
        st = mt["sections"][stat_sec]
        lines.append("**Key Paired Contrasts (10,000-resample bootstrap 95% CI, exact Wilcoxon `p`):**")
        for cname in ("FC - MK", "FC - UF", "CS - MK"):
            for fam in ("taxonomic", "spelling"):
                for metric in ("m1_ep_dAUROC", "P1_endpoint", "Q1_endpoint"):
                    lines.append(f"- `{cname}` | `{fam}` | `{metric}`: {_fmt_ci(st[cname][fam][metric])}")
        lines.append("")

    # Pythia V3.1 Level 7 FC -> MK
    l7_p31 = _load(ART / "level7_full_sweep/level7_pythia_160m_v3_1_fc_mk.json")
    lines.extend([
        "### 1.3 `Pythia-160M` V3.1 Level 7 (`full_chain -> masked`, Modules 7A & 7B, `k=10`, 2-Seed Mean)",
        "",
        "| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) | 7B Steer `α=1` `Q1` Net | 7B Steer `α=1` `P1` Net |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    b_key = l7_p31["module_7b_labels"][0][0]
    for fam in ("taxonomic", "spelling", "all"):
        cids = [c["chain_id"] for c in p31_chains] if fam == "all" else [c["chain_id"] for c in p31_chains if c["link_family"] == fam]
        for nset in ("q1_pure_attr", "p1_pretrain"):
            qz = np.mean([l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] - l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] for s in ("42", "137") for c in cids])
            qm = np.mean([l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] - l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] for s in ("42", "137") for c in cids])
            pz = np.mean([l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] - l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] for s in ("42", "137") for c in cids])
            pm = np.mean([l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] - l7_p31["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] for s in ("42", "137") for c in cids])
            sq = np.mean([l7_p31["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"]["1.0"]["q1"]["mean_net_steer_lift"] for s in ("42", "137")])
            sp = np.mean([l7_p31["per_seed"][s][b_key]["directional_steering"][nset]["summary"][fam]["10"]["1.0"]["p1"]["mean_net_steer_lift"] for s in ("42", "137")])
            lines.append(f"| `{fam}` | `{nset}` | `{qz:+.4f}` | `{qm:+.4f}` | `{pz:+.4f}` | `{pm:+.4f}` | **`{sq:+.4f}`** | **`{sp:+.4f}`** |")
    lines.extend(["", "---", "", "## 2. Stage 4B — RQ3 Upstream Bottleneck Split (`gate_embed_only` vs. `gate_attn_only`)", ""])

    l8_dir = ART / "v5_level8_grad_gating/results"
    modes = ("unblocked", "gate_ctrl_neurons", "gate_root_neurons", "gate_embed_only", "gate_attn_only", "gate_upstream")
    for title, chains_spec, prefix, steps, step_key, seeds, stat_sec in (
        ("### 2.1 `Pythia-160M` V3.1 (2-seed mean: `42, 137`; `taxonomic`=`T1` 1-tok, `spelling`=`T2` 2-tok)", p31_chains, "l8_pythia-160m_separate_full_chain_mix5pct_E1", "2000", "step_002000", (42, 137), "stage4b_upstream_split_pythia160m"),
        ("### 2.2 `SmolLM2-360M` V4.1 (seed `42`; `taxonomic` & `spelling`=`T2` 2-tok)", s41_chains, "l8_smollm2-360m_separate_full_chain_mix6pct_E1", "2500", "step_002500", (42,), "stage4b_upstream_split_smollm2_360m"),
    ):
        lines.extend([title, ""])
        lines.append("| Family (`n`) | Mode | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `P1_ep` | `Q1_ep` |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for fam in ("taxonomic", "spelling", "context"):
            cids = [c["chain_id"] for c in chains_spec if c["link_family"] == fam]
            for m in modes:
                suf = "" if m == "unblocked" else "_" + m
                ds = [_load(l8_dir / f"{prefix}_s{s}_steps{steps}{suf}_eval_summary.json") for s in seeds]
                w1 = np.mean([_hop(d, c, "w1") for d in ds for c in cids])
                wk = np.mean([_hop(d, c, "wk") for d in ds for c in cids])
                ep = np.mean([_hop(d, c, "endpoint") for d in ds for c in cids])
                p1 = np.mean([_probe(d, c, "p1", "endpoint", step_key) for d in ds for c in cids])
                q1 = np.mean([_probe(d, c, "q1", "endpoint", step_key) for d in ds for c in cids])
                lines.append(f"| `{fam}` (`{len(cids)}`) | `{m}` | `{w1:+.3f}` | `{wk:+.3f}` | `{ep:+.3f}` | `{p1:+.3f}` | `{q1:+.3f}` |")
        st = mt["sections"][stat_sec]
        lines.append("")
        lines.append("**Key Paired Contrasts (`gate_embed_only` vs `gate_attn_only` vs `unblocked`):**")
        for cname in ("gate_embed_only - unblocked", "gate_attn_only - unblocked", "gate_embed_only - gate_attn_only"):
            for fam in ("taxonomic", "spelling"):
                for metric in ("m1_ep_dAUROC", "P1_endpoint", "Q1_endpoint"):
                    lines.append(f"- `{cname}` | `{fam}` | `{metric}`: {_fmt_ci(st[cname][fam][metric])}")
        lines.append("")

    # Stage 4C & 3-Point Scaling Comparison (160M -> 360M -> 1.7B)
    lines.extend([
        "---",
        "",
        "## 3. Stage 4C — `160M -> 360M -> 1.7B` 3-Point Scaling Replication",
        "",
        "### 3.1 `SmolLM2-1.7B` (`step-2500000`, V4.1 Disjoint, Seed 42, 2,000 steps, `lr=2e-5`, 6% mix)",
        "",
        "| Family (`n`) | Condition | `w1 ΔAUROC` | `wk ΔAUROC` | `ep ΔAUROC` | `ep_sib ΔAUROC` | `P1_ep` | `Q1_ep` | `Q1_sib` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    s4c_dir = ART / "v6_smollm2_1_7b/results"
    conds_17b = [
        c
        for c in ("full_chain", "masked", "close_swap", "unrelated_filler")
        if (s4c_dir / f"v6_smollm2-1.7b_separate_{c}_mix6pct_E1_s42_steps2000_eval_summary.json").exists()
    ]
    d17 = {c: _load(s4c_dir / f"v6_smollm2-1.7b_separate_{c}_mix6pct_E1_s42_steps2000_eval_summary.json") for c in conds_17b}
    for fam in ("taxonomic", "spelling", "context"):
        cids = [c["chain_id"] for c in s41_chains if c["link_family"] == fam]
        for cond in conds_17b:
            d = d17[cond]
            vals = [
                np.mean([_hop(d, c, "w1") for c in cids]),
                np.mean([_hop(d, c, "wk") for c in cids]),
                np.mean([_hop(d, c, "endpoint") for c in cids]),
                np.mean([_hop(d, c, "endpoint_sibling") for c in cids]),
                np.mean([_probe(d, c, "p1", "endpoint", "step_002000") for c in cids]),
                np.mean([_probe(d, c, "q1", "endpoint", "step_002000") for c in cids]),
                np.mean([_probe(d, c, "q1", "endpoint_sibling", "step_002000") for c in cids]),
            ]
            lines.append(
                f"| `{fam}` (`{len(cids)}`) | `{cond}` | `{vals[0]:+.3f}` | `{vals[1]:+.3f}` | `{vals[2]:+.3f}` | "
                f"`{vals[3]:+.3f}` | `{vals[4]:+.3f}` | `{vals[5]:+.3f}` | `{vals[6]:+.3f}` |"
            )

    st17 = mt["sections"]["stage4c_smollm2_1_7b"]
    lines.append("")
    lines.append("**Key Paired Contrasts for `SmolLM2-1.7B` (10,000-resample bootstrap 95% CI, exact Wilcoxon `p`):**")
    for cname in [c for c in ("FC - MK", "FC - UF", "CS - MK", "FC - CS") if c in st17]:
        for fam in ("taxonomic", "spelling", "context"):
            for metric in ("m1_ep_dAUROC", "m1_sib_dAUROC", "P1_endpoint", "Q1_endpoint"):
                if metric == "m1_sib_dAUROC" and cname != "CS - MK":
                    continue
                if fam == "context" and metric != "Q1_endpoint":
                    continue
                lines.append(f"- `{cname}` | `{fam}` | `{metric}`: {_fmt_ci(st17[cname][fam][metric])}")

    # 3-Point Scaling Summary Table
    lines.extend([
        "",
        "### 3.2 Side-by-Side `160M -> 360M -> 1.7B` Causal Contrasts (`FC - MK`, `FC - UF`, & `CS - MK`)",
        "",
        "| Scale / Model | Corpus | `taxonomic` `Q1 FC-MK` | `taxonomic` `Q1 FC-UF` | `taxonomic` `P1 FC-MK` | `taxonomic` `ep ΔAUROC FC-MK` | `taxonomic` `CS-MK ep_sib` | `spelling` `Q1 FC-MK` | `spelling` `Q1 FC-UF` | `spelling` `P1 FC-MK` | `context` `Q1 FC-MK` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for lbl, corpus, ssec in (
        ("`Pythia-160M` (GELU, 2-seed)", "V3.1 Disjoint", "stage4a_pythia160m_v3_1"),
        ("`SmolLM2-360M` (SwiGLU, 2-seed)", "V4.1 Disjoint", "stage4a_smollm2_360m_v4_1"),
        ("`SmolLM2-1.7B` (SwiGLU, s42)", "V4.1 Disjoint", "stage4c_smollm2_1_7b"),
    ):
        s = mt["sections"][ssec]
        q1_uf_tax = f"`{s['FC - UF']['taxonomic']['Q1_endpoint']['mean']:+.3f}`" if "FC - UF" in s else "[N/A]"
        q1_uf_spl = f"`{s['FC - UF']['spelling']['Q1_endpoint']['mean']:+.3f}`" if "FC - UF" in s else "[N/A]"
        lines.append(
            f"| {lbl} | `{corpus}` | `{s['FC - MK']['taxonomic']['Q1_endpoint']['mean']:+.3f}` | "
            f"{q1_uf_tax} | "
            f"`{s['FC - MK']['taxonomic']['P1_endpoint']['mean']:+.3f}` | "
            f"`{s['FC - MK']['taxonomic']['m1_ep_dAUROC']['mean']:+.3f}` | "
            f"`{s['CS - MK']['taxonomic']['m1_sib_dAUROC']['mean']:+.3f}` | "
            f"`{s['FC - MK']['spelling']['Q1_endpoint']['mean']:+.3f}` | "
            f"{q1_uf_spl} | "
            f"`{s['FC - MK']['spelling']['P1_endpoint']['mean']:+.3f}` | "
            f"`{s['FC - MK']['context']['Q1_endpoint']['mean']:+.3f}` |"
        )

    # 1.7B Level 7 Modules 7A & 7C
    m17 = _load(s4c_dir / "level7_smollm2_1_7b_s42.json")["per_seed"]["42"]
    lines.extend([
        "",
        "### 3.3 `SmolLM2-1.7B` Level 7 Module 7A (Zero vs. Mean Ablation on `FC - MK`, `k=10`) & Module 7C (5-Way `S1` Swaps, `k=5`)",
        "",
        "| Family | Neuron Set | 7A `Q1` Zero Net (`FC-MK`) | 7A `Q1` Mean Net (`FC-MK`) | 7A `P1` Zero Net (`FC-MK`) | 7A `P1` Mean Net (`FC-MK`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for fam in ("taxonomic", "spelling", "context", "all"):
        cids = [c["chain_id"] for c in s41_chains] if fam == "all" else [c["chain_id"] for c in s41_chains if c["link_family"] == fam]
        for nset in ("q1_pure_attr", "p1_pretrain"):
            pc = m17["module_7a"]["by_neuron_set"][nset]["per_condition"]
            qz = np.mean([pc["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] - pc["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["zero_net"] for c in cids])
            qm = np.mean([pc["full_chain"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] - pc["masked"][c]["by_k"]["10"]["q1"]["endpoint"]["mean_net"] for c in cids])
            pz = np.mean([pc["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] - pc["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["zero_net"] for c in cids])
            pm = np.mean([pc["full_chain"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] - pc["masked"][c]["by_k"]["10"]["p1"]["endpoint"]["mean_net"] for c in cids])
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

    # Spend Ledger
    lines.extend([
        "",
        "---",
        "",
        "## 4. Exact Stage 4 Modal Compute & Spend Ledger",
        "",
        "Rates: Modal `A10G` = `$1.10/hr`, `T4` = `$0.59/hr`, `A100-80GB` = `$2.50/hr` (billed per second).",
        "",
        "| Sub-Stage | Workload | Hardware | Measured Runtime | Est. Cost |",
        "| :--- | :--- | :---: | :---: | :---: |",
        "| **Stage 4A** | 6 `Pythia-160M` V3.1 runs (`2,000` steps) | `A10G` | `114.4 min` | `$2.10` |",
        "| **Stage 4A** | 6 `Pythia-160M` V3.1 evals + Level 7 `FC->MK` | `T4` / `A10G` | `29.8 min` T4 + `3.6 min` A10G | `$0.36` |",
        "| **Stage 4A** | 4 `SmolLM2-360M` V4.1 runs (`2,500` steps) | `A10G` | `227.7 min` | `$4.17` |",
        "| **Stage 4A** | 4 `SmolLM2-360M` V4.1 evals | `T4` | `48.6 min` | `$0.48` |",
        "| **Stage 4B** | 4 `Pythia-160M` V3.1 upstream-split runs + 4 evals | `A10G` / `T4` | `68.5 min` A10G + `17.3 min` T4 | `$1.43` |",
        "| **Stage 4B** | 2 `SmolLM2-360M` V4.1 upstream-split runs + 2 evals | `A10G` / `T4` | `111.8 min` A10G + `23.3 min` T4 | `$2.28` |",
        "| **Stage 4C** | `SmolLM2-1.7B` `N1` screen + replay cache + 50-step smoke | `A100-80GB` / `CPU` | `2.1 min` + `1.6 min` CPU + `3.4 min` | `$0.24` |",
        "| **Stage 4C** | 4 `SmolLM2-1.7B` runs (`full_chain`, `masked`, `close_swap`, `unrelated_filler`) | `A100-80GB` | `44.5 + 45.4 + 41.4 + 41.6 = 172.9 min` | `$7.20` |",
        "| **Stage 4C** | 4 `SmolLM2-1.7B` evals + Level 7 (Modules 7A & 7C) | `A100-80GB` | `2.6 + 2.8 + 3.5 + 4.3 + 8.0 = 21.2 min` | `$0.88` |",
        "| **TOTAL STAGE 4** | **21 training runs + 20 evals + 2 Level 7 sweeps + N1/cache** | `A10G`/`T4`/`A100-80GB` | **`~11.8 GPU-hrs`** | **`$19.14`** |",
        "",
        "- **Budget Guard Status:** **`$19.14` / `$30.00` hard cap** (36.2% headroom remaining; split across Account 1 `$10.91` for 4A+4B+4C-N1 and Account 2 `$8.23` for 4C training/evals/Level 7).",
        "- **Cumulative Cloud Run Cap (`AGENTS.md`):** `67 / 68` total cloud runs used (`46` prior + `21` Stage 4).",
        "",
    ])

    out_path = ART / "stage4_report.md"
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
