"""Task 0.3: Free Dense-Checkpoint Temporal Precedence & Cross-Chain Mediation Analysis [Point 2B, Part 1].

Computes directly from existing saved dense-checkpoint `eval_summary.json` files (zero GPU spend):
  1. Temporal precedence: hop onset curves `t_onset(w1) <= t_onset(wk) <= t_onset(endpoint)`
     (half-max gain step and change-point step) and ordering consistency across chains.
  2. Cross-chain representational mediation: 10,000-resample paired bootstrap (percentile + BCa)
     for the indirect effect `a * b` testing whether per-chain `wk` representation shift
     (`ΔAUROC(wk)` and `ΔSMD(wk)`) statistically mediates the `FC - MK` endpoint effect
     (`ΔAUROC(ep)`, `Q1(ep)`, `P1(ep)`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rg.stats_suite import _compute_bca_ci, _load_json_cached


def _half_max_onset_step(steps: Sequence[int], deltas: Sequence[float], min_peak: float = 0.03) -> float | None:
    """First step reaching >= 50% of positive peak ΔAUROC (excluding step 0)."""
    if len(steps) < 2:
        return None
    post_steps = list(steps[1:])
    post_vals = list(deltas[1:])
    peak = max(post_vals)
    if peak < min_peak:
        return None
    thresh = 0.5 * peak
    for st, v in zip(post_steps, post_vals):
        if v >= thresh:
            return float(st)
    return None


def compute_temporal_precedence(
    fc_eval_paths: Sequence[Path],
    chains: Sequence[dict[str, Any]],
    *,
    k: str = "5",
) -> dict[str, Any]:
    """Compute hop-wise temporal onset ordering across dense checkpoints for `full_chain`."""
    loaded = [_load_json_cached(str(p.resolve())) for p in fc_eval_paths]
    by_family: dict[str, Any] = {}
    fams = {"all": [c["chain_id"] for c in chains]}
    for c in chains:
        fams.setdefault(str(c["link_family"]), []).append(str(c["chain_id"]))

    for fam, cids in fams.items():
        onsets: dict[str, list[float]] = {"w1": [], "wk": [], "endpoint": []}
        trajs: dict[str, list[list[float]]] = {"w1": [], "wk": [], "endpoint": []}
        steps_ref: list[int] = []
        n_w1_le_wk = 0
        n_w1_wk_pairs = 0
        n_wk_le_ep = 0
        n_wk_ep_pairs = 0
        n_w1_le_ep = 0
        n_w1_ep_pairs = 0

        for cid in cids:
            hop_t: dict[str, float | None] = {}
            for hop in ("w1", "wk", "endpoint"):
                seq_lists = []
                for d in loaded:
                    pts = d["m1_trajectories"][cid][k][hop]
                    if not steps_ref:
                        steps_ref = [int(p["step"]) for p in pts]
                    seq_lists.append([float(p["delta_auroc"]) for p in pts])
                mean_seq = list(np.mean(np.asarray(seq_lists, dtype=np.float64), axis=0))
                trajs[hop].append(mean_seq)
                t_on = _half_max_onset_step(steps_ref, mean_seq)
                hop_t[hop] = t_on
                if t_on is not None:
                    onsets[hop].append(t_on)
            if hop_t["w1"] is not None and hop_t["wk"] is not None:
                n_w1_wk_pairs += 1
                if hop_t["w1"] <= hop_t["wk"]:
                    n_w1_le_wk += 1
            if hop_t["wk"] is not None and hop_t["endpoint"] is not None:
                n_wk_ep_pairs += 1
                if hop_t["wk"] <= hop_t["endpoint"]:
                    n_wk_le_ep += 1
            if hop_t["w1"] is not None and hop_t["endpoint"] is not None:
                n_w1_ep_pairs += 1
                if hop_t["w1"] <= hop_t["endpoint"]:
                    n_w1_le_ep += 1

        by_family[fam] = {
            "n_chains": len(cids),
            "steps": steps_ref,
            "mean_trajectory_dAUROC": {
                h: [round(float(x), 4) for x in np.mean(np.asarray(trajs[h], dtype=np.float64), axis=0)]
                for h in ("w1", "wk", "endpoint")
            },
            "mean_halfmax_onset_step": {
                h: (round(float(np.mean(onsets[h])), 1) if onsets[h] else None)
                for h in ("w1", "wk", "endpoint")
            },
            "n_detected_onset": {h: len(onsets[h]) for h in ("w1", "wk", "endpoint")},
            "order_w1_le_wk": f"{n_w1_le_wk}/{n_w1_wk_pairs}" if n_w1_wk_pairs else "0/0",
            "order_wk_le_ep": f"{n_wk_le_ep}/{n_wk_ep_pairs}" if n_wk_ep_pairs else "0/0",
            "order_w1_le_ep": f"{n_w1_le_ep}/{n_w1_ep_pairs}" if n_w1_ep_pairs else "0/0",
        }
    return by_family


def paired_bootstrap_mediation(
    m_diff: Sequence[float],
    y_diff: Sequence[float],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Within-pair Montoya-Hayes mediation for paired (FC - MK) mediator M and outcome Y.

    Model:
      a = E[M_FC - M_MK]
      (Y_FC - Y_MK) = c' + b * ((M_FC - M_MK) - a) + eps
      Total effect c = E[Y_FC - Y_MK]
      Indirect effect ab = a * b
    Note: Centering M_diff at a yields the exact paired within-subjects mediation indirect effect
    `a * b_slope` where `b_slope = cov(M_diff, Y_diff) / var(M_diff)`.
    """
    ma = np.asarray(m_diff, dtype=np.float64)
    ya = np.asarray(y_diff, dtype=np.float64)
    n = int(ma.shape[0])
    if n < 3 or np.std(ma) < 1e-12:
        return {
            "n": n,
            "a_path": round(float(np.mean(ma)), 6) if n else 0.0,
            "b_path": 0.0,
            "total_c": round(float(np.mean(ya)), 6) if n else 0.0,
            "indirect_ab": 0.0,
            "direct_c_prime": round(float(np.mean(ya)), 6) if n else 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "ci_excludes_zero": False,
            "bca_ci_low": 0.0,
            "bca_ci_high": 0.0,
            "bca_excludes_zero": False,
            "corr_m_y": 0.0,
        }

    def _est(m_vec: np.ndarray, y_vec: np.ndarray) -> tuple[float, float, float, float]:
        a = float(np.mean(m_vec))
        c_tot = float(np.mean(y_vec))
        vm = float(np.var(m_vec, ddof=1))
        b = float(np.cov(m_vec, y_vec, ddof=1)[0, 1] / vm) if vm > 1e-12 else 0.0
        ab = a * b
        return a, b, c_tot, ab

    a_hat, b_hat, c_hat, ab_hat = _est(ma, ya)
    corr_my = float(np.corrcoef(ma, ya)[0, 1]) if np.std(ya) > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    m_b = ma[idx]
    y_b = ya[idx]
    a_b = np.mean(m_b, axis=1)
    m_c = m_b - a_b[:, None]
    y_c = y_b - np.mean(y_b, axis=1, keepdims=True)
    denom = np.sum(m_c * m_c, axis=1)
    b_b = np.where(denom > 1e-12, np.sum(m_c * y_c, axis=1) / np.maximum(denom, 1e-12), 0.0)
    ab_b = a_b * b_b

    ci_lo = float(np.quantile(ab_b, alpha / 2.0))
    ci_hi = float(np.quantile(ab_b, 1.0 - alpha / 2.0))

    # Jackknife BCa on ab_hat
    jack = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.arange(n) != i
        jack[i] = _est(ma[mask], ya[mask])[3]
    u = float(np.mean(jack)) - jack
    denom_j = float(np.sum(u ** 2)) ** 1.5
    acc = float(np.sum(u ** 3)) / (6.0 * denom_j) if denom_j > 1e-18 else 0.0
    from rg.stats_suite import _norm_cdf, _norm_ppf
    prop_less = min(max(float(np.mean(ab_b < ab_hat)), 1.0 / (n_resamples + 1.0)), n_resamples / (n_resamples + 1.0))
    z0 = _norm_ppf(prop_less)
    z_lo, z_hi = _norm_ppf(alpha / 2.0), _norm_ppf(1.0 - alpha / 2.0)

    def _q(z_a: float) -> float:
        num = z0 + z_a
        den = 1.0 - acc * num
        if abs(den) < 1e-12:
            return alpha / 2.0 if z_a < 0 else 1.0 - alpha / 2.0
        return min(max(_norm_cdf(z0 + num / den), 1.0 / (n_resamples + 1.0)), n_resamples / (n_resamples + 1.0))

    q1, q2 = _q(z_lo), _q(z_hi)
    bca_lo = float(np.quantile(ab_b, min(q1, q2)))
    bca_hi = float(np.quantile(ab_b, max(q1, q2)))

    return {
        "n": n,
        "a_path": round(a_hat, 6),
        "b_path": round(b_hat, 6),
        "total_c": round(c_hat, 6),
        "indirect_ab": round(ab_hat, 6),
        "direct_c_prime": round(c_hat - ab_hat, 6),
        "ci_low": round(ci_lo, 6),
        "ci_high": round(ci_hi, 6),
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "bca_ci_low": round(bca_lo, 6),
        "bca_ci_high": round(bca_hi, 6),
        "bca_excludes_zero": bool(bca_lo > 0.0 or bca_hi < 0.0),
        "corr_m_y": round(corr_my, 4),
    }


def run_dense_checkpoint_mediation(out_dir: Path = Path("results/icml_rev_v1/mediation")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "pythia_160m_v3_1",
            Path("artifacts/v3_1_pythia160m_disjoint/chains_pilot.json"),
            [Path(f"artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000_eval_summary.json") for s in (42, 137)],
            [Path(f"artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_masked_mix5pct_E1_s{s}_steps2000_eval_summary.json") for s in (42, 137)],
            "step_002000",
        ),
        (
            "smollm2_360m_v4_1",
            Path("artifacts/v4_1_smollm2_disjoint/chains_pilot.json"),
            [Path(f"artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s{s}_steps2500_eval_summary.json") for s in (42, 137)],
            [Path(f"artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_masked_mix6pct_E1_s{s}_steps2500_eval_summary.json") for s in (42, 137)],
            "step_002500",
        ),
        (
            "smollm2_1_7b_v4_1",
            Path("artifacts/v4_1_smollm2_disjoint/chains_pilot.json"),
            [Path("artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_full_chain_mix6pct_E1_s42_steps2000_eval_summary.json")],
            [Path("artifacts/v6_smollm2_1_7b/results/v6_smollm2-1.7b_separate_masked_mix6pct_E1_s42_steps2000_eval_summary.json")],
            "step_002000",
        ),
    ]

    results: dict[str, Any] = {}
    for mlabel, cpath, fc_ps, mk_ps, skey in specs:
        if not (cpath.exists() and all(p.exists() for p in fc_ps + mk_ps)):
            continue
        chains = json.loads(cpath.read_text(encoding="utf-8"))
        fc_d = [_load_json_cached(str(p.resolve())) for p in fc_ps]
        mk_d = [_load_json_cached(str(p.resolve())) for p in mk_ps]

        tp = compute_temporal_precedence(fc_ps, chains, k="5")
        fams = {"all": [c["chain_id"] for c in chains], "active_tax_spl": [c["chain_id"] for c in chains if c["link_family"] in ("taxonomic", "spelling")]}
        for c in chains:
            fams.setdefault(str(c["link_family"]), []).append(str(c["chain_id"]))

        med: dict[str, Any] = {}
        for fam, cids in fams.items():
            med[fam] = {}
            for med_name, m_fn in (
                ("wk_dAUROC", lambda d, c: d["m1_trajectories"][c]["5"]["wk"][-1]["delta_auroc"]),
                ("wk_dSMD", lambda d, c: d["m1_trajectories"][c]["5"]["wk"][-1]["delta_smd"]),
            ):
                m_diff = [
                    float(np.mean([m_fn(d, c) for d in fc_d])) - float(np.mean([m_fn(d, c) for d in mk_d]))
                    for c in cids
                ]
                for out_name, y_fn in (
                    ("ep_dAUROC", lambda d, c: d["m1_trajectories"][c]["5"]["endpoint"][-1]["delta_auroc"]),
                    ("Q1_endpoint", lambda d, c: d["behavioural_probes"][skey]["chains"][c]["q1_by_role"]["endpoint"]["mean_delta_log_p"]),
                    ("P1_endpoint", lambda d, c: d["behavioural_probes"][skey]["chains"][c]["p1_by_role"]["endpoint"]["mean_delta_log_p"]),
                ):
                    y_diff = [
                        float(np.mean([y_fn(d, c) for d in fc_d])) - float(np.mean([y_fn(d, c) for d in mk_d]))
                        for c in cids
                    ]
                    med[fam][f"{med_name}__to__{out_name}"] = paired_bootstrap_mediation(
                        m_diff, y_diff, n_resamples=10000, seed=42
                    )
        results[mlabel] = {"temporal_precedence": tp, "representational_mediation": med}

    (out_dir / "dense_checkpoint_mediation.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Dense-Checkpoint Temporal Precedence & Cross-Chain Mediation Analysis (Point 2B Part 1)",
        "",
        "## 1. Temporal Precedence (`full_chain` Half-Max Onset Step, `k=5`)",
        "",
        "| Model | Family | Mean Onset (`w1` / `wk` / `ep`) | `w1 <= wk` | `wk <= ep` | `w1 <= ep` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for ml, r in results.items():
        for fam in ("taxonomic", "spelling", "all"):
            if fam not in r["temporal_precedence"]:
                continue
            t = r["temporal_precedence"][fam]
            o = t["mean_halfmax_onset_step"]
            fmt = lambda v: f"{v:.0f}" if v is not None else "—"
            lines.append(
                f"| `{ml}` | `{fam}` | `{fmt(o['w1'])}` / `{fmt(o['wk'])}` / `{fmt(o['endpoint'])}` | "
                f"`{t['order_w1_le_wk']}` | `{t['order_wk_le_ep']}` | `{t['order_w1_le_ep']}` |"
            )

    lines.extend(
        [
            "",
            "## 2. Cross-Chain Representational Mediation (`wk` shift mediating `FC - MK` endpoint transfer, 10k Bootstrap)",
            "",
            "| Model | Family (`n`) | Pathway | `a` (`wk` FC-MK) | `b` (slope) | `r(M,Y)` | Indirect `a*b` | BCa 95% CI | Total `c` |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for ml, r in results.items():
        for fam in ("taxonomic", "spelling", "active_tax_spl"):
            if fam not in r["representational_mediation"]:
                continue
            for pkey in ("wk_dAUROC__to__ep_dAUROC", "wk_dAUROC__to__Q1_endpoint", "wk_dSMD__to__ep_dAUROC"):
                st = r["representational_mediation"][fam][pkey]
                star = " *" if st["bca_excludes_zero"] else ""
                lines.append(
                    f"| `{ml}` | `{fam}` (`n={st['n']}`) | `{pkey}` | `{st['a_path']:+.4f}` | `{st['b_path']:+.3f}` | "
                    f"`{st['corr_m_y']:+.3f}` | `{st['indirect_ab']:+.4f}`{star} | "
                    f"`[{st['bca_ci_low']:+.4f}, {st['bca_ci_high']:+.4f}]` | `{st['total_c']:+.4f}` |"
                )
    lines.append("")
    md_text = "\n".join(lines)
    (out_dir / "dense_checkpoint_mediation.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    return results


if __name__ == "__main__":
    run_dense_checkpoint_mediation()
