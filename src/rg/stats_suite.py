"""Track 3: Chain-Level Paired Statistical Suite & Paper Master Tables.

Computes exact chain-level paired inference across all saved experimental tracks
(Stage 1, Stage 2, Stage 3A, Stage 3B, Track 1 Exp 1 PolyPythias, Track 2 Level 7):
  - 10,000-resample paired bootstrap 95% confidence intervals (`[ci_low, ci_high]`)
  - Exact two-sided Wilcoxon signed-rank `p`-values (via dynamic programming over
    all `2^n` sign assignments for `n <= 25`, with normal tie-corrected fallback)
  - Effect sizes (paired mean diff, SD across chains, Cohen's `d_z`)

Outputs:
  - `artifacts/paper_stats/master_tables.json`
  - `artifacts/paper_stats/master_tables.md`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _midranks_abs(x: np.ndarray) -> np.ndarray:
    """Compute 1-based midranks for strictly positive magnitudes."""
    n = x.shape[0]
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def exact_wilcoxon_signed_rank(diffs: Sequence[float]) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test (exact DP for `n_nonzero <= 25`)."""
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    n = int(nz.shape[0])
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_stat": 0.0, "p_value": 1.0, "method": "degenerate"}

    abs_vals = np.abs(nz)
    ranks = _midranks_abs(abs_vals)
    w_plus = float(np.sum(ranks[nz > 0]))
    total_r = float(np.sum(ranks))
    w_stat = min(w_plus, total_r - w_plus)

    # Exact DP when n <= 25 and ranks are half-integers (scale by 2 -> exact integers!)
    if n <= 25:
        r2 = np.rint(ranks * 2.0).astype(np.int64)
        max_sum = int(np.sum(r2))
        dp = np.zeros(max_sum + 1, dtype=np.int64)
        dp[0] = 1
        for val in r2:
            v = int(val)
            dp[v:] += dp[:-v]
        target = int(round(w_stat * 2.0))
        tail_count = int(np.sum(dp[: target + 1]))
        total_outcomes = int(1 << n)
        p_val = min(1.0, 2.0 * (tail_count / float(total_outcomes)))
        return {
            "n_nonzero": n,
            "w_plus": round(w_plus, 4),
            "w_stat": round(w_stat, 4),
            "p_value": round(float(p_val), 6),
            "method": "exact_dp",
        }

    # Normal approximation fallback for n > 25
    mean_w = total_r / 2.0
    var_w = float(np.sum(ranks ** 2)) / 4.0
    if var_w <= 1e-12:
        p_val = 1.0
    else:
        z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
        p_val = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return {
        "n_nonzero": n,
        "w_plus": round(w_plus, 4),
        "w_stat": round(w_stat, 4),
        "p_value": round(float(min(1.0, p_val)), 6),
        "method": "normal_approx",
    }


def _norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to standard normal inverse CDF (error < 1.15e-9)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _compute_bca_ci(
    diffs: np.ndarray,
    boot_means: np.ndarray,
    *,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute BCa (bias-corrected and accelerated) confidence interval for the mean."""
    n = int(diffs.shape[0])
    b_rep = int(boot_means.shape[0])
    if n < 2 or float(np.std(diffs)) < 1e-12:
        m = float(np.mean(diffs))
        return m, m

    theta_hat = float(np.mean(diffs))
    # Bias-correction factor z0
    prop_less = float(np.mean(boot_means < theta_hat))
    prop_less = min(max(prop_less, 1.0 / (b_rep + 1.0)), b_rep / (b_rep + 1.0))
    z0 = _norm_ppf(prop_less)

    # Jackknife acceleration a_hat for sample mean
    total = float(np.sum(diffs))
    jack = (total - diffs) / float(n - 1)
    jack_mean = float(np.mean(jack))
    u = jack_mean - jack
    denom = float(np.sum(u ** 2)) ** 1.5
    a_hat = float(np.sum(u ** 3)) / (6.0 * denom) if denom > 1e-18 else 0.0

    z_lo = _norm_ppf(alpha / 2.0)
    z_hi = _norm_ppf(1.0 - alpha / 2.0)

    def _adj_q(z_a: float) -> float:
        num = z0 + z_a
        den = 1.0 - a_hat * num
        if abs(den) < 1e-12:
            return alpha / 2.0 if z_a < 0 else 1.0 - alpha / 2.0
        q = _norm_cdf(z0 + num / den)
        return min(max(q, 1.0 / (b_rep + 1.0)), b_rep / (b_rep + 1.0))

    q1 = _adj_q(z_lo)
    q2 = _adj_q(z_hi)
    lo = float(np.quantile(boot_means, min(q1, q2)))
    hi = float(np.quantile(boot_means, max(q1, q2)))
    return lo, hi


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down FWER-adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 6)
    return adj


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR q-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    q_vals = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank]
        val = min(1.0, p * m / float(rank + 1))
        running_min = min(running_min, val)
        q_vals[orig_idx] = round(running_min, 6)
    return q_vals


def decompose_chain_seed_variance(matrix_sc: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Separate chain variance vs. seed variance from an `[n_seeds, n_chains]` matrix."""
    arr = np.asarray(matrix_sc, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [S, C] matrix, got shape {arr.shape}")
    s_n, c_n = arr.shape
    grand_mean = float(np.mean(arr))
    chain_means = np.mean(arr, axis=0)  # [C]
    seed_means = np.mean(arr, axis=1)  # [S]
    resid = arr - chain_means[None, :] - seed_means[:, None] + grand_mean

    df_c = max(c_n - 1, 1)
    df_s = max(s_n - 1, 1)
    df_e = max((s_n - 1) * (c_n - 1), 1)
    ms_c = float(s_n * np.sum((chain_means - grand_mean) ** 2)) / df_c if c_n > 1 else 0.0
    ms_s = float(c_n * np.sum((seed_means - grand_mean) ** 2)) / df_s if s_n > 1 else 0.0
    ms_e = float(np.sum(resid ** 2)) / df_e if (s_n > 1 and c_n > 1) else 0.0

    var_chain = max(0.0, (ms_c - ms_e) / float(s_n)) if s_n > 1 else max(0.0, float(np.var(chain_means, ddof=1)) if c_n > 1 else 0.0)
    var_seed = max(0.0, (ms_s - ms_e) / float(c_n)) if (s_n > 1 and c_n > 1) else 0.0
    var_resid = max(0.0, ms_e)
    tot = var_chain + var_seed + var_resid
    return {
        "n_seeds": int(s_n),
        "n_chains": int(c_n),
        "grand_mean": round(grand_mean, 6),
        "var_chain": round(var_chain, 6),
        "var_seed": round(var_seed, 6),
        "var_residual": round(var_resid, 6),
        "sd_chain": round(math.sqrt(var_chain), 6),
        "sd_seed": round(math.sqrt(var_seed), 6),
        "sd_residual": round(math.sqrt(var_resid), 6),
        "chain_variance_share": round(var_chain / tot, 4) if tot > 1e-12 else 0.0,
        "seed_variance_share": round(var_seed / tot, 4) if tot > 1e-12 else 0.0,
    }


def hierarchical_chain_seed_bootstrap(
    matrix_sc: Sequence[Sequence[float]],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-level hierarchical bootstrap resampling both chains and seeds (`[S, C]` matrix)."""
    arr = np.asarray(matrix_sc, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [S, C] matrix, got shape {arr.shape}")
    s_n, c_n = arr.shape
    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, c_n, size=(int(n_resamples), c_n))
    s_idx = rng.integers(0, s_n, size=(int(n_resamples), s_n))
    # Resample chains first then seeds per replicate
    boot_vals = np.empty(int(n_resamples), dtype=np.float64)
    for b_i in range(int(n_resamples)):
        sub = arr[np.ix_(s_idx[b_i], c_idx[b_i])]
        boot_vals[b_i] = float(np.mean(sub))

    grand_mean = float(np.mean(arr))
    pct_lo = float(np.quantile(boot_vals, alpha / 2.0))
    pct_hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    chain_means = np.mean(arr, axis=0)
    bca_lo, bca_hi = _compute_bca_ci(chain_means, boot_vals, alpha=alpha)
    vc = decompose_chain_seed_variance(arr)
    return {
        "n_seeds": int(s_n),
        "n_chains": int(c_n),
        "mean": round(grand_mean, 6),
        "hier_ci_low": round(pct_lo, 6),
        "hier_ci_high": round(pct_hi, 6),
        "hier_ci_excludes_zero": bool(pct_lo > 0.0 or pct_hi < 0.0),
        "hier_bca_ci_low": round(bca_lo, 6),
        "hier_bca_ci_high": round(bca_hi, 6),
        "hier_bca_excludes_zero": bool(bca_lo > 0.0 or bca_hi < 0.0),
        "variance_components": vc,
    }


def stratified_paired_chain_stats(
    batch_diffs: Sequence[Sequence[float]],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified-by-batch paired bootstrap & Wilcoxon test for pooling Batch 1 + Batch 2."""
    batches = [np.asarray(b, dtype=np.float64) for b in batch_diffs if len(b) > 0]
    if not batches:
        raise ValueError("Need at least one non-empty batch.")
    pooled = np.concatenate(batches, axis=0)
    n_tot = int(pooled.shape[0])
    rng = np.random.default_rng(seed)

    boot_sums = np.zeros(int(n_resamples), dtype=np.float64)
    for b_arr in batches:
        nb = int(b_arr.shape[0])
        idx = rng.integers(0, nb, size=(int(n_resamples), nb))
        boot_sums += np.sum(b_arr[idx], axis=1)
    boot_means = boot_sums / float(n_tot)

    mean_d = float(np.mean(pooled))
    std_d = float(np.std(pooled, ddof=1)) if n_tot > 1 else 0.0
    dz = mean_d / std_d if std_d > 1e-12 else 0.0
    ci_lo = float(np.quantile(boot_means, alpha / 2.0))
    ci_hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    bca_lo, bca_hi = _compute_bca_ci(pooled, boot_means, alpha=alpha)
    wil = exact_wilcoxon_signed_rank(pooled)
    return {
        "n": n_tot,
        "n_batches": len(batches),
        "batch_sizes": [int(b.shape[0]) for b in batches],
        "mean": round(mean_d, 6),
        "std": round(std_d, 6),
        "cohen_dz": round(dz, 4),
        "ci_low": round(ci_lo, 6),
        "ci_high": round(ci_hi, 6),
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "bca_ci_low": round(bca_lo, 6),
        "bca_ci_high": round(bca_hi, 6),
        "bca_excludes_zero": bool(bca_lo > 0.0 or bca_hi < 0.0),
        "wilcoxon_p": wil["p_value"],
        "wilcoxon_method": wil["method"],
    }


def pages_l_monotonic_trend(matrix_nk: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Page's L test for ordered monotonic trend across k ordered scales on n paired chains."""
    arr = np.asarray(matrix_nk, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected [n_chains, k_scales] matrix, got {arr.shape}")
    n, k = arr.shape
    if n < 2 or k < 3:
        raise ValueError("Page's L test requires n >= 2 chains and k >= 3 ordered scales.")
    ranks = np.empty_like(arr)
    for i in range(n):
        order = np.argsort(arr[i], kind="mergesort")
        srow = arr[i, order]
        j = 0
        while j < k:
            end = j + 1
            while end < k and srow[end] == srow[j]:
                end += 1
            ranks[i, order[j:end]] = 0.5 * (j + 1 + end)
            j = end
    weights = np.arange(1, k + 1, dtype=np.float64)
    col_sums = np.sum(ranks, axis=0)
    l_stat = float(np.sum(weights * col_sums))
    expected_l = float(n * k * (k + 1) ** 2) / 4.0
    var_l = float(n * (k ** 2) * ((k + 1) ** 2) * (k - 1)) / 144.0
    z_stat = (l_stat - expected_l) / math.sqrt(var_l) if var_l > 1e-12 else 0.0
    # One-sided p-value testing strictly increasing monotonic trend
    p_one_sided = 1.0 - _norm_cdf(z_stat)
    return {
        "n_chains": int(n),
        "k_scales": int(k),
        "L_stat": round(l_stat, 4),
        "expected_L": round(expected_l, 4),
        "z_stat": round(z_stat, 4),
        "p_one_sided": round(float(min(max(p_one_sided, 0.0), 1.0)), 6),
        "scale_means": [round(float(m), 6) for m in np.mean(arr, axis=0)],
    }


def paired_chain_stats(
    a: Sequence[float],
    b: Sequence[float] | None = None,
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired mean diff, SD, Cohen's `d_z`, percentile + BCa 95% CIs, and Wilcoxon `p`."""
    xa = np.asarray(a, dtype=np.float64)
    diffs = xa if b is None else (xa - np.asarray(b, dtype=np.float64))
    n = int(diffs.shape[0])
    if n == 0:
        raise ValueError("Need at least 1 paired observation.")

    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    dz = mean_d / std_d if std_d > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    bca_low, bca_high = _compute_bca_ci(diffs, boot_means, alpha=alpha)

    wil = exact_wilcoxon_signed_rank(diffs)
    return {
        "n": n,
        "mean": round(mean_d, 6),
        "std": round(std_d, 6),
        "cohen_dz": round(dz, 4),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "bca_ci_low": round(bca_low, 6),
        "bca_ci_high": round(bca_high, 6),
        "bca_excludes_zero": bool(bca_low > 0.0 or bca_high < 0.0),
        "wilcoxon_p": wil["p_value"],
        "wilcoxon_method": wil["method"],
    }


from functools import lru_cache


@lru_cache(maxsize=256)
def _load_json_cached(path_str: str) -> dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _chain_avg_across_evals(
    eval_paths: Sequence[Path],
    chain_ids: Sequence[str],
    extractor: Any,
) -> list[float]:
    """Compute per-chain average metric across multiple seed `eval_summary.json` files."""
    loaded = [_load_json_cached(str(p.resolve())) for p in eval_paths]
    out: list[float] = []
    for cid in chain_ids:
        vals = [float(extractor(d, cid)) for d in loaded]
        out.append(float(np.mean(vals)))
    return out


def _eval_metric_extractors(final_step_key: str, k: str = "5") -> dict[str, Any]:
    return {
        "m1_w1_dAUROC": lambda d, c: d["m1_trajectories"][c][k]["w1"][-1]["delta_auroc"],
        "m1_wk_dAUROC": lambda d, c: d["m1_trajectories"][c][k]["wk"][-1]["delta_auroc"],
        "m1_ep_dAUROC": lambda d, c: d["m1_trajectories"][c][k]["endpoint"][-1]["delta_auroc"],
        "m1_sib_dAUROC": lambda d, c: d["m1_trajectories"][c][k]["endpoint_sibling"][-1]["delta_auroc"],
        "P1_endpoint": lambda d, c: d["behavioural_probes"][final_step_key]["chains"][c]["p1_by_role"]["endpoint"]["mean_delta_log_p"],
        "Q1_endpoint": lambda d, c: d["behavioural_probes"][final_step_key]["chains"][c]["q1_by_role"]["endpoint"]["mean_delta_log_p"],
        "Q1_sibling": lambda d, c: d["behavioural_probes"][final_step_key]["chains"][c]["q1_by_role"]["endpoint_sibling"]["mean_delta_log_p"],
    }


def _families_for_chains(chains: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    fam_key = "link_family" if "link_family" in chains[0] else "family"
    all_cids = [str(c["chain_id"]) for c in chains]
    fams: dict[str, list[str]] = {"all": all_cids}
    for c in chains:
        fm = str(c[fam_key])
        fams.setdefault(fm, []).append(str(c["chain_id"]))
    return fams


def build_master_statistics(
    repo_root: str | Path = ".",
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate all available experimental artifacts into paired chain-level statistics."""
    root = Path(repo_root)
    art = root / "artifacts"
    master: dict[str, Any] = {"n_resamples": int(n_resamples), "sections": {}}

    # --- 1. Stage 1: Pythia-160M V3 (3 seeds: 42, 137, 2025) ---
    s1_dir = art / "v3_main_pythia160m" / "results"
    s1_chains_path = art / "v3_main_pythia160m" / "chains_pilot.json"
    if s1_dir.exists() and s1_chains_path.exists():
        chains = json.loads(s1_chains_path.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors("step_002000", k="5")
        cond_files = {
            cond: [s1_dir / f"separate_{cond}_s{s}_eval_summary.json" for s in ("42", "137", "2025")]
            for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
        }
        if all(all(p.exists() for p in ps) for ps in cond_files.values()):
            sec: dict[str, Any] = {}
            for contrast_name, ca, cb in (
                ("FC - MK", "full_chain", "masked"),
                ("FC - UF", "full_chain", "unrelated_filler"),
                ("CS - MK", "close_swap", "masked"),
            ):
                sec[contrast_name] = {}
                for fam, cids in fams.items():
                    sec[contrast_name][fam] = {}
                    for mname, fn in exts.items():
                        va = _chain_avg_across_evals(cond_files[ca], cids, fn)
                        vb = _chain_avg_across_evals(cond_files[cb], cids, fn)
                        sec[contrast_name][fam][mname] = paired_chain_stats(
                            va, vb, n_resamples=n_resamples, seed=seed
                        )
            master["sections"]["stage1_pythia160m_v3"] = sec

    # --- 2. Stage 2: SmolLM2-360M V4 (2 seeds: 42, 137) ---
    s2_dir = art / "v4_main_smollm2_360m" / "results"
    s2_chains_path = art / "v4_main_smollm2_360m" / "chains_pilot.json"
    if s2_dir.exists() and s2_chains_path.exists():
        chains = json.loads(s2_chains_path.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors("step_002500", k="5")
        cond_files = {
            cond: [s2_dir / f"separate_{cond}_s{s}_eval_summary.json" for s in ("42", "137")]
            for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
        }
        if all(all(p.exists() for p in ps) for ps in cond_files.values()):
            sec = {}
            for contrast_name, ca, cb in (
                ("FC - MK", "full_chain", "masked"),
                ("FC - UF", "full_chain", "unrelated_filler"),
                ("CS - MK", "close_swap", "masked"),
            ):
                sec[contrast_name] = {}
                for fam, cids in fams.items():
                    sec[contrast_name][fam] = {}
                    for mname, fn in exts.items():
                        va = _chain_avg_across_evals(cond_files[ca], cids, fn)
                        vb = _chain_avg_across_evals(cond_files[cb], cids, fn)
                        sec[contrast_name][fam][mname] = paired_chain_stats(
                            va, vb, n_resamples=n_resamples, seed=seed
                        )
            master["sections"]["stage2_smollm2_360m_v4"] = sec

    # --- 3. Stage 3A: SmolLM2-360M V4.1 Globally Disjoint (2 seeds: 42, 137) ---
    s3a_dir = art / "v4_1_smollm2_disjoint" / "results"
    s3a_chains_path = art / "v4_1_smollm2_disjoint" / "chains_pilot.json"
    if s3a_dir.exists() and s3a_chains_path.exists():
        chains = json.loads(s3a_chains_path.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors("step_002500", k="5")
        fc_files = [s3a_dir / f"v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in ("42", "137")]
        mk_files = [s3a_dir / f"v4_1_smollm2-360m_separate_masked_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in ("42", "137")]
        if all(p.exists() for p in fc_files + mk_files):
            sec = {"FC - MK": {}}
            for fam, cids in fams.items():
                sec["FC - MK"][fam] = {}
                for mname, fn in exts.items():
                    va = _chain_avg_across_evals(fc_files, cids, fn)
                    vb = _chain_avg_across_evals(mk_files, cids, fn)
                    sec["FC - MK"][fam][mname] = paired_chain_stats(
                        va, vb, n_resamples=n_resamples, seed=seed
                    )
            # Also add Stage 3A Level 7 Q1-pure-attr ablation Root - Ctrl stats
            ab_paths = [s3a_dir / f"v4_1_q1_ablation_separate_s{s}.json" for s in ("42", "137")]
            if all(p.exists() for p in ab_paths):
                ab_loaded = [json.loads(p.read_text(encoding="utf-8")) for p in ab_paths]
                sec["Level7_Q1_pure_attr_Root_minus_Ctrl_k10"] = {}
                for fam, cids in fams.items():
                    q1_net, p1_net = [], []
                    for cid in cids:
                        q_seeds, p_seeds = [], []
                        for ab in ab_loaded:
                            fc_c = ab["ablation_q1_pure_attr"]["all_chains"]["per_condition"]["full_chain"]["per_chain"][cid]
                            mk_c = ab["ablation_q1_pure_attr"]["all_chains"]["per_condition"]["masked"]["per_chain"][cid]
                            # Root - Ctrl change in FC - MK lift
                            fc_q = fc_c["by_k"]["10"]["q1"]["endpoint"]
                            mk_q = mk_c["by_k"]["10"]["q1"]["endpoint"]
                            q_seeds.append(
                                (fc_q["root_ablation_delta"] - mk_q["root_ablation_delta"])
                                - (fc_q["ctrl_ablation_delta"] - mk_q["ctrl_ablation_delta"])
                            )
                            fc_p = fc_c["by_k"]["10"]["p1"]["endpoint"]
                            mk_p = mk_c["by_k"]["10"]["p1"]["endpoint"]
                            p_seeds.append(
                                (fc_p["root_ablation_delta"] - mk_p["root_ablation_delta"])
                                - (fc_p["ctrl_ablation_delta"] - mk_p["ctrl_ablation_delta"])
                            )
                        q1_net.append(float(np.mean(q_seeds)))
                        p1_net.append(float(np.mean(p_seeds)))
                    sec["Level7_Q1_pure_attr_Root_minus_Ctrl_k10"][fam] = {
                        "Q1_endpoint_dLift": paired_chain_stats(q1_net, n_resamples=n_resamples, seed=seed),
                        "P1_endpoint_dLift": paired_chain_stats(p1_net, n_resamples=n_resamples, seed=seed),
                    }
            master["sections"]["stage3a_smollm2_360m_v4_1"] = sec

    # --- 4. Stage 3B: Level 8 Gradient Gating (Pythia 2-seed & SmolLM2 s42) ---
    s3b_dir = art / "v5_level8_grad_gating" / "results"
    for label, cpath, prefix, step_key, seeds in (
        (
            "stage3b_level8_pythia160m",
            art / "v3_1_pythia160m_disjoint" / "chains_pilot.json",
            "l8_pythia-160m_separate_full_chain_mix5pct_E1",
            "step_002000",
            ("42", "137"),
        ),
        (
            "stage3b_level8_smollm2_360m",
            art / "v4_1_smollm2_disjoint" / "chains_pilot.json",
            "l8_smollm2-360m_separate_full_chain_mix6pct_E1",
            "step_002500",
            ("42",),
        ),
    ):
        if not (s3b_dir.exists() and cpath.exists()):
            continue
        chains = json.loads(cpath.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors(step_key, k="5")
        steps_num = step_key.replace("step_00", "")
        mode_files = {
            m: [
                s3b_dir / f"{prefix}_s{s}_steps{steps_num}{'' if m == 'unblocked' else '_' + m}_eval_summary.json"
                for s in seeds
            ]
            for m in ("unblocked", "gate_ctrl_neurons", "gate_root_neurons", "gate_upstream")
        }
        if all(all(p.exists() for p in ps) for ps in mode_files.values()):
            sec = {}
            for cname, ma, mb in (
                ("gate_upstream - unblocked", "gate_upstream", "unblocked"),
                ("gate_root - gate_ctrl", "gate_root_neurons", "gate_ctrl_neurons"),
            ):
                sec[cname] = {}
                for fam, cids in fams.items():
                    sec[cname][fam] = {}
                    for mname, fn in exts.items():
                        va = _chain_avg_across_evals(mode_files[ma], cids, fn)
                        vb = _chain_avg_across_evals(mode_files[mb], cids, fn)
                        sec[cname][fam][mname] = paired_chain_stats(
                            va, vb, n_resamples=n_resamples, seed=seed
                        )
            master["sections"][label] = sec

    # --- 5. Track 1: Exp 1 PolyPythias (when downloaded) ---
    exp1_path = art / "exp1_polypythias" / "exp1_polypythias_results.json"
    if exp1_path.exists():
        e1 = json.loads(exp1_path.read_text(encoding="utf-8"))
        seed_keys = list(e1["per_seed"].keys())
        sample_sn = e1["per_seed"][seed_keys[0]]["screened_neurons"]["chains"]
        chains_e1 = [{"chain_id": cid, "family": v["family"]} for cid, v in sample_sn.items()]
        fams = _families_for_chains(chains_e1)
        sec = {"root_neurons - random_controls (k=5, seed-avg)": {}}
        for fam, cids in fams.items():
            sec["root_neurons - random_controls (k=5, seed-avg)"][fam] = {}
            for hop in ("root", "w1", "wk", "endpoint"):
                rn_aucs, ct_aucs, rn_daucs, ct_daucs = [], [], [], []
                for cid in cids:
                    rn_aucs.append(float(np.mean([e1["per_seed"][s]["trajectory_analysis"][cid]["5"]["root_neurons"]["changepoints"][hop]["final_auroc"] for s in seed_keys])))
                    ct_aucs.append(float(np.mean([e1["per_seed"][s]["trajectory_analysis"][cid]["5"]["random_controls"]["changepoints"][hop]["final_auroc"] for s in seed_keys])))
                    rn_daucs.append(float(np.mean([e1["per_seed"][s]["trajectory_analysis"][cid]["5"]["root_neurons"]["changepoints"][hop]["final_delta_auroc"] for s in seed_keys])))
                    ct_daucs.append(float(np.mean([e1["per_seed"][s]["trajectory_analysis"][cid]["5"]["random_controls"]["changepoints"][hop]["final_delta_auroc"] for s in seed_keys])))
                sec["root_neurons - random_controls (k=5, seed-avg)"][fam][f"{hop}_final_AUROC"] = paired_chain_stats(
                    rn_aucs, ct_aucs, n_resamples=n_resamples, seed=seed
                )
                sec["root_neurons - random_controls (k=5, seed-avg)"][fam][f"{hop}_delta_AUROC"] = paired_chain_stats(
                    rn_daucs, ct_daucs, n_resamples=n_resamples, seed=seed
                )
        master["sections"]["track1_exp1_polypythias"] = sec

    # --- 6. Track 2: Level 7 Full Sweep (when downloaded) ---
    l7_path = art / "level7_full_sweep" / "level7_full_sweep_results.json"
    if l7_path.exists():
        l7 = json.loads(l7_path.read_text(encoding="utf-8"))
        for mkey, mres in l7.get("models", {}).items():
            seeds = list(mres["per_seed"].keys())
            sample_7a = mres["per_seed"][seeds[0]]["module_7a"]["by_neuron_set"]["q1_pure_attr"]["per_condition"]["full_chain"]
            chains_l7 = [{"chain_id": cid, "link_family": v["link_family"]} for cid, v in sample_7a.items()]
            fams = _families_for_chains(chains_l7)
            sec = {}
            # 7A Mean-ablation vs Zero-ablation (k=10, Root - Ctrl)
            for nset in ("q1_pure_attr", "p1_pretrain"):
                cname = f"7A_{nset}_k10_Root_minus_Ctrl"
                sec[cname] = {}
                for fam, cids in fams.items():
                    sec[cname][fam] = {}
                    for pk in ("q1", "p1"):
                        for kind in ("zero", "mean"):
                            vals = []
                            for cid in cids:
                                svals = []
                                for s in seeds:
                                    pc = mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]
                                    fc_e = pc["full_chain"][cid]["by_k"]["10"][pk]["endpoint"]
                                    if "masked" in pc:
                                        mk_e = pc["masked"][cid]["by_k"]["10"][pk]["endpoint"]
                                        svals.append(fc_e[f"{kind}_net"] - mk_e[f"{kind}_net"])
                                    else:
                                        svals.append(fc_e[f"{kind}_net"])
                                vals.append(float(np.mean(svals)))
                            sec[cname][fam][f"{pk}_{kind}_net"] = paired_chain_stats(
                                vals, n_resamples=n_resamples, seed=seed
                            )
            # 7B Patching & Steering (primary recipient, k=10)
            if mres.get("module_7b_labels"):
                b_key, b_lbl = mres["module_7b_labels"][0]
                for nset in ("q1_pure_attr", "p1_pretrain"):
                    cname = f"7B_{b_lbl}_{nset}_k10_Root_minus_Ctrl"
                    sec[cname] = {}
                    for fam, cids in fams.items():
                        sec[cname][fam] = {}
                        for pk in ("q1", "p1"):
                            p_vals = [
                                float(np.mean([mres["per_seed"][s][b_key]["activation_patching"][nset]["per_chain"][cid]["by_k"]["10"][pk]["net_patch_lift"] for s in seeds]))
                                for cid in cids
                            ]
                            st_vals = [
                                float(np.mean([mres["per_seed"][s][b_key]["directional_steering"][nset]["per_chain"][cid]["by_k"]["10"]["1.0"][pk]["net_steer_lift"] for s in seeds]))
                                for cid in cids
                            ]
                            sec[cname][fam][f"{pk}_patch_net"] = paired_chain_stats(p_vals, n_resamples=n_resamples, seed=seed)
                            sec[cname][fam][f"{pk}_steer_a1_net"] = paired_chain_stats(st_vals, n_resamples=n_resamples, seed=seed)
            # 7C Component Swaps (k=5, mlp_only vs upstream_only)
            sec["7C_S1_Swaps_k5"] = {}
            for fam, cids in fams.items():
                sec["7C_S1_Swaps_k5"][fam] = {}
                for hop in ("w1", "wk", "endpoint"):
                    mlp_d = [float(np.mean([mres["per_seed"][s]["module_7c"]["decomposition"][cid]["by_k"]["5"][hop]["delta_mlp_only_auroc"] for s in seeds])) for cid in cids]
                    up_d = [float(np.mean([mres["per_seed"][s]["module_7c"]["decomposition"][cid]["by_k"]["5"][hop]["delta_upstream_only_auroc"] for s in seeds])) for cid in cids]
                    sec["7C_S1_Swaps_k5"][fam][f"{hop}_mlp_minus_upstream"] = paired_chain_stats(
                        mlp_d, up_d, n_resamples=n_resamples, seed=seed
                    )
            master["sections"][f"track2_level7_{mkey}"] = sec

    # --- 7. Stage 4A: Unified Zero-Collision 4-Condition Tables (Pythia V3.1 & SmolLM2 V4.1) ---
    p31_dir = art / "v3_1_pythia160m_disjoint" / "results"
    p31_chains_path = art / "v3_1_pythia160m_disjoint" / "chains_pilot.json"
    l8_dir = art / "v5_level8_grad_gating" / "results"
    if p31_dir.exists() and p31_chains_path.exists() and l8_dir.exists():
        chains = json.loads(p31_chains_path.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors("step_002000", k="5")
        cond_files = {
            "full_chain": [l8_dir / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in ("42", "137")],
            "masked": [p31_dir / f"v3_1_pythia-160m_separate_masked_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in ("42", "137")],
            "close_swap": [p31_dir / f"v3_1_pythia-160m_separate_close_swap_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in ("42", "137")],
            "unrelated_filler": [p31_dir / f"v3_1_pythia-160m_separate_unrelated_filler_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in ("42", "137")],
        }
        if all(all(p.exists() for p in ps) for ps in cond_files.values()):
            sec = {}
            for contrast_name, ca, cb in (
                ("FC - MK", "full_chain", "masked"),
                ("FC - UF", "full_chain", "unrelated_filler"),
                ("CS - MK", "close_swap", "masked"),
            ):
                sec[contrast_name] = {}
                for fam, cids in fams.items():
                    sec[contrast_name][fam] = {}
                    for mname, fn in exts.items():
                        va = _chain_avg_across_evals(cond_files[ca], cids, fn)
                        vb = _chain_avg_across_evals(cond_files[cb], cids, fn)
                        sec[contrast_name][fam][mname] = paired_chain_stats(
                            va, vb, n_resamples=n_resamples, seed=seed
                        )
            # Include Pythia V3.1 Level 7 FC -> MK (Modules 7A & 7B) if present
            l7_p31_path = art / "level7_full_sweep" / "level7_pythia_160m_v3_1_fc_mk.json"
            if l7_p31_path.exists():
                mres = json.loads(l7_p31_path.read_text(encoding="utf-8"))
                l7_seeds = list(mres["per_seed"].keys())
                for nset in ("q1_pure_attr", "p1_pretrain"):
                    cname = f"7A_{nset}_k10_FC_minus_MK_Root_minus_Ctrl"
                    sec[cname] = {}
                    for fam, cids in fams.items():
                        sec[cname][fam] = {}
                        for pk in ("q1", "p1"):
                            for kind in ("zero", "mean"):
                                vals = []
                                for cid in cids:
                                    svals = []
                                    for s in l7_seeds:
                                        pc = mres["per_seed"][s]["module_7a"]["by_neuron_set"][nset]["per_condition"]
                                        fc_e = pc["full_chain"][cid]["by_k"]["10"][pk]["endpoint"]
                                        mk_e = pc["masked"][cid]["by_k"]["10"][pk]["endpoint"]
                                        svals.append(fc_e[f"{kind}_net"] - mk_e[f"{kind}_net"])
                                    vals.append(float(np.mean(svals)))
                                sec[cname][fam][f"{pk}_{kind}_net"] = paired_chain_stats(
                                    vals, n_resamples=n_resamples, seed=seed
                                )
                    b_key, b_lbl = mres["module_7b_labels"][0]
                    cname_b = f"7B_{b_lbl}_{nset}_k10_Root_minus_Ctrl"
                    sec[cname_b] = {}
                    for fam, cids in fams.items():
                        sec[cname_b][fam] = {}
                        for pk in ("q1", "p1"):
                            p_vals = [
                                float(np.mean([mres["per_seed"][s][b_key]["activation_patching"][nset]["per_chain"][cid]["by_k"]["10"][pk]["net_patch_lift"] for s in l7_seeds]))
                                for cid in cids
                            ]
                            st_vals = [
                                float(np.mean([mres["per_seed"][s][b_key]["directional_steering"][nset]["per_chain"][cid]["by_k"]["10"]["1.0"][pk]["net_steer_lift"] for s in l7_seeds]))
                                for cid in cids
                            ]
                            sec[cname_b][fam][f"{pk}_patch_net"] = paired_chain_stats(p_vals, n_resamples=n_resamples, seed=seed)
                            sec[cname_b][fam][f"{pk}_steer_a1_net"] = paired_chain_stats(st_vals, n_resamples=n_resamples, seed=seed)
            master["sections"]["stage4a_pythia160m_v3_1"] = sec

    s41_dir = art / "v4_1_smollm2_disjoint" / "results"
    s41_chains_path = art / "v4_1_smollm2_disjoint" / "chains_pilot.json"
    if s41_dir.exists() and s41_chains_path.exists():
        chains = json.loads(s41_chains_path.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors("step_002500", k="5")
        cond_files = {
            cond: [s41_dir / f"v4_1_smollm2-360m_separate_{cond}_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in ("42", "137")]
            for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
        }
        if all(all(p.exists() for p in ps) for ps in cond_files.values()):
            sec = {}
            for contrast_name, ca, cb in (
                ("FC - MK", "full_chain", "masked"),
                ("FC - UF", "full_chain", "unrelated_filler"),
                ("CS - MK", "close_swap", "masked"),
            ):
                sec[contrast_name] = {}
                for fam, cids in fams.items():
                    sec[contrast_name][fam] = {}
                    for mname, fn in exts.items():
                        va = _chain_avg_across_evals(cond_files[ca], cids, fn)
                        vb = _chain_avg_across_evals(cond_files[cb], cids, fn)
                        sec[contrast_name][fam][mname] = paired_chain_stats(
                            va, vb, n_resamples=n_resamples, seed=seed
                        )
            master["sections"]["stage4a_smollm2_360m_v4_1"] = sec

    # --- 8. Stage 4B: Level 8 Upstream Split (gate_embed_only vs gate_attn_only) ---
    for label, cpath, prefix, step_key, seeds in (
        (
            "stage4b_upstream_split_pythia160m",
            art / "v3_1_pythia160m_disjoint" / "chains_pilot.json",
            "l8_pythia-160m_separate_full_chain_mix5pct_E1",
            "step_002000",
            ("42", "137"),
        ),
        (
            "stage4b_upstream_split_smollm2_360m",
            art / "v4_1_smollm2_disjoint" / "chains_pilot.json",
            "l8_smollm2-360m_separate_full_chain_mix6pct_E1",
            "step_002500",
            ("42",),
        ),
    ):
        if not (l8_dir.exists() and cpath.exists()):
            continue
        chains = json.loads(cpath.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors(step_key, k="5")
        steps_num = step_key.replace("step_00", "")
        mode_files = {
            m: [
                l8_dir / f"{prefix}_s{s}_steps{steps_num}{'' if m == 'unblocked' else '_' + m}_eval_summary.json"
                for s in seeds
            ]
            for m in ("unblocked", "gate_embed_only", "gate_attn_only", "gate_upstream")
        }
        if all(all(p.exists() for p in ps) for ps in mode_files.values()):
            sec = {}
            for cname, ma, mb in (
                ("gate_embed_only - unblocked", "gate_embed_only", "unblocked"),
                ("gate_attn_only - unblocked", "gate_attn_only", "unblocked"),
                ("gate_embed_only - gate_attn_only", "gate_embed_only", "gate_attn_only"),
            ):
                sec[cname] = {}
                for fam, cids in fams.items():
                    sec[cname][fam] = {}
                    for mname, fn in exts.items():
                        va = _chain_avg_across_evals(mode_files[ma], cids, fn)
                        vb = _chain_avg_across_evals(mode_files[mb], cids, fn)
                        sec[cname][fam][mname] = paired_chain_stats(
                            va, vb, n_resamples=n_resamples, seed=seed
                        )
            master["sections"][label] = sec

    # --- 9. Stage 4C: SmolLM2-1.7B Scaling Replication (seed 42, V4.1 corpus) ---
    s4c_dir = art / "v6_smollm2_1_7b" / "results"
    if s4c_dir.exists() and s41_chains_path.exists():
        chains = json.loads(s41_chains_path.read_text(encoding="utf-8"))
        fams = _families_for_chains(chains)
        exts = _eval_metric_extractors("step_002000", k="5")
        cond_files_17b = {
            cond: [s4c_dir / f"v6_smollm2-1.7b_separate_{cond}_mix6pct_E1_s42_steps2000_eval_summary.json"]
            for cond in ("full_chain", "masked", "close_swap", "unrelated_filler")
        }
        if all(p.exists() for p in cond_files_17b["full_chain"] + cond_files_17b["masked"]):
            sec = {}
            contrasts_17b = [("FC - MK", "full_chain", "masked")]
            if all(p.exists() for p in cond_files_17b["unrelated_filler"]):
                contrasts_17b.append(("FC - UF", "full_chain", "unrelated_filler"))
            if all(p.exists() for p in cond_files_17b["close_swap"]):
                contrasts_17b.extend([("CS - MK", "close_swap", "masked"), ("FC - CS", "full_chain", "close_swap")])
            for contrast_name, ca, cb in contrasts_17b:
                sec[contrast_name] = {}
                for fam, cids in fams.items():
                    sec[contrast_name][fam] = {}
                    for mname, fn in exts.items():
                        va = _chain_avg_across_evals(cond_files_17b[ca], cids, fn)
                        vb = _chain_avg_across_evals(cond_files_17b[cb], cids, fn)
                        sec[contrast_name][fam][mname] = paired_chain_stats(
                            va, vb, n_resamples=n_resamples, seed=seed
                        )
            l7_17b_path = s4c_dir / "level7_smollm2_1_7b_s42.json"
            if l7_17b_path.exists():
                mres = json.loads(l7_17b_path.read_text(encoding="utf-8"))
                s_key = "42"
                for nset in ("q1_pure_attr", "p1_pretrain"):
                    cname = f"7A_{nset}_k10_FC_minus_MK_Root_minus_Ctrl"
                    sec[cname] = {}
                    for fam, cids in fams.items():
                        sec[cname][fam] = {}
                        for pk in ("q1", "p1"):
                            for kind in ("zero", "mean"):
                                vals = []
                                for cid in cids:
                                    pc = mres["per_seed"][s_key]["module_7a"]["by_neuron_set"][nset]["per_condition"]
                                    fc_e = pc["full_chain"][cid]["by_k"]["10"][pk]["endpoint"]
                                    mk_e = pc["masked"][cid]["by_k"]["10"][pk]["endpoint"]
                                    vals.append(fc_e[f"{kind}_net"] - mk_e[f"{kind}_net"])
                                sec[cname][fam][f"{pk}_{kind}_net"] = paired_chain_stats(
                                    vals, n_resamples=n_resamples, seed=seed
                                )
                sec["7C_S1_Swaps_k5"] = {}
                for fam, cids in fams.items():
                    sec["7C_S1_Swaps_k5"][fam] = {}
                    for hop in ("w1", "wk", "endpoint"):
                        mlp_d = [float(mres["per_seed"][s_key]["module_7c"]["decomposition"][cid]["by_k"]["5"][hop]["delta_mlp_only_auroc"]) for cid in cids]
                        up_d = [float(mres["per_seed"][s_key]["module_7c"]["decomposition"][cid]["by_k"]["5"][hop]["delta_upstream_only_auroc"]) for cid in cids]
                        sec["7C_S1_Swaps_k5"][fam][f"{hop}_mlp_minus_upstream"] = paired_chain_stats(
                            mlp_d, up_d, n_resamples=n_resamples, seed=seed
                        )
            master["sections"]["stage4c_smollm2_1_7b"] = sec

    # --- 10. Two-Level Hierarchical Bootstrap & Variance Decomposition (Multi-Seed Tracks) ---
    hier: dict[str, Any] = {}
    for h_label, cpath, cond_a_paths, cond_b_paths, step_key in (
        (
            "pythia160m_v3_1_FC_minus_MK",
            art / "v3_1_pythia160m_disjoint" / "chains_pilot.json",
            [l8_dir / f"l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in ("42", "137")],
            [p31_dir / f"v3_1_pythia-160m_separate_masked_mix5pct_E1_s{s}_steps2000_eval_summary.json" for s in ("42", "137")],
            "step_002000",
        ),
        (
            "smollm2_360m_v4_1_FC_minus_MK",
            art / "v4_1_smollm2_disjoint" / "chains_pilot.json",
            [s41_dir / f"v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in ("42", "137")],
            [s41_dir / f"v4_1_smollm2-360m_separate_masked_mix6pct_E1_s{s}_steps2500_eval_summary.json" for s in ("42", "137")],
            "step_002500",
        ),
    ):
        if cpath.exists() and all(p.exists() for p in cond_a_paths + cond_b_paths):
            ch = json.loads(cpath.read_text(encoding="utf-8"))
            fams_h = _families_for_chains(ch)
            exts_h = _eval_metric_extractors(step_key, k="5")
            la = [_load_json_cached(str(p.resolve())) for p in cond_a_paths]
            lb = [_load_json_cached(str(p.resolve())) for p in cond_b_paths]
            hier[h_label] = {}
            for fam in ("taxonomic", "spelling"):
                cids_f = fams_h.get(fam, [])
                if not cids_f:
                    continue
                hier[h_label][fam] = {}
                for mname in ("m1_ep_dAUROC", "Q1_endpoint", "P1_endpoint"):
                    fn = exts_h[mname]
                    mat = [[float(fn(da, cid)) - float(fn(db, cid)) for cid in cids_f] for da, db in zip(la, lb)]
                    hier[h_label][fam][mname] = hierarchical_chain_seed_bootstrap(
                        mat, n_resamples=n_resamples, seed=seed
                    )
    if exp1_path.exists():
        e1 = json.loads(exp1_path.read_text(encoding="utf-8"))
        seed_keys = list(e1["per_seed"].keys())
        cids_e1 = sorted(e1["per_seed"][seed_keys[0]]["screened_neurons"]["chains"].keys())
        hier["exp1_polypythias_4seed"] = {}
        for hop in ("root", "w1", "wk", "endpoint"):
            mat = [
                [
                    float(e1["per_seed"][s]["trajectory_analysis"][cid]["5"]["root_neurons"]["changepoints"][hop]["final_auroc"])
                    - float(e1["per_seed"][s]["trajectory_analysis"][cid]["5"]["random_controls"]["changepoints"][hop]["final_auroc"])
                    for cid in cids_e1
                ]
                for s in seed_keys
            ]
            hier["exp1_polypythias_4seed"][f"{hop}_final_AUROC"] = hierarchical_chain_seed_bootstrap(
                mat, n_resamples=n_resamples, seed=seed
            )
    master["hierarchical_variance_components"] = hier

    # --- 11. Multiple-Testing Control: Primary Confirmatory Holm-Bonferroni & Table-Wide BH-FDR ---
    annotate_multiple_testing(master)
    return master


def _classify_primary_family(sec_name: str, contrast: str, fam: str, mname: str) -> str | None:
    """Return Primary Confirmatory Family ID, or None if secondary/exploratory."""
    if sec_name == "track1_exp1_polypythias":
        if fam == "all" and mname in ("root_final_AUROC", "w1_final_AUROC", "wk_final_AUROC", "endpoint_final_AUROC"):
            return "exp1_primary_4hops"
        return None
    if sec_name in ("stage4a_pythia160m_v3_1", "stage4a_smollm2_360m_v4_1", "stage4c_smollm2_1_7b"):
        if contrast in ("FC - MK", "FC - UF") and fam in ("taxonomic", "spelling") and mname in ("m1_ep_dAUROC", "Q1_endpoint"):
            return f"rq1_primary_{sec_name}"
        if contrast == "CS - MK" and fam == "taxonomic" and mname == "m1_sib_dAUROC":
            return f"rq1_primary_{sec_name}"
    if contrast.startswith("7A_q1_pure_attr") and fam in ("all", "taxonomic") and mname == "q1_mean_net":
        return f"rq2_primary_{sec_name}"
    if contrast.startswith("7B_") and "q1_pure_attr" in contrast and fam == "taxonomic" and mname == "q1_patch_net":
        return f"rq2_primary_{sec_name}"
    if contrast.startswith("7B_") and "p1_pretrain" in contrast and fam == "all" and mname in ("p1_steer_a1_net", "q1_steer_a1_net"):
        return f"rq2_primary_{sec_name}"
    if contrast == "7C_S1_Swaps_k5" and fam == "taxonomic" and mname == "w1_mlp_minus_upstream":
        return f"rq3_primary_swaps"
    if sec_name in ("stage3b_level8_pythia160m", "stage3b_level8_smollm2_360m", "stage4b_upstream_split_pythia160m", "stage4b_upstream_split_smollm2_360m"):
        if contrast in ("gate_upstream - unblocked", "gate_embed_only - unblocked", "gate_attn_only - unblocked"):
            if fam in ("taxonomic", "spelling") and mname in ("m1_ep_dAUROC", "P1_endpoint", "Q1_endpoint"):
                return f"rq3_primary_{sec_name}"
    return None


def annotate_multiple_testing(master: dict[str, Any]) -> None:
    """Attach `test_tier`, `primary_family`, `holm_p_adj`, and section-wide `bh_q` in-place."""
    primary_buckets: dict[str, list[dict[str, Any]]] = {}
    for sec_name, sec_dict in master.get("sections", {}).items():
        sec_entries: list[dict[str, Any]] = []
        sec_secondary: list[dict[str, Any]] = []
        for contrast, fam_dict in sec_dict.items():
            for fam, mdict in fam_dict.items():
                for mname, st in mdict.items():
                    pfam = _classify_primary_family(sec_name, contrast, fam, mname)
                    st["test_tier"] = "primary" if pfam is not None else "secondary"
                    st["primary_family"] = pfam
                    st["holm_p_adj"] = None
                    sec_entries.append(st)
                    if pfam is not None:
                        primary_buckets.setdefault(pfam, []).append(st)
                    else:
                        sec_secondary.append(st)
        # Table-wide BH-FDR q-values per experiment section
        if sec_entries:
            qs = benjamini_hochberg([e["wilcoxon_p"] for e in sec_entries])
            for e, q in zip(sec_entries, qs):
                e["bh_q"] = q
        if sec_secondary:
            qs_sec = benjamini_hochberg([e["wilcoxon_p"] for e in sec_secondary])
            for e, q in zip(sec_secondary, qs_sec):
                e["bh_q_secondary"] = q

    # Holm-Bonferroni FWER p_adj within each Primary Confirmatory Family
    fam_summary: dict[str, Any] = {}
    for pfam, entries in primary_buckets.items():
        adjs = holm_bonferroni([e["wilcoxon_p"] for e in entries])
        for e, p_adj in zip(entries, adjs):
            e["holm_p_adj"] = p_adj
        fam_summary[pfam] = {
            "m_tests": len(entries),
            "n_raw_p_lt_05": sum(1 for e in entries if e["wilcoxon_p"] < 0.05),
            "n_holm_p_lt_05": sum(1 for a in adjs if a < 0.05),
        }
    master["multiple_testing_summary"] = {
        "primary_method": "Holm-Bonferroni (FWER)",
        "secondary_method": "Benjamini-Hochberg (FDR)",
        "primary_families": fam_summary,
    }


def render_master_tables_markdown(master: dict[str, Any]) -> str:
    """Render concise LaTeX-ready Markdown statistical tables (`artifacts/paper_stats/master_tables.md`)."""
    lines: list[str] = [
        "# Master Paired Statistical Tables (ICML 2027 Paper Suite)",
        "",
        f"All intervals are **{master['n_resamples']:,}-resample paired bootstrap 95% CIs** across chains; "
        "`p` values are **exact two-sided Wilcoxon signed-rank** tests (`*` = 95% CI excludes 0).",
        "",
    ]

    for sec_name, sec_dict in master.get("sections", {}).items():
        lines.extend([f"## {sec_name}", ""])
        for contrast, fam_dict in sec_dict.items():
            lines.append(f"### `{contrast}`")
            lines.append("")
            lines.append("| Family (`n`) | Metric | Tier | Mean Diff ± SD | Percentile 95% CI | BCa 95% CI | Cohen `d_z` | Raw `p` | Holm `p_adj` | BH `q` |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for fam, mdict in fam_dict.items():
                for mname, st in mdict.items():
                    star = " *" if st["ci_excludes_zero"] else ""
                    holm_s = f"`{st['holm_p_adj']:.4f}`" if st.get("holm_p_adj") is not None else "—"
                    bh_s = f"`{st['bh_q']:.4f}`" if st.get("bh_q") is not None else "—"
                    bca_s = f"`[{st['bca_ci_low']:+.4f}, {st['bca_ci_high']:+.4f}]`" if "bca_ci_low" in st else "—"
                    tier = st.get("test_tier", "secondary")
                    lines.append(
                        f"| `{fam}` (`n={st['n']}`) | `{mname}` | `{tier}` | `{st['mean']:+.4f} ± {st['std']:.4f}`{star} | "
                        f"`[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]` | {bca_s} | `{st['cohen_dz']:+.2f}` | `{st['wilcoxon_p']:.4f}` | {holm_s} | {bh_s} |"
                    )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    out_dir = Path("artifacts/paper_stats")
    out_dir.mkdir(parents=True, exist_ok=True)
    master = build_master_statistics(".", n_resamples=10000, seed=42)
    (out_dir / "master_tables.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = render_master_tables_markdown(master)
    (out_dir / "master_tables.md").write_text(md, encoding="utf-8")
    print(f"Wrote {out_dir / 'master_tables.json'} and {out_dir / 'master_tables.md'} (sections={list(master['sections'].keys())})")


if __name__ == "__main__":
    main()
