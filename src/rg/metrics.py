"""Selectivity (`M1+`) & Trajectory Analysis (`M7`, 3-Gate Discrete Reach).

Pure NumPy implementation (zero `scipy`/`sklearn` dependency), deterministic with
fixed seeds, and runnable on CPU or Kaggle 2x T4.

Hard Guardrails (AGENTS.md / SPEC.md):
- Scale-free, fully automated, judge-free (`M1+`; no `M2` raw thresholds, no `M3` judges).
- Exact tie-aware AUROC and tie-grouped Background AUPRC (catches generic
  "fires-on-everything" neurons cleanly by collapsing AUPRC to the base rate).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class M1Metrics:
    """Scale-free selectivity metrics for one unit (neuron or probe) on one word."""

    auroc: float
    auroc_ci_low: float
    auroc_ci_high: float
    smd: float
    background_auprc: float
    pos_mean: float
    neg_mean: float
    bg_mean: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _midranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (midranks) handling ties exactly."""
    n = x.shape[0]
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)

    # Identify tie runs in sorted_x
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # 1-based average rank for indices [i, j)
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_auroc(pos: Sequence[float] | np.ndarray, neg: Sequence[float] | np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC between `pos` and `neg` activations."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    n_pos = p.shape[0]
    n_neg = n.shape[0]
    if n_pos == 0 or n_neg == 0:
        raise ValueError("pos and neg must both be non-empty for AUROC.")

    combined = np.concatenate([p, n])
    ranks = _midranks(combined)
    r_pos = float(np.sum(ranks[:n_pos]))
    u = r_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u / (n_pos * n_neg))


def compute_auroc_matrix(pos_2d: np.ndarray, neg_2d: np.ndarray, chunk_size: int = 512) -> np.ndarray:
    """Vectorized tie-aware AUROC across all D columns (`[N_pos, D]` vs `[N_neg, D]`)."""
    p = np.asarray(pos_2d, dtype=np.float64)
    n = np.asarray(neg_2d, dtype=np.float64)
    if p.ndim != 2 or n.ndim != 2 or p.shape[1] != n.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching feature dim, got {p.shape} vs {n.shape}")

    n_pos, d = p.shape
    n_neg = n.shape[0]
    if n_pos == 0 or n_neg == 0:
        raise ValueError("pos_2d and neg_2d must have >= 1 row.")

    out = np.empty(d, dtype=np.float64)
    denom = float(n_pos * n_neg)

    if n_pos * n_neg <= 4096:
        # Exact vectorized pairwise Mann-Whitney U in memory-bounded column chunks.
        for start in range(0, d, chunk_size):
            end = min(start + chunk_size, d)
            pc = p[:, None, start:end]  # [N_pos, 1, C]
            nc = n[None, :, start:end]  # [1, N_neg, C]
            greater = np.sum(pc > nc, axis=(0, 1), dtype=np.float64)
            equal = np.sum(pc == nc, axis=(0, 1), dtype=np.float64)
            out[start:end] = (greater + 0.5 * equal) / denom
    else:
        for col in range(d):
            out[col] = compute_auroc(p[:, col], n[:, col])

    return out


def bootstrap_auroc_ci(
    pos: Sequence[float] | np.ndarray,
    neg: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    chunk_size: int = 250,
) -> tuple[float, float, float]:
    """Compute point AUROC and stratified bootstrap `(1 - alpha)` confidence interval."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    n_pos, n_neg = p.shape[0], n.shape[0]
    if n_pos == 0 or n_neg == 0:
        raise ValueError("pos and neg must be non-empty.")

    point = compute_auroc(p, n)
    if n_resamples <= 0:
        return point, point, point

    rng = np.random.default_rng(seed)
    boot_aurocs = np.empty(n_resamples, dtype=np.float64)
    denom = float(n_pos * n_neg)

    for start in range(0, n_resamples, chunk_size):
        end = min(start + chunk_size, n_resamples)
        b = end - start
        p_idx = rng.integers(0, n_pos, size=(b, n_pos))
        n_idx = rng.integers(0, n_neg, size=(b, n_neg))
        ps = p[p_idx]  # [B, N_pos]
        ns = n[n_idx]  # [B, N_neg]
        if n_pos * n_neg <= 4096:
            greater = np.sum(ps[:, :, None] > ns[:, None, :], axis=(1, 2), dtype=np.float64)
            equal = np.sum(ps[:, :, None] == ns[:, None, :], axis=(1, 2), dtype=np.float64)
            boot_aurocs[start:end] = (greater + 0.5 * equal) / denom
        else:
            for k in range(b):
                boot_aurocs[start + k] = compute_auroc(ps[k], ns[k])

    ci_low = float(np.quantile(boot_aurocs, alpha / 2.0))
    ci_high = float(np.quantile(boot_aurocs, 1.0 - alpha / 2.0))
    return point, ci_low, ci_high


def compute_smd(
    pos: Sequence[float] | np.ndarray,
    neg: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-8,
) -> float:
    """Standardized Mean Difference `(mean_pos - mean_neg) / std_pooled` with safe epsilon guard."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    n1, n2 = p.shape[0], n.shape[0]
    if n1 == 0 or n2 == 0:
        raise ValueError("pos and neg must be non-empty for SMD.")

    mean_diff = float(np.mean(p) - np.mean(n))
    if n1 + n2 > 2:
        var1 = float(np.var(p, ddof=1)) if n1 > 1 else 0.0
        var2 = float(np.var(n, ddof=1)) if n2 > 1 else 0.0
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    else:
        pooled_var = float(np.var(np.concatenate([p, n]), ddof=0))

    std_pooled = math.sqrt(max(pooled_var, 0.0))
    if std_pooled <= eps and abs(mean_diff) <= eps:
        return 0.0
    return float(mean_diff / max(std_pooled, eps))


def compute_auprc(
    pos: Sequence[float] | np.ndarray,
    background: Sequence[float] | np.ndarray,
) -> float:
    """Exact tie-grouped Average Precision (Background AUPRC) as a specificity guard.

    Ties are grouped into atomic threshold blocks so a constant or generic
    "fires-on-everything" neuron scores exact base rate `N_pos / (N_pos + N_bg)`
    rather than receiving an order-dependent inflated score.
    """
    p = np.asarray(pos, dtype=np.float64).ravel()
    bg = np.asarray(background, dtype=np.float64).ravel()
    n_pos, n_bg = p.shape[0], bg.shape[0]
    if n_pos == 0 or n_bg == 0:
        raise ValueError("pos and background must be non-empty for AUPRC.")

    scores = np.concatenate([p, bg])
    labels = np.concatenate([np.ones(n_pos, dtype=np.float64), np.zeros(n_bg, dtype=np.float64)])

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    cum_tp = np.cumsum(sorted_labels)
    # Find the final index of each distinct score value (tie-grouped thresholds)
    distinct_mask = np.empty(sorted_scores.shape[0], dtype=bool)
    distinct_mask[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    distinct_mask[-1] = True
    threshold_indices = np.flatnonzero(distinct_mask)

    tp_at_thresh = cum_tp[threshold_indices]
    total_at_thresh = threshold_indices.astype(np.float64) + 1.0
    precisions = tp_at_thresh / total_at_thresh
    recalls = tp_at_thresh / float(n_pos)

    prev_recalls = np.concatenate(([0.0], recalls[:-1]))
    ap = float(np.sum((recalls - prev_recalls) * precisions))
    return ap


def evaluate_m1_selectivity(
    pos: Sequence[float] | np.ndarray,
    matched_neg: Sequence[float] | np.ndarray,
    background: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    smd_eps: float = 1e-8,
    seed: int = 42,
) -> M1Metrics:
    """Compute complete `M1+` selectivity metrics bundle for one unit on one word."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(matched_neg, dtype=np.float64).ravel()
    bg = np.asarray(background, dtype=np.float64).ravel()

    auroc, ci_low, ci_high = bootstrap_auroc_ci(
        p, neg, n_resamples=n_resamples, alpha=alpha, seed=seed
    )
    smd = compute_smd(p, neg, eps=smd_eps)
    bg_auprc = compute_auprc(p, bg)

    return M1Metrics(
        auroc=round(auroc, 6),
        auroc_ci_low=round(ci_low, 6),
        auroc_ci_high=round(ci_high, 6),
        smd=round(smd, 6),
        background_auprc=round(bg_auprc, 6),
        pos_mean=round(float(np.mean(p)), 6),
        neg_mean=round(float(np.mean(neg)), 6),
        bg_mean=round(float(np.mean(bg)), 6),
    )


def compute_discrete_reach(
    hop_trajectories: dict[str, Sequence[dict[str, Any] | M1Metrics]],
    *,
    hop_order: Sequence[str] = ("w1", "wk", "endpoint"),
    auroc_threshold: float = 0.75,
    min_delta_auroc: float = 0.15,
    persistence_checkpoints: int = 2,
    steps: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate 3-gate discrete **Reach** across ordered hops (`SPEC.md` L5).

    A checkpoint `t` passes the per-checkpoint selectivity gates iff:
      - Gate A: `auroc(t) >= auroc_threshold`
      - Gate B: `auroc_ci_low(t) > 0.50` (bootstrap 95% CI strictly excludes 0.50)
      - Step-0 Gain Gate: `auroc(t) - auroc(0) >= min_delta_auroc` (so elevated step-0
        baselines can never falsely trigger Reach)
    A hop passes Gate C iff at least `persistence_checkpoints` consecutive checkpoints
    pass all per-checkpoint gates.
    """
    if persistence_checkpoints < 1:
        raise ValueError("persistence_checkpoints must be >= 1.")

    per_hop_pass: dict[str, bool] = {}
    first_persistent_step: dict[str, int | None] = {}
    max_consecutive_passing: dict[str, int] = {}
    baseline_auroc_by_hop: dict[str, float | None] = {}

    for hop in hop_order:
        traj = hop_trajectories.get(hop, [])
        consec = 0
        best_consec = 0
        onset_step: int | None = None

        if traj:
            first_item = traj[0]
            baseline_auroc = float(
                first_item.auroc if isinstance(first_item, M1Metrics) else first_item["auroc"]
            )
        else:
            baseline_auroc = None
        baseline_auroc_by_hop[hop] = round(baseline_auroc, 6) if baseline_auroc is not None else None

        for idx, item in enumerate(traj):
            if isinstance(item, M1Metrics):
                auroc, ci_low = item.auroc, item.auroc_ci_low
            else:
                auroc = float(item["auroc"])
                ci_low = float(item["auroc_ci_low"])

            delta_auroc = auroc - (baseline_auroc if baseline_auroc is not None else 0.5)
            if (
                auroc >= auroc_threshold
                and ci_low > 0.50
                and delta_auroc >= min_delta_auroc - 1e-12
            ):
                consec += 1
                if consec > best_consec:
                    best_consec = consec
                if consec == persistence_checkpoints and onset_step is None:
                    start_idx = idx - persistence_checkpoints + 1
                    onset_step = int(steps[start_idx]) if steps is not None else int(start_idx)
            else:
                consec = 0

        passed = best_consec >= persistence_checkpoints
        per_hop_pass[hop] = passed
        first_persistent_step[hop] = onset_step
        max_consecutive_passing[hop] = best_consec

    furthest_hop = 0
    for hop_num, hop in enumerate(hop_order, start=1):
        if per_hop_pass[hop]:
            furthest_hop = hop_num

    contiguous_reach = 0
    for hop_num, hop in enumerate(hop_order, start=1):
        if per_hop_pass[hop]:
            contiguous_reach = hop_num
        else:
            break

    return {
        "hop_order": list(hop_order),
        "auroc_threshold": float(auroc_threshold),
        "min_delta_auroc": float(min_delta_auroc),
        "persistence_checkpoints": int(persistence_checkpoints),
        "baseline_auroc": baseline_auroc_by_hop,
        "per_hop_pass": per_hop_pass,
        "first_persistent_step": first_persistent_step,
        "max_consecutive_passing": max_consecutive_passing,
        "furthest_passing_hop": furthest_hop,
        "furthest_passing_hop_name": hop_order[furthest_hop - 1] if furthest_hop > 0 else "none",
        "contiguous_reach": contiguous_reach,
        "contiguous_reach_name": hop_order[contiguous_reach - 1] if contiguous_reach > 0 else "none",
    }


def detect_changepoint_onset(
    steps: Sequence[int | float],
    values: Sequence[float],
    *,
    min_r2_gain: float = 0.25,
    min_rise: float = 0.05,
) -> dict[str, Any]:
    """Threshold-free piecewise-linear change-point detector (`M7`: `t_onset`, slope, AUC).

    Fits a continuous flat-baseline-then-linear-ramp hinge model:
        `y(t) = c + slope * max(0, t - t_k)`  with `slope > 0`
    for every candidate onset checkpoint `t_k` using exact closed-form OLS, and compares
    against a flat constant null model (`y(t) = mean(y)`) via `R^2` gain and BIC.
    Returns `t_onset = None` when no statistically supported upward emergence occurs.
    """
    t = np.asarray(steps, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if t.ndim != 1 or y.ndim != 1 or t.shape[0] != y.shape[0]:
        raise ValueError("steps and values must be 1D arrays of identical length.")
    m = t.shape[0]
    if m < 3:
        raise ValueError("Need at least 3 checkpoints for change-point detection.")
    if not np.all(np.diff(t) > 0):
        raise ValueError("steps must be strictly increasing.")

    span = float(t[-1] - t[0])
    auc_raw = float(np.trapezoid(y, t)) if hasattr(np, "trapezoid") else float(np.trapz(y, t))
    auc_normalized = auc_raw / max(span, 1e-12)

    y_mean = float(np.mean(y))
    sse0 = float(np.sum((y - y_mean) ** 2))
    eps = 1e-12

    if sse0 <= eps or float(np.max(y) - np.min(y)) < min_rise:
        return {
            "t_onset": None,
            "onset_index": None,
            "baseline": round(y_mean, 6),
            "slope": 0.0,
            "r2_gain": 0.0,
            "delta_bic": 0.0,
            "auc_normalized": round(auc_normalized, 6),
            "final_value": round(float(y[-1]), 6),
        }

    best_sse = float("inf")
    best_params: tuple[int, float, float] | None = None  # (k, baseline_c, slope)

    for k in range(0, m - 1):
        xk = np.maximum(0.0, t - t[k])
        if np.all(xk == 0.0):
            continue
        x_mean = float(np.mean(xk))
        denom = float(np.sum((xk - x_mean) ** 2))
        if denom <= eps:
            continue
        slope = float(np.sum((xk - x_mean) * (y - y_mean)) / denom)
        if slope <= 0.0:
            continue
        baseline = y_mean - slope * x_mean
        y_pred = baseline + slope * xk
        predicted_rise = float(y_pred[-1] - baseline)
        if predicted_rise < min_rise:
            continue
        sse = float(np.sum((y - y_pred) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_params = (k, baseline, slope)

    if best_params is None:
        return {
            "t_onset": None,
            "onset_index": None,
            "baseline": round(y_mean, 6),
            "slope": 0.0,
            "r2_gain": 0.0,
            "delta_bic": 0.0,
            "auc_normalized": round(auc_normalized, 6),
            "final_value": round(float(y[-1]), 6),
        }

    k_best, baseline_best, slope_best = best_params
    r2_gain = max(0.0, 1.0 - (best_sse / max(sse0, eps)))
    delta_bic = float(m * math.log(max(sse0, eps) / max(best_sse, eps)) - 2.0 * math.log(m))

    if r2_gain < min_r2_gain or delta_bic <= 0.0:
        return {
            "t_onset": None,
            "onset_index": None,
            "baseline": round(y_mean, 6),
            "slope": 0.0,
            "r2_gain": round(r2_gain, 6),
            "delta_bic": round(delta_bic, 6),
            "auc_normalized": round(auc_normalized, 6),
            "final_value": round(float(y[-1]), 6),
        }

    return {
        "t_onset": int(t[k_best]) if float(t[k_best]).is_integer() else float(t[k_best]),
        "onset_index": int(k_best),
        "baseline": round(baseline_best, 6),
        "slope": round(slope_best, 8),
        "r2_gain": round(r2_gain, 6),
        "delta_bic": round(delta_bic, 6),
        "auc_normalized": round(auc_normalized, 6),
        "final_value": round(float(y[-1]), 6),
    }


def analyze_trajectory(
    steps: Sequence[int],
    hop_trajectories: dict[str, Sequence[dict[str, Any] | M1Metrics]],
    *,
    hop_order: Sequence[str] = ("w1", "wk", "endpoint"),
    auroc_threshold: float = 0.75,
    min_delta_auroc: float = 0.15,
    persistence_checkpoints: int = 2,
) -> dict[str, Any]:
    """Combined continuous (`t_onset`, slope, AUC, step-0 deltas) + discrete 3-gate Reach analyzer."""
    reach = compute_discrete_reach(
        hop_trajectories,
        hop_order=hop_order,
        auroc_threshold=auroc_threshold,
        min_delta_auroc=min_delta_auroc,
        persistence_checkpoints=persistence_checkpoints,
        steps=steps,
    )

    continuous: dict[str, Any] = {}
    for hop in hop_order:
        traj = hop_trajectories.get(hop, [])
        if not traj:
            continue
        aurocs = [
            item.auroc if isinstance(item, M1Metrics) else float(item["auroc"])
            for item in traj
        ]
        smds = [
            item.smd if isinstance(item, M1Metrics) else float(item["smd"])
            for item in traj
        ]
        auprcs = [
            item.background_auprc if isinstance(item, M1Metrics) else float(item["background_auprc"])
            for item in traj
        ]
        continuous[hop] = {
            "auroc_onset": detect_changepoint_onset(steps, aurocs),
            "smd_onset": detect_changepoint_onset(steps, smds, min_rise=0.25),
            "step0_auroc": round(aurocs[0], 6),
            "final_auroc": round(aurocs[-1], 6),
            "final_delta_auroc": round(aurocs[-1] - aurocs[0], 6),
            "step0_smd": round(smds[0], 6),
            "final_smd": round(smds[-1], 6),
            "final_delta_smd": round(smds[-1] - smds[0], 6),
            "step0_background_auprc": round(auprcs[0], 6),
            "final_background_auprc": round(auprcs[-1], 6),
            "final_delta_background_auprc": round(auprcs[-1] - auprcs[0], 6),
        }

    return {
        "steps": [int(s) for s in steps],
        "discrete_reach": reach,
        "continuous": continuous,
    }
