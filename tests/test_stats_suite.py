"""Local CPU unit tests for Track 3 + ICML Rev 1 Statistical Suite (`src/rg/stats_suite.py`)."""

from __future__ import annotations

import pytest

from rg.stats_suite import (
    benjamini_hochberg,
    decompose_chain_seed_variance,
    exact_wilcoxon_signed_rank,
    hierarchical_chain_seed_bootstrap,
    holm_bonferroni,
    pages_l_monotonic_trend,
    paired_chain_stats,
    stratified_paired_chain_stats,
)


def test_exact_wilcoxon_and_paired_bootstrap_with_bca() -> None:
    # 1. Strong positive shift across n=8 chains -> exact two-sided p = 2 / 2^8 = 1/128 = 0.0078125
    pos8 = [0.12, 0.25, 0.08, 0.31, 0.19, 0.14, 0.22, 0.17]
    res = paired_chain_stats(pos8, n_resamples=2000, seed=42)
    assert res["n"] == 8
    assert res["mean"] > 0.15
    assert res["ci_excludes_zero"] is True
    assert res["bca_excludes_zero"] is True
    assert res["ci_low"] > 0.0
    assert res["bca_ci_low"] > 0.0
    assert res["bca_ci_low"] <= res["mean"] <= res["bca_ci_high"]
    assert res["wilcoxon_method"] == "exact_dp"
    assert res["wilcoxon_p"] == pytest.approx(2.0 / 256.0, abs=1e-5)

    # 2. Symmetric zero-mean noise -> p near 1.0, both percentile and BCa CIs include 0
    sym = [0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.15, -0.15]
    res0 = paired_chain_stats(sym, n_resamples=2000, seed=42)
    assert res0["mean"] == pytest.approx(0.0, abs=1e-6)
    assert res0["ci_excludes_zero"] is False
    assert res0["bca_excludes_zero"] is False
    assert res0["wilcoxon_p"] >= 0.9

    # 3. Degenerate all-zero diffs -> safe p=1.0
    w_zero = exact_wilcoxon_signed_rank([0.0, 0.0, 0.0, 0.0])
    assert w_zero["p_value"] == 1.0


def test_hierarchical_bootstrap_variance_components_and_stratified_pooling() -> None:
    # 3 seeds x 8 chains where chain variance dominates seed variance
    base_chains = [0.05, 0.10, 0.15, 0.25, 0.30, 0.40, 0.45, 0.50]
    mat = [
        [c + 0.01 for c in base_chains],
        [c - 0.01 for c in base_chains],
        [c + 0.00 for c in base_chains],
    ]
    vc = decompose_chain_seed_variance(mat)
    assert vc["var_chain"] > 10.0 * vc["var_seed"]
    assert vc["chain_variance_share"] > 0.90

    hb = hierarchical_chain_seed_bootstrap(mat, n_resamples=1000, seed=42)
    assert hb["hier_ci_excludes_zero"] is True
    assert hb["hier_bca_excludes_zero"] is True
    assert hb["hier_ci_low"] > 0.1

    # Stratified-by-batch pooling across Batch 1 + Batch 2
    st = stratified_paired_chain_stats([base_chains, [x + 0.05 for x in base_chains]], n_resamples=1000, seed=42)
    assert st["n"] == 16
    assert st["n_batches"] == 2
    assert st["ci_excludes_zero"] is True
    assert st["bca_excludes_zero"] is True


def test_multiple_testing_holm_bh_and_pages_l() -> None:
    raw = [0.001, 0.02, 0.04, 0.30]
    holm = holm_bonferroni(raw)
    bh = benjamini_hochberg(raw)
    assert holm == [0.004, 0.06, 0.08, 0.3]
    assert bh[0] == pytest.approx(0.004, abs=1e-6)
    assert bh[1] == pytest.approx(0.04, abs=1e-6)
    assert bh[2] <= 0.06
    assert bh[3] == pytest.approx(0.3, abs=1e-6)
    for h, q, p in zip(holm, bh, raw):
        assert h >= q >= p

    # Strictly increasing 3-scale ladder across 8 chains -> highly significant Page's L
    mat = [[0.01 * i, 0.10 + 0.01 * i, 0.30 + 0.01 * i] for i in range(8)]
    pl = pages_l_monotonic_trend(mat)
    assert pl["z_stat"] > 3.5
    assert pl["p_one_sided"] < 0.001
