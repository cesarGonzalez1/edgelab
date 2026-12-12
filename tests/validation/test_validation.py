from math import erf, sqrt

import numpy as np
import pandas as pd
import pytest

from edgelab.validation import (block_bootstrap_mean_ci, bootstrap_mean_ci, date_walk_forward_splits,
                                deflated_sharpe_ratio, edge_report, expected_max_sharpe,
                                paired_bootstrap_diff_ci, probabilistic_sharpe_ratio,
                                probability_of_backtest_overfitting, sharpe_ratio, walk_forward_splits)


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ---------- bootstrap ----------
def test_bootstrap_constant_and_deterministic():
    assert bootstrap_mean_ci([2.0] * 10) == (2.0, 2.0)
    x = [1, 2, 3, 4, 5]
    assert bootstrap_mean_ci(x, seed=3) == bootstrap_mean_ci(x, seed=3)
    lo, hi = bootstrap_mean_ci(x)
    assert lo < 3 < hi


def test_bootstrap_validation_errors():
    with pytest.raises(ValueError):
        bootstrap_mean_ci([1.0])
    with pytest.raises(ValueError):
        bootstrap_mean_ci([1.0, float("nan")])


def test_block_bootstrap_wider_when_results_come_in_streaks():
    x = np.repeat([1.0, -1.0] * 10, 10)  # 200 obs in runs of 10
    iid = bootstrap_mean_ci(x)
    blk = block_bootstrap_mean_ci(x, block=10)
    assert (blk[1] - blk[0]) > 1.5 * (iid[1] - iid[0])  # random block starts straddle runs, so < the theoretical sqrt(10)x
    with pytest.raises(ValueError):
        block_bootstrap_mean_ci(x, block=0)


def test_paired_diff():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert paired_bootstrap_diff_ci(a, a) == (0.0, 0.0)
    lo, hi = paired_bootstrap_diff_ci(a + 1, a)
    assert lo == hi == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap_diff_ci(a, a[:3])


# ---------- sharpe ----------
def test_sharpe_exact():
    assert sharpe_ratio([1, 2, 3, 4]) == pytest.approx(2.5 / sqrt(5 / 3))
    assert np.isnan(sharpe_ratio([1, 1, 1]))


def test_psr_known_values():
    assert probabilistic_sharpe_ratio(0.0, 0.0, 50) == 0.5
    z = 0.1 * sqrt(99) / sqrt(1 + (3 - 1) / 4 * 0.01)
    assert probabilistic_sharpe_ratio(0.1, 0.0, 100) == pytest.approx(phi(z))
    # more data or a higher Sharpe => more confidence
    assert probabilistic_sharpe_ratio(0.1, 0, 400) > probabilistic_sharpe_ratio(0.1, 0, 100)
    assert probabilistic_sharpe_ratio(0.2, 0, 100) > probabilistic_sharpe_ratio(0.1, 0, 100)
    # negative skew with a positive Sharpe lowers confidence
    assert probabilistic_sharpe_ratio(0.2, 0, 100, skew=-1.0) < probabilistic_sharpe_ratio(0.2, 0, 100)


def test_expected_max_sharpe():
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert 2.45 < expected_max_sharpe(100, 1.0) < 2.60  # exact E[max of 100 N(0,1)] = 2.508
    assert expected_max_sharpe(100, 4.0) == pytest.approx(2 * expected_max_sharpe(100, 1.0))
    assert expected_max_sharpe(1000, 1.0) > expected_max_sharpe(10, 1.0)


def test_dsr_penalises_number_of_trials():
    rng = np.random.default_rng(0)
    r = rng.normal(0.1, 1.0, 250)
    psr0 = probabilistic_sharpe_ratio(sharpe_ratio(r), 0.0, r.size, *__import__("edgelab.validation.sharpe", fromlist=["x"])._moments(r))
    assert deflated_sharpe_ratio(r, 1) == pytest.approx(psr0)
    d10 = deflated_sharpe_ratio(r, 10, var_trial_sr=0.01)
    d100 = deflated_sharpe_ratio(r, 100, var_trial_sr=0.01)
    assert psr0 > d10 > d100
    sr_trials = rng.normal(0, 0.1, 50)
    assert deflated_sharpe_ratio(r, 50, sr_trials=sr_trials) == pytest.approx(
        deflated_sharpe_ratio(r, 50, var_trial_sr=float(np.var(sr_trials, ddof=1))))
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(r, 10)


# ---------- walk-forward ----------
def test_walk_forward_exact_rolling():
    s = list(walk_forward_splits(10, train=4, test=2))
    assert [(a.tolist(), b.tolist()) for a, b in s] == [
        ([0, 1, 2, 3], [4, 5]), ([2, 3, 4, 5], [6, 7]), ([4, 5, 6, 7], [8, 9])]


def test_walk_forward_expanding_embargo_and_no_leak():
    s = list(walk_forward_splits(12, train=4, test=2, expanding=True, embargo=1))
    assert [(a.tolist(), b.tolist()) for a, b in s][:2] == [
        ([0, 1, 2, 3], [5, 6]), ([0, 1, 2, 3, 4, 5], [7, 8])]
    for tr, te in s:
        assert tr.max() < te.min() - 0  # train strictly before test
    tests = np.concatenate([te for _, te in s])
    assert len(tests) == len(set(tests))  # test windows never overlap
    with pytest.raises(ValueError):
        list(walk_forward_splits(10, 0, 2))


def test_date_walk_forward():
    ts = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    s = list(date_walk_forward_splits(ts, train_months=12, test_months=6))
    assert len(s) == 2
    tr, te = s[0]
    assert ts[tr[0]] == pd.Timestamp("2024-01-01") and ts[tr[-1]] == pd.Timestamp("2024-12-31")
    assert ts[te[0]] == pd.Timestamp("2025-01-01") and ts[te[-1]] == pd.Timestamp("2025-06-30")
    with pytest.raises(ValueError):
        list(date_walk_forward_splits(ts[::-1], 12, 6))


# ---------- PBO ----------
def test_pbo_zero_when_one_variant_really_dominates():
    rng = np.random.default_rng(1)
    m = rng.normal(0, 0.01, (400, 10))
    m[:, 0] += 1.0
    out = probability_of_backtest_overfitting(m, n_blocks=8)
    assert out["pbo"] == 0.0 and out["n_combinations"] == 70


def test_pbo_one_when_each_variant_is_good_in_one_block_only():
    m = np.zeros((40, 8))
    for i in range(8):
        m[i * 5:(i + 1) * 5, i] = 1.0
    assert probability_of_backtest_overfitting(m, n_blocks=8)["pbo"] == 1.0


def test_pbo_about_half_for_pure_noise_and_errors():
    rng = np.random.default_rng(2)
    out = probability_of_backtest_overfitting(rng.normal(0, 1, (800, 30)), n_blocks=8)
    assert 0.3 < out["pbo"] < 0.7
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((10, 1)))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((40, 3)), n_blocks=7)


# ---------- report ----------
def test_edge_report_verdicts():
    assert edge_report([1.0, -1.0] * 5)["verdict"] == "inconclusive (n<30)"
    rng = np.random.default_rng(3)
    r = edge_report(rng.normal(0.5, 1, 400), n_trials=5, var_trial_sr=0.01)
    assert r["verdict"] == "ci above 0" and "dsr" in r and r["dsr"] <= r["psr_vs_0"]
    assert edge_report(rng.normal(-0.5, 1, 400))["verdict"] == "ci below 0"
