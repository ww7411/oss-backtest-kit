"""Tests for oss_backtest_kit.stats. Run with pytest or `python3 tests/test_stats.py`."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from oss_backtest_kit import stats  # noqa: E402


def _noise(seed, n=500, scale=0.01):
    return np.random.default_rng(seed).normal(0.0, scale, n)


def test_sharpe_basic():
    assert stats.sharpe([0.01]) == 0.0
    assert stats.sharpe([0.01, 0.01, 0.01]) == 0.0  # zero variance
    r = [0.01, -0.01, 0.02, 0.0]
    assert math.isclose(stats.sharpe(r), np.mean(r) / np.std(r, ddof=1))
    assert math.isclose(stats.sharpe_annualised(r), stats.sharpe(r) * math.sqrt(365.25))


def test_max_drawdown_known():
    assert math.isclose(stats.max_drawdown([0.1, -0.5, 0.2]), 0.5)
    assert stats.max_drawdown([0.01, 0.01]) == 0.0
    assert stats.max_drawdown([]) == 0.0


def test_psr_zero_sharpe_is_half():
    r = _noise(0)
    r = r - r.mean()  # exactly zero Sharpe
    assert abs(stats.psr(r) - 0.5) < 1e-9


def test_psr_limits_and_monotonic():
    r = _noise(1) + 0.0004
    assert stats.psr(r, 0.0) > stats.psr(r, 0.05) > stats.psr(r, 0.2)
    assert stats.psr(r + 0.02) > 0.999
    assert stats.psr(r - 0.02) < 0.001
    longer = np.tile(r, 4)
    assert stats.psr(longer) > stats.psr(r) > 0.5  # same Sharpe, more data
    assert math.isnan(stats.psr([0.25, 0.25, 0.25]))
    assert math.isnan(stats.psr([0.1, 0.2]))


def test_dsr_decreases_with_trials():
    r = _noise(2) + 0.001
    trial_srs = np.random.default_rng(3).normal(0.0, 0.05, 50)
    vals = [stats.dsr(r, n, trial_srs)[0] for n in (1, 2, 10, 100, 1000)]
    assert all(a > b for a, b in zip(vals, vals[1:])), vals
    assert math.isclose(vals[0], stats.psr(r, 0.0))
    _, bench, var = stats.dsr(r, 100, trial_srs)
    assert bench > 0 and var > 0


def test_dsr_errors():
    for bad in ([], [1.0, float("nan")]):
        try:
            stats.dsr(bad, 3, [])
        except stats.StatsError:
            continue
        raise AssertionError("expected StatsError")
    try:
        stats.dsr([0.1, 0.2, 0.3], 0, [])
    except stats.StatsError:
        pass
    else:
        raise AssertionError("expected StatsError")


def test_expected_max_sharpe_grows():
    assert stats.expected_max_sharpe(1, 1.0) == 0.0
    a, b = stats.expected_max_sharpe(10, 1.0), stats.expected_max_sharpe(1000, 1.0)
    assert 0 < a < b
    assert math.isclose(stats.expected_max_sharpe(10, 4.0), 2 * a)


def test_n_effective():
    rng = np.random.default_rng(4)
    indep = rng.normal(size=(2000, 10))
    assert stats.n_effective(indep) > 8.5
    same = np.repeat(rng.normal(size=(500, 1)), 10, axis=1)
    assert math.isclose(stats.n_effective(same), 1.0, abs_tol=1e-6)
    assert stats.n_effective(rng.normal(size=(50, 1))) == 1.0
    with_const = np.column_stack([rng.normal(size=(200, 2)), np.zeros(200)])
    for bad in (with_const, np.array([[0.1, np.nan], [0.2, 0.3], [0.0, 0.1]]),
                rng.normal(size=(2, 3)), rng.normal(size=10)):
        try:
            stats.n_effective(bad)
        except stats.StatsError:
            continue
        raise AssertionError("degenerate input accepted")


def test_wilson_known_values():
    lo, hi = stats.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    lo, hi = stats.wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3
    lo, hi = stats.wilson(10, 10)
    assert abs(hi - 1.0) < 1e-9 and abs(lo - 0.7225) < 1e-3
    narrow, wide = stats.wilson(500, 1000), stats.wilson(50, 100)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_pbo_noise_near_half():
    vals = [stats.pbo_cscv(np.random.default_rng(s).normal(size=(160, 12)), 8)
            for s in range(12)]
    assert abs(np.mean(vals) - 0.5) < 0.1, vals
    assert all(0.0 <= v <= 1.0 for v in vals)


def test_pbo_real_edge_is_low():
    rng = np.random.default_rng(5)
    m = rng.normal(0, 0.01, size=(160, 12))
    m[:, 3] += 0.01  # one configuration with a persistent edge
    assert stats.pbo_cscv(m, 8) < 0.1


def test_pbo_edge_cases():
    assert stats.pbo_cscv(np.random.default_rng(6).normal(size=(100, 1))) is None
    for kw, shape in (({"n_blocks": 7}, (100, 3)), ({"n_blocks": 8}, (10, 3))):
        try:
            stats.pbo_cscv(np.random.default_rng(7).normal(size=shape), **kw)
        except stats.StatsError:
            continue
        raise AssertionError("expected StatsError")


def test_bootstrap_reproducible_and_seed_sensitive():
    r = _noise(8, 200)
    a = stats.block_bootstrap(r, n_resamples=200, block=5, seed=42)
    b = stats.block_bootstrap(r, n_resamples=200, block=5, seed=42)
    c = stats.block_bootstrap(r, n_resamples=200, block=5, seed=43)
    assert a == b
    assert a["mdd_median"] != c["mdd_median"]
    assert a["p_loss_exceeded"] is None


def test_bootstrap_respects_block_length():
    # A ramp makes blocks identifiable: inside a block, consecutive values step
    # by +1 (mod T). With block=1 steps are essentially random.
    t = 60
    ramp = np.arange(t, dtype=float)
    rng = np.random.default_rng(9)
    block = 6
    starts = rng.integers(0, t, math.ceil(t / block))
    idx = ((starts[:, None] + np.arange(block)[None, :]) % t).ravel()[:t]
    steps = np.diff(ramp[idx]) % t
    inside = [steps[i] for i in range(len(steps)) if (i + 1) % block != 0]
    assert all(s == 1 for s in inside)
    # Public function: long blocks preserve autocorrelation better than block=1.
    base = np.random.default_rng(10).normal(0, 0.01, 400)
    trending = np.convolve(base, np.ones(20) / 20, "same") + 0.0005  # smooth, autocorrelated
    d1 = stats.block_bootstrap(trending, n_resamples=300, block=1, seed=0)["mdd_median"]
    d40 = stats.block_bootstrap(trending, n_resamples=300, block=40, seed=0)["mdd_median"]
    assert d40 > d1


def test_bootstrap_loss_threshold():
    r = _noise(11, 200)
    none_hit = stats.block_bootstrap(r, n_resamples=100, block=5, seed=0, loss_threshold=0.5)
    assert none_hit["p_loss_exceeded"] == 0.0
    all_hit = stats.block_bootstrap(r, n_resamples=100, block=5, seed=0, loss_threshold=1e-9)
    assert all_hit["p_loss_exceeded"] > 0.99
    lo, hi = all_hit["p_loss_exceeded_wilson95"]
    assert lo <= all_hit["p_loss_exceeded"] <= hi


def test_bootstrap_errors():
    for kw in ({"returns": [0.01] * 5, "block": 5}, {"returns": [0.01, float("nan")] * 10}):
        try:
            stats.block_bootstrap(**kw)
        except stats.StatsError:
            continue
        raise AssertionError("expected StatsError")


def _raises(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except stats.StatsError:
        return
    raise AssertionError("expected StatsError")


def _ref_tau(r):
    """Independent re-computation: direct biased autocorrelations, explicit Geyer loop."""
    x = np.asarray(r, dtype=float) - np.mean(r)
    t = x.size
    rho = [float(np.dot(x[: t - k], x[k:]) / np.dot(x, x)) for k in range((t + 1) // 2)]
    total = 0.0
    for m in range(len(rho) // 2):
        pair = rho[2 * m] + rho[2 * m + 1]
        if m >= 1 and pair <= 2 * math.sqrt(2.0 / t):
            break
        total += pair
    return max(1.0, 2 * total - 1)


def _ar1(phi, n, seed):  # x_i = phi * x_(i-1) + e_i
    from scipy.signal import lfilter
    return lfilter([1.0], [1.0, -phi], np.random.default_rng(seed).normal(0, 0.01, n))


# ---- B2.28 autocorrelation time
def test_b2_28_autocorr_time():
    assert stats.TAU_IGNORE == 1.5 and "autocorr_time" in stats.__all__ and "TAU_IGNORE" in stats.__all__
    for seed in range(5):
        assert stats.autocorr_time(_noise(seed, 500)) < 1.5  # independent noise, fixed seeds
    assert 2.0 <= stats.autocorr_time(_ar1(0.5, 5000, 1)) <= 3.2
    blocky = np.repeat(np.tile([0.01, 0.01, 0.01, -0.01, -0.01], 4), 100)
    assert stats.autocorr_time(blocky) >= 50
    assert stats.autocorr_time(np.tile([0.01, -0.01], 200)) == 1.0  # negative correlation is never a gain
    assert stats.autocorr_time(_ar1(-0.6, 1000, 2)) == 1.0
    assert stats.autocorr_time([0.01] * 50) == 1.0  # flat
    for r in (_noise(3, 3), _noise(4, 4), _noise(5, 181), _ar1(0.8, 301, 6), blocky, np.arange(300) / 1e4,
              np.arange(10) / 1e3):  # the last: strong trend, short
        got = stats.autocorr_time(r)
        assert got >= 1.0 and abs(got - _ref_tau(r)) < 1e-9
    for bad in ([0.01, float("nan"), 0.02], [0.01, float("inf"), 0.0], [0.01, 0.02], [], np.zeros((5, 2))):
        _raises(stats.autocorr_time, bad)


# ---- B2.29 psr / dsr with an effective number of observations
def test_b2_29_psr_dsr_effective_n():
    from scipy.stats import norm
    r = _noise(6, 400) + 0.001
    ts = [0.01, 0.05, 0.03, -0.02]
    assert stats.psr(r) == stats.psr(r, n_obs=None) and stats.psr(r, 0.02) == stats.psr(r, 0.02, None)
    assert stats.dsr(r, 10, ts) == stats.dsr(r, 10, ts, n_obs=None)
    sr = r.mean() / r.std(ddof=1)
    z = (r - r.mean()) / r.std()
    skew, kurt = (z ** 3).mean(), (z ** 4).mean()
    den = math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr * sr)
    assert abs(stats.psr(r) - norm.cdf(sr * math.sqrt(399) / den)) < 1e-12
    for n in (3, 57.5, 100):
        assert abs(stats.psr(r, n_obs=n) - norm.cdf(sr * math.sqrt(n - 1) / den)) < 1e-12
    var = max(np.var(ts, ddof=1), 1 / 99.0)
    bench = stats.expected_max_sharpe(10, var)
    v, b, used = stats.dsr(r, 10, ts, n_obs=100)
    assert used == var and b == bench and abs(v - norm.cdf((sr - bench) * math.sqrt(99) / den)) < 1e-12
    assert stats.dsr(r, 1, (), n_obs=50)[0] == stats.psr(r, n_obs=50)
    for bad in (2.9, 0, -1, True, "5", float("nan"), float("inf")):
        _raises(stats.psr, r, n_obs=bad)
        _raises(stats.dsr, r, 5, ts, n_obs=bad)


# ---- B2.20 scale-relative flat check, log-equity drawdown, PBO scaling and ties
def test_b2_20_scale_relative_zero_variance():
    for val in (0.01, 0.03):
        flat = np.full(150, val)
        with np.errstate(all="ignore"):
            assert stats.sharpe(flat) == 0.0
            assert math.isnan(stats.psr(flat))
            assert math.isnan(stats.dsr(flat, 5)[0])
            boot = stats.block_bootstrap_sharpe(flat, n_resamples=50, block=5, seed=0)
            assert boot["low"] == 0.0 and boot["high"] == 0.0
    sample = _noise(7, 120) + 0.002
    assert math.isclose(stats.sharpe(sample * 1e-20), stats.sharpe(sample), rel_tol=1e-9)


def test_b2_20_log_equity_max_drawdown_no_overflow():
    r = np.tile([0.21, 0.23], 2000)
    r[3850] = -0.25
    with np.errstate(over="ignore", invalid="ignore"):
        assert math.isclose(stats.max_drawdown(r), 0.25, rel_tol=1e-9)
        boot = stats.block_bootstrap(r, n_resamples=20, block=5, seed=0)
        assert math.isfinite(boot["mdd_p95"]) and 0.0 <= boot["mdd_p95"] <= 1.0


def test_b2_20_pbo_scale_invariance():
    rng = np.random.default_rng(11)
    mat = np.column_stack([rng.normal(0.008, 0.05, 160), rng.normal(0.003, 0.02, 160),
                           rng.normal(0.001, 0.03, 160)])
    base = stats.pbo_cscv(mat)
    assert base is not None
    for factor in (1e-18, 1e-24, 1e6):
        assert math.isclose(stats.pbo_cscv(mat * factor), base, abs_tol=1e-12)
    # rescaling with in-sample Sharpe ties broken by return sum (above the documented 1e-11 floor)
    tie_base = np.tile([0.02, -0.005], 80)
    large = 2.0 * tie_base
    large[-20:] = np.tile([-0.01, -0.02], 10)
    weak = np.tile([0.005, -0.004], 80)
    tie_mat = np.column_stack([tie_base, large, weak])
    pbo_t, skip_t = stats.pbo_cscv_detail(tie_mat)
    for factor in (1e-11, 1e6):
        pbo_s, skip_s = stats.pbo_cscv_detail(tie_mat * factor)
        assert skip_s == skip_t and math.isclose(pbo_s, pbo_t, abs_tol=1e-12)
    # rescaling with equal-sum in-sample ties stays invariant down to 1e-18
    col_a = np.tile([0.015, -0.003], 80)
    col_b = col_a.copy()
    col_b[:20] -= 0.06
    col_c = np.tile([0.008, -0.004], 80)
    eq_mat = np.column_stack([col_a, col_b, col_c])
    pbo_e, skip_e = stats.pbo_cscv_detail(eq_mat)
    pbo_es, skip_es = stats.pbo_cscv_detail(eq_mat * 1e-18)
    assert skip_es == skip_e and math.isclose(pbo_es, pbo_e, abs_tol=1e-12)


def test_b2_20_pbo_tie_breaking_and_order_invariance():
    col_a = np.tile([0.015, -0.003], 80)
    col_b = col_a.copy()
    col_b[:20] -= 0.06
    col_c = np.tile([0.008, -0.004], 80)
    pbo_ab, skip_ab = stats.pbo_cscv_detail(np.column_stack([col_a, col_b, col_c]))
    pbo_ba, skip_ba = stats.pbo_cscv_detail(np.column_stack([col_b, col_a, col_c]))
    assert skip_ab == 35 and skip_ba == 35 and math.isclose(pbo_ab, pbo_ba, abs_tol=1e-12)
    base = np.tile([0.02, -0.005], 80)
    small = base.copy()
    large = 2.0 * base
    large[-20:] = np.tile([-0.01, -0.02], 10)
    pbo_sl, skip_sl = stats.pbo_cscv_detail(np.column_stack([small, large]))
    pbo_ls, skip_ls = stats.pbo_cscv_detail(np.column_stack([large, small]))
    assert (skip_sl == 0 and skip_ls == 0
            and math.isclose(pbo_sl, 1.0, abs_tol=1e-12)
            and math.isclose(pbo_ls, 1.0, abs_tol=1e-12))


# ---- B2.34 minimum track record length
def test_b2_34_min_trl_formula_and_round_trip():
    # hand calculation: SR 0.1 per period, normal shape (skew 0, raw kurtosis 3), 95%:
    # 1 + (1 + 0.5 * 0.01) * (1.6448536 / 0.1) ** 2 = 272.9071...
    z = 1.6448536269514722
    want = 1.0 + 1.005 * (z / 0.1) ** 2
    assert math.isclose(stats._min_trl_from_moments(0.1, 0.0, 3.0, 0.0, 0.95), want, rel_tol=1e-12)
    assert math.isclose(want, 272.90707, rel_tol=1e-6)
    # a benchmark halves the gap and quadruples the variance term's share: (z / 0.05) ** 2
    assert math.isclose(stats._min_trl_from_moments(0.1, 0.0, 3.0, 0.05, 0.95), 1.0 + 1.005 * (z / 0.05) ** 2)
    # negative skew and fat tails need a longer record
    assert stats._min_trl_from_moments(0.1, -1.0, 9.0, 0.0, 0.95) > want
    # independent re-computation from a series' own moments
    from scipy.stats import kurtosis, skew
    r = np.random.default_rng(4).standard_t(5, 800) * 0.01 + 0.0012
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    ref = 1.0 + (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2) * (z / sr) ** 2
    assert math.isclose(stats.min_trl(r), ref, rel_tol=1e-9)
    # round trip: PSR at exactly MinTRL observations equals prob
    for bench, prob in ((0.0, 0.95), (0.02, 0.95), (0.0, 0.99), (0.01, 0.80)):
        n = stats.min_trl(r, bench, prob)
        assert 3 <= n < math.inf
        assert math.isclose(stats.psr(r, bench, n_obs=n), prob, rel_tol=1e-9)
    # more observations than MinTRL <=> PSR above prob
    n = stats.min_trl(r)
    assert stats.psr(r, n_obs=n + 1) > 0.95 > stats.psr(r, n_obs=n - 1)


def test_b2_34_min_trl_edges():
    r = np.random.default_rng(5).normal(0.0, 0.01, 300)
    r = r - r.mean() - 0.0001  # Sharpe below 0
    assert stats.min_trl(r) == math.inf
    assert stats.min_trl(r - r.mean()) == math.inf  # Sharpe exactly 0, not above the benchmark
    up = np.random.default_rng(6).normal(0.002, 0.01, 300)
    assert stats.min_trl(up, benchmark_sharpe=10.0) == math.inf
    assert math.isnan(stats.min_trl([0.0] * 50))       # all zero returns
    assert math.isnan(stats.min_trl([0.003] * 50))     # constant returns
    assert math.isnan(stats.min_trl([0.01, 0.02]))     # too short
    for bad in ([], [0.01, float("nan"), 0.02], [0.01, float("inf"), 0.0]):
        with pytest.raises(stats.StatsError):
            stats.min_trl(bad)
    for prob in (0.0, 1.0, -0.1, 1.5, float("nan"), "0.95"):
        with pytest.raises(stats.StatsError):
            stats.min_trl(up, prob=prob)
    for bench in (float("nan"), float("inf"), None):
        with pytest.raises(stats.StatsError):
            stats.min_trl(up, benchmark_sharpe=bench)
    with pytest.raises(stats.StatsError):
        stats.min_trl(np.zeros((10, 2)) + np.arange(10)[:, None])


def test_b2_34_psr_unchanged_bit_for_bit():
    # psr now shares its moment code with min_trl; values equal the 0.4.0 formula exactly
    from scipy.stats import norm
    for seed in range(5):
        r = np.random.default_rng(seed).standard_t(4, 400) * 0.01 + 0.0005 * seed
        sr = float(r.mean() / r.std(ddof=1))
        zz = (r - r.mean()) / r.std(ddof=0)
        sk, ku = float((zz ** 3).mean()), float((zz ** 4).mean())
        denom = math.sqrt(max(1e-12, 1.0 - sk * sr + (ku - 1.0) / 4.0 * sr * sr))
        for bench, n_obs in ((0.0, None), (0.03, None), (0.0, 120.5)):
            t = r.size if n_obs is None else n_obs
            assert stats.psr(r, bench, n_obs) == float(norm.cdf((sr - bench) * math.sqrt(t - 1) / denom))


# ---- B2.35 CSCV detail: degradation and probability of loss
def test_b2_35_cscv_detail_matches_pbo_and_old_api():
    for seed in range(4):
        m = np.random.default_rng(seed).normal(0, 0.01, (240, 12))
        d = stats.cscv_detail(m)
        assert d["pbo"] == stats.pbo_cscv(m)
        assert (d["pbo"], d["skipped"]) == stats.pbo_cscv_detail(m)
        assert d["n_splits"] == 70 == len(d["logits"]) == len(d["is_sharpe"]) == len(d["oos_sharpe"])
        # PBO is the share of non-positive logits (omega <= 0.5)
        assert math.isclose(d["pbo"], np.mean(np.array(d["logits"]) <= 1e-15))
        assert d["prob_oos_loss"] == np.mean(np.array(d["oos_sharpe"]) < 0)
        # slope and R^2 equal an ordinary least-squares fit
        slope, icpt = np.polyfit(d["is_sharpe"], d["oos_sharpe"], 1)
        assert math.isclose(d["degradation_slope"], slope, rel_tol=1e-9, abs_tol=1e-12)
        r2 = np.corrcoef(d["is_sharpe"], d["oos_sharpe"])[0, 1] ** 2
        assert math.isclose(d["degradation_r2"], r2, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(d["oos_is_ratio"], np.mean(d["oos_sharpe"]) / np.mean(d["is_sharpe"]))
    # ties: the left-out count is the same as the old function's
    col = np.tile([0.02, -0.01], 80)
    tie = np.column_stack([col, col, np.tile([0.01, -0.012], 80)])
    d = stats.cscv_detail(tie)
    assert (d["pbo"], d["skipped"]) == stats.pbo_cscv_detail(tie)


def test_b2_35_cscv_noise_vs_edge():
    noise = np.random.default_rng(11).normal(0, 0.01, (400, 30))
    d = stats.cscv_detail(noise)
    assert 0.3 < d["prob_oos_loss"] < 0.8          # the noise winner loses out of sample about half the time
    assert d["degradation_slope"] <= 0.1
    assert d["oos_is_ratio"] < 0.5                  # most of the in-sample Sharpe is gone
    edge = noise.copy()
    edge[:, 7] += 0.004
    e = stats.cscv_detail(edge)
    assert e["prob_oos_loss"] < 0.05 and e["pbo"] < 0.1
    assert e["oos_is_ratio"] > 0.5
    # reproducible: no randomness inside
    assert stats.cscv_detail(edge) == e


def test_b2_35_cscv_detail_edges():
    one = stats.cscv_detail(np.random.default_rng(0).normal(0, 0.01, (100, 1)))
    assert one["pbo"] is None and one["skipped"] == 0 and one["logits"] == [] and one["prob_oos_loss"] is None
    same = np.tile(np.random.default_rng(1).normal(0, 0.01, (100, 1)), (1, 3))  # identical results
    d = stats.cscv_detail(same)
    assert d["pbo"] is None and d["skipped"] == 70 and d["n_splits"] == 0 and d["degradation_slope"] is None
    zero = np.zeros((64, 3))                                                      # all zero
    assert stats.cscv_detail(zero)["pbo"] is None
    for bad in (np.full((64, 3), np.nan), np.zeros(64), np.zeros((10, 3))):
        with pytest.raises(stats.StatsError):
            stats.cscv_detail(bad)
    # an in-sample winner with no spread across splits gives NaN slope, not an error
    flat_in = np.column_stack([np.tile([0.01, -0.01], 40), np.zeros(80) + 1e-9 * np.arange(80)])
    out = stats.cscv_detail(flat_in)
    assert out["n_splits"] + out["skipped"] == 70


# ---- B2.36 Reality Check and SPA
def _spa_cases():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, (365, 40))
    edge = noise.copy()
    edge[:, 3] += 0.003
    mixed = rng.normal(0, 0.01, (500, 5))
    mixed[:, 0] += 0.0012
    mixed[:, 1] -= 0.004
    return {"noise40": noise, "edge40": edge, "mixed5": mixed}


# Offline cross-check against arch 9.0 (arch.bootstrap.SPA, benchmark losses 0, model losses -returns,
# bootstrap="circular", block_size=5, reps=20000, seed=0), run once on a development machine; arch is
# not a dependency. Non-studentised (Reality Check, upper) p-values agree exactly (same random draws);
# for SPA, arch 9.0 (default nested=False) studentises with a kernel estimate of the long-run variance
# matched to the bootstrap, while this module uses the standard deviation over the resamples, so the
# SPA p-values differ a little.
ARCH_RC_UPPER = {"noise40": 0.98045, "edge40": 0.0162, "mixed5": 0.02115}
ARCH_SPA = {"noise40": (0.8975, 0.9659, 0.9729), "edge40": (0.0305, 0.0510, 0.0539),
            "mixed5": (0.0140, 0.0198, 0.0241)}  # lower, consistent, upper


def test_b2_36_spa_cross_check_with_arch():
    for name, m in _spa_cases().items():
        rc = stats.spa_test(m, n_resamples=20000, block=5, seed=0, method="rc")
        assert math.isclose(rc["p_value"], ARCH_RC_UPPER[name], abs_tol=1e-12), name
        spa = stats.spa_test(m, n_resamples=20000, block=5, seed=0)
        for ours, theirs in zip((spa["p_lower"], spa["p_value"], spa["p_upper"]), ARCH_SPA[name]):
            assert abs(ours - theirs) < 0.02, (name, ours, theirs)


def test_b2_36_spa_noise_edge_and_order():
    cases = _spa_cases()
    noise = stats.spa_test(cases["noise40"])
    assert noise["p_value"] > 0.10 and noise["n_results"] == 40 and noise["block"] == 5
    edge = stats.spa_test(cases["edge40"])
    assert edge["p_value"] < 0.05 and edge["best"] == 3
    for m in cases.values():
        d = stats.spa_test(m)
        assert d["p_lower"] <= d["p_value"] <= d["p_upper"]
        # statistic by hand: max(0, max_k sqrt(T) mean_k / omega_k)
        assert d["statistic"] >= 0.0
    # independent re-computation of the statistic and the consistent p-value
    m = cases["mixed5"]
    t, k = m.shape
    rng = np.random.default_rng(7)
    boot = np.empty((300, k))
    for b in range(300):
        starts = rng.integers(0, t, -(-t // 5))
        idx = ((starts[:, None] + np.arange(5)[None, :]) % t).ravel()[:t]
        boot[b] = m[idx].mean(0)
    mu = m.mean(0)
    omega = np.sqrt(t * ((boot - mu) ** 2).mean(0))
    tstat = np.sqrt(t) * mu / omega
    stat = max(0.0, tstat.max())
    keep = tstat >= -math.sqrt(2 * math.log(math.log(t)))
    sims = np.maximum(0.0, (np.sqrt(t) * (boot - np.where(keep, mu, 0.0)) / omega).max(1))
    got = stats.spa_test(m, n_resamples=300, block=5, seed=7)
    assert math.isclose(got["statistic"], stat, rel_tol=1e-12)
    assert got["p_value"] == float((sims >= stat).mean())
    # White's Reality Check is never below the SPA upper bound's non-studentised cousin by construction:
    rc = stats.spa_test(m, n_resamples=300, block=5, seed=7, method="rc")
    assert rc["p_lower"] == rc["p_value"] == rc["p_upper"]
    assert math.isclose(rc["statistic"], math.sqrt(t) * mu.max())


def test_b2_36_spa_reproducible_and_edges():
    m = _spa_cases()["mixed5"]
    assert stats.spa_test(m, seed=3) == stats.spa_test(m, seed=3)
    assert stats.spa_test(m, n_resamples=500, seed=3) != stats.spa_test(m, n_resamples=500, seed=4)
    # identical columns: no error, same answer as one of them
    col = m[:, :1]
    same = stats.spa_test(np.hstack([col, col, col]), n_resamples=500, seed=1)
    alone = stats.spa_test(col, n_resamples=500, seed=1)
    assert same["p_value"] == alone["p_value"]
    assert math.isclose(same["statistic"], alone["statistic"], rel_tol=1e-12)
    # all zero: nothing beats doing nothing, p = 1
    z = stats.spa_test(np.zeros((100, 4)), n_resamples=200)
    assert z["p_value"] == 1.0 and z["statistic"] == 0.0
    assert stats.spa_test(np.zeros((100, 4)), n_resamples=200, method="rc")["p_value"] == 1.0
    # a flat column next to real ones is ignored, not a division by zero
    mixed = np.column_stack([np.zeros(200), m[:200, 0]])
    assert stats.spa_test(mixed, n_resamples=200)["best"] == 1
    # 1-D input is one result
    assert stats.spa_test(m[:, 0], n_resamples=200)["n_results"] == 1
    # block=None follows the dependence: a block-repeated series gets long blocks
    dep = np.repeat(np.random.default_rng(2).normal(0, 0.01, (40, 2)), 10, axis=0)
    assert stats.spa_test(dep, n_resamples=50)["block"] >= 10
    assert stats.spa_test(m, n_resamples=50)["block"] == 5
    for bad, kw in ((np.full((50, 2), np.nan), {}), (np.zeros((9, 2)), {"block": 5}),
                    (np.zeros((2, 2)), {"block": 1}), (np.zeros((50, 2, 2)), {}), (m, {"method": "x"}),
                    (m, {"n_resamples": 0}), (m, {"block": 0}), (m, {"block": 2.5}), (m, {"n_resamples": True})):
        with pytest.raises(stats.StatsError):
            stats.spa_test(bad, **kw)


def test_b2_36_spa_runtime_bound():
    import time
    m = np.random.default_rng(0).normal(0, 0.01, (365, 40))
    start = time.perf_counter()
    stats.spa_test(m)
    assert time.perf_counter() - start < 5.0  # about 0.05 s on a laptop; a web request must not time out


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", name, repr(exc))
    print("%d passed, %d failed" % (len(tests) - failed, failed))
    sys.exit(1 if failed else 0)
