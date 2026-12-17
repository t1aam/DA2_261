"""Kiểm định thống kê (app/backtest/stats.py): ví dụ số, tính chất lý thuyết, kích thước kiểm định."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, norm

from app.backtest import experiments as E
from app.backtest import stats as S


def _pair(T, rho, mu=(0.1, 0.05), seed=1):
    z = np.random.default_rng(seed).standard_normal((T, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    return z[:, 0] + mu[0], z[:, 1] + mu[1]


def test_dsr_example_a_from_research():
    """Ví dụ A: T=60, SR năm 1,5 → theo tháng, skew −1, kurt 6, N=100, √V=0,15 → DSR ≈ 0,624 (±0,003)."""
    out = S.dsr_from_moments(1.5 / np.sqrt(12), 60, -1.0, 6.0, 100, 0.15 ** 2)
    assert out["sr0"] == pytest.approx(0.3797, abs=1e-3)
    assert out["dsr"] == pytest.approx(0.624, abs=0.003)


def test_dsr_example_b_self_computed():
    out = S.dsr_from_moments(2.5 / np.sqrt(250), 1250, -3.0, 10.0, 100, 0.5 / 250)
    assert out["dsr"] == pytest.approx(0.900, abs=0.003)


def test_psr_properties_and_pearson_kurtosis():
    """PSR(SR̂)=0,5; chuẩn i.i.d. → mẫu số √(1+SR²/2); kurtosis dùng Pearson (không phải excess)."""
    assert S.psr_from_moments(0.1, 500, 0.0, 3.0, sr_star=0.1) == pytest.approx(0.5)
    assert S.psr_from_moments(0.1, 500, 0.0, 3.0) == pytest.approx(norm.cdf(0.1 * np.sqrt(499) / np.sqrt(1 + 0.005)))
    r = np.random.default_rng(0).standard_t(5, 3000) * 0.01 + 0.0005
    sr = r.mean() / r.std(ddof=1)
    k = kurtosis(r, fisher=False)
    assert k > 3.5
    assert S.psr(r) == pytest.approx(norm.cdf(sr * np.sqrt(2999) / np.sqrt(1 - S.skew(r) * sr + (k - 1) / 4 * sr ** 2)))


def test_dsr_decreases_with_n_and_edge_cases():
    r = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    d = [S.dsr(r, np.random.default_rng(1).normal(0, 0.05, n))["dsr"] for n in (2, 10, 100)]
    assert d[0] > d[1] > d[2]
    assert S.dsr(r, [0.1])["dsr"] == S.psr(r)
    with pytest.raises(ValueError):
        S.expected_max_sr(1, 0.1)


def test_topsis_example_from_research():
    df = pd.DataFrame({"sharpe": [3.0, 4.0, 0.0], "mdd": [3.0, 0.0, 4.0]})
    c = E.topsis(df, {"sharpe": True, "mdd": False}, {"sharpe": 0.6, "mdd": 0.4})
    assert c.to_numpy() == pytest.approx([0.57884, 1.0, 0.0], abs=1e-5)


def test_lw_variance_matches_iid_delta_method():
    """T=1e5 chuẩn i.i.d.: g'Ψg (Ψ = hiệp phương sai mẫu) và HAC prewhitened khớp công thức delta-method."""
    T, rho = 100_000, 0.5
    r1, r2 = _pair(T, rho)
    sr1, sr2 = 0.1, 0.05
    theory = 2 * (1 - rho) + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2 * sr1 * sr2 * rho ** 2)
    mu, ga = S._moments(r1, r2)
    _, g = S._delta_grad(mu, ga)
    V = S._vmat(r1, r2)
    assert g @ (V.T @ V / T) @ g == pytest.approx(theory, rel=0.02)
    for pw in (True, False):
        se = S.sharpe_diff_hac(r1, r2, prewhiten=pw)["se"]
        assert se ** 2 * T == pytest.approx(theory, rel=0.05)


def test_lw_identical_series_zero_difference_p_one():
    r = np.random.default_rng(0).normal(0.001, 0.01, 500)
    h = S.sharpe_diff_hac(r, r.copy())
    b = S.sharpe_diff_boot(r, r.copy(), M=99)
    assert h["delta"] == 0 and h["p"] == 1.0 and h["note"]
    assert b["delta"] == 0 and b["p"] == 1.0


def test_lw_detects_real_difference_and_is_reproducible():
    r1, r2 = _pair(1500, 0.3, mu=(0.15, 0.0))
    a = S.sharpe_diff_boot(r1, r2, b=3, M=499, seed=7)
    assert a["p"] < 0.01 and a["p_hac"] < 0.01 and a["delta"] > 0
    assert S.sharpe_diff_boot(r1, r2, b=3, M=499, seed=7)["p"] == a["p"]


def test_lw_input_validation():
    with pytest.raises(ValueError):
        S.sharpe_diff_hac(np.ones(30), np.ones(29))
    with pytest.raises(ValueError):
        S.sharpe_diff_hac(np.ones(5), np.ones(5))


def test_lw_size_near_five_percent():
    """H0 đúng (hai chuỗi độc lập cùng phân phối), T=500, 400 lần, M=199 (~3 s): tỉ lệ bác bỏ ở 5% nằm trong [0,03; 0,08]."""
    rng = np.random.default_rng(123)
    rej_b = rej_h = 0
    n = 400
    for i in range(n):
        x = rng.standard_t(6, (500, 2)) * 0.01 + 0.0004
        res = S.sharpe_diff_boot(x[:, 0], x[:, 1], b=1, M=199, seed=i)
        rej_b += res["p"] <= 0.05
        rej_h += res["p_hac"] <= 0.05
    assert 0.03 <= rej_b / n <= 0.08, rej_b / n
    assert 0.03 <= rej_h / n <= 0.09, rej_h / n


def test_lw_size_smoke():
    """Phiên bản nhỏ của phép thử kích thước (nhanh): 120 lần, tỉ lệ bác bỏ không phình (< 0,15)."""
    rng = np.random.default_rng(5)
    rej = sum(S.sharpe_diff_boot(x[:, 0], x[:, 1], b=1, M=99, seed=i)["p"] <= 0.05
              for i, x in enumerate(rng.normal(0.0005, 0.01, (500, 2)) for _ in range(120)))
    assert rej / 120 < 0.15


def test_block_length_iid_small_ar1_large():
    rng = np.random.default_rng(0)
    iid = rng.normal(0.0005, 0.01, 2000)
    ar = np.zeros(2000)
    e = rng.standard_normal(2000)
    for t in range(1, 2000):
        ar[t] = 0.5 * ar[t - 1] + e[t]
    assert S.optimal_block_length(iid)[0] < 3.5
    assert S.optimal_block_length(ar)[0] > 2 * S.optimal_block_length(iid)[0]
    with pytest.raises(ValueError):
        S.optimal_block_length(np.ones(5))


def test_stationary_indices_range_and_mean_block():
    T, b = 5000, 8.0
    idx = S.stationary_bootstrap_indices(T, b, np.random.default_rng(0), n=20)
    assert idx.min() >= 0 and idx.max() < T and idx.shape == (20, T)
    breaks = (np.diff(idx, axis=1) != 1) & (np.diff(idx, axis=1) != -(T - 1))
    assert (T / (breaks.sum() / 20 + 1)) == pytest.approx(b, rel=0.15)


def test_sharpe_ci_iid_width_and_seed():
    r = np.random.default_rng(3).normal(0.0005, 0.01, 2000)
    lo, hi, b = S.sharpe_ci_bootstrap(r, B=2000, seed=1)
    sr = r.mean() / r.std(ddof=1)
    assert lo < sr < hi
    assert hi - lo == pytest.approx(2 * 1.96 * np.sqrt((1 + sr ** 2 / 2) / 2000), rel=0.12)
    assert S.sharpe_ci_bootstrap(r, B=2000, seed=1) == (lo, hi, b)
