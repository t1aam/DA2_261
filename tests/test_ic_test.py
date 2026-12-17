"""Kiểm định IC — sai số chuẩn Newey–West tính tay, IC chỉ trên view được giữ, lợi suất thực hiện đúng H phiên sau mốc."""
import numpy as np
import pandas as pd
import pytest

from app.backtest import ic_test as IT


def test_nw_lag0_is_iid_and_bartlett_by_hand():
    x = np.array([0.1, -0.05, 0.2, 0.0, 0.15, -0.1])
    r0 = IT.nw_tstat(x, lags=0)
    assert r0["se"] == pytest.approx(np.std(x, ddof=0) / np.sqrt(len(x)))
    e = x - x.mean()
    n = len(x)
    lr = e @ e / n + 2 * (1 - 1 / 3) * (e[1:] @ e[:-1]) / n + 2 * (1 - 2 / 3) * (e[2:] @ e[:-2]) / n
    r2 = IT.nw_tstat(x, lags=2)
    assert r2["se"] == pytest.approx(np.sqrt(lr / n))
    assert r2["t"] == pytest.approx(x.mean() / r2["se"]) and 0 <= r2["p"] <= 1 and r2["n"] == n


def make(H=5, n_days=60, tick=("A", "B", "C", "D", "E"), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n_days)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_days, len(tick))), axis=0)), index=idx, columns=list(tick))
    return px, idx


def view(q, kept, tick=("A", "B", "C", "D", "E")):
    return pd.DataFrame({"q": q, "omega": 1.0, "skill": 0.1, "kept": kept}, index=list(tick))


def test_ic_uses_kept_only_and_exact_horizon():
    H = 5
    px, idx = make(H)
    d = idx[10]
    y = np.log(px.iloc[10 + H] / px.iloc[10]).to_numpy()
    views = {d: view(y, [True] * 5), idx[20]: view(-np.log(px.iloc[20 + H] / px.iloc[20]).to_numpy(), [True] * 5)}
    s = IT.ic_series(views, px, H)
    assert s[d] == pytest.approx(1.0) and s[idx[20]] == pytest.approx(-1.0)
    px2 = px.copy()
    px2.iloc[10 + H + 1:] *= 3.0
    px2.iloc[11:10 + H] *= 0.5
    assert IT.ic_series({d: views[d]}, px2, H)[d] == pytest.approx(1.0)
    noisy = y.copy()
    noisy[[3, 4]] = [10.0, -10.0]
    assert IT.ic_series({d: view(noisy, [True, True, True, False, False])}, px, H)[d] == pytest.approx(1.0)


def test_dates_without_full_horizon_or_too_few_kept_are_dropped():
    H = 5
    px, idx = make(H)
    late = idx[len(idx) - 3]
    few = idx[10]
    s = IT.ic_series({late: view([1, 2, 3, 4, 5], [True] * 5), few: view([1, 2, 3, 4, 5], [True, True, False, False, False])}, px, H)
    assert s.empty
