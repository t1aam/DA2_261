"""Test app/backtest/midterm.py trên NAV tổng hợp (không cần file DB thật)."""
import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from app.backtest import experiments as E
from app.backtest import midterm as MT


def _panel(n=900, seed=1, start="2020-06-01"):
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    r = pd.DataFrame(rng.normal([0.0004, 0.0002, 0.0003], 0.01, (n, 3)), index=idx, columns=["A", "B5", "B0"])
    nav = 1e9 * (1 + r).cumprod()
    cost = pd.DataFrame(0.0, index=idx, columns=nav.columns)
    cost.iloc[::20] = nav.iloc[::20] * 0.002
    turnover = pd.DataFrame(0.0, index=idx, columns=nav.columns)
    turnover.iloc[::20] = 0.3
    return nav, turnover, cost


def test_split_boundaries():
    nav, to, cost = _panel()
    pm = MT.split_metrics(nav, to, cost)
    n_is = int((nav.index <= pd.Timestamp(MT.IS_END)).sum())
    n_oos = int((nav.index >= pd.Timestamp(MT.OOS_START)).sum())
    assert pm.loc[("trong mẫu", "A"), "ann_return"] == pytest.approx((nav["A"].iloc[n_is - 1] / nav["A"].iloc[0]) ** (252 / (n_is - 1)) - 1)
    base = nav["A"][nav.index <= pd.Timestamp(MT.IS_END)].iloc[-1]
    assert pm.loc[("ngoài mẫu", "A"), "ann_return"] == pytest.approx((nav["A"].iloc[-1] / base) ** (252 / n_oos) - 1)


def test_split_no_turnover_is_nan():
    nav, to, cost = _panel()
    to["B0"], cost["B0"] = np.nan, np.nan
    pm = MT.split_metrics(nav, to, cost)
    assert pm.xs("B0", level="strategy")["turnover_annual"].isna().all()
    assert pm.xs("A", level="strategy")["turnover_annual"].notna().all()


def test_regime_labels_use_only_past():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2019-01-01", periods=400)
    close = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.012, 400))), index=idx)
    full = MT.regime_labels(close)
    cut = 250
    trunc = MT.regime_labels(close.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], trunc)
    shocked = close.copy()
    shocked.iloc[cut:] *= 3.0
    pd.testing.assert_frame_equal(MT.regime_labels(shocked).iloc[:cut], full.iloc[:cut])
    assert full["trend"].iloc[:MT.MOM_WIN].isna().all() and full["trend"].iloc[MT.MOM_WIN:].notna().all()
    lab = MT.return_regimes(full, idx[1:])
    assert (lab["trend"].iloc[MT.MOM_WIN:].to_numpy() == full["trend"].iloc[MT.MOM_WIN:-1].to_numpy()).all()


def test_regime_thresholds():
    idx = pd.bdate_range("2020-01-01", periods=70)
    close = pd.Series(100.0, index=idx)
    close.iloc[-1] = 106.0
    close.iloc[-2] = 94.0
    close.iloc[-3] = 103.0
    lab = MT.regime_labels(close)["trend"]
    assert list(lab.iloc[-3:]) == ["Đi ngang", "Giảm", "Tăng"]


def test_cost_k1_reproduces_nav():
    nav, _, cost = _panel()
    for s in nav:
        np.testing.assert_allclose(MT.cost_adjusted_nav(nav[s], cost[s], 1.0), nav[s], rtol=1e-12)
    zero = MT.cost_adjusted_nav(nav["A"], cost["A"], 0.0)
    assert (zero >= nav["A"] * (1 - 1e-12)).all() and zero.iloc[-1] > nav["A"].iloc[-1]


def test_break_even_monotone():
    nav, _, cost = _panel()
    cost["B5"] = 0.0
    k, _ = MT.break_even(nav, cost, "A", "B5")
    if 0 < k < np.inf:
        f = (lambda kk: MT._sharpe(MT.cost_adjusted_nav(nav["A"], cost["A"], kk)) - MT._sharpe(nav["B5"]))
        assert abs(f(k)) < 1e-6


def test_dirichlet_ranks_sum():
    df = pd.DataFrame(np.random.default_rng(0).random((5, len(E.CRITERIA))), index=list("abcde"), columns=list(E.CRITERIA))
    df.loc["e"] = df.loc["d"]
    ranks, tab = MT.dirichlet_ranks(df, E.CRITERIA, n=300, seed=1)
    np.testing.assert_allclose(ranks.sum(1), 5 * 6 / 2)
    assert tab["top1_share"].sum() == pytest.approx(1.0)
    assert tab.loc["d", "mean_rank"] == pytest.approx(tab.loc["e", "mean_rank"])
    _, tab2 = MT.dirichlet_ranks(df, E.CRITERIA, n=300, seed=1)
    pd.testing.assert_frame_equal(tab, tab2)


def test_pareto_toy():
    df = pd.DataFrame({"sharpe": [1.0, 0.8, 0.9, 0.5, 1.0], "mdd": [0.3, 0.2, 0.35, 0.4, 0.3], "turnover": [1.0, 1.0, 0.5, 2.0, 1.2]},
                      index=["a", "b", "c", "d", "e"])
    f = MT.pareto_front(df, ("sharpe",), ("mdd", "turnover"))
    assert f.to_dict() == {"a": True, "b": True, "c": True, "d": False, "e": False}


def test_bootstrap_sharpe_shape_and_ref():
    nav, _, _ = _panel()
    t = MT.bootstrap_sharpe(nav, "B5", b=20, B=200, seed=0)
    assert (t["lo"] <= t["sharpe"]).all() and (t["sharpe"] <= t["hi"]).all()
    assert np.isnan(t.loc["B5", "p_gt_ref"]) and 0 <= t.loc["A", "p_gt_ref"] <= 1


def test_loaders_tmp_duckdb():
    nav, to, cost = _panel(n=30)
    c = duckdb.connect(":memory:")
    c.execute("CREATE SCHEMA dss")
    c.execute("CREATE TABLE dss.runs (run_id VARCHAR, mode VARCHAR, created_at TIMESTAMP, config JSON)")
    c.execute("CREATE TABLE dss.backtest_results (run_id VARCHAR, strategy VARCHAR, date DATE, nav DOUBLE, turnover DOUBLE, cost DOUBLE)")
    c.execute("CREATE TABLE dss.backtest_metrics (run_id VARCHAR, strategy VARCHAR, metrics JSON)")
    c.execute("CREATE TABLE dss.experiment_results (run_id VARCHAR, kind VARCHAR, cell VARCHAR, strategy VARCHAR, period VARCHAR, metrics JSON)")
    hist = json.dumps({"backtest": {"universe": "historical"}})
    for rid, t, cfg in (("baseline_old", "2026-01-01", "{}"), ("baseline_new", "2026-01-02", hist), ("horizon_x", "2026-01-03", hist)):
        c.execute("INSERT INTO dss.runs VALUES (?, 'backtest', ?, ?)", [rid, t, cfg])
        for s in ("B0", "B5"):
            c.executemany("INSERT INTO dss.backtest_results VALUES (?, ?, ?, ?, ?, ?)",
                          [(rid, s, d.date(), float(nav.loc[d, s]), float(to.loc[d, s]), float(cost.loc[d, s])) for d in nav.index])
            c.execute("INSERT INTO dss.backtest_metrics VALUES (?, ?, ?)", [rid, s, json.dumps({"performance": {"sharpe": 1.0}, "extended": {}})])
    runs = MT.runs_by_universe(c)
    assert runs == {"current": {"B0": "baseline_old", "B5": "baseline_old"}, "historical": {"B0": "baseline_new", "B5": "baseline_new"}}
    n, _t, _k, full =MT.load_panel(c, runs["historical"])
    np.testing.assert_allclose(n["B0"].to_numpy(), nav["B0"].to_numpy())
    assert list(full.index) == ["B0", "B5"]
