"""Test hàm thuần của app/backtest/error_analysis.py trên dữ liệu giả (không đọc DB)."""
import numpy as np
import pandas as pd
import pytest

from app.backtest import error_analysis as EA
from app.backtest import metrics as M

DATES = pd.bdate_range("2020-01-01", periods=40)


def _prices():
    return pd.DataFrame({"A": 100 * 1.01 ** np.arange(40), "B": 100 * 0.99 ** np.arange(40)}, index=DATES)


def _views():
    d = DATES[0]
    return pd.DataFrame({"rebalance_date": [d, d, DATES[30]], "ticker": ["A", "B", "A"], "q": [0.1, 0.1, 0.1],
                         "omega": [0.01, 0.01, 0.01], "skill": [0.2, 0.2, 0.2], "kept": [True, True, True]})


def test_view_frame_drops_rows_without_future_price_and_computes_y():
    f = EA.view_frame(_views(), _prices(), 20)
    assert len(f) == 2
    y = dict(zip(f.ticker, f.y, strict=True))
    assert y["A"] == pytest.approx(20 * np.log(1.01)) and y["B"] == pytest.approx(20 * np.log(0.99))
    assert set(f.year) == {2020}


def test_score_matches_metrics_forecast_quality_on_kept_only():
    rng = np.random.default_rng(0)
    n, rows, recs = 8, [], []
    for k in range(6):
        q, y = rng.normal(size=n), rng.normal(size=n)
        kept = rng.random(n) < 0.5
        om = np.where(kept, 0.5, np.inf)
        recs.append({"q": q, "y": y, "kept": kept, "sigma": np.sqrt(om)})
        rows += [{"rebalance_date": DATES[k], "ticker": f"T{i}", "q": q[i], "omega": om[i], "skill": 0.1, "kept": bool(kept[i]), "y": y[i]}
                 for i in range(n)]
    s, ref = EA.score(pd.DataFrame(rows)), M.forecast_quality(recs)
    assert s["hit_rate"] == pytest.approx(ref["hit_rate"])
    assert s["ic"] == pytest.approx(ref["ic_spearman"])
    assert s["kept_rate"] == pytest.approx(ref["kept_rate"])
    assert s["coverage90"] == pytest.approx(ref["coverage90"])
    assert s["n_kept"] == ref["n_obs"]


def test_forecast_by_groups_and_ticker_errors_sorted_worst_first():
    f = EA.view_frame(_views().iloc[:2], _prices(), 20)
    f.loc[f.ticker == "A", "q"] = -0.1
    f.loc[f.ticker == "B", "q"] = -0.1
    t = EA.ticker_errors(f, min_n=1)
    assert t.index[0] == "A" and t.loc["A", "hit_rate"] == 0 and t.loc["B", "hit_rate"] == 1
    assert EA.forecast_by(f, "year").loc[2020, "n_kept"] == 2


def test_regime_labels_uses_only_past_and_thresholds():
    idx = pd.Series(100 * np.exp(np.r_[np.linspace(0, 0.3, 70), np.linspace(0.3, -0.3, 70)]), index=pd.bdate_range("2020-01-01", periods=140))
    r = EA.regime_labels(idx, idx.index[[10, 69, 139]])
    assert pd.isna(r.trend.iloc[0])
    assert r.trend.iloc[1] == "Tăng" and r.trend.iloc[2] == "Giảm"
    assert r.vol.iloc[1] in ("Cao", "Thấp")
    cut = EA.regime_labels(idx.iloc[:70], idx.index[[69]])
    assert cut.trend.iloc[0] == r.trend.iloc[1] and cut.ret60.iloc[0] == pytest.approx(r.ret60.iloc[1])


def test_drawdown_episodes_depth_order_and_recovery():
    nav = pd.Series([100, 90, 80, 100, 110, 99, 88, 95], index=pd.bdate_range("2020-01-01", periods=8))
    e = EA.drawdown_episodes(nav, 3)
    assert [round(x["depth"], 3) for x in e] == [-0.2, -0.2]
    assert e[0]["peak"] == nav.index[0] and e[0]["trough"] == nav.index[2] and e[0]["recovered"]
    assert e[1]["peak"] == nav.index[4] and e[1]["trough"] == nav.index[6] and not e[1]["recovered"] and e[1]["end"] is None
    assert len(EA.drawdown_episodes(nav, 1)) == 1
    assert EA.drawdown_episodes(pd.Series([1.0, 2.0, 3.0]), 3) == []


def test_weights_and_contributions_attribute_loss_to_held_ticker():
    px = pd.DataFrame({"A": [100.0, 100, 100, 90, 81, 81], "B": [100.0, 100, 100, 100, 100, 110]}, index=pd.bdate_range("2020-01-01", periods=6))
    w = EA.weights_by_day([px.index[0]], [[0.5, 0.0]], [["A", "B"]], px.index)
    assert w.iloc[:2].sum().sum() == 0 and w.iloc[2, 0] == 0.5
    c, tot = EA.contributions(w, px, px.index[2], px.index[4])
    assert c.index[0] == "A" and c["A"] == pytest.approx(0.5 * (-0.1 - 0.1)) and c["B"] == 0
    assert tot == pytest.approx(-0.1)
    sec = EA.by_sector(c, {"A": "NH", "B": "TP"})
    assert sec["NH"] == pytest.approx(c["A"])


def test_rule_stats_counts_events_moc_and_blocked_candidates():
    ev = pd.DataFrame({"date": ["d1", "d1", "d2", "d2"], "rule_id": ["R05", "R05", "R05", "R10"],
                       "severity": ["hard", "hard", "hard", "soft"], "candidate": ["HOLD", "HOLD", "HOLD", "MIN_VAR"]})
    cd = pd.DataFrame({"date": ["d1", "d2", "d1", "d2"], "name": ["HOLD", "HOLD", "MIN_VAR", "MIN_VAR"], "passed": [False, False, True, True]})
    rs, bl = EA.rule_stats(ev, cd, 2)
    r05 = rs.set_index("rule_id").loc["R05"]
    assert r05.su_kien == 3 and r05.moc == 2 and r05.ty_le_moc == 1.0
    assert bl.loc["HOLD", "moc_bi_chan"] == 2 and bl.loc["MIN_VAR", "moc_bi_chan"] == 0
    assert EA.hard_block_by_rule(ev).moc.tolist() == [2]


def _rec(date, rule, act, pf_choice, U, status="PASS", portfolio=None, in_sample=False):
    return {"date": date, "status": status, "rule_portfolio": rule, "portfolio": portfolio or rule, "in_sample": in_sample, "U": U,
            "answers": {"Q_ACTION": {"choice": act}, "Q_PORTFOLIO": {"choice": pf_choice}}}


def test_divergences_win_loss_tie_and_skips_unlabeled_and_blocked():
    recs = [_rec("2022-01-03", "MIN_VAR", "REBALANCE", "BALANCED", {"MIN_VAR": 0.0, "BALANCED": 0.02}),
            _rec("2022-02-03", "MIN_VAR", "HOLD", "MIN_VAR", {"MIN_VAR": 0.01, "HOLD": -0.01}),
            _rec("2022-03-03", "MIN_VAR", "REVIEW", "BALANCED", {"MIN_VAR": 0.0}),
            _rec("2022-04-03", "MIN_VAR", "HOLD", "MIN_VAR", {}),
            _rec("2022-05-03", "MIN_VAR", "HOLD", "MIN_VAR", {"MIN_VAR": 0.0, "HOLD": 0.0}, status="BLOCKED")]
    _, s = EA.divergences(recs)
    assert (s["n_lech"], s["thang"], s["thua"], s["hoa"]) == (2, 1, 1, 0)
    assert s["dU_tong"] == pytest.approx(0.02 - 0.02)
    recs2 = [_rec("2022-01-03", "MIN_VAR", "HOLD", "MIN_VAR", {"MIN_VAR": 0.0, "BALANCED": 0.03}, portfolio="BALANCED")]
    assert EA.divergences(recs2, actual=True)[1]["thang"] == 1
    assert EA.divergences([], False)[1]["n_lech"] == 0


def test_choice_by_regime_crosstab():
    regimes = pd.DataFrame({"trend": ["Tăng", "Giảm", "Tăng"]}, index=pd.to_datetime(["2022-01-03", "2022-02-03", "2022-03-03"]))
    recs = [_rec("2022-01-03", "X", "HOLD", "MIN_VAR", {}), _rec("2022-02-03", "X", "HOLD", "MIN_VAR", {}),
            _rec("2022-03-03", "X", "HOLD", "BALANCED", {}), {**_rec("2022-03-03", "X", "HOLD", "Z", {}), "answers": None}]
    m = EA.choice_by_regime(recs, regimes)
    assert list(m.columns) == ["Giảm", "Tăng"] and m.loc["MIN_VAR", "Tăng"] == 1 and m.loc["MIN_VAR", "Giảm"] == 1 and m.loc["BALANCED", "Tăng"] == 1
    assert EA.choice_by_regime([], regimes).empty


def test_qrisk_by_vol_terciles_increasing_when_aligned():
    recs = [{"answers": {"Q_RISK": {"score": float(i)}}, "realized_vol": 0.1 + 0.01 * i} for i in range(12)]
    t = EA.qrisk_by_vol(recs)
    assert t.q_risk_tb.is_monotonic_increasing and t.n.sum() == 12
    assert EA.qrisk_by_vol(recs[:3]).empty


def test_call_status_counts_unavailable_separately():
    calls = pd.DataFrame({"run_id": ["r", "r", "r_neterr"], "status": ["OK", "OK", "JEV_UNAVAILABLE"], "cache_hit": [False, True, False]})
    t = EA.call_status(calls).set_index(["run_id", "status", "cache_hit"]).so_loi_goi
    assert t[("r_neterr", "JEV_UNAVAILABLE", False)] == 1 and t.sum() == 3


def test_qp_fallback_rate_parses_log_lines():
    from scripts.run_error_analysis import qp_fallback_rate
    lines = ["2026 QP fallback: 4/5 phương án", "rác", "2026 QP fallback: 0/5 phương án"]
    assert qp_fallback_rate(lines) == (2, 4, 10)
    assert qp_fallback_rate([]) == (0, 0, 0)
