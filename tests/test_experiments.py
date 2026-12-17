"""Gói thực nghiệm: replay view đã lưu tái tạo NAV run gốc (kiểm chứng chính), TOPSIS và chỉ số theo giai đoạn khớp tính tay.
Dữ liệu tổng hợp, DuckDB tạm; không gọi Jev, không huấn luyện mạng."""
import json

import numpy as np
import pandas as pd
import pytest
from test_backtest import bt_settings, fake_model_factory, seed_db

from app.backtest import experiments as E
from app.backtest.backtest import run_backtest
from app.db import engine, migrate


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "e.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


CELL = {**E.BASE, "w_max": 0.4, "g_max": 0.8}


@pytest.fixture
def orig(conn):
    """Run 'orig' với mô hình giả (B3 + R), view được ghi vào model.views như run thật."""
    seed_db(conn)
    r = run_backtest({"B3": fake_model_factory([])}, strategies=["B3", "R"], settings=bt_settings(), run_id="orig", conn=conn)
    return conn, r


def test_replay_base_config_reproduces_original_nav(orig):
    """Replay view đã lưu với cấu hình gốc phải cho NAV B3 và R giống run gốc (sai số ≤ TOL), kể cả qua run_cell."""
    conn, r = orig
    v = E.load_views(conn, "orig", "B3")
    assert len(v) == len(r.rebalance_dates)
    _, res = E.run_cell(conn, CELL, {"B3": v, "B4": v}, "cell", base=bt_settings())
    for s in ("B3", "R"):
        assert E.max_rel_diff(res[s].nav[s], r.nav[s]) <= E.TOL
    assert E.max_rel_diff(res["B3"].nav["B3"], r.nav["B3"]) == pytest.approx(0.0, abs=1e-12)


def test_replay_changed_parameter_changes_nav(orig):
    """Đổi phí thì NAV khác run gốc (replay không trả kết quả cố định)."""
    conn, r = orig
    v = E.load_views(conn, "orig", "B3")
    _, res = E.run_cell(conn, {**CELL, "fee": 0.0035}, {"B3": v, "B4": v}, "cell2", base=bt_settings())
    assert E.max_rel_diff(res["B3"].nav["B3"], r.nav["B3"]) > 1e-6
    assert res["B3"].nav["B3"].iloc[-1] < r.nav["B3"].iloc[-1]


def test_missing_views_stops_instead_of_retraining(conn):
    with pytest.raises(ValueError, match="KHÔNG tự huấn luyện lại"):
        E.load_views(conn, "khong_co_run", "B3")


def test_s_min_filter_and_omega_source(orig):
    """S_min lọc theo S_i đã lưu; Ω thay thế = τ·H·Var_i từ lợi suất ≤ ngày mốc."""
    conn, r = orig
    v = E.load_views(conn, "orig", "B3")
    day = r.rebalance_dates[0]
    ret = conn.execute("SELECT * FROM model.returns_daily WHERE date <= ?", [day.date()]).df().pivot(
        index="date", columns="ticker", values="ret")
    ret.index = pd.to_datetime(ret.index)
    base = E.replay_class("B3", v, tau=0.05)().predict(ret, day)
    assert base.kept.sum() == 4 and np.allclose(base.skill, np.linspace(-0.1, 0.3, 6))
    hi = E.replay_class("B3", v, tau=0.05, s_min=0.2)().predict(ret, day)
    assert hi.kept.sum() == 2 and (hi.skill[hi.kept] > 0.2).all() and np.isinf(hi.omega[~hi.kept]).all()
    hl = E.replay_class("B3", v, tau=0.05, omega="tauPSigmaP", train_start="2015-01-01")().predict(ret, day)
    assert np.allclose(hl.omega[hl.kept], 0.05 * 20 * ret.var(ddof=1).to_numpy()[hl.kept])
    assert E.kept_per_rebalance(v, 0.0) == 4 and E.kept_per_rebalance(v, 0.2) == 2


def test_topsis_matches_hand_example():
    """c1 lợi (3, 4, 0), c2 hại (6, 0, 8); chuẩn hoá vectơ → (.6,.8,0), (.6,0,.8); trọng số .5 → ideal (.4, 0) = B, anti (0, .4) = C.
    A: d⁺ = d⁻ = √0,1 → C = 0,5; B: d⁺ = 0 → 1; C: d⁻ = 0 → 0."""
    df = pd.DataFrame({"c1": [3.0, 4.0, 0.0], "c2": [6.0, 0.0, 8.0]}, index=list("ABC"))
    c = E.topsis(df, {"c1": True, "c2": False})
    assert c.to_dict() == pytest.approx({"A": 0.5, "B": 1.0, "C": 0.0})
    w = E.topsis(df, {"c1": True, "c2": False}, weights={"c1": 1.0, "c2": 0.0})
    assert w["B"] == pytest.approx(1.0) and w["C"] == pytest.approx(0.0) and w["A"] == pytest.approx(0.75)


def test_topsis_rejects_missing_value():
    with pytest.raises(ValueError, match="thiếu"):
        E.topsis(pd.DataFrame({"c1": [1.0, np.nan]}), {"c1": True})


def test_period_metrics_hand_computed():
    idx = pd.bdate_range("2018-01-01", "2023-12-29")
    nav = pd.Series(100.0, index=idx)
    nav[(idx >= "2021-06-01") & (idx < "2021-10-01")] = 120.0
    nav[idx >= "2021-10-01"] = 90.0
    to, cost = pd.Series(0.0, index=idx), pd.Series(0.0, index=idx)
    to[pd.Timestamp("2018-01-03")] = 0.9
    to[pd.Timestamp("2021-06-01")], to[pd.Timestamp("2021-10-01")] = 0.1, 0.2
    cost[pd.Timestamp("2021-06-01")] = 1.0
    pm = E.period_metrics(nav.to_frame("S"), to.to_frame("S"), cost.to_frame("S"))
    n21 = int(((idx >= "2021-01-01") & (idx <= "2021-12-31")).sum())
    a = pm.loc[("2021", "S")]
    assert a["ann_return"] == pytest.approx(0.9 ** (252 / n21) - 1)
    assert a["mdd"] == pytest.approx(0.25)
    assert a["turnover_annual"] == pytest.approx(0.3 * 252 / n21) and a["cost_pct_initial"] == pytest.approx(0.01)
    assert pm.loc[("2020", "S"), "ann_return"] == pytest.approx(0.0) and pm.loc[("2020", "S"), "mdd"] == 0.0
    assert pm.loc[("2022", "S"), "mdd"] == 0.0
    assert pm.loc[("2023–nay", "S"), "ann_return"] == pytest.approx(0.0)
    assert pm.loc[("2018", "S"), "turnover_annual"] == pytest.approx(0.0)
    assert list(pm.index.get_level_values("period").unique()) == list(E.PERIODS)


def test_persist_results_idempotent(conn, tmp_path):
    res = {"run_id": "exp_test", "sources": E.SOURCES, "seed": 42, "cells": {"base": E.BASE}, "fidelity": {"B3": 0.0},
           "cell_metrics": {"base": {"B3": {"sharpe": 0.6}}}}
    db = tmp_path / "e.duckdb"
    assert E.persist_results(res, db) == 1 and E.persist_results(res, db) == 1
    assert conn.execute("SELECT count(*) FROM dss.experiment_results").fetchone()[0] == 1
    cfg = json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = 'exp_test'").fetchone()[0])
    assert cfg["seed"] == 42 and cfg["views_replayed"] is True
    assert conn.execute("SELECT count(*) FROM dss.backtest_metrics WHERE run_id = 'exp_test'").fetchone()[0] == 0


def test_grid_cells_cover_requested_levels():
    cells = E.grid_cells()
    assert len(cells) == 1 + 4 + 2 + 2 + 2 + 2 and cells["tau=0.1"]["tau"] == 0.1 and cells["fee=0.0015"]["fee"] == 0.0015
    assert {c["profile"] for c in cells.values()} == {"Thận trọng", "Cân bằng", "Tăng trưởng"}
    assert all(sum(c[f] != E.BASE[f] for f in E.BASE) <= 1 for c in cells.values())


def _seed_runs(conn, rows):
    for rid, strat in rows:
        conn.execute("INSERT INTO dss.runs (run_id, mode, config) VALUES (?, 'backtest', '{}') ON CONFLICT DO NOTHING", [rid])
        conn.execute("INSERT INTO dss.backtest_results (run_id, strategy, date, nav) VALUES (?, ?, '2020-01-02', 1.0)", [rid, strat])


def test_resolve_sources_latest_and_override(conn):
    _seed_runs(conn, [("baseline_1", "B3"), ("baseline_2", "B3"), ("baseline_3", "B0"), ("proposed_1", "B4"), ("proposed_2", "B4")])
    assert E.resolve_sources(conn) == {"B3": "baseline_2", "B4": "proposed_2"}
    assert E.resolve_sources(conn, baseline="baseline_1") == {"B3": "baseline_1", "B4": "proposed_2"}
    assert E.resolve_sources(conn, proposed="proposed_1")["B4"] == "proposed_1"


def test_latest_run_missing_raises(conn):
    with pytest.raises(ValueError, match="không có run"):
        E.latest_run(conn, "baseline_", "B3")


def test_minvar_always_picks_min_var_and_hold2mv_differs_only_at_hold(orig):
    """MV_ALWAYS: mọi mốc có MIN_VAR khả thi đều chọn MIN_VAR qua Judge (source JEV), mốc còn lại rơi về hệ luật;
    R_HOLD2MV: mốc hệ luật không chọn HOLD thì quyết định = quyết định hệ luật của chính chuỗi đó, mốc HOLD → MIN_VAR (nếu khả thi)."""
    conn, r = orig
    v = E.load_views(conn, "orig", "B3")
    s = {"B3": v, "B4": v}
    _, nav, _, _, cnt = E.run_minvar(conn, s, bt_settings(), "mv")
    a, h = cnt["MV_ALWAYS"], cnt["R_HOLD2MV"]
    assert a["n"] == len(r.rebalance_dates)
    assert a["min_var"] >= a["n"] - a["rules_fallback"]
    assert h["switched"] <= h["rule_hold"] and h["n"] == a["n"]
    assert set(nav.columns) == {k + suf for k in E.MINVAR for suf in ("", "_B4")} and (nav > 0).all().all()
    rows = conn.execute("SELECT date, portfolio, source FROM dss.decisions WHERE run_id = 'mv_MV_ALWAYS'").fetchall()
    assert all(p == "MIN_VAR" for _, p, src in rows if src == "JEV")
    hrows = conn.execute("SELECT portfolio, source FROM dss.decisions WHERE run_id = 'mv_R_HOLD2MV'").fetchall()
    assert sum(src == "JEV" and p == "MIN_VAR" for p, src in hrows) >= h["switched"]
    if h["rule_hold"] == 0:
        assert E.max_rel_diff(nav["R_HOLD2MV"], r.nav["R"]) <= E.TOL


def test_hold2mv_wrapper_asks_again_only_when_rules_choose_hold():
    """Hệ luật chọn HOLD → quyết định lấy từ lần hỏi với client MIN_VAR; chọn phương án khác → giữ nguyên quyết định hệ luật."""
    from types import SimpleNamespace as NS
    calls = []

    def real(ctx, mu, sig, pi, client, *a, **kw):
        calls.append(client)
        return NS(decision=NS(rule_portfolio=ctx, portfolio="MIN_VAR" if client == "mv" else ctx))

    f = E._hold2mv(real)
    assert f("BALANCED", 0, 0, 0, "mv").decision.portfolio == "BALANCED" and len(calls) == 1
    assert f("HOLD", 0, 0, 0, "mv").decision.portfolio == "MIN_VAR" and len(calls) == 3 and calls[-1] == "mv"
    assert E.minvar_answers(None, None)["Q_PORTFOLIO"]["choice"] == "MIN_VAR"


def test_minvar_table_marks_missing_counts_for_rule_rows():
    """R/R_B4 không có cột đếm → '–', không lỗi; MV_ALWAYS hiện số mốc."""
    from app.backtest.experiments_report import minvar_table
    m = {"ann_return": 0.1, "ann_vol": 0.2, "sharpe": 0.5, "mdd": 0.3}
    res = {"minvar": {"metrics": {"MV_ALWAYS": m}, "counts": {"MV_ALWAYS": {"n": 5, "min_var": 5, "rules_fallback": 0, "rule_hold": 0, "switched": 0}}},
           "full": pd.DataFrame({"ann_return": 0.1, "ann_vol": 0.2, "sharpe": 0.4, "mdd": 0.3}, index=["R", "R_B4"])}
    t = minvar_table(res)
    assert "| MV_ALWAYS |" in t and "| R |" in t and "–" in t.split("| R |")[1] and "| 5 |" in t


def test_max_rel_diff_common_dates_and_never_nan():
    """Run SHADOW dài hơn run gốc 1 phiên → trước đây nan (và `nan > TOL` lọt kiểm); nay so trên ngày chung, lỗi dữ liệu → inf."""
    d = pd.date_range("2026-11-19", periods=4, freq="D")
    base = pd.Series([1.0, 1.1, 1.2, 1.3], index=d[:3].append(pd.DatetimeIndex([d[3] + pd.Timedelta(days=30)])))
    longer = pd.Series([1.0, 1.1, 1.2, 9.9], index=d)
    assert E.max_rel_diff(longer.iloc[:3], base) == 0.0
    assert E.max_rel_diff(longer, base) == 0.0
    assert E.max_rel_diff(longer, base.shift(freq="365D")) == float("inf")
    assert E.max_rel_diff(longer, base.where(base.index != d[1])) == float("inf")
    assert E.max_rel_diff(longer, base * 1.01) > E.TOL
