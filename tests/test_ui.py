"""Giao diện Streamlit: AppTest từng trang trên DB tạm với dữ liệu tổng hợp nhỏ; hàm trong app/ui/data.py; diễn giải chỉ chứa
số của hệ thống; trang 6 không có run; đầu vào xấu ở trang 2 bị chặn."""
import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.db import engine, migrate, repository
from app.dss.types import ViewSet
from app.ui import data as D
from scripts import prepare_demo

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "app" / "ui"
PAGES = sorted((UI / "pages").glob("[1-7]_*.py"))
TICK = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
SECT = {"AAA": "Ngân hàng", "BBB": "Ngân hàng", "CCC": "Công nghệ", "DDD": "Công nghệ", "EEE": "Dầu khí", "FFF": "Dầu khí"}
N = 300
DAYS = pd.bdate_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=N)


def _series():
    rng = np.random.default_rng(1)
    return (20000 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, (N, len(TICK))), axis=0)),
            1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (N, 2)), axis=0)))


PX, IX = _series()


def seed(conn):
    px, ix, d = PX, IX, DAYS.date
    repository.upsert("market.prices_daily", pd.DataFrame(
        [{"ticker": t, "date": d[i], "close": px[i, j], "adj_close": px[i, j], "volume": 1000}
         for i in range(N) for j, t in enumerate(TICK)]), ["ticker", "date"], conn)
    repository.upsert("market.index_daily", pd.DataFrame(
        [{"index_code": c, "date": d[i], "close": ix[i, k]} for i in range(N) for k, c in enumerate(("VN30", "VNINDEX"))]),
        ["index_code", "date"], conn)
    repository.upsert("market.market_cap", pd.DataFrame(
        [{"ticker": t, "date": d[0], "market_cap": (len(TICK) - j) * 10.0, "free_float": 0.5} for j, t in enumerate(TICK)]),
        ["ticker", "date"], conn)
    repository.upsert("market.vn30_membership", pd.DataFrame(
        [{"ticker": t, "valid_from": d[0], "valid_to": None} for t in TICK]), ["ticker", "valid_from"], conn)
    repository.upsert("market.tickers", pd.DataFrame([{"ticker": t, "icb_sector": SECT[t]} for t in TICK]), ["ticker"], conn)


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "ui.duckdb"))
    engine.close()
    st.cache_data.clear()
    st.cache_resource.clear()
    c = engine.get_conn()
    migrate.migrate(c)
    seed(c)
    yield c
    engine.close()


class FakeModel:
    """Mô hình giả cùng giao diện fit/predict: view +1% cho mọi mã, giữ mã chẵn."""
    def fit(self, returns, as_of, market=None):
        return self

    def predict(self, returns, as_of, market=None):
        n = returns.shape[1]
        kept = np.arange(n) % 2 == 0
        return ViewSet("B4", pd.Timestamp(as_of).date(), list(returns.columns), np.where(kept, 0.01, 0.0),
                       np.where(kept, 0.0004, np.inf), np.where(kept, 0.1, -0.1), kept)


def page(name, timeout=60):
    return AppTest.from_file(str(UI / "pages" / name), default_timeout=timeout)


def tokens(text):
    return set(re.findall(r"\d+(?:[.,]\d+)*", text))


def vi(x, nd=0):
    """Định dạng vi-VN viết lại độc lập với D.fmt_num."""
    s = f"{x:,.{nd}f}"
    return s.translate(str.maketrans(",.", ".,"))


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_page_runs_without_exception(conn, path):
    at = AppTest.from_file(str(path), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_page_runs_with_views(conn, path):
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = AppTest.from_file(str(path), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_home_navigation_runs(conn):
    at = AppTest.from_file(str(UI / "Home.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_empty_db_pages_tell_user(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "empty.duckdb"))
    engine.close()
    st.cache_data.clear()
    st.cache_resource.clear()
    migrate.migrate(engine.get_conn())
    try:
        at = page("1_Tong_quan.py").run()
        assert not at.exception and any("chưa có giá" in i.value for i in at.info)
    finally:
        engine.close()


def test_market_overview_matches_hand_calc(conn):
    ov = D.market_overview(conn, "W")
    ix = pd.DataFrame(IX, index=pd.to_datetime(DAYS), columns=["VN30", "VNINDEX"])
    per = ix.index.to_period("W")
    cur = per[-1]
    expect = ix[per == cur].iloc[-1] / ix[per < cur].iloc[-1] - 1
    assert ov["index_return"]["VN30"] == pytest.approx(expect["VN30"])
    assert ov["index_return"]["VNINDEX"] == pytest.approx(expect["VNINDEX"])
    px = pd.DataFrame(PX, index=ix.index, columns=TICK)
    tr = px[per == cur].iloc[-1] / px[per < cur].iloc[-1] - 1
    assert ov["breadth"] == pytest.approx((tr > 0).mean())
    assert list(ov["top_gain"].index) == list(tr.nlargest(5).index)
    assert ov["vol20"]["VN30"] == pytest.approx(np.log(ix["VN30"]).diff().tail(20).std() * np.sqrt(252))
    assert ov["as_of"] == DAYS[-1].date()
    assert set(ov["sector_return"].index) == set(SECT.values())


@pytest.mark.parametrize("period", ["W", "M", "Q"])
def test_page1_each_period(conn, period):
    at = page("1_Tong_quan.py").run()
    at.radio(key="period").set_value(period).run()
    assert not at.exception and len(at.table) >= 2 and len(at.metric) == 4


def test_stale_sessions_and_status(conn):
    assert D.stale_sessions(date(2026, 11, 13), date(2026, 11, 14)) == 0
    assert D.stale_sessions(date(2026, 11, 13), date(2026, 11, 17)) == 1
    assert D.stale_sessions(date(2026, 11, 13), date(2026, 11, 18)) == 2
    st_ = D.data_status(conn, today=DAYS[-1].date() + timedelta(days=1))
    assert st_["latest"] == DAYS[-1].date() and st_["n_latest"] == len(TICK) and st_["lag"] <= 1
    assert st_["flag_counts"].empty


def test_fmt_vi():
    assert D.fmt_num(1234567.891, 2) == "1.234.567,89"
    assert D.fmt_pct(0.12345) == "12,35%"
    assert D.fmt_pct(float("nan")) == "–"
    assert D.fmt_date("2026-11-13") == "13/11/2026"


def info_of(conn):
    return D.market_info(conn)


def good(conn, holdings=None, **kw):
    s = D.default_setup()
    a = {"capital": s.capital, "profile": s.profile, "lam": s.risk_lambda, "w_max": s.w_max, "g_max": s.g_max,
         "holdings": pd.DataFrame({"ticker": [], "shares": []}) if holdings is None else holdings}
    a.update(kw)
    return D.check_setup(info=info_of(conn), **a)


def test_check_setup_accepts_good_input(conn):
    setup, err = good(conn, pd.DataFrame({"ticker": [" aaa ", "BBB", None], "shares": [1000, 0, None]}))
    assert err == {} and setup.holdings == (("AAA", 1000),)


@pytest.mark.parametrize("kw,field", [
    ({"capital": -1}, "capital"), ({"capital": 0}, "capital"), ({"capital": float("nan")}, "capital"),
    ({"lam": 0}, "lam"), ({"lam": -2}, "lam"), ({"lam": 1000}, "lam"),
    ({"w_max": 0}, "w_max"), ({"w_max": 1.5}, "w_max"), ({"g_max": -0.1}, "g_max"), ({"g_max": 2}, "g_max"),
    ({"w_max": 0.1}, "g_max"),
    ({"profile": "Liều"}, "profile"), ({"view_model": "B9"}, "view_model")])
def test_check_setup_blocks_out_of_domain(conn, kw, field):
    setup, err = good(conn, **kw)
    assert setup is None and field in err and all(isinstance(m, str) and m for m in err[field])


@pytest.mark.parametrize("rows,needle", [
    ([("AAA", -5)], "âm"), ([("AAA", 10.5)], "nguyên"), ([("AAA", "abc")], "số"),
    ([("XYZ", 100)], "VN30"), ([("AAA", 100), ("AAA", 200)], "nhiều lần"), ([(None, 100)], "thiếu mã"),
    ([("AAA", float("inf"))], "số"), ([("AAA", 10**9)], "vượt vốn")])
def test_check_setup_blocks_bad_holdings(conn, rows, needle):
    df = pd.DataFrame(rows, columns=["ticker", "shares"])
    setup, err = good(conn, df)
    assert setup is None and any(needle in m for m in err["holdings"]), err


def test_page2_blocks_bad_input_and_saves_good(conn):
    at = page("2_Thiet_lap.py").run()
    assert not at.exception
    save = next(b for b in at.button if b.label == "Lưu thiết lập")
    assert not save.disabled
    at.number_input(key="in_capital").set_value(-5.0).run()
    assert any("Vốn" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Lưu thiết lập").disabled
    assert "setup" not in at.session_state
    at.number_input(key="in_capital").set_value(2e8).run()
    assert not at.error
    next(b for b in at.button if b.label == "Lưu thiết lập").click().run()
    assert at.session_state["setup"].capital == 2e8


def test_page2_w_max_error_next_to_field(conn):
    at = page("2_Thiet_lap.py").run()
    at.number_input(key="in_wmax").set_value(1.5).run()
    assert any("w_max" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Lưu thiết lập").disabled


def bundle(conn, **kw):
    prepare_demo.prepare(conn, models=(FakeModel,))
    _, views = D.load_live_views(conn)
    setup = D.default_setup()
    if kw:
        setup = D.Setup(**{**setup.__dict__, **kw})
    return D.build_bundle(conn, setup, views)


def test_views_roundtrip_through_db(conn):
    rid, views = D.load_live_views(conn)
    assert rid is None and views == {}
    prepare_demo.prepare(conn, models=(FakeModel,))
    rid, views = D.load_live_views(conn)
    v = views["B4"]
    assert rid == f"live_{DAYS[-1].date()}" and v.as_of == DAYS[-1].date()
    assert list(v.kept) == [True, False] * 3 and np.isinf(v.omega[1]) and v.omega[0] == pytest.approx(0.0004)
    assert conn.execute("SELECT mode FROM dss.runs WHERE run_id = ?", [rid]).fetchone()[0] == "live"
    prepare_demo.prepare(conn, models=(FakeModel,))
    assert conn.execute("SELECT COUNT(*) FROM model.views").fetchone()[0] == 6


def test_no_views_falls_back_to_pi_and_says_so(conn):
    b = D.build_bundle(conn, D.default_setup(), {})
    assert b.view is None and "π" in b.view_note and np.allclose(b.mu, b.inp.pi)
    at = page("3_Phuong_an.py").run()
    assert any("π" in c.value for c in at.caption)


def test_candidates_and_frontier(conn):
    b = bundle(conn)
    cands, d, _ = D.evaluate(b)
    assert [c.name for c in cands] == ["HOLD", "MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH", "MAX_RET"]
    tab = D.candidate_table(cands, d.events)
    assert list(tab.index) == [c.name for c in cands] and tab.loc["MIN_VAR", "Luật cứng"] == "Đạt"
    assert tab.loc["HOLD", "Luật cứng"].startswith("Vi phạm")
    f = D.frontier(b)
    ok = np.flatnonzero(b.inp.ok)
    lo, hi = b.mu[ok].min(), b.mu[ok].max()
    assert f["curve"]["vol"].is_monotonic_increasing and f["curve"]["ret"].between(lo - 1e-12, hi + 1e-12).all()
    assert f["corners"]["theta"].iloc[0] == np.inf and (f["corners"]["theta"].iloc[-1] == 0)
    w = D.weight_table(b.ctx.tickers, {c.name: c.weights for c in cands})
    assert (w.abs() >= 0.005).any(axis=1).all()


def test_shock_mu_formulas(conn):
    b = bundle(conn)
    m = D.shock_mu(b, "index", -0.10)
    assert np.allclose(m - b.mu, b.beta * np.log(0.9))
    s = D.shock_mu(b, "sector", -0.15, "Ngân hàng")
    bank = np.array([SECT[t] == "Ngân hàng" for t in b.ctx.tickers])
    assert np.allclose((s - b.mu)[bank], np.log(0.85)) and np.allclose((s - b.mu)[~bank], 0)
    for bad in (-1.0, float("nan"), "x"):
        with pytest.raises(ValueError):
            D.shock_mu(b, "index", bad)
    with pytest.raises(ValueError):
        D.shock_mu(b, "sector", -0.1, "Không có")
    with pytest.raises(ValueError):
        D.shock_mu(b, "khac", -0.1)


def test_manual_view_changes_posterior_only_where_set(conn):
    b = bundle(conn)
    mu, sig = D.manual_posterior(b, {"CCC": 0.2})
    assert mu[b.ctx.tickers.index("CCC")] > b.mu[b.ctx.tickers.index("CCC")]
    assert sig.shape == b.sigma.shape
    with pytest.raises(ValueError):
        D.manual_posterior(b, {"ZZZ": 0.1})
    with pytest.raises(ValueError):
        D.manual_posterior(b, {"CCC": "abc"})


def test_scenario_table_columns_and_base(conn):
    b = bundle(conn)
    scen = {"Gốc": (b.mu, b.sigma), "Sốc": (D.shock_mu(b, "index", -0.1), b.sigma), "Tay": D.manual_posterior(b, {"AAA": 0.3})}
    tab, w = D.scenario_table(b, scen)
    assert list(tab.index) == list(scen) and list(w.columns) == list(scen)
    base = D.evaluate(b)[1]
    assert tab.loc["Gốc", "Phương án"] == (base.portfolio or "–") and np.allclose(w["Gốc"], base.weights)


def test_page4_shows_scenarios(conn):
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = page("4_Kich_ban.py").run()
    assert not at.exception and not at.error
    at.number_input(key="shock_ix").set_value(-20.0).run()
    assert not at.exception
    txt = " ".join(str(df.value) for df in at.dataframe)
    assert "Sốc VN30" in txt and "Gốc" in txt


def click(at, label):
    return next(b for b in at.button if b.label == label).click().run()


def test_page5_recommendation_approval_and_time(conn):
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = page("5_Khuyen_nghi.py").run()
    assert not at.exception and any("Jev" in i.value and "tắt" in i.value for i in at.info)
    t0 = time.perf_counter()
    click(at, "Chạy khuyến nghị")
    elapsed = time.perf_counter() - t0
    assert not at.exception and elapsed < 5, elapsed
    rec = at.session_state["rec"]
    run_id = rec["res"].run_id
    assert run_id.startswith("rec_")
    row = conn.execute("SELECT judge_status, source FROM dss.decisions WHERE run_id = ?", [run_id]).fetchone()
    assert row == (rec["res"].decision.status, rec["res"].decision.source) and row[0] == "OFF"
    assert conn.execute("SELECT mode FROM dss.runs WHERE run_id = ?", [run_id]).fetchone()[0] == "live"
    click(at, "Phê duyệt")
    assert conn.execute("SELECT decision FROM dss.approvals WHERE run_id = ?", [run_id]).fetchall() == [("APPROVE",)]
    click(at, "Bỏ qua")
    assert conn.execute("SELECT decision FROM dss.approvals WHERE run_id = ?", [run_id]).fetchall() == [("SKIP",)]
    assert not at.exception


def test_save_approval_validates(conn):
    with pytest.raises(ValueError):
        D.save_approval(conn, "r", "MAYBE")
    D.save_approval(conn, "r", "SKIP", "ghi chú")
    D.save_approval(conn, "r", "APPROVE")
    assert D.approval_of(conn, "r")["decision"] == "APPROVE"
    assert conn.execute("SELECT COUNT(*), min(note) FROM dss.approvals").fetchone() == (1, "")


def test_page5_stale_data_is_blocked_not_crash(conn):
    conn.execute("DELETE FROM market.prices_daily WHERE date > ?", [DAYS[-6].date()])
    conn.execute("DELETE FROM market.index_daily WHERE date > ?", [DAYS[-6].date()])
    at = page("5_Khuyen_nghi.py").run()
    click(at, "Chạy khuyến nghị")
    assert not at.exception
    assert at.session_state["rec"]["res"].decision.source == "BLOCKED"
    assert any("bị chặn" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Phê duyệt").disabled


def real_facts(conn, holdings=None):
    prepare_demo.prepare(conn, models=(FakeModel,))
    _, views = D.load_live_views(conn)
    px = PX[-1]
    setup = D.default_setup()
    if holdings:
        setup = D.Setup(**{**setup.__dict__, "holdings": tuple(sorted(holdings.items()))})
    b = D.build_bundle(conn, setup, views)
    res = D.run_recommendation(conn, b)
    return b, res, D.facts_of(b, res), px


def test_explain_numbers_all_come_from_result(conn):
    b, res, f, _ = real_facts(conn)
    text = D.explain(f)
    d, w = res.decision, np.asarray(res.decision.weights)
    p = b.cfg["settings"]["portfolio"]
    allowed = {str(b.ctx.as_of.day), str(b.ctx.as_of.month), str(b.ctx.as_of.year),
               f"{b.ctx.as_of.day:02d}", f"{b.ctx.as_of.month:02d}", str(p["rebalance_every_h"]), str(p["lot_size"]),
               str(len(res.orders)), str(res.decision.weights is not None and int((w > 1e-6).sum())),
               str(len(res.warnings))}
    allowed |= {vi(100 * float(w @ b.mu), 2), vi(100 * float(np.sqrt(w @ b.sigma @ w)), 2)}
    allowed |= {vi(100 * w[i], 2) for i in np.argsort(-w)[:3]}
    buy = sum(o.est_value for o in res.orders if o.side == "BUY")
    sell = sum(o.est_value for o in res.orders if o.side == "SELL")
    allowed |= {vi(buy), vi(sell), vi(p["fee_rate"] * (buy + sell) + p["sell_tax"] * sell)}
    allowed |= {re.sub(r"\D", "", r) for r in f["warn_ids"]} | {re.sub(r"\D", "", r) for r in f["hard_ids"]}
    extra = tokens(text) - allowed
    assert not extra, (extra, text)
    assert d.portfolio in text and b.ctx.profile in text


def test_explain_with_synthetic_facts_has_no_other_numbers():
    f = {"as_of": date(2026, 11, 13), "profile": "Cân bằng", "status": "OFF", "source": "RULES", "action": "REBALANCE",
         "portfolio": "BALANCED", "horizon": 20, "lot": 100, "n_orders": 3, "hard_ids": [], "warn_ids": ["R10", "R11"],
         "n_warn": 2, "buy": 123456789.0, "sell": 1000.0, "cost": 4321.5, "exp_ret": 0.01234, "vol": 0.0456, "n_names": 7,
         "top": [("AAA", 0.2), ("BBB", 0.15), ("CCC", 0.1)]}
    text = D.explain(f)
    expect = {"13", "11", "2026", "20", "100", "3", "7", "1,23", "4,56", "20,00", "15,00", "10,00", "123.456.789", "1.000",
              "4.322", "2", "10"}
    assert tokens(text) == expect, (tokens(text) ^ expect, text)
    only = {k: v for k, v in f.items() if k not in ("exp_ret", "vol", "n_names", "top")}
    blocked = D.explain({**only, "action": "BLOCKED", "portfolio": None, "status": "BLOCKED", "hard_ids": ["R01"], "n_orders": 0,
                         "n_warn": 0, "warn_ids": []})
    assert "R01" in blocked and "Không có lệnh" in blocked and "Không có cảnh báo" in blocked
    assert tokens(blocked) <= {"13", "11", "2026", "01"}


def seed_backtest(conn, run_id="bt_test"):
    metrics = {"performance": {"ann_return": 0.12, "ann_vol": 0.2, "sharpe": 0.6, "mdd": 0.3, "final_nav": 1.5e9},
               "jev": {"status": "NOT RUN", "reason": "Jev tắt"}}
    conn.execute("INSERT INTO dss.runs (run_id, mode, config, git_commit) VALUES (?, 'backtest', ?, 'abc12345')",
                 [run_id, json.dumps({"seed": 42, "end": "2026-01-01", "jev_mode": "OFF"})])
    for s, k in (("B0", 1.0), ("B5", 1.2)):
        conn.execute("INSERT INTO dss.backtest_metrics VALUES (?, ?, ?)", [run_id, s, json.dumps(metrics)])
        for i, d in enumerate(DAYS[:10].date):
            conn.execute("INSERT INTO dss.backtest_results VALUES (?, ?, ?, ?, 0, 0)", [run_id, s, d, 100.0 * (1 + 0.01 * k) ** i])


def test_page6_no_runs_says_so_without_fake_numbers(conn):
    at = page("6_Backtest.py").run()
    assert not at.exception
    assert any("Chưa có kết quả backtest" in i.value for i in at.info)
    assert len(at.dataframe) == 0 and len(at.selectbox) == 0


def test_page6_with_run(conn):
    seed_backtest(conn)
    at = page("6_Backtest.py").run()
    assert not at.exception and not at.info
    assert at.selectbox[0].value == "bt_test"
    nav = D.run_nav(conn, "bt_test")
    assert list(nav.columns) == ["B0", "B5"] and nav.iloc[0].tolist() == [100.0, 100.0]
    tabs = D.metric_tables(D.run_rows(conn, "bt_test"))
    perf = tabs["Hiệu quả danh mục (đề cương)"]
    assert perf.loc["B0", "ann_return"] == "12,00%" and perf.loc["B0", "sharpe"] == "0,600"
    assert list(D.backtest_runs(conn)["run_id"]) == ["bt_test"]


def test_page7_empty_then_with_data(conn):
    at = page("7_Du_lieu_mo_hinh.py")
    at.session_state["ui_mode"] = "Chuyên gia"
    at.run()
    assert not at.exception and any("model.views" in i.value for i in at.info)
    assert D.jev_calls(conn).empty and D.skill_table(conn)[0] is None
    prepare_demo.prepare(conn, models=(FakeModel,))
    rid, sk = D.skill_table(conn)
    assert rid.startswith("live_") and len(sk) == 6 and sk["kept"].sum() == 3
    assert not page("7_Du_lieu_mo_hinh.py").run().exception
