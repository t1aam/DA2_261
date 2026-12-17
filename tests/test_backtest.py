"""Backtest walk-forward (khớp tính tay, T+2, không rò rỉ, tái chạy), chỉ số và báo cáo. Dữ liệu tổng hợp, mô hình giả."""
import datetime as dt
import json

import numpy as np
import openpyxl
import pandas as pd
import pytest

from app.backtest import metrics as M
from app.backtest import report
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine, migrate, repository
from app.dss.rules.engine import check_weights, get_cfg
from app.dss.types import Context, ViewSet

TICK = ["A", "B", "C", "D", "E", "F"]
SECT = {"A": "bank", "B": "bank", "C": "tech", "D": "tech", "E": "oil", "F": "oil"}
N_DAYS, I0 = 130, 70
DAYS = pd.bdate_range("2023-01-02", periods=N_DAYS)


def seed_db(conn, tickers=TICK, seed=0, tamper_from=None, price_override=None, sectors=SECT):
    """Giá/chỉ số/vốn hoá ngẫu nhiên có hạt giống; `tamper_from`: từ chỉ số ngày này dữ liệu bị đổi; `price_override`:
    {ticker: [giá từng ngày từ I0]} ghi đè adj_close = close."""
    rng = np.random.default_rng(seed)
    px = 20000 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (N_DAYS, len(tickers))), axis=0))
    ix = 1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (N_DAYS, 2)), axis=0))
    for j, t in enumerate(tickers):
        if price_override and t in price_override:
            px[I0:I0 + len(price_override[t]), j] = price_override[t]
            px[I0 + len(price_override[t]):, j] = price_override[t][-1]
    if tamper_from is not None:
        px[tamper_from:] *= rng.uniform(0.5, 1.5, (N_DAYS - tamper_from, len(tickers)))
        ix[tamper_from:] *= 1.3
    d = DAYS.date
    repository.upsert("market.prices_daily", pd.DataFrame(
        [{"ticker": t, "date": d[i], "close": px[i, j], "adj_close": px[i, j], "volume": 1000}
         for i in range(N_DAYS) for j, t in enumerate(tickers)]), ["ticker", "date"], conn)
    repository.upsert("market.index_daily", pd.DataFrame(
        [{"index_code": c, "date": d[i], "close": ix[i, k]} for i in range(N_DAYS) for k, c in enumerate(("VN30", "VNINDEX"))]),
        ["index_code", "date"], conn)
    caps = []
    for i in (0, 60, 100, 120):
        f = 3.0 if tamper_from is not None and i >= tamper_from else 1.0
        caps += [{"ticker": t, "date": d[i], "market_cap": (len(tickers) - j) * 10.0 * f, "free_float": 0.5}
                 for j, t in enumerate(tickers)]
    repository.upsert("market.market_cap", pd.DataFrame(caps), ["ticker", "date"], conn)
    repository.upsert("market.vn30_membership", pd.DataFrame(
        [{"ticker": t, "valid_from": d[0], "valid_to": None} for t in tickers]), ["ticker", "valid_from"], conn)
    repository.upsert("market.tickers", pd.DataFrame(
        [{"ticker": t, "icb_sector": sectors[t]} for t in tickers]), ["ticker"], conn)


def bt_settings(H=20, w_max=0.4, g_max=0.8, capital=5e8, **bt):
    s = load_settings()
    s["portfolio"].update(w_max=w_max, rebalance_every_h=H)
    s["profiles"]["Cân bằng"]["g_max"] = g_max
    s["backtest"].update(test_start=str(DAYS[I0].date()), retrain_every=2, initial_capital=capital, **bt)
    return s


def fake_model_factory(log):
    """Mô hình giả cùng giao diện fit/predict; ghi lại dữ liệu lớn nhất mà nó nhìn thấy."""
    class Fake:
        def fit(self, returns, as_of, market=None):
            assert returns.index.max() <= pd.Timestamp(as_of) and market.index.max() <= pd.Timestamp(as_of)
            log.append(("fit", pd.Timestamp(as_of)))
            return self

        def predict(self, returns, as_of, market=None):
            assert returns.index.max() <= pd.Timestamp(as_of) and "VN30" in market.columns
            log.append(("predict", pd.Timestamp(as_of)))
            n = returns.shape[1]
            q = returns.tail(20).mean().to_numpy() * 20
            om = returns.tail(60).var().to_numpy() * 20
            skill = np.linspace(-0.1, 0.3, n)
            kept = skill > 0
            return ViewSet("B3", as_of.date(), list(returns.columns), q, np.where(kept, om, np.inf), skill, kept,
                           np.sqrt(om))
    return Fake


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "b.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def count(conn, table, run_id):
    return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", [run_id]).fetchone()[0]


HAND = {"A": [10000, 10500, 15000, 15000], "B": [25000], "C": [40000]}
HAND_SECT = {"A": "x", "B": "y", "C": "z"}


def hand_run(conn, H, end_idx):
    seed_db(conn, ["A", "B", "C"], price_override=HAND, sectors=HAND_SECT)
    return run_backtest(settings=bt_settings(H=H, w_max=0.5, g_max=1.0, capital=1e8), strategies=["B0"], conn=conn,
                        end=DAYS[end_idx].date(), run_id="hand")


def test_hand_computed_first_rebalance_fills_next_session(conn):
    """Quyết định ở ngày 70 (giá 10.000/25.000/40.000 → 33/13/8 lô), khớp ở giá đóng cửa ngày 71 (A = 10.500)."""
    r = hand_run(conn, 20, 79)
    assert [(f["date"], f["ticker"], f["side"], f["shares"], f["price"]) for f in r.fills] == [
        (DAYS[71], "A", "BUY", 3300, 10500), (DAYS[71], "B", "BUY", 1300, 25000), (DAYS[71], "C", "BUY", 800, 40000)]
    assert r.fills[0]["fee"] == pytest.approx(3300 * 10500 * 0.0025) and all(f["tax"] == 0 for f in r.fills)
    cost = 99_150_000 * 0.0025
    cash = 1e8 - 99_150_000 - cost
    nav = r.nav["B0"]
    assert nav.iloc[0] == 1e8 and r.cost["B0"].iloc[0] == 0
    assert r.cost["B0"].iloc[1] == pytest.approx(cost) and r.cost["B0"].iloc[2:].eq(0).all()
    assert nav.iloc[1] == pytest.approx(1e8 - cost) and nav.iloc[1] == pytest.approx(99_752_125)
    assert nav.iloc[2] == pytest.approx(cash + 3300 * 15000 + 1300 * 25000 + 800 * 40000)
    assert nav.iloc[2] == pytest.approx(114_602_125)
    init = 0.5 * 99_150_000 / (1e8 - cost)
    assert r.turnover["B0"].iloc[1] == pytest.approx(init) and r.turnover["B0"].iloc[[0, 2]].eq(0).all()
    perf = r.metrics["B0"]["performance"]
    assert perf["turnover_initial"] == pytest.approx(init) and perf["turnover_per_rebalance"] is None
    assert r.metrics["B0"]["extended"]["cost_pct_initial"] == pytest.approx(cost / 1e8)
    assert len(r.rebalance_dates) == 1


def test_hand_computed_sell_tax_after_settlement(conn):
    """H = 2: mốc ngày 72 quyết định bán 8 lô A (mua khớp ngày 71, đã về ở ngày 73), khớp ngày 73 chịu phí + thuế;
    lệnh mua B, C bị co theo tiền (R08) còn 1 lô mỗi mã."""
    r = hand_run(conn, 2, 73)
    day73 = [f for f in r.fills if f["date"] == DAYS[73]]
    assert [(f["ticker"], f["side"], f["shares"]) for f in day73] == [("A", "SELL", 800), ("B", "BUY", 100), ("C", "BUY", 100)]
    assert day73[0]["fee"] == pytest.approx(800 * 15000 * 0.0025) and day73[0]["tax"] == pytest.approx(800 * 15000 * 0.001)
    assert r.cost["B0"].loc[DAYS[73]] == pytest.approx(30_000 + 12_000 + 6_500_000 * 0.0025)
    assert r.nav["B0"].loc[DAYS[73]] == pytest.approx(6_043_875 + 2500 * 15000 + 1400 * 25000 + 900 * 40000)
    assert r.nav["B0"].loc[DAYS[73]] == pytest.approx(114_602_125 - 58_250)
    pre = np.array([49_500_000, 32_500_000, 32_000_000]) / 114_602_125
    post = np.array([37_500_000, 35_000_000, 36_000_000]) / 114_543_875
    tv = 0.5 * np.abs(post - pre).sum()
    assert r.turnover["B0"].loc[DAYS[73]] == pytest.approx(tv)
    assert r.metrics["B0"]["performance"]["turnover_per_rebalance"] == pytest.approx(tv)


def test_t_plus_2_blocks_selling_unsettled_shares(conn):
    """H = 1: mốc ngày 71 khớp ngày 72, cổ phiếu mua khớp ngày 71 chưa về → không có lệnh bán nào (R09)."""
    r = hand_run(conn, 1, 72)
    assert [f["date"] for f in r.fills if f["side"] == "SELL"] == []
    assert any(f["date"] == DAYS[71] and f["side"] == "BUY" for f in r.fills)


def test_last_rebalance_without_next_session_does_not_trade(conn):
    r = hand_run(conn, 1, 71)
    assert r.rebalance_dates == [DAYS[70], DAYS[71]] and {f["date"] for f in r.fills} == {DAYS[71]}
    assert r.targets["B0"][DAYS[71]] is not None
    assert r.metrics["B0"]["performance"]["turnover_per_rebalance"] is None


@pytest.fixture
def full_run(conn):
    seed_db(conn)
    log = []
    r = run_backtest({"B3": fake_model_factory(log)}, settings=bt_settings(), run_id="full", conn=conn)
    return conn, r, log


def test_all_targets_valid_and_no_hard_violations(full_run):
    _, r, _ = full_run
    assert r.rebalance_dates == [DAYS[70], DAYS[90], DAYS[110]]
    assert set(r.nav.columns) == {"B0", "B1", "B2", "B5", "B6", "B3", "R"}
    for s in r.nav.columns:
        assert r.metrics[s]["operations"]["hard_violations"] == 0
        assert r.nav[s].iloc[0] == 5e8
        for w in r.targets[s].values():
            if w is None:
                continue
            v = np.array(list(w.values()))
            assert v.min() >= -1e-6 and v.max() <= 0.4 + 1e-6 and v.sum() <= 1 + 1e-6
            if s != "R":
                assert v.sum() == pytest.approx(1)
            for sec in set(SECT.values()):
                assert sum(w[t] for t in TICK if SECT[t] == sec) <= 0.8 + 1e-6
    ctx_args = {"as_of": dt.date(2023, 1, 1), "tickers": TICK, "sectors": SECT, "profile": "Cân bằng", "risk_lambda": 3.0,
                "w_max": 0.4, "g_max": 0.8, "nav": 1.0, "prices": np.ones(6), "shares": np.zeros(6), "cash": 1.0,
                "unsettled": np.zeros(6), "bad_quality": set(), "non_members": set(), "stale_sessions": 0,
                "valid_view_ratio": 1.0, "drawdown": 0.0}
    cfg = get_cfg(None)
    for w in r.targets["B2"].values():
        assert not check_weights(np.array(list(w.values())), Context(**ctx_args), cfg, "B2")
    assert all(d["source"] in ("RULES", "BLOCKED") and d["status"] in ("OFF", "BLOCKED") for d in r.decisions)
    assert len(r.decisions) == 3 and r.metrics["R"]["operations"]["rate_RULES"] + r.metrics["R"]["operations"]["rate_BLOCKED"] == 1


def test_model_sees_only_causal_data_and_retrains_every_k(full_run):
    _, _, log = full_run
    assert [d for k, d in log if k == "fit"] == [DAYS[70], DAYS[110]]
    assert [d for k, d in log if k == "predict"] == [DAYS[70], DAYS[90], DAYS[110]]


def test_results_written_to_db(full_run):
    conn, r, _ = full_run
    assert conn.execute("SELECT mode, git_commit IS NOT NULL FROM dss.runs WHERE run_id = 'full'").fetchone() == ("backtest", True)
    cfg = json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = 'full'").fetchone()[0])
    assert cfg["seed"] == 42 and cfg["jev_mode"] == "OFF" and cfg["strategies"] == list(r.nav.columns)
    assert cfg["cap_basis"] == ["free_float"]
    n_days = len(r.nav)
    assert count(conn, "dss.backtest_results", "full") == 7 * n_days
    assert count(conn, "dss.backtest_metrics", "full") == 7
    assert count(conn, "dss.decisions", "full") == 3 and count(conn, "model.candidates", "full") == 3 * 6
    assert count(conn, "model.views", "full") == 3 * 6
    nav = conn.execute("SELECT nav FROM dss.backtest_results WHERE run_id = 'full' AND strategy = 'B1' ORDER BY date").df()
    assert nav["nav"].to_numpy() == pytest.approx(r.nav["B1"].to_numpy())
    m = json.loads(conn.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = 'full' AND strategy = 'B3'").fetchone()[0])
    assert set(m) == {"performance", "extended", "operations", "jev", "forecast"}
    assert m["jev"]["brier"] == "NOT RUN" and "reason" in m["jev"]
    assert m["forecast"]["n_obs"] > 0 and m["forecast"]["coverage90"] is not None
    assert "forecast" not in json.loads(conn.execute(
        "SELECT metrics FROM dss.backtest_metrics WHERE run_id = 'full' AND strategy = 'B0'").fetchone()[0])


def test_rerun_same_run_id_does_not_duplicate(full_run):
    conn, r, _ = full_run
    tables = ["dss.backtest_results", "dss.backtest_metrics", "model.views", "dss.decisions", "model.candidates",
              "dss.rule_events", "dss.orders"]
    before = {t: count(conn, t, "full") for t in tables}
    r2 = run_backtest({"B3": fake_model_factory([])}, settings=bt_settings(), run_id="full", conn=conn)
    assert {t: count(conn, t, "full") for t in tables} == before
    assert conn.execute("SELECT COUNT(*) FROM dss.runs WHERE run_id = 'full'").fetchone()[0] == 1
    assert r2.nav.equals(r.nav)


def test_rerun_refused_when_approval_exists(full_run):
    conn, _, _ = full_run
    conn.execute("INSERT INTO dss.approvals (run_id, user_id, decision) VALUES ('full', 'u', 'OK')")
    with pytest.raises(ValueError):
        run_backtest(settings=bt_settings(), strategies=["B0"], run_id="full", conn=conn)


def test_strategy_without_model_is_rejected(conn):
    seed_db(conn)
    with pytest.raises(ValueError):
        run_backtest(settings=bt_settings(), strategies=["R"], conn=conn)
    with pytest.raises(ValueError):
        run_backtest(settings=bt_settings(), strategies=["B4"], conn=conn)


def test_db_path_parameter_and_default_run_id(tmp_path):
    p = tmp_path / "p.duckdb"
    c = engine.get_conn(p)
    migrate.migrate(c)
    seed_db(c)
    try:
        r = run_backtest(settings=bt_settings(), strategies=["B0", "B5"], db_path=p)
        assert r.run_id.startswith("bt_") and count(c, "dss.backtest_metrics", r.run_id) == 2
    finally:
        engine.close()


def test_changing_data_after_t_k_does_not_change_decision_at_t_k(tmp_path):
    res = []
    for tag, tamper in (("clean", None), ("tampered", 100)):
        c = engine.get_conn(tmp_path / f"{tag}.duckdb")
        migrate.migrate(c)
        seed_db(c, tamper_from=tamper)
        res.append(run_backtest({"B3": fake_model_factory([])}, settings=bt_settings(), conn=c, run_id=tag))
        w = c.execute("SELECT final_weights FROM dss.decisions WHERE date = ? ORDER BY date", [DAYS[90].date()]).fetchone()[0]
        res[-1].r90 = w
        engine.close()
    a, b = res
    for s in a.nav.columns:
        for day in (DAYS[70], DAYS[90]):
            assert a.targets[s][day] == b.targets[s][day], (s, day)
    assert a.r90 == b.r90
    assert a.targets["B2"][DAYS[110]] != b.targets["B2"][DAYS[110]]
    assert a.nav["B1"].loc[:DAYS[99]].equals(b.nav["B1"].loc[:DAYS[99]])


NAV = pd.Series([100, 110, 99, 108.9], index=pd.bdate_range("2024-01-01", periods=4))


def test_performance_matches_formulas_on_handmade_nav():
    to = pd.Series([0.2, 0, 0.1, 0], index=NAV.index)
    cost = pd.Series([50.0, 0, 20.0, 0], index=NAV.index)
    bench = pd.Series([100, 101, 102.01, 103.0301], index=NAV.index)
    m = M.performance(NAV, to, cost, bench)
    r = np.array([0.1, -0.1, 0.1])
    ann = (108.9 / 100) ** (252 / 3) - 1
    vol = r.std(ddof=1) * np.sqrt(252)
    assert m["ann_return"] == pytest.approx(ann)
    assert m["ann_vol"] == pytest.approx(vol) and vol == pytest.approx(0.115470054 * np.sqrt(252))
    assert m["sharpe"] == pytest.approx(r.mean() * 252 / vol)
    assert m["mdd"] == pytest.approx(0.1)
    assert m["calmar"] == pytest.approx(ann / 0.1)
    assert m["sortino"] == pytest.approx(r.mean() * 252 / (np.sqrt(0.01 / 3) * np.sqrt(252)))
    assert m["cvar95"] == pytest.approx(0.1)
    assert m["turnover_per_rebalance"] == pytest.approx(0.15) and m["turnover_annual"] == pytest.approx(0.3 * 252 / 3)
    m2 = M.performance(NAV, to, cost, bench, rebalance_days=NAV.index[2:], initial_day=NAV.index[0])
    assert m2["turnover_initial"] == 0.2 and m2["turnover_per_rebalance"] == pytest.approx(0.05)
    assert m2["turnover_annual"] == pytest.approx(0.1 * 252 / 3)
    assert m["cost_total_vnd"] == 70 and m["cost_pct_initial"] == pytest.approx(0.7)
    act = r - 0.01
    assert m["tracking_error"] == pytest.approx(act.std(ddof=1) * np.sqrt(252))
    assert m["information_ratio"] == pytest.approx(act.mean() * 252 / (act.std(ddof=1) * np.sqrt(252)))
    assert M.performance(NAV, rf_annual=0.0504)["sharpe"] == pytest.approx((r.mean() - 0.0002) * 252 / vol)
    assert M.performance(NAV)["tracking_error"] is None


def test_forecast_quality_hand_values():
    recs = [{"q": [1, 2, -1, -2], "y": [10, 20, -10, -20], "skill": [0.1, 0.3, -0.1, np.nan], "sigma": [0.5] * 4},
            {"q": [3, 1, 2], "y": [30, 10, 20], "skill": None, "sigma": None}]
    m = M.forecast_quality(recs)
    err = np.array([9, 18, 9, 18, 27, 9, 18.0])
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean(err ** 2)))
    assert m["hit_rate"] == 1.0 and m["ic_spearman"] == pytest.approx(1.0)
    assert m["skill_mean"] == pytest.approx(0.1) and m["coverage90"] == 0.0 and m["n_obs"] == 7
    ok = M.forecast_quality([{"q": [1, 2, -1, -2], "y": [1, 1, -1, -1], "skill": None, "sigma": [0.5] * 4}])
    assert ok["coverage90"] == 0.5 and ok["rmse"] == pytest.approx(np.sqrt(0.5))
    assert M.forecast_quality([])["rmse"] is None


def test_operations_latency_and_violations():
    m = M.operations([10, 20, 30, 40, 50], ["RULES", "RULES", "BLOCKED", "RULES"], 0)
    assert m["latency_p50_ms"] == 30 and m["latency_p95_ms"] == pytest.approx(48)
    assert m["rate_BLOCKED"] == 0.25 and m["rate_RULES"] == 0.75 and m["rate_JEV"] == 0 and m["hard_violations"] == 0
    assert set(M.jev_not_run().values()) == {"NOT RUN", M.JEV_REASON}


def test_report_writes_md_and_xlsx_with_expected_sheets(full_run, tmp_path):
    _, r, _ = full_run
    out = tmp_path / "rep"
    db = tmp_path / "b.duckdb"
    md, xl = report.build("baseline", db=db, out=out)
    text = md.read_text(encoding="utf-8")
    assert md.name == "baseline_results.md" and "full" in text and "NOT RUN" in text
    for s in ("B0", "B1", "B2", "B3", "B5", "B6", "R"):
        assert f"| {s} |" in text
    wb = openpyxl.load_workbook(xl)
    assert wb.sheetnames == ["performance", "extended", "forecast", "operations", "jev", "runs"]
    ws = wb["performance"]
    header = [c.value for c in ws[1]]
    row = {ws.cell(row=i, column=1).value: i for i in range(2, ws.max_row + 1)}
    col = header.index("final_nav") + 1
    assert ws.cell(row=row["B1"], column=col).value == pytest.approx(r.nav["B1"].iloc[-1])
    runs = wb["runs"]
    assert [c.value for c in runs[1]][1:5] == ["run_id", "created_at", "git_commit", "seed"]
    assert runs.cell(row=2, column=2).value == "full" and runs.cell(row=2, column=5).value == 42
    with pytest.raises(ValueError):
        report.build("proposed", db=db, out=out)
    md_all, _ = report.build("all", db=db, out=out)
    assert md_all.name == "all_results.md"


def test_report_cli_and_ui_data(full_run, tmp_path, capsys):
    conn, r, _ = full_run
    report.main(["--group", "baseline", "--db", str(tmp_path / "b.duckdb"), "--out", str(tmp_path)])
    assert (tmp_path / "baseline_results.md").is_file() and (tmp_path / "tables" / "metrics.xlsx").is_file()
    eq = report.equity_figure(conn, "baseline")
    assert eq.iloc[0].eq(100).all() and set(eq.columns) == {"B0", "B1", "B2", "B3", "B5", "B6", "R"}
    dd = report.drawdown(eq)
    assert dd.max().max() <= 0 and dd["B1"].min() == pytest.approx(-r.metrics["B1"]["performance"]["mdd"])


def test_market_passed_to_models_is_index_level(conn):
    """Hợp đồng: `market["VN30"]` là mức đóng cửa chỉ số (B4 tự tính vol20, mom60, drawdown từ mức giá).
    Hồi quy: bản đầu truyền lợi suất log → s_t của B4 sai âm thầm."""
    seed_db(conn)
    seen = []

    class Spy:
        def fit(self, returns, as_of, market=None):
            return self

        def predict(self, returns, as_of, market=None):
            seen.append(market)
            n = returns.shape[1]
            return ViewSet("B3", as_of.date(), list(returns.columns), np.zeros(n), np.full(n, np.inf), np.zeros(n),
                           np.zeros(n, bool))

    run_backtest({"B3": Spy}, settings=bt_settings(), strategies=["B3"], conn=conn, run_id="spy")
    idx = repository.load_index(seen[0].index.max(), conn=conn)
    assert seen and (seen[0]["VN30"] > 100).all()
    pd.testing.assert_series_equal(seen[0]["VN30"].astype(float), idx["VN30"].astype(float), check_names=False)


def test_forecast_quality_scores_only_kept_views():
    """Hồi quy (chạy thật): mã không giữ view có q = 0, σ̂ = inf → nếu tính vào thì hit rate bị kéo xuống
    (~21%) và độ phủ 90% bị thổi lên. Chỉ chấm view được giữ; báo thêm kept_rate."""
    rec = {"q": np.array([0.1, 0.0, -0.1, 0.05]), "y": np.array([0.2, 0.3, -0.1, -0.4]),
           "skill": np.array([0.1, -0.2, 0.1, 0.1]), "sigma": np.array([0.2, np.inf, 0.2, 0.01]),
           "kept": np.array([True, False, True, True])}
    fq = M.forecast_quality([rec])
    assert fq["n_obs"] == 3 and fq["kept_rate"] == pytest.approx(3 / 4)
    assert fq["hit_rate"] == pytest.approx(2 / 3)
    assert fq["coverage90"] == pytest.approx(2 / 3)


def test_report_build_keeps_foreign_sheets(tmp_path, conn):
    """`report.build` chỉ thay sheet của nó, giữ sheet do script khác thêm vào metrics.xlsx (vd. horizon, band)."""
    import openpyxl
    import pandas as pd

    from app.backtest import report
    seed_db(conn)
    run_backtest({"B3": fake_model_factory([])}, settings=bt_settings(), run_id="rk", conn=conn)
    (tmp_path / "tables").mkdir()
    xl = tmp_path / "tables" / "metrics.xlsx"
    with pd.ExcelWriter(xl, engine="openpyxl") as xw:
        pd.DataFrame({"a": [1]}).to_excel(xw, sheet_name="horizon")
    report.build(group="all", db=tmp_path / "b.duckdb", out=tmp_path)
    assert "horizon" in openpyxl.load_workbook(xl).sheetnames


def test_latest_runs_ignores_horizon_sensitivity_runs(conn):
    """Run độ nhạy `horizon_*` (cùng tên chiến lược, H khác) không được thay run chính trong latest_runs."""
    from app.backtest import report
    seed_db(conn)
    run_backtest({"B3": fake_model_factory([])}, settings=bt_settings(), run_id="main_run", conn=conn)
    run_backtest({"B3": fake_model_factory([])}, settings=bt_settings(), run_id="horizon_H5_x_b3", conn=conn)
    ids = {r["strategy"]: r["run_id"] for r in report.latest_runs(conn)}
    assert ids and all(v == "main_run" for v in ids.values())
