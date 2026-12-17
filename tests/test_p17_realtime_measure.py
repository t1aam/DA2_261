"""Đo thời gian thực: instrumentation không đổi giá trị trả về cũ, cột/log mới được ghi; bench chạy với dữ liệu tổng hợp.
Không mạng thật (httpx.MockTransport), không Jev (MockJev), không ghi data/*.duckdb hay data/intraday.sqlite."""
# ruff: noqa: F811
import csv
import json
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from app.data import intraday
from app.data import intraday_store as store
from app.db import engine
from app.models import hypernet_lstm as hl
from app.models import nowcast as NC
from tests.test_api import HOLD as HOLD_T
from tests.test_api import client, setup_body  # noqa: F401
from tests.test_e2e import decide, jev
from tests.test_intraday_store import _px, offline, sc  # noqa: F401
from tests.test_nets import B4
from tests.test_nowcast import fitted  # noqa: F401
from tests.test_p2core_integration import cfg_for, world
from tests.test_ui import TICK, conn, page  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import intraday_collector as C
import run_latency_bench as B


def rd(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_csv(name):
    return rd(store.latency_log_dir() / name)


def _tr(handler):
    return httpx.MockTransport(handler)


def test_post_timing_ok_keeps_return_value():
    intraday.TIMING.clear()
    tr = _tr(lambda r: httpx.Response(200, json=[{"s": "AAA", "c": 10.0, "ref": 9.0}]))
    df = intraday.latest_prices(None, transport=tr, now=datetime(2026, 11, 25, 10))
    assert list(df["ticker"]) == ["AAA"] and list(df.columns) == ["ticker", "price", "time", "source"]
    (path, t_send, ms, kind), = intraday.TIMING
    assert path.endswith("/group") and t_send > 0 and ms >= 0 and kind == "ok"


@pytest.mark.parametrize("handler, kind", [
    (lambda r: httpx.Response(503, json={}), "http_503"),
    (lambda r: httpx.Response(200, content=b"<html>"), "json"),
    (lambda r: (_ for _ in ()).throw(httpx.ConnectTimeout("t")), "timeout"),
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("x")), "net"),
])
def test_post_timing_error_kinds_and_still_returns_none(handler, kind):
    intraday.TIMING.clear()
    assert intraday.latest_prices(None, transport=_tr(handler)) is None
    assert [k for *_, k in intraday.TIMING] == [kind]


def test_collector_log_migrates_old_db_and_keeps_old_rows(tmp_path):
    p = tmp_path / "old.sqlite"
    old = sqlite3.connect(p)
    old.execute("CREATE TABLE collector_log (ts TEXT NOT NULL, status TEXT NOT NULL, n INTEGER, note TEXT)")
    old.execute("INSERT INTO collector_log VALUES ('2026-11-25 10:00:00', 'OK', 30, '')")
    old.commit()
    old.close()
    c = store.connect(p)
    cols = [r[1] for r in c.execute("PRAGMA table_info(collector_log)")]
    assert cols[:4] == ["ts", "status", "n", "note"] and set(store.LOG_COLS) <= set(cols)
    assert c.execute("SELECT ms_fetch, reason FROM collector_log").fetchone() == (None, None)
    store.log(c, "OK", 30, "", datetime(2026, 11, 25, 10, 0, 15), ms_fetch=12.5, ms_write=1.5, reason=None, bogus=1)
    store.log(c, "NGOAI_GIO", 0, "x", datetime(2026, 11, 25, 10, 0, 30))
    assert c.execute("SELECT ms_fetch, ms_write FROM collector_log WHERE ts LIKE '%:15'").fetchone() == (12.5, 1.5)
    assert list(store.status(c, 5).columns) == ["ts", "status", "n", "note"]
    c.close()
    store.connect(p).close()


def test_latest_adds_age_without_changing_columns(sc):
    store.save_snapshot(sc, _px("2026-11-25 10:00:00", {"AAA": 10.0}))
    got = store.latest(sc, ["AAA"], datetime(2026, 11, 25, 10, 0, 7), 120)
    assert list(got.columns) == ["ticker", "price", "time"] and got.attrs["age_s"] == 7.0


def test_collect_once_records_timing(sc):
    now = datetime(2026, 11, 25, 10)

    def prices(_, now=None):
        intraday.TIMING.append(("/p", 1.0, 120.0, "ok"))
        return _px(now, {"AAA": 10.0})
    assert C.collect_once(sc, now, prices, lambda: None) == 1
    r = sc.execute("SELECT status, n, t_send, t_recv, ms_fetch, ms_write, reason, req_ms FROM collector_log").fetchone()
    assert r[:2] == ("OK", 1) and r[2] and r[3] and r[4] >= 0 and r[5] >= 0 and r[6] is None
    assert json.loads(r[7]) == [["/p", 120.0, "ok"]]


def test_collect_once_error_reason_in_note_and_column(sc):
    def prices(_, now=None):
        intraday.TIMING.append(("/p", 1.0, 5000.0, "timeout"))
    assert C.collect_once(sc, datetime(2026, 11, 25, 10), prices, lambda: None) == 0
    note, reason, ms = sc.execute("SELECT note, reason, ms_fetch FROM collector_log").fetchone()
    assert note == "không lấy được bảng giá VCI (timeout)" and reason == "timeout" and ms >= 0


def test_collect_once_with_board_and_futures_writes_both_timings(sc):
    board = pd.DataFrame({"symbol": ["AAA"], "foreign_buy_vol": [1.0], "foreign_sell_vol": [2.0], "foreign_buy_val": [3.0],
                          "foreign_sell_val": [4.0], "room": [np.nan]})
    assert C.collect_once(sc, datetime(2026, 11, 25, 10), lambda _, now=None: _px(now, {"AAA": 1.0}), lambda: None,
                          fetch_board=lambda s: board, fetch_futures=lambda: None) == 1
    ms_fetch, ms_write = sc.execute("SELECT ms_fetch, ms_write FROM collector_log").fetchone()
    assert ms_fetch >= 0 and ms_write > 0


def test_nowcast_splits_extend_and_predict(fitted):
    m, r, mk = fitted
    close = pd.Series(100.0, index=r.columns)
    nc = NC.nowcast(m, r, mk, close.to_dict(), close, None, r.index[-1] + pd.offsets.BDay(1))
    assert nc.ms == nc.ms_predict > 0 and nc.ms_extend >= 0 and nc.coverage == 1.0


def test_log_read_writes_csv_and_never_raises(sc, tmp_path, monkeypatch):
    store.log_read("page8_render", "store", 3.2, 12.3456)
    row, = read_csv("monitor_latency.csv")
    assert row["kind"] == "page8_render" and row["source"] == "store" and float(row["age_s"]) == 3.2 and row["ms"] == "12.346"
    f = tmp_path / "la_file"
    f.write_text("x")
    monkeypatch.setenv("LATENCY_LOG_DIR", str(f))
    store.log_read("x", "-", None, 1.0)


def test_api_monitor_logs_response_time_without_changing_body(client, monkeypatch):
    from app.api import routes_monitor
    body = {"setup": setup_body(), "live": False}
    r = client.post("/api/monitor", json=body)
    assert r.status_code == 200
    row, = read_csv("monitor_latency.csv")
    assert row["kind"] == "api_monitor" and row["source"] == "close" and float(row["ms"]) > 0
    px = pd.DataFrame({"ticker": list(TICK), "price": 1000.0, "time": pd.Timestamp.now(), "source": "s"})
    px.attrs["age_s"] = 4.5
    monkeypatch.setattr(routes_monitor, "store_prices", lambda t: px)
    monkeypatch.setattr(routes_monitor.intraday, "latest_index", lambda *a, **k: None)
    assert client.post("/api/monitor", json={**body, "live": True}).status_code == 200
    last = read_csv("monitor_latency.csv")[-1]
    assert last["source"] == "store" and float(last["age_s"]) == 4.5


def test_page8_logs_render_time(conn, offline):
    from app.ui import data as D
    c = store.connect()
    now = datetime.now(intraday.ICT).replace(tzinfo=None)
    for k, dt in enumerate((30, 15, 0)):
        store.save_snapshot(c, _px(now - timedelta(seconds=dt), {TICK[0]: 20000.0 + 100 * k, TICK[2]: 15000.0}))
    c.close()
    at = page("8_Theo_doi.py")
    s = D.default_setup()
    at.session_state["setup"] = D.Setup(s.capital, s.profile, s.risk_lambda, s.w_max, s.g_max, ((TICK[0], 1000.0), (TICK[2], 500.0)))
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    row = [r for r in read_csv("monitor_latency.csv") if r["kind"] == "page8_render"][-1]
    assert row["source"] == "store" and 0 <= float(row["age_s"]) < 60 and float(row["ms"]) > 0


def test_decide_session_logs_elapsed_for_live_only(conn):
    *_, res = decide(conn, jev(), "p17a")
    row, = read_csv("decide_latency.csv")
    assert row["run_id"] == "p17a" and row["status"] == res.decision.status and row["jev_mode"] == "ENFORCE"
    assert float(row["elapsed_ms"]) >= float(row["ms_compute"]) > 0 and datetime.fromisoformat(row["finished_at"])
    c2, mu, sig, pi = world()
    from app.dss import session
    session.decide_session(c2, mu, sig, pi, jev(), cfg=cfg_for("ENFORCE"), conn=conn, run_id="p17b", mode="backtest")
    assert len(read_csv("decide_latency.csv")) == 1


def test_summarize_ci_and_p99_gate():
    x = np.random.default_rng(1).lognormal(size=200)
    s = B.summarize(x)
    assert s["n"] == 200 and s["p99"] is None and s["p50_lo"] <= s["p50"] <= s["p50_hi"] and s["p95_lo"] <= s["p95"] <= s["p95_hi"]
    big = B.summarize(np.random.default_rng(2).lognormal(size=1000))
    assert big["p99"] is not None and big["p99_lo"] <= big["p99"] <= big["p99_hi"]
    const = B.summarize([5.0] * 10)
    assert const["p50"] == const["p50_lo"] == const["p50_hi"] == 5.0
    assert B.summarize([None, float("nan")]) == {"n": 0}


def test_replay_on_synthetic_ticks(fitted, tmp_path):
    m, r, mk = fitted
    close = pd.Series(100.0, index=r.columns)
    info = {"model": m, "ret": r, "mkt": mk, "close": close, "base": m.predict(r, r.index[-1], mk),
            "day": r.index[-1] + pd.offsets.BDay(1)}
    src = tmp_path / "src.sqlite"
    c = store.connect(src)
    t0 = datetime(2026, 11, 26, 9, 30)
    for k in range(12):
        ts = t0 + timedelta(seconds=15 * k)
        store.save_snapshot(c, _px(ts, {t: 100.0 + k * 0.1 for t in r.columns}), (1000.0 + k, pd.Timestamp(ts)))
    store.save_snapshot(c, _px(datetime(2026, 11, 27, 9, 30), {t: 1.0 for t in r.columns}))
    c.close()
    rows, table, _ = B.replay(info, src, "2026-11-26", 8, 2, [1, 10, 100])
    assert len(rows) == 8 and all(x["ms"] > 0 and x["age_s"] == 1.0 for x in rows) and "lag_ms_x100" in rows[0]
    assert [t["speed"] for t in table] == [1, 10, 100]
    assert table[2]["throughput_per_s"] >= table[0]["throughput_per_s"]
    assert all(x["lag_ms_x1"] >= x["ms"] - 1e-6 for x in rows)
    with pytest.raises(SystemExit):
        B.replay(info, src, "2026-11-26", 8, 50, [1])


def test_bench_main_small_n_on_db_copy(conn, tmp_path, monkeypatch):
    src = engine.db_path()
    engine.close()
    before = src.stat().st_mtime_ns
    out = tmp_path / "out"
    B.main(["--db", str(src), "--n", "2", "--warmup", "1", "--out", str(out)], factory=lambda: hl.HypernetLSTMViews(**B4))
    for name in ("predict", "nowcast", "recommend_mock"):
        rows = rd(out / f"samples_{name}.csv")
        assert len(rows) == 2 and all(float(x["ms"]) > 0 for x in rows)
    nc = rd(out / "samples_nowcast.csv")[0]
    assert float(nc["ms_predict"]) > 0 and "ms_extend" in nc
    rec = rd(out / "samples_recommend_mock.csv")
    assert {x["label"] for x in rec} == {"MOCK"} and len({x["ms"] for x in rec}) == 2
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "MOCK" in summary and "n/a" in summary and json.loads((out / "config.json").read_text(encoding="utf-8"))["n"] == 2
    assert (out / "decide_latency.csv").exists()
    assert src.stat().st_mtime_ns == before


def test_bench_cold_aggregates_child_samples(tmp_path, monkeypatch):
    src = tmp_path / "s.duckdb"
    src.write_bytes(b"x")
    calls = []

    class P:
        returncode, stderr = 0, ""
        stdout = "log\nCOLD " + json.dumps({"import_ms": 1.0, "connect_ms": 2.0, "fit_ms": 3.0, "build_total_ms": 4.0, "first_nowcast_ms": 5.0})

    monkeypatch.setattr(B.subprocess, "run", lambda *a, **k: calls.append(a) or P())
    monkeypatch.setattr(B, "machine_config", lambda: {"time": "t"})
    B.main(["--cold", "--db", str(src), "--n", "3", "--out", str(tmp_path / "o")])
    rows = rd(tmp_path / "o" / "samples_cold.csv")
    assert len(calls) == 3 and len(rows) == 3 and float(rows[0]["fit_ms"]) == 3.0 and float(rows[0]["ms"]) > 0


def test_real_jev_requires_explicit_yes(monkeypatch, tmp_path):
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    with pytest.raises(SystemExit):
        B.main(["--real-jev", "--out", str(tmp_path)])


def _bundle(conn, mode="ENFORCE"):
    import copy

    from app.ui import data as D
    b = D.build_bundle(conn, D.default_setup(), None, D.latest_date(conn))
    cfg = copy.deepcopy(b.cfg)
    cfg["settings"]["jev"]["mode"] = mode
    return b, cfg


def _mock():
    from app.dss.monitoring.jev_client import MockJev
    from tests.test_p2core_integration import make_answers
    return MockJev(lambda s, q: make_answers(s, q))


def _prices(b, f=1.0):
    return {t: float(p) * f for t, p in zip(b.ctx.tickers, b.ctx.prices, strict=True)}


def test_intraday_same_key_reuses_jev_and_changed_key_calls(conn, monkeypatch):
    from app.dss import intraday as ID
    b, cfg = _bundle(conn)
    cl, st = _mock(), ID.IntradayState()
    r1 = ID.decide_intraday(b, _prices(b), None, st, cl, cfg=cfg)
    n1 = len(cl.calls)
    assert n1 >= 1 and r1.jev_called == n1 and r1.key_changed
    r2 = ID.decide_intraday(b, _prices(b), None, st, cl, cfg=cfg)
    assert not r2.key_changed and r2.jev_called == 0 and r2.jev_reused >= 1 and len(cl.calls) == n1
    assert r2.decision.portfolio == r1.decision.portfolio and np.allclose(r2.decision.weights, r1.decision.weights)
    monkeypatch.setattr(ID, "decision_key", lambda *a: ("khac", st.ticks))
    r3 = ID.decide_intraday(b, _prices(b), None, st, cl, cfg=cfg)
    assert r3.key_changed and r3.jev_called >= 1 and len(cl.calls) > n1
    assert (st.ticks, st.jev_called) == (3, len(cl.calls)) and st.jev_reused == r2.jev_reused + r3.jev_reused


def test_decision_key_changes_with_feasible_set_warnings_decision_and_best():
    from types import SimpleNamespace as NS

    from app.dss import intraday as ID
    from app.dss.rules.engine import RuleEvent
    from app.dss.types import Candidate

    def cs(ok_b=True, vol_b=0.1):
        return [Candidate("HOLD", np.zeros(1), {"exp_ret_h": 0.0, "vol_h": 0.1}, True),
                Candidate("B", np.zeros(1), {"exp_ret_h": 0.05, "vol_h": vol_b, "est_cost": 0.001}, ok_b)]
    ctx, rd = NS(risk_lambda=2.0), NS(portfolio="B", action="REBALANCE")
    base = ID.decision_key(ctx, cs(), [], rd)
    assert ID.decision_key(ctx, cs(), [], rd) == base
    assert ID.decision_key(ctx, cs(ok_b=False), [], rd) != base
    assert ID.decision_key(ctx, cs(), [RuleEvent("R10", "soft", "B", "x")], rd) != base
    assert ID.decision_key(ctx, cs(), [], NS(portfolio="HOLD", action="HOLD")) != base
    assert ID.decision_key(ctx, cs(vol_b=0.5), [], rd) != base
    assert ID.decision_key(ctx, cs(vol_b=0.1001), [], rd) == base


def test_intraday_weights_pass_hard_rules_timing_fields_and_csv(conn):
    from app.dss import intraday as ID
    from app.dss.rules.engine import check_weights
    b, cfg = _bundle(conn)
    for f in (1.0, 0.93, 1.08):
        res = ID.decide_intraday(b, _prices(b, f), None, ID.IntradayState(), _mock(), cfg=cfg, deadline_ms=1e9)
        if res.decision.weights is not None:
            assert check_weights(res.decision.weights, res.ctx, cfg, "FINAL", hold=res.decision.portfolio == "HOLD") == []
        assert {"ms_nowcast", "ms_fast", "ms_rules", "ms_jev", "ms_orders", "ms_e2e", "deadline_met"} <= set(res.timing)
        assert res.timing["deadline_met"] is True and res.timing["ms_e2e"] >= res.timing["ms_fast"] > 0
    assert ID.decide_intraday(b, _prices(b), None, ID.IntradayState(), _mock(), cfg=cfg, deadline_ms=0).timing["deadline_met"] is False
    ID.log_tick(res, "2026-11-26T10:00:00", "ENFORCE", "MOCK")
    row, = read_csv("intraday_decide.csv")
    assert row["jev_label"] == "MOCK" and float(row["ms_e2e"]) > 0 and row["jev_called"] == str(res.jev_called)


def test_intraday_jev_off_never_calls_client(conn):
    from app.dss import intraday as ID
    b, cfg = _bundle(conn, "OFF")
    res = ID.decide_intraday(b, _prices(b), None, ID.IntradayState(), None, cfg=cfg)
    assert res.jev_called == 0 and res.decision.source in ("RULES", "BLOCKED")


def test_bench_replay_decide_small_n(conn, tmp_path):
    src = engine.db_path()
    engine.close()
    sq = tmp_path / "ticks.sqlite"
    c = store.connect(sq)
    for k in range(6):
        store.save_snapshot(c, _px(datetime(2026, 11, 26, 9, 30) + timedelta(seconds=15 * k), {t: 20000.0 + 10 * k for t in TICK}))
    c.close()
    out = tmp_path / "o"
    B.main(["--db", str(src), "--n", "3", "--warmup", "1", "--replay-date", "2026-11-26", "--decide", "--intraday-db", str(sq),
            "--out", str(out), "--speeds", "1", "100"], factory=lambda: hl.HypernetLSTMViews(**B4))
    rows = rd(out / "samples_replay_2026-11-26.csv")
    assert len(rows) == 3 and all(float(r["ms_fast"]) > 0 and "jev_called" in r and "ms_jev" in r for r in rows)
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "đạt hạn chót" in summary and "MOCK" in summary and "ms_rules" in summary
    assert (out / "intraday_decide.csv").exists()


def test_api_monitor_intraday_recommendation(client, monkeypatch):
    from app.api import routes_monitor
    body = {"setup": setup_body(), "live": True}
    px = pd.DataFrame({"ticker": [t for t, _ in HOLD_T], "price": 20000.0, "time": pd.Timestamp.now(), "source": "s"})
    monkeypatch.setattr(routes_monitor, "store_prices", lambda t: px)
    monkeypatch.setattr(routes_monitor.intraday, "latest_index", lambda *a, **k: None)
    r = client.post("/api/monitor", json=body).json()
    iv = r["intraday"]
    assert "error" not in iv and iv["note"].startswith("Chỉ tham khảo") and iv["ms"] > 0 and iv["status"]
    assert all(w["target"] >= 0 for w in iv["weights"])
    assert client.post("/api/monitor", json={**body, "live": False}).json()["intraday"] is None

