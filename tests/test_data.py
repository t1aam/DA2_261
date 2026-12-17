"""Thu thập dữ liệu VCI (offline: fixture JSON thật trong tests/fixtures/vci + httpx.MockTransport)."""
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from app.data import jobs, quality
from app.data.preprocess import align_calendar, drop_prelisting, process_prices, to_vnd
from app.data.vci_client import HEADERS, VciBlocked, VciClient, VciError
from app.db import engine

FIX = Path(__file__).parent / "fixtures" / "vci"


def _load(name):
    return json.load(open(FIX / name, encoding="utf-8"))


BARS = _load("ohlcv.json")
N = len(BARS["FPT"]["t"])
DAY = lambda i: pd.Timestamp(int(BARS["FPT"]["t"][i]), unit="s").date()


def make_transport(members=None, scale=None, calls=None):
    """Server giả: gap-chart cắt theo `to`/`countBack`; `scale` = {chỉ số nến: hệ số} giả lập điều chỉnh hồi tố."""
    members = members if members is not None else _load("members.json")

    def handler(req):
        if calls is not None:
            calls.append((req.method, req.url.path))
        p = req.url.path
        if p.endswith("gap-chart"):
            b = json.loads(req.content)
            src = BARS[b["symbols"][0]]
            idx = [i for i, t in enumerate(src["t"]) if int(t) <= b["to"]][-b["countBack"]:]
            f = lambda k, i: src[k][i] * ((scale or {}).get(i, 1.0) if k in "ohlc" else 1)
            return httpx.Response(200, json=[{"symbol": src["symbol"], **{k: [f(k, i) for i in idx] for k in "ohlcv"},
                                              "t": [src["t"][i] for i in idx]}])
        if p.endswith("getByGroup"):
            return httpx.Response(200, json=[{"symbol": s} for s in members])
        ok = lambda d: httpx.Response(200, json={"successful": True, "data": d})
        if p.endswith("search-bar"):
            return ok(_load("icb.json"))
        if p.endswith("company/details"):
            return ok(_load("details_fpt.json"))
        if p.endswith("statistics-financial"):
            return ok(_load("stats_fpt.json"))
        if p.endswith("events"):
            return ok({"content": _load("events_fpt.json"), "last": True})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def client(transport, **kw):
    return VciClient(transport=transport, pause=0, sleep=lambda s: None, **kw)


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "t.duckdb")
    yield c
    engine.close()


def run(mode, conn, today, transport=None, n=2, **kw):
    return jobs.run(mode, client(transport or make_transport(**kw)), conn, today=today, start="2026-07-01", n_members=n)


def count(conn, sql="SELECT COUNT(*) FROM market.prices_daily"):
    return conn.execute(sql).fetchone()[0]


def test_headers_have_no_personal_info():
    assert set(HEADERS) == {"Accept", "Accept-Language", "Content-Type", "Origin", "Referer", "User-Agent"}
    assert "Mozilla" in HEADERS["User-Agent"]


def test_ict_date_from_utc_midnight_bar():
    df = VciClient.to_frame({"t": ["1794441600"], "o": [1.0], "h": [1.0], "l": [1.0], "c": [1.0], "v": [1]})
    assert df["date"].iloc[0] == pd.Timestamp("2026-11-12")


def test_get_ohlcv_filters_start_and_parses():
    c = client(make_transport())
    df = c.get_ohlcv("FPT", DAY(60), DAY(N - 1))
    assert df["date"].min() == pd.Timestamp(DAY(60)) and len(df) == N - 60
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_retry_5xx_then_ok():
    n, sleeps = [0], []

    def h(req):
        n[0] += 1
        return httpx.Response(503) if n[0] <= 2 else httpx.Response(200, json=[{"symbol": "ACB"}])
    c = VciClient(transport=httpx.MockTransport(h), pause=0, sleep=sleeps.append)
    assert c.get_vn30_members() == ["ACB"]
    assert c.retries == 2 and sleeps[:2] == [1, 2]


def test_5xx_exhausted_raises():
    c = client(httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(VciError):
        c.get_vn30_members()
    assert c.retries == 3 and c.failures == 1


def test_429_honours_retry_after_capped():
    seq, sleeps = [httpx.Response(429, headers={"Retry-After": "99"}), httpx.Response(200, json=[])], []
    c = VciClient(transport=httpx.MockTransport(lambda r: seq.pop(0)), pause=0, sleep=sleeps.append)
    c.get_vn30_members()
    assert sleeps[0] == 30.0 and c.retries == 1


def test_cloudflare_1015_waits_at_least_30s():
    seq, sleeps = [httpx.Response(403 + 0, text="x"), ], []
    seq = [httpx.Response(400, text="error code: 1015"), httpx.Response(200, json=[])]
    c = VciClient(transport=httpx.MockTransport(lambda r: seq.pop(0)), pause=0, sleep=sleeps.append)
    c.get_vn30_members()
    assert sleeps[0] >= 30


def test_403_not_retried():
    n = [0]

    def h(req):
        n[0] += 1
        return httpx.Response(403)
    c = client(httpx.MockTransport(h))
    with pytest.raises(VciBlocked):
        c.get_vn30_members()
    assert n[0] == 1 and c.retries == 0


def test_network_error_retried():
    n = [0]

    def h(req):
        n[0] += 1
        if n[0] == 1:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, json=[])
    c = client(httpx.MockTransport(h))
    assert c.get_vn30_members() == [] and c.retries == 1


def test_iq_envelope_unsuccessful_raises():
    c = client(httpx.MockTransport(lambda r: httpx.Response(200, json={"successful": False, "msg": "x", "data": None})))
    with pytest.raises(VciError):
        c.get_company("FPT")


def _frame(closes):
    d = pd.DataFrame({"close": closes})
    return d.assign(open=d.close, high=d.close, low=d.close, date=pd.bdate_range("2026-01-05", periods=len(d)),
                    volume=1)


def test_quality_flags():
    f = quality.flag_quality(_frame([100, 101, 102, 103, 130.0, 131, 0.0, 132]))
    assert list(f) == ["OK"] * 4 + ["BAD_JUMP", "OK", "BAD_PRICE", "OK"]
    assert list(quality.flag_quality(_frame([100, 150, 100, 100, 114]))) == ["OK"] * 5
    assert quality.flag_quality(_frame([100, 100, 100, 100, 120]))[4] == "BAD_JUMP"
    assert quality.flag_quality(_frame([100, 100, 100, 100, 108]), limit=0.07)[4] == "BAD_JUMP"


def test_to_vnd_detects_thousand_unit():
    with pytest.raises(ValueError):
        to_vnd(_frame([49.5] * 25))
    assert to_vnd(_frame([49500.0] * 25))["close"].iloc[0] == 49500


def test_process_prices_drops_bad_and_aligns():
    raw = _frame([50000.0, 50100, 0.0, 50200, 50300])
    cal = raw["date"].drop(3)
    out, n_bad = process_prices(raw, cal)
    assert n_bad == 1 and len(out) == 3
    assert not out.isna().any().any() and (out[["open", "high", "low", "close", "adj_close"]] > 0).all().all()
    assert (out["adj_close"] == out["close"]).all()
    assert len(align_calendar(raw, cal)) == 4


def test_drop_prelisting_backfill_only_when_long():
    d = _frame([100.0] * 60)
    d["volume"] = [0] * 30 + [10] * 30
    assert len(drop_prelisting(d)) == 32
    d["volume"] = [0] * 2 + [10] * 58
    assert len(drop_prelisting(d)) == 60
    d["volume"] = [0] * 30 + [5, 0, 5, 0, 5, 0, 5, 0, 5, 0] + [10] * 20
    assert len(drop_prelisting(d)) == 24


def test_full_loads_only_vn30_clean(conn):
    run("full", conn, DAY(N - 1))
    assert {r[0] for r in conn.execute("SELECT DISTINCT ticker FROM market.prices_daily").fetchall()} == {"FPT", "VCB"}
    assert count(conn) > 0
    assert count(conn, "SELECT COUNT(*) FROM market.prices_daily WHERE close <= 0 OR close IS NULL "
                       "OR adj_close IS NULL OR open IS NULL OR volume IS NULL") == 0
    assert dict(conn.execute("SELECT ticker, icb_sector FROM market.tickers").fetchall()) == {
        "FPT": "Công nghệ Thông tin", "VCB": "Ngân hàng"}
    assert count(conn, "SELECT COUNT(DISTINCT index_code) FROM market.index_daily") == 2
    assert count(conn, "SELECT COUNT(*) FROM market.market_cap WHERE ticker = 'FPT'") == 3


def test_full_twice_no_duplicates(conn):
    run("full", conn, DAY(N - 1))
    snap = [count(conn, f"SELECT COUNT(*) FROM market.{t}") for t in
            ("prices_daily", "index_daily", "market_cap", "tickers", "vn30_membership")]
    run("full", conn, DAY(N - 1))
    assert snap == [count(conn, f"SELECT COUNT(*) FROM market.{t}") for t in
                    ("prices_daily", "index_daily", "market_cap", "tickers", "vn30_membership")]


def test_run_daily_after_full_adds_only_new_sessions(conn):
    run("full", conn, DAY(N - 6))
    n0 = count(conn)
    old = conn.execute("SELECT ticker, date, close, quality_flag FROM market.prices_daily ORDER BY 1, 2").df()
    r = run("incremental", conn, DAY(N - 1))
    assert count(conn) == n0 + 2 * 5 and r["status"] == "OK"
    assert count(conn, "SELECT COUNT(*) FROM market.index_daily WHERE index_code = 'VNINDEX'") == \
        count(conn, "SELECT COUNT(DISTINCT date) FROM market.prices_daily WHERE ticker = 'FPT'")
    new = conn.execute("SELECT ticker, date, close, quality_flag FROM market.prices_daily ORDER BY 1, 2").df()
    assert new.merge(old, on=["ticker", "date"], suffixes=("", "_o")).eval("close == close_o").all()
    run("incremental", conn, DAY(N - 1))
    assert count(conn) == n0 + 2 * 5


def test_run_daily_reloads_ticker_when_history_restated(conn):
    run("full", conn, DAY(N - 6))
    first_close = conn.execute("SELECT close FROM market.prices_daily WHERE ticker='FPT' ORDER BY date").fetchone()[0]
    scale = {i: 0.9 for i in range(N - 6)}
    r = run("incremental", conn, DAY(N - 1), scale=scale)
    got = conn.execute("SELECT close FROM market.prices_daily WHERE ticker='FPT' ORDER BY date").fetchone()[0]
    assert got == pytest.approx(first_close * 0.9)
    assert count(conn, "SELECT COUNT(*) FROM market.ingestion_log WHERE error LIKE 'RESTATED%'") == 2
    assert r["status"] == "OK"


def test_membership_valid_from_first_price_and_changes(conn):
    run("full", conn, DAY(N - 1))
    rows = conn.execute("SELECT ticker, valid_from, valid_to FROM market.vn30_membership ORDER BY 1").fetchall()
    first = dict(conn.execute("SELECT ticker, MIN(date) FROM market.prices_daily GROUP BY 1").fetchall())
    assert [(t, f, v) for t, f, v in rows] == [("FPT", first["FPT"], None), ("VCB", first["VCB"], None)]
    run("incremental", conn, DAY(N - 1), members=["FPT"], n=1)
    assert conn.execute("SELECT valid_to FROM market.vn30_membership WHERE ticker='VCB'").fetchone()[0] is not None
    assert conn.execute("SELECT valid_to FROM market.vn30_membership WHERE ticker='FPT'").fetchone()[0] is None


def test_wrong_basket_size_raises(conn):
    with pytest.raises(VciError):
        jobs.run("full", client(make_transport(members=["FPT"])), conn, today=DAY(N - 1), n_members=2)


def test_blocked_is_logged_and_raised(conn):
    base = make_transport()

    def h(req):
        return httpx.Response(403) if req.url.path.endswith("gap-chart") else base.handle_request(req)
    with pytest.raises(VciBlocked):
        jobs.run("full", client(httpx.MockTransport(h)), conn, today=DAY(N - 1), start="2026-07-01", n_members=2)
    assert conn.execute("SELECT status FROM market.ingestion_log WHERE ticker = '*'").fetchone()[0] == "BLOCKED"


def test_ticker_error_continues_and_logs(conn):
    base = make_transport()

    def h(req):
        if req.url.path.endswith("gap-chart") and b'"VCB"' in req.content:
            return httpx.Response(400)
        return base.handle_request(req)
    r = jobs.run("full", client(httpx.MockTransport(h)), conn, today=DAY(N - 1), start="2026-07-01", n_members=2)
    assert r["status"] == "PARTIAL" and "VCB" in r["errors"]
    assert count(conn, "SELECT COUNT(*) FROM market.ingestion_log WHERE ticker='VCB' AND status='ERROR'") == 1
    assert count(conn, "SELECT COUNT(*) FROM market.prices_daily WHERE ticker='FPT'") > 0


def test_ingestion_log_summary_has_retries(conn):
    r = run("full", conn, DAY(N - 1))
    err = conn.execute("SELECT error FROM market.ingestion_log WHERE run_id = ? AND ticker = '*'", [r["run_id"]]).fetchone()[0]
    assert "retries=0" in err


def test_export_raw_matches_and_never_overwrites(conn, tmp_path):
    run("full", conn, DAY(N - 1))
    out = tmp_path / "raw"
    res = jobs.export_raw(conn, out)
    assert res["prices_daily"] == (count(conn), True)
    assert len(pd.read_parquet(out / "prices_daily.parquet")) == count(conn)
    mtime = (out / "prices_daily.parquet").stat().st_mtime_ns
    res2 = jobs.export_raw(conn, out)
    assert res2["prices_daily"][1] is False and (out / "prices_daily.parquet").stat().st_mtime_ns == mtime


def test_default_end_before_close_uses_yesterday():
    from datetime import datetime, timedelta, timezone
    ict = timezone(timedelta(hours=7))
    assert jobs.default_end(datetime(2026, 11, 13, 10, 0, tzinfo=ict)).isoformat() == "2026-11-12"
    assert jobs.default_end(datetime(2026, 11, 13, 16, 0, tzinfo=ict)).isoformat() == "2026-11-13"
