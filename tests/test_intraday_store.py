"""Kho giá trong phiên SQLite, bộ thu thập nền (đồng hồ/mạng giả), trang 8 đọc kho khi có giá mới."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from app.data import intraday
from app.data import intraday_store as store
from app.ui import data as D
from tests.test_ui import TICK, conn, page  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import intraday_collector as C


@pytest.fixture
def sc(tmp_path, monkeypatch):
    monkeypatch.setenv("INTRADAY_DB_PATH", str(tmp_path / "i.sqlite"))
    c = store.connect()
    yield c
    c.close()


def _px(ts, prices):
    return pd.DataFrame({"ticker": list(prices), "price": list(prices.values()), "time": pd.Timestamp(ts)})


def test_trading_time_and_next_open():
    wed = datetime(2026, 11, 25)
    assert store.is_trading_time(wed.replace(hour=9, minute=0)) and store.is_trading_time(wed.replace(hour=14, minute=45))
    assert not store.is_trading_time(wed.replace(hour=12)) and not store.is_trading_time(wed.replace(hour=14, minute=46))
    assert not store.is_trading_time(datetime(2026, 11, 28, 10))
    assert store.next_open(wed.replace(hour=12)) == wed.replace(hour=13)
    assert store.next_open(wed.replace(hour=15)) == datetime(2026, 11, 26, 9)
    assert store.next_open(datetime(2026, 11, 27, 15)) == datetime(2026, 11, 30, 9)


def test_save_latest_freshness_and_completeness(sc):
    store.save_snapshot(sc, _px("2026-11-25 10:00:00", {"AAA": 10.0, "BBB": 20.0}), (1800.0, pd.Timestamp("2026-11-25 10:00")))
    store.save_snapshot(sc, _px("2026-11-25 10:00:15", {"AAA": 11.0, "BBB": 21.0}))
    now = datetime(2026, 11, 25, 10, 1)
    got = store.latest(sc, ["AAA", "BBB"], now, 120)
    assert got.set_index("ticker")["price"].to_dict() == {"AAA": 11.0, "BBB": 21.0}
    assert store.latest(sc, ["AAA", "BBB"], now + timedelta(minutes=5), 120) is None
    assert store.latest(sc, ["AAA", "ZZZ"], now, 120) is None
    store.save_snapshot(sc, _px("2026-11-25 10:00:15", {"AAA": 12.0}))
    assert sc.execute("SELECT COUNT(*) FROM ticks").fetchone()[0] == 4
    assert sc.execute("SELECT close FROM index_bars").fetchone()[0] == 1800.0


def test_nav_series_by_hand(sc):
    store.save_snapshot(sc, _px("2026-11-25 10:00:00", {"AAA": 10.0, "BBB": 20.0}))
    store.save_snapshot(sc, _px("2026-11-25 10:00:15", {"AAA": 11.0}))
    store.save_snapshot(sc, _px("2026-11-25 10:00:30", {"AAA": 12.0, "BBB": 19.0}))
    store.save_snapshot(sc, _px("2026-11-24 14:00:00", {"AAA": 1.0, "BBB": 1.0}))
    s = store.nav_series(sc, {"AAA": 100, "BBB": 10}, 500.0, "2026-11-25")
    assert s.tolist() == [500 + 1000 + 200, 500 + 1200 + 190]
    assert store.nav_series(sc, {}, 0.0, "2026-11-25").empty


def test_readonly_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        store.connect(tmp_path / "khong_co.sqlite", readonly=True)


def test_collector_loop_with_fake_clock_and_network(sc):
    t = [datetime(2026, 11, 25, 14, 44, 30)]
    slept = []

    def clock():
        return t[0]

    def sleep(s):
        slept.append(s)
        t[0] += timedelta(seconds=s)

    calls = []

    def prices(_, now=None):
        calls.append(now)
        return None if len(calls) == 2 else _px(now, {"AAA": 10.0 + len(calls)})

    n = C.run(every=15, clock=clock, sleep=sleep, fetch_prices=prices, fetch_index=lambda: None)
    assert n == 2 and len(calls) == 3
    log = store.status(sc, 10)
    assert set(log["status"]) == {"OK", "LOI", "NGOAI_GIO"}
    assert C.run(once=True, clock=clock, fetch_prices=lambda *a, **k: _px(t[0], {"AAA": 1.0}), fetch_index=lambda: None) == 1


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(intraday, "latest_prices", lambda *a, **k: None)
    monkeypatch.setattr(intraday, "latest_index", lambda *a, **k: None)


def test_page8_uses_fresh_store(conn, offline):  # noqa: F811
    c = store.connect()
    now = datetime.now(intraday.ICT).replace(tzinfo=None)
    for k, dt in enumerate((60, 30, 0)):
        store.save_snapshot(c, _px(now - timedelta(seconds=dt), {TICK[0]: 20000.0 + 100 * k, TICK[2]: 15000.0}))
    c.close()
    at = page("8_Theo_doi.py")
    s = D.default_setup()
    at.session_state["setup"] = D.Setup(s.capital, s.profile, s.risk_lambda, s.w_max, s.g_max, ((TICK[0], 1000.0), (TICK[2], 500.0)))
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("bộ thu thập nền" in c.value for c in at.caption)
    assert at.session_state["mon_every"] == "15 giây"
    assert any("3 lần lấy giá hôm nay" in c.value for c in at.caption)
