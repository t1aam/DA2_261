"""Độ trễ vốn hoá quý và loại điểm quý live."""
import pandas as pd
import pytest

from app.data.jobs import _market_cap_rows
from app.db import engine, migrate
from app.db.repository import load_market_cap, upsert


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "t.duckdb")
    migrate.migrate(c)
    rows = [("AAA", "2025-06-30", 1.0), ("AAA", "2025-09-30", 2.0), ("AAA", "2025-10-05", 5.0)]
    upsert("market.market_cap", pd.DataFrame(
        [{"ticker": t, "date": pd.Timestamp(d).date(), "market_cap": v, "free_float": None} for t, d, v in rows]),
        ["ticker", "date"], c)
    return c


def _mc(conn, as_of):
    return load_market_cap(as_of, conn)["market_cap"].get("AAA")


def test_quarter_lag_boundary(conn):
    q = pd.Timestamp("2025-09-30")
    assert _mc(conn, q + pd.Timedelta(days=44)) == 5.0
    conn.execute("DELETE FROM market.market_cap WHERE date = '2025-10-05'")
    assert _mc(conn, q + pd.Timedelta(days=44)) == 1.0
    assert _mc(conn, q + pd.Timedelta(days=45)) == 2.0


def test_daily_snapshot_immediate(conn):
    assert _mc(conn, "2025-10-05") == 5.0
    assert _mc(conn, "2025-10-04") == 1.0


def test_poisoned_future_quarter_invisible(conn):
    upsert("market.market_cap", pd.DataFrame([{"ticker": "AAA", "date": pd.Timestamp("2025-12-31").date(),
                                               "market_cap": 1e18, "free_float": None}]), ["ticker", "date"], conn)
    conn.execute("DELETE FROM market.market_cap WHERE date = '2025-10-05'")
    assert _mc(conn, "2026-02-13") == 2.0
    assert _mc(conn, "2026-02-14") == 1e18


class _Fake:
    def __init__(self, q, live):
        self.q, self.live = q, live

    def get_market_cap_quarterly(self, t):
        return [{"year": 2025, "quarter": 2, "marketCap": 10.0}, {"year": 2025, "quarter": 3, "marketCap": self.q}]

    def get_company(self, t):
        return {"marketCap": self.live, "freeFloatPercentage": 0.5}


def test_live_quarter_point_dropped():
    rows = _market_cap_rows(_Fake(20.0, 20.0), "AAA", pd.Timestamp("2025-11-18").date())
    assert [r["date"].isoformat() for r in rows] == ["2025-06-30", "2025-11-18"]


def test_different_quarter_point_kept():
    rows = _market_cap_rows(_Fake(19.0, 20.0), "AAA", pd.Timestamp("2025-11-18").date())
    assert [r["date"].isoformat() for r in rows] == ["2025-06-30", "2025-09-30", "2025-11-18"]


def test_older_quarter_equal_to_live_by_price_coincidence_is_kept():
    """Quý CŨ có vốn hoá trùng live chỉ vì giá trùng (bước giá 100 đồng; ca thật SAB 30/06/2026) phải được GIỮ;
    chỉ điểm quý mới nhất trùng live mới bị bỏ."""
    from app.data.jobs import _market_cap_rows

    class C:
        def get_company(self, t):
            return {"marketCap": 55.0e12, "freeFloatPercentage": 0.11}

        def get_market_cap_quarterly(self, t):
            return [{"year": "2026", "quarter": 1, "marketCap": 60.0e12},
                    {"year": "2026", "quarter": 2, "marketCap": 55.0e12},
                    {"year": "2026", "quarter": 3, "marketCap": 55.0e12}]

    rows = _market_cap_rows(C(), "SAB", __import__("datetime").date(2026, 11, 18))
    dates = [str(r["date"]) for r in rows]
    assert dates == ["2026-03-31", "2026-06-30", "2026-11-18"]
