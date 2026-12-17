"""Lược đồ DuckDB và phần run_daily/Parquet."""
import datetime as dt
import math

import duckdb
import pandas as pd
import pytest

from app.db import engine, migrate, repository


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "t.duckdb")
    yield c
    engine.close()


def _prices(dates, tickers=("FPT", "VCB")):
    return pd.DataFrame([{"ticker": t, "date": d, "close": 10.0 + i, "adj_close": 10.0 + i, "volume": 100}
                         for i, d in enumerate(dates) for t in tickers])


def test_migrate_from_empty_then_idempotent(conn):
    assert migrate.migrate(conn) == ["001_init.sql", "002_keys_cash_flags.sql", "003_views_skill_raw.sql",
                                      "004_views_q_raw_members.sql", "005_news.sql"]
    assert migrate.migrate(conn) == []
    tables = {(s, t) for s, t in conn.execute(
        "SELECT table_schema, table_name FROM information_schema.tables").fetchall()}
    for need in [("market", "prices_daily"), ("model", "candidates"), ("dss", "jev_calls"),
                 ("dss", "decisions"), ("dss", "approvals"), ("model", "returns_daily"), ("market", "news_cafef"),
                 ("dss", "news_labels")]:
        assert need in tables


def test_upsert_twice_no_duplicates(conn):
    migrate.migrate(conn)
    days = pd.bdate_range("2026-01-05", periods=5).date
    df = _prices(days)
    repository.upsert("market.prices_daily", df, ["ticker", "date"], conn)
    df2 = df.assign(close=df.close + 1)
    repository.upsert("market.prices_daily", df2, ["ticker", "date"], conn)
    n, mx = conn.execute("SELECT COUNT(*), MAX(close) FROM market.prices_daily").fetchone()
    assert n == len(df)
    assert mx == df2.close.max()


def test_load_panel_is_causal(conn):
    migrate.migrate(conn)
    days = pd.bdate_range("2026-01-05", periods=10).date
    repository.upsert("market.prices_daily", _prices(days), ["ticker", "date"], conn)
    t = pd.Timestamp(days[4])
    panel = repository.load_panel(t, conn=conn)
    assert panel.index.max() == t
    assert all(d <= t for d in panel.index)
    assert list(panel.columns) == ["FPT", "VCB"]
    assert repository.load_panel(dt.date(2025, 1, 1), conn=conn).empty


def test_write_rolls_back_on_error(conn):
    migrate.migrate(conn)
    with pytest.raises(duckdb.ConstraintException), engine.write(conn):
        conn.execute("INSERT INTO market.tickers VALUES ('FPT', 'FPT Corp', 'HOSE', 'Công nghệ')")
        conn.execute("INSERT INTO market.tickers VALUES ('FPT', 'dup', 'HOSE', 'x')")
    assert conn.execute("SELECT COUNT(*) FROM market.tickers").fetchone()[0] == 0


def test_returns_view(conn):
    migrate.migrate(conn)
    days = pd.bdate_range("2026-01-05", periods=3).date
    repository.upsert("market.prices_daily", _prices(days, ("FPT",)), ["ticker", "date"], conn)
    r = conn.execute("SELECT ret FROM model.returns_daily WHERE ticker='FPT' ORDER BY date").fetchall()
    assert r[0][0] is None
    assert r[1][0] == pytest.approx(math.log(11 / 10))


def test_upsert_nested_in_write_commits(conn):
    migrate.migrate(conn)
    with engine.write(conn):
        repository.upsert("market.prices_daily", _prices([dt.date(2024, 1, 2)]), ["ticker", "date"], conn)
    assert conn.execute("SELECT count(*) FROM market.prices_daily").fetchone()[0] == 2


def test_error_after_nested_upsert_rolls_back_all(conn):
    migrate.migrate(conn)
    with pytest.raises(RuntimeError), engine.write(conn):
        repository.upsert("market.prices_daily", _prices([dt.date(2024, 1, 2)]), ["ticker", "date"], conn)
        raise RuntimeError("boom")
    assert conn.execute("SELECT count(*) FROM market.prices_daily").fetchone()[0] == 0


def test_in_write_is_per_thread(conn):
    """`in_write()` chỉ đúng với luồng đang giữ giao dịch (decide_session dựa vào nó để từ chối chạy lồng)."""
    import threading
    migrate.migrate(conn)
    assert not engine.in_write()
    with engine.write(conn):
        assert engine.in_write()
        seen = []
        t = threading.Thread(target=lambda: seen.append(engine.in_write()))
        t.start()
        t.join()
        assert seen == [False]
    assert not engine.in_write()
