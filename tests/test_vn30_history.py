"""Rổ VN30 lịch sử — suy ngược từ rổ hiện hành, đủ 30 mã/đoạn, universe historical không dùng mã chưa vào rổ (DB tạm)."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from app.backtest.backtest import run_backtest
from app.db import engine, migrate, repository

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import load_vn30_history as L

from tests.test_backtest import DAYS, TICK, bt_settings, fake_model_factory, seed_db

CURRENT = ["ACB", "BID", "BSR", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG", "LPB", "MBB", "MCH", "MSN", "MWG", "SAB", "SHB", "SSB", "SSI", "STB", "TCB", "TCX", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VPL", "VRE"]


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "h.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def test_reverse_inference_small_example():
    cur = {"A", "B", "C"}
    ch = [(date(2020, 1, 1), {"B"}, {"X"}, True), (date(2021, 1, 1), {"C"}, {"Y"}, True)]
    segs = L.build_segments(cur, ch, n=3)
    assert segs == [(date(2020, 1, 1), date(2020, 12, 31), {"A", "B", "Y"}, "ok"),
                    (date(2021, 1, 1), None, {"A", "B", "C"}, "ok")]


def test_inconsistent_change_raises():
    with pytest.raises(ValueError, match="không khớp"):
        L.build_segments({"A", "B"}, [(date(2020, 1, 1), {"Z"}, {"A"}, True)], n=2)
    with pytest.raises(ValueError, match="kỳ vọng"):
        L.build_segments({"A", "B"}, [], n=3)


def test_real_csv_every_segment_has_30_and_matches_research():
    segs = L.build_segments(CURRENT, L.read_changes())
    assert all(len(b) == 30 for _, _, b, _ in segs)
    by = {d: (b, f) for d, _, b, f in segs}
    b, f = by[date(2018, 7, 23)]
    assert b == {"BMP", "CII", "CTD", "CTG", "DHG", "DPM", "FPT", "GAS", "GMD", "HPG", "HSG", "KDC", "MBB", "MSN", "MWG", "NVL", "PLX", "PNJ", "REE", "ROS", "SAB", "SBT", "SSI", "STB", "VCB", "VIC", "VJC", "VNM", "VPB", "VRE"} and f == "ok"
    assert by[date(2017, 7, 24)][1] == "unverified" and {"KBC", "PVD"} <= by[date(2017, 7, 24)][0]
    assert by[date(2018, 1, 22)][1] == "ok" and {"PLX", "VJC"} <= by[date(2018, 1, 22)][0]
    assert by[date(2026, 2, 2)][1] == "ok" and "DGC" in by[date(2026, 2, 2)][0] and "BSR" not in by[date(2026, 2, 2)][0]
    assert "BSR" in by[date(2026, 5, 13)][0] and "DGC" not in by[date(2026, 5, 13)][0] and by[date(2026, 8, 3)][1] == "ok"


def test_save_and_load_members(conn):
    segs = L.build_segments({"A", "B", "C"}, [(date(2020, 1, 1), {"B"}, {"X"}, True)], n=3)
    L.save_segments(conn, segs)
    L.save_segments(conn, segs)
    assert repository.load_members("2020-06-01", conn=conn, universe="historical") == ["A", "B", "C"]
    assert repository.load_members("2020-01-01", conn=conn, universe="historical") == ["A", "B", "C"]
    assert repository.load_members("2019-01-01", conn=conn, universe="historical") == []
    assert conn.execute("SELECT COUNT(*) FROM market.vn30_membership").fetchone()[0] == 0
    with pytest.raises(ValueError):
        repository.load_members("2020-01-01", conn=conn, universe="x")


def _hist(conn, rows):
    conn.execute(repository.HIST_DDL)
    repository.upsert("market.vn30_membership_hist", pd.DataFrame(rows), ["ticker", "valid_from"], conn)


def test_historical_universe_never_buys_before_membership(conn):
    seed_db(conn)
    d = DAYS.date
    rows = [{"ticker": t, "valid_from": d[0], "valid_to": None, "flag": "ok"} for t in "ABCD"]
    rows += [{"ticker": "E", "valid_from": d[100], "valid_to": None, "flag": "ok"}]
    _hist(conn, rows)
    s = bt_settings(universe="historical")
    r = run_backtest({"B3": fake_model_factory([])}, settings=s, run_id="hist", conn=conn)
    assert r.rebalance_dates == [DAYS[70], DAYS[90], DAYS[110]]
    for st in r.targets:
        assert "F" not in r.targets[st][DAYS[70]]
        for day in (DAYS[70], DAYS[90]):
            assert r.targets[st][day] is None or r.targets[st][day].get("E", 0) == 0
    assert r.targets["B1"][DAYS[110]]["E"] > 0


def test_historical_requires_table(conn):
    seed_db(conn)
    with pytest.raises(ValueError, match="historical"):
        run_backtest({"B3": fake_model_factory([])}, settings=bt_settings(universe="historical"), run_id="x", conn=conn)


def test_current_ignores_former_members_and_default_unchanged(conn):
    seed_db(conn)
    st = bt_settings()
    st["backtest"]["universe"] = "current"
    base = run_backtest({"B3": fake_model_factory([])}, settings=st, run_id="cur0", conn=conn)
    px = conn.execute("SELECT * FROM market.prices_daily WHERE ticker = 'A'").df().assign(ticker="G")
    repository.upsert("market.prices_daily", px, ["ticker", "date"], conn)
    _hist(conn, [{"ticker": t, "valid_from": DAYS[0].date(), "valid_to": None, "flag": "ok"} for t in TICK + ["G"]])
    cur = run_backtest({"B3": fake_model_factory([])}, settings=st, run_id="cur1", conn=conn)
    pd.testing.assert_frame_equal(base.nav, cur.nav)
    assert all("G" not in w for w in cur.targets["B1"].values() if w)
