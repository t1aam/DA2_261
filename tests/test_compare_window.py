"""scripts/compare_window.py: cửa sổ cắt đúng, Sharpe khớp performance() trên NAV đã cắt, run_id đúng. Dữ liệu tổng hợp."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from app.backtest import metrics as M
from app.backtest.backtest import run_backtest
from app.db import engine, migrate
from tests.test_backtest import DAYS, I0, bt_settings, seed_db

spec = importlib.util.spec_from_file_location("compare_window", Path(__file__).resolve().parents[1] / "scripts/compare_window.py")
CW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CW)


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "c.duckdb"
    c = engine.get_conn(p)
    migrate.migrate(c)
    seed_db(c)
    run_backtest(settings=bt_settings(H=20), strategies=["B0", "B1"], conn=c, run_id="r1")
    engine.close()
    return p


def test_window_cut_sharpe_runid(db, tmp_path):
    import duckdb
    conn = duckdb.connect(str(db), read_only=True)
    start = DAYS[I0 + 30].date()
    tab, navs = CW.build(conn, str(start), None)
    assert set(tab.strategy) == {"B0", "B1"} and set(tab.run_id) == {"r1"}
    raw = conn.execute("SELECT date, nav FROM dss.backtest_results WHERE run_id='r1' AND strategy='B0' ORDER BY date").df()
    cut = raw[pd.to_datetime(raw.date) >= pd.Timestamp(start)].nav.reset_index(drop=True)
    row = tab[tab.strategy == "B0"].iloc[0]
    assert row["first"] == start and row["n_days"] == len(cut) - 1
    assert navs["B0"].iloc[0] == pytest.approx(1.0)
    assert row["sharpe"] == pytest.approx(M.performance(cut / cut.iloc[0])["sharpe"])
    assert row["mdd"] == pytest.approx(M.max_drawdown(cut))
    conn.close()
    CW.main(["--db", str(db), "--start", str(start), "--out", str(tmp_path / "o")])
    assert list((tmp_path / "o/tables").glob("window_*.csv")) and (tmp_path / "o/figures/compare_bars.png").exists()
