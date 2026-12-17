"""scripts/final_results.py trên DuckDB tạm: lấy run mới nhất, NOT RUN cho J khi chưa có run jevE_, cột kiểm định từ sheet stats."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import final_results as FR

from app.db import engine, migrate


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "f.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def put(conn, run_id, strategy, sharpe, created, usd=None, viol=0):
    m = {"performance": {"ann_return": 0.1, "ann_vol": 0.2, "sharpe": sharpe, "mdd": 0.3},
         "operations": {"hard_violations": viol, "latency_p95_ms": 12.5}}
    if usd is not None:
        m["jev"] = {"usd_total": usd}
    conn.execute("INSERT OR IGNORE INTO dss.runs (run_id, created_at, mode, config) VALUES (?, ?, 'backtest', '{}')", [run_id, created])
    conn.execute("INSERT INTO dss.backtest_metrics VALUES (?, ?, ?)", [run_id, strategy, json.dumps(m)])


@pytest.fixture
def xlsx(tmp_path):
    p = tmp_path / "m.xlsx"
    s = pd.DataFrame([{"strategy": "R", "ci_lo": -0.1, "ci_hi": 0.9, "dsr": 0.4, "table": "sharpe_ci_dsr"},
                      {"pair": "R vs B3", "p_boot": 0.1234, "table": "lw_pairs"}])
    with pd.ExcelWriter(p) as xw:
        s.to_excel(xw, sheet_name="stats", index=False)
    return p


def test_latest_run_and_not_run(conn, xlsx):
    put(conn, "baseline_old", "R", 0.1, "2026-01-01")
    put(conn, "baseline_new", "R", 0.7, "2026-02-01", viol=0)
    put(conn, "baseline_new", "B3", 0.5, "2026-02-01")
    df = FR.build(conn, xlsx).set_index("strategy")
    assert df.at["R", "run_id"] == "baseline_new" and df.at["R", "sharpe"] == 0.7
    assert df.at["R", "lw_p_boot"] == "R vs B3: 0.1234"
    assert df.at["R", "sharpe_ci_lo"] == -0.1 and df.at["R", "dsr"] == 0.4
    assert pd.isna(df.at["B3", "lw_p_boot"])
    assert df.at["J", "sharpe"] == FR.NOT_RUN and df.at["J_B4", "run_id"] == FR.NOT_RUN
    assert list(df.index) == FR.ORDER


def test_jev_rows_when_enforce_run_exists(conn, xlsx):
    put(conn, "jevE_20261114_J", "J", 0.9, "2026-03-01", usd=1.2345)
    df = FR.build(conn, xlsx).set_index("strategy")
    assert df.at["J", "jev_usd"] == 1.2345 and df.at["J", "run_id"] == "jevE_20261114_J"
    assert df.at["J_B4", "sharpe"] == FR.NOT_RUN


def test_missing_stats_sheet_ok_and_outputs(conn, tmp_path):
    put(conn, "baseline_x", "B0", 0.3, "2026-02-01")
    df = FR.build(conn, tmp_path / "none.xlsx")
    assert pd.isna(df.set_index("strategy").at["B0", "dsr"])
    md = FR.markdown(df, "db", "m.xlsx", "2026-11-19")
    assert "NOT RUN" in md and "r_f = 0" in md and "A32" in md and "2026-11-19" in md
