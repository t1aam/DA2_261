"""Sửa mâu thuẫn báo cáo tự sinh — latest_runs bỏ run Jev lệch bộ câu hỏi, câu ghi chú rổ theo cấu hình thật, band 7,5% không
làm tròn, ghi chú R_HOLD2MV ≡ MV_ALWAYS khi chọn MIN_VAR mọi mốc."""
import json

import pytest

from app.backtest import experiments_report as ER
from app.backtest import report
from app.db import engine, migrate


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "r.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def _run(conn, run_id, ts, strategy, qv=None, sharpe=0.1):
    cfg = {"backtest": {"universe": "historical"}, **({"jev": {"questions_version": qv}} if qv else {})}
    conn.execute("INSERT INTO dss.runs VALUES (?, ?, 'backtest', ?, 'x')", [run_id, ts, json.dumps(cfg)])
    conn.execute("INSERT INTO dss.backtest_metrics VALUES (?, ?, ?)", [run_id, strategy, json.dumps({"portfolio": {"sharpe": sharpe}})])


def test_latest_runs_skips_other_questions_version(conn):
    from app.config import load_settings
    qv = load_settings()["jev"]["questions_version"]
    _run(conn, "jevS_p8_R_shadow", "2026-11-19 20:00", "R_shadow", qv, 0.1)
    _run(conn, "jevS_p9fs_R_shadow", "2026-11-19 21:50", "R_shadow", "v2" if qv != "v2" else "v1", 0.2)
    _run(conn, "baseline_x", "2026-11-19 20:55", "B0")
    got = {r["strategy"]: r["run_id"] for r in report.latest_runs(conn)}
    assert got == {"R_shadow": "jevS_p8_R_shadow", "B0": "baseline_x"}


def test_latest_run_orders_by_created_at_not_name(conn):
    from app.backtest import experiments as E
    for rid, ts in (("jevE_p8_J", "2026-11-19 20:00"), ("jevE_p10_J", "2026-11-25 13:47")):
        conn.execute("INSERT INTO dss.runs VALUES (?, ?, 'backtest', '{}', 'x')", [rid, ts])
        conn.execute("INSERT INTO dss.backtest_results (run_id, strategy, date, nav) VALUES (?, 'J', DATE '2026-01-02', 1.0)", [rid])
    assert E.latest_run(conn, "jevE_", "J") == "jevE_p10_J"


def test_universe_sentences_follow_settings(monkeypatch):
    monkeypatch.setenv("DSS_UNIVERSE", "historical")
    assert ER._universe_sentence().startswith("A63")
    monkeypatch.setenv("DSS_UNIVERSE", "current")
    assert ER._universe_sentence().startswith("A32")
    assert "22/01/2018" in report.universe_note([{"config": {"backtest": {"universe": "historical"}}}])


def test_band_percent_keeps_half_points():
    assert [ER._pct_band(b) for b in (0.0, 0.05, 0.075, 0.15)] == ["0%", "5%", "7,5%", "15%"]


def test_minvar_note_only_when_all_min_var():
    mv = {"counts": {"R_HOLD2MV": {"n": 111, "min_var": 111, "rules_fallback": 96, "switched": 15},
                     "R_HOLD2MV_B4": {"n": 111, "min_var": 100, "rules_fallback": 90, "switched": 10}, "MV_ALWAYS": {"n": 111, "min_var": 111}}}
    note = ER.minvar_note(mv)
    assert "R_HOLD2MV chọn MIN_VAR ở cả 111/111" in note and "96" in note and "R_HOLD2MV_B4" not in note
    assert ER.minvar_note({"counts": {}}) == ""
