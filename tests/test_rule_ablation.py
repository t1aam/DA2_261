"""Ablation chính sách hệ luật — lọc cảnh báo mềm đúng luật, khôi phục sau khối, DB nguồn không đổi, đầy đủ = R gốc."""
import numpy as np
import pandas as pd

from app.backtest import rule_ablation as RA
from app.backtest.backtest import run_backtest
from app.db import engine
from app.dss.decision import jev_gate
from app.dss.rules.engine import RuleEvent
from tests.test_backtest import bt_settings, conn, seed_db  # noqa: F401
from tests.test_prefit import DetModel


class DetModelB4(DetModel):
    """Như DetModel nhưng gắn nhãn B4."""

    def predict(self, returns, as_of, market=None):
        v = super().predict(returns, as_of, market)
        v.model = "B4"
        return v


def test_ignore_soft_filters_and_restores():
    seen = []
    orig = jev_gate.rule_decision
    jev_gate.rule_decision = lambda feas, soft: seen.append([e.rule_id for e in soft])
    try:
        ev = [RuleEvent("R12", "soft", None, "x"), RuleEvent("R14", "soft", None, "y"), RuleEvent("R10", "soft", "BALANCED", "z")]
        with RA.ignore_soft({"R12", "R14"}):
            jev_gate.rule_decision({}, ev)
        jev_gate.rule_decision({}, ev)
    finally:
        jev_gate.rule_decision = orig
    assert seen == [["R10"], ["R12", "R14", "R10"]]


def test_split_sharpe_by_hand():
    idx = pd.bdate_range("2021-12-01", periods=60)
    nav = pd.Series(np.cumprod(1 + np.tile([0.01, -0.005, 0.002], 20)), index=idx)
    ins, oos = RA.split_sharpe(nav, "2022-01-01")
    r = nav.pct_change().dropna()
    a = r[r.index < "2022-01-01"]
    assert np.isclose(ins, a.mean() / a.std(ddof=1) * np.sqrt(252)) and np.isfinite(oos)


def test_run_on_copy_full_equals_original_and_source_untouched(conn, tmp_path):  # noqa: F811
    seed_db(conn)
    s = bt_settings()
    run_backtest({"B3": DetModel}, strategies=["B3", "R"], settings=s, run_id="baseline_t", conn=conn)
    run_backtest({"B4": DetModelB4}, strategies=["B4", "R_B4"], settings=s, run_id="proposed_t", conn=conn)
    conn.execute("CHECKPOINT")
    path = conn.execute("SELECT path FROM duckdb_databases() WHERE database_name = current_database()").fetchone()[0]
    n_before = conn.execute("SELECT COUNT(*) FROM dss.runs").fetchone()[0]
    nav_r = conn.execute("SELECT nav FROM dss.backtest_results WHERE run_id = 'baseline_t' AND strategy = 'R' ORDER BY date").df()["nav"]
    engine.close()
    import app.backtest.rule_ablation as mod
    orig = mod.load_settings
    mod.load_settings = lambda: s
    try:
        df, navs, srcs = RA.run(path, variants={"đầy đủ": set(), "bỏ R14": {"R14"}}, log=lambda *_: None, workdir=tmp_path / "w")
    finally:
        mod.load_settings = orig
    assert srcs == {"B3": "baseline_t", "B4": "proposed_t"} and len(df) == 4
    assert np.allclose(navs[("đầy đủ", "R")].to_numpy(), nav_r.to_numpy(), rtol=0, atol=1e-6)
    c = engine.get_conn(path)
    assert c.execute("SELECT COUNT(*) FROM dss.runs").fetchone()[0] == n_before
    assert not (tmp_path / "w").exists()
