"""Chọn cuốn chiếu — chỉ dùng NAV ≤ t, hoà/mặc định theo quy tắc đăng ký trước, patch luật mềm khôi phục, lớp ghép trả view
của nguồn được chọn, chạy đầu–cuối trên DB thử: ứng viên mặc định tái lập đúng run nguồn, CC ghi DB, run ứng viên không lọt vào DB."""
import math

import numpy as np
import pandas as pd
import pytest

from app.backtest import rolling_select as RS
from app.backtest.backtest import run_backtest
from app.db import engine
from app.dss.decision import jev_gate
from app.dss.rules.engine import RuleEvent
from tests.test_backtest import bt_settings, conn, seed_db  # noqa: F401
from tests.test_prefit import DetModel
from tests.test_rule_ablation import DetModelB4


def nav_from(returns, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(returns) + 1)
    return pd.Series(np.cumprod(np.r_[1.0, 1 + np.asarray(returns, float)]), index=idx)


def test_trailing_sharpe_uses_only_data_up_to_day_and_exact_window():
    rng = np.random.default_rng(1)
    nav = nav_from(rng.normal(0.001, 0.01, 300))
    day = nav.index[260]
    sc = RS.trailing_sharpe(nav, day, window=252)
    r = nav[nav.index <= day].pct_change().dropna().iloc[-252:]
    assert sc == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    future = nav.copy()
    future[future.index > day] *= np.linspace(0.2, 5.0, int((future.index > day).sum()))
    assert RS.trailing_sharpe(future, day, window=252) == pytest.approx(sc)
    assert math.isnan(RS.trailing_sharpe(nav, nav.index[100], window=252))


def test_choice_does_not_change_when_only_future_changes():
    """Ứng viên kém trước t nhưng tốt vọt sau t không được chọn tại t."""
    rng = np.random.default_rng(2)
    base = rng.normal(0.0005, 0.01, 300)
    a, b = nav_from(base + 0.001), nav_from(base)
    day = a.index[260]
    b_future = b.copy()
    b_future[b_future.index > day] *= 10.0
    order = [("B4", "x"), ("B3", "x")]
    assert RS.choose({("B4", "x"): a, ("B3", "x"): b}, day, 252, order)[0] == ("B4", "x")
    assert RS.choose({("B4", "x"): a, ("B3", "x"): b_future}, day, 252, order)[0] == ("B4", "x")


def test_ties_keep_order_and_no_history_gives_default():
    nav = nav_from(np.random.default_rng(3).normal(0.001, 0.01, 300))
    order = [("B3", "bỏ R14"), ("B4", "đầy đủ")]
    navs = {c: nav for c in order}
    assert RS.choose(navs, nav.index[-1], 252, order)[0] == ("B3", "bỏ R14")
    c, sc = RS.choose(navs, nav.index[50], 252, order, default=("B4", "đầy đủ"))
    assert c == ("B4", "đầy đủ") and math.isnan(sc)


def test_dynamic_soft_follows_current_variant_and_restores():
    seen = []
    orig = jev_gate.rule_decision
    jev_gate.rule_decision = lambda feas, soft: seen.append([e.rule_id for e in soft])
    try:
        ev = [RuleEvent("R12", "soft", None, "x"), RuleEvent("R14", "soft", None, "y"), RuleEvent("R10", "soft", "BALANCED", "z")]
        state = {"cur": ("B4", "bỏ R12+R14")}
        with RS.dynamic_soft(state):
            jev_gate.rule_decision({}, ev)
            state["cur"] = ("B3", "đầy đủ")
            jev_gate.rule_decision({}, ev)
        jev_gate.rule_decision({}, ev)
    finally:
        jev_gate.rule_decision = orig
    assert seen == [["R10"], ["R12", "R14", "R10"], ["R12", "R14", "R10"]]
    assert jev_gate.rule_decision is orig


def test_dynamic_soft_binds_variant_to_decision_date_and_fails_without_choice():
    """decide_session của run_backtest lấy biến thể theo đúng ngày ctx.as_of của quyết định (không phụ thuộc thứ tự gọi predict);
    ngày chưa có lựa chọn → RuntimeError; ra khỏi khối thì cả decide_session lẫn rule_decision về hàm gốc."""
    from types import SimpleNamespace

    from app.backtest import backtest as BT
    orig_ds, orig_rd = BT.decide_session, jev_gate.rule_decision
    calls = []

    def fake(ctx, *a, **kw):
        calls.append(ctx.as_of)
    BT.decide_session = fake
    try:
        d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-31")
        state = {"chosen": {d1: ("B4", "bỏ R14", 0.5), d2: ("B3", "đầy đủ", 0.7)}}
        with RS.dynamic_soft(state):
            BT.decide_session(SimpleNamespace(as_of=d2.date()))
            assert state["cur"] == ("B3", "đầy đủ")
            BT.decide_session(SimpleNamespace(as_of=d1.date()))
            assert state["cur"] == ("B4", "bỏ R14")
            with pytest.raises(RuntimeError):
                BT.decide_session(SimpleNamespace(as_of=pd.Timestamp("2024-02-29").date()))
        assert calls == [d2.date(), d1.date()]
        assert jev_gate.rule_decision is orig_rd and BT.decide_session is fake
    finally:
        BT.decide_session = orig_ds


def test_composite_returns_view_of_chosen_source_and_logs_choice():
    class Fake:
        def __init__(self, tag):
            self.tag = tag

        def predict(self, returns, as_of, market=None):
            return self.tag
    rng = np.random.default_rng(4)
    base = rng.normal(0.0005, 0.01, 300)
    navs = {("B4", "đầy đủ"): nav_from(base), ("B3", "đầy đủ"): nav_from(base + 0.002)}
    state = {"cur": None, "chosen": {}}
    cls = RS.composite_class({"B4": Fake("v4"), "B3": Fake("v3")}, navs, state, 252, list(navs))
    day = navs[("B4", "đầy đủ")].index[280]
    assert cls().predict(None, day) == "v3"
    assert state["chosen"][pd.Timestamp(day)][:2] == ("B3", "đầy đủ")
    assert cls().predict(None, navs[("B4", "đầy đủ")].index[10]) == "v4"


def test_run_end_to_end_on_copy(conn, tmp_path):  # noqa: F811
    seed_db(conn)
    s = bt_settings()
    run_backtest({"B3": DetModel}, strategies=["B3", "R", "B5"], settings=s, run_id="baseline_t", conn=conn)
    run_backtest({"B4": DetModelB4}, strategies=["B4", "R_B4"], settings=s, run_id="proposed_t", conn=conn)
    run_backtest({"B4": DetModelB4}, strategies=["B4", "R_B4"], settings=s, run_id="propfut_t", conn=conn)
    conn.execute("CHECKPOINT")
    path = conn.execute("SELECT path FROM duckdb_databases() WHERE database_name = current_database()").fetchone()[0]
    engine.close()
    import app.backtest.rolling_select as mod
    orig = mod.load_settings
    mod.load_settings = lambda: s
    try:
        res = RS.run(path, b4f_run="propfut_t", windows=(20, 40), variants={"đầy đủ": set(), "bỏ R14": {"R14"}},
                     universe=None, base_trials=[0.01, 0.02, 0.03], log=lambda *_: None, workdir=tmp_path / "w", run_id="cc_t")
    finally:
        mod.load_settings = orig
    assert len(res["navs"]) == 6
    assert all(v < 1e-9 for v in res["repro"].values())
    days = sorted(res["chosen"])
    assert res["chosen"][days[0]][:2] == RS.DEFAULT
    assert res["eval"]["n_trials"] == 3 + 2 + 2 + 1 + 1
    c = engine.get_conn(path)
    assert c.execute("SELECT COUNT(*) FROM dss.backtest_results WHERE run_id = 'cc_t'").fetchone()[0] > 0
    assert c.execute("SELECT COUNT(*) FROM dss.runs WHERE starts_with(run_id, 'cc_cand_') OR starts_with(run_id, 'cc_sens_')"
                     ).fetchone()[0] == 0
    assert not (tmp_path / "w").exists()
