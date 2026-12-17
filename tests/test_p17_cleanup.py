"""Sửa lỗi nhỏ: σ danh mục hiện tại thống nhất (judge/rule_decision), prefit stuck lọc since, Jev trong vòng quyết định trong phiên.
Không mạng, không Jev thật (MockJev hoặc client giả)."""
import numpy as np
import pandas as pd

from app.backtest import prefit
from app.dss import intraday as ID
from app.dss.decision.judge import _low_vol
from app.dss.decision.rule_decision import rule_decision
from app.dss.rules.engine import RuleEvent
from tests.test_judge import cands
from tests.test_p17_realtime_measure import _bundle, _mock, _prices
from tests.test_ui import conn  # noqa: F401

SOFT = [RuleEvent("R14", "soft", None, "x")]


def _case(kind):
    """(by cho _low_vol, feas cho rule_decision, hold_cand) theo 3 trường hợp: empty | no_vol | no_hold."""
    cs = cands()
    for c, v in zip(cs, (0.05, 0.03, 0.06, 0.1, 0.2), strict=False):
        c.metrics["vol_h"] = v
    by = {c.name: c for c in cs}
    if kind == "empty":
        by["HOLD"].weights = np.zeros(5)
    elif kind == "no_vol":
        by["HOLD"].metrics.pop("vol_h")
    else:
        hold = by.pop("HOLD")
        return by, hold
    return by, by["HOLD"]


def test_sigma_empty_portfolio_no_condition_both_places():
    by, hold = _case("empty")
    assert _low_vol(by, ["MIN_VAR", "GROWTH"]) == ["MIN_VAR", "GROWTH"]
    r = rule_decision(by, SOFT, hold)
    assert (r.action, r.portfolio) == ("REDUCE_RISK", "MIN_VAR")


def test_sigma_missing_vol_h_nothing_qualifies_both_places():
    by, hold = _case("no_vol")
    assert _low_vol(by, ["MIN_VAR", "BALANCED"]) == []
    r = rule_decision(by, SOFT, hold)
    assert (r.action, r.portfolio) == ("HOLD", "HOLD")


def test_sigma_no_hold_uses_full_candidate_if_given_else_no_condition():
    by, hold = _case("no_hold")
    assert _low_vol(by, ["MIN_VAR", "GROWTH"]) == ["MIN_VAR", "GROWTH"]
    assert _low_vol(by, ["MIN_VAR", "GROWTH"], hold) == ["MIN_VAR"]
    assert rule_decision(by, SOFT).portfolio == "MIN_VAR"
    assert rule_decision(by, SOFT, hold).portfolio == "MIN_VAR"
    by["MIN_VAR"].metrics["vol_h"] = 0.09
    assert rule_decision(by, SOFT).portfolio == "MIN_VAR"
    r = rule_decision(by, SOFT, hold)
    assert (r.action, r.portfolio) == ("REBALANCE", "BALANCED")


def test_prefit_stuck_set_respects_since():
    days = pd.date_range("2024-01-01", periods=6, freq="B")
    cols = ["A", "B", "C"]
    raw = np.ones((6, 3))
    raw[4:, 1] = np.nan
    since = {"A": days[0], "B": days[0], "C": days[0]}
    p = prefit.plan(days, raw, cols, 2, 2, 1, since)
    assert (4, ["A", "C"]) in p and (4, ["A", "B", "C"]) in p
    since["B"] = days[5]
    p = prefit.plan(days, raw, cols, 2, 2, 1, since)
    assert all("B" not in c for i, c in p if i == 4)


def test_intraday_status_off_called_reused_unavailable(conn):  # noqa: F811
    b, cfg = _bundle(conn, "OFF")
    r = ID.decide_intraday(b, _prices(b), None, ID.IntradayState(), None, cfg=cfg)
    assert (r.jev_status, r.jev_ms) == ("OFF", None)
    b, cfg = _bundle(conn)
    st, cl = ID.IntradayState(), _mock()
    r1 = ID.decide_intraday(b, _prices(b), None, st, cl, cfg=cfg)
    assert r1.jev_status == "CALLED" and r1.jev_ms is not None and r1.jev_ms == st.last_jev_ms
    r2 = ID.decide_intraday(b, _prices(b), None, st, cl, cfg=cfg)
    assert r2.jev_status == "REUSED" and r2.jev_ms == r1.jev_ms
    from app.dss.monitoring.jev_client import MockJev
    r3 = ID.decide_intraday(b, _prices(b), None, ID.IntradayState(), MockJev(fail="rules_only"), cfg=cfg)
    assert r3.jev_status == "UNAVAILABLE"


def test_intraday_jev_follows_config_mode(conn):  # noqa: F811
    from app.ui import jev_live as JL
    b, _ = _bundle(conn, "OFF")
    cfg, cl, ex, mode = JL.intraday_jev(conn, b, mode="OFF")
    assert (cl, ex, mode) == (None, None, "OFF") and cfg is b.cfg
    mock = _mock()
    cfg, cl, ex, mode = JL.intraday_jev(conn, b, mode="SHADOW", client=mock)
    assert cl is mock and mode == "SHADOW" and cfg["settings"]["jev"]["mode"] == "SHADOW" and b.cfg["settings"]["jev"]["mode"] == "OFF"
    r = ID.decide_intraday(b, _prices(b), None, ID.IntradayState(), cl, cfg=cfg, extras=ex)
    assert r.jev_status == "CALLED" and r.decision.source in ("RULES", "BLOCKED")
