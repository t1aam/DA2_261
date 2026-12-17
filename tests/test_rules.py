"""Hệ 14 luật: mỗi luật có ca kích hoạt và ca không; lệnh lô 100 (R07–R09)."""
import datetime as dt

import numpy as np
import pytest

from app.config import load_rules, load_settings
from app.dss.orders import make_orders
from app.dss.rules.engine import apply_hard_rules, check_data, check_weights, make_cfg, soft_warnings
from app.dss.types import Candidate, Context

CFG = make_cfg(load_settings(), load_rules())
TICKERS = ["T1", "T2", "T3", "T4", "T5"]
PRICES = np.array([10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0])
SHARES = np.array([2000.0, 1000.0, 500.0, 400.0, 200.0])
OK_W = np.array([0.25, 0.15, 0.2, 0.2, 0.2])


def ctx_(**kw):
    base = {"as_of": dt.date(2026, 11, 13), "tickers": TICKERS,
            "sectors": dict(zip(TICKERS, ["S1", "S1", "S2", "S2", "S3"])), "profile": "Cân bằng", "risk_lambda": 3.0,
            "w_max": 0.3, "g_max": 0.6, "nav": 100e6, "prices": PRICES, "shares": SHARES.copy(), "cash": 19e6,
            "unsettled": np.zeros(5), "bad_quality": set(), "non_members": set(), "stale_sessions": 0,
            "valid_view_ratio": 0.6, "drawdown": 0.05}
    base.update(kw)
    return Context(**base)


def metrics(**kw):
    m = {"exp_ret_h": 0.01, "vol_h": 0.04, "var95_param": 0.05, "cvar95_param": 0.06, "turnover": 0.1,
         "est_cost": 0.001, "n_names": 8, "hhi": 0.1, "sector_weights": {}, "top5": [], "view_sensitivity": 0.1}
    m.update(kw)
    return m


def ids(events):
    return {e.rule_id for e in events}


def test_r01():
    assert ids(check_data(ctx_(stale_sessions=2), CFG)) == {"R01"}
    assert check_data(ctx_(stale_sessions=1), CFG) == []


def test_r02():
    assert ids(check_weights(OK_W, ctx_(bad_quality={"T1"}), CFG)) == {"R02"}
    assert check_weights(np.array([0, 0.3, 0.3, 0.2, 0.2]), ctx_(bad_quality={"T1"}), CFG) == []


def test_r03_only_sell():
    cur = SHARES * PRICES / 100e6
    assert ids(check_weights(OK_W, ctx_(non_members={"T1"}), CFG)) == {"R03"}
    assert check_weights(np.array([0.1, 0.2, 0.3, 0.2, 0.2]), ctx_(non_members={"T1"}), CFG) == []
    assert cur[0] == pytest.approx(0.2)


def test_r04():
    assert ids(check_weights(OK_W * 0.9, ctx_(), CFG)) == {"R04"}
    assert "R04" in ids(check_weights(np.array([-0.1, 0.3, 0.3, 0.3, 0.2]), ctx_(), CFG))
    assert check_weights(OK_W, ctx_(), CFG) == []


def test_r05():
    assert ids(check_weights(np.array([0.35, 0.1, 0.15, 0.2, 0.2]), ctx_(), CFG)) == {"R05"}
    assert check_weights(OK_W, ctx_(), CFG) == []


def test_r06():
    assert ids(check_weights(np.array([0.3, 0.3, 0.15, 0.05, 0.2]) * 1.0, ctx_(g_max=0.5), CFG)) == {"R06"}
    assert check_weights(OK_W, ctx_(g_max=0.5), CFG) == []


def test_apply_hard_rules_sets_flag():
    good, bad = Candidate("A", OK_W, metrics()), Candidate("B", OK_W * 0.9, metrics())
    ev = apply_hard_rules([good, bad], ctx_(), CFG)
    assert good.passed_hard_rules is True and bad.passed_hard_rules is False
    assert {e.candidate for e in ev} == {"B"} and all(e.severity == "hard" for e in ev)


def test_r07_drops_tiny_order():
    ctx = ctx_(nav=400e6, cash=319e6)
    cur = SHARES * PRICES / ctx.nav
    orders, ev = make_orders(cur + np.array([0.0025, 0, 0, 0, 0]), ctx, CFG)
    assert orders == [] and ids(ev) == {"R07"}
    orders, ev = make_orders(cur + np.array([0.02, -0.02, 0, 0, 0]), ctx, CFG)
    assert {(o.ticker, o.side) for o in orders} == {("T1", "BUY"), ("T2", "SELL")} and "R07" not in ids(ev)


def test_r08_cash_limit():
    ctx = ctx_(cash=10e6, nav=110e6)
    orders, ev = make_orders(OK_W, ctx, CFG)
    sells = sum(o.est_value for o in orders if o.side == "SELL")
    buys = sum(o.est_value for o in orders if o.side == "BUY")
    assert "R08" in ids(ev) and 0 < buys <= ctx.cash + sells
    _, ev = make_orders(SHARES * PRICES / 100e6 + np.array([0.02, -0.02, 0, 0, 0]), ctx_(), CFG)
    assert "R08" not in ids(ev)


def test_r09_unsettled_cannot_sell():
    target = np.array([0.0, 0.2, 0.15, 0.16, 0.1])
    orders, ev = make_orders(target, ctx_(unsettled=np.array([2000.0, 0, 0, 0, 0])), CFG)
    assert ids(ev) == {"R09"} and orders == []
    orders, ev = make_orders(target, ctx_(), CFG)
    assert ev == [] and [(o.ticker, o.side, o.shares) for o in orders] == [("T1", "SELL", 2000)]


def test_orders_properties_random():
    rng = np.random.default_rng(0)
    p = CFG["settings"]["portfolio"]
    for _ in range(200):
        shares = rng.integers(0, 40, 5) * 100.0
        cash = float(rng.uniform(0, 30e6))
        ctx = ctx_(shares=shares, cash=cash, nav=cash + float(shares @ PRICES),
                   unsettled=np.minimum(shares, rng.integers(0, 20, 5) * 100.0))
        orders, _ = make_orders(rng.dirichlet(np.ones(5)), ctx, CFG)
        sells = [o for o in orders if o.side == "SELL"]
        buys = [o for o in orders if o.side == "BUY"]
        assert orders == sells + buys
        assert all(o.shares % p["lot_size"] == 0 and o.shares > 0 for o in orders)
        assert all(o.est_value >= p["min_order_nav"] * ctx.nav for o in orders)
        assert sum(o.est_value for o in buys) <= ctx.cash + sum(o.est_value for o in sells) + 1e-6
        for o in sells:
            i = TICKERS.index(o.ticker)
            assert o.shares <= shares[i] - ctx.unsettled[i]


def warn(c, ctx=None):
    return soft_warnings([c], ctx or ctx_(), CFG)


def test_r10_cost_exceeds_benefit():
    hold = Candidate("HOLD", OK_W, metrics(exp_ret_h=0.01, vol_h=0.04))
    def r10(**kw):
        return ids(soft_warnings([hold, Candidate("A", OK_W, metrics(**kw))], ctx_(), CFG)) & {"R10"}
    assert r10(exp_ret_h=0.012, vol_h=0.04, est_cost=0.0168) == {"R10"}
    assert r10(exp_ret_h=0.012, vol_h=0.04, est_cost=0.0152) == set()
    assert r10(exp_ret_h=0.012, turnover=0.9, est_cost=0.001) == set()
    assert warn(Candidate("A", OK_W, metrics(turnover=0.9))) == []


def test_r10_user_turnover_threshold():
    cfg = {**CFG, "params": {**CFG["params"], "R10": {"turnover_warn": 0.3}}}
    assert ids(soft_warnings([Candidate("A", OK_W, metrics(turnover=0.38))], ctx_(), cfg)) == {"R10"}
    assert soft_warnings([Candidate("A", OK_W, metrics(turnover=0.30))], ctx_(), cfg) == []


def test_r11():
    assert ids(warn(Candidate("A", OK_W, metrics(n_names=5)))) == {"R11"}
    assert ids(warn(Candidate("A", OK_W, metrics(hhi=0.12)))) == {"R11"}
    assert warn(Candidate("A", OK_W, metrics(n_names=6, hhi=0.11))) == []


def test_r12_profile_limit():
    s = load_settings()
    for k, v in {"Thận trọng": 0.06, "Cân bằng": 0.08, "Tăng trưởng": 0.10}.items():
        s["profiles"][k]["cvar95_limit"] = v
    cfg = make_cfg(s, load_rules())
    assert ids(soft_warnings([Candidate("A", OK_W, metrics(cvar95_param=0.09))], ctx_(), cfg)) == {"R12"}
    assert soft_warnings([Candidate("A", OK_W, metrics(cvar95_param=0.09))], ctx_(profile="Tăng trưởng"), cfg) == []
    assert soft_warnings([Candidate("A", OK_W, metrics(cvar95_param=0.08))], ctx_(), cfg) == []


def test_r13_no_view_kept():
    c = Candidate("A", OK_W, metrics())
    assert ids(warn(c, ctx_(valid_view_ratio=0.0))) == {"R13"}
    assert warn(c, ctx_(valid_view_ratio=0.03)) == []


def test_r14_limit_from_profile_volatility():
    """Ngưỡng 1 − exp(−1,96·σ_H·√(252/H)) theo phương án hiệu quả của hồ sơ."""
    c = Candidate("BALANCED", OK_W, metrics(vol_h=0.05))
    lim = 1 - np.exp(-1.96 * 0.05 * np.sqrt(252 / 20))
    assert 0.29 < lim < 0.30
    assert ids(warn(c, ctx_(drawdown=lim + 1e-6))) == {"R14"}
    assert warn(c, ctx_(drawdown=lim - 1e-6)) == []
    assert warn(Candidate("A", OK_W, metrics()), ctx_(drawdown=0.9)) == []


def test_r14_numeric_override():
    s = load_settings()
    s["profiles"]["Cân bằng"]["drawdown_limit"] = 0.15
    cfg = make_cfg(s, load_rules())
    c = Candidate("A", OK_W, metrics())
    assert ids(soft_warnings([c], ctx_(drawdown=0.16), cfg)) == {"R14"} and soft_warnings([c], ctx_(drawdown=0.15), cfg) == []


def test_r14_bound_matches_reflection_principle():
    """Mệnh đề R14: P(sụt giảm cuối năm so với đỉnh > 1 − e^{−1,96σ}) ≈ 5% với log NAV là bước ngẫu nhiên không xu hướng."""
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 0.2 / np.sqrt(252), (20000, 252)), axis=1)
    dd = 1 - np.exp(x[:, -1] - np.maximum(x.max(axis=1), 0))
    assert 0.035 < (dd > 1 - np.exp(-1.96 * 0.2)).mean() < 0.05


def test_r14_warning_only_by_config():
    from app.dss.decision.rule_decision import rule_decision
    from app.dss.rules.engine import RuleEvent
    feas = {"HOLD": Candidate("HOLD", OK_W, metrics(exp_ret_h=0.0)), "MIN_VAR": Candidate("MIN_VAR", OK_W, metrics(vol_h=0.03)),
            "BALANCED": Candidate("BALANCED", OK_W, metrics(exp_ret_h=0.05))}
    soft = [RuleEvent("R14", "soft", None, "x")]
    assert load_settings()["portfolio"]["r14_reduce_risk"] is False
    assert rule_decision(feas, soft, risk_lambda=3.0, cost_k=8, dd_reduce=False).portfolio == "BALANCED"
    assert rule_decision(feas, soft, risk_lambda=3.0, cost_k=8).portfolio == "MIN_VAR"


def test_rules_file_has_14_rules_all_covered():
    assert [r["id"] for r in load_rules()["rules"]] == [f"R{i:02d}" for i in range(1, 15)]


def test_hold_sum_above_one_blocked_and_below_one_ok():
    """HOLD kiểm tổng ≤ 1 + tol (tổng > 1 là đòn bẩy → chặn); tổng < 1 do tiền mặt vẫn qua."""
    ctx = ctx_()
    n = len(ctx.tickers)
    assert any(e.rule_id == "R04" for e in check_weights(np.full(n, 1.2 / n), ctx, CFG, "HOLD", hold=True))
    assert not any(e.rule_id == "R04" for e in check_weights(np.full(n, 0.9 / n), ctx, CFG, "HOLD", hold=True))
