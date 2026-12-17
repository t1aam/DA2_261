"""Luật: REDUCE_RISK có điều kiện σ, R12 chỉ trên danh mục hiện tại, R14 so với đỉnh 252 phiên,
R13 theo nhận định được giữ, tập cột huấn luyện ⊆ rổ(≤ t) ∪ danh mục."""
import dataclasses

import numpy as np
import pandas as pd

import app.backtest.backtest as BT
from app.backtest import prefit
from app.backtest.backtest import _valid_ratio, run_backtest
from app.dss.decision.judge import _low_vol
from app.dss.decision.rule_decision import rule_decision
from app.dss.rules.engine import RuleEvent, apply_hard_rules, soft_warnings
from app.dss.types import ViewSet
from tests.test_backtest import DAYS, I0, N_DAYS, TICK, bt_settings, conn, seed_db  # noqa: F401
from tests.test_judge import VOL, cands
from tests.test_rules import ctx_


def rd(vol=None, ctx=None, soft_extra=(), drop=(), hold_cand=None, **kw):
    cs = cands(**kw)
    for c in cs:
        c.metrics["vol_h"] = (vol or {}).get(c.name, VOL[c.name])
    ctx = ctx or ctx_()
    apply_hard_rules(cs, ctx)
    soft = soft_warnings(cs, ctx) + list(soft_extra)
    feas = {c.name: c for c in cs if c.passed_hard_rules and c.name not in drop}
    return rule_decision(feas, soft, hold_cand or next(c for c in cs if c.name == "HOLD"))


def test_reduce_risk_requires_lower_sigma_else_hold():
    r = rd(ctx=ctx_(drawdown=0.3), vol={"MIN_VAR": 0.06, "CONSERVATIVE": 0.07})
    assert (r.action, r.portfolio) == ("HOLD", "HOLD")


def test_reduce_risk_falls_to_conservative_when_min_var_riskier():
    r = rd(ctx=ctx_(drawdown=0.3), vol={"MIN_VAR": 0.06, "CONSERVATIVE": 0.03})
    assert (r.action, r.portfolio) == ("REDUCE_RISK", "CONSERVATIVE")


def test_reduce_risk_uses_current_sigma_even_if_hold_infeasible():
    cs = cands()
    cs[0].metrics["vol_h"] = 0.05
    for c in cs[1:3]:
        c.metrics["vol_h"] = {"MIN_VAR": 0.06, "CONSERVATIVE": 0.03}[c.name]
    feas = {c.name: c for c in cs if c.name != "HOLD"}
    soft = [RuleEvent("R14", "soft", None, "x")]
    assert rule_decision(feas, soft, cs[0]).portfolio == "CONSERVATIVE"


def test_reduce_risk_empty_portfolio_has_no_sigma_condition():
    cs = cands()
    cs[0].weights = np.zeros(5)
    cs[0].metrics["vol_h"] = 0.0
    feas = {c.name: c for c in cs if c.name != "HOLD"}
    r = rule_decision(feas, [RuleEvent("R14", "soft", None, "x")], cs[0])
    assert (r.action, r.portfolio) == ("REDUCE_RISK", "MIN_VAR")


def test_judge_low_vol_uses_current_sigma_of_infeasible_hold():
    cs = {c.name: c for c in cands()}
    cs["HOLD"].passed_hard_rules = False
    assert _low_vol(cs, ["MIN_VAR", "BALANCED", "GROWTH"]) == ["MIN_VAR", "BALANCED"]
    cs["HOLD"].weights = np.zeros(5)
    assert _low_vol(cs, ["GROWTH"]) == ["GROWTH"]


def test_r12_on_balanced_no_longer_blocks_rebalance():
    r = rd(BALANCED={"cvar95_param": 0.2})
    assert (r.action, r.portfolio) == ("REBALANCE", "BALANCED")
    r = rd(BALANCED={"cvar95_param": 0.2, "exp_ret_h": -0.5})
    assert r.portfolio == "HOLD"


class SpyFake:
    """Mô hình giả như test_backtest; skill_raw cấu hình qua thuộc tính lớp."""
    raw = None

    def fit(self, returns, as_of, market=None):
        return self

    def predict(self, returns, as_of, market=None):
        n = returns.shape[1]
        q = returns.tail(20).mean().to_numpy() * 20
        om = returns.tail(60).var().to_numpy() * 20
        skill = np.linspace(-0.1, 0.3, n)
        sr = None if self.raw is None else np.full(n, self.raw)
        return ViewSet("B3", as_of.date(), list(returns.columns), q, np.where(skill > 0, om, np.inf), skill, skill > 0,
                       np.sqrt(om), skill_raw=sr)


def test_r14_drawdown_vs_252_session_peak_never_reset(conn, monkeypatch):  # noqa: F811
    path = [20000.0] * 7 + [16000.0] * 24 + [12000.0] * 29
    seed_db(conn, price_override={t: path for t in TICK})
    seen, real = [], BT.decide_session

    def spy(ctx, *a, **k):
        res = real(ctx, *a, **k)
        seen.append((ctx.drawdown, any(e.rule_id == "R14" for e in res.decision.events)))
        return res
    monkeypatch.setattr(BT, "decide_session", spy)
    s = bt_settings(H=5, w_max=0.4, g_max=0.8)
    s["profiles"]["Cân bằng"]["drawdown_limit"] = 0.15
    run_backtest({"B3": SpyFake}, strategies=["R"], settings=s, conn=conn, run_id="r14")
    dds = [d for d, _ in seen]
    assert dds == sorted(dds) and dds[-1] > 0.3
    assert all(f == (d > 0.15) for d, f in seen)


def test_valid_ratio_counts_kept_views():
    uni, ok = ["A", "B", "C", "D"], np.array([True, True, True, False])
    v = ViewSet("B3", None, ["A", "B", "C", "D"], np.zeros(4), np.array([1.0, np.inf, 1.0, 1.0]), np.zeros(4), np.ones(4, bool),
                skill_raw=np.full(4, 0.5))
    assert _valid_ratio(v, uni, ok) == 2 / 3


def test_r13_driven_by_kept_views_in_backtest(conn, monkeypatch):  # noqa: F811
    seed_db(conn)
    got, real = [], BT.decide_session

    def spy(ctx, *a, **k):
        res = real(ctx, *a, **k)
        got.append((ctx.valid_view_ratio, any(e.rule_id == "R13" for e in res.decision.events)))
        return res

    class NoView(SpyFake):
        raw = 0.5

        def predict(self, returns, as_of, market=None):
            v = super().predict(returns, as_of, market)
            n = len(v.tickers)
            return dataclasses.replace(v, omega=np.full(n, np.inf), kept=np.zeros(n, bool))
    monkeypatch.setattr(BT, "decide_session", spy)
    run_backtest({"B3": NoView}, strategies=["R"], settings=bt_settings(), conn=conn, run_id="r13")
    assert got and all(x == (0.0, True) for x in got)


def test_training_columns_subset_of_members_leq_t_union_held(conn):  # noqa: F811
    seed_db(conn)
    late = DAYS[I0 + 30].date()
    conn.execute("DELETE FROM market.vn30_membership WHERE ticker = 'F'")
    conn.execute("INSERT INTO market.vn30_membership VALUES ('F', ?, NULL)", [late])
    seen = []

    class Rec(SpyFake):
        def fit(self, returns, as_of, market=None):
            seen.append((pd.Timestamp(as_of), list(returns.columns)))
            return self
    run_backtest({"B3": Rec}, strategies=["B0", "B3"], settings=bt_settings(H=20), conn=conn, run_id="m2")
    assert seen
    for day, cols in seen:
        assert ("F" in cols) == (day >= pd.Timestamp(late)), (day, cols)
    since = {t: pd.Timestamp(DAYS[0]) for t in TICK}
    since["F"] = pd.Timestamp(late)
    raw = np.ones((N_DAYS, len(TICK)))
    p = prefit.plan(DAYS, raw, TICK, I0, 20, 1, since)
    assert all(("F" in c) == (DAYS[i] >= pd.Timestamp(late)) for i, c in p)


def test_high_turnover_that_pays_gives_no_r10_and_rebalances():
    cs = cands(HOLD={"exp_ret_h": 0.002, "turnover": 0.0}, BALANCED={"exp_ret_h": 0.03, "turnover": 0.6, "est_cost": 0.004})
    ctx = ctx_()
    apply_hard_rules(cs, ctx)
    soft = soft_warnings(cs, ctx)
    assert not any(e.rule_id == "R10" and e.candidate == "BALANCED" for e in soft)
    feas = {c.name: c for c in cs if c.passed_hard_rules}
    hold = next(c for c in cs if c.name == "HOLD")
    r = rule_decision(feas, soft, hold, risk_lambda=3.0)
    assert (r.action, r.portfolio) == ("REBALANCE", "BALANCED")
    assert rule_decision(feas, soft, hold).portfolio == "BALANCED"


def test_rebalance_not_worth_its_cost_holds():
    cs = cands(HOLD={"exp_ret_h": 0.02}, BALANCED={"exp_ret_h": 0.021, "est_cost": 0.004})
    ctx = ctx_()
    apply_hard_rules(cs, ctx)
    soft = soft_warnings(cs, ctx)
    feas = {c.name: c for c in cs if c.passed_hard_rules}
    r = rule_decision(feas, soft, next(c for c in cs if c.name == "HOLD"), risk_lambda=3.0)
    assert (r.action, r.portfolio) == ("HOLD", "HOLD")


def test_r13_no_longer_blocks_rebalance_a96():
    cs = cands(HOLD={"exp_ret_h": 0.002}, BALANCED={"exp_ret_h": 0.03})
    ctx = ctx_()
    apply_hard_rules(cs, ctx)
    soft = soft_warnings(cs, ctx) + [RuleEvent("R13", "soft", None, "dự báo yếu")]
    feas = {c.name: c for c in cs if c.passed_hard_rules}
    assert rule_decision(feas, soft, next(c for c in cs if c.name == "HOLD"), risk_lambda=3.0).portfolio == "BALANCED"


def test_gate_passes_investor_lambda_to_rule_decision(monkeypatch):
    from app.dss.decision import jev_gate
    seen = {}
    orig = jev_gate.rule_decision

    def spy(*a, **kw):
        seen.update(kw)
        return orig(*a, **kw)
    monkeypatch.setattr(jev_gate, "rule_decision", spy)
    from tests.test_judge import cfg_for
    jev_gate.run_gate(ctx_(), cands(), None, cfg_for(mode="OFF"))
    assert seen["risk_lambda"] == ctx_().risk_lambda


def test_hold_reason_quantifies_gain_vs_cost():
    cs = cands(HOLD={"exp_ret_h": 0.02}, BALANCED={"exp_ret_h": 0.021, "est_cost": 0.004})
    ctx = ctx_()
    apply_hard_rules(cs, ctx)
    feas = {c.name: c for c in cs if c.passed_hard_rules}
    r = rule_decision(feas, soft_warnings(cs, ctx), next(c for c in cs if c.name == "HOLD"), risk_lambda=3.0)
    assert r.portfolio == "HOLD" and "chi phí 0.40%" in r.reasons[0] and "lợi ích kỳ vọng" in r.reasons[0]
