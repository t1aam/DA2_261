"""Quyết định hệ luật chọn U ròng cao nhất với chi phí khấu hao /k; R13 chỉ cảnh báo; nhánh rủi ro giữ nguyên."""
import copy

import pytest

from app.dss.decision import jev_gate
from app.dss.decision.rule_decision import rule_decision
from app.dss.rules.engine import RuleEvent, apply_hard_rules, soft_warnings
from tests.test_judge import cands, cfg_for
from tests.test_rules import ctx_


def rd(k=1.0, lam=3.0, soft_extra=(), ctx=None, **kw):
    cs = cands(**kw)
    ctx = ctx or ctx_()
    apply_hard_rules(cs, ctx)
    soft = soft_warnings(cs, ctx) + list(soft_extra)
    feas = {c.name: c for c in cs if c.passed_hard_rules}
    return rule_decision(feas, soft, next(c for c in cs if c.name == "HOLD"), risk_lambda=lam, cost_k=k)


def test_argmax_can_pick_non_balanced_winner():
    r = rd(HOLD={"exp_ret_h": 0.0}, BALANCED={"exp_ret_h": 0.02}, MIN_VAR={"exp_ret_h": 0.05, "est_cost": 0.001})
    assert (r.action, r.portfolio) == ("REBALANCE", "MIN_VAR")
    assert "U ròng MIN_VAR" in r.reasons[0]


def test_k_amortization_flips_hold_to_rebalance():
    kw = {"HOLD": {"exp_ret_h": 0.02}, "BALANCED": {"exp_ret_h": 0.021, "est_cost": 0.004}, "MIN_VAR": {"exp_ret_h": 0.0},
          "CONSERVATIVE": {"exp_ret_h": 0.0}, "GROWTH": {"exp_ret_h": 0.0}}
    assert rd(k=1, **kw).portfolio == "HOLD"
    r = rd(k=8, **kw)
    assert (r.action, r.portfolio) == ("REBALANCE", "BALANCED")
    assert "khấu hao /k=8" in r.reasons[0] and "chi phí 0.05%" in r.reasons[0]


def test_r13_no_longer_blocks_but_still_warns():
    cs = cands(HOLD={"exp_ret_h": 0.002}, BALANCED={"exp_ret_h": 0.03})
    ctx = ctx_(valid_view_ratio=0.0)
    apply_hard_rules(cs, ctx)
    soft = soft_warnings(cs, ctx)
    assert any(e.rule_id == "R13" for e in soft)
    feas = {c.name: c for c in cs if c.passed_hard_rules}
    r = rule_decision(feas, soft, next(c for c in cs if c.name == "HOLD"), risk_lambda=3.0)
    assert (r.action, r.portfolio) == ("REBALANCE", "BALANCED")


def test_risk_branch_unchanged_by_k_and_utility():
    for k in (1, 8):
        r = rd(k=k, ctx=ctx_(drawdown=0.3), BALANCED={"exp_ret_h": 0.5})
        assert (r.action, r.portfolio) == ("REDUCE_RISK", "MIN_VAR")
        r = rd(k=k, HOLD={"cvar95_param": 0.2}, BALANCED={"exp_ret_h": 0.5})
        assert (r.action, r.portfolio) == ("REDUCE_RISK", "MIN_VAR")


def test_k1_equals_a95_on_hold_vs_balanced():
    """Chỉ HOLD và BALANCED khả thi: k = 1 ≡ so U(BALANCED) ≥ U(HOLD) (hoà → tái cân bằng)."""
    for rb, cost in [(0.03, 0.004), (0.021, 0.004), (0.0, 0.0), (0.0204, 0.004)]:
        cs = cands(HOLD={"exp_ret_h": 0.02}, BALANCED={"exp_ret_h": rb, "est_cost": cost})
        feas = {c.name: c for c in cs if c.name in ("HOLD", "BALANCED")}
        m = {n: c.metrics for n, c in feas.items()}
        ub = m["BALANCED"]["exp_ret_h"] - cost - 1.5 * m["BALANCED"]["vol_h"] ** 2
        uh = m["HOLD"]["exp_ret_h"] - 1.5 * m["HOLD"]["vol_h"] ** 2
        r = rule_decision(feas, [], feas["HOLD"], risk_lambda=3.0, cost_k=1.0)
        assert r.portfolio == ("BALANCED" if ub >= uh else "HOLD")


def test_missing_metrics_fall_back_to_hold():
    cs = cands()
    del cs[3].metrics["exp_ret_h"]
    feas = {c.name: c for c in cs if c.name in ("HOLD", "BALANCED")}
    assert rule_decision(feas, [], feas["HOLD"], risk_lambda=3.0, cost_k=8).portfolio == "HOLD"


def test_r14_on_candidate_excludes_it_from_argmax():
    r = rd(HOLD={"exp_ret_h": 0.0}, BALANCED={"exp_ret_h": 0.5},
           soft_extra=[RuleEvent("R14", "soft", "BALANCED", "x")])
    assert r.portfolio != "BALANCED"


@pytest.mark.parametrize("k", [1, 8])
def test_gate_passes_cost_k(monkeypatch, k):
    seen = {}
    orig = jev_gate.rule_decision

    def spy(*a, **kw):
        seen.update(kw)
        return orig(*a, **kw)
    monkeypatch.setattr(jev_gate, "rule_decision", spy)
    cfg = cfg_for(mode="OFF")
    cfg = copy.deepcopy(cfg)
    cfg["settings"]["portfolio"]["cost_amortization_k"] = k
    jev_gate.run_gate(ctx_(), cands(), None, cfg)
    assert seen["cost_k"] == k


def test_intraday_passes_cost_k():
    import inspect

    from app.dss import intraday
    assert "cost_k=cfg[\"settings\"][\"portfolio\"].get(\"cost_amortization_k\", 1)" in inspect.getsource(intraday.decide_intraday)


def test_a100_r12_on_hold_only_warns_when_cvar_reduce_false():
    """R12 trên HOLD không còn kích hoạt REDUCE_RISK khi cvar_reduce=False; R14 vẫn kích hoạt; mặc định (True) R12 vẫn kích hoạt REDUCE_RISK."""
    from types import SimpleNamespace as NS

    from app.dss.decision.rule_decision import rule_decision

    def cand(name, er, vol, cost=0.0):
        return NS(name=name, metrics={"exp_ret_h": er, "vol_h": vol, "est_cost": cost}, weights=__import__("numpy").ones(2) / 2)

    feas = {"HOLD": cand("HOLD", 0.01, 0.08), "BALANCED": cand("BALANCED", 0.02, 0.08, 0.004), "MIN_VAR": cand("MIN_VAR", 0.0, 0.05, 0.004)}
    r12 = [NS(rule_id="R12", candidate="HOLD")]
    old = rule_decision(feas, r12, risk_lambda=3.0, cost_k=8)
    new = rule_decision(feas, r12, risk_lambda=3.0, cost_k=8, cvar_reduce=False)
    assert old.action == "REDUCE_RISK" and old.portfolio == "MIN_VAR"
    assert new.action == "REBALANCE" and new.portfolio == "BALANCED"
    r14 = rule_decision(feas, [NS(rule_id="R14", candidate=None)], risk_lambda=3.0, cost_k=8, cvar_reduce=False)
    assert r14.action == "REDUCE_RISK"
