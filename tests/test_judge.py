"""Judge 7 bước, quyết định hệ luật, trộn mềm, chế độ OFF/SHADOW/ENFORCE, state_builder."""
import copy
import json

import numpy as np
import pytest

from app.config import load_rules, load_settings
from app.dss.decision.jev_gate import _final_rules, run_gate
from app.dss.decision.judge import Decision
from app.dss.decision.rule_decision import rule_decision
from app.dss.monitoring.jev_client import JevResult, MockJev, state_hash
from app.dss.monitoring.state_builder import build_questions, build_state
from app.dss.rules.engine import apply_hard_rules, make_cfg, soft_warnings
from app.dss.types import Candidate
from tests.test_rules import PRICES, SHARES, ctx_, metrics

HOLD_W = SHARES * PRICES / (SHARES * PRICES).sum()
WEIGHTS = {"HOLD": HOLD_W, "MIN_VAR": np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
           "CONSERVATIVE": np.array([0.25, 0.15, 0.2, 0.2, 0.2]), "BALANCED": np.array([0.3, 0.1, 0.2, 0.2, 0.2]),
           "GROWTH": np.array([0.3, 0.3, 0.1, 0.1, 0.2])}
VOL = {"HOLD": 0.05, "MIN_VAR": 0.02, "CONSERVATIVE": 0.03, "BALANCED": 0.04, "GROWTH": 0.06}


def cfg_for(mode="ENFORCE", blend="hard"):
    s = copy.deepcopy(load_settings())
    s["jev"]["mode"], s["jev"]["blend"] = mode, blend
    return make_cfg(s, load_rules())


def cands(**overrides):
    return [Candidate(n, w.copy(), metrics(vol_h=VOL[n], **({"exp_ret_h": 0.03} if n == "BALANCED" else {}) | overrides.get(n, {})))
            for n, w in WEIGHTS.items()]


def ans(action="REBALANCE", ac=0.9, port="BALANCED", pc=0.9, trust=0.8, alert=0.1, probs=None):
    a = {"Q_ACTION": {"type": "choice", "choice": action},
         "Q_PORTFOLIO": {"type": "choice", "choice": port},
         "Q_RISK": {"type": "score", "score": 2.0},
         "Q_ALERT": {"type": "noul", "noul": alert},
         "Q_VIEW_TRUST": {"type": "noul", "noul": trust}}
    if ac is not None:
        a["Q_ACTION"]["confidence"] = ac
        a["Q_ACTION"]["probabilities"] = {action: ac}
    if pc is not None:
        a["Q_PORTFOLIO"]["confidence"] = pc
        a["Q_PORTFOLIO"]["probabilities"] = {port: pc}
    if probs:
        a["Q_PORTFOLIO"]["probabilities"] = probs
    return a


def gate(answers, ctx=None, cl=None, mode="ENFORCE", blend="hard", cs=None):
    cl = cl or MockJev(answers)
    return run_gate(ctx or ctx_(), cs or cands(), cl, cfg_for(mode, blend)), cl


def feasible_weights(cs):
    return [c.weights for c in cs if c.passed_hard_rules]


def test_step1_blocked_when_stale_no_jev_call():
    d, cl = gate(ans(), ctx_(stale_sessions=3))
    assert d.status == "BLOCKED" and d.source == "BLOCKED" and d.weights is None and cl.calls == []
    assert {e.rule_id for e in d.events} == {"R01"}


def test_step2_jev_unavailable_uses_rules():
    d, _ = gate(None, cl=MockJev(fail="timeout"))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    assert d.portfolio == "BALANCED" and np.allclose(d.weights, WEIGHTS["BALANCED"])


def test_step3_low_trust_narrows_and_reasks():
    def mock(state, questions):
        if "Q_ACTION" in questions:
            return ans(trust=0.2, port="GROWTH")
        return {"Q_PORTFOLIO": {"type": "choice", "choice": "CONSERVATIVE", "confidence": 0.9,
                                          "probabilities": {"CONSERVATIVE": 0.9}}}
    d, cl = gate(None, cl=MockJev(mock))
    assert len(cl.calls) == 2 and set(cl.calls[1][1]) == {"Q_PORTFOLIO"}
    assert set(cl.calls[1][1]["Q_PORTFOLIO"]["criteria"]) == {"MIN_VAR", "CONSERVATIVE"}
    assert d.status == "PASS" and d.portfolio == "CONSERVATIVE" and d.verdict.narrowed
    assert np.allclose(d.weights, WEIGHTS["CONSERVATIVE"])


def test_step3_reask_picks_outside_narrowed_set_not_applied():
    def mock(state, questions):
        if "Q_ACTION" in questions:
            return ans(trust=0.3)
        return {"Q_PORTFOLIO": {"type": "choice", "choice": "GROWTH", "confidence": 0.9,
                                          "probabilities": {"GROWTH": 0.9}}}
    d, _ = gate(None, cl=MockJev(mock))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"


def test_step3_reask_failure_is_unavailable():
    def mock(state, questions):
        return ans(trust=0.1)
    cl = MockJev(mock)
    orig = cl.ask
    cl.ask = lambda s, q, **kw: orig(s, q, **kw) if "Q_ACTION" in q else JevResult("JEV_UNAVAILABLE", reason="timeout")
    d, _ = gate(None, cl=cl)
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"


def test_step4_hold():
    d, _ = gate(ans(action="HOLD", ac=0.9))
    assert d.status == "PASS" and d.action == "HOLD" and d.source == "JEV" and np.allclose(d.weights, HOLD_W)


def test_step4_hold_low_conf_is_inconclusive():
    d, _ = gate(ans(action="HOLD", ac=0.4))
    assert d.status == "INCONCLUSIVE" and d.source == "RULES" and d.needs_review


def test_step5_pass_rebalance_picks_candidate():
    d, _ = gate(ans(port="GROWTH"))
    assert d.status == "PASS" and d.source == "JEV" and d.portfolio == "GROWTH"
    assert not d.needs_review and np.allclose(d.weights, WEIGHTS["GROWTH"])


def test_step5_reduce_risk_only_lower_sigma():
    d, _ = gate(ans(action="REDUCE_RISK", port="GROWTH"))
    assert d.status == "INCONCLUSIVE" and d.source == "RULES"
    d, _ = gate(ans(action="REDUCE_RISK", port="MIN_VAR"))
    assert d.status == "PASS" and d.portfolio == "MIN_VAR"


def test_step5_portfolio_conf_below_threshold_is_inconclusive():
    d, _ = gate(ans(pc=0.4))
    assert d.status == "INCONCLUSIVE" and d.source == "RULES" and d.needs_review


def test_step6_inconclusive_applies_rules_and_flags_review():
    d, _ = gate(ans(action="REBALANCE", ac=0.3, port="GROWTH"))
    assert d.status == "INCONCLUSIVE" and d.source == "RULES" and d.needs_review
    assert np.allclose(d.weights, WEIGHTS["BALANCED"])
    d, _ = gate(ans(action="REVIEW", ac=0.95))
    assert d.status == "INCONCLUSIVE" and d.needs_review


def test_missing_confidence_is_inconclusive():
    d, _ = gate(ans(ac=None))
    assert d.status == "INCONCLUSIVE" and d.source == "RULES"
    d, _ = gate(ans(pc=None))
    assert d.status == "INCONCLUSIVE" and d.source == "RULES"


def test_step7_alert_flag():
    assert gate(ans(alert=0.7))[0].alert and gate(ans(alert=0.5))[0].alert
    assert not gate(ans(alert=0.4))[0].alert
    d, _ = gate(ans(alert=0.9, ac=0.2))
    assert d.status == "INCONCLUSIVE" and d.alert


@pytest.mark.parametrize("bad", ["NOPE", "HOLD"])
def test_choice_outside_set_not_applied(bad):
    d, _ = gate(ans(port=bad))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES" and np.allclose(d.weights, WEIGHTS["BALANCED"])


def test_choice_failing_hard_rules_not_offered_nor_applied():
    cs = cands()
    cs[-1].weights = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    cl = MockJev(ans(port="GROWTH"))
    d, _ = gate(None, cl=cl, cs=cs)
    assert "GROWTH" not in cl.calls[0][1]["Q_PORTFOLIO"]["criteria"]
    assert "GROWTH" not in cl.calls[0][0]["candidates"] and "HOLD" not in cl.calls[0][1]["Q_PORTFOLIO"]["criteria"]
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"


@pytest.mark.parametrize("port", ["MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH"])
def test_jev_weights_always_a_feasible_candidate(port):
    cs = cands()
    d, _ = gate(ans(port=port), cs=cs)
    assert d.source == "JEV" and any(np.allclose(d.weights, w) for w in feasible_weights(cs))


def test_malformed_answers_unavailable():
    a = ans()
    del a["Q_VIEW_TRUST"]
    d, _ = gate(a)
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"


def test_soft_blend_is_convex_combination():
    probs = {"MIN_VAR": 0.2, "CONSERVATIVE": 0.1, "BALANCED": 0.6, "GROWTH": 0.1}
    cs = cands()
    d, _ = gate(ans(port="BALANCED", probs=probs), blend="soft", cs=cs)
    expect = sum(p * WEIGHTS[n] for n, p in probs.items())
    assert d.source == "JEV" and np.allclose(d.weights, expect) and d.weights.sum() == pytest.approx(1)
    assert d.blend == pytest.approx(probs)
    d, _ = gate(ans(port="BALANCED"), blend="soft")
    assert d.blend == {"BALANCED": 1.0} and np.allclose(d.weights, WEIGHTS["BALANCED"])


def test_final_hard_rules_override_jev_decision():
    cs = cands()
    ctx = ctx_()
    apply_hard_rules(cs, ctx)
    feas = {c.name: c for c in cs}
    rd = rule_decision(feas, soft_warnings(cs, ctx))
    bad = Decision("PASS", "REBALANCE", "X", "JEV", np.array([0.9, 0.1, 0, 0, 0]), verdict=None)
    d = _final_rules(bad, rd, ctx, cfg_for(), [])
    assert d.source == "RULES" and d.needs_review and np.allclose(d.weights, rd.weights)
    bad_rules = Decision("RULES", "HOLD", "HOLD", "RULES", np.array([0.9, 0.1, 0, 0, 0]))
    assert _final_rules(bad_rules, rd, ctx, cfg_for(), []).status == "BLOCKED"


def test_mode_off_makes_no_call():
    d, cl = gate(ans(), mode="OFF")
    assert cl.calls == [] and d.status == "OFF" and d.source == "RULES"


def test_mode_shadow_records_verdict_but_applies_rules():
    d, cl = gate(ans(port="GROWTH"), mode="SHADOW")
    assert len(cl.calls) == 1 and d.source == "RULES" and d.verdict.status == "PASS"
    assert d.verdict.portfolio == "GROWTH" and np.allclose(d.weights, WEIGHTS["BALANCED"])


def test_thresholds_from_settings():
    cfg = cfg_for()
    cfg["settings"]["jev"]["thresholds"]["theta_hi"] = 0.95
    d = run_gate(ctx_(), cands(), MockJev(ans(ac=0.9)), cfg)
    assert d.status == "INCONCLUSIVE"


def rd_for(ctx, cs=None, **kw):
    cs = cs or cands(**kw)
    apply_hard_rules(cs, ctx)
    return rule_decision({c.name: c for c in cs if c.passed_hard_rules}, soft_warnings(cs, ctx))


def test_rule_decision_branches():
    assert (rd_for(ctx_()).action, rd_for(ctx_()).portfolio) == ("REBALANCE", "BALANCED")
    r = rd_for(ctx_(drawdown=0.3))
    assert (r.action, r.portfolio) == ("REDUCE_RISK", "MIN_VAR")
    r = rd_for(ctx_(), HOLD={"cvar95_param": 0.2})
    assert (r.action, r.portfolio) == ("REDUCE_RISK", "MIN_VAR")
    r = rd_for(ctx_(), BALANCED={"exp_ret_h": -0.5})
    assert (r.action, r.portfolio) == ("HOLD", "HOLD")
    r = rd_for(ctx_(valid_view_ratio=0.0))
    assert r.portfolio == "BALANCED"


def test_rule_decision_hold_infeasible_a12():
    empty = ctx_(shares=np.zeros(5), cash=100e6)

    def cs(**kw):
        c = cands(**kw)
        c[0].weights = np.zeros(5)
        return c
    assert (rd_for(empty, cs()).action, rd_for(empty, cs()).portfolio) == ("REBALANCE", "BALANCED")
    r = rd_for(empty, cs(BALANCED={"cvar95_param": 0.2}))
    assert r.portfolio == "BALANCED"


def test_state_compact_deterministic_and_hash_stable():
    cs, ctx = cands(), ctx_()
    apply_hard_rules(cs, ctx)
    warns = soft_warnings(cs, ctx)
    s1 = build_state(ctx, cs, warns)
    noisy = [Candidate(c.name, c.weights, {k: (v + 1e-9 if isinstance(v, float) else v) for k, v in c.metrics.items()},
                       True) for c in cs]
    s2 = build_state(ctx, noisy, warns)
    q = build_questions(list(WEIGHTS))
    assert s1 == s2 and state_hash("m", s1, q) == state_hash("m", s2, q)
    assert json.loads(json.dumps(s1)) == s1 and len(json.dumps(s1)) < 6000
    assert set(s1) >= {"session", "investor", "holdings", "candidates", "rule_warnings", "policy"}
    assert not any(k in json.dumps(s1) for k in ("adj_close", "prices"))


def test_questions_filter_portfolio_criteria():
    q = build_questions(["HOLD", "MIN_VAR", "BALANCED"])
    assert list(q["Q_PORTFOLIO"]["criteria"]) == ["MIN_VAR", "BALANCED"]
    assert set(q) == {"Q_ACTION", "Q_PORTFOLIO", "Q_RISK", "Q_ALERT", "Q_VIEW_TRUST"}
    assert "Q_PORTFOLIO" not in build_questions(["HOLD"])
    assert set(build_questions(["MIN_VAR"], only_portfolio=True)) == {"Q_PORTFOLIO"}
