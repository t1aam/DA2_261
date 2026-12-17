"""Mã xấu/ngoài rổ, HOLD còn tiền mặt, chế độ OFF/SHADOW, thiếu vol_h, tỷ trọng đích không hữu hạn."""
import dataclasses

import numpy as np

from app.dss.optimization.candidates import generate_candidates
from app.dss.orders import make_orders
from app.dss.types import is_num
from tests.test_judge import ans, cands, gate
from tests.test_p2core_integration import TICKERS, N, feas, mock, run, world
from tests.test_rules import ctx_


def test_A19_bad_and_non_member_names_get_zero_weight_and_pass_rules():
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, bad_quality={TICKERS[0], TICKERS[1]}, non_members={TICKERS[2]})
    d, cs = run(ctx, mu, sig, pi, mock(pick="GROWTH"))
    for c in cs[1:]:
        assert np.all(c.weights[:3] == 0) and c.passed_hard_rules and abs(c.weights.sum() - 1) < 1e-8, c.name
    assert d.status == "PASS" and d.portfolio == "GROWTH" and np.all(d.weights[:3] == 0)


def test_A19_infeasible_after_exclusion_generates_only_hold_and_blocks_if_hold_blocked():
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, bad_quality=set(TICKERS[:N - 4]))
    cs = generate_candidates(ctx, mu, sig, pi)
    assert [c.name for c in cs] == ["HOLD"]
    d, _ = run(ctx, mu, sig, pi, mock())
    assert d.status == "BLOCKED" and d.source == "BLOCKED" and d.weights is None


def test_A19_infeasible_after_exclusion_hold_still_feasible_rules_hold():
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, non_members=set(TICKERS[:N - 4]))
    d, cs = run(ctx, mu, sig, pi, mock())
    assert [c.name for c in cs] == ["HOLD"] and cs[0].passed_hard_rules
    assert d.source == "RULES" and d.portfolio == "HOLD" and d.status == "JEV_UNAVAILABLE" or d.source == "RULES"
    assert np.array_equal(d.weights, cs[0].weights)


def test_A18_jev_hold_with_residual_cash_passes_final_rules():
    ctx, mu, sig, pi = world(0)
    d, cs = run(ctx, mu, sig, pi, mock(action="HOLD", ac=0.95))
    assert feas(cs).get("HOLD") is not None
    assert d.status == "PASS" and d.source == "JEV" and d.portfolio == "HOLD" and d.weights.sum() < 0.9


def test_A20_mode_off_has_own_status_and_verdict():
    d, cl = gate(ans(), mode="OFF")
    assert cl.calls == [] and d.status == "OFF" and d.verdict.status == "OFF" and d.source == "RULES"
    assert not d.needs_review


def test_reviewer5_blocked_in_shadow_mode_no_call():
    d, cl = gate(ans(), ctx_(stale_sessions=3), mode="SHADOW")
    assert d.status == "BLOCKED" and d.source == "BLOCKED" and d.weights is None and cl.calls == []


def test_reviewer4_missing_vol_h_is_inconclusive_not_keyerror():
    cs = cands()
    del cs[1].metrics["vol_h"]
    d, _ = gate(ans(action="REDUCE_RISK", port="MIN_VAR"), cs=cs)
    assert d.status == "INCONCLUSIVE" and d.source == "RULES" and d.needs_review


def test_reviewer2_make_orders_rejects_non_finite_target():
    ctx, *_ = world(0)
    for bad in (np.nan, np.inf):
        w = np.full(N, 1 / N)
        w[3] = bad
        orders, events = make_orders(w, ctx)
        assert orders == [] and [e.rule_id for e in events] == ["R04"]


def test_is_num():
    assert is_num(1) and is_num(0.5)
    assert not is_num(True) and not is_num(float("nan")) and not is_num("1") and not is_num(10**400)
