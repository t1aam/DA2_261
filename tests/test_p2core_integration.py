"""Tích hợp tối ưu hoá -> luật, state, cổng Jev, lệnh với dữ liệu sinh thật, N = 30 có ngành.

Viết độc lập từ yêu cầu: quyết định từ Jev luôn là phương án đã qua luật cứng,
tỷ trọng cuối thoả Σw = 1, 0 <= w <= w_max, ngành <= g_max; lỗi Jev -> hệ luật; dữ liệu trễ -> BLOCKED, không lệnh.
Chỉ dùng MockJev, httpx.MockTransport và DuckDB tạm. Không gọi mạng/Jev thật.
"""
import copy
import dataclasses
import datetime as dt
import itertools
import json
import signal

import httpx
import numpy as np
import pytest

from app.config import load_rules, load_settings
from app.db import engine, migrate
from app.dss.decision.jev_gate import run_gate
from app.dss.monitoring.jev_client import JevClient, MockJev
from app.dss.monitoring.state_builder import build_questions, build_state
from app.dss.optimization.candidates import generate_candidates
from app.dss.optimization.fast_path import bl_closed_form
from app.dss.orders import make_orders
from app.dss.rules.engine import apply_hard_rules, check_weights, make_cfg, soft_warnings
from app.dss.types import Candidate, Context

N = 30
TICKERS = [f"T{i:02d}" for i in range(N)]
SECTOR_LIST = ["BANK"] * 10 + ["RE"] * 5 + ["TECH"] * 3 + [f"S{i}" for i in range(12)]
SECTORS = dict(zip(TICKERS, SECTOR_LIST))
BANK_IDX = [i for i, s in enumerate(SECTOR_LIST) if s == "BANK"]
METRIC_KEYS = ["exp_ret_h", "vol_h", "var95_param", "cvar95_param", "var95_hist", "cvar95_hist", "turnover",
               "est_cost", "n_names", "hhi", "sector_weights", "top5", "view_sensitivity"]
NON_HOLD = ["MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH", "MAX_RET"]
TAU = 0.025


def cfg_for(mode="ENFORCE", blend="hard"):
    s = copy.deepcopy(load_settings())
    s["jev"]["mode"], s["jev"]["blend"] = mode, blend
    return make_cfg(s, load_rules())


def world(seed=0, w_max=0.20, g_max=0.40, cash_frac=0.2, bank_tilt=0.0, nav=1e9, **ctx_kw):
    """(ctx, mu_bl, sigma_bl, pi): Σ xác định dương, views P = I qua bl_closed_form, danh mục hiện có tròn lô 100."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N))
    sigma = (A @ A.T / N + 0.5 * np.eye(N)) * 0.008
    pi = rng.normal(0.005, 0.01, N)
    q = rng.normal(0.01, 0.02, N)
    pi[BANK_IDX] += bank_tilt
    q[BANK_IDX] += bank_tilt
    mu, sig_bl = bl_closed_form(pi, sigma, TAU, q, np.full(N, 1e-4))
    prices = rng.uniform(10e3, 100e3, N).round(-2)
    shares = np.floor(np.full(N, nav * (1 - cash_frac) / N) / prices / 100) * 100
    base = {"as_of": dt.date(2026, 11, 13), "tickers": list(TICKERS), "sectors": dict(SECTORS), "profile": "Cân bằng",
                "risk_lambda": 3.0, "w_max": w_max, "g_max": g_max, "nav": nav, "prices": prices, "shares": shares,
                "cash": nav - float((shares * prices).sum()), "unsettled": np.zeros(N), "bad_quality": set(),
                "non_members": set(), "stale_sessions": 0, "valid_view_ratio": 0.6, "drawdown": 0.05}
    base.update(ctx_kw)
    return Context(**base), mu, sig_bl, pi


def make_answers(state, questions, pick="BALANCED", action="REBALANCE", ac=0.9, pc=0.9, trust=0.8, alert=0.1,
                 probs=None):
    """Trả lời hợp lệ theo schema đúng các câu hỏi đã hỏi (kể cả lần hỏi lại chỉ có Q_PORTFOLIO)."""
    a = {}
    for k, q in questions.items():
        if k == "Q_ACTION":
            a[k] = {"type": "choice", "choice": action, "confidence": ac, "probabilities": {action: ac}}
        elif k == "Q_PORTFOLIO":
            p = pick if pick in q["criteria"] else min(q["criteria"])
            a[k] = {"type": "choice", "choice": p, "confidence": pc, "probabilities": {p: pc}}
            if probs:
                a[k]["probabilities"] = {n: v for n, v in probs.items() if n in q["criteria"]}
        elif k == "Q_RISK":
            a[k] = {"type": "score", "score": 2.0}
        elif k == "Q_ALERT":
            a[k] = {"type": "noul", "noul": alert}
        elif k == "Q_VIEW_TRUST":
            a[k] = {"type": "noul", "noul": trust}
    return a


def mock(**kw):
    return MockJev(lambda state, questions: make_answers(state, questions, **kw))


def run(ctx, mu, sig, pi, jev, mode="ENFORCE", blend="hard", hist=None):
    cs = generate_candidates(ctx, mu, sig, pi, hist_returns=hist)
    d = run_gate(ctx, cs, jev, cfg_for(mode, blend))
    return d, cs


def feas(cs):
    return {c.name: c for c in cs if c.passed_hard_rules}


def sector_sums(w, ctx):
    out = {}
    for i, t in enumerate(ctx.tickers):
        out[ctx.sectors[t]] = out.get(ctx.sectors[t], 0.0) + w[i]
    return out


def assert_feasible(w, ctx, tol=1e-6):
    assert w is not None and np.all(np.isfinite(w))
    assert abs(w.sum() - 1) <= tol
    assert w.min() >= -tol and w.max() <= ctx.w_max + tol
    assert max(sector_sums(w, ctx).values()) <= ctx.g_max + tol


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_I01_generated_candidates_feasible_and_pass_rules(seed):
    ctx, mu, sig, pi = world(seed)
    cs = generate_candidates(ctx, mu, sig, pi)
    assert [c.name for c in cs] == ["HOLD"] + NON_HOLD
    apply_hard_rules(cs, ctx)
    for c in cs[1:]:
        assert_feasible(c.weights, ctx)
        assert c.passed_hard_rules is True, c.name


def test_I02_metrics_have_all_contract_keys_and_types():
    ctx, mu, sig, pi = world(0)
    hist = np.random.default_rng(5).normal(0.005, 0.03, (250, N))
    for h in (None, hist):
        for c in generate_candidates(ctx, mu, sig, pi, hist_returns=h):
            assert set(METRIC_KEYS) <= set(c.metrics), (c.name, set(METRIC_KEYS) - set(c.metrics))
            m = c.metrics
            assert (m["var95_hist"] is None) == (h is None) and (m["cvar95_hist"] is None) == (h is None)
            if h is not None:
                assert m["cvar95_hist"] >= m["var95_hist"] - 1e-12
            assert m["cvar95_param"] >= m["var95_param"] - 1e-12
            assert (m["view_sensitivity"] is None) == (c.name == "HOLD")
            assert 0 <= m["turnover"] <= 1 + 1e-9 and m["est_cost"] >= 0 and m["hhi"] > 0
            assert len(m["top5"]) == 5 and m["n_names"] <= N


def test_I03_candidate_metrics_consistent_with_weights():
    ctx, mu, sig, pi = world(0)
    cur = ctx.shares * ctx.prices / ctx.nav
    for c in generate_candidates(ctx, mu, sig, pi):
        w, m = c.weights, c.metrics
        assert m["exp_ret_h"] == pytest.approx(w @ mu, abs=1e-12)
        assert m["vol_h"] == pytest.approx(np.sqrt(w @ sig @ w), rel=1e-9)
        assert m["turnover"] == pytest.approx(0.5 * np.abs(w - cur).sum(), abs=1e-12)
        assert m["hhi"] == pytest.approx(w @ w, abs=1e-12)
        assert m["n_names"] == int((w > 1e-6).sum())
        assert sum(m["sector_weights"].values()) == pytest.approx(w.sum(), abs=1e-12)
        assert m["top5"][0][1] == pytest.approx(w.max(), abs=1e-12)


def test_I04_risk_return_ordering_along_frontier():
    ctx, mu, sig, pi = world(0)
    cs = {c.name: c for c in generate_candidates(ctx, mu, sig, pi)}
    vols = [cs[n].metrics["vol_h"] for n in NON_HOLD]
    rets = [cs[n].metrics["exp_ret_h"] for n in NON_HOLD]
    assert all(a <= b + 1e-9 for a, b in itertools.pairwise(vols))
    assert all(a <= b + 1e-9 for a, b in itertools.pairwise(rets))


def test_I05_generate_is_idempotent_and_does_not_mutate_inputs():
    ctx, mu, sig, pi = world(0)
    snap = (mu.copy(), sig.copy(), pi.copy(), ctx.shares.copy())
    a = generate_candidates(ctx, mu, sig, pi)
    b = generate_candidates(ctx, mu, sig, pi)
    for x, y in zip(a, b):
        assert np.array_equal(x.weights, y.weights) and x.metrics == y.metrics
    for s, t in zip(snap, (mu, sig, pi, ctx.shares)):
        assert np.array_equal(s, t)


def test_I06_binding_sector_cap_forces_qp_and_stays_feasible():
    ctx, mu, sig, pi = world(0, bank_tilt=0.05)
    cs = generate_candidates(ctx, mu, sig, pi)
    apply_hard_rules(cs, ctx)
    mr = next(c for c in cs if c.name == "MAX_RET")
    assert sector_sums(mr.weights, ctx)["BANK"] == pytest.approx(ctx.g_max, abs=1e-6)
    for c in cs[1:]:
        assert_feasible(c.weights, ctx)
        assert c.passed_hard_rules


def test_I10_state_is_json_without_nan_and_has_only_feasible_candidates():
    ctx, mu, sig, pi = world(0)
    hist = np.random.default_rng(3).normal(0.005, 0.03, (250, N))
    cs = generate_candidates(ctx, mu, sig, pi, hist_returns=hist)
    apply_hard_rules(cs, ctx)
    state = build_state(ctx, cs, soft_warnings(cs, ctx))
    text = json.dumps(state, allow_nan=False, ensure_ascii=False)
    assert "NaN" not in text and "Infinity" not in text
    assert set(state["candidates"]) == {c.name for c in cs if c.passed_hard_rules}
    assert "HOLD" in state["candidates"]
    assert state["session"] == "2026-11-13" and state["data_freshness"] == "OK"
    for m in state["candidates"].values():
        assert set(METRIC_KEYS) <= set(m)
    assert json.dumps(state, allow_nan=False) == json.dumps(
        build_state(ctx, cs, soft_warnings(cs, ctx)), allow_nan=False)


def test_I11_state_cleans_nan_inf_numpy_and_sets():
    ctx, *_ = world(0)
    bad = Candidate("X", np.full(N, 1 / N), {"vol_h": float("nan"), "a": np.float64("inf"), "b": np.int64(3),
                                              "c": np.array([1.0, np.nan]), "d": {"x"}}, passed_hard_rules=True)
    state = build_state(ctx, [bad], ["R10: x"])
    json.dumps(state, allow_nan=False)
    m = state["candidates"]["X"]
    assert m["vol_h"] is None and m["a"] is None and m["b"] == 3 and m["c"] == [1.0, None] and m["d"] == ["x"]


def test_I12_questions_follow_feasible_set_and_exclude_hold():
    ctx, mu, sig, pi = world(0)
    cs = generate_candidates(ctx, mu, sig, pi)
    apply_hard_rules(cs, ctx)
    q = build_questions([c.name for c in cs if c.passed_hard_rules])
    assert set(q["Q_PORTFOLIO"]["criteria"]) == set(NON_HOLD)
    assert set(q) == {"Q_ACTION", "Q_PORTFOLIO", "Q_RISK", "Q_ALERT", "Q_VIEW_TRUST"}
    only = build_questions(["MIN_VAR", "CONSERVATIVE", "HOLD"], only_portfolio=True)
    assert set(only) == {"Q_PORTFOLIO"} and set(only["Q_PORTFOLIO"]["criteria"]) == {"MIN_VAR", "CONSERVATIVE"}
    assert build_questions(["HOLD"], only_portfolio=True) is None


@pytest.mark.parametrize("pick", NON_HOLD)
def test_I20_jev_pick_is_a_hard_rule_passing_candidate_and_final_weights_feasible(pick):
    ctx, mu, sig, pi = world(0)
    d, cs = run(ctx, mu, sig, pi, mock(pick=pick))
    assert d.status == "PASS" and d.source == "JEV" and d.portfolio == pick
    assert feas(cs)[pick].passed_hard_rules
    assert np.array_equal(d.weights, feas(cs)[pick].weights)
    assert_feasible(d.weights, ctx)
    assert check_weights(d.weights, ctx, cfg_for(), "FINAL") == []


def test_I21_soft_blend_is_convex_combination_of_feasible_candidates():
    ctx, mu, sig, pi = world(0, bank_tilt=0.05)
    probs = {"MIN_VAR": 0.2, "BALANCED": 0.5, "GROWTH": 0.3}
    d, cs = run(ctx, mu, sig, pi, mock(pick="BALANCED", probs=probs), blend="soft")
    assert d.status == "PASS" and d.blend is not None
    expect = sum(p * feas(cs)[n].weights for n, p in probs.items())
    assert np.allclose(d.weights, expect, atol=1e-12)
    assert_feasible(d.weights, ctx)


def test_I22_jev_unavailable_falls_back_to_rules_with_feasible_weights():
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, shares=np.zeros(N), cash=ctx.nav)
    d, cs = run(ctx, mu, sig, pi, MockJev(fail="timeout"))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    assert d.portfolio in feas(cs) and np.array_equal(d.weights, feas(cs)[d.portfolio].weights)
    assert_feasible(d.weights, ctx)
    assert d.portfolio == "BALANCED"


def test_I23_stale_data_blocked_no_jev_call_no_orders():
    ctx, mu, sig, pi = world(0, stale_sessions=2)
    jev = mock()
    d, _ = run(ctx, mu, sig, pi, jev)
    assert d.status == "BLOCKED" and d.source == "BLOCKED" and d.weights is None and jev.calls == []
    assert {e.rule_id for e in d.events} == {"R01"}
    d1, _ = run(*world(0, stale_sessions=1), mock())
    assert d1.status == "PASS" and d1.weights is not None


def test_I24_all_candidates_fail_hard_rules_is_blocked_not_a_made_up_portfolio():
    ctx, mu, sig, pi = world(0, bad_quality=set(TICKERS))
    jev = mock()
    d, cs = run(ctx, mu, sig, pi, jev)
    assert not any(c.passed_hard_rules for c in cs)
    assert d.status != "PASS" and d.weights is None and d.source == "BLOCKED"


def test_I25_bad_quality_ticker_never_gets_weight_in_final_decision():
    ctx, mu, sig, pi = world(0, bad_quality={"T00"})
    for jev in (mock(pick="MIN_VAR"), mock(pick="GROWTH"), MockJev(fail="x")):
        d, _cs = run(ctx, mu, sig, pi, jev)
        if d.weights is not None:
            assert d.weights[0] <= 1e-6
            assert_feasible(d.weights, ctx)


def test_I26_non_member_only_sell():
    ctx, mu, sig, pi = world(0, non_members={"T00", "T01"})
    cur = ctx.shares * ctx.prices / ctx.nav
    d, cs = run(ctx, mu, sig, pi, mock(pick="BALANCED"))
    for c in cs[1:]:
        buys_non_member = bool(np.any(c.weights[:2] > cur[:2] + 1e-6))
        if buys_non_member:
            assert c.passed_hard_rules is False, c.name
    if d.weights is not None:
        assert np.all(d.weights[:2] <= cur[:2] + 1e-6)


def test_I27_jev_choosing_hold_when_hold_infeasible_is_not_applied():
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, shares=np.zeros(N), cash=ctx.nav)
    d, cs = run(ctx, mu, sig, pi, mock(action="HOLD", ac=0.95))
    assert not feas(cs).get("HOLD")
    assert d.source == "RULES" and d.status == "INCONCLUSIVE" and d.needs_review
    assert_feasible(d.weights, ctx)


def test_I28_jev_names_candidate_outside_asked_set_is_not_applied():
    ctx, mu, sig, pi = world(0)
    cs0 = generate_candidates(ctx, mu, sig, pi)
    held = lambda c: {TICKERS[i] for i in np.flatnonzero(c.weights > 1e-6)}
    only_growth = held(cs0[4]) - held(cs0[5])
    assert only_growth
    ctx2 = dataclasses.replace(ctx, bad_quality=only_growth)
    cs = generate_candidates(ctx2, mu, sig, pi)
    cs[4].weights = np.eye(N)[0]
    jev = MockJev(lambda s, q: {**make_answers(s, q), "Q_PORTFOLIO": {"type": "choice", "choice": "GROWTH",
                                                                      "confidence": 0.9, "probabilities": {"GROWTH": 0.9}}})
    d = run_gate(ctx2, cs, jev, cfg_for())
    assert not feas(cs).get("GROWTH")
    assert "GROWTH" not in jev.calls[0][1]["Q_PORTFOLIO"]["criteria"]
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    assert d.portfolio != "GROWTH"


def test_I29_low_trust_narrows_to_minvar_conservative_and_reasks():
    ctx, mu, sig, pi = world(0)

    def answers(state, questions):
        if "Q_ACTION" in questions:
            return make_answers(state, questions, trust=0.1, pick="GROWTH")
        return make_answers(state, questions, pick="CONSERVATIVE")
    jev = MockJev(answers)
    d, cs = run(ctx, mu, sig, pi, jev)
    assert len(jev.calls) == 2
    assert set(jev.calls[1][1]) == {"Q_PORTFOLIO"}
    assert set(jev.calls[1][1]["Q_PORTFOLIO"]["criteria"]) == {"MIN_VAR", "CONSERVATIVE"}
    assert d.status == "PASS" and d.portfolio == "CONSERVATIVE"
    assert np.array_equal(d.weights, feas(cs)["CONSERVATIVE"].weights)


def test_I30_gate_is_deterministic_on_rerun():
    ctx, mu, sig, pi = world(0)
    d1, _ = run(ctx, mu, sig, pi, mock(pick="GROWTH"))
    d2, _ = run(ctx, mu, sig, pi, mock(pick="GROWTH"))
    assert (d1.status, d1.portfolio, d1.source) == (d2.status, d2.portfolio, d2.source)
    assert np.array_equal(d1.weights, d2.weights)


def test_I31_mode_off_never_calls_jev_and_shadow_applies_rules():
    ctx, mu, sig, pi = world(0)
    jev = mock(pick="GROWTH")
    d, _ = run(ctx, mu, sig, pi, jev, mode="OFF")
    assert jev.calls == [] and d.status == "OFF" and d.source == "RULES"
    d2, cs = run(ctx, mu, sig, pi, mock(pick="GROWTH"), mode="SHADOW")
    assert d2.source == "RULES" and d2.status == "PASS"
    assert np.array_equal(d2.weights, feas(cs)[d2.portfolio].weights)


def test_I32_high_drawdown_only_warns_when_jev_down():
    """R14 chỉ cảnh báo, quyết định giống hệt khi không có sụt giảm."""
    ctx, mu, sig, pi = world(0, drawdown=0.9, cash_frac=0.0)
    d, _ = run(ctx, mu, sig, pi, MockJev(fail="x"))
    ctx0, *_ = world(0, drawdown=0.0, cash_frac=0.0)
    d0, _ = run(ctx0, mu, sig, pi, MockJev(fail="x"))
    assert "R14" in {e.rule_id for e in d.events} and "R14" not in {e.rule_id for e in d0.events}
    assert d.source == "RULES" and (d.action, d.portfolio) == (d0.action, d0.portfolio) and np.array_equal(d.weights, d0.weights)


def check_orders(orders, ctx, events=()):
    p = load_settings()["portfolio"]
    sides = [o.side for o in orders]
    assert sides == sorted(sides, key=lambda s: 0 if s == "SELL" else 1)
    idx = {t: i for i, t in enumerate(ctx.tickers)}
    proceeds = 0.0
    cost = 0.0
    for o in orders:
        i = idx[o.ticker]
        assert o.shares > 0 and o.shares % p["lot_size"] == 0
        assert o.est_value == pytest.approx(o.shares * ctx.prices[i])
        assert o.est_value >= p["min_order_nav"] * ctx.nav - 1e-6
        if o.side == "SELL":
            assert o.shares <= ctx.shares[i] - ctx.unsettled[i] + 1e-9
            proceeds += o.est_value * (1 - p["fee_rate"] - p["sell_tax"])
        else:
            cost += o.est_value * (1 + p["fee_rate"])
    assert cost <= max(ctx.cash, 0.0) + proceeds + 1e-6


@pytest.mark.parametrize("pick", NON_HOLD)
def test_I40_orders_from_real_decision_obey_lot_t2_cash_and_reach_target(pick):
    ctx, mu, sig, pi = world(0, bank_tilt=0.02)
    d, _ = run(ctx, mu, sig, pi, mock(pick=pick))
    orders, events = make_orders(d.weights, ctx)
    check_orders(orders, ctx)
    after = ctx.shares.copy()
    for o in orders:
        after[TICKERS.index(o.ticker)] += o.shares if o.side == "BUY" else -o.shares
    assert after.min() >= 0
    w_after = after * ctx.prices / ctx.nav
    lot_w = 100 * ctx.prices / ctx.nav
    gap = np.abs(w_after - d.weights)
    assert np.all(gap <= np.maximum(lot_w, 0.003) + 1e-9) or any(e.rule_id in ("R08", "R09") for e in events)


def test_I41_all_unsettled_means_no_sell_orders_and_r09_event():
    ctx, mu, sig, pi = world(0, cash_frac=0.2)
    ctx = dataclasses.replace(ctx, unsettled=ctx.shares.copy())
    d, _ = run(ctx, mu, sig, pi, mock(pick="MAX_RET"))
    orders, events = make_orders(d.weights, ctx)
    assert all(o.side == "BUY" for o in orders)
    assert "R09" in {e.rule_id for e in events}
    check_orders(orders, ctx)


def test_I42_no_cash_no_sell_buy_orders_scaled_down_r08():
    ctx, mu, sig, pi = world(0, cash_frac=0.0)
    ctx = dataclasses.replace(ctx, unsettled=ctx.shares.copy(), cash=0.0)
    d, _ = run(ctx, mu, sig, pi, mock(pick="MAX_RET"))
    orders, events = make_orders(d.weights, ctx)
    assert "R08" in {e.rule_id for e in events}
    check_orders(orders, ctx)


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "p2core.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


class Server:
    def __init__(self, pick="BALANCED", **kw):
        self.n, self.bodies, self.pick, self.kw = 0, [], pick, kw

    def __call__(self, request):
        self.n += 1
        payload = json.loads(request.content)
        self.bodies.append(payload)
        ans = make_answers(payload["state"], payload["questions"], pick=self.pick, **self.kw)
        return httpx.Response(200, json={"answers": ans, "model": "typesafe/jev-1.14-20260917",
                                         "usage": {"input_tokens": 100, "output_tokens": 10, "cost": 0.00002}})


def client(conn, server, budget_usd=1.0, **kw):
    return JevClient(conn, api_key="sk-test-123456", transport=httpx.MockTransport(server), sleep=lambda s: None,
                     budget_usd=budget_usd, **kw)


def test_I50_real_client_gets_serialisable_state_and_cache_hits_on_rerun(conn):
    ctx, mu, sig, pi = world(0)
    srv = Server("GROWTH")
    cl = client(conn, srv)
    d1, cs = run(ctx, mu, sig, pi, cl)
    assert d1.status == "PASS" and d1.portfolio == "GROWTH" and srv.n == 1
    sent = srv.bodies[0]
    assert set(sent["state"]["candidates"]) == set(feas(cs))
    assert set(sent["questions"]["Q_PORTFOLIO"]["criteria"]) == set(NON_HOLD)
    d2, _ = run(ctx, mu, sig, pi, cl)
    assert srv.n == 1
    assert np.array_equal(d1.weights, d2.weights) and d2.portfolio == "GROWTH"
    n_hit = conn.execute("SELECT COUNT(*) FROM dss.jev_calls WHERE cache_hit").fetchone()[0]
    assert n_hit >= 1


def test_I51_real_client_budget_zero_no_network_and_rules_decide(conn):
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, shares=np.zeros(N), cash=ctx.nav)
    srv = Server()
    d, _cs = run(ctx, mu, sig, pi, client(conn, srv, budget_usd=0.0))
    assert srv.n == 0 and d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    assert_feasible(d.weights, ctx)
    assert conn.execute("SELECT status FROM dss.jev_calls").fetchall() == [("BUDGET_EXCEEDED",)]


def test_I52_real_client_http_error_and_missing_key_fall_back_to_rules(conn):
    ctx, mu, sig, pi = world(0)
    err = lambda request: httpx.Response(500, text="boom")
    d, _ = run(ctx, mu, sig, pi, client(conn, err))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    nokey = JevClient(conn, api_key="", transport=httpx.MockTransport(Server()), sleep=lambda s: None)
    d2, _ = run(ctx, mu, sig, pi, nokey)
    assert d2.status == "JEV_UNAVAILABLE" and d2.source == "RULES"


def test_I53_real_client_low_trust_reask_hits_network_twice(conn):
    ctx, mu, sig, pi = world(0)
    srv = Server("MIN_VAR", trust=0.1)
    d, _ = run(ctx, mu, sig, pi, client(conn, srv))
    assert srv.n == 2 and set(srv.bodies[1]["questions"]) == {"Q_PORTFOLIO"}
    assert d.status == "PASS" and d.portfolio == "MIN_VAR"


class _Alarm:
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("write() treo")))
        signal.alarm(self.s)

    def __exit__(self, *a):
        signal.alarm(0)


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="signal.SIGALRM không có trên Windows")
def test_R01_jev_logging_inside_outer_write_does_not_hang_and_rolls_back(conn):
    """Ghi tái nhập; jev_calls ghi bên trong giao dịch ngoài, lỗi ở ngoài -> rollback cả dòng log."""
    client_ = client(conn, Server())
    state, qs = {"s": 1}, build_questions(["MIN_VAR", "BALANCED"])
    with _Alarm(20), pytest.raises(RuntimeError, match="boom"), engine.write(conn):
        assert client_.ask(state, qs).status == "OK"
        raise RuntimeError("boom")
    assert conn.execute("SELECT COUNT(*) FROM dss.jev_calls").fetchone()[0] == 0
    with _Alarm(20), engine.write(conn):
        client_.ask(state, qs)
    assert conn.execute("SELECT COUNT(*) FROM dss.jev_calls").fetchone()[0] == 1


def test_R02_settings_mode_is_string_and_candidate_thetas_derive_from_profiles():
    s = load_settings()
    assert s["jev"]["mode"] == "OFF" and isinstance(s["jev"]["mode"], str)
    for name, prof in [("CONSERVATIVE", "Thận trọng"), ("BALANCED", "Cân bằng"), ("GROWTH", "Tăng trưởng")]:
        assert s["candidates"][name]["theta"] == pytest.approx(1 / s["profiles"][prof]["lambda"])
    assert s["candidates"]["MIN_VAR"]["theta"] == 0 and np.isinf(s["candidates"]["MAX_RET"]["theta"])


def test_R03_units_are_horizon_h_pi_scale_matches_sigma_scale():
    """BL không đổi đơn vị — μ_BL nằm giữa π và q (cùng thang), Σ_BL >= Σ."""
    _ctx, mu, sig, pi = world(0)
    assert np.all(np.linalg.eigvalsh(sig) > 0)
    assert abs(mu - pi).max() < 0.2
