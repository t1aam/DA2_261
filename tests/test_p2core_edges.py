"""Ca biên của lõi quyết định, viết từ yêu cầu: danh mục rỗng/còn tiền mặt,
ít mã, w_max·N sát 1, trần ngành chặt, Σ suy biến, hoà điểm μ, θ = 0 và θ = ∞, không có view hợp lệ.

Test mang nhãn OPEN ghi lại hành vi hiện tại của điểm yêu cầu còn mở (không khẳng định là lỗi).
"""
import copy
import dataclasses

import cvxpy as cp
import numpy as np
import pytest

from app.config import load_settings
from app.dss.monitoring.jev_client import MockJev
from app.dss.monitoring.state_builder import build_state
from app.dss.optimization.candidates import generate_candidates
from app.dss.optimization.cla import cla
from app.dss.optimization.fast_path import bl_closed_form, candidates_batch, fast_long_only
from app.dss.orders import make_orders
from app.dss.rules.engine import apply_hard_rules, check_weights, soft_warnings
from app.dss.types import Context
from tests.test_p2core_integration import (
    BANK_IDX,
    NON_HOLD,
    SECTOR_LIST,
    TAU,
    TICKERS,
    N,
    assert_feasible,
    check_orders,
    mock,
    run,
    sector_sums,
    world,
)


def ref_qp(mu, S, theta, w_max, groups=(), g_max=1.0):
    """Tham chiếu độc lập (cvxpy mặc định) — trả giá trị mục tiêu ½wᵀΣw − θμᵀw (θ = inf: −μᵀw)."""
    w = cp.Variable(len(mu))
    obj = -mu @ w if np.isinf(theta) else 0.5 * cp.quad_form(w, cp.psd_wrap(S)) - theta * mu @ w
    cons = [cp.sum(w) == 1, w >= 0, w <= w_max] + [cp.sum(w[np.asarray(g)]) <= g_max for g in groups]
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.CLARABEL)
    return float(obj.value), w.value


def objective(w, mu, S, theta):
    return float(-mu @ w) if np.isinf(theta) else float(0.5 * w @ S @ w - theta * mu @ w)


def sector_groups(sectors):
    out = {}
    for i, s in enumerate(sectors):
        out.setdefault(s, []).append(i)
    return [np.array(v) for v in out.values()]


def invested_exactly(seed=0, **kw):
    """Danh mục hiện có chiếm đúng 100% NAV (không tiền mặt) để HOLD có thể khả thi."""
    ctx, mu, sig, pi = world(seed, **kw)
    nav = float((ctx.shares * ctx.prices).sum())
    return dataclasses.replace(ctx, nav=nav, cash=0.0), mu, sig, pi


def test_E01_empty_portfolio_hold_is_infeasible_rules_pick_balanced_and_orders_are_buys_only():
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, shares=np.zeros(N), cash=ctx.nav)
    cs = generate_candidates(ctx, mu, sig, pi)
    hold = cs[0]
    assert np.all(hold.weights == 0) and hold.metrics["n_names"] == 0 and hold.metrics["turnover"] == 0
    assert hold.metrics["view_sensitivity"] is None
    d, cs = run(ctx, mu, sig, pi, MockJev(fail="timeout"))
    assert not cs[0].passed_hard_rules
    assert d.source == "RULES" and d.action == "REBALANCE" and d.portfolio == "BALANCED"
    orders, _events = make_orders(d.weights, ctx)
    assert orders and all(o.side == "BUY" for o in orders)
    check_orders(orders, ctx)
    for c in cs[1:]:
        assert c.metrics["turnover"] == pytest.approx(0.5, abs=1e-9)


def test_E02_empty_portfolio_jev_hold_is_not_applied_and_state_has_no_hold():
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, shares=np.zeros(N), cash=ctx.nav)
    jev = mock(action="HOLD", ac=0.95)
    d, _cs = run(ctx, mu, sig, pi, jev)
    assert d.status == "INCONCLUSIVE" and d.source == "RULES" and d.needs_review
    assert "HOLD" not in jev.calls[0][0]["candidates"]
    assert d.weights is not None and abs(d.weights.sum() - 1) < 1e-9


def test_E03_hold_with_residual_cash_skips_r04_but_keeps_other_hard_rules():
    """HOLD = danh mục đang giữ, tổng có thể < 1 (tiền mặt lẻ) nên không kiểm R04; vẫn kiểm R02, R05, R06."""
    for frac in (0.20, 0.0005):
        ctx, mu, sig, pi = world(0, cash_frac=frac)
        cs = generate_candidates(ctx, mu, sig, pi)
        apply_hard_rules(cs, ctx)
        hold = cs[0]
        assert hold.weights.sum() == pytest.approx(1 - ctx.cash / ctx.nav, abs=1e-12)
        assert hold.passed_hard_rules is True
    drift = np.zeros(N)
    drift[0] = ctx.w_max + 0.05
    assert {e.rule_id for e in check_weights(drift, ctx, None, "HOLD", hold=True)} >= {"R05"}
    bad = dataclasses.replace(ctx, bad_quality={TICKERS[0]})
    cs = generate_candidates(bad, mu, sig, pi)
    apply_hard_rules(cs, bad)
    assert cs[0].passed_hard_rules is False
    assert {e.rule_id for e in check_weights(cs[0].weights, bad, None, "HOLD", hold=True)} == {"R02"}


def test_E04_hold_blocked_by_drift_rules_must_rebalance():
    """HOLD bị chặn (mã xấu đang giữ) → hệ luật không được chọn HOLD, phải tái cân bằng; phương án mới không
    chứa mã xấu."""
    ctx, mu, sig, pi = world(0, cash_frac=0.0005)
    ctx = dataclasses.replace(ctx, bad_quality={TICKERS[0]})
    d, cs = run(ctx, mu, sig, pi, MockJev(fail="x"))
    assert not cs[0].passed_hard_rules and d.action == "REBALANCE" and d.portfolio != "HOLD"
    assert d.weights[0] == pytest.approx(0.0, abs=1e-9)


def test_E05_fully_invested_hold_is_feasible_and_jev_hold_yields_no_orders():
    ctx, mu, sig, pi = invested_exactly(0)
    jev = mock(action="HOLD", ac=0.95)
    d, cs = run(ctx, mu, sig, pi, jev)
    assert cs[0].passed_hard_rules and "HOLD" in jev.calls[0][0]["candidates"]
    assert d.status == "PASS" and d.action == "HOLD" and d.portfolio == "HOLD" and d.source == "JEV"
    assert np.allclose(d.weights, ctx.shares * ctx.prices / ctx.nav)
    orders, _ = make_orders(d.weights, ctx)
    assert orders == []
    assert "HOLD" not in jev.calls[0][1]["Q_PORTFOLIO"]["criteria"]


def test_E06_fully_invested_weak_views_r13_only_warns_a96():
    ctx, mu, sig, pi = invested_exactly(0, valid_view_ratio=0.0)
    d, cs = run(ctx, mu, sig, pi, MockJev(fail="x"))
    assert "R13" in {e.rule_id for e in d.events}
    assert d.action == "REBALANCE"
    assert any("R13" in w for w in build_state(ctx, cs, soft_warnings(cs, ctx))["rule_warnings"])


def test_E07_fully_invested_r10_and_rules_follow_net_utility():
    """R10 cảnh báo khi U_k thấp hơn HOLD; hệ luật tái cân bằng khi U(BALANCED) − chi phí ≥ U(HOLD), ngược lại HOLD."""
    from app.dss.decision.rule_decision import _utility
    ctx, mu, sig, pi = invested_exactly(0)
    cs = generate_candidates(ctx, mu, sig, pi)
    assert cs[3].metrics["turnover"] > 0.30
    apply_hard_rules(cs, ctx)
    by = {c.name: c for c in cs}
    k = load_settings()["portfolio"]["cost_amortization_k"]
    lower = _utility(by["BALANCED"], ctx.risk_lambda, k) < _utility(by["HOLD"], ctx.risk_lambda, k)
    assert any(e.rule_id == "R10" and e.candidate == "BALANCED" for e in soft_warnings(cs, ctx)) is lower
    worth = _utility(by["BALANCED"], ctx.risk_lambda) >= _utility(by["HOLD"], ctx.risk_lambda)
    d, _ = run(ctx, mu, sig, pi, MockJev(fail="x"))
    assert (d.action, d.portfolio) == (("REBALANCE", "BALANCED") if worth else ("HOLD", "HOLD"))


def test_E10_reduced_universe_after_dropping_excluded_names_still_feasible():
    """Mã bị R02/R03 loại khỏi vũ trụ tối ưu (người gọi cắt ctx còn 20 mã) -> vẫn ra phương án khả thi."""
    ctx, mu, sig, pi = world(0)
    k = 20
    ctx = dataclasses.replace(ctx, tickers=TICKERS[:k], sectors={t: ctx.sectors[t] for t in TICKERS[:k]},
                              prices=ctx.prices[:k], shares=ctx.shares[:k], unsettled=ctx.unsettled[:k])
    cs = generate_candidates(ctx, mu[:k], sig[:k, :k], pi[:k])
    apply_hard_rules(cs, ctx)
    for c in cs[1:]:
        assert len(c.weights) == k
        assert_feasible(c.weights, ctx)
        assert c.passed_hard_rules


def test_E11_too_few_names_for_wmax_raises_clear_error():
    ctx, mu, sig, pi = world(0, w_max=0.0333)
    with pytest.raises(ValueError):
        generate_candidates(ctx, mu, sig, pi)
    k = 4
    with pytest.raises(ValueError):
        fast_long_only(mu[:k], sig[:k, :k], 3.0, 0.2)
    with pytest.raises(ValueError):
        cla(mu[:k], sig[:k, :k], 0.2)


def test_E12_wmax_times_n_equals_one_all_equal_weights_and_pipeline_works():
    ctx, mu, sig, pi = world(0, w_max=1 / N)
    d, cs = run(ctx, mu, sig, pi, mock(pick="GROWTH"))
    for c in cs[1:]:
        assert np.allclose(c.weights, 1 / N, atol=1e-9) and c.passed_hard_rules, c.name
    assert d.status == "PASS" and np.allclose(d.weights, 1 / N, atol=1e-9)
    orders, _ = make_orders(d.weights, ctx)
    check_orders(orders, ctx)


def test_E13_wmax_times_n_equals_one_small_universe_fast_path_and_cla():
    for k in (3, 5, 10):
        rng = np.random.default_rng(k)
        A = rng.normal(size=(k, k))
        S, mu = A @ A.T / k + 0.5 * np.eye(k), rng.normal(0.01, 0.02, k)
        for th in (0.0, 0.5, 5.0, np.inf):
            w, _ = fast_long_only(mu, S, th, 1 / k)
            assert np.allclose(w, 1 / k, atol=1e-9)
        _, W = cla(mu, S, 1 / k)
        assert np.allclose(W, 1 / k, atol=1e-9)


@pytest.mark.parametrize("g_max", [0.25, 0.20])
def test_E14_tight_sector_cap_feasible_and_optimal_vs_independent_cvxpy(g_max):
    ctx, mu, sig, pi = world(1, g_max=g_max, bank_tilt=0.03)
    ctx = dataclasses.replace(ctx, g_max=g_max)
    groups = sector_groups(SECTOR_LIST)
    thetas = [load_settings()["candidates"][n]["theta"] for n in NON_HOLD]
    cs = generate_candidates(ctx, mu, sig, pi)
    apply_hard_rules(cs, ctx)
    for c, th in zip(cs[1:], thetas):
        assert_feasible(c.weights, ctx)
        assert c.passed_hard_rules
        best, _ = ref_qp(mu, sig, th, ctx.w_max, groups, g_max)
        assert objective(c.weights, mu, sig, th) <= best + 1e-7, c.name


def test_E15_sector_cap_exactly_at_feasibility_edge():
    """3 ngành × 10 mã, g_max = 1/3: chỉ khả thi khi mỗi ngành đúng 1/3."""
    sectors = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, sectors=dict(zip(TICKERS, sectors)), g_max=1 / 3)
    cs = generate_candidates(ctx, mu, sig, pi)
    apply_hard_rules(cs, ctx)
    for c in cs[1:]:
        assert abs(c.weights.sum() - 1) < 1e-6
        assert max(sector_sums(c.weights, ctx).values()) <= 1 / 3 + 1e-6
        assert c.passed_hard_rules, c.name


def test_E16_infeasible_sector_cap_raises_instead_of_returning_garbage():
    sectors = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, sectors=dict(zip(TICKERS, sectors)), g_max=0.30)
    with pytest.raises((RuntimeError, ValueError)):
        generate_candidates(ctx, mu, sig, pi)


def test_E20_near_singular_sigma_candidates_finite_feasible_and_near_optimal():
    rng = np.random.default_rng(7)
    F = rng.normal(size=(N, 2))
    S = F @ F.T * 0.002 + 1e-10 * np.eye(N)
    ctx, mu, _, pi = world(0)
    cs = generate_candidates(ctx, mu, S, pi)
    apply_hard_rules(cs, ctx)
    thetas = [load_settings()["candidates"][n]["theta"] for n in NON_HOLD]
    groups = sector_groups(SECTOR_LIST)
    for c, th in zip(cs[1:], thetas):
        assert_feasible(c.weights, ctx, tol=1e-6)
        assert c.passed_hard_rules
        best, _ = ref_qp(mu, S, th, ctx.w_max, groups, ctx.g_max)
        assert objective(c.weights, mu, S, th) <= best + 1e-6, c.name


def test_E21_exactly_singular_sigma_never_returns_nan_or_infeasible_silently():
    rng = np.random.default_rng(8)
    F = rng.normal(size=(N, 2))
    S = F @ F.T * 0.002
    ctx, mu, _, pi = world(0)
    try:
        cs = generate_candidates(ctx, mu, S, pi)
    except Exception:  # noqa: BLE001
        return
    for c in cs[1:]:
        assert_feasible(c.weights, ctx, tol=1e-6)


def test_E22_equal_mu_fast_path_equals_min_var_for_every_theta():
    _ctx, _, sig, _ = world(0)
    mu = np.full(N, 0.01)
    base, _ = fast_long_only(mu, sig, 0.0, 0.2)
    for th in (0.5, 1 / 6, 1 / 3, 2 / 3):
        w, _ = fast_long_only(mu, sig, th, 0.2)
        assert abs(w.sum() - 1) < 1e-9 and w.min() >= -1e-12 and w.max() <= 0.2 + 1e-12
        assert np.abs(w - base).sum() < 1e-6


def test_E23_equal_mu_cla_terminates_with_feasible_corners():
    _, _, sig, _ = world(0)
    th, W = cla(np.full(N, 0.01), sig, 0.2)
    assert np.all(np.isfinite(W)) and np.all(np.abs(W.sum(axis=1) - 1) < 1e-8)
    assert W.min() >= -1e-9 and W.max() <= 0.2 + 1e-9
    assert th[0] == np.inf and th[-1] == 0.0 and np.all(np.diff(th[1:]) <= 1e-12)


def test_E24_tied_top_mu_max_ret_still_feasible_and_optimal_value():
    _, _, sig, _ = world(0)
    mu = np.linspace(0.0, 0.01, N)
    mu[-6:] = 0.02
    w, _ = fast_long_only(mu, sig, np.inf, 0.2)
    assert abs(w.sum() - 1) < 1e-12 and w.max() <= 0.2 + 1e-12 and w.min() >= 0
    assert mu @ w == pytest.approx(0.02, abs=1e-12)
    _th, W = cla(mu, sig, 0.2)
    assert np.all(np.isfinite(W)) and np.all(np.abs(W.sum(axis=1) - 1) < 1e-8)
    assert (W[0] @ mu) == pytest.approx(0.02, abs=1e-9)


def test_E25_equal_mu_full_pipeline_candidates_feasible_and_conservative_equals_min_var():
    ctx, _, sig, pi = world(0)
    cs = generate_candidates(ctx, np.full(N, 0.01), sig, pi)
    apply_hard_rules(cs, ctx)
    for c in cs[1:]:
        assert_feasible(c.weights, ctx)
        assert c.passed_hard_rules
    mv, cons = cs[1].weights, cs[2].weights
    assert np.abs(mv - cons).sum() < 1e-5


def test_E30_theta_zero_is_min_var_independent_of_mu_and_matches_cvxpy():
    ctx, mu, sig, pi = world(0, g_max=1.0)
    a = generate_candidates(ctx, mu, sig, pi)[1]
    b = generate_candidates(ctx, mu * 7 - 0.3, sig, pi)[1]
    assert np.abs(a.weights - b.weights).sum() < 1e-8
    best, _ = ref_qp(mu, sig, 0.0, ctx.w_max)
    assert objective(a.weights, mu, sig, 0.0) <= best + 1e-9
    assert a.metrics["view_sensitivity"] == pytest.approx(0.0, abs=1e-8)


def test_E31_theta_inf_is_greedy_independent_of_sigma():
    ctx, mu, sig, pi = world(0, g_max=1.0)
    a = generate_candidates(ctx, mu, sig, pi)[5].weights
    b = generate_candidates(ctx, mu, sig * 3 + np.eye(N) * 0.01, pi)[5].weights
    order = np.argsort(-mu)
    expect = np.zeros(N)
    expect[order[:5]] = 0.2
    assert np.allclose(a, expect, atol=1e-9) and np.allclose(b, expect, atol=1e-9)


def test_E32_candidates_batch_mixed_thetas_in_input_order_equal_individual_solves():
    _, mu, sig, _ = world(0)
    thetas = [np.inf, 2.0, 0.0, 1 / 3, 7.0, 0.0]
    W = candidates_batch(mu, sig, thetas, 0.2)
    assert W.shape == (N, len(thetas))
    for k, th in enumerate(thetas):
        w, _ = fast_long_only(mu, sig, th, 0.2)
        assert np.abs(W[:, k] - w).sum() < 1e-8, th


def test_E33_settings_override_thetas_zero_and_inf_reproduce_extremes():
    ctx, mu, sig, pi = world(0, g_max=1.0)
    s = copy.deepcopy(load_settings())
    s["candidates"]["CONSERVATIVE"]["theta"] = 0.0
    s["candidates"]["BALANCED"]["theta"] = float("inf")
    cs = {c.name: c for c in generate_candidates(ctx, mu, sig, pi, settings=s)}
    assert np.abs(cs["CONSERVATIVE"].weights - cs["MIN_VAR"].weights).sum() < 1e-8
    assert np.abs(cs["BALANCED"].weights - cs["MAX_RET"].weights).sum() < 1e-8


def test_E40_all_omega_inf_returns_prior_and_scaled_sigma_for_identity_and_general_P():
    _ctx, _mu, sig, pi = world(0)
    q = np.random.default_rng(1).normal(size=N)
    m, s = bl_closed_form(pi, sig, TAU, q, np.full(N, np.inf))
    assert np.array_equal(m, pi) and np.allclose(s, (1 + TAU) * sig, atol=1e-15)
    P = np.random.default_rng(2).normal(size=(4, N))
    m2, s2 = bl_closed_form(pi, sig, TAU, q[:4], np.full(4, np.inf), P=P)
    assert np.array_equal(m2, pi) and np.allclose(s2, (1 + TAU) * sig, atol=1e-15)


def test_E41_inf_omega_rows_are_equivalent_to_dropping_those_views():
    _, _, sig, pi = world(0)
    rng = np.random.default_rng(3)
    q, om = rng.normal(0.01, 0.02, N), rng.uniform(1e-4, 1e-3, N)
    om_inf = om.copy()
    drop = rng.random(N) < 0.5
    om_inf[drop] = np.inf
    keep = ~drop
    m1, s1 = bl_closed_form(pi, sig, TAU, q, om_inf)
    m2, s2 = bl_closed_form(pi, sig, TAU, q[keep], om[keep], P=np.eye(N)[keep])
    assert np.abs(m1 - m2).max() < 1e-10 and np.abs(s1 - s2).max() < 1e-10


def test_E42_no_valid_views_pipeline_has_zero_view_sensitivity_and_flags_r13():
    ctx, _, sig, pi = world(0, valid_view_ratio=0.0)
    ctx = dataclasses.replace(ctx, shares=np.zeros(N), cash=ctx.nav)
    mu, sbl = bl_closed_form(pi, sig, TAU, np.zeros(N), np.full(N, np.inf))
    d, cs = run(ctx, mu, sbl, pi, MockJev(fail="x"))
    for c in cs[1:]:
        assert c.metrics["view_sensitivity"] == pytest.approx(0.0, abs=1e-9), c.name
    assert "R13" in {e.rule_id for e in d.events}
    assert d.weights is not None and abs(d.weights.sum() - 1) < 1e-9


def test_E43_bl_empty_view_set_k_zero():
    _, _, sig, pi = world(0)
    m, s = bl_closed_form(pi, sig, TAU, np.zeros(0), np.zeros(0), P=np.zeros((0, N)))
    assert np.array_equal(m, pi) and np.allclose(s, (1 + TAU) * sig)


def test_E44_bank_tilt_sector_weight_reports_match_rules_sector_sum():
    ctx, mu, sig, pi = world(0, bank_tilt=0.04)
    for c in generate_candidates(ctx, mu, sig, pi):
        ss = sector_sums(c.weights, ctx)
        for s, v in c.metrics["sector_weights"].items():
            assert v == pytest.approx(ss[s], abs=1e-12)
    assert BANK_IDX and isinstance(ctx, Context)
