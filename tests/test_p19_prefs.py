"""Nhận định người dùng, cận từng mã, phương án USER. Không có sở thích → kết quả trùng bit với đường cũ."""
import dataclasses
from datetime import date

import numpy as np
import pytest

from app.config import load_rules, load_settings
from app.dss.optimization import candidates as C
from app.dss.optimization.candidates import NAMES, generate_candidates
from app.dss.optimization.fast_path import (
    bl_closed_form,
    candidates_batch,
    candidates_batch_bounds,
    frontier_segment_bounds,
)
from app.dss.optimization.qp import project_weights, solve_qp, solve_qp_bounds
from app.dss.rules.engine import check_weights, make_cfg
from app.dss.types import Candidate, Context, ViewSet, validate_bounds
from app.dss.user_portfolio import evaluate_user_portfolio
from app.models import strategies as S

SET = load_settings()
CFG = make_cfg(SET, load_rules())


def make_problem(rng, n):
    B = rng.normal(size=(n, 2 * n)) * 0.02
    Sg = B @ B.T / (2 * n) * 20 + np.diag(rng.uniform(1e-4, 1e-3, n))
    return rng.normal(0.01, 0.03, n), Sg


def make_ctx(n=12, g_max=1.0, w_max=0.3, seed=0, **kw):
    rng = np.random.default_rng(seed)
    tk = [f"T{i:02d}" for i in range(n)]
    prices = rng.uniform(10_000, 100_000, n)
    shares = np.zeros(n)
    shares[:5] = 100.0 * rng.integers(1, 5, 5)
    base = {"as_of": date(2026, 1, 5), "tickers": tk, "sectors": {t: f"S{i % 4}" for i, t in enumerate(tk)}, "profile": "Cân bằng",
            "risk_lambda": 3.0, "w_max": w_max, "g_max": g_max, "nav": float(shares @ prices), "prices": prices, "shares": shares,
            "cash": 0.0, "unsettled": np.zeros(n), "bad_quality": set(), "non_members": set(), "stale_sessions": 0,
            "valid_view_ratio": 1.0, "drawdown": 0.0}
    base.update(kw)
    return Context(**base), rng


def kkt_ok(w, mu, Sg, theta, lo, hi, tol=1e-7):
    """KKT: tồn tại γ để g = Σw − θμ + γ ≥ 0 tại sàn, ≤ 0 tại trần, = 0 ở giữa."""
    g = Sg @ w - theta * mu
    mid = (w > lo + 1e-9) & (w < hi - 1e-9)
    gam = -g[mid].mean()
    g = g + gam
    var = hi - lo > 1e-12
    return (np.abs(g[mid]).max() < tol and (g[(w <= lo + 1e-9) & var] > -tol).all() and (g[(w >= hi - 1e-9) & var] < tol).all()
            and abs(w.sum() - 1) < 1e-10)


@pytest.mark.parametrize("seed", range(25))
def test_bounds_solver_matches_cvxpy_and_kkt(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.choice([6, 12, 20]))
    mu, Sg = make_problem(rng, n)
    wm = max(0.4, 2.0 / n)
    lo = np.where(rng.random(n) < 0.3, rng.uniform(0, 0.4 / n, n), 0.0)
    hi = np.where(rng.random(n) < 0.3, rng.uniform(lo, wm), wm)
    hi[rng.integers(n)], lo[hi == 0] = 0.0, 0.0
    hi = np.maximum(hi, lo)
    lo[np.flatnonzero(hi == 0)] = 0.0
    thetas = np.array([0.0, 0.05, 0.3, 1.0, 5.0, np.inf])
    W = candidates_batch_bounds(mu, Sg, thetas, lo, hi)
    for k, t in enumerate(thetas):
        ref = solve_qp_bounds(mu, Sg, t, lo, hi)
        assert np.abs(W[:, k] - ref).max() < 1e-7, (seed, t)
        assert (W[:, k] >= lo - 1e-12).all() and (W[:, k] <= hi + 1e-12).all() and abs(W[:, k].sum() - 1) < 1e-10
        if np.isfinite(t) and t > 0:
            assert kkt_ok(W[:, k], mu, Sg, t, lo, hi)


def test_bounds_segment_interval_property():
    rng = np.random.default_rng(7)
    mu, Sg = make_problem(rng, 10)
    lo = np.zeros(10)
    lo[2] = 0.05
    hi = np.full(10, 0.3)
    hi[5] = 0.0
    seg = frontier_segment_bounds(mu, Sg, 0.5, lo, hi)
    assert seg.theta_lo <= 0.5 <= seg.theta_hi
    for t in np.linspace(max(seg.theta_lo, 0.0), min(seg.theta_hi, 3.0), 5):
        assert np.abs(seg.weights(t) - solve_qp_bounds(mu, Sg, t, lo, hi)).max() < 1e-6


def test_bounds_equal_to_scalar_when_trivial():
    rng = np.random.default_rng(1)
    mu, Sg = make_problem(rng, 15)
    th = [0.0, 0.2, 1.0, np.inf]
    Wb = candidates_batch_bounds(mu, Sg, th, np.zeros(15), np.full(15, 0.25))
    assert np.abs(Wb - candidates_batch(mu, Sg, th, 0.25)).max() < 1e-9


def test_fixed_bounds_and_infeasible():
    rng = np.random.default_rng(2)
    mu, Sg = make_problem(rng, 5)
    lo, hi = np.array([0.2, 0, 0, 0, 0.0]), np.array([0.2, 0.4, 0.4, 0.4, 0.4])
    assert np.allclose(candidates_batch_bounds(mu, Sg, [0.5], lo, hi)[0, 0], 0.2)
    with pytest.raises(ValueError):
        frontier_segment_bounds(mu, Sg, 0.5, np.full(5, 0.3), np.full(5, 0.5))
    with pytest.raises(ValueError):
        frontier_segment_bounds(mu, Sg, 0.5, np.zeros(5), np.full(5, 0.1))


def test_validate_bounds_messages():
    ctx, _ = make_ctx()
    n = len(ctx.tickers)
    z, h = np.zeros(n), np.full(n, ctx.w_max)
    with pytest.raises(ValueError, match="âm"):
        validate_bounds(ctx, -0.1 * np.ones(n), h)
    with pytest.raises(ValueError, match="sàn lớn hơn trần"):
        validate_bounds(ctx, np.r_[0.2, z[1:]], np.r_[0.1, h[1:]])
    with pytest.raises(ValueError, match="w_max"):
        validate_bounds(ctx, z, h + 0.1)
    with pytest.raises(ValueError, match="tổng sàn"):
        validate_bounds(ctx, np.full(n, 0.09), h)
    with pytest.raises(ValueError, match="sức chứa"):
        validate_bounds(ctx, z, np.full(n, 0.05))
    ctx2, _ = make_ctx(g_max=0.4)
    lo = np.zeros(n)
    lo[[0, 4, 8]] = 0.2
    with pytest.raises(ValueError, match="ngành"):
        validate_bounds(ctx2, lo, np.full(n, ctx2.w_max))
    lo_d, hi_d = validate_bounds(ctx)
    assert (lo_d == 0).all() and (hi_d == ctx.w_max).all()


def _inputs(ctx, rng):
    n = len(ctx.tickers)
    mu, Sg = make_problem(rng, n)
    pi = rng.normal(0.01, 0.01, n)
    return mu, Sg, pi, rng.normal(0.01, 0.05, (250, n))


def test_no_bounds_bit_identical_to_old_path():
    ctx, rng = make_ctx(g_max=0.5)
    mu, Sg, pi, hist = _inputs(ctx, rng)
    cands = generate_candidates(ctx, mu, Sg, pi, hist, SET)
    thetas = np.array([SET["candidates"][nm]["theta"] for nm in NAMES])
    by = {}
    for i, t in enumerate(ctx.tickers):
        by.setdefault(ctx.sectors[t], []).append(i)
    groups = [np.array(g) for g in by.values()]
    ref = C._solve_columns(mu, Sg, thetas, ctx, groups)
    for k, nm in enumerate(NAMES):
        assert np.array_equal(cands[k + 1].weights, ref[:, k])
    ctx_none = dataclasses.replace(ctx, w_lo=None, w_hi=None)
    again = generate_candidates(ctx_none, mu, Sg, pi, hist, SET)
    assert all(np.array_equal(a.weights, b.weights) for a, b in zip(cands, again))


def test_generate_candidates_with_bounds():
    ctx, rng = make_ctx(g_max=0.5)
    mu, Sg, pi, hist = _inputs(ctx, rng)
    lo, hi = np.zeros(12), np.full(12, 0.3)
    lo[3], hi[1], hi[7], lo[9] = 0.04, 0.0, 0.1, 0.06
    cx = dataclasses.replace(ctx, w_lo=lo, w_hi=hi)
    cands = generate_candidates(cx, mu, Sg, pi, hist, SET)
    assert [c.name for c in cands] == ["HOLD", *NAMES]
    for c in cands[1:]:
        assert (c.weights >= lo - 1e-9).all() and (c.weights <= hi + 1e-9).all() and abs(c.weights.sum() - 1) < 1e-9
        assert max(c.metrics["sector_weights"].values()) <= 0.5 + 1e-8
        assert not [e for e in check_weights(c.weights, cx, CFG, c.name) if e.rule_id in ("R04", "R05", "R06")]
    with pytest.raises(ValueError):
        generate_candidates(dataclasses.replace(ctx, w_hi=np.full(12, 0.05)), mu, Sg, pi, hist, SET)


def test_bounds_with_excluded_ticker_falls_back_to_hold_only_when_infeasible():
    ctx, rng = make_ctx()
    mu, Sg, pi, hist = _inputs(ctx, rng)
    lo = np.zeros(12)
    lo[0] = 0.1
    cx = dataclasses.replace(ctx, w_lo=lo, bad_quality={"T00"})
    assert [c.name for c in generate_candidates(cx, mu, Sg, pi, hist, SET)] == ["HOLD"]


def test_r05_user_floor_and_ceiling_including_hold():
    ctx, _ = make_ctx()
    n = 12
    lo, hi = np.zeros(n), np.full(n, 0.3)
    hi[0], lo[1] = 0.05, 0.05
    cx = dataclasses.replace(ctx, w_lo=lo, w_hi=hi)
    w = np.full(n, 1 / n)
    msgs = [e.message for e in check_weights(w, cx, CFG, "X") if e.rule_id == "R05"]
    assert any("trần người dùng" in m and "T00" in m for m in msgs) and not any("sàn" in m for m in msgs)
    w2 = w.copy()
    w2[1] = 0.0
    assert any("sàn người dùng" in e.message for e in check_weights(w2, cx, CFG, "X"))
    hold = np.zeros(n)
    hold[0], hold[2] = 0.5 * 0.3, 0.2
    ev = [e for e in check_weights(hold, cx, CFG, "HOLD", hold=True) if e.rule_id == "R05"]
    assert len(ev) == 2
    assert [e for e in check_weights(w, ctx, CFG, "X") if e.rule_id == "R05"] == []


def _view_inputs(n=6, seed=3, bad=None):
    rng = np.random.default_rng(seed)
    mu_h, Sg = make_problem(rng, n)
    ok = np.ones(n, bool)
    if bad is not None:
        ok[bad] = False
    inp = S.Inputs([f"T{i}" for i in range(n)], ok, Sg, mu_h, rng.normal(0.01, 0.01, n), np.full(n, 1 / n), 3.0, "equal", None)
    vs = ViewSet("B4", date(2026, 1, 5), list(inp.tickers), rng.normal(0.01, 0.03, n), np.full(n, 2e-3), np.ones(n), np.ones(n, bool))
    return inp, vs


def _old_manual(inp, view, tau, tickers, overrides):
    """Bản gốc của manual_posterior chép nguyên để so bit."""
    n = len(tickers)
    q, om = S.align_view(view, tickers, inp.ok)
    kept = np.isfinite(om)
    over = np.zeros(n, dtype=bool)
    for t, v in overrides.items():
        i = tickers.index(t)
        q[i], om[i], kept[i], over[i] = v, tau * inp.Sigma[i, i], bool(inp.ok[i]), True
        if not inp.ok[i]:
            om[i] = np.inf
    vs = ViewSet("MANUAL", date(2026, 1, 5), list(tickers), q, om, np.zeros(n), kept, relative=False)
    return S.bl_posterior(inp, vs, tau, over)


def test_user_view_c_half_identical_to_old_manual():
    inp, vs = _view_inputs(bad=4)
    ov = {"T1": 0.05, "T4": 0.2, "T5": -0.03}
    mu0, S0 = _old_manual(inp, vs, 0.05, inp.tickers, ov)
    mu1, S1 = S.posterior_with_user_views(inp, vs, 0.05, inp.tickers, date(2026, 1, 5), [(t, q, 0.5) for t, q in ov.items()])
    assert np.array_equal(mu0, mu1) and np.array_equal(S0, S1)


def test_user_view_confidence_monotone_and_clipped():
    inp, vs = _view_inputs()
    base_mu, _ = S.bl_posterior(inp, vs, 0.05)
    q = 0.2

    def mu_i(c):
        return S.posterior_with_user_views(inp, vs, 0.05, inp.tickers, date(2026, 1, 5), [("T2", q, c)])[0][2]
    hi, lo = mu_i(0.99), mu_i(0.01)
    assert abs(hi - q) < abs(mu_i(0.5) - q) < abs(lo - q)
    assert abs(lo - base_mu[2]) < abs(hi - base_mu[2])
    for c in (5.0, -1.0, 0.0, 1.0):
        with pytest.raises(ValueError):
            mu_i(c)
    assert mu_i(0.999) == mu_i(0.99) and mu_i(0.001) == mu_i(0.01)
    others = S.posterior_with_user_views(inp, vs, 0.05, inp.tickers, date(2026, 1, 5), [("T2", q, 0.5)])[0]
    assert others.shape == base_mu.shape


def test_user_view_one_asset_closed_form():
    inp = S.Inputs(["A"], np.ones(1, bool), np.array([[0.04]]), np.zeros(1), np.array([0.01]), np.ones(1), 3.0, "equal", None)
    tau, q, c = 0.05, 0.12, 0.7
    mu, Sg = S.posterior_with_user_views(inp, None, tau, ["A"], date(2026, 1, 5), [("A", q, c)])
    omega = tau * 0.04 * (1 - c) / c
    assert omega == S.user_view_omega(0.04, tau, c)
    pull = tau * 0.04 / (tau * 0.04 + omega)
    assert pull == pytest.approx(c, abs=1e-12)
    assert mu[0] == pytest.approx(0.01 + pull * (q - 0.01), abs=1e-14)
    assert Sg[0, 0] == pytest.approx(0.04 + tau * 0.04 - pull * tau * 0.04, abs=1e-14)


def test_user_view_invalid_inputs():
    inp, vs = _view_inputs()
    f = lambda v: S.posterior_with_user_views(inp, vs, 0.05, inp.tickers, date(2026, 1, 5), v)
    for bad in ([("ZZZ", 0.1, 0.5)], [("T1", float("nan"), 0.5)], [("T1", "x", 0.5)], [("T1", 0.1, None)],
                [("T1", 0.1, float("nan"))], [("T1", 0.1, True)]):
        with pytest.raises(ValueError):
            f(bad)


def test_manual_posterior_wrapper_unchanged():
    from app.ui.data import manual_posterior
    inp, vs = _view_inputs()
    b = type("B", (), {})()
    b.ctx, b.inp, b.view, b.tau = type("C", (), {"tickers": inp.tickers, "as_of": date(2026, 1, 5)})(), inp, vs, 0.05
    mu0, S0 = _old_manual(inp, vs, 0.05, inp.tickers, {"T3": 0.07})
    mu1, S1 = manual_posterior(b, {"T3": 0.07})
    assert np.array_equal(mu0, mu1) and np.array_equal(S0, S1)
    with pytest.raises(ValueError):
        manual_posterior(b, {"ZZ": 0.1})


def _user_setup(**kw):
    ctx, rng = make_ctx(g_max=0.5, **kw)
    mu, Sg, pi, hist = _inputs(ctx, rng)
    return ctx, mu, Sg, pi, hist


def test_user_feasible_no_projection_and_utility_consistent():
    ctx, mu, Sg, pi, hist = _user_setup()
    cands = generate_candidates(ctx, mu, Sg, pi, hist, SET)
    sysc = cands[3]
    w = {t: 1 / 12 for t in ctx.tickers}
    r = evaluate_user_portfolio(ctx, mu, Sg, pi, hist, SET, CFG, w, system=sysc)
    assert r.candidate.name == "USER" and not r.hard and r.projected is None
    k = SET["portfolio"]["cost_amortization_k"]
    m = r.candidate.metrics
    assert r.u_user == pytest.approx(m["exp_ret_h"] - m["est_cost"] / k - ctx.risk_lambda / 2 * m["vol_h"] ** 2, abs=1e-15)
    sm = sysc.metrics
    assert r.u_system == pytest.approx(sm["exp_ret_h"] - sm["est_cost"] / k - ctx.risk_lambda / 2 * sm["vol_h"] ** 2, abs=1e-15)
    assert r.candidate.passed_hard_rules is True


def test_user_violating_is_projected_to_closest_feasible():
    ctx, mu, Sg, pi, hist = _user_setup()
    lo, hi = np.zeros(12), np.full(12, 0.3)
    hi[2], lo[3] = 0.0, 0.05
    cx = dataclasses.replace(ctx, w_lo=lo, w_hi=hi)
    w = {"T00": 0.5, "T01": 0.3, "T02": 0.2}
    r = evaluate_user_portfolio(cx, mu, Sg, pi, hist, SET, CFG, w)
    assert r.hard and r.projected is not None and r.u_system is None
    assert not [e for e in check_weights(r.projected, cx, CFG, "P")]
    assert r.projected_candidate.passed_hard_rules is True
    groups = [np.array([i for i in range(12) if i % 4 == s]) for s in range(4)]
    ref = project_weights(r.candidate.weights, lo, hi, groups, 0.5)
    assert np.abs(r.projected - ref).max() < 1e-7
    for _ in range(50):
        p = np.random.default_rng(_).dirichlet(np.ones(12) * 0.5)
        if (p >= lo).all() and (p <= hi).all() and all(p[g].sum() <= 0.5 for g in groups):
            assert np.sum((p - r.candidate.weights) ** 2) >= np.sum((r.projected - r.candidate.weights) ** 2) - 1e-9


def test_user_sum_not_one_reported_and_projected():
    ctx, mu, Sg, pi, hist = _user_setup()
    r = evaluate_user_portfolio(ctx, mu, Sg, pi, hist, SET, CFG, {"T00": 0.1, "T01": 0.1})
    assert any(e.rule_id == "R04" for e in r.hard) and any("≠ 1" in m for m in r.messages)
    assert abs(r.projected.sum() - 1) < 1e-8


def test_user_invalid_inputs_and_excluded_projection():
    ctx, mu, Sg, pi, hist = _user_setup()
    for bad in ({"ZZ": 1.0}, {"T00": float("nan")}, {"T00": -0.1}, {"T00": "a"}):
        with pytest.raises(ValueError):
            evaluate_user_portfolio(ctx, mu, Sg, pi, hist, SET, CFG, bad)
    cx = dataclasses.replace(ctx, bad_quality={"T00"})
    r = evaluate_user_portfolio(cx, mu, Sg, pi, hist, SET, CFG, {"T00": 0.3, "T01": 0.3, "T02": 0.2, "T03": 0.2})
    assert any(e.rule_id == "R02" for e in r.hard) and r.projected[0] == pytest.approx(0, abs=1e-9)


def test_solve_qp_unchanged_signature():
    rng = np.random.default_rng(5)
    mu, Sg = make_problem(rng, 8)
    assert np.abs(solve_qp(mu, Sg, 0.5, 0.3) - solve_qp_bounds(mu, Sg, 0.5, np.zeros(8), np.full(8, 0.3))).max() < 1e-7
    assert Candidate("X", np.zeros(1), {}).passed_hard_rules is None
    assert np.array_equal(bl_closed_form(np.zeros(2), np.eye(2), 0.1, np.zeros(2), np.full(2, np.inf))[0], np.zeros(2))
