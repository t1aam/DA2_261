import time
from datetime import date

import numpy as np
import pytest

from app.dss.optimization.candidates import NAMES, generate_candidates
from app.dss.optimization.fast_path import bl_closed_form, candidates_batch, fast_long_only, frontier_segment
from app.dss.optimization.qp import solve_qp
from app.dss.types import Context


def make_problem(rng, n):
    """Σ = nhân tử + đường chéo (điều kiện số ≲ 1e3), μ cỡ lợi suất kỳ hạn H, w_max ∈ [1.2/n, 0.5]."""
    B = rng.normal(size=(n, 2 * n)) * 0.02
    S = B @ B.T / (2 * n) * 20 + np.diag(rng.uniform(1e-4, 1e-3, n))
    return rng.normal(0.01, 0.03, n), S, float(rng.uniform(1.2 / n, 0.5))


def bl_reference(pi, S, tau, q, omega, P):
    """Công thức gốc (6)–(7), nghịch đảo ba lần; 1/ω = 0 cho view bị bỏ."""
    Ai = np.linalg.inv(tau * S)
    Oi = np.diag(1.0 / omega)
    inv = np.linalg.inv(Ai + P.T @ Oi @ P)
    return inv @ (Ai @ pi + P.T @ Oi @ q), S + inv


@pytest.mark.parametrize("kind", ["identity", "general", "inf_omega"])
def test_bl_matches_original_formula(kind):
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 12
        _, S, _ = make_problem(rng, n)
        pi, tau = rng.normal(0.01, 0.02, n), 0.025
        if kind == "general":
            P = rng.normal(size=(5, n))
            q, omega = rng.normal(0.01, 0.03, 5), rng.uniform(1e-4, 1e-2, 5)
        else:
            P, q, omega = np.eye(n), rng.normal(0.01, 0.03, n), rng.uniform(1e-4, 1e-2, n)
            if kind == "inf_omega":
                omega[rng.choice(n, 4, replace=False)] = np.inf
        mu, Sb = bl_closed_form(pi, S, tau, q, omega, None if kind != "general" else P)
        mu_ref, S_ref = bl_reference(pi, S, tau, q, omega, P)
        assert np.abs(mu - mu_ref).max() < 1e-10 and np.abs(Sb - S_ref).max() < 1e-10


def test_bl_no_views():
    rng = np.random.default_rng(4)
    _, S, _ = make_problem(rng, 8)
    pi = rng.normal(size=8)
    mu, Sb = bl_closed_form(pi, S, 0.025, np.zeros(8), np.full(8, np.inf))
    assert np.array_equal(mu, pi) and np.allclose(Sb, 1.025 * S, atol=1e-15)


def test_fast_long_only_matches_cvxpy_and_cla_1000():
    from app.dss.optimization.cla import cla, weights_at
    rng = np.random.default_rng(2024)
    err_cvx, err_cla = [], []
    for k in range(1000):
        n = (5, 10, 20, 30)[k % 4]
        mu, S, wm = make_problem(rng, n)
        theta = float(rng.choice([0.0, 0.1, 0.3, 1, 3, 10])) * rng.uniform(0.5, 1.5)
        w, _ = fast_long_only(mu, S, theta, wm)
        err_cvx.append(np.abs(w - solve_qp(mu, S, theta, wm)).sum())
        if k % 10 == 0:
            err_cla.append(np.abs(w - weights_at(*cla(mu, S, wm), theta)).sum())
    err_cvx = np.array(err_cvx)
    p50, p99, pmax = np.percentile(err_cvx, [50, 99, 100])
    print(f"fast vs cvxpy: p50 {p50:.2e} p99 {p99:.2e} max {pmax:.2e}; vs CLA max {max(err_cla):.2e}")
    assert err_cvx.max() < 1e-8
    assert max(err_cla) < 1e-9


def test_theta_inf_greedy_and_zero_min_var():
    rng = np.random.default_rng(5)
    for _ in range(20):
        mu, S, wm = make_problem(rng, 15)
        w, seg = fast_long_only(mu, S, np.inf, wm)
        assert np.isclose(w.sum(), 1) and w.max() <= wm + 1e-15 and not seg.beta.any()
        assert np.isclose(w @ mu, solve_qp(mu, S, np.inf, wm) @ mu, atol=1e-9)
        w0, _ = fast_long_only(mu, S, 0.0, wm)
        assert np.abs(w0 - solve_qp(mu, S, 0.0, wm)).sum() < 1e-8


def test_segment_is_linear_and_batch_consistent():
    rng = np.random.default_rng(6)
    mu, S, wm = make_problem(rng, 20)
    _, seg = fast_long_only(mu, S, 0.3, wm)
    assert seg.theta_lo <= 0.3 <= seg.theta_hi
    t2 = min(seg.theta_hi, seg.theta_lo + 1.0) if np.isfinite(seg.theta_lo) else seg.theta_hi
    mid = 0.5 * (max(seg.theta_lo, 0) + min(seg.theta_hi, 5.0))
    for t in (mid, t2):
        assert np.abs(seg.weights(t) - fast_long_only(mu, S, t, wm)[0]).sum() < 1e-10
    thetas = [3.0, 0.0, np.inf, 1 / 3, 1 / 6]
    W = candidates_batch(mu, S, thetas, wm)
    for k, t in enumerate(thetas):
        assert np.abs(W[:, k] - fast_long_only(mu, S, t, wm)[0]).sum() < 1e-10
    assert frontier_segment(mu, S, 0.1, wm, warm=seg).theta_lo <= 0.1


def make_ctx(n=30, g_max=1.0, w_max=0.2, hold=True, seed=0):
    rng = np.random.default_rng(seed)
    tickers = [f"T{i:02d}" for i in range(n)]
    prices = rng.uniform(10_000, 100_000, n)
    shares = np.zeros(n)
    if hold:
        shares[:10] = 100.0 * rng.integers(1, 5, 10)
    nav = float(shares @ prices) if hold else 1e9
    ctx = Context(
        as_of=date(2026, 1, 5), tickers=tickers, sectors={t: f"S{i % 5}" for i, t in enumerate(tickers)},
        profile="Cân bằng", risk_lambda=3.0, w_max=w_max, g_max=g_max, nav=nav, prices=prices, shares=shares,
        cash=0.0, unsettled=np.zeros(n), bad_quality=set(), non_members=set(), stale_sessions=0,
        valid_view_ratio=1.0, drawdown=0.0)
    return ctx, rng


def _check_candidates(cands, ctx, tol, g_max=None):
    assert [c.name for c in cands] == ["HOLD", *NAMES]
    for c in cands:
        w = c.weights
        assert (w >= -tol).all()
        if c.name == "HOLD":
            continue
        assert abs(w.sum() - 1) < tol and (w <= ctx.w_max + tol).all()
        if g_max is not None:
            assert max(c.metrics["sector_weights"].values()) <= g_max + tol


def test_candidates_metrics_and_constraints():
    ctx, rng = make_ctx()
    _, S, _ = make_problem(rng, 30)
    pi = rng.normal(0.01, 0.01, 30)
    mu, Sb = bl_closed_form(pi, S, 0.025, rng.normal(0.01, 0.03, 30), np.full(30, 1e-3))
    cands = generate_candidates(ctx, mu, Sb, pi, hist_returns=rng.normal(0.01, 0.05, (250, 30)))
    _check_candidates(cands, ctx, 1e-9)
    keys = {"exp_ret_h", "vol_h", "var95_param", "cvar95_param", "var95_hist", "cvar95_hist", "turnover", "est_cost",
            "n_names", "hhi", "sector_weights", "top5", "view_sensitivity"}
    for c in cands:
        assert set(c.metrics) == keys and c.metrics["var95_hist"] is not None
    by = {c.name: c for c in cands}
    assert by["HOLD"].metrics["turnover"] == 0 and by["HOLD"].metrics["view_sensitivity"] is None
    assert by["MIN_VAR"].metrics["view_sensitivity"] < 1e-9
    vols = [by[n].metrics["vol_h"] for n in NAMES]
    assert vols == sorted(vols)
    assert generate_candidates(ctx, mu, Sb, pi)[1].metrics["var95_hist"] is None


def test_candidates_sector_cap_falls_back_to_qp():
    ctx, rng = make_ctx(g_max=0.25, seed=1)
    _, S, _ = make_problem(rng, 30)
    pi = rng.normal(0.01, 0.01, 30)
    mu = pi + rng.normal(0, 0.02, 30)
    cands = generate_candidates(ctx, mu, S, pi)
    _check_candidates(cands, ctx, 1e-8, g_max=0.25)


@pytest.mark.parametrize("g_max", [1.0, 0.5])
def test_fast_path_latency_n30(g_max):
    ctx, rng = make_ctx(g_max=g_max)
    _, S, _ = make_problem(rng, 30)
    pi = rng.normal(0.01, 0.01, 30)
    q, omega = rng.normal(0.01, 0.03, 30), rng.uniform(1e-4, 1e-2, 30)
    omega[:5] = np.inf
    generate_candidates(ctx, pi, S, pi)
    ts = []
    for _ in range(200):
        t0 = time.perf_counter()
        mu, Sb = bl_closed_form(pi, S, 0.025, q, omega)
        generate_candidates(ctx, mu, Sb, pi)
        ts.append((time.perf_counter() - t0) * 1e3)
    p50, p95 = np.percentile(ts, [50, 95])
    print(f"g_max {g_max} latency ms p50 {p50:.2f} p95 {p95:.2f}")
    assert np.percentile(ts, 95) < 50
