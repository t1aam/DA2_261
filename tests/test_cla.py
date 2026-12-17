import numpy as np

from app.dss.optimization.cla import cla, weights_at
from app.dss.optimization.fast_path import fast_long_only
from app.dss.optimization.qp import solve_qp
from tests.test_fast_path import make_problem


def test_cla_matches_cvxpy_20_problems():
    rng = np.random.default_rng(11)
    worst = 0.0
    for k in range(20):
        mu, S, wm = make_problem(rng, (5, 10, 20, 30)[k % 4])
        thetas, W = cla(mu, S, wm)
        for t in (0.0, 0.05, 0.2, 1.0, 5.0, 50.0):
            worst = max(worst, np.abs(weights_at(thetas, W, t) - solve_qp(mu, S, t, wm)).sum())
    print(f"CLA vs cvxpy max {worst:.2e}")
    assert worst < 1e-6


def test_corner_portfolios_ordered_and_optimal():
    rng = np.random.default_rng(12)
    for k in range(20):
        mu, S, wm = make_problem(rng, (5, 10, 20, 30)[k % 4])
        thetas, W = cla(mu, S, wm)
        assert thetas[0] == np.inf and thetas[-1] == 0.0
        assert (np.diff(thetas[1:]) < 0).all()
        assert np.allclose(W.sum(axis=1), 1) and (W >= -1e-12).all() and (W <= wm + 1e-12).all()
        ret, var = W @ mu, np.einsum("ki,ij,kj->k", W, S, W)
        assert (np.diff(ret) <= 1e-12).all() and (np.diff(var) <= 1e-12).all()
        for t, w in zip(thetas[1:], W[1:]):
            assert np.abs(w - fast_long_only(mu, S, t, wm)[0]).sum() < 1e-9
