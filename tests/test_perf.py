"""Tối ưu hiệu năng phải giữ nguyên đầu ra so với cài đặt tham chiếu cũ (QP < 1e-9: nhiễu solver nội điểm; còn lại < 1e-10)."""
import numpy as np
import pytest

from app.dss.optimization import candidates as C
from app.dss.optimization import qp
from tests.test_fast_path import make_problem
from tests.test_p2core_integration import world


def solve_qp_reference(mu, Sigma, theta, w_max, groups=(), g_max=1.0):
    """Bản gốc trước khi cache bài toán DPP: dựng lại bài toán cvxpy ở mỗi lần gọi."""
    import cvxpy as cp
    mu, Sigma = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    w = cp.Variable(len(mu))
    if np.isinf(theta):
        obj = -(mu / np.abs(mu).max()) @ w
    else:
        s = Sigma.diagonal().mean()
        L = np.linalg.cholesky(Sigma / s)
        obj = 0.5 * cp.sum_squares(L.T @ w) - (theta / s) * (mu @ w)
    cons = [cp.sum(w) == 1, w >= 0, w <= w_max] + [cp.sum(w[np.asarray(g)]) <= g_max for g in groups]
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL, **qp.CLARABEL_OPTS)
    return np.clip(w.value, 0.0, w_max)


@pytest.mark.filterwarnings("ignore:Solution may be inaccurate")
def test_cached_qp_matches_reference_across_calls():
    """Gọi lặp với Σ, μ, θ, w_max, g_max, ngành khác nhau (kể cả θ = inf): cache không làm lẫn bài toán."""
    rng = np.random.default_rng(5)
    for n, k in ((12, 3), (20, 4), (12, 3), (20, 0)):
        groups = [np.arange(i, n, k) for i in range(k)]
        for _ in range(3):
            mu, S, wm = make_problem(rng, n)
            wm, gm = max(wm, 0.15), 0.6
            for t in (0.05, 0.4, 2.0, np.inf):
                a = qp.solve_qp(mu, S, t, wm, groups, gm)
                b = solve_qp_reference(mu, S, t, wm, groups, gm)
                assert np.abs(a - b).max() < 1e-9


@pytest.mark.filterwarnings("ignore:Solution may be inaccurate")
def test_candidates_unchanged_by_qp_cache(monkeypatch):
    """generate_candidates (nhánh QP vì trần ngành) cho cùng tỷ trọng và chỉ số như solve_qp tham chiếu."""
    ctx, mu, sig, pi = world()
    new = C.generate_candidates(ctx, mu, sig, pi)
    monkeypatch.setattr(C, "solve_qp", solve_qp_reference)
    old = C.generate_candidates(ctx, mu, sig, pi)
    assert [c.name for c in new] == [c.name for c in old]
    for a, b in zip(new, old, strict=True):
        assert np.abs(a.weights - b.weights).max() < 1e-10
        assert abs(a.metrics["exp_ret_h"] - b.metrics["exp_ret_h"]) < 1e-10
        assert abs(a.metrics["vol_h"] - b.metrics["vol_h"]) < 1e-10


def test_inaccurate_cached_solve_falls_back_to_fresh_problem(monkeypatch):
    """Khi bài cache trả trạng thái khác 'optimal' (vd. optimal_inaccurate ở bài suy biến), solve_qp phải
    giải lại bằng bài dựng mới (_solve_fresh) và trả đúng nghiệm tham chiếu."""
    mu, S, _ = make_problem(np.random.default_rng(7), 12)
    groups = [np.arange(0, 4), np.arange(4, 12)]
    prob = qp._problem(len(mu), groups, False)[0]
    calls = {"fresh": 0}
    real_fresh = qp._solve_fresh

    def spy(*a, **k):
        calls["fresh"] += 1
        return real_fresh(*a, **k)

    monkeypatch.setattr(qp, "_solve_fresh", spy)
    orig = type(prob).status
    monkeypatch.setattr(type(prob), "status", property(lambda self: "optimal_inaccurate" if self is prob else orig.fget(self)))
    w = qp.solve_qp(mu, S, 2.0, 0.3, groups, 0.6)
    assert calls["fresh"] == 1
    assert np.abs(w - solve_qp_reference(mu, S, 2.0, 0.3, groups, 0.6)).sum() < 1e-9


def test_problem_cache_is_per_thread():
    """Mỗi luồng (Streamlit) có bài cvxpy riêng → không ghi đè tham số của nhau."""
    import threading
    out = {}

    def grab(name):
        out[name] = qp._problem(5, (), False)[0]

    t = threading.Thread(target=grab, args=("other",))
    t.start()
    t.join()
    grab("main")
    assert out["main"] is not out["other"]
    assert qp._problem(5, (), False)[0] is out["main"]
