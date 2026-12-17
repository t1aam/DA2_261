"""QP (1') bằng cvxpy: cận 0 ≤ w ≤ w_max, 1ᵀw = 1 và trần ngành. Dùng khi nghiệm nhanh vi phạm trần ngành.

Dùng CLARABEL với dung sai chặt thay vì OSQP (OSQP chỉ chính xác cỡ 1e-5); không warm start.
Mục tiêu được chia cho trung bình đường chéo Σ để dung sai không phụ thuộc đơn vị.
"""
import threading
import warnings

import cvxpy as cp
import numpy as np

CLARABEL_OPTS = {"tol_gap_abs": 1e-13, "tol_gap_rel": 1e-13, "tol_feas": 1e-13, "max_iter": 200}


_LOCAL = threading.local()


def _problem(n, groups, inf):
    """Bài toán DPP dựng một lần cho mỗi (n, ngành, θ=inf): các lần giải sau chỉ đổi giá trị tham số, bỏ chi phí dựng cvxpy.

    Số khoá thực tế nhỏ (một vài cấu trúc ngành của VN30) nên không giới hạn kích thước cache."""
    cache = _LOCAL.__dict__.setdefault("problems", {})
    key = (n, inf, tuple(np.asarray(g, dtype=int).tobytes() for g in groups))
    if key not in cache:
        w, mu_p, L_p = cp.Variable(n), cp.Parameter(n), cp.Parameter((n, n))
        wm_p, gm_p = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
        obj = -mu_p @ w if inf else 0.5 * cp.sum_squares(L_p.T @ w) - mu_p @ w
        cons = [cp.sum(w) == 1, w >= 0, w <= wm_p] + [cp.sum(w[np.asarray(g)]) <= gm_p for g in groups]
        cache[key] = (cp.Problem(cp.Minimize(obj), cons), w, mu_p, L_p, wm_p, gm_p)
    return cache[key]


def solve_qp(mu, Sigma, theta, w_max, groups=(), g_max=1.0):
    """min ½wᵀΣw − θμᵀw (θ = inf: max μᵀw). groups: list các mảng chỉ số của từng ngành, mỗi ngành Σw ≤ g_max."""
    mu, Sigma = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    n = len(mu)
    inf = bool(np.isinf(theta))
    prob, w, mu_p, L_p, wm_p, gm_p = _problem(n, groups, inf)
    wm_p.value, gm_p.value = w_max, g_max
    if inf:
        mu_p.value = mu / np.abs(mu).max()
    else:
        s = Sigma.diagonal().mean()
        L_p.value, mu_p.value = np.linalg.cholesky(Sigma / s), (theta / s) * mu
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        prob.solve(solver=cp.CLARABEL, warm_start=False, **CLARABEL_OPTS)
    if prob.status == "optimal":
        return np.clip(w.value, 0.0, w_max)
    return _solve_fresh(mu, Sigma, theta, w_max, groups, g_max)


def _solve_fresh(mu, Sigma, theta, w_max, groups, g_max):
    """Bản gốc (dựng bài cvxpy mới mỗi lần): chậm hơn nhưng chính xác ở bài suy biến."""
    w = cp.Variable(len(mu))
    if np.isinf(theta):
        obj = -(mu / np.abs(mu).max()) @ w
    else:
        s = Sigma.diagonal().mean()
        L = np.linalg.cholesky(Sigma / s)
        obj = 0.5 * cp.sum_squares(L.T @ w) - (theta / s) * (mu @ w)
    cons = [cp.sum(w) == 1, w >= 0, w <= w_max] + [cp.sum(w[np.asarray(g)]) <= g_max for g in groups]
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL, **CLARABEL_OPTS)
    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"QP không giải được: {prob.status}")
    return np.clip(w.value, 0.0, w_max)


def _solve_cvx(obj_fn, w, lo, hi, groups, g_max):
    cons = [cp.sum(w) == 1, w >= lo, w <= hi] + [cp.sum(w[np.asarray(g)]) <= g_max for g in groups]
    prob = cp.Problem(cp.Minimize(obj_fn), cons)
    prob.solve(solver=cp.CLARABEL, **CLARABEL_OPTS)
    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"QP không giải được: {prob.status}")
    return np.clip(w.value, lo, hi)


def _problem_bounds(n, groups, inf):
    """Như `_problem` với cận vectơ là tham số: what-if có cận người dùng không phải dựng lại bài cvxpy mỗi lần."""
    cache = _LOCAL.__dict__.setdefault("problems_bounds", {})
    key = (n, inf, tuple(np.asarray(g, dtype=int).tobytes() for g in groups))
    if key not in cache:
        w, mu_p, L_p = cp.Variable(n), cp.Parameter(n), cp.Parameter((n, n))
        lo_p, hi_p, gm_p = cp.Parameter(n), cp.Parameter(n), cp.Parameter(nonneg=True)
        obj = -mu_p @ w if inf else 0.5 * cp.sum_squares(L_p.T @ w) - mu_p @ w
        cons = [cp.sum(w) == 1, w >= lo_p, w <= hi_p] + [cp.sum(w[np.asarray(g)]) <= gm_p for g in groups]
        cache[key] = (cp.Problem(cp.Minimize(obj), cons), w, mu_p, L_p, lo_p, hi_p, gm_p)
    return cache[key]


def solve_qp_bounds(mu, Sigma, theta, lo, hi, groups=(), g_max=1.0):
    """Như `solve_qp` nhưng cận vectơ lo ≤ w ≤ hi: bài DPP cache theo luồng, không tối ưu thì giải lại bằng bài dựng mới."""
    mu, Sigma = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    inf = bool(np.isinf(theta))
    prob, w, mu_p, L_p, lo_p, hi_p, gm_p = _problem_bounds(len(mu), groups, inf)
    lo_p.value, hi_p.value, gm_p.value = lo, hi, g_max
    if inf:
        mu_p.value = mu / np.abs(mu).max()
    else:
        s = Sigma.diagonal().mean()
        L_p.value, mu_p.value = np.linalg.cholesky(Sigma / s), (theta / s) * mu
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        prob.solve(solver=cp.CLARABEL, warm_start=False, **CLARABEL_OPTS)
    if prob.status == "optimal":
        return np.clip(w.value, lo, hi)
    return _solve_fresh_bounds(mu, Sigma, theta, lo, hi, groups, g_max)


def _solve_fresh_bounds(mu, Sigma, theta, lo, hi, groups, g_max):
    """Bản dựng bài cvxpy mới mỗi lần (như `_solve_fresh`), cận vectơ."""
    w = cp.Variable(len(mu))
    if np.isinf(theta):
        obj = -(mu / np.abs(mu).max()) @ w
    else:
        s = Sigma.diagonal().mean()
        obj = 0.5 * cp.sum_squares(np.linalg.cholesky(Sigma / s).T @ w) - (theta / s) * (mu @ w)
    return _solve_cvx(obj, w, lo, hi, groups, g_max)


def project_weights(w_user, lo, hi, groups=(), g_max=1.0):
    """Chiếu Euclid argmin ‖w − w_user‖² s.t. 1ᵀw = 1, lo ≤ w ≤ hi, Σ_ngành w ≤ g_max. Tập rỗng → RuntimeError."""
    w_user = np.asarray(w_user, dtype=float)
    w = cp.Variable(len(w_user))
    s = max(1.0, float(np.abs(w_user).max()))
    return _solve_cvx(cp.sum_squares((w - w_user) / s), w, np.asarray(lo, dtype=float), np.asarray(hi, dtype=float), groups, g_max)
