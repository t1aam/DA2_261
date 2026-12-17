"""Critical Line Algorithm cho bài toán chỉ có cận: min ½wᵀΣw − θμᵀw, 1ᵀw = 1, 0 ≤ w ≤ w_max (θ = 1/λ).

Cấu trúc theo Bailey & López de Prado (2013), "An open-source implementation of the critical-line algorithm for
portfolio optimization", Algorithms 6(1): xuất phát từ danh mục lợi suất cực đại (θ = ∞, tham lam), giảm θ dần;
tại mỗi điểm góc một mã đổi trạng thái (tự do ↔ chạm cận), đến MIN_VAR (θ = 0). Cài đặt độc lập với fast_path:
mỗi đoạn giải hệ KKT viền (Σ_FF, 1; 1ᵀ, 0) bằng np.linalg.solve; giữa hai góc w(θ) tuyến tính theo θ.
"""
import numpy as np


def _segment(mu, S, free, upper, w_max):
    """w(θ) = alpha + θ·beta, γ(θ) = g0 + θ·gm trên tập (free, upper)."""
    n = len(mu)
    f, u = np.flatnonzero(free), np.flatnonzero(upper)
    m = len(f)
    K = np.zeros((m + 1, m + 1))
    K[:m, :m] = S[np.ix_(f, f)]
    K[:m, m] = K[m, :m] = 1.0
    rhs0, rhsm = np.zeros(m + 1), np.zeros(m + 1)
    rhs0[:m] = -w_max * S[np.ix_(f, u)].sum(axis=1)
    rhs0[m] = 1.0 - w_max * len(u)
    rhsm[:m] = mu[f]
    s0, sm = np.linalg.solve(K, np.column_stack([rhs0, rhsm])).T
    alpha, beta = np.zeros(n), np.zeros(n)
    alpha[u] = w_max
    alpha[f], beta[f] = s0[:m], sm[:m]
    return alpha, beta, s0[m], sm[m]


def _events(alpha, beta, ga, gb, free, upper, low, w_max):
    """Danh sách sự kiện (θ, mã, loại) làm phá ràng buộc khi θ giảm."""
    ev = []
    for i in np.flatnonzero(free):
        if beta[i] > 1e-14:
            ev.append((-alpha[i] / beta[i], i, "to_low"))
        elif beta[i] < -1e-14:
            ev.append(((w_max - alpha[i]) / beta[i], i, "to_up"))
    for i in np.flatnonzero(low):
        if gb[i] > 1e-14:
            ev.append((-ga[i] / gb[i], i, "enter"))
    for i in np.flatnonzero(upper):
        if gb[i] < -1e-14:
            ev.append((-ga[i] / gb[i], i, "enter"))
    return ev


def cla(mu, Sigma, w_max):
    """Trả (thetas, W): thetas giảm dần, thetas[0] = inf (MAX_RET), thetas[-1] = 0 (MIN_VAR); W (K×N) là các danh mục góc."""
    mu, S = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    n = len(mu)
    if n * w_max < 1.0 - 1e-12:
        raise ValueError("w_max quá nhỏ: n·w_max < 1")
    order = np.argsort(-mu)
    m = int(np.floor(1.0 / w_max + 1e-12))
    marginal = order[min(m, n - 1)] if 1.0 - m * w_max > 1e-12 else order[m - 1]
    upper = np.zeros(n, bool)
    upper[order[:m]] = True
    upper[marginal] = False
    free = np.zeros(n, bool)
    free[marginal] = True
    thetas, W = [np.inf], []
    theta, last = np.inf, -1
    for _ in range(10 * n + 10):
        alpha, beta, g0, gm = _segment(mu, S, free, upper, w_max)
        ga, gb = S @ alpha + g0, S @ beta - mu + gm
        low = ~free & ~upper
        ev = _events(alpha, beta, ga, gb, free, upper, low, w_max)
        ev = [e for e in ev if e[1] != last or e[0] < theta - 1e-9 * (1.0 + abs(theta))]
        t_next, i, kind = max(ev, key=lambda e: e[0]) if ev else (-np.inf, -1, "")
        t_next = min(t_next, theta)
        if t_next <= 0.0:
            thetas.append(0.0)
            W.append(alpha)
            break
        thetas.append(t_next)
        W.append(alpha + t_next * beta)
        theta, last = t_next, i
        if kind == "to_low":
            free[i] = False
        elif kind == "to_up":
            free[i], upper[i] = False, True
        else:
            free[i], upper[i] = True, False
    else:
        raise RuntimeError("CLA không hội tụ")
    return np.array(thetas), np.vstack([W[0], W])


def weights_at(thetas, W, theta):
    """Nội suy tuyến tính theo θ giữa hai danh mục góc kề (đúng vì w(θ) tuyến tính trong mỗi đoạn)."""
    if theta >= thetas[1]:
        return W[1].copy()
    k = int(np.searchsorted(-thetas, -theta, side="right")) - 1
    k = min(max(k, 1), len(thetas) - 2)
    t = (theta - thetas[k + 1]) / (thetas[k] - thetas[k + 1])
    return W[k + 1] + t * (W[k] - W[k + 1])
