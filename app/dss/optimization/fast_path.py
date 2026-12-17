"""Đường suy luận nhanh: BL dạng đóng + long-only active set + sinh phương án theo lô.

Mọi đại lượng cùng kỳ hạn H phiên. Bài toán long-only với θ = 1/λ:
    min ½ wᵀΣw − θ μᵀw   s.t. 1ᵀw = 1, 0 ≤ w ≤ w_max
KKT: (Σw)_i − θμ_i + γ = 0 trên tập tự do F; trên tập 0 cần g_i = (Σw)_i − θμ_i + γ ≥ 0, trên tập trần g_i ≤ 0.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

_TOL_P = 1e-12


def bl_closed_form(pi, Sigma, tau, q, omega, P=None):
    """Black–Litterman dạng Woodbury (một hệ tuyến tính): trả (μ_BL, Σ_BL).

    P = None nghĩa là P = I (q, omega độ dài N); ngược lại P có K hàng, q, omega độ dài K.
    omega là đường chéo của Ω; omega_i = +inf bỏ view i. Không còn view nào → (π, (1+τ)Σ).
    """
    pi, Sigma, q, omega = (np.asarray(x, dtype=float) for x in (pi, Sigma, q, omega))
    A = tau * Sigma
    keep = np.isfinite(omega)
    if not keep.any():
        return pi.copy(), Sigma + A
    if P is None:
        P = np.eye(len(pi))
    P = np.asarray(P, dtype=float)[keep]
    q, omega = q[keep], omega[keep]
    PA = P @ A
    M = PA @ P.T
    M[np.diag_indices_from(M)] += omega
    gain = cho_solve(cho_factor(M), PA).T
    return pi + gain @ (q - P @ pi), Sigma + A - gain @ PA


@dataclass
class Segment:
    """Đoạn biên hiệu quả: w(θ) = alpha + θ·beta đúng với mọi θ ∈ [theta_lo, theta_hi] (độ dài N, kể cả mã cố định)."""
    free: np.ndarray
    upper: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    theta_lo: float
    theta_hi: float

    def weights(self, theta):
        """Trọng số tại θ: α + θβ (θ = ∞ thì chỉ α)."""
        return self.alpha if np.isinf(theta) else self.alpha + theta * self.beta


def _kernel(mu, S, free, upper, w_max):
    """Giải KKT trên (F, U): trả alpha, beta (N), γ0, γμ với γ(θ) = γ0 + θγμ."""
    n = len(mu)
    alpha, beta = np.zeros(n), np.zeros(n)
    alpha[upper] = w_max
    f = np.flatnonzero(free)
    rhs = np.empty((len(f), 3))
    rhs[:, 0] = 1.0
    rhs[:, 1] = mu[f]
    rhs[:, 2] = -w_max * S[np.ix_(f, np.flatnonzero(upper))].sum(axis=1)
    a, bm, b0 = cho_solve(cho_factor(S[np.ix_(f, f)]), rhs).T
    s = 1.0 - w_max * upper.sum()
    g0 = (b0.sum() - s) / a.sum()
    gm = bm.sum() / a.sum()
    alpha[f] = b0 - g0 * a
    beta[f] = bm - gm * a
    return alpha, beta, g0, gm


def _interval(free, upper, alpha, beta, ga, gb, w_max):
    """Khoảng θ mà tập (F, L, U) còn tối ưu: giao các bất đẳng thức c0 + θ·c1 ≥ 0."""
    low = ~free & ~upper
    c0 = np.concatenate([alpha[free], (w_max - alpha)[free], ga[low], -ga[upper]])
    c1 = np.concatenate([beta[free], -beta[free], gb[low], -gb[upper]])
    pos, neg = c1 > 1e-14, c1 < -1e-14
    lo = (-c0[pos] / c1[pos]).max() if pos.any() else -np.inf
    hi = (-c0[neg] / c1[neg]).min() if neg.any() else np.inf
    return lo, hi


def _greedy(mu, w_max):
    n = len(mu)
    w = np.zeros(n)
    w[np.argsort(-mu)] = np.clip(1.0 - np.arange(n) * w_max, 0.0, w_max)
    return w


def frontier_segment(mu, Sigma, theta, w_max, warm=None, max_iter=200):
    """Active set nguyên thủy tại θ (warm = Segment của lần trước). θ = inf: tham lam (đoạn suy biến, beta = 0)."""
    mu, S = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    n = len(mu)
    if n * w_max < 1.0 - 1e-12:
        raise ValueError("w_max quá nhỏ: n·w_max < 1")
    if np.isinf(theta):
        w = _greedy(mu, w_max)
        upper = w >= w_max - 1e-15
        return Segment((w > 0) & ~upper, upper, w, np.zeros(n), np.inf, np.inf)
    free, upper = (warm.free.copy(), warm.upper.copy()) if warm is not None else (np.ones(n, bool), np.zeros(n, bool))
    tol_d = 1e-12 * (S.diagonal().mean() + theta * np.abs(mu).max())
    for _ in range(max_iter):
        if not free.any():
            w = np.where(upper, w_max, 0.0)
            score = theta * mu - S @ w
            cand = np.flatnonzero(upper) if w.sum() > 1 else np.flatnonzero(~upper)
            i = cand[np.argmin(score[cand])] if w.sum() > 1 else cand[np.argmax(score[cand])]
            free[i], upper[i] = True, False
        alpha, beta, g0, gm = _kernel(mu, S, free, upper, w_max)
        w = alpha + theta * beta
        lo, hi = free & (w < -_TOL_P), free & (w > w_max + _TOL_P)
        if lo.any() or hi.any():
            free, upper = free & ~lo & ~hi, upper | hi
            continue
        g = S @ w - theta * mu + g0 + theta * gm
        viol = np.where(upper, g, np.where(free, 0.0, -g))
        i = int(np.argmax(viol))
        if viol[i] <= tol_d:
            ga, gb = S @ alpha + g0, S @ beta - mu + gm
            lo_t, hi_t = _interval(free, upper, alpha, beta, ga, gb, w_max)
            return Segment(free, upper, alpha, beta, lo_t, hi_t)
        free[i], upper[i] = True, False
    raise RuntimeError("active set không hội tụ")


def fast_long_only(mu, Sigma, theta, w_max, warm=None):
    """Trả (w, Segment). Segment chứa (α_F, β_F) và khoảng θ của đoạn: w(θ') = alpha + θ'·beta trong đoạn."""
    seg = frontier_segment(mu, Sigma, theta, w_max, warm)
    return seg.weights(theta), seg


def candidates_batch(mu, Sigma, thetas, w_max, warm=None):
    """W (N×K) cho các θ_k; θ cùng đoạn dùng chung (α, β) → W = α1ᵀ + βθᵀ, khác đoạn thì giải lại có warm start."""
    thetas = np.asarray(thetas, dtype=float)
    W = np.empty((len(mu), len(thetas)))
    seg = warm
    for k in np.argsort(thetas):
        t = thetas[k]
        if seg is None or not (np.isfinite(t) and seg.theta_lo - 1e-12 <= t <= seg.theta_hi + 1e-12):
            seg = frontier_segment(mu, Sigma, t, w_max, seg)
        W[:, k] = seg.weights(t)
    return W


@dataclass
class SegmentB(Segment):
    """Đoạn biên với cận vectơ; `fixed` (lo = hi) luôn nằm trong `upper` và không bao giờ được giải phóng."""
    fixed: np.ndarray = None


def _kernel_bounds(mu, S, free, upper, lo, hi):
    """Như `_kernel` nhưng mã trên trần ở hi_i, mã dưới sàn ở lo_i (còn lại là F)."""
    n = len(mu)
    low = ~free & ~upper
    alpha, beta = np.zeros(n), np.zeros(n)
    alpha[upper], alpha[low] = hi[upper], lo[low]
    f = np.flatnonzero(free)
    rhs = np.empty((len(f), 3))
    rhs[:, 0] = 1.0
    rhs[:, 1] = mu[f]
    rhs[:, 2] = -S[np.ix_(f, np.flatnonzero(upper))] @ hi[upper] - S[np.ix_(f, np.flatnonzero(low))] @ lo[low]
    a, bm, b0 = cho_solve(cho_factor(S[np.ix_(f, f)]), rhs).T
    s = 1.0 - hi[upper].sum() - lo[low].sum()
    g0 = (b0.sum() - s) / a.sum()
    gm = bm.sum() / a.sum()
    alpha[f] = b0 - g0 * a
    beta[f] = bm - gm * a
    return alpha, beta, g0, gm


def _interval_bounds(free, upper, fixed, alpha, beta, ga, gb, lo, hi):
    """Như `_interval` với (α − lo)_F ≥ 0, (hi − α)_F ≥ 0; mã cố định không ràng buộc."""
    low, up = ~free & ~upper, upper & ~fixed
    c0 = np.concatenate([(alpha - lo)[free], (hi - alpha)[free], ga[low], -ga[up]])
    c1 = np.concatenate([beta[free], -beta[free], gb[low], -gb[up]])
    pos, neg = c1 > 1e-14, c1 < -1e-14
    t_lo = (-c0[pos] / c1[pos]).max() if pos.any() else -np.inf
    t_hi = (-c0[neg] / c1[neg]).min() if neg.any() else np.inf
    return t_lo, t_hi


def _greedy_bounds(mu, lo, hi):
    w, rest = lo.copy(), 1.0 - lo.sum()
    for i in np.argsort(-mu):
        add = min(hi[i] - lo[i], max(rest, 0.0))
        w[i] += add
        rest -= add
    return w


def frontier_segment_bounds(mu, Sigma, theta, lo, hi, warm=None, max_iter=200):
    """Active set tại θ cho min ½wᵀΣw − θμᵀw, 1ᵀw = 1, lo ≤ w ≤ hi (lo, hi: vectơ N). Không khả thi (Σlo > 1 hoặc Σhi < 1) → ValueError."""
    mu, S = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    n = len(mu)
    if lo.sum() > 1.0 + 1e-12 or hi.sum() < 1.0 - 1e-12:
        raise ValueError("cận không khả thi: Σ sàn > 1 hoặc Σ trần < 1")
    fixed = hi - lo <= 1e-15
    if np.isinf(theta):
        w = _greedy_bounds(mu, lo, hi)
        upper = (w >= hi - 1e-15) & (hi > lo)
        return SegmentB(((w > lo + 1e-15) & ~upper), upper | fixed, w, np.zeros(n), np.inf, np.inf, fixed)
    if fixed.all():
        return SegmentB(np.zeros(n, bool), fixed.copy(), hi.copy(), np.zeros(n), -np.inf, np.inf, fixed)
    free, upper = (warm.free.copy(), warm.upper.copy()) if warm is not None else (~fixed, fixed.copy())
    tol_d = 1e-12 * (S.diagonal().mean() + theta * np.abs(mu).max())
    for _ in range(max_iter):
        if not free.any():
            w = np.where(upper, hi, lo)
            score = theta * mu - S @ w
            over = w.sum() > 1
            cand = np.flatnonzero(upper & ~fixed) if over else np.flatnonzero(~upper)
            if not len(cand):
                raise RuntimeError("active set không hội tụ")
            i = cand[np.argmin(score[cand])] if over else cand[np.argmax(score[cand])]
            free[i], upper[i] = True, False
        alpha, beta, g0, gm = _kernel_bounds(mu, S, free, upper, lo, hi)
        w = alpha + theta * beta
        bl, bh = free & (w < lo - _TOL_P), free & (w > hi + _TOL_P)
        if bl.any() or bh.any():
            free, upper = free & ~bl & ~bh, upper | bh
            continue
        g = S @ w - theta * mu + g0 + theta * gm
        viol = np.where(upper, np.where(fixed, -np.inf, g), np.where(free, 0.0, -g))
        i = int(np.argmax(viol))
        if viol[i] <= tol_d:
            ga, gb = S @ alpha + g0, S @ beta - mu + gm
            t_lo, t_hi = _interval_bounds(free, upper, fixed, alpha, beta, ga, gb, lo, hi)
            return SegmentB(free, upper, alpha, beta, t_lo, t_hi, fixed)
        free[i], upper[i] = True, False
    raise RuntimeError("active set không hội tụ")


def candidates_batch_bounds(mu, Sigma, thetas, lo, hi, warm=None):
    """W (N×K) như `candidates_batch` nhưng với cận vectơ lo ≤ w ≤ hi."""
    thetas = np.asarray(thetas, dtype=float)
    W = np.empty((len(mu), len(thetas)))
    seg = warm
    for k in np.argsort(thetas):
        t = thetas[k]
        if seg is None or not (np.isfinite(t) and seg.theta_lo - 1e-12 <= t <= seg.theta_hi + 1e-12):
            seg = frontier_segment_bounds(mu, Sigma, t, lo, hi, seg)
        W[:, k] = seg.weights(t)
    return W
