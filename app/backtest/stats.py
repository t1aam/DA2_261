"""Kiểm định thống kê cho backtest, chỉ NumPy/SciPy.

(1) Ledoit–Wolf (2008) khác biệt Sharpe: HAC (Parzen, Andrews, prewhitening VAR(1)) và bootstrap khối vòng studentized;
(2) PSR / Deflated Sharpe (Bailey & López de Prado); (3) stationary bootstrap + độ dài khối Politis–White (theo thuật toán của
`arch`, viết lại); CI Sharpe percentile. TOPSIS: dùng `app.backtest.experiments.topsis` (không viết lại).

Quy ước: r là lợi suất vượt trội THEO KỲ; mọi Sharpe ở đây là theo kỳ (chưa năm hoá). Mọi hàm ngẫu nhiên nhận `seed`.
Moment của LW chia cho T (không T−1), gradient/Ψ cũng chia T; bootstrap chia se* theo độ dài mẫu l·b.
"""
import numpy as np
from scipy.stats import kurtosis, norm, skew

_CHUNK = 250


def _moments(r1, r2):
    mu = np.array([r1.mean(), r2.mean()])
    ga = np.array([(r1 ** 2).mean(), (r2 ** 2).mean()])
    return mu, ga


def _delta_grad(mu, ga):
    """Δ = SR1 − SR2 và gradient theo (μ1, μ2, γ1, γ2)."""
    v = ga - mu ** 2
    delta = mu[0] / np.sqrt(v[0]) - mu[1] / np.sqrt(v[1])
    s = v ** 1.5
    g = np.array([ga[0] / s[0], -ga[1] / s[1], -mu[0] / (2 * s[0]), mu[1] / (2 * s[1])])
    return delta, g


def _vmat(r1, r2):
    mu, ga = _moments(r1, r2)
    return np.column_stack([r1 - mu[0], r2 - mu[1], r1 ** 2 - ga[0], r2 ** 2 - ga[1]])


def _parzen(x):
    x = abs(x)
    return 1 - 6 * x ** 2 + 6 * x ** 3 if x <= 0.5 else 2 * (1 - x) ** 3 if x <= 1 else 0.0


def _andrews_bandwidth(V):
    """S* = 2,6614 (α̂ T)^{1/5}; AR(1) OLS có hằng số từng cột (Andrews 1991, công thức 6.4)."""
    T, n = V.shape
    num = den = 0.0
    for a in range(n):
        y, x = V[1:, a], V[:-1, a]
        xc = x - x.mean()
        sxx = xc @ xc
        rho = float(xc @ (y - y.mean()) / sxx) if sxx > 0 else 0.0
        rho = min(max(rho, -0.97), 0.97)
        res = y - y.mean() - rho * xc
        s2 = float(res @ res) / len(y)
        num += 4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4
    alpha = num / den if den > 0 else 0.0
    return 2.6614 * (alpha * T) ** 0.2


def _psi_parzen(V):
    """Ψ̂ HAC kernel Parzen, băng thông Andrews, hiệu chỉnh T/(T−4)."""
    T = V.shape[0]
    s = _andrews_bandwidth(V)
    psi = V.T @ V / T
    j = 1
    while j < s and j < T:
        gam = V[j:].T @ V[:-j] / T
        psi = psi + _parzen(j / s) * (gam + gam.T)
        j += 1
    return T / (T - 4) * psi


def _psi_prewhitened(V):
    """VAR(1) không hằng số, cắt giá trị kỳ dị về ±0,97, Ψ̂ của phần dư rồi tô màu lại (Andrews–Monahan 1992)."""
    X, Y = V[:-1], V[1:]
    A = np.linalg.lstsq(X, Y, rcond=None)[0].T
    U, d, Wt = np.linalg.svd(A)
    A = U @ np.diag(np.clip(d, -0.97, 0.97)) @ Wt
    D = np.linalg.inv(np.eye(V.shape[1]) - A)
    return D @ _psi_parzen(Y - X @ A.T) @ D.T


def _prep(r1, r2):
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    if r1.shape != r2.shape or r1.ndim != 1:
        raise ValueError("r1, r2 phải là hai mảng 1 chiều cùng độ dài (ghép theo ngày)")
    if len(r1) < 20:
        raise ValueError("cần ít nhất 20 quan sát")
    return r1, r2


def sharpe_diff_hac(r1, r2, prewhiten=True):
    """LW bản HAC: dict(delta, se, z, p, sr1, sr2). Hai chuỗi giống hệt (g'Ψg = 0) → p = 1, ghi chú trong 'note'."""
    r1, r2 = _prep(r1, r2)
    T = len(r1)
    mu, ga = _moments(r1, r2)
    delta, g = _delta_grad(mu, ga)
    V = _vmat(r1, r2)
    psi = _psi_prewhitened(V) if prewhiten else _psi_parzen(V)
    q = float(g @ psi @ g)
    out = {"delta": float(delta), "sr1": float(mu[0] / np.sqrt(ga[0] - mu[0] ** 2)), "sr2": float(mu[1] / np.sqrt(ga[1] - mu[1] ** 2))}
    if q <= 1e-18 * max(1.0, abs(delta)) or abs(delta) < 1e-14:
        return {**out, "se": 0.0 if q <= 1e-18 else float(np.sqrt(q / T)), "z": 0.0, "p": 1.0,
                "note": "chênh lệch bằng 0 (hai chuỗi trùng nhau): p = 1"}
    se = float(np.sqrt(q / T))
    z = float(delta / se)
    return {**out, "se": se, "z": z, "p": float(2 * norm.cdf(-abs(z))), "note": ""}


def _cbb_indices(rng, T, b, n):
    """(n, l·b) chỉ số của circular block bootstrap: l = T//b khối, mỗi khối b chỉ số liên tiếp (mod T)."""
    l = T // b
    starts = rng.integers(0, T, size=(n, l))
    return ((starts[:, :, None] + np.arange(b)) % T).reshape(n, l * b)


def sharpe_diff_boot(r1, r2, b=None, M=4999, seed=0, prewhiten=True):
    """LW bootstrap studentized (CBB). b=None → ceil(b_CB Politis–White của r1−r2) chặn [1, 10]. p = (1+#{d*≥d})/(M+1).
    Trả dict(delta, se, p, p_hac, b, M, ...)."""
    r1, r2 = _prep(r1, r2)
    T = len(r1)
    hac = sharpe_diff_hac(r1, r2, prewhiten)
    base = {**hac, "p_hac": hac["p"], "M": int(M), "seed": seed}
    if hac["note"]:
        return {**base, "b": 1, "p": 1.0}
    if b is None:
        b = int(min(max(np.ceil(optimal_block_length(r1 - r2)[1]), 1), 10))
    b = int(b)
    d = abs(hac["delta"]) / hac["se"]
    rng = np.random.default_rng(seed)
    dstar = []
    for lo in range(0, M, _CHUNK):
        idx = _cbb_indices(rng, T, b, min(_CHUNK, M - lo))
        x1, x2 = r1[idx], r2[idx]
        n, L = x1.shape
        m1, m2, g1, g2 = x1.mean(1), x2.mean(1), (x1 ** 2).mean(1), (x2 ** 2).mean(1)
        v1, v2 = g1 - m1 ** 2, g2 - m2 ** 2
        dl = m1 / np.sqrt(v1) - m2 / np.sqrt(v2)
        s1, s2 = v1 ** 1.5, v2 ** 1.5
        grad = np.stack([g1 / s1, -g2 / s2, -m1 / (2 * s1), m2 / (2 * s2)], axis=1)
        y = np.stack([x1 - m1[:, None], x2 - m2[:, None], x1 ** 2 - g1[:, None], x2 ** 2 - g2[:, None]], axis=2)
        zeta = np.sqrt(b) * y.reshape(n, L // b, b, 4).mean(2)
        psi = np.einsum("nli,nlj->nij", zeta, zeta) / (L // b)
        se = np.sqrt(np.einsum("ni,nij,nj->n", grad, psi, grad) / L)
        dstar.append(np.where(se > 0, np.abs(dl - hac["delta"]) / np.where(se > 0, se, 1), 0.0))
    dstar = np.concatenate(dstar)
    return {**base, "b": b, "p": float((1 + np.sum(dstar >= d)) / (M + 1))}


def psr_from_moments(sr, T, skewness, kurt, sr_star=0.0):
    """PSR(SR*): sr theo kỳ, kurt là kurtosis Pearson (chuẩn = 3)."""
    den = np.sqrt(1 - skewness * sr + (kurt - 1) / 4 * sr ** 2)
    return float(norm.cdf((sr - sr_star) * np.sqrt(T - 1) / den))


def _sr(r):
    return float(np.mean(r) / np.std(r, ddof=1))


def psr(r, sr_star=0.0):
    """Probabilistic Sharpe Ratio của chuỗi lợi suất `r` so với ngưỡng `sr_star`."""
    r = np.asarray(r, float)
    return psr_from_moments(_sr(r), len(r), float(skew(r)), float(kurtosis(r, fisher=False)), sr_star)


def expected_max_sr(n_trials, var_sr):
    """SR₀ = √V · [(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(Ne))]; cần N ≥ 2."""
    if n_trials < 2:
        raise ValueError("expected_max_sr cần N >= 2")
    g = np.euler_gamma
    return float(np.sqrt(var_sr) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e))))


def dsr_from_moments(sr, T, skewness, kurt, n_trials, var_sr):
    """Deflated Sharpe Ratio từ các moment, hiệu chỉnh theo số lần thử `n_trials`."""
    sr0 = expected_max_sr(n_trials, var_sr)
    return {"dsr": psr_from_moments(sr, T, skewness, kurt, sr0), "sr0": sr0, "n_trials": int(n_trials)}


def dsr(r, trial_srs):
    """DSR của chuỗi r so với N Sharpe theo kỳ của mọi cấu hình đã thử (V = phương sai ddof=1 giữa chúng). N<2 → PSR(0)."""
    r = np.asarray(r, float)
    srs = np.asarray(trial_srs, float)
    if len(srs) < 2:
        return {"dsr": psr(r), "sr0": 0.0, "n_trials": len(srs)}
    return dsr_from_moments(_sr(r), len(r), float(skew(r)), float(kurtosis(r, fisher=False)), len(srs), float(np.var(srs, ddof=1)))


def optimal_block_length(x):
    """(b_SB, b_CB) Politis–White (2004) + Patton–Politis–White (2009), theo `arch`; chặn [1, b_max]. Cần n ≥ 11."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 11:
        raise ValueError("optimal_block_length cần n >= 11")
    e = x - x.mean()
    b_max = np.ceil(min(3 * np.sqrt(n), n / 3))
    kn = max(5, int(np.log10(n)))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    c = 2 * np.sqrt(np.log10(n) / n)
    acv, ac, opt_m = np.zeros(m_max + 1), np.zeros(m_max + 1), None
    for i in range(m_max + 1):
        cross = e[i:] @ e[:n - i]
        acv[i] = cross / n
        den = np.sqrt((e[i + 1:] @ e[i + 1:]) * (e[:n - i - 1] @ e[:n - i - 1]))
        ac[i] = abs(cross) / den if den > 0 else 0.0
        if i >= kn and opt_m is None and np.all(ac[i - kn:i] < c):
            opt_m = i - kn
    m = min(2 * max(opt_m, 1), m_max) if opt_m is not None else m_max
    G, lr = 0.0, acv[0]
    for k in range(1, m + 1):
        lam = 1.0 if k / m <= 0.5 else 2 * (1 - k / m)
        G += 2 * lam * k * acv[k]
        lr += 2 * lam * acv[k]
    out = []
    for dd in (2 * lr ** 2, 4 / 3 * lr ** 2):
        b = (2 * G ** 2 / dd) ** (1 / 3) * n ** (1 / 3) if dd > 0 else 1.0
        out.append(float(min(max(b, 1.0), b_max)))
    return tuple(out)


def stationary_bootstrap_indices(T, b, rng, n=1):
    """(n, T) chỉ số stationary bootstrap, độ dài khối trung bình b (p = 1/b): u < p → khối mới, ngược lại i+1 mod T."""
    p = 1.0 / b
    restart = rng.random((n, T)) < p
    restart[:, 0] = True
    new = rng.integers(0, T, size=(n, T))
    pos = np.arange(T)
    last = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    start = np.take_along_axis(new, last, axis=1)
    return (start + (pos - last)) % T


def sharpe_ci_bootstrap(r, b=None, B=5000, alpha=0.05, seed=0):
    """CI percentile của Sharpe theo kỳ (stationary bootstrap). b=None → max(b_SB(r), b_SB(r²)). Trả (lo, hi, b)."""
    r = np.asarray(r, float)
    T = len(r)
    if b is None:
        b = max(optimal_block_length(r)[0], optimal_block_length(r ** 2)[0])
    rng = np.random.default_rng(seed)
    srs = []
    for lo in range(0, B, _CHUNK):
        x = r[stationary_bootstrap_indices(T, b, rng, min(_CHUNK, B - lo))]
        srs.append(x.mean(1) / x.std(1, ddof=1))
    srs = np.concatenate(srs)
    return float(np.quantile(srs, alpha / 2)), float(np.quantile(srs, 1 - alpha / 2)), float(b)
