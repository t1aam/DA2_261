"""Đầu vào BL và chiến lược baseline B0–B3, B5.

Mọi đại lượng cùng kỳ hạn H phiên: Σ_H = H·Σ_ngày, π = λ_mkt·Σ_H·w_mkt, μ lịch sử = H·trung bình ngày.
Mọi chiến lược đều long-only, ≤ w_max, ≤ g_max theo ngành, chỉ trên tập `ok` (thành viên VN30, đủ lịch sử, không cờ xấu).
Giả định:
- (Π dùng δ cố định `portfolio.delta_mkt` = 3,0; `market_lambda` chỉ để hiển thị) λ_mkt = (trung bình − r_f)/phương sai lợi suất log ngày của VN30-Index trên `LAMBDA_WINDOW` phiên cuối, kẹp vào `LAMBDA_BOUNDS`;
- w_mkt = vốn hoá × free_float (free_float ∈ (0, 1]); thiếu/không hợp lệ thì dùng vốn hoá; không có vốn hoá nào thì chia đều;
- B0 và B5 qua ràng buộc bằng chiếu Euclid lên tập khả thi (min ½‖w − w_mục tiêu‖²), không chia lại theo tỷ lệ;
- ước lượng Σ, μ trên cửa sổ `est_start` (mở rộng hoặc trượt theo config backtest); cần ≥ lookback_l quan sát đủ.
"""
import datetime as dt
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from app.dss.optimization.fast_path import bl_closed_form, candidates_batch
from app.dss.optimization.qp import solve_qp
from app.dss.types import ViewSet, is_num

logger = logging.getLogger(__name__)
ANN = 252
LAMBDA_WINDOW = 756
LAMBDA_BOUNDS = (1.0, 10.0)
_SECTOR_TOL = 1e-9
HIST_ROWS = 500
MIN_SIGMA_OBS = 252


@dataclass
class Inputs:
    """Đầu vào của một chiến lược tại thời điểm t."""
    tickers: list
    ok: np.ndarray
    Sigma: np.ndarray
    mu_hist: np.ndarray
    pi: np.ndarray
    w_mkt: np.ndarray
    lam_mkt: float
    cap_basis: str
    hist: np.ndarray | None
    delta_source: str = "fixed_delta_mkt"
    n_obs: int = 0


def shrunk_cov(X):
    """Σ co Ledoit–Wolf (sklearn) của ma trận T×n lợi suất log ngày."""
    return LedoitWolf().fit(np.asarray(X, dtype=float)).covariance_


def market_lambda(index_close, rf_annual=0.0, window=LAMBDA_WINDOW):
    """λ_mkt = (E[r] − r_f)/Var[r] của VN30-Index (log ngày; H triệt tiêu ở tỷ số), kẹp vào LAMBDA_BOUNDS."""
    r = np.log(pd.Series(index_close).dropna().astype(float)).diff().dropna().tail(window)
    if len(r) < 30 or not r.var() > 0:
        raise ValueError(f"không đủ dữ liệu VN30-Index để ước lượng λ_mkt ({len(r)} quan sát)")
    lam = (r.mean() - rf_annual / ANN) / r.var()
    return float(np.clip(lam, *LAMBDA_BOUNDS))


def market_weights(caps, tickers, ok):
    """w_mkt (N,) trên mã ok và nhãn cơ sở; `caps`: DataFrame index ticker, cột market_cap, free_float."""
    n = len(tickers)
    if caps is None or len(caps) == 0:
        raw = pd.Series(np.nan, index=tickers)
        ff = pd.Series(np.nan, index=tickers)
    else:
        raw = caps["market_cap"].reindex(tickers).astype(float)
        ff = caps["free_float"].reindex(tickers).astype(float) if "free_float" in caps else pd.Series(np.nan, index=tickers)
    valid_ff = (ff > 0) & (ff <= 1)
    eff = raw.where(~valid_ff, raw * ff)
    sel = np.asarray(ok, dtype=bool)
    have = eff.notna().to_numpy() & (eff.to_numpy() > 0) & sel
    if not have.any():
        w = sel / sel.sum() if sel.any() else np.zeros(n)
        return np.asarray(w, dtype=float), "equal"
    eff = eff.where(have, eff[have].mean()).to_numpy()
    w = np.where(sel, eff, 0.0)
    ffs = valid_ff.to_numpy()[sel]
    basis = "free_float" if ffs.all() else ("market_cap" if not ffs.any() else "mixed")
    return w / w.sum(), basis


def build_inputs(returns, index_close, caps, tickers, allowed, settings, est_start=None):
    """Đầu vào ước lượng tại một mốc từ dữ liệu ĐÃ lọc ≤ as_of (xem repository.load_*).

    tickers: thứ tự của Context; allowed: tập con được phép mua (thành viên VN30, không cờ xấu).
    """
    p = settings["portfolio"]
    H, L = p["rebalance_every_h"], p["lookback_l"]
    R = returns if est_start is None else returns[returns.index >= pd.Timestamp(est_start)]
    cols = [t for t in tickers if t in allowed and t in R.columns and len(R) >= L and R[t].tail(L).notna().all()]
    need = MIN_SIGMA_OBS
    long = [t for t in cols if R[t].notna().sum() >= MIN_SIGMA_OBS]
    if len(long) * p["w_max"] >= 1 - 1e-9 and len(R[long].dropna()) >= MIN_SIGMA_OBS:
        cols = long
    elif cols:
        need = L
        logger.warning("A94: chỉ %d/%d mã có ≥ %d lợi suất (không đủ cho w_max=%s) → Σ trên mọi mã đủ %d quan sát",
                       len(long), len(cols), MIN_SIGMA_OBS, p["w_max"], L)
    X = R[cols].dropna() if cols else pd.DataFrame()
    n = len(tickers)
    ok = np.zeros(n, dtype=bool)
    Sigma, mu = np.zeros((n, n)), np.zeros(n)
    hist = None
    if len(X) >= need:
        ix = np.array([tickers.index(t) for t in cols])
        ok[ix] = True
        Sg = shrunk_cov(X.values) * H
        Sigma[np.ix_(ix, ix)] = Sg
        mu[ix] = X.mean().values * H
        h = X.rolling(H).sum().dropna().tail(HIST_ROWS).values
        hist = np.zeros((len(h), n))
        hist[:, ix] = h
        fill = float(np.diag(Sg).mean())
    else:
        fill = 1e-4
    for i in np.flatnonzero(~ok):
        Sigma[i, i] = fill
    lam = float(p["delta_mkt"])
    w_mkt, basis = market_weights(caps, tickers, ok)
    return Inputs(list(tickers), ok, Sigma, mu, lam * Sigma @ w_mkt, w_mkt, lam, basis, hist, "fixed_delta_mkt",
                  len(X) if len(X) >= need else 0)


def tau_of(inp, settings):
    """τ của BL: `portfolio.tau_bl` là số → dùng số đó; 'auto' → τ = H/T với T = `inp.n_obs` phiên của mẫu ước lượng Σ.

    Palomar tr. 68 sau (3.17): sai số của ước lượng cân bằng có hiệp phương sai τΣ, "τ = 1/T" (T mẫu cùng tần suất với Σ). Σ ở kỳ hạn
    H phiên nên T tính theo kỳ H là T_ngày/H, tức τ = H/T_ngày. Không có mẫu (n_obs = 0, mọi mã không ok: BL không còn tác dụng
    lên tỷ trọng) → dùng T = MIN_SIGMA_OBS, cỡ mẫu nhỏ nhất được coi là ước lượng được."""
    p = settings["portfolio"]
    if p["tau_bl"] != "auto":
        return float(p["tau_bl"])
    return p["rebalance_every_h"] / (inp.n_obs if inp.n_obs > 0 else MIN_SIGMA_OBS)


def sector_groups(tickers, sectors):
    """Gom mã theo ngành."""
    by = {}
    for i, t in enumerate(tickers):
        by.setdefault(sectors.get(t, t), []).append(i)
    return [np.array(v) for v in by.values()]


def optimise(mu, Sigma, theta, w_max, g_max, groups, ok):
    """min ½wᵀΣw − θμᵀw trên tập ok (long-only, ≤ w_max, ≤ g_max/ngành); nghiệm nhanh, vi phạm trần ngành → QP.
    Trả (N,) hoặc None khi tập ok không đủ sức chứa."""
    idx = np.flatnonzero(ok)
    mu, Sigma = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    sub = [np.flatnonzero(np.isin(idx, g)) for g in groups]
    sub = [g for g in sub if len(g)]
    if len(idx) == 0 or sum(min(g_max, len(g) * w_max) for g in sub) < 1 - _SECTOR_TOL:
        return None
    m, S = mu[idx], Sigma[np.ix_(idx, idx)]
    w = candidates_batch(m, S, [theta], w_max)[:, 0]
    if any(w[g].sum() > g_max + _SECTOR_TOL for g in sub):
        w = solve_qp(m, S, theta, w_max, sub, g_max)
    out = np.zeros(len(mu))
    out[idx] = np.clip(w, 0.0, w_max)
    return out


def align_view(view, tickers, ok):
    """(q, omega) theo thứ tự `tickers`; omega = inf khi mã không ok, không có view, không giữ (S_i ≤ 0) hoặc không hữu hạn."""
    n = len(tickers)
    q, om = np.zeros(n), np.full(n, np.inf)
    pos = {t: i for i, t in enumerate(view.tickers)}
    kept = np.asarray(view.kept, dtype=bool)
    for i, t in enumerate(tickers):
        j = pos.get(t)
        if j is None or not ok[i] or not kept[j]:
            continue
        qj, oj = float(view.q[j]), float(view.omega[j])
        if np.isfinite(qj) and np.isfinite(oj) and oj > 0:
            q[i], om[i] = qj, oj
    return q, om


def relative_P(ok, absolute=None):
    """(N,N): hàng i = e_i − 1_U/|U| với U = mã ok (view tương đối); hàng của mã trong `absolute` (bool) giữ e_i."""
    ok = np.asarray(ok, dtype=bool)
    P = np.eye(len(ok)) - ok / max(int(ok.sum()), 1)
    if absolute is not None:
        a = np.asarray(absolute, dtype=bool)
        P[a] = np.eye(len(ok))[a]
    return P


def bl_posterior(inp, view, tau, absolute=None):
    """(μ_BL, Σ_BL); view tuyệt đối P = I, hoặc view tương đối (`view.relative`) P_i = e_i − 1_U/|U|, Q_i = q_i, Ω_ii = ω_i
    (`absolute`: mặt nạ các mã giữ view tuyệt đối trong bộ view tương đối). View None hoặc không còn view → (π, (1+τ)Σ)."""
    if view is None:
        q, om = np.zeros(len(inp.tickers)), np.full(len(inp.tickers), np.inf)
    else:
        q, om = align_view(view, inp.tickers, inp.ok)
    if view is not None and getattr(view, "relative", False):
        return bl_closed_form(inp.pi, inp.Sigma, tau, q, om, relative_P(inp.ok, absolute))
    return bl_closed_form(inp.pi, inp.Sigma, tau, q, om)


def user_view_omega(sigma_ii, tau, c):
    """ω_i = τ·Σ_ii·(1−c)/c, c ∈ (0; 1) (ngoài khoảng → ValueError), kẹp trong [0,01; 0,99] (c = 0,5 ⇒ ω = τΣ_ii)."""
    if not is_num(c):
        raise ValueError("mức tin c phải là số")
    if not 0 < c < 1:
        raise ValueError(f"mức tin c phải nằm trong khoảng (0; 1), nhận {c}")
    c = min(max(float(c), 0.01), 0.99)
    return tau * sigma_ii * ((1.0 - c) / c)


def posterior_with_user_views(inp, view, tau, tickers, as_of, user_views):
    """(μ_BL, Σ_BL) khi nhận định người dùng [(mã, q kỳ H, c)] thay nhận định mô hình của cùng mã; mã khác giữ view mô hình.

    q người dùng là view tuyệt đối (P = e_i) dù view nền là tương đối. Mã không `ok` thì bỏ qua (ω = ∞).
    """
    user_views = list(user_views)
    unknown = [t for t, _, _ in user_views if t not in tickers]
    if unknown:
        raise ValueError(f"mã ngoài tập tài sản: {unknown}")
    bad = [t for t, q, _ in user_views if not is_num(q)]
    if bad:
        raise ValueError(f"q của {bad} phải là số")
    names = [t for t, _, _ in user_views]
    dup = sorted({t for t in names if names.count(t) > 1})
    if dup:
        raise ValueError(f"nhận định trùng mã: {dup}; mỗi mã chỉ một dòng")
    n = len(tickers)
    q, om, kept = np.zeros(n), np.full(n, np.inf), np.zeros(n, dtype=bool)
    over = np.zeros(n, dtype=bool)
    if view is not None:
        q, om = align_view(view, tickers, inp.ok)
        kept = np.isfinite(om)
    for t, v, c in user_views:
        i = tickers.index(t)
        q[i], om[i], kept[i], over[i] = v, user_view_omega(inp.Sigma[i, i], tau, c), bool(inp.ok[i]), True
        if not inp.ok[i]:
            om[i] = np.inf
    vs = ViewSet("MANUAL", as_of, list(tickers), q, om, np.zeros(n), kept, relative=bool(getattr(view, "relative", False)))
    return bl_posterior(inp, vs, tau, over)


def target_weights(name, inp, settings, sectors, view=None, profile="Cân bằng"):
    """Tỷ trọng mục tiêu (N,) hoặc None (không khả thi → giữ nguyên) của B0, B1, B2, B3/B4 (BL + view), B5, B6 (BL + view chuyên gia giả lập)."""
    p = settings["portfolio"]
    w_max, g_max = p["w_max"], settings["profiles"][profile]["g_max"]
    theta = 1.0 / settings["profiles"][profile]["lambda"]
    groups = sector_groups(inp.tickers, sectors)
    eye = np.eye(len(inp.tickers))
    if name == "B0":
        return optimise(inp.ok / max(inp.ok.sum(), 1), eye, 1.0, w_max, g_max, groups, inp.ok)
    if name == "B5":
        return optimise(inp.w_mkt, eye, 1.0, w_max, g_max, groups, inp.ok)
    if name == "B1":
        return optimise(inp.mu_hist, inp.Sigma, 0.0, w_max, g_max, groups, inp.ok)
    if name == "B2":
        return optimise(inp.mu_hist, inp.Sigma, theta, w_max, g_max, groups, inp.ok)
    if name == "B6":
        n = len(inp.tickers)
        tau = tau_of(inp, settings)
        vs = ViewSet("B6", dt.date.today(), list(inp.tickers), inp.mu_hist.copy(),
                     np.where(inp.ok, tau * np.diag(inp.Sigma), np.inf), np.zeros(n), inp.ok.copy())
        mu, sig = bl_posterior(inp, vs, tau)
        return optimise(mu, sig, theta, w_max, g_max, groups, inp.ok)
    if name in ("B3", "B4"):
        mu, sig = bl_posterior(inp, view, tau_of(inp, settings))
        return optimise(mu, sig, theta, w_max, g_max, groups, inp.ok)
    raise ValueError(f"chiến lược không biết: {name}")
