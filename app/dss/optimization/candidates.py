"""Bộ sinh phương án 𝒜_t: HOLD, MIN_VAR, CONSERVATIVE, BALANCED, GROWTH, MAX_RET.

μ_BL, Σ_BL, π truyền vào đã ở kỳ hạn H phiên. Nghiệm nhanh vi phạm trần ngành → rơi về QP (ghi log tỷ lệ).
"""
import logging
import math

import numpy as np

from app.config import load_settings
from app.dss.optimization.fast_path import candidates_batch, candidates_batch_bounds
from app.dss.optimization.qp import solve_qp, solve_qp_bounds
from app.dss.types import Candidate, Context, validate_bounds

log = logging.getLogger(__name__)

NAMES = ["MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH", "MAX_RET"]
_Z95 = 1.645
_ES_FACTOR = math.exp(-_Z95**2 / 2) / math.sqrt(2 * math.pi) / 0.05
_SECTOR_TOL = 1e-9


def _solve_columns(mu, Sigma, thetas, ctx, groups):
    """W (N×K): đường nhanh, cột nào vượt trần ngành g_max thì giải lại bằng QP."""
    W = candidates_batch(mu, Sigma, thetas, ctx.w_max)
    bad = [k for k in range(W.shape[1]) if any(W[g, k].sum() > ctx.g_max + _SECTOR_TOL for g in groups)]
    log.info("QP fallback: %d/%d phương án", len(bad), W.shape[1])
    for k in bad:
        W[:, k] = solve_qp(mu, Sigma, thetas[k], ctx.w_max, groups, ctx.g_max)
    return W


def _solve_columns_bounds(mu, Sigma, thetas, lo, hi, ctx, groups):
    """Như `_solve_columns` với cận vectơ: đường nhanh cận vectơ, cột vượt trần ngành → QP cận vectơ."""
    W = candidates_batch_bounds(mu, Sigma, thetas, lo, hi)
    bad = [k for k in range(W.shape[1]) if any(W[g, k].sum() > ctx.g_max + _SECTOR_TOL for g in groups)]
    log.info("QP fallback (cận người dùng): %d/%d phương án", len(bad), W.shape[1])
    for k in bad:
        W[:, k] = solve_qp_bounds(mu, Sigma, thetas[k], lo, hi, groups, ctx.g_max)
    return W


def _metrics(w, w_hold, mu, Sigma, ctx, hist, fee, tax, groups_by_sector, w_pi):
    mu_h = float(w @ mu)
    vol_h = math.sqrt(max(float(w @ Sigma @ w), 0.0))
    d = w - w_hold
    buy, sell = np.maximum(d, 0).sum(), np.maximum(-d, 0).sum()
    top = np.argsort(-w)[:5]
    m = {
        "exp_ret_h": mu_h,
        "vol_h": vol_h,
        "var95_param": -(mu_h - _Z95 * vol_h),
        "cvar95_param": -(mu_h - vol_h * _ES_FACTOR),
        "var95_hist": None,
        "cvar95_hist": None,
        "turnover": 0.5 * float(np.abs(d).sum()),
        "est_cost": float(fee * (buy + sell) + tax * sell),
        "n_names": int((w > 1e-6).sum()),
        "hhi": float(w @ w),
        "sector_weights": {s: float(w[g].sum()) for s, g in groups_by_sector.items()},
        "top5": [[ctx.tickers[i], float(w[i])] for i in top],
        "view_sensitivity": None if w_pi is None else float(np.abs(w - w_pi).sum()),
    }
    if hist is not None:
        pnl = hist @ w
        if np.isnan(pnl).any():
            held = w != 0
            pnl = hist[np.isfinite(hist[:, held]).all(axis=1)][:, held] @ w[held]
        if pnl.size:
            q = np.quantile(pnl, 0.05)
            m["var95_hist"], m["cvar95_hist"] = float(-q), float(-pnl[pnl <= q].mean())
    return m


def generate_candidates(ctx: Context, mu_bl, sigma_bl, pi, hist_returns=None, settings=None):
    """Trả list[Candidate] theo thứ tự HOLD, MIN_VAR, CONSERVATIVE, BALANCED, GROWTH, MAX_RET.

    hist_returns: (T×N) lợi suất lịch sử cùng kỳ hạn H, hoặc None (khi đó VaR/CVaR lịch sử là None).
    HOLD: w = shares·prices/NAV (phần tiền mặt không thuộc w, nên tổng có thể < 1).
    Mã trong ctx.bad_quality / ctx.non_members bị loại khỏi tập tối ưu (w = 0 ở mọi phương án khác HOLD).
    Nếu sau khi loại mã phần còn lại không đủ sức chứa (Σ_ngành min(g_max, n_ngành·w_max) < 1) thì không sinh phương án tối ưu nào,
    chỉ trả HOLD (hệ luật quyết: HOLD khả thi → giữ, ngược lại BLOCKED); không nới w_max.
    """
    settings = settings or load_settings()
    mu, Sigma = np.asarray(mu_bl, dtype=float), np.asarray(sigma_bl, dtype=float)
    thetas = np.array([settings["candidates"][n]["theta"] for n in NAMES], dtype=float)
    by_sector = {}
    for i, t in enumerate(ctx.tickers):
        by_sector.setdefault(ctx.sectors[t], []).append(i)
    by_sector = {s: np.array(ix) for s, ix in by_sector.items()}
    excluded = set(ctx.bad_quality) | set(ctx.non_members)
    keep = np.array([i for i, t in enumerate(ctx.tickers) if t not in excluded], dtype=int)
    sub_groups = [np.flatnonzero(np.isin(keep, ix)) for ix in by_sector.values()]
    sub_groups = [g for g in sub_groups if len(g)]
    bounded = ctx.w_lo is not None or ctx.w_hi is not None
    if bounded:
        lo, hi = validate_bounds(ctx, with_excluded=False)
        try:
            validate_bounds(ctx)
            feasible, capacity = True, 1.0
        except ValueError as e:
            feasible, capacity = False, 0.0
            log.warning("A102/A19: %s", e)
    else:
        capacity = sum(min(ctx.g_max, len(g) * ctx.w_max) for g in sub_groups)
        feasible = capacity >= 1 - _SECTOR_TOL or not excluded
    if feasible:
        sub = np.ix_(keep, keep)
        if bounded:
            W_k = _solve_columns_bounds(mu[keep], Sigma[sub], thetas, lo[keep], hi[keep], ctx, sub_groups)
            Wpi_k = _solve_columns_bounds(np.asarray(pi, dtype=float)[keep], Sigma[sub], thetas, lo[keep], hi[keep], ctx, sub_groups)
        else:
            W_k = _solve_columns(mu[keep], Sigma[sub], thetas, ctx, sub_groups)
            Wpi_k = _solve_columns(np.asarray(pi, dtype=float)[keep], Sigma[sub], thetas, ctx, sub_groups)
        W, W_pi = np.zeros((len(mu), len(NAMES))), np.zeros((len(mu), len(NAMES)))
        W[keep], W_pi[keep] = W_k, Wpi_k
    else:
        log.warning("A19: sau khi loại %d mã, sức chứa %.3f < 1 → không sinh phương án tối ưu", len(excluded), capacity)
    w_hold = np.asarray(ctx.shares, dtype=float) * np.asarray(ctx.prices, dtype=float) / ctx.nav
    p = settings["portfolio"]
    args = (mu, Sigma, ctx, hist_returns, p["fee_rate"], p["sell_tax"], by_sector)
    out = [Candidate("HOLD", w_hold, _metrics(w_hold, w_hold, *args, None))]
    for k, name in enumerate(NAMES if feasible else []):
        out.append(Candidate(name, W[:, k], _metrics(W[:, k], w_hold, *args, W_pi[:, k])))
    return out
