"""Phương án người dùng USER: chỉ số, luật cứng/mềm, so U ròng với phương án hệ thống, bản chiếu Euclid khi vi phạm.

USER không thuộc tập 𝒜_t mà hệ luật/Jev chọn; quyết định cuối thuộc người dùng.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from app.dss.decision.rule_decision import _utility
from app.dss.optimization.candidates import _metrics
from app.dss.optimization.qp import project_weights
from app.dss.rules.engine import apply_hard_rules, check_data, get_cfg, soft_warnings
from app.dss.types import Candidate, is_num, validate_bounds

_SUM_TOL = 1e-6


@dataclass
class UserEvaluation:
    """Kết quả đánh giá USER; `projected`/`projected_candidate` là None khi USER đã khả thi (hoặc không chiếu được)."""
    candidate: Candidate
    hard: list
    soft: list
    u_user: float
    u_system: float | None
    projected: np.ndarray | None = None
    projected_candidate: Candidate | None = None
    messages: list = field(default_factory=list)


def user_weights_vector(ctx, weights):
    """{mã: tỷ trọng} → vectơ theo ctx.tickers (mã không nêu = 0). ValueError: mã lạ, không hữu hạn, âm."""
    unknown = [t for t in weights if t not in ctx.tickers]
    if unknown:
        raise ValueError(f"mã ngoài tập tài sản: {unknown}")
    bad = [t for t, v in weights.items() if not is_num(v)]
    if bad:
        raise ValueError(f"tỷ trọng của {bad} phải là số hữu hạn")
    neg = [t for t, v in weights.items() if v < 0]
    if neg:
        raise ValueError(f"tỷ trọng không được âm (chỉ mua dài hạn): {neg}")
    return np.array([float(weights.get(t, 0.0)) for t in ctx.tickers])


def evaluate_user_portfolio(ctx, mu_bl, sigma_bl, pi, hist, settings, cfg, weights, system=None):
    """Đánh giá phương án USER. `weights`: {mã: tỷ trọng}; `system`: Candidate hệ thống chọn (để so U ròng), None thì bỏ so.

    Tổng ≠ 1 (sai quá 1e-6) không ném lỗi mà thành sự kiện R04 và kích hoạt bản chiếu. U_k theo `rule_decision._utility`
    (λ = ctx.risk_lambda, k = portfolio.cost_amortization_k), cùng công thức quyết định hệ luật.
    """
    cfg = get_cfg(cfg)
    w = user_weights_vector(ctx, weights)
    mu, Sigma = np.asarray(mu_bl, dtype=float), np.asarray(sigma_bl, dtype=float)
    p = settings["portfolio"]
    by_sector = {}
    for i, t in enumerate(ctx.tickers):
        by_sector.setdefault(ctx.sectors[t], []).append(i)
    by_sector = {s: np.array(ix) for s, ix in by_sector.items()}
    w_hold = np.asarray(ctx.shares, dtype=float) * np.asarray(ctx.prices, dtype=float) / ctx.nav
    args = (mu, Sigma, ctx, hist, p["fee_rate"], p["sell_tax"], by_sector)
    cand = Candidate("USER", w, _metrics(w, w_hold, *args, None))
    stale = check_data(ctx, cfg)
    hard = stale + apply_hard_rules([cand], ctx, cfg)
    soft = soft_warnings([cand], ctx, cfg)
    k = p.get("cost_amortization_k", 1)
    out = UserEvaluation(cand, hard, soft, _utility(cand, ctx.risk_lambda, k),
                         None if system is None else _utility(system, ctx.risk_lambda, k))
    if abs(w.sum() - 1) > _SUM_TOL:
        out.messages.append(f"tổng tỷ trọng = {w.sum():.6f} ≠ 1")
    if stale:
        out.messages.append("không chiếu được lên tập khả thi: dữ liệu trễ (R01) chặn cả phiên")
        return out
    if hard:
        try:
            lo, hi = validate_bounds(ctx)
            groups = [np.array(ix) for ix in by_sector.values()]
            wp = project_weights(w, lo, hi, groups, ctx.g_max)
        except (ValueError, RuntimeError) as e:
            out.messages.append(f"không chiếu được lên tập khả thi: {e}")
            return out
        out.projected = wp
        out.projected_candidate = Candidate("USER_PROJECTED", wp, _metrics(wp, w_hold, *args, None))
        apply_hard_rules([out.projected_candidate], ctx, cfg)
        out.messages.append(f"USER vi phạm {len(hard)} luật cứng; bản chiếu Euclid cách USER (L1) {float(np.abs(wp - w).sum()):.4f}")
    if out.u_system is not None and math.isfinite(out.u_system):
        out.messages.append(f"U ròng USER {out.u_user:+.2%} so với hệ thống {out.u_system:+.2%}")
    return out
