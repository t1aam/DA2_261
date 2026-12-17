"""Hệ 14 luật. Luật cứng R01–R06 chạy ở đây; R07–R09 chạy trong `orders.py`.

Luật cứng chạy trên từng phương án (đặt `passed_hard_rules`) và chạy lại trên quyết định cuối;
luật mềm R10–R14 sinh cảnh báo cho `state` của Jev. Tham số R07–R09 lấy từ settings.yaml → portfolio.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.config import load_rules, load_settings
from app.dss.decision.utility import utility


@dataclass(frozen=True)
class RuleEvent:
    """Một sự kiện luật (mã luật, mức độ, thông điệp)."""
    rule_id: str
    severity: str
    candidate: str | None
    message: str

    def __str__(self):
        """Dạng văn bản ngắn của sự kiện."""
        tag = f" [{self.candidate}]" if self.candidate else ""
        return f"{self.rule_id}{tag}: {self.message}"


def make_cfg(settings, rules):
    """Gộp `settings` và tham số luật thành `cfg` cho engine."""
    return {"settings": settings, "params": {r["id"]: r.get("params", {}) for r in rules["rules"]}}


@lru_cache(maxsize=1)
def _default_cfg():
    return make_cfg(load_settings(), load_rules())


def get_cfg(cfg=None):
    """Trả `cfg` đã truyền hoặc cấu hình mặc định."""
    return cfg or _default_cfg()


def current_weights(ctx):
    """Tỷ trọng hiện tại của danh mục (0 nếu NAV <= 0)."""
    return ctx.shares * ctx.prices / ctx.nav if ctx.nav > 0 else np.zeros(len(ctx.tickers))


def check_data(ctx, cfg=None):
    """R01: dữ liệu trễ quá ngưỡng → chặn cả phiên."""
    mx = get_cfg(cfg)["params"]["R01"]["max_stale_sessions"]
    if not ctx.stale_sessions <= mx:
        return [RuleEvent("R01", "hard", None, f"dữ liệu trễ {ctx.stale_sessions} phiên > {mx}")]
    return []


def _check_total(w, P, hold, add):
    """R04: tổng và dấu của tỷ trọng (HOLD nới tổng ≤ 1)."""
    if hold:
        if w.sum() <= P["R04"]["tol"] or w.sum() > 1 + P["R04"]["tol"] or w.min() < -P["R04"]["tol"]:
            add("R04", f"HOLD: danh mục rỗng, tổng > 1 hoặc có w âm (tổng w={w.sum():.6f}, min w={w.min():.6f}) (A12, A18)")
    elif abs(w.sum() - 1) > P["R04"]["tol"] or w.min() < -P["R04"]["tol"]:
        add("R04", f"tổng w={w.sum():.6f}, min w={w.min():.6f}")


def _check_sectors(w, ctx, P, add):
    """R06: tổng tỷ trọng mỗi ngành không vượt g_max."""
    sec = {}
    for i, t in enumerate(ctx.tickers):
        s = ctx.sectors.get(t, t)
        sec[s] = sec.get(s, 0.0) + w[i]
    for s, v in sec.items():
        if v > ctx.g_max + P["R06"]["tol"]:
            add("R06", f"ngành {s} {v:.4f} > g_max={ctx.g_max}")


def check_weights(w, ctx, cfg=None, name=None, hold=False):
    """R02–R06 trên một vectơ tỷ trọng (thứ tự theo ctx.tickers).

    `hold`: HOLD là danh mục đang giữ → không kiểm tổng = 1 (tiền mặt lẻ); danh mục rỗng vẫn không khả thi.
    """
    P = get_cfg(cfg)["params"]
    w = np.asarray(w, dtype=float)
    ev = []

    def add(rid, msg):
        ev.append(RuleEvent(rid, "hard", name, msg))

    if not np.all(np.isfinite(w)):
        add("R04", "tỷ trọng chứa NaN/inf")
        return ev
    for i, t in enumerate(ctx.tickers):
        if t in ctx.bad_quality and w[i] > P["R04"]["tol"]:
            add("R02", f"{t} có cờ chất lượng xấu nhưng w={w[i]:.4f} > 0")
    cur = current_weights(ctx)
    for i, t in enumerate(ctx.tickers):
        if t in ctx.non_members and w[i] > cur[i] + P["R04"]["tol"]:
            add("R03", f"{t} ngoài VN30 chỉ được bán: w={w[i]:.4f} > hiện có {cur[i]:.4f}")
    _check_total(w, P, hold, add)
    for i, t in enumerate(ctx.tickers):
        if w[i] > ctx.w_max + P["R05"]["tol"]:
            add("R05", f"{t} w={w[i]:.4f} > w_max={ctx.w_max}")
    if ctx.w_hi is not None:
        for i, t in enumerate(ctx.tickers):
            if w[i] > ctx.w_hi[i] + P["R05"]["tol"]:
                add("R05", f"{t} w={w[i]:.4f} > trần người dùng {ctx.w_hi[i]:.4f}")
    if ctx.w_lo is not None:
        for i, t in enumerate(ctx.tickers):
            if w[i] < ctx.w_lo[i] - P["R05"]["tol"]:
                add("R05", f"{t} w={w[i]:.4f} < sàn người dùng {ctx.w_lo[i]:.4f}")
    _check_sectors(w, ctx, P, add)
    return ev


def apply_hard_rules(cands, ctx, cfg=None):
    """Đặt `passed_hard_rules` cho từng phương án; trả sự kiện luật."""
    events = []
    for c in cands:
        ev = check_weights(c.weights, ctx, cfg, c.name, hold=c.name == "HOLD")
        c.passed_hard_rules = not ev
        events += ev
    return events


def _own_candidate(cands, profile, settings):
    """(tên, Candidate | None) của phương án hiệu quả gắn với hồ sơ (θ = 1/λ_hồ sơ)."""
    own = next((n for n, c in settings["candidates"].items() if c.get("profile") == profile), None)
    return own, next((c for c in cands if c.name == own), None)


def _dd_limit(cands, prof, profile, settings, z):
    """Hạn mức drawdown của R14. Số trong hồ sơ → dùng số đó. 'auto' → 1 − exp(−z·σ_năm), σ_năm = σ_H·√(252/H) của phương án
    hiệu quả của hồ sơ: theo nguyên lý phản xạ, P(sụt giảm so với đỉnh 252 phiên > d) ≤ 2[1 − Φ(−ln(1 − d)/σ_năm)], z = 1,96 → 5%.
    Không có phương án đó → None (không kiểm)."""
    lim = prof["drawdown_limit"]
    if lim != "auto":
        return float(lim)
    c = _own_candidate(cands, profile, settings)[1]
    v = c.metrics.get("vol_h") if c is not None else None
    return None if v is None else float(1 - np.exp(-z * v * np.sqrt(252 / settings["portfolio"]["rebalance_every_h"])))


def _cvar_limit(cands, prof, profile, settings):
    """(hạn mức CVaR95 của R12, mô tả nguồn). Số trong hồ sơ → dùng số đó. 'auto' → CVaR95 tham số của phương án
    hiệu quả của CHÍNH hồ sơ (θ = 1/λ_hồ sơ) tại mốc này: mức rủi ro đuôi mà λ của hồ sơ chấp nhận trên biên. Không có phương án đó
    (không khả thi) → (None, …) và R12 không kiểm ở mốc này."""
    lim = prof["cvar95_limit"]
    if lim != "auto":
        return float(lim), f"hồ sơ {profile}"
    own, c = _own_candidate(cands, profile, settings)
    v = c.metrics.get("cvar95_param") if c is not None else None
    return (None, "") if v is None else (float(v), f"CVaR của {own}, điểm hiệu quả của hồ sơ {profile}")


def soft_warnings(cands, ctx, cfg=None):
    """R10–R14 → danh sách RuleEvent mềm (R13, R14 cấp phiên)."""
    cfg = get_cfg(cfg)
    P, prof = cfg["params"], cfg["settings"]["profiles"][ctx.profile]
    lim, ref = _cvar_limit(cands, prof, ctx.profile, cfg["settings"])
    dd_lim = _dd_limit(cands, prof, ctx.profile, cfg["settings"], P["R14"]["z"])
    turn_max, k = P["R10"]["turnover_warn"], cfg["settings"]["portfolio"].get("cost_amortization_k", 1)
    hold = next((c for c in cands if c.name == "HOLD"), None)
    ev = []

    def add(rid, name, msg):
        ev.append(RuleEvent(rid, "soft", name, msg))

    for c in cands:
        m = c.metrics
        if turn_max != "auto":
            if m["turnover"] > turn_max:
                add("R10", c.name, f"turnover {m['turnover']:.0%} > {turn_max:.0%}")
        elif hold is not None and c is not hold and "vol_h" in m and "vol_h" in hold.metrics:
            gap = utility(c, ctx.risk_lambda, k) - utility(hold, ctx.risk_lambda, k)
            if gap < 0:
                add("R10", c.name, f"chi phí vượt lợi ích: hữu dụng ròng thấp hơn giữ nguyên {-gap:.2%}")
        if m["n_names"] < P["R11"]["min_names"] or m["hhi"] > P["R11"]["hhi_max"]:
            add("R11", c.name, f"{m['n_names']} mã, HHI {m['hhi']:.3f} (tối thiểu {P['R11']['min_names']} mã, "
                               f"HHI ≤ {P['R11']['hhi_max']})")
        cvar = m.get("cvar95_param")
        if cvar is not None and lim is not None and cvar > lim:
            add("R12", c.name, f"CVaR95 {cvar:.1%} > {lim:.1%} ({ref})")
    if ctx.valid_view_ratio <= 0:
        add("R13", None, "không nhận định nào qua kiểm định kỹ năng")
    if dd_lim is not None and ctx.drawdown > dd_lim:
        add("R14", None, f"drawdown {ctx.drawdown:.1%} > {dd_lim:.1%}; xem lại mô hình rủi ro")
    return ev
