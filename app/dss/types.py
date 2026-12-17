"""Kiểu dữ liệu dùng chung của lõi DSS (hợp đồng). Đại lượng lợi suất/rủi ro theo kỳ hạn H phiên."""
import math
from dataclasses import dataclass
from datetime import date

import numpy as np


def is_num(x):
    """Số hữu hạn (loại bool, NaN, ±inf, số nguyên quá lớn để đổi sang float)."""
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(float(x))
    except OverflowError:
        return False


@dataclass
class Candidate:
    """Một phương án danh mục ứng viên (trọng số và chỉ số)."""
    name: str
    weights: np.ndarray
    metrics: dict
    passed_hard_rules: bool | None = None


@dataclass
class Context:
    """Bối cảnh phiên: giá, số cổ phiếu, NAV, hồ sơ nhà đầu tư, dữ liệu thị trường."""
    as_of: date
    tickers: list[str]
    sectors: dict[str, str]
    profile: str
    risk_lambda: float
    w_max: float
    g_max: float
    nav: float
    prices: np.ndarray
    shares: np.ndarray
    cash: float
    unsettled: np.ndarray
    bad_quality: set[str]
    non_members: set[str]
    stale_sessions: int
    valid_view_ratio: float
    drawdown: float
    w_lo: np.ndarray | None = None
    w_hi: np.ndarray | None = None


@dataclass
class ViewSet:
    """Nhận định của mô hình tại `as_of` (hợp đồng). q: lợi suất log tích luỹ H phiên."""
    model: str
    as_of: date
    tickers: list[str]
    q: np.ndarray
    omega: np.ndarray
    skill: np.ndarray
    kept: np.ndarray
    sigma_hat: np.ndarray | None = None
    skill_raw: np.ndarray | None = None
    q_raw: np.ndarray | None = None
    q_members: dict | None = None
    relative: bool = False


def validate_bounds(ctx, lo=None, hi=None, *, with_excluded=True):
    """Cận hiệu lực (lo, hi) theo `ctx.tickers`: mặc định lấy ctx.w_lo/w_hi, thiếu thì 0 và w_max.

    Ném ValueError (thông điệp tiếng Việt) khi cận âm, l > u, u > w_max, Σl > 1, Σl của một ngành > g_max, hoặc sức chứa
    Σ_ngành min(g_max, Σu) < 1. `with_excluded`: mã bad_quality/non_members coi như u = 0 và không được có sàn > 0.
    """
    n = len(ctx.tickers)
    lo = np.zeros(n) if lo is None and ctx.w_lo is None else np.asarray(ctx.w_lo if lo is None else lo, dtype=float)
    hi = np.full(n, float(ctx.w_max)) if hi is None and ctx.w_hi is None else np.asarray(ctx.w_hi if hi is None else hi, dtype=float)
    if lo.shape != (n,) or hi.shape != (n,):
        raise ValueError(f"cận phải có đúng {n} phần tử theo thứ tự mã")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("cận chứa giá trị không hữu hạn")
    bad = [t for t, a, b in zip(ctx.tickers, lo, hi) if a < 0 or b < 0]
    if bad:
        raise ValueError(f"cận không được âm: {bad}")
    bad = [t for t, a, b in zip(ctx.tickers, lo, hi) if a > b]
    if bad:
        raise ValueError(f"sàn lớn hơn trần: {bad}")
    bad = [t for t, b in zip(ctx.tickers, hi) if b > ctx.w_max + 1e-12]
    if bad:
        raise ValueError(f"trần vượt w_max={ctx.w_max}: {bad}")
    if lo.sum() > 1 + 1e-12:
        raise ValueError(f"tổng sàn {lo.sum():.4f} > 100%")
    if with_excluded:
        out = {t for t in ctx.tickers if t in ctx.bad_quality or t in ctx.non_members}
        bad = [t for t, a in zip(ctx.tickers, lo) if t in out and a > 0]
        if bad:
            raise ValueError(f"mã bị loại (chất lượng xấu/ngoài VN30) không thể có sàn > 0: {bad}")
        hi = np.where([t in out for t in ctx.tickers], 0.0, hi)
    cap = 0.0
    for s in dict.fromkeys(ctx.sectors[t] for t in ctx.tickers):
        ix = [i for i, t in enumerate(ctx.tickers) if ctx.sectors[t] == s]
        if lo[ix].sum() > ctx.g_max + 1e-12:
            raise ValueError(f"tổng sàn ngành {s} {lo[ix].sum():.4f} > g_max={ctx.g_max}")
        cap += min(ctx.g_max, hi[ix].sum())
    if cap < 1 - 1e-9:
        raise ValueError(f"tổng trần khả dụng {cap:.4f} < 100%: không đủ sức chứa")
    return lo, hi
