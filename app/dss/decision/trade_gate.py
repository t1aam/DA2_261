"""Cổng giao dịch nhị phân của Jev v4: code chọn phương án T, Jev chỉ trả lời Q_TRADE (noul), Chow hai ngưỡng trên p đã hiệu chỉnh.

Jev không tạo/sửa tỷ trọng: kết quả chỉ là T hoặc HOLD (đều đã qua luật cứng) hoặc INCONCLUSIVE → hệ luật. Lỗi Jev → JEV_UNAVAILABLE.
Khoá ngưỡng trong `th`: theta_hi, theta_lo (None = không bao giờ nhận), v4_bins (`calibration.fit_bins`), v4_admitted (vắng = đạt).
"""
from app.dss.decision.calibration import apply_bins
from app.dss.decision.judge import Verdict, _Bad, _noul
from app.dss.decision.rule_decision import ORDER


def choose_target(feas, rule_pf):
    """T do CODE chọn: phương án hệ luật chọn nếu khác HOLD; hệ luật chọn HOLD thì BALANCED nếu khả thi, không thì phương án đầu
    tiên theo ORDER. HOLD hoặc T không khả thi (`feas` = tên các phương án đã qua luật cứng) → None (không hỏi, hệ luật quyết)."""
    if "HOLD" not in feas:
        return None
    t = rule_pf if rule_pf and rule_pf != "HOLD" else next((n for n in ORDER if n in feas), None)
    return t if t in feas else None


def judge_v4(result, target, th):
    """`result`: JevResult của bộ câu hỏi v4; `target`: T đã chọn. Trả Verdict."""
    if result is None or result.status != "OK" or result.answers is None:
        return Verdict("JEV_UNAVAILABLE", reasons=[f"Jev: {getattr(result, 'reason', None) or 'không có kết quả'}"])
    try:
        p = _noul(result.answers, "Q_TRADE")
        if not 0.0 <= p <= 1.0:
            raise _Bad("Q_TRADE")
    except _Bad as e:
        return Verdict("JEV_UNAVAILABLE", reasons=[f"schema trả lời sai: {e}"])
    pc, hi, lo = apply_bins(p, th.get("v4_bins")), th.get("theta_hi"), th.get("theta_lo")
    note = f"Q_TRADE p={p:.3f}, p_cal={pc:.3f}"
    if th.get("v4_admitted") is False:
        return Verdict("INCONCLUSIVE", needs_review=True, reasons=[f"{note}: Jev chưa đạt kiểm định năng lực (A90)"])
    if hi is not None and lo is not None:
        if pc >= hi:
            return Verdict("PASS", "REBALANCE", target, reasons=[f"{note} ≥ θ_hi={hi:g}: chuyển sang {target}"])
        if pc <= lo:
            return Verdict("PASS", "HOLD", "HOLD", reasons=[f"{note} ≤ θ_lo={lo:g}: giữ nguyên"])
    return Verdict("INCONCLUSIVE", needs_review=True, reasons=[f"{note}: giữa hai ngưỡng hoặc chưa có ngưỡng → hệ luật"])
