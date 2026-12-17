"""Judge: trả lời của Jev → `Verdict`. Thuần tuý, không gọi mạng ngoài `reask`.

Giả định (A-judge): Q_VIEW_TRUST/Q_ALERT lấy giá trị `noul` (xác suất "true"); θ so với `probabilities[choice]` (đã hiệu chỉnh nếu có; không dùng `confidence`),
thiếu → INCONCLUSIVE; tên phương án ngoài tập đã hỏi → JEV_UNAVAILABLE (không áp dụng); REDUCE_RISK chọn phương án
σ > σ(HOLD) hoặc không có σ(HOLD) → INCONCLUSIVE; θ_lo chỉ dùng cho Q_VIEW_TRUST, mọi conf < θ_hi đều INCONCLUSIVE.
`th["competence"]` (vắng → không lọc): vai trò decision/view_trust/alert chưa được cấp quyền thì bị bỏ qua (vai trò không có trong dict = chưa đạt).
"""
from dataclasses import dataclass, field

import numpy as np

from app.dss.decision.calibration import ACTION_CLASSES, calibrated_conf
from app.dss.types import is_num as _num

NARROW = ("MIN_VAR", "CONSERVATIVE")


@dataclass
class Verdict:
    """Kết luận của Judge cho một phương án (ứng viên)."""
    status: str
    action: str | None = None
    portfolio: str | None = None
    probs: dict | None = None
    allowed: list = field(default_factory=list)
    alert: bool = False
    needs_review: bool = False
    narrowed: bool = False
    reasons: list = field(default_factory=list)


@dataclass
class Decision:
    """Quyết định cuối cùng của phiên (phương án được chọn, trạng thái, lý do)."""
    status: str
    action: str | None
    portfolio: str | None
    source: str
    weights: np.ndarray | None
    needs_review: bool = False
    alert: bool = False
    reasons: list = field(default_factory=list)
    blend: dict | None = None
    verdict: Verdict | None = None
    events: list = field(default_factory=list)
    rule_portfolio: str | None = None


class _Bad(Exception):
    pass


def _admitted(th, role):
    """Vai trò `role` của Jev đã qua kiểm định năng lực? Không có `th['competence']` → True."""
    c = th.get("competence")
    if c is None:
        return True
    v = c.get(role, False)
    return bool(v.get("admitted") if isinstance(v, dict) else v)


def _ans(answers, key, typ):
    a = answers.get(key) if isinstance(answers, dict) else None
    if not isinstance(a, dict) or a.get("type") != typ:
        raise _Bad(key)
    return a


def _noul(answers, key):
    v = _ans(answers, key, "noul").get("noul")
    if not _num(v):
        raise _Bad(key)
    return float(v)


def _choice(answers, key):
    a = _ans(answers, key, "choice")
    if not isinstance(a.get("choice"), str):
        raise _Bad(key)
    conf, probs = a.get("confidence"), a.get("probabilities")
    if conf is not None and not (_num(conf) and 0 <= conf <= 1):
        raise _Bad(key)
    conf = float(conf) if conf is not None else None
    probs = probs if isinstance(probs, dict) and all(_num(v) for v in probs.values()) else None
    return a["choice"], conf, probs


def _recal(conf, choice, probs, classes, th, key):
    """Độ tin cậy để so θ (quy tắc Chow dùng max_k η_k): p'[choice] đã hiệu chỉnh nếu có `th['prob_calibration'][key]`
không thì xác suất thô `probs[choice]`. KHÔNG dùng `confidence` của Jev (độ tập trung, phụ thuộc K); thiếu xác suất
    của nhãn chọn → None (INCONCLUSIVE). `conf` chỉ còn để kiểm schema ở `_choice`."""
    c = calibrated_conf(choice, probs, classes, (th.get("prob_calibration") or {}).get(key))
    if c is not None:
        return c
    p = probs.get(choice) if isinstance(probs, dict) else None
    return float(p) if _num(p) else None


def judge(blocked, result, cands, th, reask=None):
    """`cands`: mọi phương án (đã đặt passed_hard_rules); `th`: settings jev.thresholds;
    `reask(allowed) → JevResult` hỏi lại Q_PORTFOLIO với tập thu hẹp (bước 3)."""
    if blocked:
        return Verdict("BLOCKED", reasons=["R01: dữ liệu trễ"])
    if result is None or result.status != "OK" or result.answers is None:
        return Verdict("JEV_UNAVAILABLE", reasons=[f"Jev: {getattr(result, 'reason', None) or 'không có kết quả'}"])
    try:
        return _judge(result.answers, cands, th, reask)
    except _Bad as e:
        return Verdict("JEV_UNAVAILABLE", reasons=[f"schema trả lời sai: {e}"])


def _requery(reask, asked):
    """Hỏi lại Q_PORTFOLIO trên tập `asked`; None nếu thất bại."""
    r2 = reask(asked) if reask else None
    if r2 is None or r2.status != "OK" or r2.answers is None:
        return None
    return r2.answers


def _low_vol(by, names, hold=None):
    """Định nghĩa σ danh mục hiện tại DUY NHẤT (judge và rule_decision cùng dùng): các tên trong `names` có σ ≤ σ(HOLD).
    HOLD = `hold` nếu truyền (Candidate đầy đủ, kể cả không qua luật cứng), không thì `by["HOLD"]`.
    (a) danh mục rỗng → không áp điều kiện; (b) HOLD không rỗng nhưng thiếu vol_h, hoặc phương án thiếu vol_h → không phương án
    nào đạt (an toàn); (c) không có HOLD nào → không áp điều kiện."""
    hold = hold if hold is not None else by.get("HOLD")
    if hold is None or float(np.abs(hold.weights).sum()) < 1e-9:
        return list(names)
    vol = hold.metrics.get("vol_h")
    return [n for n in names if vol is not None and by[n].metrics.get("vol_h") is not None
            and by[n].metrics["vol_h"] <= vol]


def _rebalance(action, pq, asked, by, th, done):
    """Bước 5: chọn phương án khi Q_ACTION là REBALANCE/REDUCE_RISK đủ tin cậy."""
    hi = th["theta_hi"]
    if not asked:
        return done("INCONCLUSIVE", "không có phương án hợp lệ để chọn")
    pick, pconf, probs = _choice(pq, "Q_PORTFOLIO")
    if pick not in asked:
        raise _Bad("Q_PORTFOLIO: phương án ngoài tập đã hỏi")
    pconf = _recal(pconf, pick, probs, asked, th, "portfolio")
    allowed = asked
    if action == "REDUCE_RISK":
        allowed = _low_vol(by, asked)
        if pick not in allowed:
            return done("INCONCLUSIVE", "REDUCE_RISK: phương án chọn có σ > σ(HOLD)")
    if pconf is not None and pconf >= hi:
        return done("PASS", f"{action} → {pick}", portfolio=pick, allowed=allowed,
                    probs={n: float(probs[n]) for n in allowed if probs and n in probs} or None)
    return done("INCONCLUSIVE", "Q_PORTFOLIO thiếu confidence hoặc < θ_hi")


def _judge(A, cands, th, reask):
    by = {c.name: c for c in cands}
    feas = {n for n, c in by.items() if c.passed_hard_rules}
    trust, alert = _noul(A, "Q_VIEW_TRUST"), _noul(A, "Q_ALERT")
    action, aconf, aprobs = _choice(A, "Q_ACTION")
    aconf = _recal(aconf, action, aprobs, ACTION_CLASSES, th, "action")
    asked = [n for n in by if n in feas and n != "HOLD"]
    narrowed = trust <= th["theta_lo"] and _admitted(th, "view_trust")
    decide = _admitted(th, "decision")
    pq = A
    if narrowed and decide:
        asked = [n for n in asked if n in NARROW]
        if asked:
            pq = _requery(reask, asked)
            if pq is None:
                return Verdict("JEV_UNAVAILABLE", reasons=["Jev: hỏi lại Q_PORTFOLIO thất bại"])
    v = Verdict("INCONCLUSIVE", action, alert=alert >= th["theta_alert"] and _admitted(th, "alert"), narrowed=narrowed)
    hi = th["theta_hi"]

    def done(status, reason, **kw):
        v.status, v.needs_review = status, status == "INCONCLUSIVE"
        v.reasons.append(reason)
        for k, x in kw.items():
            setattr(v, k, x)
        return v

    if not decide:
        return done("INCONCLUSIVE", "Jev chưa đạt kiểm định năng lực: quyết định (A90)")
    if action == "HOLD" and aconf is not None and aconf >= hi:
        if "HOLD" in feas:
            return done("PASS", "Q_ACTION=HOLD", portfolio="HOLD")
        return done("INCONCLUSIVE", "HOLD không qua luật cứng")
    if action in ("REBALANCE", "REDUCE_RISK") and aconf is not None and aconf >= hi:
        return _rebalance(action, pq, asked, by, th, done)
    return done("INCONCLUSIVE", f"Q_ACTION={action} conf={aconf} chưa đủ tin cậy / cần xem xét")
