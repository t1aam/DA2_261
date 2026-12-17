"""Quyết định hệ luật: fallback khi Jev không khả dụng/INCONCLUSIVE và là baseline.

- R14, hoặc R12 trên danh mục hiện tại (HOLD, kể cả khi HOLD không khả thi) → REDUCE_RISK sang MIN_VAR (dự phòng
  CONSERVATIVE) chỉ khi σ phương án ≤ σ danh mục hiện tại (vol_h của HOLD; danh mục rỗng thì bỏ điều kiện), không thì HOLD;
- HOLD không khả thi: BALANCED (dự phòng theo thứ tự rủi ro tăng dần);
- ngược lại: chọn phương án khả thi có U ròng cao nhất, U_k(c) = E[r_H] − chi phí/k − λ/2·σ_H² (chi phí = 0 với HOLD, k =
  `portfolio.cost_amortization_k`, đăng ký trước = 1/E[½‖w*_t − w*_{t−1}‖₁] của BALANCED ≈ 8; k = 1: trừ đủ chi phí trong một kỳ); thắng là HOLD → HOLD, không thì
  REBALANCE sang phương án đó. R13 (dự báo yếu) chỉ còn là cảnh báo (BL: ω → ∞ ⇒ μ_BL → Π, chương 2); R10 vẫn cảnh báo.
Giả định: "turnover hợp lý" = U ròng của BALANCED ≥ U của HOLD (cùng định nghĩa U của khoá quyết định). Gọi không kèm
`risk_lambda` (không biết λ) thì dùng quy tắc đơn giản: BALANCED nếu không dính R10. Nhánh giảm rủi ro (R12/R14) giữ nguyên.
`cvar_reduce=False` (cấu hình `portfolio.r12_reduce_risk: false`) → R12 chỉ còn cảnh báo, nhánh giảm rủi ro chỉ do R14
(drawdown) kích hoạt — tránh dao động BALANCED ↔ MIN_VAR do hạn mức CVaR chỉ áp cho danh mục đang giữ mà không áp cho đích.
(luật v2): `dd_reduce=False` (cấu hình `portfolio.r14_reduce_risk: false`) → R14 cũng chỉ còn cảnh báo; quyết định = argmax U_k.
"""
from app.dss.decision.judge import Decision, _low_vol
from app.dss.decision.utility import utility as _utility

ORDER = ["BALANCED", "CONSERVATIVE", "MIN_VAR", "GROWTH", "MAX_RET"]


def _has(soft, rid, name):
    return any(e.rule_id == rid and e.candidate in (None, name) for e in soft)


def _out(feas, action, name, why):
    return Decision("RULES", action, name, "RULES", feas[name].weights.copy(), reasons=[why])


def _first(feas, names):
    return next((n for n in names if n in feas), None)


def _best(feas, soft, lam, k):
    """Phương án có U ròng (chi phí khấu hao /k) cao nhất trong HOLD + phương án không dính R14; hoà → ưu tiên phương án
    không phải HOLD. Thiếu chỉ số của HOLD → HOLD; phương án thiếu chỉ số bị bỏ qua."""
    try:
        best, u_best = "HOLD", _utility(feas["HOLD"], lam, k)
    except (KeyError, TypeError):
        return "HOLD"
    for n in ORDER:
        if n not in feas or _has(soft, "R14", n):
            continue
        try:
            u = _utility(feas[n], lam, k)
        except (KeyError, TypeError):
            continue
        if u > u_best or (u == u_best and best == "HOLD"):
            best, u_best = n, u
    return best


def _compare(feas, lam, k, n):
    """Mô tả định lượng U ròng của `n` so với HOLD (giải thích cho người dùng)."""
    try:
        c, h = feas[n], feas["HOLD"]
        cost = (c.metrics.get("est_cost") or 0.0) / k
        gain = _utility(c, lam, k) + cost - _utility(h, lam, k)
        return (f" (U ròng {n} {gain - cost:+.2%} = lợi ích kỳ vọng {gain:+.2%} − chi phí {cost:.2%}"
                f"{f' khấu hao /k={k:g}' if k != 1 else ''}, so với HOLD)")
    except (KeyError, TypeError):
        return ""


def rule_decision(feas, soft, hold_cand=None, *, risk_lambda=None, cost_k=1.0, cvar_reduce=True, dd_reduce=True):
    """`feas`: dict tên → Candidate đã qua luật cứng; `soft`: RuleEvent mềm; `hold_cand`: Candidate HOLD đầy đủ
    (mặc định lấy từ `feas`); `risk_lambda`: λ của nhà đầu tư cho phép thử turnover hợp lý; `cost_k`: số kỳ khấu hao chi phí (1 = trừ đủ chi phí trong một kỳ);
    `cvar_reduce`: R12 trên HOLD có kích hoạt nhánh giảm rủi ro không (False = R12 chỉ cảnh báo; True = R12 trên HOLD cũng kích hoạt);
    `dd_reduce`: tương tự cho R14."""
    if not dd_reduce:
        soft = [e for e in soft if e.rule_id != "R14"]
    hold = "HOLD" in feas
    if _has(soft, "R14", None) or (cvar_reduce and _has(soft, "R12", "HOLD")):
        n = _first(dict.fromkeys(_low_vol(feas, [k for k in ("MIN_VAR", "CONSERVATIVE") if k in feas], hold_cand)),
                   ("MIN_VAR", "CONSERVATIVE"))
        if n:
            return _out(feas, "REDUCE_RISK", n, "hệ luật: R12/R14 → giảm rủi ro")
        if hold:
            return _out(feas, "HOLD", "HOLD", "hệ luật: R12/R14 nhưng không có phương án ít rủi ro")
    elif hold:
        if risk_lambda is None:
            n = "BALANCED" if "BALANCED" in feas and not any(_has(soft, r, "BALANCED") for r in ("R10", "R14")) else "HOLD"
        else:
            n = _best(feas, soft, risk_lambda, cost_k)
        if n != "HOLD":
            return _out(feas, "REBALANCE", n, f"hệ luật: tái cân bằng sang {n}" + _compare(feas, risk_lambda, cost_k, n))
        return _out(feas, "HOLD", "HOLD", "hệ luật: giữ nguyên" + (_compare(feas, risk_lambda, cost_k, "BALANCED") if "BALANCED" in feas else ""))
    else:
        n = _first(feas, ORDER)
        if n:
            return _out(feas, "REBALANCE", n, "hệ luật: HOLD không khả thi (A12)")
    n = _first(feas, ORDER)
    if n:
        return _out(feas, "REBALANCE", n, "hệ luật: dự phòng")
    return Decision("BLOCKED", "BLOCKED", None, "BLOCKED", None, reasons=["không có phương án qua luật cứng"])
