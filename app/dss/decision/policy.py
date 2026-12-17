"""Chính sách hợp nhất: Verdict của Judge + quyết định hệ luật → Decision.

Chọn cứng w = w_k*, hoặc trộn mềm w = Σ p_k w_k (thiếu `probabilities` → chọn cứng). Tổ hợp lồi của các phương án
đã qua luật cứng vẫn thoả R02–R06 (đều là ràng buộc tuyến tính) nên không cần phương án mới.
"""
from dataclasses import replace

from app.dss.decision.judge import Decision


def apply_policy(verdict, feas, rule_dec, blend="hard"):
    """`feas`: dict tên → Candidate đã qua luật cứng; `rule_dec`: kết quả `rule_decision`."""
    if verdict.status == "BLOCKED":
        return Decision("BLOCKED", "BLOCKED", None, "BLOCKED", None, alert=verdict.alert,
                        reasons=verdict.reasons, verdict=verdict)
    if verdict.status != "PASS":
        status = "BLOCKED" if rule_dec.source == "BLOCKED" else verdict.status
        return replace(rule_dec, status=status, needs_review=verdict.needs_review, alert=verdict.alert,
                       reasons=verdict.reasons + rule_dec.reasons, verdict=verdict)
    name, w, mix = verdict.portfolio, feas[verdict.portfolio].weights.copy(), None
    if blend == "soft" and verdict.probs and name != "HOLD":
        mass = sum(max(p, 0.0) for p in verdict.probs.values())
        if mass > 0:
            mix = {n: max(p, 0.0) / mass for n, p in verdict.probs.items() if p > 0}
            w = sum(p * feas[n].weights for n, p in mix.items())
    return Decision("PASS", verdict.action, name, "JEV", w, alert=verdict.alert, reasons=verdict.reasons,
                    blend=mix, verdict=verdict)
