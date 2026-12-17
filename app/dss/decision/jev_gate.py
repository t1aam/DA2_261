"""Cổng quyết định JEV: luật cứng → state/câu hỏi → Jev → Judge → chính sách → luật cứng lần cuối.

Chế độ (settings jev.mode): OFF không gọi Jev (Verdict riêng `OFF`, nguồn RULES); SHADOW gọi Jev và ghi Verdict nhưng
áp dụng quyết định hệ luật (source RULES, status theo Verdict); ENFORCE áp dụng Verdict. Ngưỡng θ đọc từ settings.
Jev không tạo/sửa tỷ trọng: weights luôn là phương án đã qua luật cứng hoặc tổ hợp lồi của chúng.
"""
from dataclasses import replace

from app.dss.decision.judge import Decision, Verdict, judge
from app.dss.decision.policy import apply_policy
from app.dss.decision.rule_decision import rule_decision
from app.dss.decision.trade_gate import choose_target, judge_v4
from app.dss.monitoring.state_builder import build_questions, build_state, build_state_v4
from app.dss.rules.engine import apply_hard_rules, check_data, check_weights, get_cfg, soft_warnings


def run_gate(ctx, cands, client, cfg=None, *, extras=None, run_id=None):
    """`cands`: list[Candidate] (sẽ được đặt `passed_hard_rules`); `client`: JevClient hoặc MockJev;
    `extras`: kwargs thêm cho build_state (market_regime, views, forecast_quality, pnl_since_rebalance)."""
    cfg = get_cfg(cfg)
    j = cfg["settings"]["jev"]
    events = check_data(ctx, cfg)
    if events:
        v = judge(True, None, cands, j["thresholds"])
        return replace(apply_policy(v, {}, None), events=events)
    events += apply_hard_rules(cands, ctx, cfg)
    soft = soft_warnings(cands, ctx, cfg)
    events += soft
    feas = {c.name: c for c in cands if c.passed_hard_rules}
    rule_dec = rule_decision(feas, soft, next((c for c in cands if c.name == "HOLD"), None), risk_lambda=ctx.risk_lambda,
                             cost_k=cfg["settings"]["portfolio"].get("cost_amortization_k", 1),
                             cvar_reduce=cfg["settings"]["portfolio"].get("r12_reduce_risk", True),
                             dd_reduce=cfg["settings"]["portfolio"].get("r14_reduce_risk", True))

    if j["mode"] == "OFF":
        verdict = Verdict("OFF", reasons=["mode=OFF"])
    elif not feas:
        verdict = Verdict("BLOCKED", reasons=["không còn phương án khả thi"])
    elif j["questions_version"] == "v4":
        t = choose_target(feas, rule_dec.portfolio)
        if t is None:
            verdict = Verdict("INCONCLUSIVE", reasons=["v4: HOLD hoặc T không khả thi, không hỏi Jev"])
        else:
            state = build_state_v4(ctx, cands, soft, t, cost_k=cfg["settings"]["portfolio"].get("cost_amortization_k", 1),
                                   **(extras or {}))
            verdict = judge_v4(client.ask(state, build_questions(list(feas), version="v4"), run_id=run_id, as_of=ctx.as_of), t,
                               j["thresholds"])
    else:
        state = build_state(ctx, cands, soft, version=j["questions_version"], **(extras or {}))
        questions = build_questions(list(feas), cfg=cfg, state=state)

        def reask(allowed):
            q = build_questions(allowed, only_portfolio=True, cfg=cfg, state=state)
            return client.ask(state, q, run_id=run_id, as_of=ctx.as_of) if q else None

        result = client.ask(state, questions, run_id=run_id, as_of=ctx.as_of)
        verdict = judge(False, result, cands, j["thresholds"], reask)

    if j["mode"] == "SHADOW":
        d = replace(rule_dec, status=verdict.status, verdict=verdict,
                    reasons=["SHADOW: áp dụng hệ luật"] + rule_dec.reasons)
    elif j["mode"] == "OFF":
        d = apply_policy(verdict, feas, rule_dec)
    else:
        d = apply_policy(verdict, feas, rule_dec, j["blend"])
    return replace(_final_rules(d, rule_dec, ctx, cfg, events), rule_portfolio=rule_dec.portfolio)


def _final_rules(d, rule_dec, ctx, cfg, events):
    """Luật cứng lần cuối: quyết định Jev bị chặn → hệ luật; hệ luật cũng bị chặn → BLOCKED."""
    for step in range(2):
        bad = check_weights(d.weights, ctx, cfg, "FINAL", hold=d.portfolio == "HOLD") if d.weights is not None else []
        events = events + bad
        if not bad:
            break
        if step == 0 and d.source == "JEV":
            d = replace(rule_dec, status=d.status, alert=d.alert, needs_review=True, verdict=d.verdict,
                        reasons=d.reasons + ["luật cứng lần cuối chặn quyết định Jev → hệ luật"])
        else:
            d = Decision("BLOCKED", "BLOCKED", None, "BLOCKED", None, alert=d.alert, verdict=d.verdict,
                         reasons=d.reasons + ["luật cứng lần cuối chặn quyết định"])
            break
    return replace(d, events=events)
