"""Dựng `state` JSON gọn và bộ câu hỏi gửi Jev.

Số thực làm tròn cố định (ND chữ số) và numpy → kiểu Python để cùng dữ liệu cho cùng hash cache.
Chỉ phương án đã qua luật cứng mới vào state/câu hỏi. Q_PORTFOLIO chỉ gồm phương án khác HOLD.
"""
import copy
import hashlib
import json
import math

import numpy as np

from app.config import load_questions
from app.dss.rules.engine import current_weights, get_cfg

ND = 6
POLICY = ("Nhà đầu tư cá nhân, ưu tiên bảo toàn vốn khi biến động cao, "
          "chấp nhận giữ nguyên nếu lợi ích tái cân bằng không rõ ràng.")


def clean(o):
    """Chuyển đệ quy numpy/NaN về kiểu JSON an toàn."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, float):
        return None if not math.isfinite(o) else round(o, ND)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return o


def _pct(x):
    return f"{x * 100:+.1f}%".replace(".", ",")


def decision_facts(cands, lam, forecast_quality=None):
    """Khối `decision_facts` của bộ câu hỏi v3, do CODE tính từ chỉ số phương án (không do Jev suy luận).

    E[U_k] = exp_ret_h − est_cost (0 với HOLD) − (λ/2)·vol_h² cho phương án khả thi (vol_h đã là σ của H phiên); xếp hạng giảm dần
    và các mệnh đề so sánh có sẵn kết quả. Không chứa mã/ngày nên giữ nguyên khi `anonymous`."""
    feas = [c for c in cands if c.passed_hard_rules and c.metrics.get("exp_ret_h") is not None and c.metrics.get("vol_h") is not None]
    eu = {c.name: c.metrics["exp_ret_h"] - (0.0 if c.name == "HOLD" else c.metrics.get("est_cost") or 0.0)
          - lam / 2 * c.metrics["vol_h"] ** 2 for c in feas}
    rank = sorted(eu, key=lambda n: -eu[n])
    st = []
    if rank:
        st.append(f"U kỳ vọng cao nhất theo mô hình: {rank[0]}")
        non_hold = [n for n in rank if n != "HOLD"]
        if non_hold and "HOLD" in eu:
            b = non_hold[0]
            d = eu[b] - eu["HOLD"]
            st.append(f"U kỳ vọng({b}) − U kỳ vọng(HOLD) = {_pct(d)}: {'dương' if d > 0 else 'không dương'}")
    hold = next((c for c in cands if c.name == "HOLD"), None)
    vol0 = hold.metrics.get("vol_h") if hold is not None and float(np.abs(hold.weights).sum()) > 1e-9 else None
    if vol0 is not None:
        for c in feas:
            if c.name in ("MIN_VAR", "CONSERVATIVE"):
                st.append(f"σ({c.name}) ≤ σ(danh mục hiện tại): {'có' if c.metrics['vol_h'] <= vol0 else 'không'}")
    hr = (forecast_quality or {}).get("rolling_hit_rate")
    if hr is not None:
        st.append(f"tỷ lệ đúng chiều gần đây so với 50%: {'cao hơn' if hr > 0.5 else 'thấp hơn' if hr < 0.5 else 'bằng'}")
    return {"expected_utility": eu, "ranking": rank, "statements": st}


def build_state(ctx, cands, warnings, *, market_regime=None, views=None, forecast_quality=None,
                pnl_since_rebalance=0.0, policy=POLICY, anonymous=False, analogs=None, version=None):
    """`warnings`: danh sách RuleEvent mềm (hoặc chuỗi). Chỉ phương án `passed_hard_rules` được đưa vào.

    `anonymous` (backtest Jev): bỏ ngày phiên và vốn tuyệt đối, bỏ mã cổ phiếu (tỷ trọng đang giữ → danh sách giảm dần,
    `top5` của phương án → chỉ tỷ trọng) để LLM không nhận ra giai đoạn/mã. `market_regime`/`views` do người gọi dựng phải
    không chứa ngày/mã."""
    cur = current_weights(ctx)
    held = {t: cur[i] for i, t in enumerate(ctx.tickers) if cur[i] > 1e-9}
    metrics = {c.name: c.metrics for c in cands if c.passed_hard_rules}
    state = {
        "session": ctx.as_of.isoformat(),
        "data_freshness": "OK",
        "investor": {"profile": ctx.profile, "lambda": ctx.risk_lambda, "w_max": ctx.w_max, "capital_vnd": ctx.nav},
        "market_regime": market_regime or {},
        "views": views or {},
        "forecast_quality": forecast_quality or {},
        "holdings": {"weights": held, "pnl_since_rebalance": pnl_since_rebalance, "drawdown": -ctx.drawdown},
        "candidates": metrics,
        "rule_warnings": sorted(str(w) for w in warnings),
        "policy": policy,
    }
    if analogs:
        state["analogs"] = analogs
    if version == "v3":
        state["decision_facts"] = decision_facts(cands, ctx.risk_lambda, forecast_quality)
    if anonymous:
        del state["session"], state["investor"]["capital_vnd"]
        state["holdings"]["weights"] = sorted(held.values(), reverse=True)
        state["candidates"] = {n: {**m, "top5": [w for _, w in m["top5"]]} if m.get("top5") else dict(m)
                               for n, m in metrics.items()}
        n_sec = {}
        for t in ctx.tickers:
            n_sec[ctx.sectors.get(t, t)] = n_sec.get(ctx.sectors.get(t, t), 0) + 1
        for m in state["candidates"].values():
            sw = m.get("sector_weights")
            if isinstance(sw, dict):
                m["sector_weights"] = {}
                for k, v in sw.items():
                    k = "Khác" if k in ctx.tickers or n_sec.get(k, 0) < 2 else k
                    m["sector_weights"][k] = m["sector_weights"].get(k, 0.0) + v
    return clean(state)


V4_KEYS = ("exp_ret_h", "vol_h", "est_cost", "turnover", "cvar95_param", "n_names")


def build_state_v4(ctx, cands, warnings, target, *, market_regime=None, forecast_quality=None, anonymous=False, cost_k=1, **_):
    """State v4: CHỈ dữ kiện của HOLD và `target` (T), không xếp hạng, không phán quyết, không E[U]; Jev phải tự so sánh.

    Có: chế độ thị trường, chất lượng dự báo, cảnh báo luật của HOLD/T/cấp phiên, λ và k (số), chỉ số V4_KEYS của HOLD và T.
    Bỏ: các phương án khác, view, ví dụ tương tự, `policy`. `anonymous`: bỏ ngày và vốn tuyệt đối như `build_state`. `**_` nhận (và bỏ)
    các kwarg khác của `jev_extras` (views, pnl_since_rebalance, analogs)."""
    by = {c.name: c for c in cands if c.passed_hard_rules}
    state = {"session": ctx.as_of.isoformat(), "data_freshness": "OK",
             "investor": {"lambda": ctx.risk_lambda, "cost_amortization_k": cost_k},
             "market_regime": market_regime or {}, "forecast_quality": forecast_quality or {},
             "target": target, "candidates": {n: {k: by[n].metrics.get(k) for k in V4_KEYS} for n in ("HOLD", target)},
             "rule_warnings": sorted(str(w) for w in warnings if getattr(w, "candidate", None) in (None, "HOLD", target))}
    if anonymous:
        del state["session"]
    return clean(state)


def _rotate(criteria, state):
    """Hoán vị tất định thứ tự nhãn theo hash của `state` (giảm thiên lệch vị trí): cùng state →
    cùng thứ tự (cache ổn định); state khác → hoán vị khác."""
    seed = hashlib.sha256(json.dumps(state, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    return dict(sorted(criteria.items(), key=lambda kv: hashlib.sha256(f"{seed}|{kv[0]}".encode()).hexdigest()))


def build_questions(candidate_names, version=None, only_portfolio=False, cfg=None, state=None):
    """Bộ câu hỏi v<version>, criteria của Q_PORTFOLIO lọc theo `candidate_names` (bỏ HOLD).

    v3 + `state`: thứ tự nhãn của Q_PORTFOLIO và Q_ACTION xoay theo hash state (`_rotate`).

    Không còn phương án nào → bỏ Q_PORTFOLIO. `only_portfolio`: chỉ giữ Q_PORTFOLIO (hỏi lại khi thu hẹp tập).
    """
    version = version or get_cfg(cfg)["settings"]["jev"]["questions_version"]
    qs = copy.deepcopy(load_questions(version)["questions"])
    if version == "v4":
        return qs
    crit = {k: v for k, v in qs["Q_PORTFOLIO"]["criteria"].items() if k != "HOLD" and k in candidate_names}
    if crit:
        qs["Q_PORTFOLIO"]["criteria"] = crit
        if version == "v3" and state is not None:
            qs["Q_PORTFOLIO"]["criteria"] = _rotate(crit, state)
            qs["Q_ACTION"]["criteria"] = _rotate(qs["Q_ACTION"]["criteria"], state)
    else:
        del qs["Q_PORTFOLIO"]
    return {"Q_PORTFOLIO": qs["Q_PORTFOLIO"]} if only_portfolio and crit else (None if only_portfolio else qs)
