"""Mốc so sánh cho chất lượng câu trả lời Jev và trần độ tin cậy sau hiệu chỉnh.

Đọc `dss.jev_eval` của run SHADOW (nhãn ex-post đã lưu) và tham số hiệu chỉnh trong
`config/jev_thresholds_calibrated.yaml`; không gọi Jev. Trả lời hai câu hỏi của bảng chất lượng Jev ở báo cáo:
(i) top-1 của Jev so với đoán ngẫu nhiên đúng số phương án khả thi từng mốc và với quy tắc hằng "phương án thắng nhiều nhất
trong mẫu"; (ii) với tham số đã hiệu chỉnh, độ tin cậy lớn nhất mà một câu trả lời có thể đạt là bao nhiêu — nếu trần của Q_ACTION
dưới θ_hi thì Judge không thể PASS ở bất kỳ mốc nào, bất kể Jev trả lời gì.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from app.dss.decision.calibration import calibrate_probs, calibrated_conf

ACTION_CLASSES = ("HOLD", "REDUCE_RISK", "REBALANCE", "REVIEW")
ACTION_LABELS = ("HOLD", "REDUCE_RISK", "REBALANCE")


def load_records(conn, run_id):
    """Bản ghi jev_eval của `run_id` theo ngày (chỉ SELECT, dùng được với kết nối read_only)."""
    return [json.loads(x[0]) for x in conn.execute("SELECT record FROM dss.jev_eval WHERE run_id = ? ORDER BY date", [run_id]).fetchall()]


def feasible(r):
    """Phương án khả thi khác HOLD của mốc (tập lựa chọn của Q_PORTFOLIO)."""
    return [n for n, c in r["cands"].items() if c["passed"] and n != "HOLD"]


def _rate(hits, n):
    return hits / n if n else None


def _pval(hits, n, p0):
    """p-value một phía (nhị thức, H1: tỷ lệ đúng > p0)."""
    return float(binomtest(hits, n, p0, alternative="greater").pvalue) if n else None


def portfolio_baselines(recs):
    """Top-1 Q_PORTFOLIO trên mốc ngoài mẫu so với ba mốc: ngẫu nhiên đều trên phương án khả thi (kỳ vọng = TB 1/K_t), quy tắc hằng
    chọn nhãn thắng nhiều nhất trong mẫu (khi không khả thi ở mốc đó thì tính là sai) và phương án của hệ luật (có thể là HOLD, không
    bao giờ là nhãn). p-value nhị thức một phía của Jev so với ngẫu nhiên dùng p0 = TB 1/K_t."""
    lab = [r for r in recs if r.get("answers") and r.get("label_portfolio") and "Q_PORTFOLIO" in r["answers"] and feasible(r)]
    ins = [r for r in lab if r["in_sample"]]
    oos = [r for r in lab if not r["in_sample"]]
    maj = Counter(r["label_portfolio"] for r in ins).most_common(1)[0][0] if ins else None
    n = len(oos)
    jev = sum(r["answers"]["Q_PORTFOLIO"]["choice"] == r["label_portfolio"] for r in oos)
    p0 = float(np.mean([1 / len(feasible(r)) for r in oos])) if n else None
    return {"n": n, "top1_jev": _rate(jev, n), "random": p0, "p_vs_random": _pval(jev, n, p0) if n else None,
            "majority_label": maj,
            "top1_majority": _rate(sum(maj == r["label_portfolio"] and maj in feasible(r) for r in oos), n),
            "top1_rules": _rate(sum(r["rule_portfolio"] == r["label_portfolio"] for r in oos), n),
            "k_mean": float(np.mean([len(feasible(r)) for r in oos])) if n else None,
            "label_counts": dict(Counter(r["label_portfolio"] for r in oos))}


def action_baselines(recs):
    """Top-1 Q_ACTION trên mốc ngoài mẫu so với đoán đều trên 3 nhãn có thể có và quy tắc hằng chọn nhãn thắng nhiều nhất trong mẫu."""
    lab = [r for r in recs if r.get("answers") and r.get("label_action") and "Q_ACTION" in r["answers"]]
    ins = [r for r in lab if r["in_sample"]]
    oos = [r for r in lab if not r["in_sample"]]
    maj = Counter(r["label_action"] for r in ins).most_common(1)[0][0] if ins else None
    n = len(oos)
    jev = sum(r["answers"]["Q_ACTION"]["choice"] == r["label_action"] for r in oos)
    p0 = 1 / len(ACTION_LABELS)
    return {"n": n, "top1_jev": _rate(jev, n), "random": p0, "p_vs_random": _pval(jev, n, p0) if n else None,
            "majority_label": maj, "top1_majority": _rate(sum(maj == r["label_action"] for r in oos), n),
            "label_counts": dict(Counter(r["label_action"] for r in oos)),
            "choice_counts": dict(Counter(r["answers"]["Q_ACTION"]["choice"] for r in oos))}


def conf_ceiling(pc, k):
    """Độ tin cậy lớn nhất sau hiệu chỉnh p' ∝ (p + ε)^(1/T) trên k lớp: đạt khi câu trả lời dồn toàn bộ xác suất vào một lớp
    (p' tăng theo p của lớp được chọn và giảm theo p các lớp khác)."""
    return float(calibrate_probs(np.eye(k)[0], pc["eps"], pc["T"])[0])


def calibrated_confidences(recs, pc, key):
    """Độ tin cậy đã hiệu chỉnh của đáp án Jev từng mốc (như Judge dùng: chuẩn hoá trên tập lớp hợp lệ của câu hỏi)."""
    q = "Q_PORTFOLIO" if key == "portfolio" else "Q_ACTION"
    out = []
    for r in recs:
        a = (r.get("answers") or {}).get(q)
        if not a or not a.get("probabilities"):
            continue
        classes = feasible(r) if key == "portfolio" else list(ACTION_CLASSES)
        c = calibrated_conf(a["choice"], a["probabilities"], classes, pc)
        if c is not None:
            out.append(c)
    return out


def ceiling_report(recs, th):
    """Trần lý thuyết (one-hot) và độ tin cậy hiệu chỉnh thực tế lớn nhất của Q_ACTION, Q_PORTFOLIO so với θ_hi; `pass_possible`
    = False khi trần Q_ACTION (4 lớp) < θ_hi, vì Judge chỉ PASS khi độ tin cậy Q_ACTION ≥ θ_hi."""
    pc, hi = th["prob_calibration"], th["theta_hi"]
    act_cap = conf_ceiling(pc["action"], len(ACTION_CLASSES))
    port_cap = {k: conf_ceiling(pc["portfolio"], k) for k in (2, 3, 4, 5)}
    act_obs = calibrated_confidences(recs, pc["action"], "action")
    port_obs = calibrated_confidences(recs, pc["portfolio"], "portfolio")
    return {"theta_hi": hi, "action_cap": act_cap, "portfolio_cap": port_cap,
            "action_obs_max": max(act_obs) if act_obs else None, "portfolio_obs_max": max(port_obs) if port_obs else None,
            "n_action_ge_hi": sum(c >= hi for c in act_obs), "n_portfolio_ge_hi": sum(c >= hi for c in port_obs),
            "n_action": len(act_obs), "n_portfolio": len(port_obs), "pass_possible": act_cap >= hi,
            "eps_T": {k: (pc[k]["eps"], pc[k]["T"]) for k in ("action", "portfolio")}}


def _labeled(recs):
    """Bản ghi dùng cho chỉ số (như jev_eval.jev_metrics: có U và ít nhất một phương án qua luật cứng)."""
    return [r for r in recs if r.get("U") and any(c["passed"] for c in r["cands"].values())]


def summarize(recs_by_strategy, th):
    """{chiến lược: {"portfolio": ..., "action": ..., "ceiling": ...}} + khoá "gộp" cho mọi chiến lược."""
    out = {}
    pooled = []
    for s, recs in recs_by_strategy.items():
        lab = _labeled(recs)
        pooled += lab
        out[s] = {"portfolio": portfolio_baselines(lab), "action": action_baselines(lab), "ceiling": ceiling_report(recs, th)}
    out["gộp"] = {"portfolio": portfolio_baselines(pooled), "action": action_baselines(pooled),
                  "ceiling": ceiling_report([r for v in recs_by_strategy.values() for r in v], th)}
    return out

