"""Chỉ số chất lượng quyết định Jev và hiệu chỉnh θ không nhìn trước. Mọi hàm thuần trên `records` (mỗi mốc một dict,
dựng ở `jev_backtest.build_records`); không gọi mạng.

Nhãn ex-post: U_k = lợi suất mua-giữ H phiên sau − chi phí ước tính (est_cost, phương án khác HOLD) − (λ/2)·phương sai
thực hiện (phương sai lợi suất ngày trong cửa sổ × H). Nhãn Q_PORTFOLIO = argmax U trong phương án khả thi khác HOLD;
nhãn Q_ACTION = HOLD nếu HOLD tốt nhất trong mọi phương án khả thi, REDUCE_RISK nếu phương án tốt nhất là MIN_VAR/CONSERVATIVE,
ngược lại REBALANCE (REVIEW không bao giờ là nhãn đúng).
"""
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, ttest_1samp

from app.dss.decision import calibration as C
from app.dss.decision.calibration import calibrate_probs
from app.dss.decision.judge import judge
from app.dss.decision.trade_gate import judge_v4
from app.dss.monitoring.jev_client import JevResult
from app.dss.types import Candidate

LOW_RISK = ("MIN_VAR", "CONSERVATIVE")
STATUSES = ("PASS", "INCONCLUSIVE", "JEV_UNAVAILABLE", "BLOCKED")
GRID_HI = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
GRID_LO = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
GRID_ALERT = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def realized_utilities(weights, prices, lam, est_cost, horizon):
    """weights: {tên: w (n,)}; prices: (H+1 × n) giá điều chỉnh từ mốc t đến t+H (đã ffill); trả ({tên: U}, {tên: lợi suất},
    {tên: mức sụt tối đa trong cửa sổ}). Phần tiền mặt (1 − Σw) lãi 0."""
    P = np.asarray(prices, dtype=float)
    rel = P / np.where(P[0] > 0, P[0], np.nan)
    U, R, DD = {}, {}, {}
    for n, w in weights.items():
        w = np.asarray(w, dtype=float)
        v = (1.0 - w.sum()) + np.nansum(rel * w, axis=1)
        r = v[1:] / v[:-1] - 1.0
        var_h = float(np.var(r, ddof=1)) * horizon if len(r) > 1 else 0.0
        R[n], DD[n] = float(v[-1] - 1.0), float(v.min() / v[0] - 1.0)
        U[n] = R[n] - (0.0 if n == "HOLD" else float(est_cost.get(n, 0.0))) - lam / 2 * var_h
    return U, R, DD


def make_labels(U, passed):
    """(nhãn Q_PORTFOLIO, nhãn Q_ACTION) từ U của các phương án; None nếu không có phương án khả thi tương ứng."""
    feas = [n for n in U if passed.get(n)]
    non_hold = [n for n in feas if n != "HOLD"]
    if not feas:
        return None, None
    best = max(feas, key=lambda n: U[n])
    pf = max(non_hold, key=lambda n: U[n]) if non_hold else None
    act = "HOLD" if best == "HOLD" else ("REDUCE_RISK" if best in LOW_RISK else "REBALANCE")
    return pf, act


def raw_portfolio(answers, rule_pf):
    """Quyết định thô của Jev (chưa qua ngưỡng): HOLD nếu Q_ACTION = HOLD, REVIEW → hệ luật, ngược lại phương án Q_PORTFOLIO."""
    act = answers["Q_ACTION"]["choice"]
    if act == "HOLD":
        return "HOLD"
    if act == "REVIEW":
        return rule_pf
    return answers.get("Q_PORTFOLIO", {}).get("choice", rule_pf)


def _probs(a, classes):
    p = np.array([float((a.get("probabilities") or {}).get(c, 0.0)) for c in classes])
    return p / p.sum() if p.sum() > 0 else p


def _classes(r, key):
    """Tập lớp của câu hỏi: mọi lớp có thể (phương án khả thi khác HOLD / 4 giá trị Q_ACTION) + khoá xác suất + nhãn, để lớp vắng
    mặt có p = 0 thay vì loại mốc chọn sai khỏi Brier."""
    q = "Q_PORTFOLIO" if key == "portfolio" else "Q_ACTION"
    base = ([n for n, c in r["cands"].items() if c["passed"] and n != "HOLD"] if key == "portfolio"
            else ["HOLD", "REDUCE_RISK", "REBALANCE", "REVIEW"])
    label = r["label_portfolio" if key == "portfolio" else "label_action"]
    return list(dict.fromkeys([*base, *(r["answers"][q].get("probabilities") or {}), label]))


def recal_answer(a, classes, pc):
    """Bản sao câu trả lời với `probabilities` đã hiệu chỉnh (ε, T trong `pc`) và `confidence` := p'[choice]; không có pc/xác suất → nguyên văn."""
    p = a.get("probabilities")
    if not pc or not p:
        return a
    cl = list(dict.fromkeys([*classes, *p, a["choice"]]))
    q = calibrate_probs([float(p.get(c, 0.0)) for c in cl], pc["eps"], pc["T"])
    return {**a, "probabilities": dict(zip(cl, map(float, q), strict=True)), "confidence": float(q[cl.index(a["choice"])])}


def brier(items):
    """items: list (answer dict, nhãn, danh sách lớp). Brier đa lớp trung bình Σ_k (p_k − y_k)²; p chuẩn hoá về tổng 1."""
    vals = [float(np.sum((_probs(a, cl) - np.array([c == y for c in cl], dtype=float)) ** 2))
            for a, y, cl in items if a.get("probabilities") and y in cl]
    return float(np.mean(vals)) if vals else None


def log_loss(items, eps=1e-15):
    """items như `brier`. Cross-entropy đa lớp trung bình −ln p(nhãn đúng), p chuẩn hoá như `_probs` (lớp thiếu → 0 → clip eps).
    Trả (log loss, số mốc, số mốc bị clip); không có mốc → (None, 0, 0)."""
    p = [float(_probs(a, cl)[cl.index(y)]) for a, y, cl in items if a.get("probabilities") and y in cl]
    return (float(np.mean(-np.log(np.maximum(p, eps)))) if p else None), len(p), int(sum(x < eps for x in p))


def confidence(a):
    """Độ tin cậy của một câu trả lời = xác suất của nhãn được chọn (p[choice], định nghĩa conf trong ECE ở chương 2);
    thiếu thì xác suất lớn nhất; chỉ khi không có `probabilities` mới dùng `confidence` (của Jev là độ tập trung, phụ thuộc K)."""
    p = a.get("probabilities") or {}
    if a.get("choice") in p:
        return float(p[a["choice"]])
    if p:
        return float(max(p.values()))
    c = a.get("confidence")
    return float(c) if c is not None else None


def _conf(a):
    """Độ tin cậy dùng cho ECE; ngoài [0, 1] (hoặc không phải số hữu hạn) → None (loại, không tính vào mẫu số)."""
    c = confidence(a)
    return c if c is not None and np.isfinite(c) and 0.0 <= c <= 1.0 else None


def reliability(conf, correct, bins=10):
    """(ECE, danh sách bin (độ tin cậy TB, độ chính xác, n)) — ECE = Σ n_b/n·|acc_b − conf_b|, bin đều trên [0, 1]."""
    c, y = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    if not len(c):
        return None, []
    b = np.minimum((c * bins).astype(int), bins - 1)
    out, ece = [], 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            out.append((float(c[m].mean()), float(y[m].mean()), int(m.sum())))
            ece += m.sum() / len(c) * abs(y[m].mean() - c[m].mean())
    return float(ece), out


def _mean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def _u(r, name):
    return r["U"].get(name) if name else None


def _d(x, y):
    return None if x is None or y is None else x - y


def simulate_decision(r, th):
    """Judge chạy lại offline trên câu trả lời đã lưu với ngưỡng `th`: (status, portfolio). Hỏi lại Q_PORTFOLIO (θ_lo) chỉ có
    khi lần SHADOW đã hỏi đúng tập thu hẹp đó; không có → JEV_UNAVAILABLE → hệ luật."""
    if r["status"] == "BLOCKED":
        return "BLOCKED", r["rule_portfolio"]
    if r["answers"] is None:
        return "JEV_UNAVAILABLE", r["rule_portfolio"]
    cands = [Candidate(n, np.zeros(1), {"vol_h": c["vol_h"]}, c["passed"]) for n, c in r["cands"].items()]

    def reask(allowed):
        if r.get("reask") is not None:
            return JevResult("OK", r["reask"])
        return None

    v = judge(False, JevResult("OK", r["answers"]), cands, th, reask)
    return v.status, (v.portfolio if v.status == "PASS" else r["rule_portfolio"])


def jev_metrics(recs, th=None, decision="actual", cal=None):
    """Chỉ số Jev trên một tập mốc. decision: 'actual' (quyết định thật của run: status/portfolio) hoặc 'sim' (chạy lại Judge với
    `th`). `cal` = `prob_calibration` ({'portfolio': {eps, T}, 'action': {...}}; mặc định lấy từ `th`) → thêm khoá `*_cal` (Brier, log loss,
    ECE trên xác suất đã hiệu chỉnh). Khoá `brier`, `ece`, `top1_*`, `regret`, `value_added_vs_rules` khớp metrics.JEV_KEYS."""
    cal = cal or (th or {}).get("prob_calibration")
    labeled = [r for r in recs if r["U"] and any(c["passed"] for c in r["cands"].values())]
    if decision == "sim":
        for r in recs:
            r["sim_status"], r["sim_portfolio"] = simulate_decision(r, th)
        stat = [r["sim_status"] for r in recs]
        pf = {id(r): r["sim_portfolio"] for r in recs}
    else:
        stat = [r["status"] for r in recs]
        pf = {id(r): r["portfolio"] for r in recs}
    n = len(recs)
    out = {"n_moc": n, "n_labeled": len(labeled)}
    for s in STATUSES:
        out[f"rate_{s}"] = sum(x == s for x in stat) / n if n else None
    ans = [r for r in labeled if r["answers"] is not None]
    port = [r for r in ans if r["label_portfolio"] and "Q_PORTFOLIO" in r["answers"]]
    act = [r for r in ans if r["label_action"]]
    out["n_answered"] = len([r for r in recs if r["answers"] is not None])
    out["top1_portfolio"] = _mean([r["answers"]["Q_PORTFOLIO"]["choice"] == r["label_portfolio"] for r in port])
    out["top1_action"] = _mean([r["answers"]["Q_ACTION"]["choice"] == r["label_action"] for r in act])
    out["regret_portfolio"] = _mean([_d(max(r["U"][n_] for n_ in r["U"] if r["cands"][n_]["passed"] and n_ != "HOLD"),
                                        _u(r, r["answers"]["Q_PORTFOLIO"]["choice"])) for r in port])
    best = {id(r): max(r["U"][n_] for n_ in r["U"] if r["cands"][n_]["passed"]) for r in labeled}
    out["regret_rules"] = _mean([_d(best[id(r)], _u(r, r["rule_portfolio"])) for r in labeled])
    out["regret_jev_raw"] = _mean([_d(best[id(r)], _u(r, raw_portfolio(r["answers"], r["rule_portfolio"]))) for r in ans])
    out["regret"] = _mean([_d(best[id(r)], _u(r, pf[id(r)])) for r in labeled])
    out["value_added_raw"] = _mean([_d(_u(r, raw_portfolio(r["answers"], r["rule_portfolio"])), _u(r, r["rule_portfolio"]))
                                    for r in ans])
    out["value_added_vs_rules"] = _mean([_d(_u(r, pf[id(r)]), _u(r, r["rule_portfolio"])) for r in labeled])
    pooled_c, pooled_y, pooled_cal = [], [], []
    n_ll = n_clip = 0
    for key, rows, lab in (("portfolio", port, "label_portfolio"), ("action", act, "label_action")):
        items = [(r["answers"]["Q_PORTFOLIO" if key == "portfolio" else "Q_ACTION"], r[lab],
                  _classes(r, key))
                 for r in rows]
        out[f"brier_{key}"] = brier(items)
        out[f"log_loss_{key}"], n_k, c_k = log_loss(items)
        n_ll, n_clip = n_ll + n_k, n_clip + c_k
        cc = [(_conf(a), a["choice"] == y) for a, y, _ in items if _conf(a) is not None]
        out[f"ece_{key}"], out[f"bins_{key}"] = reliability([c for c, _ in cc], [y for _, y in cc])
        pooled_c += [c for c, _ in cc]
        pooled_y += [y for _, y in cc]
        if cal and cal.get(key):
            ic = [(recal_answer(a, cl, cal[key]), y, cl) for a, y, cl in items]
            out[f"brier_{key}_cal"] = brier(ic)
            out[f"log_loss_{key}_cal"] = log_loss(ic)[0]
            cc2 = [(_conf(a), a["choice"] == y) for a, y, _ in ic if _conf(a) is not None]
            out[f"ece_{key}_cal"], out[f"bins_{key}_cal"] = reliability([c for c, _ in cc2], [y for _, y in cc2])
            pooled_cal += cc2
    out["brier"] = _mean([out["brier_portfolio"], out["brier_action"]])
    out["log_loss_clipped_share"] = n_clip / n_ll if n_ll else None
    out["log_loss_portfolio_uniform"] = _mean([np.log(max(sum(c["passed"] for n_, c in r["cands"].items() if n_ != "HOLD"), 1))
                                               for r in port if r["answers"]["Q_PORTFOLIO"].get("probabilities")
                                               and r["label_portfolio"] in _classes(r, "portfolio")])
    out["ece"] = reliability(pooled_c, pooled_y)[0]
    if cal:
        out["brier_cal"] = _mean([out.get("brier_portfolio_cal"), out.get("brier_action_cal")])
        out["ece_cal"] = reliability([c for c, _ in pooled_cal], [y for _, y in pooled_cal])[0]
    rk = [(r["answers"]["Q_RISK"]["score"], r["realized_vol"]) for r in ans if r.get("realized_vol") is not None]
    out["q_risk_spearman"] = float(spearmanr(*zip(*rk))[0]) if len(rk) >= 5 and len({x for x, _ in rk}) > 1 else None
    out["n_q_risk"] = len(rk)
    return out


def calibrate(recs, th0, max_inconclusive=0.25):
    """Chọn (θ_hi, θ_lo, θ_alert) trên các mốc hiệu chỉnh `recs`, không dùng dữ liệu ngoài `recs`.

    θ_hi: lưới GRID_HI, chạy lại Judge (θ_lo giữ như lúc SHADOW), chọn regret quyết định thấp nhất với tỷ lệ INCONCLUSIVE ≤
    max_inconclusive (không ô nào thoả → chọn regret thấp nhất, ghi `constraint_met` = False); hoà → gần mặc định.
    θ_lo, θ_alert: Brier của dự báo nhị phân hoá (= tỷ lệ sai) so với nhãn ex-post (xem `jev_backtest.build_records`).
    `th0` có `prob_calibration` thì Judge chạy lại trên xác suất ĐÃ hiệu chỉnh (θ_hi tune trên p')."""
    rows = []
    for hi in GRID_HI:
        m = jev_metrics(recs, {**th0, "theta_hi": hi}, "sim")
        rows.append({"theta_hi": hi, "regret": m["regret"], "rate_INCONCLUSIVE": m["rate_INCONCLUSIVE"],
                     "rate_PASS": m["rate_PASS"], "value_added": m["value_added_vs_rules"]})
    ok = [r for r in rows if r["regret"] is not None and r["rate_INCONCLUSIVE"] <= max_inconclusive]
    pool = ok or [r for r in rows if r["regret"] is not None]
    hi_best = min(pool, key=lambda r: (round(r["regret"], 12), abs(r["theta_hi"] - th0["theta_hi"])))["theta_hi"] if pool else th0["theta_hi"]

    def binarized(key, label, grid, default, below):
        pts = [(r["answers"][key]["noul"], r[label]) for r in recs if r["answers"] is not None and r.get(label) is not None]
        tab = []
        for g in grid:
            pred = [(x <= g) if below else (x >= g) for x, _ in pts]
            tab.append({"theta": g, "brier_binary": float(np.mean([p != bool(y) for p, (_, y) in zip(pred, pts, strict=True)]))
                        if pts else None})
        best = min((t for t in tab if t["brier_binary"] is not None), key=lambda t: (t["brier_binary"], abs(t["theta"] - default)),
                   default=None)
        return (best["theta"] if best else default), tab, len(pts)

    lo, tab_lo, n_lo = binarized("Q_VIEW_TRUST", "label_untrusted", GRID_LO, th0["theta_lo"], True)
    al, tab_al, n_al = binarized("Q_ALERT", "label_alert", GRID_ALERT, th0["theta_alert"], False)
    lo = min(lo, hi_best)
    return {"thresholds": {"theta_hi": hi_best, "theta_lo": lo, "theta_alert": al}, "prob_calibration": th0.get("prob_calibration"),
            "constraint_met": bool(ok), "grid_hi": rows, "grid_lo": tab_lo, "grid_alert": tab_al,
            "n_moc": len(recs), "n_lo": n_lo, "n_alert": n_al}


GRID_HI_V4 = (0.6, 0.7, 0.8)
GRID_LO_V4 = (0.2, 0.3, 0.4)
MIN_COVERAGE = 0.30
ALTS = ("rules", "random", "hold", "trade", "argmax_eu")


def label_trade(U, target):
    """1 nếu U thực hiện của T > U thực hiện của HOLD (cùng `realized_utilities` như v3); không có T/U → None."""
    return int(U[target] > U["HOLD"]) if U and target in U and "HOLD" in U else None


def trade_p(r):
    """p thô Q_TRADE.noul của mốc; không hỏi/lỗi → None."""
    a = (r.get("answers") or {}).get("Q_TRADE")
    return float(a["noul"]) if isinstance(a, dict) and isinstance(a.get("noul"), (int, float)) else None


def gate_v4(r, th):
    """(status, portfolio) của cổng v4 chạy lại offline trên bản ghi `r` với ngưỡng `th` (xem `trade_gate.judge_v4`)."""
    if r["status"] == "BLOCKED":
        return "BLOCKED", r["rule_portfolio"]
    if r.get("target") is None:
        return "INCONCLUSIVE", r["rule_portfolio"]
    if r["answers"] is None:
        return "JEV_UNAVAILABLE", r["rule_portfolio"]
    v = judge_v4(JevResult("OK", r["answers"]), r["target"], th)
    return v.status, (v.portfolio if v.status == "PASS" else r["rule_portfolio"])


def _alts(r):
    """U của các mốc so sánh tại mốc `r`. Không có quyết định giao dịch (T None) → mọi mốc so sánh = hệ luật. Ngẫu nhiên = trung bình
    U(HOLD), U(T) (kỳ vọng của đồng xu chọn giữa hai phương án)."""
    rule, t = _u(r, r["rule_portfolio"]), r.get("target")
    if t is None:
        return dict.fromkeys(ALTS, rule)
    h, ut = _u(r, "HOLD"), _u(r, t)
    eu = _u(r, r.get("argmax_eu"))
    return {"rules": rule, "random": 0.5 * (h + ut), "hold": h, "trade": ut, "argmax_eu": rule if eu is None else eu}


def paired_u(recs, th):
    """Các cột cùng thứ tự trên mốc có nhãn: U của cổng ('gate') và của mốc so sánh `ALTS`, kèm 'status' của cổng.
    `th` None → quyết định thật của run (`portfolio`, `status`) thay cho cổng chạy lại."""
    cols = {k: [] for k in ("gate", "status", *ALTS)}
    for r in recs:
        if not r["U"] or _u(r, r["rule_portfolio"]) is None:
            continue
        s, pf = gate_v4(r, th) if th is not None else (r["status"], r["portfolio"])
        g = _u(r, pf)
        if g is None:
            continue
        cols["gate"].append(g)
        cols["status"].append(s)
        for k, v in _alts(r).items():
            cols[k].append(v)
    return cols


def _t_pos(d, alpha=0.05, min_n=10):
    """Kiểm định TB d > 0 (t cặp một phía): {admitted, n, stat = TB d, p}; < min_n mốc hoặc d hằng → không cấp quyền."""
    n = len(d)
    if n < min_n or np.std(d) == 0:
        return {"admitted": False, "n": n, "stat": float(np.mean(d)) if n else None, "p": None}
    m = float(np.mean(d))
    p = float(ttest_1samp(d, 0.0, alternative="greater").pvalue)
    return {"admitted": bool(m > 0 and p < alpha), "n": n, "stat": m, "p": p}


def calibrate_trade(recs):
    """Hiệu chỉnh v4 CHỈ trên bản ghi SHADOW trong mẫu (in_sample): binning p rồi chọn (θ_hi, θ_lo) trên lưới 3×3 tối đa TB[U(cổng) −
    U(luật)] với độ phủ (tỷ lệ PASS trên mốc có nhãn) ≥ 30%; không ô nào đạt → θ = None (cổng không bao giờ nhận). Kiểm định năng lực
    (`competence`: TB d > 0, p < 0,05 trong mẫu); không đạt → `v4_admitted` False (cổng không có quyền)."""
    recs = [r for r in recs if r["in_sample"]]
    lab = [r for r in recs if trade_p(r) is not None and r.get("label_trade") is not None]
    bins = C.fit_bins([trade_p(r) for r in lab], [r["label_trade"] for r in lab])
    rows = []
    for hi in GRID_HI_V4:
        for lo in GRID_LO_V4:
            c = paired_u(recs, {"theta_hi": hi, "theta_lo": lo, "v4_bins": bins})
            d = np.array(c["gate"]) - np.array(c["rules"])
            rows.append({"theta_hi": hi, "theta_lo": lo, "n": len(d), "mean_d": float(d.mean()) if len(d) else None,
                         "coverage": float(np.mean([s == "PASS" for s in c["status"]])) if len(d) else 0.0})
    ok = [x for x in rows if bins and x["mean_d"] is not None and x["coverage"] >= MIN_COVERAGE]
    best = max(ok, key=lambda x: (round(x["mean_d"], 12), x["coverage"])) if ok else None
    comp = {"admitted": False, "n": 0, "stat": None, "p": None}
    if best:
        c = paired_u(recs, {"theta_hi": best["theta_hi"], "theta_lo": best["theta_lo"], "v4_bins": bins})
        comp = _t_pos(np.array(c["gate"]) - np.array(c["rules"]))
    return {"thresholds": {"theta_hi": best["theta_hi"] if best else None, "theta_lo": best["theta_lo"] if best else None},
            "v4_bins": bins, "v4_admitted": comp["admitted"], "competence": comp, "constraint_met": bool(best), "grid": rows,
            "n_moc": len(recs), "n_labeled": len(lab)}


def trade_metrics(recs, th=None):
    """Chỉ số v4 trên `recs`. `th` None → quyết định thật của run; có `th` → cổng chạy lại với th (kể cả `v4_bins`, `v4_admitted`).

    Khoá: n_moc, rate_<status>, n_asked, brier (p_cal), brier_raw, brier_base (tỷ lệ nền trong mẫu, cần `v4_bins`), ece (3 bin, so p_cal với
    tần suất thật trong bin của p thô), auc/auc_p (p_cal vs nhãn), coverage (= rate_PASS), u_accepted/u_rules_accepted (trên mốc PASS),
    u_<gate|ALTS> trung bình trên mốc có nhãn, value_added_vs_rules = u_gate − u_rules."""
    n = len(recs)
    stat = [gate_v4(r, th)[0] if th is not None else r["status"] for r in recs]
    out = {"n_moc": n, **{f"rate_{s}": sum(x == s for x in stat) / n if n else None for s in STATUSES}}
    out["coverage"] = out["rate_PASS"]
    asked = [r for r in recs if trade_p(r) is not None and r.get("label_trade") is not None]
    bins = (th or {}).get("v4_bins")
    p = np.array([trade_p(r) for r in asked])
    pc = np.array([C.apply_bins(x, bins) for x in p])
    y = np.array([r["label_trade"] for r in asked], dtype=float)
    out["n_asked"] = len(asked)
    out.update(brier=None, brier_raw=None, brier_base=None, ece=None, auc=None, auc_p=None)
    if asked:
        out["brier"], out["brier_raw"] = float(np.mean((pc - y) ** 2)), float(np.mean((p - y) ** 2))
        if bins:
            out["brier_base"] = float(np.mean((bins["base_rate"] - y) ** 2))
        b = np.array([C._bin(x) for x in p])
        out["ece"] = float(sum((b == k).sum() / len(b) * abs(y[b == k].mean() - pc[b == k].mean()) for k in range(3) if (b == k).any()))
        if 0 < y.sum() < len(y):
            u, pv = mannwhitneyu(pc[y == 1], pc[y == 0], alternative="greater")
            out["auc"], out["auc_p"] = float(u) / (y.sum() * (len(y) - y.sum())), float(pv)
    c = paired_u(recs, th)
    acc = [i for i, s in enumerate(c["status"]) if s == "PASS"]
    out["u_accepted"] = _mean([c["gate"][i] for i in acc])
    out["u_rules_accepted"] = _mean([c["rules"][i] for i in acc])
    for k in ("gate", *ALTS):
        out[f"u_{k}"] = _mean(c[k])
    out["value_added_vs_rules"] = _d(out["u_gate"], out["u_rules"])
    return out
