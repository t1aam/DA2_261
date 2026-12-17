"""Báo cáo Jev v4: tiêu chí K1–K6 đăng ký trước, mỗi tiêu chí ĐẠT / KHÔNG ĐẠT, cho từng chiến lược.

Số lấy từ bản ghi SHADOW `jevS_<stamp>_*` (cổng chạy lại offline với θ/bin từ `config/jev_thresholds_v4.yaml`, fit CHỈ trên mốc ≤ CAL_END);
ENFORCE `jevE_<stamp>_*` chỉ báo quyết định thật của run. Ngoài mẫu (> CAL_END) đánh giá MỘT lần. Không có số MOCK.
"""
import numpy as np
from scipy.stats import t as t_dist
from scipy.stats import ttest_1samp

from app.backtest import jev_backtest as JB
from app.backtest import jev_eval as JE
from app.config import ROOT

REPORT = ROOT / "reports" / "jev_v4_report.md"
NAMES = (("B3", "R_shadow", "J"), ("B4", "R_B4_shadow", "J_B4"))
ALT_LABEL = {"rules": "hệ luật", "random": "ngẫu nhiên (HOLD/T)", "hold": "luôn HOLD", "trade": "luôn T",
             "argmax_eu": "argmax E[U] (code)"}


def _diff(c, alt):
    return np.array(c["gate"]) - np.array(c[alt])


def _p_pos(d):
    """p một phía của TB d > 0 (t cặp); không xác định (n < 2 hoặc d hằng) → None."""
    return float(ttest_1samp(d, 0.0, alternative="greater").pvalue) if len(d) > 1 and np.std(d) > 0 else None


def _lower90(d):
    """Cận dưới của CI 90% hai phía (= cận dưới một phía 95%) của TB d."""
    if len(d) < 2:
        return None
    return float(np.mean(d) - t_dist.ppf(0.95, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d)))


def holm(ps):
    """p đã hiệu chỉnh Holm (None giữ None, coi như 1 khi xếp hạng)."""
    order = sorted(range(len(ps)), key=lambda i: 1.0 if ps[i] is None else ps[i])
    out, run = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, (1.0 if ps[i] is None else ps[i]) * (len(ps) - rank))
        out[i] = None if ps[i] is None else min(run, 1.0)
    return out


def evaluate(recs, th):
    """Số liệu K1–K6 của MỘT chiến lược (trước Holm): `recs` toàn kỳ, `th` ngưỡng v4 (có v4_bins, v4_admitted)."""
    ins, oos = ([r for r in recs if r["in_sample"] == f] for f in (True, False))
    d_in = _diff(JE.paired_u(ins, th), "rules")
    c = JE.paired_u(oos, th)
    m = JE.trade_metrics(oos, th)
    return {"in": JE.trade_metrics(ins, th), "oos": m, "k1_n": len(d_in), "k1_mean": float(np.mean(d_in)) if len(d_in) else None,
            "k1_p": _p_pos(d_in), "d_rules": _diff(c, "rules"), "d_random": _diff(c, "random"),
            "alts": {k: _diff(c, k) for k in ("hold", "trade", "argmax_eu", "rules", "random")}}


def verdicts(res, adj_p):
    """{K: (ĐẠT/KHÔNG ĐẠT, chi tiết)} của một chiến lược; `adj_p` = p Holm của K4."""
    m = res["oos"]
    ok = lambda b: "ĐẠT" if b else "KHÔNG ĐẠT"    
    k1 = res["k1_p"] is not None and res["k1_mean"] > 0 and res["k1_p"] < 0.05
    cov = m["coverage"]
    k2 = cov is not None and 0.2 <= cov <= 0.9
    auc, ap, br, bb, ece = m["auc"], m["auc_p"], m["brier"], m["brier_base"], m["ece"]
    k3 = all(x is not None for x in (auc, ap, br, bb, ece)) and auc > 0.5 and ap < 0.05 and br < bb and ece <= 0.10
    k4 = adj_p is not None and m["value_added_vs_rules"] is not None and m["value_added_vs_rules"] > 0 and adj_p < 0.05
    lo5 = _lower90(res["d_random"])
    k5 = lo5 is not None and lo5 > -0.0025
    k6 = len(res["alts"]["argmax_eu"]) > 1
    claim = _p_pos(res["alts"]["argmax_eu"])
    beats = claim is not None and float(np.mean(res["alts"]["argmax_eu"])) > 0 and claim < 0.05
    return {"K1": (ok(k1), f"TB d trong mẫu = {_f(res['k1_mean'])} (n={res['k1_n']}, p={_g(res['k1_p'])})"),
            "K2": (ok(k2), f"tỷ lệ PASS ngoài mẫu = {_f(cov, 1)}"),
            "K3": (ok(k3), f"AUC = {_g(auc)} (p={_g(ap)}); Brier(p_cal) = {_g(br)} vs Brier(tỷ lệ nền) = {_g(bb)}; ECE = {_g(ece)}"),
            "K4": (ok(k4), f"TB[U(cổng) − U(luật)] = {_f(m['value_added_vs_rules'])}, p Holm = {_g(adj_p)}"),
            "K5": (ok(k5), f"cận dưới CI90 của TB[U(cổng) − U(ngẫu nhiên)] = {_f(lo5)} (ngưỡng −0,25%)"),
            "K6": (ok(k6), "so với luôn HOLD / luôn T / argmax E[U] ở bảng dưới; "
                   + ("CÓ THỂ nói Jev thêm giá trị ngoài code (cổng > argmax E[U], p < 0,05)" if beats
                      else "KHÔNG được nói Jev thêm giá trị ngoài code (cổng không > argmax E[U] với p < 0,05)"))}


def _f(x, nd=2):
    return "n/a" if x is None else f"{x * 100:+.{nd}f}%" if nd == 2 else f"{x * 100:.{nd}f}%"


def _g(x):
    return "n/a" if x is None else f"{x:.3f}"


def _grid(cal):
    rows = ["| θ_hi | θ_lo | độ phủ | TB[U(cổng) − U(luật)] |", "|---|---|---|---|"]
    rows += [f"| {r['theta_hi']} | {r['theta_lo']} | {_f(r['coverage'], 1)} | {_f(r['mean_d'])} |" for r in cal["grid"]]
    return rows


def _alt_table(res):
    rows = ["| mốc so sánh | TB U mốc | TB[U(cổng) − U(mốc)] | p một phía |", "|---|---|---|---|"]
    m = res["oos"]
    key = {"rules": "u_rules", "random": "u_random", "hold": "u_hold", "trade": "u_trade", "argmax_eu": "u_argmax_eu"}
    for k, d in res["alts"].items():
        rows.append(f"| {ALT_LABEL[k]} | {_f(m[key[k]])} | {_f(float(np.mean(d))) if len(d) else 'n/a'} | {_g(_p_pos(d)) if len(d) else 'n/a'} |")
    return rows


def build(conn, stamp, th, cal, path=REPORT):
    """Viết `reports/jev_v4_report.md` từ bản ghi SHADOW/ENFORCE của `stamp`, ngưỡng `th` và khối `calibration` (`cal`) của file v4."""
    res, enf = {}, {}
    for name, shadow, enforce in NAMES:
        res[name] = evaluate(JB.load_records(conn, f"jevS_{stamp}_{shadow}"), th)
        enf[name] = JB.load_records(conn, f"jevE_{stamp}_{enforce}")
    adj = dict(zip(res, holm([_p_pos(r["d_rules"]) for r in res.values()]), strict=True))
    bins = th["v4_bins"]
    L = [f"# Jev v4: noul hành động nhị phân + binning + Chow hai ngưỡng (stamp `{stamp}`)", "",
         ("Số thật từ run SHADOW/ENFORCE (không có MOCK). Thiết kế v4 quyết định SAU khi xem kết quả ngoài mẫu của v1–v3 (A98): phần ≥ 2022 chỉ là "
          "'ngoài mẫu giả' về mặt thiết kế; Jev có thể đã thấy giai đoạn này khi huấn luyện."), "",
         "## Hiệu chỉnh trong mẫu (≤ 2021-12-31)", "",
         (f"- bin [0;0,3) [0,3;0,7) [0,7;1]: n = {bins['n'] if bins else 'n/a'}, p hiệu chỉnh = "
          f"{[round(x, 3) for x in bins['p']] if bins else 'n/a'}, tỷ lệ nền = {_g(bins['base_rate']) if bins else 'n/a'}"),
         f"- θ chọn: hi = {th.get('theta_hi')}, lo = {th.get('theta_lo')} (ràng buộc độ phủ ≥ 30% thoả: {cal['constraint_met']})",
         f"- năng lực A90 (TB d > 0, p < 0,05): {cal['competence']} → cổng {'có' if th.get('v4_admitted') else 'KHÔNG có'} quyền", ""]
    L += _grid(cal) + [""]
    for name, r in res.items():
        L += [f"## {name}: tiêu chí ngoài mẫu (> 2021-12-31), n = {r['oos']['n_moc']} mốc, {r['oos']['n_asked']} mốc có nhãn và có câu trả lời", "",
              "| ID | kết quả | chi tiết |", "|---|---|---|"]
        L += [f"| {k} | **{v[0]}** | {v[1]} |" for k, v in verdicts(r, adj[name]).items()]
        L += ["", (f"U trung bình ngoài mẫu: cổng {_f(r['oos']['u_gate'])}; mốc PASS: cổng {_f(r['oos']['u_accepted'])} vs luật "
                   f"{_f(r['oos']['u_rules_accepted'])}."), ""] + _alt_table(r) + [""]
    L += ["## Quyết định thật của run ENFORCE (đường đi riêng, không dùng cho K1–K6)", "",
          "| chiến lược | n mốc | PASS | INCONCLUSIVE | JEV_UNAVAILABLE | TB[U − U(luật)] ngoài mẫu |", "|---|---|---|---|---|---|"]
    for name, recs in enf.items():
        m = JE.trade_metrics([r for r in recs if not r["in_sample"]])
        L.append(f"| {name} | {m['n_moc']} | {_f(m['rate_PASS'], 1)} | {_f(m['rate_INCONCLUSIVE'], 1)} | "
                 f"{_f(m['rate_JEV_UNAVAILABLE'], 1)} | {_f(m['value_added_vs_rules'])} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
