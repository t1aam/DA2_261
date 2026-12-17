"""Báo cáo hiệu chỉnh + DSS-Jev (reports/calibration_report.md, figures/jev_reliability.png, sheet `jev*` của metrics.xlsx).
Mọi số đọc từ DuckDB (`dss.jev_eval`, `dss.jev_calls`, `dss.backtest_*`) và file θ đã hiệu chỉnh; không số nào ghi tay."""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from openpyxl import load_workbook

from app.backtest import experiments as E
from app.backtest import jev_backtest as JB
from app.backtest import jev_eval as JE
from app.config import ROOT
from app.dss.decision import calibration as C

OOS = "ngoài mẫu 2022–nay"
PER = {"trong mẫu 2018–2021": ("2018-01-01", JB.CAL_END), OOS: ("2022-01-01", "2100-01-01")}
NAMES = {"R_shadow": "R (SHADOW, B3)", "R_B4_shadow": "R_B4 (SHADOW, B4)", "J": "DSS-Jev(B3) ENFORCE", "J_B4": "DSS-Jev(B4) ENFORCE"}
RAW_KEYS = ("n_moc", "n_labeled", "top1_portfolio", "top1_action", "regret_portfolio", "regret_jev_raw", "regret_rules",
            "value_added_raw", "brier_portfolio", "brier_action", "brier", "log_loss_portfolio", "log_loss_action",
            "log_loss_portfolio_uniform", "log_loss_clipped_share", "ece_portfolio", "ece_action", "ece", "q_risk_spearman",
            "log_loss_portfolio_cal", "log_loss_action_cal", "brier_cal", "ece_cal")
DEC_KEYS = ("rate_PASS", "rate_INCONCLUSIVE", "rate_JEV_UNAVAILABLE", "rate_BLOCKED", "regret", "value_added_vs_rules")


def f(x, pct=False):
    """Định dạng một ô bảng (None/NaN → '–', `pct` → phần trăm)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, str):
        return x
    return f"{x:.1%}" if pct else (f"{x:,.4g}" if isinstance(x, float) else str(x))


def md_table(rows, cols, pct=()):
    """Bảng markdown từ dict hàng → dict cột; các cột `pct` và `rate_*` hiển thị phần trăm."""
    head = "| " + " | ".join(["", *cols]) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    return head + "".join(f"| {k} | " + " | ".join(f(v.get(c), c in pct or c.startswith("rate_")) for c in cols) + " |\n"
                          for k, v in rows.items())


def reliability_figure(shadow_recs, path):
    """Biểu đồ tin cậy (SHADOW, gộp hai chiến lược): độ chính xác theo độ tin cậy, tách trong mẫu / ngoài mẫu."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for a, key, title in zip(ax, ("portfolio", "action"), ("Q_PORTFOLIO", "Q_ACTION"), strict=True):
        a.plot([0, 1], [0, 1], "k--", lw=1)
        for lab, rs, col in (("trong mẫu", [r for r in shadow_recs if r["in_sample"]], "tab:blue"),
                             ("ngoài mẫu", [r for r in shadow_recs if not r["in_sample"]], "tab:red")):
            m = JE.jev_metrics(rs)
            b = m[f"bins_{key}"]
            if b:
                a.plot([x[0] for x in b], [x[1] for x in b], "o-", color=col, label=f"{lab} (ECE {f(m[f'ece_{key}'])}, n={sum(x[2] for x in b)})")
        a.set_title(title)
        a.set_xlabel("độ tin cậy Jev (confidence)")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.legend(fontsize=7)
    ax[0].set_ylabel("tỷ lệ đúng top-1 so với nhãn ex-post")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def calibration_figure(shadow_recs, pc, path):
    """Biểu đồ tin cậy ngoài mẫu trước/sau hiệu chỉnh xác suất `pc` (SHADOW, gộp hai chiến lược)."""
    oos = [r for r in shadow_recs if not r["in_sample"]]
    m = JE.jev_metrics(oos, None, "actual", pc)
    C.reliability_figure({t: {"before": m[f"bins_{k}"], "after": m.get(f"bins_{k}_cal"), "ece_before": m[f"ece_{k}"],
                              "ece_after": m.get(f"ece_{k}_cal")} for k, t in (("portfolio", "Q_PORTFOLIO"), ("action", "Q_ACTION"))}, path)


def raw_lines(recs, raw):
    """Câu đọc SHADOW: top-1 so với ngẫu nhiên đều, giá trị gia tăng thô và ECE theo giai đoạn."""
    out = []
    for s in raw:
        for sp, lab in (("in", "trong mẫu"), ("oos", "ngoài mẫu")):
            rs = [r for r in recs[s] if r["in_sample"] == (sp == "in") and r["answers"] is not None and r["label_portfolio"]
                  and "Q_PORTFOLIO" in r["answers"]]
            chance = sum(1 / max(sum(c["passed"] for n, c in r["cands"].items() if n != "HOLD"), 1) for r in rs) / max(len(rs), 1)
            m = raw[s][sp]
            out.append(f"- {NAMES[s]}, {lab}: top-1 Q_PORTFOLIO {f(m['top1_portfolio'], True)} (chọn ngẫu nhiên đều ≈ {chance:.1%}), top-1 Q_ACTION "
                       f"{f(m['top1_action'], True)}; giá trị gia tăng thô so với hệ luật {f(m['value_added_raw'])} (U trung bình mỗi mốc; <0 = Jev thô kém hơn "
                       f"hệ luật); ECE {f(m['ece'])}, Brier {f(m['brier'])}.")
    return out


def verdict_lines(perf, jev):
    """Câu đọc kết quả tính từ số liệu: Sharpe/lợi suất của DSS-Jev so với hệ luật cùng mô hình, theo giai đoạn."""
    out = []
    for r, j in (("R", "J"), ("R_B4", "J_B4")):
        for p in (*PER, "toàn kỳ"):
            a, b = perf.get((p, r)), perf.get((p, j))
            if a is None or b is None:
                continue
            d = b["sharpe"] - a["sharpe"]
            out.append(f"- {p}: Sharpe {j} {b['sharpe']:.3f} vs {r} {a['sharpe']:.3f} (Δ {d:+.3f}), lợi suất năm {b['ann_return']:.1%} vs "
                       f"{a['ann_return']:.1%}, MDD {b['mdd']:.1%} vs {a['mdd']:.1%} → "
                       + ("DSS-Jev " + ("hơn" if d > 0 else "KHÔNG hơn") + " hệ luật theo Sharpe." if p == OOS else
                          "giai đoạn dùng để hiệu chỉnh θ (θ đã nhìn nhãn ex-post), KHÔNG kết luận hơn/kém."))
    return out


def enforce_estimate(recs, th0, th):
    """Ước tính (KHÔNG phải số đo) số request ENFORCE cần: từ mốc đầu tiên quyết định (Judge chạy lại với θ hiệu chỉnh) khác hệ luật,
    danh mục lệch nên state mới ở mọi mốc sau; mỗi mốc ≈ số request/mốc của SHADOW."""
    parts = []
    for s in ("R_shadow", "R_B4_shadow"):
        r = recs[s]
        dec = [JE.simulate_decision(x, {**th0, **th})[1] != x["rule_portfolio"] for x in r]
        first = dec.index(True) if True in dec else len(r)
        per = sum(1 + (x["reask"] is not None) for x in r) / len(r)
        parts.append(f"{s}: lệch hệ luật lần đầu ở mốc {first + 1}/{len(r)} ({sum(dec)} mốc lệch) → ước tính ~{(len(r) - first) * per:.0f} request mới")
    return ("chưa chạy vì vượt trần ~600 request tổng đã đặt (SHADOW đã dùng hết phần lớn); " + "; ".join(parts)
            + "; cần người dùng duyệt thêm request (xem `PROGRESS.md`).")


def build(conn, stamp, out=None):
    """Sinh calibration_report.md + hình + trả dict số liệu; `stamp` nhận diện bộ run jevS_/jevE_."""
    out = out or ROOT / "reports"
    th, meta = JB.load_thresholds()
    th0 = JB.jev_settings()["jev"]["thresholds"]
    rid = {s: f"jevS_{stamp}_{s}" for _, s, _ in JB.PAIRS} | {e: f"jevE_{stamp}_{e}" for _, _, e in JB.PAIRS}
    recs = {s: JB.load_records(conn, r) for s, r in rid.items()}
    shadow = [r for s in ("R_shadow", "R_B4_shadow") for r in recs[s]]
    pc = th.get("prob_calibration")
    cal = JE.calibrate([r for r in shadow if r["in_sample"]], {**th0, "prob_calibration": pc} if pc else th0)
    n_moc = {s: len(recs[s]) for s in recs}
    ops = {s: JB.call_stats(conn, rid[s], n_moc[s]) for s in rid if recs[s]}
    reliability_figure(shadow, out / "figures" / "jev_reliability.png")

    raw = {s: JB.split_metrics(recs[s], cal=pc) for s in ("R_shadow", "R_B4_shadow")}
    if pc:
        calibration_figure(shadow, pc, out / "figures" / "calib_jev_reliability.png")
    sim = {s: JB.split_metrics(recs[s], th, "sim") for s in ("R_shadow", "R_B4_shadow")}
    sim0 = {s: JB.split_metrics(recs[s], th0, "sim") for s in ("R_shadow", "R_B4_shadow")}
    act = {s: JB.split_metrics(recs[s], cal=pc) for s in ("J", "J_B4") if recs[s]}
    nav, turn, cost = E.load_nav(conn, [meta["source_runs"]["B3"], meta["source_runs"]["B4"], *[rid[s] for s in act]])
    pm = E.period_metrics(nav, turn, cost, {**PER, "toàn kỳ": ("2018-01-01", "2100-01-01")})
    perf = {(p, s): r for (p, s), r in pm.to_dict("index").items()}
    all_calls = conn.execute("SELECT COUNT(*), COALESCE(SUM(usd), 0) FROM dss.jev_calls WHERE NOT cache_hit AND status = 'OK'").fetchone()
    spread = max(r["regret"] for r in cal["grid_hi"]) - min(r["regret"] for r in cal["grid_hi"])
    flat_alert = len({t["brier_binary"] for t in cal["grid_alert"]}) == 1
    total = {k: sum(ops[s][k] for s in ops) for k in ("requests_real", "requests_cache_hit", "requests_failed", "input_tokens",
                                                       "output_tokens", "usd_total")}

    md = ["# Hiệu chỉnh Jev và DSS-Jev (Phase 5)\n",
          (f"Sinh tự động từ DuckDB bởi `scripts/run_jev_backtest.py --stage report --stamp {stamp}`; mọi số lấy từ `dss.jev_eval`, `dss.jev_calls`, "
          f"`dss.backtest_*`. Mô hình Jev `{JB.jev_settings()['jev']['model']}`, bộ câu hỏi `v1` nguyên trạng, view replay từ "
          f"`{meta['source_runs']['B3']}` (B3) và `{meta['source_runs']['B4']}` (B4), hồ sơ Cân bằng, H = 20.\n"),
          "## 1. Thiết kế\n",
          (f"- Tập hiệu chỉnh = SHADOW các mốc ≤ {JB.CAL_END} (trong mẫu); đánh giá ngoài mẫu = các mốc từ 2022 đến hết dữ liệu. θ chỉ dùng câu "
          "trả lời của tập hiệu chỉnh. ENFORCE chạy cả 2018–nay với θ đã hiệu chỉnh: giai đoạn 2018–2021 của ENFORCE là trong mẫu (θ đã nhìn "
          "thấy dữ liệu đó), chỉ 2022–nay là ngoài mẫu thật.\n"),
          ("- Nhãn ex-post (A50): U = lợi suất mua-giữ H phiên − chi phí ước tính − (λ/2)·phương sai thực hiện; nhãn Q_PORTFOLIO = phương án khác HOLD có U "
          "cao nhất; nhãn Q_ACTION = HOLD / REDUCE_RISK (phương án tốt nhất là MIN_VAR, CONSERVATIVE) / REBALANCE.\n"),
          ("- State gửi Jev ẩn danh (A49): không ngày, mã, giá tuyệt đối; có chế độ thị trường (vol 20 phiên, mom 60, drawdown, độ rộng, tương quan TB), "
          "tóm tắt view không kèm mã, chất lượng dự báo cuốn chiếu, danh mục đang giữ (danh sách tỷ trọng), chỉ số phương án, cảnh báo luật.\n"),
          (f"- Request Jev thật: **{total['requests_real']}** (cache hit {total['requests_cache_hit']}, thất bại {total['requests_failed']}); token vào "
          f"{total['input_tokens']:,}, token ra {total['output_tokens']:,}; chi phí **${total['usd_total']:.4f}**. "
          f"Toàn bộ `dss.jev_calls` (kể cả lần thử ngắn `trial` dùng làm cache): {all_calls[0]} request thật, ${all_calls[1]:.4f}.\n"),
          "\n## 2. Ngưỡng θ\n",
          (f"File `config/jev_thresholds_calibrated.yaml` (tập hiệu chỉnh {meta.get('from')} → {meta.get('to')}, {cal['n_moc']} mốc hai chiến lược, run: "
          f"{', '.join(meta['run_ids'])}). Ràng buộc INCONCLUSIVE ≤ 25% {'thoả' if cal['constraint_met'] else 'KHÔNG thoả ở ô nào (chọn regret thấp nhất, bỏ ràng buộc)'}.\n"),
          md_table({"mặc định (v0)": th0, "đã hiệu chỉnh": th}, ("theta_hi", "theta_lo", "theta_alert")),
          (f"\nĐọc kết quả: regret giữa các θ_hi chỉ chênh tối đa {spread:.2g} (regret thấp nhất {min(r['regret'] for r in cal['grid_hi']):.3g}), nên lựa chọn θ_hi gần như không có tín hiệu "
           "thống kê trên ~100 mốc" + ("; Q_ALERT luôn cao (≥ mọi θ_alert thử) nên θ_alert không phân biệt được gì (Brier nhị phân bằng nhau ở mọi ô, chọn ô gần mặc định)"
                                       if flat_alert else "") + ".\n"),
          "\nθ_hi (Judge chạy lại offline trên câu trả lời đã lưu; regret = U(tốt nhất) − U(quyết định)):\n\n",
          md_table({f"θ_hi {r['theta_hi']}": r for r in cal["grid_hi"]}, ("regret", "rate_PASS", "rate_INCONCLUSIVE", "value_added")),
          ("\nθ_lo (Q_VIEW_TRUST ≤ θ_lo ⇒ dự đoán 'view không đáng tin'; Brier nhị phân hoá = tỷ lệ sai so với nhãn "
          f"'tỷ lệ đúng chiều của view giữ ≤ 50%', n = {cal['n_lo']}):\n\n"),
          md_table({f"θ_lo {r['theta']}": r for r in cal["grid_lo"]}, ("brier_binary",)),
          f"\nθ_alert (Q_ALERT ≥ θ_alert ⇒ cảnh báo; nhãn 'HOLD sụt ≥ 5% trong H phiên', n = {cal['n_alert']}):\n\n",
          md_table({f"θ_alert {r['theta']}": r for r in cal["grid_alert"]}, ("brier_binary",)),
          "\n## 3. Chất lượng câu trả lời Jev (SHADOW, thô, chưa qua ngưỡng)\n"]
    for sp, lab in (("in", "trong mẫu (hiệu chỉnh)"), ("oos", "ngoài mẫu")):
        md += [f"\n**{lab}**\n\n", md_table({NAMES[s]: raw[s][sp] for s in raw}, RAW_KEYS)]
    md += ["\n**Đọc kết quả (tính từ số liệu trên):**\n\n", *[x + "\n" for x in raw_lines(recs, raw)]]
    if pc and "portfolio" in pc and "action" in pc:
        md += [(f"\n**Hiệu chỉnh xác suất (A62)** fit trên SHADOW ≤ {JB.CAL_END}: Q_PORTFOLIO ε={pc['portfolio']['eps']}, T={pc['portfolio']['T']}; "
                f"Q_ACTION ε={pc['action']['eps']}, T={pc['action']['T']}. Cột `*_cal` = xác suất sau hiệu chỉnh.\n"),
               "\n![hiệu chỉnh](figures/calib_jev_reliability.png)\n"]
    md += ["\n![độ tin cậy](figures/jev_reliability.png)\n",
           ("\n`regret_jev_raw`: quyết định thô (Q_ACTION = HOLD → HOLD; REVIEW → hệ luật; còn lại Q_PORTFOLIO) so với `regret_rules` của hệ luật ở cùng state; "
           "`value_added_raw` = U(Jev thô) − U(hệ luật). `q_risk_spearman`: tương quan Spearman giữa điểm Q_RISK và biến động thực hiện VN30 trong H phiên sau.\n"),
           "\n## 4. Judge + ngưỡng (SHADOW chạy lại offline, A51)\n",
           "Hỏi lại Q_PORTFOLIO khi thu hẹp (θ_lo) chỉ có khi SHADOW đã hỏi đúng tập đó; không có thì mốc đó → JEV_UNAVAILABLE → hệ luật.\n"]
    for sp, lab in (("in", "trong mẫu"), ("oos", "ngoài mẫu")):
        rows = {f"{NAMES[s]} — θ v0": sim0[s][sp] for s in sim0} | {f"{NAMES[s]} — θ hiệu chỉnh": sim[s][sp] for s in sim}
        md += [f"\n**{lab}**\n\n", md_table(rows, DEC_KEYS)]
    md += ["\n## 5. DSS-Jev (ENFORCE, quyết định thật) so với hệ luật\n\nChỉ số hiệu quả danh mục (r_f = 0, A25):\n\n",
           "| giai đoạn | chiến lược | lợi suất năm | Sharpe | MDD | turnover/năm |\n|---|---|---|---|---|---|\n"]
    for p in (*PER, "toàn kỳ"):
        for s in ("R", "J", "R_B4", "J_B4"):
            r = perf.get((p, s))
            if r:
                md.append(f"| {p} | {s} | {f(r['ann_return'], True)} | {f(r['sharpe'])} | {f(r['mdd'], True)} | {f(r['turnover_annual'], True)} |\n")
    if act:
        md += ["\nQuyết định thật của ENFORCE (nguồn/trạng thái; regret và giá trị gia tăng so với hệ luật cùng state):\n"]
        for sp, lab in (("in", "trong mẫu"), ("oos", "ngoài mẫu")):
            md += [f"\n**{lab}**\n\n", md_table({NAMES[s]: act[s][sp] for s in act}, DEC_KEYS)]
        md += ["\n**Đọc kết quả (tính từ số liệu trên):**\n\n", *[x + "\n" for x in verdict_lines(perf, act)]]
    else:
        md += ["\n**ENFORCE: NOT RUN** — " + enforce_estimate(recs, th0, th) + "\n"]
    md += [
           "\n## 6. Vận hành\n\n",
           md_table({NAMES[s]: ops[s] for s in ops}, ("requests_real", "requests_cache_hit", "requests_failed", "input_tokens", "output_tokens",
                                                       "usd_total", "usd_per_moc", "tokens_per_moc", "latency_p50_ms", "latency_p95_ms")),
           ("\nSHADOW và ENFORCE dùng chung `dss.jev_calls`: ENFORCE chỉ gọi lại khi state khác (danh mục khác) — cột `requests_cache_hit` của ENFORCE là số "
           "state trùng đã cache.\n"),
           "\n## 7. Hạn chế\n\n",
           ("- LLM có thể 'nhớ' giai đoạn thị trường dù state đã ẩn danh (chế độ thị trường, drawdown, biến động vẫn là dấu vân tay của từng giai đoạn); "
           "Jev là mô hình đóng nên không kiểm được dữ liệu huấn luyện của nó. Kết quả ngoài mẫu nằm trong khoảng thời gian có thể đã nằm trong dữ liệu huấn luyện "
           "của mô hình nền → không coi là bằng chứng chống rò rỉ.\n"),
           ("- Mẫu nhỏ: ~"
           f"{n_moc['R_shadow']} mốc mỗi chiến lược (~{sum(r['in_sample'] for r in recs['R_shadow'])} trong mẫu), hai chiến lược dùng chung giá nên không độc lập; "
           "chênh lệch Sharpe không kèm kiểm định thống kê ở báo cáo này.\n"),
           "- Jev không tất định hoàn toàn và model được ghim theo bản có ngày (`model_version` trong `dss.jev_calls`); chạy lại sẽ dùng cache, không tái lập từ API.\n",
           ("- Nhãn ex-post, ánh xạ REDUCE_RISK ↔ {MIN_VAR, CONSERVATIVE}, nhãn view đáng tin/cảnh báo là giả định (A50); θ_hi chỉ mô phỏng được với θ_lo của "
           "lần SHADOW (A51).\n"),
           "- Chưa chạy: biến thể trộn mềm, lặp bộ câu hỏi v2/v3, phân tích theo chế độ thị trường (NOT RUN, ngoài phạm vi gói này).\n"]
    path = out / "calibration_report.md"
    path.write_text("".join(md), encoding="utf-8")
    return {"report": path, "ops": ops, "total": total, "perf": perf, "act": act, "raw": raw, "sim": sim, "thresholds": th}


def update_workbook(conn, xlsx=None):
    """Thay các sheet hiệu quả/vận hành/jev/runs của metrics.xlsx bằng số mới nhất từ DB (nhóm all); giữ nguyên mọi sheet khác."""
    from app.backtest import report as R
    xlsx = xlsx or ROOT / "reports" / "tables" / "metrics.xlsx"
    new = R.sheets(R.latest_runs(conn, "all"))
    wb = load_workbook(xlsx)
    for name in new:
        if name in wb.sheetnames:
            del wb[name]
    wb.save(xlsx)
    with pd.ExcelWriter(xlsx, engine="openpyxl", mode="a") as xw:
        for name, df in new.items():
            df.to_excel(xw, sheet_name=name)
    return list(new)


def update_markdown(conn, path=None):
    """Sinh lại reports/proposed_vs_baseline.md từ DB (cùng hàm với `python -m app.backtest.report --group proposed`)."""
    from app.backtest import report as R
    rows = R.latest_runs(conn, "proposed")
    (path or ROOT / "reports" / R.FILES["proposed"]).write_text(R.markdown(rows, "proposed", str(R.engine.db_path())), encoding="utf-8")


FS_KEYS = ("n_moc", "n_answered", "top1_portfolio", "top1_action", "log_loss_portfolio", "log_loss_portfolio_uniform", "brier_portfolio",
           "ece_portfolio", "regret_portfolio", "regret_jev_raw", "log_loss_portfolio_cal", "ece_portfolio_cal")


def choice_dist(recs):
    """{phương án: tỷ lệ} của câu trả lời Q_PORTFOLIO thô trên các mốc có câu trả lời."""
    ch = [r["answers"]["Q_PORTFOLIO"]["choice"] for r in recs if r["answers"] and "Q_PORTFOLIO" in r["answers"]]
    return {k: ch.count(k) / len(ch) for k in sorted(set(ch))} if ch else {}


def build_fewshot(conn, stamp, base_stamp, model="B3", out=None):
    """reports/fewshot_report.md: v1 (jevS_<base_stamp>_*) vs v2 (jevS_<stamp>_*) trên CÙNG các mốc; mọi số từ DuckDB. Ghi file, trả đường dẫn."""
    shadow = {"B3": "R_shadow", "B4": "R_B4_shadow"}[model]
    ids = {"v1": f"jevS_{base_stamp}_{shadow}", "v2": f"jevS_{stamp}_{shadow}"}
    recs = {v: {r["date"]: r for r in JB.load_records(conn, rid)} for v, rid in ids.items()}
    common = sorted(set(recs["v1"]) & set(recs["v2"]))
    if not common:
        raise ValueError(f"không có mốc chung giữa {ids['v1']} và {ids['v2']}")
    sub = {v: [recs[v][d] for d in common] for v in recs}
    cals = {v: JB.fit_prob_calibration(sub[v]) for v in sub}
    parts = {"toàn kỳ": lambda r: True, "trong mẫu 2018–2021": lambda r: r["in_sample"], OOS: lambda r: not r["in_sample"]}
    L = [f"# So sánh Jev few-shot (bộ câu hỏi v2) và v1 — mô hình {model}, SHADOW\n",
         (f"Sinh bởi `scripts/run_jev_backtest.py --stage compare`. Run v1 `{ids['v1']}`, v2 `{ids['v2']}`; {len(common)} mốc chung "
         f"({common[0]} … {common[-1]}). `*_cal` = hiệu chỉnh (ε, T) fit riêng từng phiên bản trên SHADOW trong mẫu "
         f"(v1: {cals['v1'].get('portfolio')}; v2: {cals['v2'].get('portfolio')}). Số chưa kết luận hơn/kém: xem số, không có diễn giải tự động.\n")]
    for name, flt in parts.items():
        rows = {}
        for v in ("v1", "v2"):
            rs = [r for r in sub[v] if flt(r)]
            rows[v] = JE.jev_metrics(rs, cal=cals[v]) | {"_dist": choice_dist(rs)}
        L.append(f"\n## {name}\n\n" + md_table(rows, FS_KEYS) + "\nPhân bố lựa chọn Q_PORTFOLIO thô:\n\n"
                 + "".join(f"- {v}: " + (", ".join(f"{k} {x:.0%}" for k, x in rows[v]["_dist"].items()) or "–") + "\n" for v in rows))
    L.append("\n## Số request và chi phí\n\n| | request thật | cache hit | thất bại | token vào | token ra | USD |\n|---|---|---|---|---|---|---|\n")
    for v, rid in ids.items():
        s = JB.call_stats(conn, rid, len(common))
        L.append(f"| {v} `{rid}` | {s['requests_real']} | {s['requests_cache_hit']} | {s['requests_failed']} | {s['input_tokens']} | "
                 f"{s['output_tokens']} | {s['usd_total']:.4f} |\n")
    path = out or ROOT / "reports" / "fewshot_report.md"
    path.write_text("".join(L), encoding="utf-8")
    return path
