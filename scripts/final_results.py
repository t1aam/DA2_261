"""Gom bảng kết quả cuối cùng → reports/tables/final_results.csv và .md (mọi số đọc từ DuckDB / sheet `stats`, không tính lại).

    PYTHONPATH=. python scripts/final_results.py [--db PATH] [--xlsx PATH] [--out DIR]

Hiệu quả/vận hành: `dss.backtest_metrics` của lần chạy mới nhất mỗi chiến lược (`app.backtest.report.latest_runs`, cùng định nghĩa
`metrics.performance`: r_f = 0, ddof = 1). Kiểm định (CI95% Sharpe, DSR, p Ledoit–Wolf): sheet `stats` của metrics.xlsx do
`scripts/run_stats.py` ghi. J, J_B4: run `jevE_<stamp>_J*` mới nhất; chưa có → NOT RUN.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from app.backtest import report as R
from app.config import ROOT
from app.db import engine

ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "R", "R_B4", "J", "J_B4"]
COLS = ["strategy", "ann_return", "ann_vol", "sharpe", "mdd", "hard_violations", "latency_p95_ms", "jev_usd", "lw_p_boot",
        "sharpe_ci_lo", "sharpe_ci_hi", "dsr", "run_id"]
NOT_RUN = "NOT RUN"
DASH = "—"
LADDER = [
    ("M0", "B2", "Baseline: Markowitz MV trên lịch sử (không dự báo)", None),
    ("M1", "B3", "Black–Litterman + view từ LSTM", "B2"),
    ("M2", "B4", "Thay LSTM bằng Hypernetwork-LSTM", "B3"),
    ("M3", "R_B4", "+ 14 luật quyết định (hệ luật)", "B4"),
    ("M4", "J_B4", "+ Jev chọn phương án đã qua luật cứng (DSS-Jev)", "R_B4")]
BRANCH = [("nhánh B3", "R", "B3 + 14 luật", "B3"), ("nhánh B3", "J", "B3 + 14 luật + Jev", "R")]
REFS = [("tham chiếu", "B0", "Trọng số đều trên tập đủ điều kiện (chiếu lên ràng buộc)"),
        ("tham chiếu", "B1", "Phương sai tối thiểu trên Σ lịch sử (θ = 0)"),
        ("tham chiếu", "B5", "Trọng số theo vốn hoá thị trường (chiếu lên ràng buộc)")]
MV_REFS = [("tham chiếu", "MV_ALWAYS", "Luôn chọn MIN_VAR (B3; replay, MockJev qua Judge; p8)"),
           ("tham chiếu", "MV_ALWAYS_B4", "Luôn chọn MIN_VAR (B4; replay, MockJev qua Judge; p8)")]
LADDER_COLS = ["bac", "strategy", "them_gi", "so_voi", "sharpe", "delta_sharpe", "p_boot_toan_ky", "p_boot_ngoai_mau", "run_id"]
OOS = "ngoài mẫu"
PCT_COLS = {"ann_return", "ann_vol", "mdd", "cvar95", "turnover_annual", "hit_rate", "coverage90", "top1_portfolio"}
GROUPS = [
    ("Danh mục", ["ann_return", "ann_vol", "sharpe", "sortino", "calmar", "mdd", "cvar95", "turnover_annual"], ORDER),
    ("Dự báo view (chỉ B3/B4; R/J dùng cùng view)", ["rmse", "mae", "hit_rate", "ic_spearman", "coverage90", "log_loss_dir",
                                                        "log_loss_dir_oos", "log_loss_dir_cal", "nll_gauss"], ["B3", "B4", "R", "R_B4", "J", "J_B4"]),
    ("Jev (ngoài mẫu 2022–nay)", ["brier", "log_loss_portfolio", "log_loss_portfolio_uniform", "log_loss_portfolio_cal", "ece",
                                       "ece_cal", "top1_portfolio", "regret"], ["J", "J_B4"]),
    ("Vận hành", ["latency_p95_ms", "hard_violations", "usd_total"], ORDER)]
SAME_VIEW = {"R": "B3", "J": "B3", "R_B4": "B4", "J_B4": "B4"}


def load_stats(xlsx):
    """(ci, lw): DataFrame của sheet `stats` tách theo cột `table`; rỗng nếu chưa có file/sheet."""
    try:
        s = pd.read_excel(xlsx, sheet_name="stats")
    except (FileNotFoundError, ValueError):
        return pd.DataFrame(), pd.DataFrame()
    return s[s.table == "sharpe_ci_dsr"].set_index("strategy"), s[s.table == "lw_pairs"]


def _runs(conn, jev=None):
    """{chiến lược: run} = lần chạy mới nhất (`latest_runs`); `jev` = {J/J_B4: run_id} ghi đè tường minh (run Jev dùng bộ câu hỏi khác
    `settings.jev.questions_version`, ví dụ v4, bị `latest_runs` bỏ qua)."""
    runs = {r["strategy"]: r for r in R.latest_runs(conn, "all") if r["strategy"] in ORDER}
    for s, rid in (jev or {}).items():
        row = conn.cursor().execute("SELECT m.run_id, m.strategy, m.metrics, r.created_at, r.git_commit, r.config FROM dss.backtest_metrics m "
                                    "JOIN dss.runs r USING (run_id) WHERE m.run_id = ? AND m.strategy = ?", [rid, s]).fetchone()
        if row is None:
            raise SystemExit(f"run {rid} không có chiến lược {s}")
        runs[s] = {"run_id": row[0], "strategy": row[1], "metrics": json.loads(row[2]), "created_at": row[3], "git_commit": row[4],
                   "config": json.loads(row[5]) if row[5] else {}}
    return runs


def build(conn, xlsx, jev=None):
    """DataFrame final_results (một dòng mỗi chiến lược trong ORDER; chiến lược chưa có run → NOT RUN)."""
    runs = _runs(conn, jev)
    ci, lw = load_stats(xlsx)
    rows = []
    for s in ORDER:
        r = runs.get(s)
        if r is None or (s in ("J", "J_B4") and not r["run_id"].startswith("jevE_")):
            rows.append({"strategy": s, **{c: NOT_RUN for c in COLS[1:-1]}, "run_id": NOT_RUN})
            continue
        m = r["metrics"]
        p, ops = m["performance"], m.get("operations", {})
        jev = m.get("jev", {})
        pairs = lw[lw.pair.str.startswith(f"{s} vs ")] if len(lw) else lw
        row = {"strategy": s, "ann_return": p["ann_return"], "ann_vol": p["ann_vol"], "sharpe": p["sharpe"], "mdd": p["mdd"],
               "hard_violations": ops.get("hard_violations"), "latency_p95_ms": ops.get("latency_p95_ms"),
               "jev_usd": jev.get("usd_total") if isinstance(jev.get("usd_total"), (int, float)) else None,
               "lw_p_boot": "; ".join(f"{x.pair}{' (ngoài mẫu)' if getattr(x, 'period', '') == 'ngoài mẫu' else ''}: {x.p_boot:.4f}"
                                   for x in pairs.itertuples()) or None,
               "sharpe_ci_lo": ci.at[s, "ci_lo"] if s in ci.index else None,
               "sharpe_ci_hi": ci.at[s, "ci_hi"] if s in ci.index else None,
               "dsr": ci.at[s, "dsr"] if s in ci.index else None, "run_id": r["run_id"]}
        rows.append(row)
    return pd.DataFrame(rows, columns=COLS)


def _pair(lw, a, b, period=None):
    """p bootstrap của cặp 'a vs b' (toàn kỳ nếu sheet có cột period, `period` chọn đoạn); None nếu không có."""
    if not len(lw):
        return None
    m = lw[lw.pair == f"{a} vs {b}"]
    if "period" in m.columns:
        m = m[m.period == (period or "toàn kỳ")]
    elif period:
        return None
    return float(m.p_boot.iloc[0]) if len(m) else None


def ladder(df, lw, mv=None):
    """DataFrame thang cải tiến (bậc chính M0→M4, nhánh B3 → R → J, mốc tham chiếu). Δ Sharpe = Sharpe(bậc) − Sharpe(bậc trước),
    p = p bootstrap Ledoit–Wolf của cặp tương ứng trong sheet `stats`; ô không có → None. `mv` = {tên: (Sharpe, run_id)} của ablation
    "luôn MIN_VAR" (dss.experiment_results kind 'minvar'): thêm hai dòng mốc tham chiếu, không thuộc thang."""
    d = df.set_index("strategy")
    num = lambda s: d.at[s, "sharpe"] if isinstance(d.at[s, "sharpe"], (int, float)) else None
    rows = []
    for bac, s, what, prev in [*LADDER, *[(b, s_, w, p_) for b, s_, w, p_ in BRANCH]]:
        a, b = num(s), (num(prev) if prev else None)
        jev = s in ("J", "J_B4")
        rows.append({"bac": bac, "strategy": s, "them_gi": what, "so_voi": prev, "sharpe": a,
                     "delta_sharpe": a - b if a is not None and b is not None else None,
                     "p_boot_toan_ky": _pair(lw, s, prev) if prev else None,
                     "p_boot_ngoai_mau": _pair(lw, s, prev, OOS) if prev and jev else None, "run_id": d.at[s, "run_id"]})
    for bac, s, what in REFS:
        rows.append({"bac": bac, "strategy": s, "them_gi": what, "so_voi": None, "sharpe": num(s), "delta_sharpe": None,
                     "p_boot_toan_ky": None, "p_boot_ngoai_mau": None, "run_id": d.at[s, "run_id"]})
    for bac, s, what in MV_REFS:
        if mv and s in mv:
            rows.append({"bac": bac, "strategy": s, "them_gi": what, "so_voi": None, "sharpe": mv[s][0], "delta_sharpe": None,
                         "p_boot_toan_ky": None, "p_boot_ngoai_mau": None, "run_id": mv[s][1]})
    return pd.DataFrame(rows, columns=LADDER_COLS)


def load_minvar(conn):
    """{tên: (Sharpe, run_id)} của ablation MIN_VAR ở run exp_* mới nhất có kind 'minvar'; chưa chạy → {}."""
    if not conn.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = 'dss' AND table_name = 'experiment_results'").fetchone():
        return {}
    rows = conn.execute("SELECT strategy, metrics, run_id FROM dss.experiment_results WHERE kind = 'minvar' AND run_id = "
                        "(SELECT max(run_id) FROM dss.experiment_results WHERE kind = 'minvar')").fetchall()
    return {s: (json.loads(m)["sharpe"], r) for s, m, r in rows}


def _cell(m, col):
    """Giá trị số `col` trong các nhóm của metrics một chiến lược; không có → None."""
    for g in ("performance", "extended", "operations", "jev", "forecast"):
        v = (m.get(g) or {}).get(col)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def view_dir_calibration(conn, run_id, model, cal_end="2021-12-31"):
    """Log loss hướng view ngoài mẫu (> cal_end) thô và sau hiệu chỉnh: (T hoặc α) fit CHỈ trên view giữ ≤ cal_end
    (`calibration.fit_view_dir`, cực tiểu log loss). Không đổi cách BL dùng ω. Trả {} nếu thiếu dữ liệu."""
    from app.backtest import error_analysis as EA
    from app.config import load_settings
    from app.db import repository
    from app.dss.decision import calibration as C
    views = conn.cursor().execute("SELECT rebalance_date, ticker, q, omega, skill, kept FROM model.views WHERE run_id = ? AND model = ?",
                                  [run_id, model]).df()
    df = EA.view_frame(views, repository.load_panel("2100-01-01", conn=conn), load_settings()["portfolio"]["rebalance_every_h"],
                       *R.view_label(conn, run_id))
    df = df[df.kept & (df.omega > 0)]
    fit, oos = df[df.rebalance_date <= cal_end], df[df.rebalance_date > cal_end]
    pr = C.fit_view_dir(fit.q, fit.omega, fit.y > 0)
    if pr is None or not len(oos):
        return {}
    ev = C.evaluate_view_dir(oos.q, oos.omega, oos.y > 0, pr)
    return {"log_loss_dir_oos": ev["log_loss_before"], "log_loss_dir_cal": ev["log_loss_after"]}


def indicators(conn, fc=None, jev=None):
    """{tiêu đề nhóm: [dict dòng]} cho 'Bảng chỉ số đánh giá'; số đọc từ `dss.backtest_metrics` (lần chạy mới nhất). MAE, log loss
    hướng, NLL lấy từ `fc` = {B3/B4: kết quả `report.forecast_scores_from_views`} (nếu có). R/J dùng cùng view với B3, R_B4/J_B4 với B4
    nên ô dự báo ghi 'như B3'/'như B4'. Ô không áp dụng/không có → '—'; chiến lược chưa có run → NOT RUN."""
    runs = _runs(conn, jev)
    fc = fc or {}
    out = {}
    for title, cols, strategies in GROUPS:
        rows = []
        for s in strategies:
            r = runs.get(s)
            if r is None or (s in ("J", "J_B4") and not r["run_id"].startswith("jevE_")):
                rows.append({"strategy": s, **{c: DASH for c in cols}, "run_id": NOT_RUN})
                continue
            m = r["metrics"]
            if title.startswith("Dự báo") and s in SAME_VIEW:
                rows.append({"strategy": s, **{c: f"như {SAME_VIEW[s]}" for c in cols}, "run_id": r["run_id"]})
                continue
            row = {"strategy": s, "run_id": r["run_id"]}
            for c in cols:
                v = fc.get(s, {}).get(c) if title.startswith("Dự báo") and c in ("mae", "log_loss_dir", "log_loss_dir_oos", "log_loss_dir_cal", "nll_gauss") else None
                row[c] = _cell(m, c) if v is None else v
            rows.append(row)
        out[title] = rows
    return out


def _fmt(col, v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    if isinstance(v, str):
        return v
    if col in ("ann_return", "ann_vol", "mdd"):
        return f"{v * 100:.2f}%".replace(".", ",")
    if col == "hard_violations":
        return str(int(v))
    return (f"{v:.4f}" if col in ("jev_usd", "dsr") else f"{v:.2f}").replace(".", ",")


def _f2(col, v, nd=3):
    """Định dạng ô của thang/bảng chỉ số: None/NaN → '—', chuỗi giữ nguyên, % cho PCT_COLS, số nguyên cho vi phạm luật cứng."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return DASH
    if isinstance(v, str):
        return v
    if col in PCT_COLS:
        return f"{v * 100:.2f}%".replace(".", ",")
    if col in ("hard_violations", "latency_p95_ms"):
        return (str(int(v)) if col == "hard_violations" else f"{v:.1f}").replace(".", ",")
    return (f"{v:+.3f}" if col == "delta_sharpe" else f"{v:.{nd}f}").replace(".", ",")


def ladder_markdown(lad):
    """Mục 'Thang cải tiến' dạng Markdown (từ DataFrame `ladder`)."""
    L = ["", "## Thang cải tiến (1 baseline + các bậc cải tiến)", "",
         ("Δ Sharpe = Sharpe(bậc) − Sharpe(bậc trước) toàn kỳ; p = p bootstrap Ledoit–Wolf của cặp 'bậc vs bậc trước' (sheet `stats`, "
          "`scripts/run_stats.py`); cột 'ngoài mẫu' chỉ có cho cặp Jev (từ 2022-01-01, đoạn θ chưa nhìn). p ≥ 0,05 = không khác biệt có ý nghĩa. "
          "Mốc tham chiếu không thuộc thang. Mỗi dòng ghi run_id nguồn."), "",
         "| bậc | chiến lược | thêm gì | so với | Sharpe | Δ Sharpe | p toàn kỳ | p ngoài mẫu | run_id |", "|---|---|---|---|---|---|---|---|---|"]
    for r in lad.to_dict("records"):
        L.append(f"| {r['bac']} | {r['strategy']} | {r['them_gi']} | {DASH if pd.isna(r['so_voi']) else r['so_voi']} | {_f2('sharpe', r['sharpe'])} | "
                 f"{_f2('delta_sharpe', r['delta_sharpe'])} | {_f2('p', r['p_boot_toan_ky'], 4)} | {_f2('p', r['p_boot_ngoai_mau'], 4)} | {r['run_id']} |")
    return L


def indicators_markdown(ind):
    """Mục 'Bảng chỉ số đánh giá' theo nhóm (từ `indicators`)."""
    L = ["", "## Bảng chỉ số đánh giá", "",
         ("Mỗi dòng ghi run_id nguồn. `—` = không áp dụng/không có số. Log loss hướng: mốc ngẫu nhiên ln 2 = 0,693 (thấp hơn mốc = có thông tin); "
          "log loss portfolio của Jev: mốc đều ln k (k = số phương án khả thi khác HOLD, trung bình theo mốc). MAE, log loss hướng, NLL tính hậu kiểm "
          "từ `model.views` (`report.forecast_scores_from_views`, chỉ view giữ, ω hữu hạn > 0); độ phủ 90% lấy từ backtest (dùng σ̂ của B4, B3 không có). "
          "Công thức: `docs/02_design/metrics.md`. B0/B1/B2/B5 không có view nên không xuất hiện ở bảng dự báo.")]
    for title, rows in ind.items():
        cols = [c for c in rows[0] if c not in ("strategy", "run_id")]
        L += ["", f"### {title}", "", "| chiến lược | " + " | ".join(cols) + " | run_id |", "|" + "---|" * (len(cols) + 2)]
        for r in rows:
            L.append(f"| {r['strategy']} | " + " | ".join(_f2(c, r[c]) for c in cols) + f" | {r['run_id']} |")
    return L


def jev_status_note(conn, df):
    """Cảnh báo cho dòng J/J_B4 có run mà 0 lời gọi Jev thành công (API trả HTTP 400): khi đó mọi quyết định là hệ luật
    (JEV_UNAVAILABLE) nên số của dòng phản ánh R/R_B4, không phải DSS-Jev. Trả chuỗi (rỗng nếu không có)."""
    out = []
    for s in ("J", "J_B4"):
        rid = df.set_index("strategy").at[s, "run_id"] if s in set(df["strategy"]) else NOT_RUN
        if rid == NOT_RUN:
            continue
        st = dict(conn.execute("SELECT status, COUNT(*) FROM dss.jev_calls WHERE run_id = ? GROUP BY 1", [rid]).fetchall())
        n = sum(st.values())
        if n and not st.get("OK"):
            errs = sorted({e for (e,) in conn.execute("SELECT DISTINCT json_extract_string(answers, '$.error') FROM dss.jev_calls "
                                                         "WHERE run_id = ? AND status <> 'OK'", [rid]).fetchall() if e})
            out.append(f"**{s} (`{rid}`): 0/{n} lời gọi Jev thành công ({', '.join(errs) or 'lỗi'}) → mọi quyết định là hệ luật "
                       f"(JEV_UNAVAILABLE), số của dòng này phản ánh {'R' if s == 'J' else 'R_B4'}, không phải DSS-Jev.**")
    return " ".join(out)


def markdown(df, db_label, xlsx_label, today, lad=None, ind=None, uni_note=None, jev_note=""):
    """Bảng Markdown + dòng nguồn, ngày sinh, ghi chú giả định; `lad`/`ind` (nếu có) thêm mục thang cải tiến và bảng chỉ số."""
    L = ["# Kết quả tổng hợp (final_results)", "",
         (f"Nguồn: `{db_label}` (`dss.backtest_metrics`, lần chạy mới nhất mỗi chiến lược); kiểm định từ sheet `stats` của `{xlsx_label}` "
         f"(`scripts/run_stats.py`). Sinh ngày {today} bởi `scripts/final_results.py`. Chiến lược chưa có run ghi `NOT RUN`; `–` = không có số."), "",
         ("Ghi chú: r_f = 0 (A25/A45), Sharpe năm hoá ddof = 1; "
         f"{uni_note or 'rổ VN30 hiện hành → thiên lệch sống sót (A32) ảnh hưởng mọi chiến lược như nhau'}. Số vi phạm luật cứng phải = 0. Chi phí Jev (USD) là tổng `dss.jev_calls` của run. "
         "`lw_p_boot` = p bootstrap Ledoit–Wolf của cặp 'A vs B' (A là chiến lược của dòng); CI95% Sharpe và DSR (N = số thử ghi trong cột `n_trials` của sheet `stats`) lấy từ `stats`."), "",
         "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    for r in df.to_dict("records"):
        L.append("| " + " | ".join(_fmt(c, r[c]) for c in COLS) + " |")
    if jev_note:
        L += ["", jev_note]
    if lad is not None:
        L += ladder_markdown(lad)
    if ind is not None:
        L += indicators_markdown(ind)
    return "\n".join(L) + "\n"


def main(argv=None):
    """Điểm vào: tổng hợp kết quả cuối."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db")
    ap.add_argument("--xlsx")
    ap.add_argument("--out")
    ap.add_argument("--jev-run", help="run_id jevE_*_J (mặc định: lần chạy mới nhất cùng bộ câu hỏi với settings)")
    ap.add_argument("--jev-b4-run", help="run_id jevE_*_J_B4")
    a = ap.parse_args(argv)
    jev = {s: rid for s, rid in (("J", a.jev_run), ("J_B4", a.jev_b4_run)) if rid}
    out = Path(a.out) if a.out else ROOT / "reports" / "tables"
    xlsx = Path(a.xlsx) if a.xlsx else ROOT / "reports" / "tables" / "metrics.xlsx"
    conn = engine.get_conn(a.db, read_only=True)
    df = build(conn, xlsx, jev)
    lad = ladder(df, load_stats(xlsx)[1], load_minvar(conn))
    fc = {m: R.forecast_scores_from_views(conn, df.set_index("strategy").at[m, "run_id"], m) for m in ("B3", "B4")
          if df.set_index("strategy").at[m, "run_id"] != NOT_RUN}
    for m, scores in fc.items():
        scores.update(view_dir_calibration(conn, df.set_index("strategy").at[m, "run_id"], m))
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "final_results.csv", index=False, encoding="utf-8")
    lad.to_csv(out / "ladder.csv", index=False, encoding="utf-8")
    (out / "final_results.md").write_text(markdown(df, a.db or str(engine.db_path()), xlsx.name, time.strftime("%Y-%m-%d"), lad,
                                                   indicators(conn, fc, jev), R.universe_note(R.latest_runs(conn, "all")),
                                                   jev_status_note(conn, df)),
                                          encoding="utf-8")
    print(df.to_string())


if __name__ == "__main__":
    sys.exit(main())
