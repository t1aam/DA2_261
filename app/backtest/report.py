"""Báo cáo sinh tự động từ DuckDB: `python -m app.backtest.report --group baseline|proposed|all [--db PATH] [--out DIR]`.

Ghi `<out>/baseline_results.md` (proposed → `proposed_vs_baseline.md`, all → `all_results.md`) và `<out>/tables/metrics.xlsx`
(mỗi nhóm chỉ số một sheet + sheet `runs`). Mọi số lấy từ `dss.backtest_metrics`; với mỗi chiến lược lấy lần chạy
backtest gần nhất. Hàm `equity_figure`/`drawdown` trả dữ liệu cho UI.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from app.backtest import error_analysis as EA
from app.backtest import metrics as M
from app.config import ROOT, load_settings
from app.db import engine, repository

BASELINE = ("B0", "B1", "B2", "B3", "B5", "B6", "R")
FILES = {"baseline": "baseline_results.md", "proposed": "proposed_vs_baseline.md", "all": "all_results.md"}
SHEETS = {"performance": "Hiệu quả danh mục (đề cương)", "extended": "Hiệu quả mở rộng",
          "forecast": "Chất lượng dự báo", "operations": "Vận hành", "jev": "Chỉ số Jev"}
PCT = {"ann_return", "ann_vol", "mdd", "cvar95", "tracking_error", "turnover_per_rebalance", "turnover_annual",
       "cost_pct_initial", "hit_rate", "coverage90", "rate_BLOCKED", "rate_RULES", "rate_JEV", "rate_PASS", "rate_INCONCLUSIVE",
       "rate_JEV_UNAVAILABLE"}


def _keep(strategy, group):
    return group == "all" or (strategy in BASELINE) == (group == "baseline")


def latest_runs(conn, group="all"):
    """Danh sách dict (run_id, strategy, metrics, created_at, git_commit, config) — lần chạy mới nhất của mỗi chiến lược.

    Bỏ run độ nhạy (`horizon_*`, scripts/run_horizon.py): cùng tên chiến lược nhưng H khác, không phải cấu hình chính.
    Bỏ run Jev dùng bộ câu hỏi khác cấu hình chính (`jev.questions_version` của run ≠ settings, ví dụ few-shot v2 `jevS_p9fs_*`)."""
    df = (conn or engine.get_conn()).cursor().execute(
        "SELECT m.run_id, m.strategy, m.metrics, r.created_at, r.git_commit, r.config FROM dss.backtest_metrics m "
        "JOIN dss.runs r USING (run_id) WHERE r.mode = 'backtest' AND m.run_id NOT LIKE 'horizon\\_%' ESCAPE '\\' "
        "ORDER BY r.created_at, m.run_id").df()
    qv = (load_settings().get("jev") or {}).get("questions_version")
    last = {}
    for row in df.to_dict("records"):
        cfg = json.loads(row["config"]) if row["config"] else {}
        if (cfg.get("jev") or {}).get("questions_version", qv) != qv:
            continue
        if _keep(row["strategy"], group):
            last[row["strategy"]] = {**row, "metrics": json.loads(row["metrics"]), "config": cfg}
    order = {s: i for i, s in enumerate(BASELINE)}
    return sorted(last.values(), key=lambda r: (order.get(r["strategy"], 99), r["strategy"]))


def view_label(conn, run_id):
    """(shift, excess) của nhãn chấm view của run: khoá `views` trong dss.runs.config; run
    không có khoá → `views.*` của settings hiện hành (như `run_p18_forecast_eval.run_cfg`)."""
    r = conn.cursor().execute("SELECT config FROM dss.runs WHERE run_id = ?", [run_id]).fetchone()
    v = (json.loads(r[0]) if r and r[0] else {}).get("views") or load_settings().get("views", {})
    return int(v.get("label_shift", 0)), v.get("target", "raw") == "excess"


def forecast_scores_from_views(conn, run_id, model):
    """Hậu kiểm dự báo từ `model.views` (không chạy lại backtest): y dựng bằng `error_analysis.view_frame` với nhãn của run
    (`view_label`, như backtest), rồi `metrics.forecast_quality` với ω → hit/IC/RMSE/MAE/log loss hướng/NLL. Không có view → dict
    rỗng-kết-quả (n_obs 0). Không có σ̂ nên không có coverage90 (xem docstring error_analysis)."""
    views = conn.cursor().execute("SELECT rebalance_date, ticker, q, omega, skill, kept FROM model.views WHERE run_id = ? AND model = ?",
                                  [run_id, model]).df()
    h = load_settings()["portfolio"]["rebalance_every_h"]
    sh, ex = view_label(conn, run_id)
    df = EA.view_frame(views, repository.load_panel("2100-01-01", conn=conn), h, sh, ex)
    recs = [{"q": g.q.to_numpy(), "y": g.y.to_numpy(), "skill": g.skill.to_numpy(), "sigma": None, "kept": g.kept.to_numpy(),
             "omega": g.omega.to_numpy(dtype=float)} for _, g in df.groupby("rebalance_date")]
    return M.forecast_quality(recs)


def universe_note(rows):
    """Câu ghi chú rổ VN30 theo `backtest.universe` thật của các run trong `rows`."""
    u = {(r["config"].get("backtest") or {}).get("universe", "current") for r in rows}
    if u == {"historical"}:
        return ("A63/A65: rổ VN30 theo từng thời kỳ (giảm thiên lệch sống sót A32); các kỳ 1/2018–7/2026 đã đối chiếu báo chí trích HOSE "
                "(research/vn30-history.md, xác minh 2026-11-20), đoạn trước 22/01/2018 phụ thuộc kỳ 7/2017 (tham khảo)")
    if u == {"current"}:
        return ("A32: rổ VN30 hiện hành cho toàn kỳ nên có thiên lệch sống sót; kết quả tuyệt đối có xu hướng lạc quan, "
                "so sánh tương đối giữa chiến lược ít bị ảnh hưởng hơn")
    return "các run dùng rổ VN30 khác nhau (current và historical, A65) nên không so sánh trực tiếp được; xem cột run_id"


def sheets(rows):
    """{tên sheet: DataFrame (chiến lược × chỉ số, cột đầu run_id)} cho mỗi nhóm chỉ số có dữ liệu + `runs`."""
    out = {}
    for g in SHEETS:
        recs = [{"strategy": r["strategy"], "run_id": r["run_id"], **r["metrics"][g]} for r in rows if g in r["metrics"]]
        if recs:
            out[g] = pd.DataFrame(recs).set_index("strategy")
    out["runs"] = pd.DataFrame([{
        "run_id": rid, "created_at": str(next(r["created_at"] for r in rows if r["run_id"] == rid)),
        "git_commit": next(r["git_commit"] for r in rows if r["run_id"] == rid),
        "seed": next(r["config"].get("seed") for r in rows if r["run_id"] == rid),
        "strategies": ", ".join(r["strategy"] for r in rows if r["run_id"] == rid),
        "config": json.dumps(next(r["config"] for r in rows if r["run_id"] == rid), ensure_ascii=False)}
        for rid in dict.fromkeys(r["run_id"] for r in rows)])
    return out


def _fmt(name, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, str):
        return v
    if name in PCT:
        return f"{v:.2%}"
    return f"{v:,.4g}" if isinstance(v, float) else str(v)


def _table(df):
    cols = [c for c in df.columns if c != "reason"]
    head = "| Chiến lược | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    return head + "".join(f"| {s} | " + " | ".join(_fmt(c, row[c]) for c in cols) + " |\n" for s, row in df.iterrows())


def markdown(rows, group, db_label):
    """Dựng báo cáo markdown kết quả backtest của nhóm `group`."""
    sh = sheets(rows)
    md = [f"# Kết quả backtest — nhóm `{group}`\n",
          (f"Sinh tự động từ DuckDB `{db_label}` (`python -m app.backtest.report --group {group}`); không số nào ghi tay. "
           "Mỗi chiến lược lấy lần chạy gần nhất (cột `run_id`).\n"),
          ("Điều kiện mô phỏng: quyết định tại t_k, khớp giá đóng cửa điều chỉnh phiên t_k+1 (A31), lô 100, phí và thuế bán theo `config/settings.yaml`, "
           "T+2, r_f = 0 (A25), Jev tắt (`jev.mode = OFF`) trừ R_shadow/R_B4_shadow (SHADOW) và J/J_B4 (ENFORCE = DSS-Jev; "
           "chi tiết `reports/calibration_report.md`). MDD và CVaR₉₅ là độ lớn của lỗ.\n")]
    for g, title in SHEETS.items():
        if g in sh:
            t = sh[g].drop(columns="run_id")
            if g == "jev":
                t = t[[c for c in t.columns if c in M.JEV_KEYS or c in ("rate_PASS", "rate_INCONCLUSIVE", "rate_JEV_UNAVAILABLE", "reason")]]
            md.append(f"\n## {title}\n\n{_table(t)}")
    if "jev" in sh and (sh["jev"].drop(columns=["run_id", "reason"], errors="ignore") == "NOT RUN").all().all():
        md.append(f"\nChỉ số Jev: NOT RUN — {sh['jev']['reason'].iloc[0]}.\n")
    md.append("\nGhi chú cố định:\n\n"
              "- Sharpe tính với r_f = 0 (A25), chưa có chuỗi lợi suất TPCP 1 năm có nguồn.\n"
              f"- {universe_note(rows)}.\n"
              "- A33: tracking error và information ratio so với VN30-Index giá thuần (không có bản tổng lợi suất) trong khi NAV "
              "có cổ tức tái đầu tư, nên IR thiên cao.\n"
              "- A31: quyết định dùng dữ liệu ≤ t_k, lệnh khớp ở giá đóng cửa phiên t_k+1.\n")
    r = sh["runs"]
    md.append("\n## Lần chạy\n\n| run_id | thời điểm | git commit | seed | chiến lược |\n|---|---|---|---|---|\n")
    md += [f"| {x.run_id} | {x.created_at} | {x.git_commit} | {x.seed} | {x.strategies} |\n" for x in r.itertuples()]
    return "".join(md)


def equity_figure(conn=None, group="all"):
    """DataFrame ngày × chiến lược: NAV quy về 100 tại ngày đầu (lần chạy gần nhất mỗi chiến lược), cho biểu đồ UI."""
    conn = (conn or engine.get_conn()).cursor()
    cols = {}
    for r in latest_runs(conn, group):
        df = conn.execute("SELECT date, nav FROM dss.backtest_results WHERE run_id = ? AND strategy = ? ORDER BY date",
                          [r["run_id"], r["strategy"]]).df()
        cols[r["strategy"]] = df.set_index("date")["nav"]
    nav = pd.DataFrame(cols)
    return nav / nav.iloc[0] * 100 if len(nav) else nav


def drawdown(nav):
    """Chuỗi/DataFrame sụt giảm từ đỉnh (≤ 0): NAV/đỉnh luỹ kế − 1."""
    return nav / nav.cummax() - 1.0


def build(group="baseline", db=None, out=None):
    """Sinh .md và metrics.xlsx; trả (đường dẫn md, đường dẫn xlsx)."""
    conn = engine.get_conn(db)
    rows = latest_runs(conn, group)
    if not rows:
        raise ValueError(f"DB không có kết quả backtest cho nhóm {group}")
    out = Path(out) if out else ROOT / "reports"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    md_path, xl_path = out / FILES[group], out / "tables" / "metrics.xlsx"
    md_path.write_text(markdown(rows, group, str(db or engine.db_path())), encoding="utf-8")
    kw = {"mode": "a", "if_sheet_exists": "replace"} if xl_path.exists() else {}
    with pd.ExcelWriter(xl_path, engine="openpyxl", **kw) as xw:
        for name, df in sheets(rows).items():
            df.to_excel(xw, sheet_name=name)
    return md_path, xl_path


def main(argv=None):
    """Điểm vào dòng lệnh: sinh báo cáo và workbook từ DuckDB."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group", choices=sorted(FILES), default="baseline")
    ap.add_argument("--db", help="đường dẫn DuckDB (mặc định DB dự án)")
    ap.add_argument("--out", help="thư mục ghi (mặc định reports/)")
    a = ap.parse_args(argv)
    try:
        md, xl = build(a.group, a.db, a.out)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(md, xl)


if __name__ == "__main__":
    main()
