"""Trang 6 (Backtest) và 7 (Dữ liệu và mô hình): chỉ đọc DuckDB qua hàm của `app/ui/data.py`.

Logic chép từ `app/ui/pages/6_Backtest.py`, `7_Du_lieu_mo_hinh.py` (phần không dùng `st`).
"""
import pandas as pd
from fastapi import APIRouter, Path

from app.api import deps
from app.api.errors import ApiError
from app.api.files import attachment
from app.api.jsonutil import clean
from app.api.schemas import RUN_PATTERN
from app.backtest import report
from app.config import ROOT
from app.models import retrain
from app.ui import data as D

router = APIRouter()
FLAG_VI = {"BAD_JUMP": "Giá nhảy bất thường", "BAD_PRICE": "Giá không hợp lệ"}
MODE_VI = {"full": "Tải toàn bộ", "incremental": "Cập nhật"}
STATUS_VI = {"OK": "Thành công", "ERROR": "Lỗi", "PARTIAL": "Một phần"}
METRICS_XLSX = ROOT / "reports" / "tables" / "metrics.xlsx"


@router.get("/backtest/runs")
def backtest_runs(conn: deps.Db):
    """Các run backtest có chỉ số (mới nhất trước) và chỉ số run mặc định (run có nhiều chiến lược nhất)."""
    runs = D.backtest_runs(conn)
    if runs.empty:
        return {"runs": None, "default": None, "message": "Chưa có kết quả backtest trong cơ sở dữ liệu. Chạy "
                "`PYTHONPATH=. python scripts/run_backtest.py baseline` (job dài) rồi tải lại trang."}
    n_strat = runs["strategies"].str.count(",") + 1
    return clean({"runs": runs.assign(label_expert=[f"{r.run_id} ({r.strategies})" for r in runs.itertuples()],
                                      label_basic=[f"{r.created_at:%d/%m/%Y %H:%M} · {r.strategies}" for r in runs.itertuples()]),
                  "default": int(n_strat.to_numpy().argmax()), "message": None})


@router.get("/backtest/runs/{run_id}")
def backtest_run(run_id: str = Path(pattern=RUN_PATTERN), *, conn: deps.Db):
    """Một run: metadata, chỉ số theo chiến lược (số thực và chuỗi), NAV quy về 100 kèm VN30-Index, drawdown, bảng chỉ số."""
    rows = D.run_rows(conn, run_id)
    if not rows:
        raise ApiError(404, "Không tìm thấy lần chạy backtest này.")
    cfg = rows[0]["config"]
    nav = D.run_nav(conn, run_id)
    strategies = [r["strategy"] for r in rows]
    perf = {}
    for r in rows:
        p = r["metrics"].get("performance") or {}
        perf[r["strategy"]] = {k: {"value": p.get(k), "fmt": D._fmt_metric(k, p.get(k))} for k in ("ann_return", "sharpe", "mdd", "final_nav")}
    out = {"run_id": run_id, "created_at": rows[0]["created_at"], "git_commit": str(rows[0]["git_commit"])[:8], "seed": cfg.get("seed"),
           "end": cfg.get("end"), "end_fmt": D.fmt_date(cfg["end"]) if cfg.get("end") else None, "jev_mode": cfg.get("jev_mode"),
           "historical": (cfg.get("backtest") or {}).get("universe") == "historical",
           "strategies": [{"code": s, "label": D.strategy_label(s)} for s in strategies], "performance": perf,
           "nav": None, "drawdown": None, "vn30_name": "VN30-Index", "universe_note": report.universe_note(rows),
           "basic_table": D.basic_metric_table(rows), "expert_tables": D.readable_tables(D.metric_tables(rows)),
           "has_metrics_xlsx": METRICS_XLSX.is_file(),
           "nav_sparks": {s: nav[s].iloc[::5].tolist() for s in strategies if s in nav}}
    if not nav.empty:
        shown = nav.copy()
        vn30 = D.index_series(conn, nav.index.min(), nav.index.max())
        if len(vn30):
            vn30 = vn30.reindex(pd.to_datetime(nav.index)).ffill()
            shown["VN30-Index"] = (vn30 / vn30.dropna().iloc[0] * 100).to_numpy()
        out.update(nav=shown, drawdown=report.drawdown(nav))
    return clean(out)


@router.get("/backtest/metrics.xlsx")
def metrics_xlsx():
    """Tải reports/tables/metrics.xlsx nếu có (đường dẫn cố định phía server)."""
    if not METRICS_XLSX.is_file():
        raise ApiError(404, "Chưa có reports/tables/metrics.xlsx. Tạo bằng `PYTHONPATH=. python -m app.backtest.report --group all`.")
    return attachment(METRICS_XLSX.read_bytes(), "metrics.xlsx", "xlsx")


@router.get("/data-model")
def data_model(conn: deps.Db):
    """Trang 7: trạng thái dữ liệu, cờ chất lượng, nhật ký tải, S_i từng mã, phiên bản mô hình (huấn luyện lại), lịch sử gọi Jev."""
    deps.require_data(conn)
    s = D.data_status(conn, deps.today(conn))
    log = D.ingestion_summary(conn)
    last = log.iloc[0] if not log.empty else None
    if last is not None and pd.isna(last["finished_at"]):
        last = last.copy()
        last["finished_at"] = last["started_at"]
    last_when = None if last is None or pd.isna(last["finished_at"]) else f"{pd.Timestamp(last['finished_at']):%H:%M %d/%m}"
    kpis = [
        {"label": "Phiên dữ liệu mới nhất", "value": D.fmt_date(s["latest"]), "help": "Ngày giao dịch gần nhất có giá đóng cửa trong cơ sở dữ liệu."},
        {"label": "Chậm so với hôm nay", "value": "Không chậm" if s["lag"] == 0 else f"{s['lag']} phiên",
         "help": "Số phiên làm việc chưa có dữ liệu; từ 2 phiên trở lên khuyến nghị sẽ bị khoá."},
        {"label": "Lần tải gần nhất", "value": last_when or "–",
         "help": None if last is None else f"{MODE_VI.get(last['mode'], last['mode'])}: {STATUS_VI.get(last['status'], last['status'])}."},
        {"label": "Dòng giá bị gắn cờ", "value": D.fmt_num(len(s["flag_rows"])), "help": "Dòng giá bị loại khỏi tính toán vì bất thường."}]
    fr = s["flag_rows"].copy()
    fr["date"] = pd.to_datetime(fr["date"]).dt.strftime("%d/%m/%Y")
    fr_basic = fr.assign(quality_flag=fr["quality_flag"].map(lambda f: FLAG_VI.get(f, f))).rename(
        columns={"ticker": "Mã", "date": "Ngày", "quality_flag": "Vấn đề"})
    when = pd.to_datetime(log["finished_at"].fillna(log["started_at"])) if not log.empty else None
    log_basic = None if log.empty else pd.DataFrame({
        "Thời điểm": when.dt.strftime("%H:%M %d/%m/%Y"), "Kiểu": log["mode"].map(lambda m: MODE_VI.get(m, m)),
        "Số dòng": log["rows"].map(D.fmt_num), "Kết quả": log["status"].map(lambda x: STATUS_VI.get(x, x))}).head(8)
    run_id, sk = D.skill_table(conn)
    skill_basic = []
    if run_id is not None:
        names = {"B3": "LSTM (B3)", "B4": "Hypernetwork-LSTM (B4)"}
        for m, g in sk.groupby("model"):
            skill_basic.append({"model": m, "label": names.get(m, m), "as_of": D.fmt_date(g["rebalance_date"].iloc[0]),
                                "kept": int(g["kept"].sum()), "n": len(g)})
    has_reg = conn.cursor().execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'model' "
                                    "AND table_name = 'retrain_registry'").fetchone()[0]
    reg = retrain.list_registry(conn.cursor()) if has_reg else None
    reg_basic = []
    if reg is not None and not reg.empty:
        for m, g in reg.groupby("model_name"):
            ch = g[g["status"] == "champion"]
            r = (ch if len(ch) else g).iloc[0]
            reg_basic.append({"model": m, "trained_at": D.fmt_date(r["trained_at"].date()), "data_cutoff": D.fmt_date(r["data_cutoff"])})
    jc = D.jev_calls(conn)
    return clean({
        "status": {"latest": s["latest"], "lag": s["lag"], "n_latest": s["n_latest"]}, "kpis": kpis,
        "flag_rows": fr, "flag_rows_basic": fr_basic, "flag_vi": FLAG_VI,
        "ingestion": log if not log.empty else None, "ingestion_basic": log_basic,
        "skill": None if run_id is None else {"run_id": run_id, "table": sk, "as_of": D.fmt_date(sk["rebalance_date"].iloc[0]), "basic": skill_basic},
        "registry": None if reg is None or reg.empty else reg.drop(columns=["artifact_path"]), "registry_basic": reg_basic,
        "jev_calls": None if jc.empty else jc, "jev_total_usd": float(jc["usd"].sum()) if not jc.empty else 0.0,
        "jev_total_usd_fmt": D.fmt_num(float(jc["usd"].sum()), 4) if not jc.empty else D.fmt_num(0.0, 4)})

