"""Trang 1–3: trạng thái dữ liệu, tổng quan thị trường, thiết lập, phương án danh mục. Chỉ bọc hàm của `app/ui/data.py`, `basic.py`."""
from typing import Literal

import pandas as pd
from fastapi import APIRouter

from app.api import deps
from app.api.jsonutil import clean, frame, items
from app.api.schemas import ProfileIn, SetupIn, WithSetup
from app.config import load_settings
from app.ui import basic, charts
from app.ui import data as D

router = APIRouter()

PROFILE_TEXT = {"Thận trọng": "ưu tiên giữ vốn, chấp nhận lợi nhuận thấp hơn",
                "Cân bằng": "cân đối giữa an toàn và sinh lời",
                "Tăng trưởng": "chấp nhận dao động lớn để theo đuổi lợi nhuận cao hơn"}
OPT_VI = {"HOLD": "Giữ nguyên", "MIN_VAR": "Rủi ro thấp nhất", "CONSERVATIVE": "Thận trọng", "BALANCED": "Cân bằng",
          "GROWTH": "Tăng trưởng", "MAX_RET": "Lợi suất cao"}


def _status(conn):
    s = D.data_status(conn, deps.today(conn))
    return {"latest": s["latest"], "latest_fmt": D.fmt_date(s["latest"]), "lag": s["lag"], "locked": s["lag"] > 1,
            "n_latest": s["n_latest"], "today": deps.today(conn), "demo": D.demo_mode(), "flag_counts": frame(s["flag_counts"], index=False),
            "flag_rows": frame(s["flag_rows"], index=False)}


@router.get("/status")
def status(conn: deps.Db):
    """Trạng thái dữ liệu: ngày giá mới nhất, số phiên trễ (≥ 2 thì khuyến nghị bị khoá), số mã có giá, cờ chất lượng."""
    deps.require_data(conn)
    return clean(_status(conn))


@router.get("/market/overview")
def overview(period: Literal["W", "M", "Q"] = "M", *, conn: deps.Db):
    """Tổng quan thị trường kỳ tuần/tháng/quý (trang 1) kèm các chuỗi đã định dạng vi-VN."""
    deps.require_data(conn)
    ov = deps.MISC.get_or_build(("ov", deps.db_key(conn), period), lambda: D.market_overview(conn, period))
    stt = _status(conn)
    ir, chart = ov["index_return"], ov["index_chart"]
    vol20, volp = ov["vol20"], ov["vol_period"]
    spark = lambda c: chart[c].tail(60).tolist() if c in chart else None
    kpis = [
        {"label": "VN30-Index trong kỳ", "value": D.fmt_pct(ir.get("VN30")), "help": "Lợi suất chỉ số VN30 từ phiên cuối kỳ trước tới phiên mới nhất.",
         "chart": spark("VN30")},
        {"label": "VNINDEX trong kỳ", "value": D.fmt_pct(ir.get("VNINDEX")), "help": None, "chart": spark("VNINDEX")},
        {"label": "Mã VN30 tăng giá", "value": D.fmt_pct(ov["breadth"], 0), "help": "Tỷ lệ mã trong rổ VN30 tăng giá trong kỳ (độ rộng thị trường).",
         "chart": None},
        {"label": "Biến động VN30 (năm hoá)", "value": D.fmt_pct(vol20.get("VN30"), 1),
         "help": "Độ lệch chuẩn lợi suất ngày 20 phiên gần nhất, năm hoá.", "chart": None}]
    expert_table = pd.DataFrame({"Lợi suất trong kỳ": [D.fmt_pct(ir.get(c)) for c in ("VN30", "VNINDEX")],
                                 "Biến động thực hiện (năm hoá, trong kỳ)": [D.fmt_pct(volp.get(c)) for c in ("VN30", "VNINDEX")],
                                 "Biến động thực hiện (năm hoá, 20 phiên)": [D.fmt_pct(vol20.get(c)) for c in ("VN30", "VNINDEX")]},
                                index=["VN30-Index", "VNINDEX"])
    return clean({
        "period": period, "period_label": D.PERIODS[period], "period_start": ov["period_start"], "period_end": ov["period_end"],
        "period_start_fmt": D.fmt_date(ov["period_start"]), "period_end_fmt": D.fmt_date(ov["period_end"]), "as_of": ov["as_of"],
        "status": stt, "kpis": kpis, "expert_table": expert_table,
        "index_return": ir, "breadth": ov["breadth"], "vol20": vol20, "vol_period": volp,
        "index_chart": chart.rename(columns={"VN30": "VN30-Index"}), "bench": "VNINDEX",
        "sector_return": items(ov["sector_return"], D.fmt_pct) if ov["sector_return"] is not None else [],
        "top_gain": items(ov["top_gain"], D.fmt_pct), "top_loss": items(ov["top_loss"], D.fmt_pct),
        "colors": {"palette": charts.COLORS, "bench": charts.BENCH}})


@router.get("/market/info")
def market_info(conn: deps.Db):
    """Thông tin thị trường cho form thiết lập: mã, ngành, giá cuối (ffill), thành viên VN30, mã giao dịch được."""
    deps.require_data(conn)
    as_of, members, last_px, sectors, tradable = D.market_info(conn)
    rows = [{"ticker": t, "sector": sectors.get(t), "last_price": last_px.get(t), "member": t in members, "tradable": t in tradable}
            for t in sorted(last_px.index)]
    return clean({"as_of": as_of, "as_of_fmt": D.fmt_date(as_of), "tickers": rows, "sectors": sorted(set(sectors.values()))})


@router.get("/setup/defaults")
def setup_defaults(conn: deps.Db):
    """Hồ sơ, λ/g_max mặc định theo hồ sơ, thiết lập mặc định, bộ câu hỏi chọn hồ sơ, giới hạn đầu vào, chú giải."""
    s = load_settings()
    profiles = {name: {"risk_lambda": float(p["lambda"]), "g_max": float(p["g_max"]), "text": PROFILE_TEXT.get(name, name)}
                for name, p in s["profiles"].items()}
    return clean({"profiles": profiles, "default": deps.setup_dict(D.default_setup(settings=s)),
                  "defaults_by_profile": {n: deps.setup_dict(D.default_setup(n, s)) for n in s["profiles"]},
                  "questions": [{"question": q, "options": o} for q, o in basic.QUESTIONS],
                  "limits": {"max_capital": D.MAX_CAPITAL, "lambda_max": D.LAMBDA_MAX, "max_holdings": 30},
                  "levers": {"ranges": {k: {"label": v[0], "min": v[1], "max": v[2]} for k, v in D.LEVERS.items()},
                             "defaults_by_profile": {n: D.lever_defaults(n, s) for n in s["profiles"]}},
                  "view_models": {"B4": "B4 Hypernetwork-LSTM", "B3": "B3 LSTM", "none": "Không dùng (chỉ π)"},
                  "glossary": basic.GLOSSARY, "periods": D.PERIODS})


@router.post("/setup/suggest-profile")
def suggest_profile(body: ProfileIn):
    """Gợi ý hồ sơ từ 4 câu trả lời (`basic.profile_from_answers`)."""
    p = basic.profile_from_answers(body.answers)
    return {"profile": p, "text": PROFILE_TEXT.get(p, "")}


@router.post("/setup/check")
def check_setup(body: SetupIn, *, conn: deps.Db):
    """Kiểm tra thiết lập bằng `data.check_setup` như trang 2: lỗi theo trường, hoặc thiết lập chuẩn hoá kèm giá trị cổ phiếu và tiền mặt."""
    deps.require_data(conn)
    info = D.market_info(conn)
    new, errs = D.check_setup(body.capital, body.profile, body.risk_lambda, body.w_max, body.g_max, body.holdings_frame(), info,
                              body.view_model, levers=body.levers())
    out = {"ok": new is not None, "errors": errs, "setup": None, "holdings_value": None, "cash": None}
    if new is not None:
        px = info[2]
        value = sum(n * float(px.get(t, 0.0)) for t, n in new.holdings)
        out.update(setup=deps.setup_dict(new), holdings_value=value, cash=body.capital - value,
                   holdings_value_fmt=D.fmt_num(value), cash_fmt=D.fmt_num(body.capital - value),
                   capital_fmt=D.fmt_num(body.capital),
                   card={"kind": "info", "key": f"Hồ sơ {new.profile}", "value": PROFILE_TEXT.get(new.profile, new.profile).capitalize(),
                         "sub": f"Tối đa {D.fmt_pct(new.w_max, 0)} vốn vào một mã, {D.fmt_pct(new.g_max, 0)} vào một ngành · mức ngại rủi ro λ = "
                                f"{D.fmt_num(new.risk_lambda, 1)}"})
    return clean(out)


@router.post("/portfolio/candidates")
def candidates(body: WithSetup, with_frontier: bool = False, *, conn: deps.Db):
    """Trang 3: bảng phương án (chuyên gia và cơ bản), tỷ trọng theo mã, kết quả luật cứng, biên hiệu quả (`with_frontier=true`)."""
    deps.require_data(conn)
    setup = deps.resolve_setup(conn, body.setup)
    b = deps.get_bundle(conn, setup)
    cands, d, _ = deps.solve(D.evaluate, b)
    H = b.cfg["settings"]["portfolio"]["rebalance_every_h"]
    bad = [c.name for c in cands if not c.passed_hard_rules]
    basic_tbl = pd.DataFrame([{"Phương án": OPT_VI.get(c.name, c.name),
                               f"Lợi suất kỳ vọng ({H} phiên)": D.fmt_pct(c.metrics["exp_ret_h"]),
                               "Độ lệch chuẩn": D.fmt_pct(c.metrics["vol_h"]),
                               "VaR 95% (đồng)": D.fmt_num(basic.var_vnd(c.metrics["vol_h"], b.ctx.nav)),
                               "Số mã": int((c.weights > 1e-6).sum()),
                               "Đạt điều kiện an toàn": "Có" if c.passed_hard_rules else "Không"} for c in cands]).set_index("Phương án")
    w = D.weight_table(b.ctx.tickers, {c.name: c.weights for c in cands})
    out = {"as_of": b.ctx.as_of, "as_of_fmt": D.fmt_date(b.ctx.as_of), "profile": setup.profile, "w_max": setup.w_max, "g_max": setup.g_max,
           "view_note": b.view_note, "has_view": b.view is not None, "horizon": H, "labels": OPT_VI,
           "candidates": [{"name": c.name, "label": OPT_VI.get(c.name, c.name), "passed_hard_rules": bool(c.passed_hard_rules),
                           "metrics": c.metrics} for c in cands],
           "table_expert": D.candidate_table(cands, d.events), "table_basic": basic_tbl, "violating": bad,
           "violations": [{"rule": e.rule_id, "candidate": e.candidate, "message": D.fmt_msg(e.message)}
                          for e in d.events if e.severity == "hard" and e.candidate],
           "weights": w, "weights_fmt": w.map(D.fmt_pct), "frontier": None, "frontier_error": None}
    if with_frontier:
        try:
            f = deps.solve(D.frontier, b)
            out["frontier"] = {"curve": f["curve"], "corners": f["corners"],
                               "points": {c.name: {"vol": c.metrics["vol_h"], "ret": c.metrics["exp_ret_h"]} for c in cands}}
        except ValueError as e:
            out["frontier_error"] = f"Không dựng được biên hiệu quả: {D.fmt_msg(e)}"
    return clean(out)

