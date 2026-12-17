"""Trang 5 (Khuyến nghị): xem trước, chạy `run_recommendation` (ghi DB như Streamlit), duyệt, giải thích, Jev tham khảo, xuất file.

Logic hiển thị chép từ `app/ui/pages/5_Khuyen_nghi.py` (phần không dùng `st`). Khuyến nghị chính thức luôn là của hệ luật (Jev OFF);
Jev live chỉ chạy khi `jev_live.budget_status` cho phép và không đổi khuyến nghị.
"""
import re
import time
from typing import Literal

from fastapi import APIRouter, Path

from app.api import deps
from app.api.errors import ApiError
from app.api.files import attachment
from app.api.jsonutil import clean
from app.api.schemas import RUN_PATTERN, ApprovalIn, RunRefIn, WithSetup
from app.dss.monitoring import news_alerts as NA
from app.ui import assistant as A
from app.ui import basic, export
from app.ui import data as D
from app.ui import jev_live as JL

router = APIRouter(prefix="/recommendation")
LIGHT_KIND = {"Xanh": "ok", "Vàng": "warn", "Đỏ": "bad"}
JUDGE_VI = {"PASS": "Chấp nhận", "INCONCLUSIVE": "Chưa đủ tin cậy", "JEV_UNAVAILABLE": "Jev không khả dụng", "BLOCKED": "Bị chặn"}
ACT_JEV = {"REVIEW": "cần xem xét thủ công", **D.ACTION_VI}
PORT_JEV = {"CONSERVATIVE": "thận trọng", **D.PORTFOLIO_VI}
RunPath = Path(pattern=RUN_PATTERN)


def _payload(conn, b, setup, res, f, seconds, persisted):
    d = res.decision
    hold = b.ctx.shares * b.ctx.prices / b.ctx.nav
    out = {"persisted": persisted, "run_id": res.run_id if persisted else None, "as_of": b.ctx.as_of, "as_of_fmt": D.fmt_date(b.ctx.as_of),
           "seconds": seconds, "profile": setup.profile, "nav": float(b.ctx.nav), "nav_fmt": D.fmt_num(b.ctx.nav), "view_note": b.view_note,
           "has_view": b.view is not None, "lot": f["lot"], "horizon": f["horizon"], "levers": D.lever_rows(setup),
           "decision": {"status": d.status, "source": d.source, "action": d.action, "action_vi": D.ACTION_VI.get(d.action, d.action or "–"),
                        "portfolio": d.portfolio, "portfolio_vi": D.PORTFOLIO_VI.get(d.portfolio, d.portfolio or "–"),
                        "needs_review": bool(d.needs_review)},
           "blocked": d.source == "BLOCKED", "blocked_text": None, "card": None, "kpis": None,
           "explain": D.explain(f), "explain_plain": D.explain_plain(f), "facts": {k: v for k, v in f.items() if k != "as_of"}}
    if d.source == "BLOCKED":
        out["blocked_text"] = "Quyết định bị chặn: " + "; ".join(
            sorted({e.rule_id + " " + D.fmt_msg(e.message) for e in res.events if e.severity == "hard"})[:5])
    else:
        action = D.ACTION_VI.get(d.action, d.action or "–")
        who = "trợ lý Jev chọn trong các phương án đã qua luật an toàn" if d.source == "JEV" else "hệ luật an toàn quyết định"
        sub = (f"Phương án {D.PORTFOLIO_VI.get(d.portfolio, d.portfolio or '–')} · "
               + (f"{len(res.orders)} lệnh cần đặt" if res.orders else "không cần đặt lệnh") + f" · {who}")
        if d.needs_review:
            sub += " · nên xem xét thủ công trước khi làm theo"
        out["card"] = {"kind": "warn" if d.needs_review else ("info" if res.orders else "ok"), "key": "Khuyến nghị cho phiên kế tiếp",
                       "value": action[:1].upper() + action[1:], "sub": sub}
    if "vol" in f:
        light, text = basic.risk_light(f["vol"], basic.market_vol(b))
        out["light"] = {"label": light, "text": text, "kind": LIGHT_KIND.get(light)}
        out["kpis"] = [
            {"label": f"Lợi suất kỳ vọng ({f['horizon']} phiên)", "value": D.fmt_pct(f["exp_ret"]), "help": "Ước lượng Black–Litterman cho danh mục sau quyết định."},
            {"label": f"Độ lệch chuẩn ({f['horizon']} phiên)", "value": D.fmt_pct(f["vol"]), "help": "Mức dao động thường gặp của danh mục trong kỳ giữ."},
            {"label": "Đèn rủi ro", "value": light, "help": text + "."},
            {"label": "Mức lỗ ước tính (VaR 95%)", "value": f"{D.fmt_num(basic.var_vnd(f['vol'], b.ctx.nav))} đ",
             "help": f"Khoảng 1 trong 20 kỳ {f['horizon']} phiên có thể lỗ nhiều hơn mức này (ước theo phân phối chuẩn)."}]
        out["exp_ret"], out["vol"] = f["exp_ret"], f["vol"]
    out["judge_table"] = [{"label": k, "value": v} for k, v in zip(
        ["Trạng thái Judge", "Nguồn quyết định", "Hành động", "Phương án chọn", "Cần xem xét thủ công"],
        [d.status, d.source, D.ACTION_VI.get(d.action, d.action or "–"), d.portfolio or "–", "Có" if d.needs_review else "Không"],
        strict=True)]
    out["warnings"] = [{"rule": e.rule_id, "candidate": e.candidate or "Cả phiên", "message": D.fmt_msg(e.message)} for e in res.warnings]
    out["orders"] = [{"ticker": o.ticker, "side": o.side, "side_vi": "Mua" if o.side == "BUY" else "Bán", "shares": o.shares,
                      "est_value": o.est_value, "shares_fmt": D.fmt_num(o.shares), "value_fmt": D.fmt_num(o.est_value)} for o in res.orders]
    hard = [e for e in res.events if e.severity == "hard" and e.rule_id in ("R07", "R08", "R09")]
    out["adjust_notes"] = [e.rule_id + " " + D.fmt_msg(e.message) for e in hard]
    out["weights"] = None
    if d.weights is not None:
        after = d.weights if res.orders else hold
        if not res.orders and not (after > 1e-6).any():
            out["weights"] = {"mode": "all_cash"}
        elif not res.orders:
            w = D.weight_table(list(b.ctx.tickers), {"Tỷ trọng": after})["Tỷ trọng"]
            out["weights"] = {"mode": "unchanged", "table": w.to_frame(), "table_fmt": w.to_frame().map(D.fmt_pct),
                              "cash": max(0.0, 1.0 - float(after.sum())), "cash_fmt": D.fmt_pct(max(0.0, 1.0 - float(after.sum())), 1)}
        else:
            w = D.weight_table(list(b.ctx.tickers), {"Hiện tại": hold, "Sau quyết định": after})
            out["weights"] = {"mode": "change", "table": w, "table_fmt": w.map(D.fmt_pct)}
    held = NA.held_tickers(b.ctx.tickers, hold, d.weights, res.orders)
    out["news_alerts"] = {"tickers": held, **NA.safe_alerts(conn.cursor(), b.ctx.as_of, held)}
    out["approval"] = D.approval_of(conn, res.run_id) if persisted else None
    return clean(out)


@router.post("/preview")
def preview(body: WithSetup, *, conn: deps.Db):
    """Xem trước khuyến nghị (cùng chuỗi bước của `decide_session`, Jev OFF) mà KHÔNG ghi DB."""
    deps.require_data(conn)
    setup = deps.resolve_setup(conn, body.setup)
    b = deps.get_bundle(conn, setup)
    t0 = time.perf_counter()
    _, res = deps.solve(A.preview, b)
    return _payload(conn, b, setup, res, D.facts_of(b, res), time.perf_counter() - t0, False)


@router.post("/run")
def run(body: WithSetup, *, conn: deps.Db):
    """Chạy khuyến nghị: `run_recommendation` ghi DB dưới run_id mới `rec_<ngày>_<mã>` như nút "Chạy khuyến nghị" của Streamlit."""
    deps.require_data(conn)
    setup = deps.resolve_setup(conn, body.setup)
    b = deps.get_bundle(conn, setup)
    t0 = time.perf_counter()
    res = deps.solve(D.run_recommendation, conn, b)
    seconds = time.perf_counter() - t0
    f = D.facts_of(b, res)
    deps.RECS.put(res.run_id, {"res": res, "facts": f, "seconds": seconds, "weights": list(b.ctx.tickers),
                               "hold": b.ctx.shares * b.ctx.prices / b.ctx.nav, "as_of": b.ctx.as_of, "setup": setup})
    return _payload(conn, b, setup, res, f, seconds, True)


def _rec(run_id):
    rec = deps.RECS.get(run_id)
    if rec is None:
        raise ApiError(404, "Không tìm thấy khuyến nghị này (chưa chạy hoặc đã hết hạn). Bấm Chạy khuyến nghị để tính lại.")
    return rec


def _fresh(conn, run_id):
    """Như Streamlit (`rec["as_of"] != b.ctx.as_of` ⇒ huỷ): khuyến nghị tính ở phiên dữ liệu cũ thì không dùng được nữa. Trả (rec, bundle)."""
    rec = _rec(run_id)
    b = deps.get_bundle(conn, rec["setup"])
    if rec["as_of"] != b.ctx.as_of:
        raise ApiError(409, "Dữ liệu đã sang phiên mới nên khuyến nghị cũ bị huỷ (không thể phê duyệt hay xem lại). "
                            "Chạy lại khuyến nghị để tính lại.")
    return rec, b


@router.get("/{run_id}")
def get_recommendation(run_id: str = RunPath, *, conn: deps.Db):
    """Nội dung như `/run` cho một khuyến nghị đã chạy còn trong bộ nhớ tạm (để trang mở lại không phải chạy lại)."""
    rec, b = _fresh(conn, run_id)
    return _payload(conn, b, rec["setup"], rec["res"], rec["facts"], rec["seconds"], True)


@router.get("/{run_id}/approval")
def get_approval(run_id: str = RunPath, *, conn: deps.Db):
    """Trạng thái duyệt đã ghi của khuyến nghị (null nếu chưa duyệt)."""
    return clean({"run_id": run_id, "approval": D.approval_of(conn, run_id)})


@router.post("/{run_id}/approval")
def set_approval(body: ApprovalIn, run_id: str = RunPath, *, conn: deps.Db):
    """Phê duyệt/Bỏ qua: ghi `dss.approvals` qua `data.save_approval`; không gửi lệnh ra thị trường. Quyết định bị chặn không phê duyệt được."""
    rec, _ = _fresh(conn, run_id)
    if body.decision == "APPROVE" and rec["res"].decision.source == "BLOCKED":
        raise ApiError(409, "Quyết định bị chặn nên không thể phê duyệt.")
    D.save_approval(conn, run_id, body.decision)
    return clean({"run_id": run_id, "approval": D.approval_of(conn, run_id)})


@router.get("/{run_id}/export/{kind}")
def export_rec(kind: Literal["xlsx", "pdf", "csv"], run_id: str = RunPath, *, conn: deps.Db):
    """Xuất báo cáo khuyến nghị: Excel, PDF hoặc CSV lệnh (cùng hàm `export.*` với nút tải của trang 5)."""
    rec, _ = _fresh(conn, run_id)
    lot = rec["facts"]["lot"]
    if kind == "xlsx":
        return attachment(export.to_excel(rec, lot, sectors=D.market_info(conn)[3]), f"khuyen_nghi_{run_id}.xlsx", "xlsx")
    if kind == "pdf":
        return attachment(export.to_pdf(rec, lot), f"khuyen_nghi_{run_id}.pdf", "pdf")
    return attachment(export.orders_csv(rec, lot), f"lenh_{run_id}.csv", "csv")


def _jev_gate(conn):
    ok, why, spent, budget = JL.budget_status(conn)
    msg = None
    if not ok:
        msg = {"no_key": "Chưa có khoá OPENROUTER_API_KEY trong .env nên không gọi được Jev.",
               "no_budget": "Chưa đặt JEV_BUDGET_USD trong .env nên không gọi được Jev."}.get(why)
        if msg is None:
            msg = ("Jev bị khoá trên bản demo này." if budget == 0 else
                   f"Đã dùng {D.fmt_num(spent, 4)} / {D.fmt_num(budget, 2)} USD ngân sách Jev: tăng JEV_BUDGET_USD trong .env rồi "
                   "khởi động lại ứng dụng.")
    return ok, why, spent, budget, msg


@router.get("/jev/status")
def jev_status(conn: deps.Db):
    """Cổng ngân sách Jev (không gửi request nào): được gọi không, lý do, đã tiêu/ngân sách USD."""
    ok, why, spent, budget, msg = _jev_gate(conn)
    return clean({"allowed": ok, "reason": why, "spent_usd": spent, "budget_usd": budget, "message": msg})


def _nums(text):
    return re.sub(r"\d+\.\d{3,}", lambda m: D.fmt_num(float(m.group()), 2), text)


def _jev_payload(jl, d):
    v, dj, main = jl.decision.verdict, jl.decision, jl.main
    base = {"jev_run_id": jl.run_id, "seconds": jl.seconds, "usd": jl.usd, "n_calls": len(jl.calls),
            "n_cache": sum(c["cache_hit"] for c in jl.calls), "model": jl.calls[0]["model"] if jl.calls else None}
    if main is None:
        return {**base, "answered": False, "message": f"Jev không trả lời được ({'; '.join(v.reasons) if v else 'không rõ lý do'}). "
                                                      "Khuyến nghị ở trên không đổi."}
    act, port = main.get("Q_ACTION") or {}, main.get("Q_PORTFOLIO") or {}
    th = jl.thresholds
    pc = th.get("prob_calibration") or {}
    a_cal = JL.calibrated_conf(act.get("choice"), act.get("probabilities"), JL.ACTION_CLASSES, pc.get("action"))
    probs = {}
    for key, lab in (("Q_ACTION", ACT_JEV), ("Q_PORTFOLIO", PORT_JEV)):
        p = JL.probs_table(main, key)
        probs[key] = [{"choice": k, "label": lab.get(k, k), "p": x, "fmt": D.fmt_pct(x, 0)} for k, x in p.items()]
    extra = {label: (main.get(key) or {}).get("noul") for key, label in
             (("Q_VIEW_TRUST", "tin nhận định mô hình"), ("Q_ALERT", "mức cảnh báo rủi ro"))}
    return {**base, "answered": True,
            "jev_action": ACT_JEV.get(act.get("choice"), act.get("choice") or "–"),
            "jev_portfolio": PORT_JEV.get(port.get("choice"), port.get("choice") or "–"),
            "judge": JUDGE_VI.get(v.status, v.status) if v else "–",
            "if_applied": PORT_JEV.get(dj.portfolio, dj.portfolio or "–"), "applied_source": dj.source,
            "rules_portfolio": PORT_JEV.get(d.portfolio, d.portfolio or "–"), "same_as_rules": dj.portfolio == d.portfolio,
            "confidence": {"action": D.fmt_pct(act.get("confidence"), 0), "action_calibrated": None if a_cal is None else D.fmt_pct(a_cal, 0),
                           "portfolio": D.fmt_pct(port.get("confidence"), 0), "theta_hi": D.fmt_num(th.get("theta_hi"), 2)},
            "probabilities": probs, "extra": {k: D.fmt_pct(x, 0) for k, x in extra.items() if x is not None},
            "reasons": _nums("; ".join(v.reasons if v else []))}


@router.post("/jev/ask")
def jev_ask(body: RunRefIn, *, conn: deps.Db):
    """Một lượt hỏi Jev tham khảo cho khuyến nghị đã chạy. Chỉ gọi khi cổng ngân sách mở; không đổi khuyến nghị, không ghi quyết định/lệnh."""
    ok, _, _, _, msg = _jev_gate(conn)
    if not ok:
        raise ApiError(403, msg)
    setup = deps.resolve_setup(conn, body.setup)
    rec = _rec(body.run_id)
    if rec["setup"] != setup:
        raise ApiError(409, "Thiết lập đã đổi so với lần chạy khuyến nghị này; bấm Chạy khuyến nghị để tính lại.")
    _, b = _fresh(conn, body.run_id)
    jl = JL.ask_jev(conn, b, **JL.reject_kwargs(setup))
    return clean(_jev_payload(jl, rec["res"].decision))

