"""Trang 5: chạy decide_session (Jev OFF, hệ luật), trạng thái Judge, cảnh báo, lệnh lô 100, diễn giải mẫu văn bản, phê duyệt.

Cơ bản: thẻ quyết định + thẻ số (lợi suất kỳ vọng, độ lệch chuẩn, đèn rủi ro, VaR) + biểu đồ tỷ trọng. Chuyên gia: bảng Judge/nguồn,
cảnh báo từng luật, mã lần chạy và ghi chú giả định. Quyết định giống nhau ở cả hai chế độ.
Chuyên gia: "Hỏi Jev (tham khảo)" gọi Jev thật một lượt theo chuỗi ENFORCE để xem Jev/Judge kết luận gì; không đổi khuyến nghị.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import streamlit as st

from app.dss.monitoring import news_alerts as NA
from app.ui import basic, charts, common, export
from app.ui import data as D
from app.ui import jev_live as JL

PORTFOLIO_VI = D.PORTFOLIO_VI
LIGHT_KIND = {"Xanh": "ok", "Vàng": "warn", "Đỏ": "bad"}
APPROVAL_VI = {"APPROVE": "Phê duyệt", "SKIP": "Bỏ qua", "USER": "Chọn phương án của tôi"}

conn = common.get_conn()
expert = common.mode_switch()
common.require_data(conn)
setup, saved = common.current_setup(conn)
k = common.key(conn)
with common.guard("Không dựng được bối cảnh quyết định"):
    b = common.bundle(k, setup, D.today(conn), conn)

st.title("Khuyến nghị")
common.lead(f"Dữ liệu phiên {D.fmt_date(b.ctx.as_of)} · hồ sơ {setup.profile} · vốn {D.fmt_num(b.ctx.nav)} đồng")
common.show_setup_note(saved)
with st.expander("Tham số đang dùng"):
    for r in D.lever_rows(setup):
        st.markdown(f"- {r['label']}: **{r['value_fmt']}**" + (" (đã chỉnh)" if r["custom"] else " (mặc định)"))
if expert:
    st.info("Trạng thái Jev: tắt (chế độ OFF). Quyết định do hệ luật đưa ra, chưa gọi Jev; trạng thái Judge hiển thị là OFF.")
    st.caption(b.view_note)
else:
    st.info("Khuyến nghị do hệ luật an toàn đưa ra từ các phương án đã kiểm tra; trợ lý Jev đang tắt.")
    if b.view is None:
        st.caption("Chưa có nhận định của mô hình dự báo nên lợi suất kỳ vọng lấy theo mức cân bằng thị trường (π).")

if st.button("Chạy khuyến nghị", type="primary", icon=":material/play_arrow:"):
    t0 = time.perf_counter()
    try:
        with st.spinner("Đang tính khuyến nghị"):
            res = D.run_recommendation(conn, b)
        st.session_state["rec"] = {"res": res, "facts": D.facts_of(b, res), "seconds": time.perf_counter() - t0,
                                   "weights": b.ctx.tickers, "hold": b.ctx.shares * b.ctx.prices / b.ctx.nav,
                                   "as_of": b.ctx.as_of, "setup": setup}
    except Exception as e:                      # noqa: BLE001
        st.session_state.pop("rec", None)
        st.error(f"Không tính được khuyến nghị: {e}")

rec = st.session_state.get("rec")
if rec is not None and (rec["setup"] != setup or rec["as_of"] != b.ctx.as_of):
    st.session_state.pop("rec")
    rec = None
    st.warning("Thiết lập hoặc ngày dữ liệu đã đổi so với lần chạy trước nên khuyến nghị cũ bị huỷ (không thể phê duyệt). "
               "Bấm Chạy khuyến nghị để tính lại.")
if rec is None:
    st.write("Bấm **Chạy khuyến nghị** để tính quyết định cho ngày dữ liệu mới nhất (khoảng một giây).")
    st.stop()

res, d, f = rec["res"], rec["res"].decision, rec["facts"]
if expert:
    st.caption(f"Lần chạy {res.run_id}, tính trong {D.fmt_num(rec['seconds'], 2)} giây.")

if d.source == "BLOCKED":
    st.error("Quyết định bị chặn: " + "; ".join(sorted({e.rule_id + " " + D.fmt_msg(e.message) for e in res.events if e.severity == "hard"})[:5]))
elif not expert:
    action = D.ACTION_VI.get(d.action, d.action or "–")
    who = "trợ lý Jev chọn trong các phương án đã qua luật an toàn" if d.source == "JEV" else "hệ luật an toàn quyết định"
    sub = (f"Phương án {PORTFOLIO_VI.get(d.portfolio, d.portfolio or '–')} · "
           + (f"{len(res.orders)} lệnh cần đặt" if res.orders else "không cần đặt lệnh") + f" · {who}")
    if d.needs_review:
        sub += " · nên xem xét thủ công trước khi làm theo"
    common.card("warn" if d.needs_review else ("info" if res.orders else "ok"), "Khuyến nghị cho phiên kế tiếp",
                action[:1].upper() + action[1:], sub)

if not expert and "vol" in f:
    light, text = basic.risk_light(f["vol"], basic.market_vol(b))
    common.kpis([
        (f"Lợi suất kỳ vọng ({f['horizon']} phiên)", D.fmt_pct(f["exp_ret"]), None, "Ước lượng Black–Litterman cho danh mục sau quyết định."),
        (f"Độ lệch chuẩn ({f['horizon']} phiên)", D.fmt_pct(f["vol"]), None, "Mức dao động thường gặp của danh mục trong kỳ giữ."),
        ("Đèn rủi ro", light, None, text + "."),
        ("Mức lỗ ước tính (VaR 95%)", f"{D.fmt_num(basic.var_vnd(f['vol'], b.ctx.nav))} đ", None,
         f"Khoảng 1 trong 20 kỳ {f['horizon']} phiên có thể lỗ nhiều hơn mức này (ước theo phân phối chuẩn)."),
    ])

st.subheader("Diễn giải")
st.write(D.explain(f) if expert else D.explain_plain(f))
if b.prefs:
    st.write("Khuyến nghị này đã tính theo sở thích của bạn (đặt ở trang Thiết lập):")
    for line in D.prefs_lines(setup):
        st.markdown(f"- {line}")
    if expert:
        st.caption("Nhận định của bạn thay nhận định mô hình ở mã đó (A101); cận tỷ trọng là ràng buộc cứng với mọi phương án (A102).")
if expert:
    st.caption("Diễn giải sinh từ mẫu văn bản và số liệu của lần chạy này, không dùng mô hình ngôn ngữ (A21). "
               "Ngưỡng đèn rủi ro và VaR theo giả định A56.")
    tbl = pd.DataFrame({"Giá trị": [d.status, d.source, D.ACTION_VI.get(d.action, d.action or "–"), d.portfolio or "–",
                                    "Có" if d.needs_review else "Không"]},
                       index=["Trạng thái Judge", "Nguồn quyết định", "Hành động", "Phương án chọn", "Cần xem xét thủ công"])
    st.table(tbl)

if expert:
    st.subheader("Cảnh báo")
    if not res.warnings:
        st.write("Không có cảnh báo mềm.")
    else:
        st.table([{"Luật": e.rule_id, "Phương án": e.candidate or "Cả phiên", "Nội dung": D.fmt_msg(e.message)} for e in res.warnings])
elif res.warnings:
    st.caption(f"Có {len(res.warnings)} cảnh báo nhẹ (không chặn quyết định); xem chi tiết ở chế độ Chuyên gia.")

st.subheader(f"Lệnh lô {f['lot']}" if expert else "Lệnh cần đặt")
if res.orders:
    st.table(pd.DataFrame([{"Mã": o.ticker, "Chiều": "Mua" if o.side == "BUY" else "Bán", "Số cổ phiếu": D.fmt_num(o.shares),
                            "Giá trị ước tính (đồng)": D.fmt_num(o.est_value)} for o in res.orders]).set_index("Mã"))
else:
    st.write("Không có lệnh nào cần đặt.")
hard = [e for e in res.events if e.severity == "hard" and e.rule_id in ("R07", "R08", "R09")]
if hard and expert:
    st.caption("Điều chỉnh lệnh: " + "; ".join(e.rule_id + " " + D.fmt_msg(e.message) for e in hard))
elif hard:
    st.caption(f"Một số lệnh đã được làm tròn hoặc điều chỉnh để đúng lô {f['lot']} cổ phiếu và số tiền hiện có; "
               "xem chi tiết ở chế độ Chuyên gia.")

if d.weights is not None:
    after = d.weights if res.orders else rec["hold"]
    if not res.orders and not (after > 1e-6).any():
        st.subheader("Tỷ trọng sau quyết định")
        st.warning(f"Không có lệnh nào nên danh mục vẫn là tiền mặt; vốn có thể chưa đủ mua một lô {f['lot']} cổ phiếu.")
    elif not expert and not res.orders:
        st.subheader("Danh mục giữ nguyên")
        w = D.weight_table(rec["weights"], {"Tỷ trọng": after})["Tỷ trọng"]
        cash = max(0.0, 1.0 - float(after.sum()))
        st.plotly_chart(charts.weights_fig(w))
        st.caption(f"Phần còn lại {D.fmt_pct(cash, 1)} là tiền mặt.")
    else:
        st.subheader("Tỷ trọng sau quyết định")
        w = D.weight_table(rec["weights"], {"Hiện tại": rec["hold"], "Sau quyết định": after})
        st.dataframe(w.map(D.fmt_pct))

st.subheader("Tin cần lưu ý")
held = NA.held_tickers(rec["weights"], rec["hold"], d.weights, res.orders)
na = NA.safe_alerts(conn.cursor(), rec["as_of"], held)
unlabeled = na["n_news"] - na["n_labeled"]
if na.get("error"):
    st.warning(f"Chưa đọc được tin ({na['error']}); khuyến nghị ở trên không bị ảnh hưởng.")
elif not held:
    st.write("Danh mục chưa có mã nào.")
else:
    if na["items"]:
        tbl = pd.DataFrame([{"Mã": i["ticker"], "Đăng lúc": i["published_at"], "Tiêu đề": i["title"], "Nguồn": i["link"]}
                            | ({"p xấu": i["p_bad"]} if expert else {}) for i in na["items"]])
        st.dataframe(tbl, hide_index=True, column_config={"Nguồn": st.column_config.LinkColumn("Nguồn", display_text="CafeF")})
    elif unlabeled:
        st.write(f"Jev chưa xếp loại {unlabeled}/{na['n_news']} tin trong 20 phiên gần nhất nên chưa biết có tin xấu hay không.")
    else:
        st.write("Không có tin nào được Jev xếp là xấu cho cổ đông trong 20 phiên gần nhất.")
    if na["items"] and unlabeled:
        st.write(f"Còn {unlabeled}/{na['n_news']} tin chưa được Jev xếp loại, chưa rõ có xấu hay không.")
    st.caption(f"Jev đọc tiêu đề tin CafeF của các mã đang giữ hoặc sẽ giữ (10 tin mới nhất mỗi mã trong 20 phiên tới ngày dữ "
               f"liệu; đã xếp loại {na['n_labeled']}/{na['n_news']} tin). Chỉ để tham khảo: không đổi tỷ trọng, không vào hệ luật "
               "và không dự báo giá" + (" (A114; kiểm tra: đúng 85% trên 200 tiêu đề gán tay, AUC dự báo 0,517)." if expert else "."))

st.subheader("Xuất báo cáo")
with common.guard("Không tạo được báo cáo"):
    xl, pdf = export.to_excel(rec, f["lot"], sectors=D.market_info(conn)[3]), export.to_pdf(rec, f["lot"])
    orders_csv = export.orders_csv(rec, f["lot"])
with common.button_row():
    st.download_button("Tải Excel", xl, f"khuyen_nghi_{res.run_id}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", icon=":material/table_view:")
    st.download_button("Tải PDF", pdf, f"khuyen_nghi_{res.run_id}.pdf", "application/pdf", icon=":material/picture_as_pdf:")
    st.download_button("Tải CSV lệnh", orders_csv, f"lenh_{res.run_id}.csv", "text/csv", icon=":material/download:")
st.caption("Excel gồm Tóm tắt (kèm lợi suất kỳ vọng, độ lệch chuẩn, VaR 95%), Danh mục, Lệnh, Luật và Phân bổ theo ngành.")

st.subheader("Phê duyệt")
cur = D.approval_of(conn, res.run_id)
if cur:
    st.success(f"Đã ghi {APPROVAL_VI[cur['decision']]} lúc {cur['approved_at']:%H:%M:%S %d/%m/%Y}.")
with common.button_row():
    approve = st.button("Phê duyệt", type="primary", disabled=d.source == "BLOCKED", icon=":material/check:")
    skip = st.button("Bỏ qua", icon=":material/close:")
if approve or skip:
    D.save_approval(conn, res.run_id, "APPROVE" if approve else "SKIP")
    st.session_state.pop("user_choice", None)
    st.rerun()
st.caption("Phê duyệt chỉ ghi lại quyết định của bạn vào CSDL; hệ thống không gửi lệnh ra thị trường.")

st.subheader("Phương án của tôi")
st.caption("Tự nhập tỷ trọng để hệ thống kiểm tra luật và so với khuyến nghị. Khuyến nghị ở trên không đổi; hệ thống và Jev không tự chọn "
           "phương án này, chỉ bạn quyết định." + (" Cách tính: A103." if expert else ""))
H = f["horizon"]
w0 = pd.DataFrame({"ticker": list(rec["weights"]), "w": 100 * np.asarray(d.weights if d.weights is not None else rec["hold"], dtype=float)})
uw = st.data_editor(w0[w0["w"] > 1e-6].reset_index(drop=True), num_rows="dynamic", key=f"user_w_{res.run_id}", hide_index=True,
                    column_config={"ticker": st.column_config.SelectboxColumn("Mã", options=list(rec["weights"])),
                                   "w": st.column_config.NumberColumn("Tỷ trọng (%)", format="%.2f", min_value=0.0, max_value=100.0)})
st.caption(f"Tổng đang nhập: {D.fmt_num(pd.to_numeric(uw['w'], errors='coerce').sum(), 2)}%. Cần đúng 100%; lệch thì hệ thống báo và đề xuất "
           "bản điều chỉnh gần nhất.")


def show_user(ue):
    """Kết quả đánh giá phương án của tôi: chỉ số so với hệ thống, luật cứng/mềm, bản chiếu khả thi, nút chọn."""
    ev, system = ue["ev"], ue["system"]
    cand, proj = ev.candidate, ev.projected_candidate

    def col(c, u):
        m = c.metrics if c is not None else None
        fn = (lambda k, nd=2: D.fmt_pct(m[k], nd)) if m else (lambda k, nd=2: "–")
        return [fn("exp_ret_h"), fn("vol_h"), fn("cvar95_param"), fn("turnover"), fn("est_cost", 3), D.fmt_pct(u)]
    names = [f"Lợi suất kỳ vọng ({H} phiên)", "Độ lệch chuẩn", "Mức lỗ xấu nhất 5% (CVaR)" if not expert else "CVaR 95% (tham số)",
             "Tỷ lệ danh mục phải đổi (turnover)" if not expert else "Turnover", "Chi phí giao dịch ước tính",
             "Điểm lợi ích ròng (U)" if not expert else "U ròng"]
    cols = {"Hệ thống khuyến nghị": col(system, ev.u_system), "Của tôi": col(cand, ev.u_user)}
    if proj is not None:
        cols["Bản chiếu khả thi"] = col(proj, D.net_utility(b, proj))
    st.table(pd.DataFrame(cols, index=names))
    if ev.hard:
        st.error("Phương án của bạn chưa đạt điều kiện an toàn: "
                 + "; ".join((e.rule_id + " " if expert else "") + D.fmt_msg(e.message) for e in ev.hard[:6]))
    else:
        st.success("Phương án của bạn đạt mọi điều kiện an toàn bắt buộc.")
    if ev.soft:
        st.warning("Cảnh báo (không chặn): " + "; ".join((e.rule_id + " " if expert else "") + D.fmt_msg(e.message) for e in ev.soft[:6]))
    for m in ev.messages if expert else [m for m in ev.messages if m.startswith("không chiếu")]:
        st.caption(D.fmt_msg(m))
    if proj is not None:
        st.write("Bản chiếu khả thi là phương án đạt mọi điều kiện, gần phương án của bạn nhất (khoảng cách Euclid nhỏ nhất):")
        st.dataframe(D.weight_table(rec["weights"], {"Của tôi": cand.weights, "Bản chiếu khả thi": ev.projected}).map(D.fmt_pct))
    if not ev.hard:
        target, label = cand.weights, "Chọn phương án của tôi"
    elif proj is not None and proj.passed_hard_rules:
        target, label = ev.projected, "Chọn bản chiếu khả thi"
    else:
        target = None
    if target is None:
        st.info("Phương án này chưa khả thi và chưa tìm được bản điều chỉnh; sửa tỷ trọng ở bảng trên rồi bấm Đánh giá lại.")
    elif st.button(label, key="user_choose", type="primary", icon=":material/check:"):
        orders = D.make_orders(target, b.ctx, b.cfg)[0]
        weights = {t: round(float(x), 6) for t, x in zip(rec["weights"], target, strict=True) if x > 1e-9}
        D.save_approval(conn, res.run_id, "USER", json.dumps({"weights": weights, "projected": bool(ev.hard)}, ensure_ascii=False))
        st.session_state["user_choice"] = {"run_id": res.run_id, "orders": orders, "projected": bool(ev.hard)}
        st.rerun()


if st.button("Đánh giá", key="user_eval_btn", icon=":material/fact_check:"):
    uwd, uerr = D.parse_user_weights(uw)
    for m in uerr:
        st.error(m)
    if not uerr and not uwd:
        st.error("Nhập ít nhất một mã có tỷ trọng lớn hơn 0.")
    elif not uerr:
        try:
            system = next((c for c in D.evaluate(b)[0] if c.name == d.portfolio), None)
            st.session_state["user_eval"] = {"run_id": res.run_id, "system": system, "ev": D.evaluate_user(b, uwd, system)}
        except ValueError as e:
            st.session_state.pop("user_eval", None)
            st.error(f"Không đánh giá được: {D.fmt_msg(e)}.")
ue = st.session_state.get("user_eval")
if ue and ue["run_id"] == res.run_id:
    show_user(ue)
uc = st.session_state.get("user_choice")
if uc and uc["run_id"] == res.run_id and cur and cur["decision"] == "USER":
    st.success("Đã ghi lựa chọn của bạn" + (" (bản chiếu khả thi)" if uc["projected"] else "") + ". Lệnh cho phương án này:")
    if uc["orders"]:
        odf = export.orders_frame(uc["orders"])
        st.table(odf.assign(**{"Số cổ phiếu": odf["Số cổ phiếu"].map(D.fmt_num),
                               "Giá trị ước tính (đồng)": odf["Giá trị ước tính (đồng)"].map(D.fmt_num)}).set_index("Mã"))
        st.download_button("Tải CSV lệnh của tôi", odf.to_csv(index=False).encode("utf-8-sig"), f"lenh_cua_toi_{res.run_id}.csv",
                           "text/csv", icon=":material/download:")
    else:
        st.write("Không có lệnh nào cần đặt cho phương án này.")

JUDGE_VI = {"PASS": "Chấp nhận", "INCONCLUSIVE": "Chưa đủ tin cậy", "JEV_UNAVAILABLE": "Jev không khả dụng", "BLOCKED": "Bị chặn"}
ACT_JEV = {"REVIEW": "cần xem xét thủ công", **D.ACTION_VI}
PORT_JEV = {"CONSERVATIVE": "thận trọng", **PORTFOLIO_VI}


def _nums(text):
    """Số thực dài trong lý do của Judge (vd 0.2500249223370108) → 2 chữ số kiểu Việt Nam."""
    return re.sub(r"\d+\.\d{3,}", lambda m: D.fmt_num(float(m.group()), 2), text)


def show_jev(jl):
    """Hiện kết quả một lượt hỏi Jev tham khảo."""
    v, dj, main = jl.decision.verdict, jl.decision, jl.main
    if main is None:
        st.warning(f"Jev không trả lời được ({'; '.join(v.reasons) if v else 'không rõ lý do'}). Khuyến nghị ở trên không đổi.")
        return
    act, port = main.get("Q_ACTION") or {}, main.get("Q_PORTFOLIO") or {}
    th = jl.thresholds
    pc = th.get("prob_calibration") or {}
    a_cal = JL.calibrated_conf(act.get("choice"), act.get("probabilities"), JL.ACTION_CLASSES, pc.get("action"))
    common.kpis([
        ("Jev đề xuất", ACT_JEV.get(act.get("choice"), act.get("choice") or "–"), None, "Câu hỏi Q_ACTION"),
        ("Jev chọn phương án", PORT_JEV.get(port.get("choice"), port.get("choice") or "–"), None, "Câu hỏi Q_PORTFOLIO"),
    ])
    common.kpis([
        ("Judge", JUDGE_VI.get(v.status, v.status) if v else "–", None, "PASS khi độ tin cậy (đã hiệu chỉnh) ≥ θ_hi"),
        ("Nếu áp dụng Jev", PORT_JEV.get(dj.portfolio, dj.portfolio or "–"), None,
         "Kết quả nếu bật ENFORCE: theo Jev khi Judge chấp nhận, ngược lại rơi về hệ luật"),
    ])
    st.caption(f"Độ tin cậy Jev tự báo: hành động {D.fmt_pct(act.get('confidence'), 0)}"
               + (f" (sau hiệu chỉnh {D.fmt_pct(a_cal, 0)})" if a_cal is not None else "")
               + f", phương án {D.fmt_pct(port.get('confidence'), 0)}; ngưỡng θ_hi {D.fmt_num(th.get('theta_hi'), 2)}; "
               + ("quyết định nếu áp dụng Jev: theo Jev." if dj.source == "JEV" else "quyết định nếu áp dụng Jev: rơi về hệ luật."))
    same = dj.portfolio == d.portfolio
    st.write(f"Hệ luật (khuyến nghị chính thức ở trên) chọn **{PORT_JEV.get(d.portfolio, d.portfolio or '–')}**. "
             + ("Nếu cho Jev quyết định, kết quả **giống hệt**." if same else
                f"Nếu cho Jev quyết định, kết quả sẽ là **{PORT_JEV.get(dj.portfolio, dj.portfolio or '–')}**."))
    c1, c2 = st.columns(2)
    for col, key, name, lab in ((c1, "Q_ACTION", "Hành động", ACT_JEV), (c2, "Q_PORTFOLIO", "Phương án", PORT_JEV)):
        p = JL.probs_table(main, key)
        if p:
            col.caption(f"Xác suất Jev gán cho từng {name.lower()}")
            col.dataframe(pd.DataFrame({name: [lab.get(k, k) for k in p], "Xác suất": [D.fmt_pct(x, 0) for x in p.values()]}),
                          hide_index=True)
    extra = []
    for key, label in (("Q_VIEW_TRUST", "tin nhận định mô hình"), ("Q_ALERT", "mức cảnh báo rủi ro")):
        x = (main.get(key) or {}).get("noul")
        if x is not None:
            extra.append(f"{label} {D.fmt_pct(x, 0)}")
    if extra:
        st.caption("Jev đánh giá: " + ", ".join(extra) + ".")
    st.caption("Lý do của Judge: " + _nums("; ".join(v.reasons if v else [])) + ". "
               + f"Mô hình {jl.calls[0]['model'] if jl.calls else '–'}, {len(jl.calls)} lần gọi ({sum(c['cache_hit'] for c in jl.calls)} từ "
               f"cache), {D.fmt_num(jl.seconds, 1)} giây, {D.fmt_num(jl.usd, 4)} USD; mã {jl.run_id}. Judge dùng xác suất ĐÃ hiệu chỉnh "
               "trên SHADOW 2018–2021 (A62/A82): xác suất hành động của Jev gần như đều nên thường chưa vượt θ_hi.")


if expert:
    st.subheader("Hỏi Jev (tham khảo)")
    st.caption("Gọi Jev thật một lần cho đúng tình huống này để xem Jev sẽ chọn gì và Judge có chấp nhận không. Khuyến nghị chính "
               "thức ở trên KHÔNG đổi và không có gì được ghi vào quyết định/lệnh. Khoảng 30–60 giây, vài phần nghìn USD mỗi lần (A85).")
    ok, why, spent, budget = JL.budget_status(conn)
    if not ok:
        msg = {"no_key": "Chưa có khoá OPENROUTER_API_KEY trong .env nên không gọi được Jev.",
               "no_budget": "Chưa đặt JEV_BUDGET_USD trong .env nên không gọi được Jev."}.get(why)
        if msg is None:
            msg = ("Jev bị khoá trên bản demo này." if budget == 0 else
                   f"Đã dùng {D.fmt_num(spent, 4)} / {D.fmt_num(budget, 2)} USD ngân sách Jev: tăng JEV_BUDGET_USD trong .env rồi "
                   "khởi động lại ứng dụng.")
        st.info(msg)
    elif st.button("Hỏi Jev", icon=":material/psychology:"):
        with st.spinner("Đang hỏi Jev (30–60 giây)"), common.guard("Không hỏi được Jev"):
            st.session_state["jev_live"] = {"res": JL.ask_jev(conn, b, **JL.reject_kwargs(setup)), "rec_run": res.run_id}
    jl = st.session_state.get("jev_live")
    if jl and jl["rec_run"] == res.run_id:
        show_jev(jl["res"])

common.glossary(["VaR", "Luật cứng", "Jev"])
