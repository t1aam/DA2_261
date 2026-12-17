"""Trang 2: thiết lập vốn, hồ sơ, λ, w_max, g_max, danh mục đang giữ; kiểm tra đầu vào rồi lưu vào st.session_state.

Mục "Sở thích của tôi" (cận tỷ trọng từng mã, nhận định riêng + mức tin), đóng sẵn, không bắt buộc.
Nhóm "Tham số nâng cao" (τ, d, giới hạn rủi ro, phí) — Cơ bản dùng nhãn dễ hiểu, Chuyên gia dùng ký hiệu.
Cơ bản: chọn hồ sơ + vốn + cổ phiếu đang giữ; λ và các trần tỷ trọng lấy theo hồ sơ, chỉnh được trong mục "Tuỳ chỉnh giới hạn".
Chuyên gia: mọi tham số hiện sẵn, kèm nguồn nhận định. Cùng một hàm kiểm tra `D.check_setup` cho cả hai chế độ.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import streamlit as st

from app.config import load_settings
from app.ui import basic, common
from app.ui import data as D

PROFILE_TEXT = {"Thận trọng": "ưu tiên giữ vốn, chấp nhận lợi nhuận thấp hơn",
                "Cân bằng": "cân đối giữa an toàn và sinh lời",
                "Tăng trưởng": "chấp nhận dao động lớn để theo đuổi lợi nhuận cao hơn"}

conn = common.get_conn()
expert = common.mode_switch()
common.require_data(conn)
info = D.market_info(conn)
settings = load_settings()
base, is_saved = common.current_setup(conn)
saved = base if is_saved else None


def show(field, errs):
    """Hiện lỗi kiểm tra của trường `field`."""
    for m in errs.get(field, []):
        st.error(m)


st.title("Thiết lập")
common.lead(f"Dữ liệu phiên {D.fmt_date(info[0])} · vốn là tổng tài sản gồm tiền mặt và cổ phiếu đang giữ")

if not expert:
    with st.expander("Chưa biết chọn hồ sơ nào? Trả lời vài câu hỏi"):
        answers = [st.radio(q, range(3), format_func=opts.__getitem__, index=None, key=f"in_q{i}") for i, (q, opts) in enumerate(basic.QUESTIONS)]
        if None in answers:
            st.caption("Trả lời đủ các câu để nhận gợi ý hồ sơ.")
        else:
            suggested = basic.profile_from_answers(answers)
            st.write(f"Gợi ý: hồ sơ **{suggested}** ({PROFILE_TEXT.get(suggested, '')}). Đây chỉ là gợi ý, "
                     "bạn vẫn có thể chọn hồ sơ khác ở ô bên dưới.")
            st.button("Dùng hồ sơ gợi ý", on_click=st.session_state.__setitem__, args=("in_profile", suggested))

left, right = st.columns([3, 2], gap="large")
with left:
    profile = st.selectbox("Hồ sơ nhà đầu tư", list(settings["profiles"]), index=list(settings["profiles"]).index(base.profile),
                           key="in_profile")
    prof = settings["profiles"][profile]
    same = profile == base.profile
    capital = st.number_input("Vốn (đồng)", value=base.capital, step=1e7, format="%.0f", key="in_capital")
    st.caption(f"= {D.fmt_num(capital)} đồng" if pd.notna(capital) else "")

    def limits():
        lam_ = st.number_input("λ (hệ số ngại rủi ro)" if expert else "Mức ngại rủi ro λ (càng lớn càng thận trọng)",
                               value=base.risk_lambda if same else float(prof["lambda"]), step=0.5, key=f"in_lam_{profile}")
        w_ = st.number_input("w_max (tỷ trọng tối đa mỗi mã)" if expert else "Tỷ trọng tối đa mỗi mã (0,20 = 20%)",
                             value=base.w_max, step=0.01, format="%.3f", key="in_wmax")
        g_ = st.number_input("g_max (tỷ trọng tối đa mỗi ngành)" if expert else "Tỷ trọng tối đa mỗi ngành (0,40 = 40%)",
                             value=base.g_max if same else float(prof["g_max"]), step=0.05, format="%.3f", key=f"in_gmax_{profile}")
        return lam_, w_, g_

    if expert:
        lam, w_max, g_max = limits()
    else:
        with st.expander("Tuỳ chỉnh giới hạn (không bắt buộc)"):
            lam, w_max, g_max = limits()

with right:
    common.card("info", f"Hồ sơ {profile}", PROFILE_TEXT.get(profile, profile).capitalize(),
                f"Tối đa {D.fmt_pct(w_max, 0)} vốn vào một mã, {D.fmt_pct(g_max, 0)} vào một ngành · mức ngại rủi ro λ = "
                f"{D.fmt_num(lam, 1)}")

view_model = base.view_model
if expert:
    view_model = st.radio("Nguồn nhận định cho trang 3 đến 5", ["B4", "B3", "none"], horizontal=True, index=["B4", "B3", "none"].index(base.view_model),
                          format_func={"B4": "B4 Hypernetwork-LSTM", "B3": "B3 LSTM", "none": "Không dùng (chỉ π)"}.get)

dflt = D.lever_defaults(profile, settings)


def lever_key(k):
    return f"in_lv_{k}_{profile}" if k in ("cvar_limit", "dd_limit") else f"in_lv_{k}"


def lever_val(k):
    """Giá trị ban đầu: đã đặt tay thì giữ (cvar/drawdown chỉ khi cùng hồ sơ); không thì mặc định."""
    v = getattr(base, k)
    v = dflt[k] if v is None or (k in ("cvar_limit", "dd_limit") and not same) else v
    return None if v == "auto" else float(v)


def reset_levers():
    for k_ in D.LEVERS:
        st.session_state[lever_key(k_)] = None if dflt[k_] == "auto" else dflt[k_]


with st.expander("Tham số nâng cao (không bắt buộc)", expanded=expert):
    st.caption("Các tham số này chỉ đổi cách tính sau khi có dự báo, không huấn luyện lại mô hình; để mặc định nếu chưa chắc.")
    LV = {"tau": ("τ (mức tin vào dự báo Black–Litterman)", "Tin vào dự báo: thấp = bám danh mục thị trường, cao = nghiêng theo dự báo"),
          "reject_cost": ("d (chi phí từ chối, quy tắc Chow)", "Mức tự động hoá: d nhỏ thì hệ thống hay gắn \"cần xem xét\" hơn"),
          "cvar_limit": ("Giới hạn CVaR95 (luật R12)", "Mức lỗ tối đa chấp nhận trong kỳ giữ (dự phòng 5% xấu nhất); vượt thì cảnh báo"),
          "dd_limit": ("Giới hạn drawdown (luật R14)", "Mức sụt giảm tối đa chấp nhận từ đỉnh; vượt thì cảnh báo"),
          "turnover_warn": ("Ngưỡng cảnh báo turnover (luật R10)", "Tỷ lệ danh mục đổi trong một lần cân bằng; vượt thì cảnh báo chi phí"),
          "fee_rate": ("Phí giao dịch một chiều", "Phí mỗi lần mua hoặc bán (thuế bán giữ nguyên)")}
    adv = {}
    for k_, (lbl, plain) in LV.items():
        _, lo, hi = D.LEVERS[k_]
        adv[k_] = st.number_input(lbl if expert else plain, min_value=lo, max_value=hi, value=lever_val(k_),
                                  step=0.005 if k_ in ("tau", "fee_rate") else 0.01, format="%.4f" if k_ in ("tau", "fee_rate") else "%.3f",
                                  key=lever_key(k_), help=(plain if expert else f"Mặc định {D.lever_fmt(k_, dflt[k_])}.") + (
                                      " Để trống = tự động (τ = H/T)." if k_ == "tau" and dflt[k_] == "auto" else
                                      " Để trống = tự động (CVaR của phương án hồ sơ)." if k_ == "cvar_limit" and dflt[k_] == "auto" else
                                      " Để trống = tự động (theo σ của phương án hồ sơ)." if k_ == "dd_limit" and dflt[k_] == "auto" else
                                      " Để trống = tự động (cảnh báo khi chi phí vượt lợi ích)." if k_ == "turnover_warn" and dflt[k_] == "auto" else ""))
    st.button("Về mặc định", on_click=reset_levers, icon=":material/restart_alt:")
levers = {k_: D.lever_override(v, dflt[k_]) for k_, v in adv.items()}

st.subheader("Cổ phiếu đang giữ")
st.caption("Nhập mã thuộc rổ VN30 và số cổ phiếu; để trống nếu chưa giữ gì. Thêm dòng ở cuối bảng.")
held0 = pd.DataFrame(list(base.holdings), columns=["ticker", "shares"]) if base.holdings else pd.DataFrame(
    {"ticker": pd.Series(dtype="object"), "shares": pd.Series(dtype="float")})
holdings = st.data_editor(held0, num_rows="dynamic", key="in_holdings", hide_index=True, column_config={
    "ticker": st.column_config.TextColumn("Mã", help="Mã thuộc rổ VN30 hiện hành, ví dụ VCB"),
    "shares": st.column_config.NumberColumn("Số cổ phiếu", help="Số nguyên không âm", format="%d")})

H = int(settings["portfolio"]["rebalance_every_h"])
bounds0 = pd.DataFrame({"ticker": pd.Series([t for t, *_ in base.bounds], dtype="object"),
                        "lo": pd.Series([None if a is None else round(100 * a, 6) for _, a, _ in base.bounds], dtype="float"),
                        "hi": pd.Series([None if b_ is None else round(100 * b_, 6) for _, _, b_ in base.bounds], dtype="float")})
views0 = pd.DataFrame({"ticker": pd.Series([t for t, *_ in base.user_views], dtype="object"),
                       "q": pd.Series([round(100 * q, 6) for _, q, _ in base.user_views], dtype="float"),
                       "c": pd.Series([round(100 * c, 6) for *_, c in base.user_views], dtype="float")})
with st.expander("Sở thích của tôi (tuỳ chọn)"):
    st.caption("Không bắt buộc. Để trống cả hai bảng thì hệ thống tính như thường lệ." if not expert else
               "Không bắt buộc. Để trống cả hai bảng thì kết quả giống hệt khi chưa có sở thích.")
    mem = sorted(info[1])
    st.markdown("**Giới hạn tỷ trọng từng mã**")
    st.caption("Chọn mã rồi đặt mức tối thiểu và/hoặc tối đa (% vốn). Ô nào để trống là không đặt; tối đa 0 nghĩa là không mua mã đó. "
               f"Bạn chỉ được đặt chặt hơn tỷ trọng tối đa mỗi mã ({D.fmt_pct(w_max, 0)}), không nới rộng hơn."
               + (" Cận là ràng buộc cứng l_i ≤ w_i ≤ u_i ≤ w_max cho mọi phương án (A102)." if expert else ""))
    bnd = st.data_editor(bounds0, num_rows="dynamic", key="in_bounds", hide_index=True, column_config={
        "ticker": st.column_config.SelectboxColumn("Mã", options=mem),
        "lo": st.column_config.NumberColumn("Tối thiểu (%)", format="%.2f", min_value=0.0, max_value=100.0),
        "hi": st.column_config.NumberColumn("Tối đa (%)", format="%.2f", min_value=0.0, max_value=100.0)})
    st.markdown("**Nhận định của tôi**")
    st.caption(f"Nếu bạn có nhận định riêng về một mã, nhập lợi suất bạn kỳ vọng mã đó đạt trong {H} phiên tới (%) và mức tin của bạn (%, "
               "mặc định 50). Mức tin càng cao, kết quả càng nghiêng theo nhận định của bạn, thay cho nhận định của mô hình ở mã đó. "
               "Khi nhập nhiều mã có tương quan với nhau, mức tin chỉ mang tính xấp xỉ."
               + (" Ω_ii = τ·Σ_ii·(1−c)/c (A101)." if expert else ""))
    uvw = st.data_editor(views0, num_rows="dynamic", key="in_views", hide_index=True, column_config={
        "ticker": st.column_config.SelectboxColumn("Mã", options=mem),
        "q": st.column_config.NumberColumn(f"Lợi suất kỳ vọng {H} phiên (%)", format="%.2f"),
        "c": st.column_config.NumberColumn("Mức tin (%)", format="%.0f", help="Trống = 50")})

new, errs = D.check_setup(capital, profile, lam, w_max, g_max, holdings, info, view_model, levers=levers, bounds=bnd, user_views=uvw)
for f in ("capital", "lam", "w_max", "g_max", "holdings", "profile", "bounds", "user_views", *D.LEVERS):
    show(f, errs)
show("view_model", errs)
if new is not None and new.holdings:
    px = info[2]
    value = sum(n * float(px.get(t, 0.0)) for t, n in new.holdings)
    with right:
        st.metric("Giá trị cổ phiếu đang giữ", f"{D.fmt_num(value)} đ", help="Theo giá đóng cửa phiên gần nhất.")
        st.metric("Tiền mặt còn lại", f"{D.fmt_num(capital - value)} đ", help="Vốn trừ giá trị cổ phiếu đang giữ.")
if errs:
    st.warning("Sửa các lỗi trên để lưu thiết lập; các trang 3 đến 5 tiếp tục dùng thiết lập đã lưu trước đó (hoặc mặc định).")
if st.button("Lưu thiết lập", disabled=bool(errs), type="primary", icon=":material/save:"):
    st.session_state["setup"] = new
    st.success("Đã lưu thiết lập. Tiếp theo: xem Phương án danh mục hoặc chạy Khuyến nghị.")
elif saved is not None:
    st.caption(f"Thiết lập đã lưu: hồ sơ {saved.profile}, vốn {D.fmt_num(saved.capital)} đồng, {len(saved.holdings)} mã đang giữ.")

common.glossary(["λ", "Luật cứng"])
