"""Trang 4: phân tích kịch bản và what-if (không ghi DB, không gọi Jev).

- Sốc tham số: VN30-Index, một ngành, (Chuyên gia) nhiều mã/ngành cùng lúc, sốc biến động/tương quan Σ, nhận định tay.
- Stress lịch sử: tái hiện đợt sụt giảm lớn nhất của VN30 trong từng giai đoạn (đỉnh → đáy tự tìm từ dữ liệu).
- What-if tham số: đổi hồ sơ, λ, trần mã, trần ngành và so cạnh nhau với thiết lập hiện tại.
- Monte Carlo: phân phối lãi/lỗ kỳ H của danh mục theo từng kịch bản.
- Xuất Excel/PDF kết quả kịch bản.
"""
import dataclasses
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.analysis import REGIMES
from app.db import repository
from app.ui import basic, charts, common, export
from app.ui import data as D
from app.ui import scenario as SC

conn = common.get_conn()
expert = common.mode_switch()
latest = common.require_data(conn)
setup, saved = common.current_setup(conn)
k = common.key(conn)
sim_today = D.today(conn)
lag = D.stale_sessions(latest, sim_today)
if lag > 0 and st.sidebar.toggle("Mô phỏng tại ngày dữ liệu", value=True, key="sim_asof",
                                 help="Dữ liệu cũ hơn hôm nay nên luật R01 sẽ chặn mọi kịch bản. Bật để mô phỏng như thể hôm nay là "
                                      "ngày sau ngày dữ liệu (chỉ trang này; khuyến nghị thật ở trang 5 vẫn bị chặn đúng luật)."):
    sim_today = pd.Timestamp(latest).date() + timedelta(days=1)
with common.guard("Không dựng được bối cảnh quyết định"):
    b = common.bundle(k, setup, sim_today, conn)
tickers = [t for t, o in zip(b.ctx.tickers, b.inp.ok, strict=True) if o]
sectors = sorted(set(b.ctx.sectors.values()))
H = int(b.cfg["settings"]["portfolio"]["rebalance_every_h"])
nav = float(b.ctx.nav)
w_hold = b.ctx.shares * b.ctx.prices / nav


@st.cache_data(ttl=600, show_spinner=False)
def _history(_k, as_of, _conn):
    """Lợi suất log ngày và VN30-Index đến as_of (cache theo khoá DB)."""
    r = repository.load_returns(as_of, conn=_conn)
    ix = repository.load_index(as_of, codes=("VN30",), conn=_conn)["VN30"].dropna()
    r.index, ix.index = pd.to_datetime(r.index), pd.to_datetime(ix.index)
    return r, ix


st.title("Kịch bản và what-if")
common.show_setup_note(saved)
if sim_today != D.today(conn):
    st.info(f"Dữ liệu dừng ở {D.fmt_date(latest)} ({lag} phiên trước hôm nay): đang mô phỏng tại ngày dữ liệu, bỏ qua chặn dữ liệu cũ (R01). "
            "Cập nhật dữ liệu trước khi dùng khuyến nghị thật.")
common.lead(f"Dữ liệu phiên {D.fmt_date(b.ctx.as_of)} · hồ sơ {setup.profile} · kịch bản chỉ mô phỏng, không lưu lại · "
            f"lợi suất tính cho kỳ giữ {H} phiên")
if expert:
    st.caption(b.view_note)

t_shock, t_hist, t_whatif, t_mc = st.tabs(["Sốc tham số", "Stress lịch sử", "What-if tham số", "Monte Carlo"])

scen = {"Gốc": (b.mu, b.sigma)}
notes = {}
with t_shock:
    with st.container(border=True):
        st.markdown("**Sốc thị trường**")
        c1, c2, c3 = st.columns(3)
        shock_ix = c1.number_input("Sốc VN30-Index (%)", value=-10.0, step=1.0, key="shock_ix",
                                   help="Ví dụ −10 = chỉ số giảm 10% trong kỳ giữ; mỗi mã chịu theo mức nhạy β.")
        sector = c2.selectbox("Ngành bị sốc", sectors, index=sectors.index("Ngân hàng") if "Ngân hàng" in sectors else 0)
        shock_sec = c3.number_input("Sốc ngành (%)", value=-15.0, step=1.0, key="shock_sec",
                                    help="Mọi mã thuộc ngành đã chọn cùng tăng/giảm mức này.")
    for name, kind, shock, sec in (("Sốc VN30", "index", shock_ix, None), (f"Sốc ngành {sector}", "sector", shock_sec, sector)):
        try:
            scen[name] = (D.shock_mu(b, kind, shock / 100.0, sec), b.sigma)
        except ValueError as e:
            st.error(f"Không tính được kịch bản sốc ({name}): {e}")

    manual0 = pd.DataFrame({"ticker": pd.Series(dtype="object"), "q": pd.Series(dtype="float")})
    ed = manual0
    if expert:
        box = st.container(border=True)
        box.markdown("**Sốc kết hợp** (nhiều mã/ngành cùng lúc, có thể kèm sốc VN30 và tăng biến động)")
        multi0 = pd.DataFrame({"Loại": pd.Series(dtype="object"), "Đối tượng": pd.Series(dtype="object"), "Sốc (%)": pd.Series(dtype="float")})
        med = box.data_editor(multi0, num_rows="dynamic", key="shock_list", hide_index=True, column_config={
            "Loại": st.column_config.SelectboxColumn("Loại", options=["Mã", "Ngành", "VN30"]),
            "Đối tượng": st.column_config.SelectboxColumn("Đối tượng", options=tickers + sectors + ["VN30"]),
            "Sốc (%)": st.column_config.NumberColumn("Sốc (%)", format="%.1f")})
        s1, s2 = box.columns(2)
        vol_mult = s1.number_input("Hệ số nhân biến động", value=1.0, min_value=0.1, max_value=5.0, step=0.1, key="vol_mult",
                                   help="1 = giữ nguyên Σ; 1,5 = độ lệch chuẩn mọi mã tăng 50%.")
        corr_pull = s2.slider("Kéo tương quan về 1", 0.0, 1.0, 0.0, 0.05, key="corr_pull",
                              help="0 = giữ tương quan; 0,5 = tương quan tiến nửa đường về 1 (đặc trưng khủng hoảng).")
        shocks, merr = [], []
        for kind, tgt, sh in zip(med["Loại"], med["Đối tượng"], med["Sốc (%)"], strict=True):
            if pd.isna(kind) and pd.isna(tgt):
                continue
            if pd.isna(sh) or not math.isfinite(sh):
                merr.append(f"{tgt}: nhập sốc (%) là số hữu hạn hoặc xoá dòng.")
                continue
            kk = {"Mã": "ticker", "Ngành": "sector", "VN30": "index"}.get(kind)
            if kk is None or (kk == "ticker" and tgt not in tickers) or (kk == "sector" and tgt not in sectors):
                merr.append(f"Dòng ({kind}, {tgt}): loại và đối tượng không khớp.")
                continue
            shocks.append((kk, tgt, sh / 100.0))
        for m in merr:
            st.error(m)
        if (shocks or vol_mult != 1.0 or corr_pull > 0) and not merr:
            try:
                mu_c = SC.multi_shock_mu(b.mu, b.beta, list(b.ctx.tickers), b.ctx.sectors, shocks)
                scen["Sốc kết hợp"] = (mu_c, SC.shock_sigma(b.sigma, vol_mult, corr_pull))
            except ValueError as e:
                st.error(f"Không tính được sốc kết hợp: {e}")

        box2 = st.container(border=True)
        box2.markdown("**Nhận định tay**: chọn mã và nhập lợi suất log kỳ H phiên (%) thay cho nhận định của mô hình")
        ed = box2.data_editor(manual0, num_rows="dynamic", key="manual_q", hide_index=True, column_config={
            "ticker": st.column_config.SelectboxColumn("Mã", options=tickers),
            "q": st.column_config.NumberColumn("Lợi suất kỳ vọng (%)", format="%.2f")})

    errors, ov = [], {}
    for t, q in zip(ed["ticker"], ed["q"], strict=True):
        if pd.isna(t):
            continue
        if pd.isna(q):
            errors.append(f"{t}: nhập lợi suất kỳ vọng (%) hoặc xoá dòng.")
        elif not math.isfinite(q):
            errors.append(f"{t}: lợi suất phải là số hữu hạn.")
        elif t in ov:
            errors.append(f"{t}: xuất hiện nhiều lần.")
        else:
            ov[t] = float(q) / 100.0
    for m in errors:
        st.error(m)
    if ov and not errors:
        try:
            scen["Nhận định tay"] = D.manual_posterior(b, ov)
        except ValueError as e:
            st.error(f"Không tính được kịch bản nhận định tay: {e}")
    elif not ov and expert:
        st.caption("Chưa nhập nhận định tay: kịch bản này chưa được tính.")

with t_hist:
    with common.guard("Không đọc được lịch sử giá"):
        rets, ix = _history(k, b.ctx.as_of, conn)
    periods = [p for p in REGIMES if SC.stress_window(ix, *REGIMES[p]) is not None]
    default = [p for p in ("2020", "2022") if p in periods]
    chosen = st.multiselect("Giai đoạn lịch sử tái hiện (đợt sụt giảm lớn nhất của VN30 trong giai đoạn)", periods, default=default,
                            key="hist_scen")
    rows = []
    for p in chosen:
        peak, trough = SC.stress_window(ix, *REGIMES[p])
        try:
            mu_h, sig_h, note = SC.historical_scenario(rets, ix, list(b.ctx.tickers), b.beta, b.sigma, peak, trough, H)
        except ValueError as e:
            st.warning(f"Giai đoạn {p}: {e}.")
            continue
        name = f"Lịch sử {p}"
        scen[name], notes[name] = (mu_h, sig_h), note
        rows.append({"Giai đoạn": p, "Đỉnh": D.fmt_date(peak), "Đáy": D.fmt_date(trough),
                     "VN30 đỉnh → đáy": D.fmt_pct(ix.loc[trough] / ix.loc[peak] - 1), "Ghi chú": note})
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("Giai đoạn"))
        if expert:
            st.caption("μ kỳ H = trung bình lợi suất log ngày của đợt sụt giảm × H; Σ = hiệp phương sai ngày (co Ledoit–Wolf) × H. "
                       "Mã chưa niêm yết/chưa có giá trong giai đoạn được ước theo β. Giả định A70.")
        else:
            st.caption("Mỗi kịch bản giả sử thị trường lặp lại đúng diễn biến của đợt sụt giảm đó; mã chưa niêm yết khi ấy được ước "
                       "theo mức nhạy β với VN30.")
    elif not periods:
        st.info("Chưa đủ dữ liệu VN30-Index để tìm đợt sụt giảm.")

with common.guard("Không tính được quyết định theo kịch bản"):
    tab, w = D.scenario_table(b, scen)
    num = SC.scenario_numeric(w, scen, nav, w_hold)

with t_shock:
    loss = basic.shock_loss_vnd(w["Gốc"], b.beta, nav, shock_ix / 100.0)
    if expert:
        st.subheader("Ước tính bằng tiền (theo β)")
        st.write(f"Nếu VN30-Index {'giảm' if shock_ix < 0 else 'tăng'} {D.fmt_num(abs(shock_ix), 1)}%, danh mục theo khuyến nghị gốc ước "
                 f"{'giảm' if loss < 0 else 'tăng'} khoảng {D.fmt_num(abs(loss))} đồng trên vốn {D.fmt_num(nav)} đồng (ước tính theo β, "
                 "không phải dự báo; thẻ bên dưới tính theo lợi suất kỳ vọng của kịch bản nên có thể khác).")

pnl_base = pd.Series({n: float(SC.stress_test(w[["Gốc"]], s, nav)["Gốc"]) for n, s in scen.items() if n != "Gốc"})
st.divider()
st.caption("Kết quả bên dưới tổng hợp các kịch bản ở tab Sốc tham số và Stress lịch sử. Kết quả What-if tham số nằm trong tab của nó.")
if len(pnl_base):
    st.subheader("Danh mục gốc sẽ lãi/lỗ bao nhiêu")
    tip = f"Nếu giữ nguyên danh mục khuyến nghị gốc mà kịch bản này xảy ra (kỳ {H} phiên)."
    common.kpis([(n, f"{D.fmt_num(v)} đ", D.fmt_pct(v / nav), tip) for n, v in list(pnl_base.items())[:4]])

st.subheader("Quyết định theo kịch bản")
if expert:
    st.dataframe(tab.T)
else:
    show_tab = tab.drop(columns=["Trạng thái Judge", "Số cảnh báo mềm"]).rename(columns={"Turnover so với hiện tại": "Phần danh mục thay đổi"})
    show_tab["Phương án"] = show_tab["Phương án"].map(lambda x: D.PORTFOLIO_VI.get(x, x))
    show_tab["Hành động"] = show_tab["Hành động"].map(lambda x: x[:1].upper() + x[1:] if isinstance(x, str) else x)
    st.dataframe(show_tab.T)

st.subheader("Rủi ro theo kịch bản")
risk_view = pd.DataFrame({
    "Lợi suất kỳ vọng": num["ret"].map(D.fmt_pct), "Độ lệch chuẩn": num["vol"].map(D.fmt_pct),
    "VaR 95% (đồng)": num["var95_vnd"].map(D.fmt_num), "CVaR 95% (đồng)": num["cvar95_vnd"].map(D.fmt_num),
    "Số mã": num["n_names"].map(lambda v: "–" if pd.isna(v) else str(int(v)))})
st.dataframe(risk_view if expert else risk_view[["Lợi suất kỳ vọng", "VaR 95% (đồng)"]])
st.caption("VaR/CVaR 95% theo phân phối chuẩn của lợi suất kỳ H, số dương là mức lỗ (đồng). Mỗi kịch bản đánh giá danh mục "
           "do hệ luật chọn trong chính kịch bản đó.")

st.subheader("Tỷ trọng quyết định so với gốc")
diff = w.sub(w["Gốc"], axis=0).drop(columns="Gốc")
diff = diff[(diff.abs() >= 0.005).any(axis=1)]
if diff.empty:
    st.write("Không có mã nào đổi tỷ trọng từ 0,5% trở lên so với gốc.")
else:
    st.dataframe(diff.map(lambda v: D.fmt_pct(v)))

st.subheader("Danh mục gốc chịu từng kịch bản")
if pnl_base.empty:
    st.write("Chưa có kịch bản nào ngoài Gốc.")
else:
    st.plotly_chart(charts.bar_fig(pnl_base / nav, "Lãi/lỗ (% vốn)", horizontal=True))
    st.caption("Nếu giữ nguyên danh mục khuyến nghị gốc (không tái cân bằng) mà kịch bản xảy ra: lãi/lỗ theo % vốn"
               + (", lợi suất từng mã = e^μ − 1." if expert else "."))

WI_BASIC_ROWS = ["Hồ sơ", "Phương án", "Lợi suất kỳ vọng", "VaR 95% (đồng)", "Số lệnh"]


@st.cache_resource
def _solver_thread():
    """Một luồng sống lâu cho phép tính what-if. Bài QP cvxpy được cache theo luồng (qp._LOCAL) mà Streamlit chạy mỗi lần rerun ở
    luồng mới, nên tính trên luồng script thì lần nào cũng dựng lại bài cvxpy (đo trên app: ~70 ms thay vì ~13 ms)."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="dss-whatif")


def _whatif_compute(b, setup, alt):
    """(bundle thử, phương án, quyết định, lệnh, ms dựng bối cảnh, ms phương án + luật + lệnh)."""
    t0 = time.perf_counter()
    b2 = D.rebind(b, setup, alt)
    t1 = time.perf_counter()
    c1, d1, o1 = D.evaluate(b2)
    return b2, c1, d1, o1, (t1 - t0) * 1000, (time.perf_counter() - t1) * 1000


def _signed(v, f):
    """Chênh lệch có dấu (+/-) để thẻ số và bảng hiện chiều thay đổi; ~0 → None."""
    return None if pd.isna(v) or abs(v) < 1e-12 else ("+" if v > 0 else "") + f(v)


def _pv(d):
    p = D.PORTFOLIO_VI.get(d.portfolio, d.portfolio or "–")
    return p[:1].upper() + p[1:]


def _short(d):
    return "Giữ nguyên" if d.portfolio == "HOLD" else _pv(d)


def _fmt_row(r):
    pct_rows, money = export.WI_PCT, export.WI_MONEY
    return (r.map(D.fmt_pct) if r.name in pct_rows else r.map(D.fmt_num) if r.name in money
            else r.map(lambda v: D.fmt_num(v, 1) if isinstance(v, float) else str(v)))


@st.fragment
def whatif_panel(b, setup, base_eval, minfo):
    """Bảng what-if: thông số thử → quyết định của hệ luật trong vài chục mili giây (đo và hiện trên trang)."""
    _, d0, o0 = base_eval
    if st.session_state.pop("wi_saved", False):
        st.success("Đã lưu. Các trang khác sẽ dùng thông số mới.")
    st.caption("Kéo thông số rủi ro: khuyến nghị tính lại ngay (không đọc lại dữ liệu, không huấn luyện lại mô hình). "
               "Thiết lập đã lưu không bị ảnh hưởng trừ khi bấm Lưu.")
    profiles = list(b.cfg["settings"]["profiles"])
    with st.container(border=True):
        st.markdown("**Thông số thử**")
        wc1, wc2 = st.columns(2)
        wi_profile = wc1.selectbox("Hồ sơ", profiles, index=profiles.index(setup.profile), key="wi_profile",
                                   help="Đổi hồ sơ sẽ nạp λ và trần ngành mặc định của hồ sơ đó.")
        prof = b.cfg["settings"]["profiles"][wi_profile]
        same = wi_profile == setup.profile
        wi_lam = wc2.number_input("λ (ngại rủi ro)", min_value=0.1, max_value=D.LAMBDA_MAX, step=0.5,
                                  value=float(setup.risk_lambda if same else prof["lambda"]), key=f"wi_lam_{wi_profile}",
                                  help="Càng lớn càng ngại rủi ro: danh mục dồn về mã ít biến động.")
        wc3, wc4 = st.columns(2)
        wi_wmax = wc3.slider("Tỷ trọng tối đa một mã", 0.05, 0.50, float(setup.w_max), 0.01, key="wi_wmax")
        wi_gmax = wc4.slider("Tỷ trọng tối đa một ngành", 0.10, 1.00, float(setup.g_max if same else prof["g_max"]), 0.05,
                             key=f"wi_gmax_{wi_profile}")
        d_alt = D.lever_defaults(wi_profile)
        eff = D.effective_levers(setup)
        adv = {}
        with st.expander("Tham số nâng cao (τ, d, giới hạn rủi ro, phí)"):
            for (k_, (lbl, lo, hi)), col in zip(D.LEVERS.items(), st.columns(2) * 3, strict=False):
                v0 = eff[k_] if same or k_ not in ("cvar_limit", "dd_limit") else d_alt[k_]
                adv[k_] = col.number_input(lbl, min_value=lo, max_value=hi, value=None if v0 == "auto" else float(v0),
                                           step=0.005 if k_ in ("tau", "fee_rate") else 0.01,
                                           format="%.4f" if k_ in ("tau", "fee_rate") else "%.3f", key=f"wi_lv_{k_}_{wi_profile}",
                                           help="Để trống = tự động." if d_alt[k_] == "auto" else None)
        lv = {k_: D.lever_override(v, d_alt[k_]) for k_, v in adv.items()}
        alt = dataclasses.replace(setup, profile=wi_profile, risk_lambda=float(wi_lam), w_max=float(wi_wmax), g_max=float(wi_gmax), **lv)
        ea = D.effective_levers(alt)
        changed = [(lbl, f(a), f(c)) for lbl, a, c, f in (
            ("Hồ sơ", setup.profile, alt.profile, str), ("λ", setup.risk_lambda, alt.risk_lambda, lambda v: D.fmt_num(v, 2)),
            ("Trần mã", setup.w_max, alt.w_max, lambda v: D.fmt_pct(v, 0)),
            ("Trần ngành", setup.g_max, alt.g_max, lambda v: D.fmt_pct(v, 0))) if f(a) != f(c)]
        changed += [(D.LEVERS[k_][0], D.lever_fmt(k_, eff[k_]), D.lever_fmt(k_, ea[k_])) for k_ in D.LEVERS
                    if D.lever_fmt(k_, eff[k_]) != D.lever_fmt(k_, ea[k_])]
        if changed:
            st.markdown("Đã đổi: " + " ".join(f":blue-badge[{lbl} {old} → {new}]" for lbl, old, new in changed))
        else:
            st.caption(f"Thiết lập hiện tại: hồ sơ {setup.profile} · λ {D.fmt_num(setup.risk_lambda, 2)} · trần mã "
                       f"{D.fmt_pct(setup.w_max, 0)} · trần ngành {D.fmt_pct(setup.g_max, 0)}")
    held_df = pd.DataFrame(list(setup.holdings), columns=["ticker", "shares"])
    _, wi_err = D.check_setup(alt.capital, alt.profile, alt.risk_lambda, alt.w_max, alt.g_max, held_df, minfo, alt.view_model,
                              b.cfg["settings"], levers=D.lever_dict(alt))
    if alt == setup:
        st.info("Thông số đang trùng thiết lập hiện tại. Đổi ít nhất một thông số để so sánh.")
        return
    if wi_err:
        for msgs in wi_err.values():
            for m in msgs:
                st.error(m)
        return
    with common.guard("Không tính được kịch bản what-if"):
        t0 = time.perf_counter()
        b2, c1, d1, o1, ms_ctx, ms_eval = _solver_thread().submit(_whatif_compute, b, setup, alt).result()
        cmp = SC.whatif_compare(
            {"Hiện tại": {"setup": setup, "decision": d0, "orders": o0, "w": d0.weights, "mu": b.mu, "sigma": b.sigma, "nav": nav}},
            {"Thử": {"setup": alt, "decision": d1, "orders": o1, "w": d1.weights, "mu": b2.mu, "sigma": b2.sigma, "nav": alt.capital}})
        cmp["Chênh lệch"] = SC.whatif_delta(cmp)
        ms = (time.perf_counter() - t0) * 1000
    pct_rows, money = export.WI_PCT, export.WI_MONEY
    r1 = cmp["Thử"]
    head = st.columns([3, 2], vertical_alignment="bottom")
    head[0].markdown("##### Kết quả so sánh")
    head[1].markdown(f":green-badge[⚡ tính lại trong {D.fmt_num(ms, 0 if ms >= 10 else 1)} ms]",
                     help="Từ lúc nhận thông số đến khi có quyết định: dựng lại bối cảnh từ bộ nhớ, sinh 6 phương án, 14 luật, lệnh lô "
                          "100, chỉ số rủi ro. Không tính thời gian vẽ giao diện." + (
                              f" Chi tiết: bối cảnh {D.fmt_num(ms_ctx, 1)} ms, phương án + luật + lệnh "
                              f"{D.fmt_num(ms_eval, 1)} ms." if expert else ""))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Phương án", _short(d1), f"hiện tại: {_short(d0)}", delta_color="off", delta_arrow="off", border=True,
              help=f"Thử: {_pv(d1)}. Hiện tại: {_pv(d0)}.")
    m2.metric("Lợi suất kỳ vọng", D.fmt_pct(r1["Lợi suất kỳ vọng"]), _signed(cmp.loc["Lợi suất kỳ vọng", "Chênh lệch"], D.fmt_pct),
              border=True, help=f"Kỳ giữ {H} phiên; chênh lệch so với thiết lập hiện tại (điểm phần trăm).")
    m3.metric("VaR 95% (đồng)", D.fmt_num(r1["VaR 95% (đồng)"]) + " đ",
              _signed(cmp.loc["VaR 95% (đồng)", "Chênh lệch"], lambda v: D.fmt_num(v) + " đ"), delta_color="inverse", border=True,
              help="Mức lỗ ước tính ở ngưỡng 95% kỳ H; tăng là rủi ro hơn (màu đỏ).")
    m4.metric("Số lệnh cần đặt", str(int(r1["Số lệnh"])), _signed(cmp.loc["Số lệnh", "Chênh lệch"], lambda v: D.fmt_num(v)),
              delta_color="off", border=True)

    blocked = [D.PORTFOLIO_VI.get(c.name, c.name) for c in c1 if c.passed_hard_rules is False]
    why = [D.fmt_msg(r) for r in d1.reasons if r != "mode=OFF"]
    if blocked or (expert and why):
        st.caption(("Phương án bị luật cứng loại: " + ", ".join(blocked) + ". " if blocked else "")
                   + ("Lý do chọn: " + "; ".join(why) + "." if expert and why else ""))

    show = cmp[["Hiện tại", "Thử"]].apply(_fmt_row, axis=1)
    show["Chênh lệch"] = [_signed(v, D.fmt_pct if n in pct_rows else D.fmt_num if n in money else lambda x: D.fmt_num(x, 1)) or ""
                          for n, v in cmp["Chênh lệch"].items()]
    view = show if expert else show.loc[WI_BASIC_ROWS].copy()
    if not expert:
        view.loc["Phương án", ["Hiện tại", "Thử"]] = [_pv(d0), _pv(d1)]
    st.dataframe(view.style.apply(lambda r: ["background-color: rgba(0, 114, 178, 0.10); font-weight: 600"
                                             if r["Hiện tại"] != r["Thử"] else ""] * len(r), axis=1))
    st.caption("Dòng tô màu là chỉ số thay đổi khi dùng thông số thử.")
    wt = D.weight_table(b.ctx.tickers, {"Hiện tại": d0.weights if d0.weights is not None else w_hold,
                                        "Thử": d1.weights if d1.weights is not None else w_hold})
    if not wt.empty:
        fig = go.Figure([go.Bar(name=c, y=wt.index, x=wt[c], orientation="h", marker_color=charts.COLORS[2 * i],
                                hovertemplate="%{y}: %{x:.2%}<extra>" + c + "</extra>")
                         for i, c in enumerate(wt.columns)])
        fig.update_layout(barmode="group", margin={"l": 10, "r": 10, "t": 40, "b": 10}, xaxis_tickformat=".0%",
                          title={"text": "Tỷ trọng từng mã: hiện tại và thử", "font": {"size": 15}}, separators=",.",
                          legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right", "yanchor": "bottom"},
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          yaxis={"autorange": "reversed"}, height=max(320, 26 * len(wt)))
        fig.update_xaxes(gridcolor=charts.GRID)
        st.plotly_chart(fig, key="wi_weights")

    st.markdown("##### Lệnh dự kiến nếu dùng thông số thử")
    if o1:
        of = export.orders_frame(o1)
        st.dataframe(of.assign(**{"Số cổ phiếu": of["Số cổ phiếu"].map(D.fmt_num),
                                  "Giá trị ước tính (đồng)": of["Giá trị ước tính (đồng)"].map(D.fmt_num)}), hide_index=True)
        cost = next((c.metrics["est_cost"] for c in c1 if c.name == d1.portfolio), None)
        st.caption(f"Lô {b.cfg['settings']['portfolio']['lot_size']} cổ phiếu, lệnh bán đứng trước lệnh mua."
                   + (f" Phí và thuế bán ước tính khoảng {D.fmt_num(cost * alt.capital)} đồng." if cost else ""))
    else:
        st.write("Không cần đặt lệnh: giữ nguyên danh mục.")

    st.markdown("##### Lưu hoặc xuất kết quả")
    wmeta = {"Ngày dữ liệu": D.fmt_date(b.ctx.as_of), "Vốn (đồng)": alt.capital, "Kỳ H (phiên)": H,
             **{f"{lbl} (hiện tại → thử)": f"{old} → {new}" for lbl, old, new in changed},
             "Phương án (hiện tại → thử)": f"{_pv(d0)} → {_pv(d1)}", "Thời gian tính lại (ms)": round(ms, 1)}
    x0 = x1 = x2 = x3 = common.button_row()
    if x0.button("Lưu làm thiết lập", key="wi_save", type="primary"):
        st.session_state["setup"] = alt
        st.session_state["wi_saved"] = True
        st.rerun()
    x1.download_button("Tải Excel what-if", lambda: export.whatif_to_excel(cmp, wt, o1, wmeta), f"what_if_{b.ctx.as_of}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_wi_xlsx", on_click="ignore")
    x2.download_button("Tải PDF what-if", lambda: export.whatif_to_pdf(show, wt, o1, wmeta), f"what_if_{b.ctx.as_of}.pdf",
                       "application/pdf", key="dl_wi_pdf", on_click="ignore")
    x3.download_button("Tải CSV so sánh", lambda: export.whatif_csv(cmp), f"what_if_{b.ctx.as_of}.csv", "text/csv",
                       key="dl_wi_csv", on_click="ignore")


with t_whatif:
    with common.guard("Không tính được quyết định hiện tại"):
        base_eval = _solver_thread().submit(D.evaluate, b).result()
    whatif_panel(b, setup, base_eval, D.market_info(conn))

mc_res = {}
with t_mc:
    m1, m2, m3 = st.columns(3)
    n_sim = m1.select_slider("Số lần mô phỏng", [1000, 5000, 10000, 20000], value=10000, key="mc_n")
    dist = m2.selectbox("Phân phối", ["Chuẩn", "Student-t (đuôi dày)"], key="mc_dist") if expert else "Chuẩn"
    dfree = m3.number_input("Bậc tự do t", 3.0, 30.0, 5.0, 1.0, key="mc_df") if expert and dist != "Chuẩn" else None
    mc_names = st.multiselect("Kịch bản mô phỏng", list(scen), default=list(scen)[:3], key="mc_scen")
    fig = go.Figure()
    for i, name in enumerate(mc_names):
        wv = w[name].to_numpy(float)
        if pd.isna(wv).all():
            continue
        mc_res[name] = SC.monte_carlo(wv, *scen[name], nav, n=int(n_sim), seed=20261125, df=dfree)
        fig.add_histogram(x=mc_res[name]["pnl"], name=name, opacity=0.55, nbinsx=60, marker_color=charts.COLORS[i % len(charts.COLORS)])
    if mc_res:
        fig.update_layout(barmode="overlay", margin={"l": 10, "r": 10, "t": 30, "b": 10}, xaxis_title="Lãi/lỗ kỳ H (đồng)",
                          yaxis_title="Số lần", legend={"orientation": "h", "y": -0.25})
        st.plotly_chart(fig)
        mc_tab = pd.DataFrame({n: {"Xác suất lỗ": D.fmt_pct(r["p_loss"], 1), "Trung vị (đồng)": D.fmt_num(r["median"]),
                                   "VaR 95% (đồng)": D.fmt_num(r["var95"]), "CVaR 95% (đồng)": D.fmt_num(r["cvar95"])}
                               for n, r in mc_res.items()}).T
        st.dataframe(mc_tab if expert else mc_tab[["Xác suất lỗ", "VaR 95% (đồng)"]])
        if expert:
            st.caption(f"Lợi suất log từng mã kỳ H ~ {'chuẩn' if dfree is None else f'Student-t bậc {dfree:g}'} đa biến (μ, Σ) của kịch bản; "
                       "danh mục là tỷ trọng hệ luật chọn trong kịch bản đó; hạt giống cố định để tái lập. Giả định A70.")
        else:
            st.caption("Mô phỏng ngẫu nhiên nhiều lần diễn biến giá trong kỳ giữ, với danh mục hệ luật chọn cho từng kịch bản; "
                       "chạy lại cho cùng kết quả.")
    else:
        st.write("Chọn ít nhất một kịch bản có danh mục (không bị chặn).")

st.subheader("Xuất báo cáo kịch bản")
meta = {"Ngày dữ liệu": D.fmt_date(b.ctx.as_of), "Vốn (đồng)": nav, "Hồ sơ": setup.profile, "λ": setup.risk_lambda,
        "Tỷ trọng tối đa một mã": setup.w_max, "Tỷ trọng tối đa một ngành": setup.g_max, "Mô hình nhận định": setup.view_model,
        "Kỳ H (phiên)": H, **{f"Ghi chú {n}": v for n, v in notes.items()}}
mc_num = pd.DataFrame({n: {"p_loss": r["p_loss"], "median": r["median"], "var95": r["var95"], "cvar95": r["cvar95"]}
                       for n, r in mc_res.items()}).T if mc_res else None
e1 = e2 = e3 = common.button_row()
e1.download_button("Tải Excel", export.scenarios_to_excel(tab, num, w, meta, mc_num), f"kich_ban_{b.ctx.as_of}.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_scen_xlsx")
e2.download_button("Tải PDF", export.scenarios_to_pdf(tab, num, w, meta, mc_num), f"kich_ban_{b.ctx.as_of}.pdf", "application/pdf",
                   key="dl_scen_pdf")
e3.download_button("Tải CSV tỷ trọng", export.weights_csv(w), f"ty_trong_kich_ban_{b.ctx.as_of}.csv", "text/csv", key="dl_scen_csv")

if expert:
    st.caption("Sốc VN30: μ cộng β·ln(1+sốc), β hồi quy 252 phiên. Sốc ngành/mã: μ cộng ln(1+sốc). Sốc kết hợp: cộng dồn theo log, Σ nhân "
               "biến động và kéo tương quan. Nhận định tay: Ω = τ·Σ (độ tin cậy trung bình). Giả định A-UI (reports/p6-ui.md) và A70.")
common.glossary(["β (beta)", "VaR", "λ"])
