"""Trang 8: theo dõi danh mục đang giữ (giá trị, lãi/lỗ, tỷ trọng so với khuyến nghị gần nhất, cảnh báo). Chỉ đọc, không ghi DB; Jev chỉ gọi trong khuyến nghị trong phiên khi `jev.mode` ≠ OFF.

Giá: bảng giá VCI nếu lấy được (app/data/intraday.py), nếu không thì giá đóng cửa gần nhất trong DuckDB và nói rõ là giá cuối ngày.
"""
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import streamlit as st

from app.data import intraday
from app.data import intraday_store as store
from app.data.vci_client import ICT
from app.db import repository
from app.dss import intraday as ID
from app.models import nowcast as NC
from app.ui import charts, common, export, monitor
from app.ui import data as D
from app.ui import jev_live as JL

JEV_VI = {"OFF": "tắt, dùng hệ luật", "CALLED": "đã gọi", "REUSED": "dùng lại câu trả lời trước (quyết định chưa đổi)",
          "UNAVAILABLE": "không khả dụng, dùng hệ luật", "IDLE": "không gọi (không có phương án để hỏi)"}
EVERY = {"Tắt": None, "15 giây": 15, "30 giây": 30, "60 giây": 60, "5 phút": 300}
STORE_MAX_AGE = 120
STORE_SOURCE = "bộ thu thập nền (bảng giá VCI, scripts/intraday_collector.py)"


def store_prices(tickers):
    """Giá mới nhất từ kho của bộ thu thập nền nếu đủ mã và đủ mới; None nếu chưa chạy/cũ/lỗi."""
    try:
        with closing(store.connect(readonly=True)) as sc:
            df = store.latest(sc, tickers, datetime.now(ICT).replace(tzinfo=None), STORE_MAX_AGE)
    except (FileNotFoundError, sqlite3.Error):
        return None
    if df is None:
        return None
    out = df.assign(source=STORE_SOURCE)
    out.attrs.update(df.attrs)
    return out


def store_extra():
    """Giá HĐ tương lai VN30 và tổng khối ngoại trong phiên từ kho bộ thu thập cho nowcast; {} nếu chưa có/cũ/lỗi.
    Chỉ có tác dụng khi B4 bật state_extra; không thì nowcast bỏ qua."""
    try:
        with closing(store.connect(readonly=True)) as sc:
            return store.latest_extra(sc, datetime.now(ICT).replace(tzinfo=None), STORE_MAX_AGE)
    except (FileNotFoundError, sqlite3.Error):
        return {}


ATO_NOTE = ("9:00–9:15 là phiên khớp lệnh định kỳ mở cửa (ATO): giá trên bảng giá trong khoảng này là giá dự kiến khớp nên có thể dao "
            "động mạnh rồi trở lại ngay khi vào khớp lệnh liên tục.")


def in_ato(ts):
    """True nếu `ts` thuộc khung 9:00–9:15 (phiên định kỳ mở cửa HOSE)."""
    t = pd.Timestamp(ts)
    return (t.hour, t.minute) >= (9, 0) and (t.hour, t.minute) < (9, 15)


def store_nav(held, cash, day):
    """NAV theo từng lần lấy giá trong ngày từ kho (lưu bền qua các lần mở trang); Series rỗng nếu không có."""
    try:
        with closing(store.connect(readonly=True)) as sc:
            return store.nav_series(sc, held, cash, day)
    except (FileNotFoundError, sqlite3.Error):
        return pd.Series(dtype=float)

@st.cache_resource(show_spinner=False, max_entries=2)
def b4_model(k, latest, _conn):
    """B4 huấn luyện một lần trên dữ liệu ≤ `latest` (cache theo DB/ngày) + chuỗi lợi suất, chỉ số và dự báo theo đóng cửa."""
    from app.models.hypernet_lstm import HypernetLSTMViews
    from app.models.retrain import _data
    ret, mkt = _data(_conn, latest)
    m = HypernetLSTMViews().fit(ret, latest, mkt)
    return m, ret, mkt, m.predict(ret, latest, mkt)


def basket_live(cols):
    """Giá trong phiên của cả rổ (kho bộ thu thập nền, nếu không thì VCI); None nếu không có."""
    live = store_prices(cols)
    if live is None:
        live = intraday.latest_prices(None)
    return live


conn = common.get_conn()
expert = common.mode_switch()
common.require_data(conn)
setup, saved = common.current_setup(conn)

st.title("Theo dõi danh mục")
held = setup.held
if not saved or not held:
    st.info("Chưa có danh mục đang giữ. Nhập mã và số cổ phiếu ở trang Thiết lập, bấm Lưu thiết lập rồi quay lại trang này.")
    st.stop()

rec = st.session_state.get("rec")
target_ok = rec is not None and rec["setup"] == setup
as_of = rec["as_of"] if target_ok else D.latest_date(conn)
tickers = list(held)
close = repository.load_panel(as_of, field="close", conn=conn).ffill().iloc[-1].reindex(tickers)
latest_close = repository.load_panel(D.latest_date(conn), field="close", conn=conn).ffill().iloc[-1].reindex(tickers)
if close.isna().any():
    st.error("Thiếu giá trong CSDL cho: " + ", ".join(close.index[close.isna()]) + ". Kiểm tra ở trang Dữ liệu và mô hình.")
    st.stop()
vn30 = repository.load_index(D.latest_date(conn), codes=("VN30",), conn=conn)["VN30"].dropna()

st.write("Giá vốn (không bắt buộc): nhập giá mua trung bình để so lãi/lỗ; để 0 thì so với giá đóng cửa "
         f"ngày {D.fmt_date(as_of)}.")
cost_df = st.data_editor(pd.DataFrame({"Mã": tickers, "Giá vốn (đồng/cổ phiếu)": pd.Series([0.0] * len(tickers), dtype="float")}),
                         hide_index=True, disabled=["Mã"], key="mon_cost", column_config={
                             "Giá vốn (đồng/cổ phiếu)": st.column_config.NumberColumn(min_value=0.0, format="%.0f")})
cost = dict(zip(cost_df["Mã"], cost_df["Giá vốn (đồng/cổ phiếu)"], strict=True))

if "mon_every" not in st.session_state:
    st.session_state["mon_every"] = ("15 giây" if store_prices(tickers) is not None
                                     else "60 giây" if intraday.latest_prices(tickers) is not None else "Tắt")
c_every, c_loss, c_gain = st.columns(3)
c_every.selectbox("Tự làm mới", list(EVERY), key="mon_every", help="Chu kỳ lấy lại giá. Tắt khi chỉ có giá cuối ngày.")
loss_thr = c_loss.number_input("Ngưỡng cắt lỗ mỗi mã (%)", 0.0, 100.0, 10.0, 1.0, key="mon_loss",
                               help="Cảnh báo khi một mã lỗ từ mức này trở lên so với giá so sánh; 0 = tắt.") / 100
gain_thr = c_gain.number_input("Ngưỡng chốt lời mỗi mã (%)", 0.0, 500.0, 0.0, 1.0, key="mon_gain",
                               help="Cảnh báo khi một mã lãi từ mức này trở lên; 0 = tắt.") / 100

nc_on = st.toggle("Dự báo B4 cập nhật trong phiên", key="mon_nowcast",
                  help="Mỗi lần làm mới giá, Hypernetwork-LSTM tính lại trạng thái thị trường từ giá khớp hiện tại và dự báo lại, "
                       "không huấn luyện lại. Lần bật đầu tiên trong ngày cần huấn luyện mô hình (khoảng 15 giây).")
b4 = None
if nc_on:
    try:
        with st.spinner("Đang huấn luyện B4 cho hôm nay (một lần, khoảng 15 giây)"):
            b4 = b4_model(common.key(conn), D.latest_date(conn), conn)
    except Exception as e:                            # noqa: BLE001
        st.warning(f"Chưa bật được dự báo trong phiên: {D.fmt_msg(e)}. Phần theo dõi danh mục vẫn hoạt động bình thường.")

hist_key = (setup, str(D.latest_date(conn)), tuple(sorted(cost.items())))
if st.session_state.get("mon_hist_key") != hist_key:
    st.session_state["mon_hist_key"], st.session_state["mon_hist"] = hist_key, []

shares_cash = setup.capital - sum(n * close[t] for t, n in held.items())
panel = repository.load_panel(D.latest_date(conn), field="close", conn=conn).tail(60)
val = monitor.holdings_value_series(panel, held, shares_cash)
if len(val) >= 2:
    st.subheader("Giá trị danh mục đang giữ 60 phiên gần nhất")
    vn = pd.Series(vn30.to_numpy(), index=pd.to_datetime(vn30.index)).reindex(pd.to_datetime(val.index)) if len(vn30) else None
    curve = pd.DataFrame({"Danh mục đang giữ": val.to_numpy() / val.iloc[0]}, index=pd.to_datetime(val.index))
    if vn is not None and vn.notna().all():
        curve["VN30-Index"] = vn.to_numpy() / vn.iloc[0]
    st.plotly_chart(charts.line_fig(curve - 1, "Thay đổi so với đầu kỳ", pct=True))
    st.caption("Giữ nguyên số cổ phiếu hiện tại suốt 60 phiên, theo giá đóng cửa (không phải lịch sử giao dịch thật).")


def render_intraday(nc, live_px, when, ms_nowcast):
    """Khuyến nghị trong phiên = giá khớp hiện tại + nowcast → BL → phương án → 14 luật → lệnh lô 100 (Jev tắt trong giao diện)."""
    key = (setup, str(D.latest_date(conn)))
    if st.session_state.get("mon_idec_key") != key:
        b = D.build_bundle(conn, setup, None)
        st.session_state.update(mon_idec_key=key, mon_idec_b=b, mon_idec_st=ID.IntradayState(), mon_idec_jev=JL.intraday_jev(conn, b))
    cfg, client, extras, mode = st.session_state["mon_idec_jev"]
    res = ID.decide_intraday(st.session_state["mon_idec_b"], live_px, nc.views, st.session_state["mon_idec_st"], client, cfg=cfg,
                             extras=extras, ms_nowcast=ms_nowcast, deadline_ms=(EVERY[st.session_state["mon_every"]] or 0) * 1000 or None)
    ID.log_tick(res, pd.Timestamp(when).isoformat(), mode, "-" if mode == "OFF" else "REAL")
    d = res.decision
    st.subheader("Khuyến nghị trong phiên (chỉ tham khảo)")
    st.write(f"Quyết định: phương án {d.portfolio or 'không có'} (trạng thái {d.status}, nguồn {d.source}). "
             f"Tính trong {D.fmt_num(res.timing['ms_e2e'], 0)} ms.")
    st.caption(f"Jev: {JEV_VI[res.jev_status]} (chế độ {mode})"
               + (f"; độ trễ lần gọi gần nhất {D.fmt_num(res.jev_ms, 0)} ms." if res.jev_ms is not None else "."))
    wt = ID.weights_table(res)
    if wt:
        st.dataframe(pd.DataFrame({"Hiện tại": {t: c for t, (c, _) in wt.items()}, "Mục tiêu": {t: g for t, (_, g) in wt.items()}})
                     .rename_axis("Mã").map(D.fmt_pct))
    if res.orders:
        st.dataframe(pd.DataFrame([{"Mã": o.ticker, "Lệnh": "Mua" if o.side == "BUY" else "Bán", "Số cổ phiếu": o.shares,
                                    "Giá trị (đồng)": o.est_value} for o in res.orders]).set_index("Mã").map(
            lambda v: D.fmt_num(v) if isinstance(v, float) else v))
    else:
        st.caption("Không có lệnh đề xuất ở giá hiện tại.")
    st.caption("Chỉ tham khảo: khuyến nghị chính thức chốt theo giá đóng cửa ở trang Khuyến nghị.")


def render_nowcast(is_live, when):
    """Mục dự báo B4 trong phiên: chỉ khi có giá trong phiên của một ngày chưa có giá đóng cửa trong CSDL."""
    model, ret, mkt, base = b4
    st.subheader("Dự báo B4 cập nhật trong phiên")
    latest = pd.Timestamp(D.latest_date(conn))
    if not is_live or pd.Timestamp(when).normalize() <= latest:
        st.caption("Chỉ chạy trong giờ giao dịch, khi có giá khớp của một phiên chưa có giá đóng cửa trong CSDL. Hiện đang dùng "
                   "dự báo theo giá đóng cửa ngày " + D.fmt_date(latest) + ".")
        return
    cols = [c for c in ret.columns if pd.notna(ret[c].iloc[-1])]
    live = basket_live(cols)
    if live is None:
        st.caption("Chưa lấy được giá trong phiên của cả rổ VN30.")
        return
    last_close = repository.load_panel(latest, field="close", conn=conn).ffill().iloc[-1]
    iv = intraday.latest_index()
    t_nc = time.perf_counter()
    with common.guard("Không dự báo được trong phiên"):
        nc = NC.nowcast(model, ret, mkt, live.set_index("ticker")["price"].to_dict(), last_close, iv[0] if iv else None,
                        pd.Timestamp(when).normalize(), base=base, live_extra=store_extra())
    store.log_read("page8_nowcast", "-", None, (time.perf_counter() - t_nc) * 1000, nc.ms_extend, nc.ms_predict)
    common.kpis([("Thời gian dự báo", f"{D.fmt_num(nc.ms, 1)} ms", None, "Một lượt suy luận B4 cho cả rổ, không huấn luyện lại."),
                 ("Mã có giá trong phiên", D.fmt_pct(nc.coverage, 0), None, "Mã chưa khớp lệnh được coi như đứng giá."),
                 ("Thời điểm giá", f"{pd.Timestamp(when):%H:%M:%S}")])
    if in_ato(when):
        st.caption(ATO_NOTE)
    with common.guard("Không tính được khuyến nghị trong phiên"):
        render_intraday(nc, live.set_index("ticker")["price"].to_dict(), when, nc.ms_extend + nc.ms_predict)
    tbl = NC.compare_table(nc, None if expert else list(held))
    if tbl.empty:
        st.caption(("Không mã nào" if expert else "Không mã đang giữ nào") + " có nhận định đủ tin cậy (kỹ năng dự báo S_i > 0) "
                   "ở cả hai thời điểm nên không có bảng so sánh.")
    else:
        st.dataframe(tbl.rename(columns={"close": f"Theo đóng cửa {D.fmt_date(latest)}", "live": "Cập nhật trong phiên",
                                         "change": "Thay đổi"}).rename_axis("Mã").map(D.fmt_pct))
    common.note(f"Dự báo lợi suất {model.H} phiên tới (log). Đây là ước tính tạm thời: mô hình học trên lợi suất cả ngày còn giá "
                "trong phiên chưa trọn ngày; khuyến nghị chính thức vẫn chốt theo giá đóng cửa. Giả định A81.", expert)


def render():
    """Lấy giá, tính và hiển thị; chạy lại theo chu kỳ đã chọn."""
    t_render = time.perf_counter()
    live = store_prices(tickers)
    src_kind, age_s = ("store", live.attrs.get("age_s")) if live is not None else ("vci", 0.0)
    if live is None:
        live = intraday.latest_prices(tickers)
    is_live = live is not None and set(tickers) <= set(live["ticker"])
    if is_live:
        price = live.set_index("ticker")["price"].reindex(tickers)
        when, src = live["time"].iloc[0], live["source"].iloc[0]
    else:
        price, when, src = latest_close, pd.Timestamp(D.latest_date(conn)), "giá đóng cửa trong CSDL (giá cuối ngày, không phải giá trong phiên)"
        if live is not None:
            st.warning("Bảng giá VCI thiếu một số mã đang giữ nên dùng giá đóng cửa.")
    st.caption(f"Nguồn giá: {src}. Thời điểm dữ liệu: {when:%H:%M:%S %d/%m/%Y}." if is_live else
               f"Nguồn giá: {src}. Ngày dữ liệu: {D.fmt_date(when)}.")

    pos = monitor.positions(held, price, close, cost)
    nav, cash = monitor.nav_and_cash(setup.capital, held, price, close)
    pnl = float(pos["pnl"].sum())
    cur = pd.concat([pos.set_index("ticker")["value"] / nav, pd.Series({monitor.CASH: cash / nav})])
    if target_ok:
        d = rec["res"].decision
        tw = pd.Series(d.weights if d.weights is not None else rec["hold"], index=rec["weights"])
        tw[monitor.CASH] = max(1.0 - float(tw.sum()), 0.0)
        drift = monitor.drift_table(cur, tw)
    else:
        drift = None

    iv = intraday.latest_index() if is_live else None
    if iv is not None:
        base = vn30.iloc[-1] if iv[1].date() > pd.Timestamp(D.latest_date(conn)).date() else vn30.iloc[-2]
        vn_txt = f"VN30-Index {D.fmt_num(iv[0], 2)} điểm, {D.fmt_pct(iv[0] / base - 1)} so với phiên trước (lúc {iv[1]:%H:%M %d/%m/%Y})"
    elif len(vn30) >= 2:
        vn_txt = (f"VN30-Index đóng cửa {D.fmt_num(vn30.iloc[-1], 2)} điểm, {D.fmt_pct(vn30.iloc[-1] / vn30.iloc[-2] - 1)} "
                  f"so với phiên trước (ngày {D.fmt_date(vn30.index[-1])})")
    else:
        vn_txt = "Chưa đủ dữ liệu VN30-Index."

    hist = monitor.append_history(st.session_state.get("mon_hist", []), when, nav, pnl)
    st.session_state["mon_hist"] = hist
    delta = nav - hist[-2][1] if len(hist) >= 2 else None
    a1, a2, a3 = st.columns(3)
    a1.metric("Giá trị danh mục", f"{D.fmt_num(nav)} đồng",
              None if delta is None or abs(delta) < 0.5 else f"{D.fmt_num(delta)} đồng so với lần trước")
    a2.metric("Lãi/lỗ tổng", f"{D.fmt_num(pnl)} đồng")
    a3.metric("Tiền mặt", f"{D.fmt_num(cash)} đồng")
    st.write(vn_txt + ".")
    hf = monitor.history_frame(hist)
    sn = store_nav(held, cash, when) if is_live else pd.Series(dtype=float)
    if len(sn) >= 2:
        hf = pd.DataFrame({"nav": sn, "pnl": pnl + (sn - nav)}).rename_axis("time")
        note = f"{len(sn)} lần lấy giá hôm nay từ bộ thu thập nền (lưu bền trong {store.db_path().name})."
    else:
        note = (f"{len(hf)} lần lấy giá trong phiên làm việc này (lưu tạm trong trình duyệt, tối đa {monitor.MAX_POINTS} điểm). "
                "Chạy bộ thu thập nền để có lịch sử cả ngày.")
    if len(hf) >= 2 and float(hf["nav"].max() - hf["nav"].min()) >= 1.0:
        st.subheader("Giá trị danh mục trong phiên")
        st.plotly_chart(charts.line_fig(hf[["nav"]].rename(columns={"nav": "NAV (đồng)"}), "Đồng", intraday=True))
        st.caption(note + (" " + ATO_NOTE if any(in_ato(t) for t in hf.index) else ""))
    elif len(hf) >= 2:
        st.caption(f"Giá trị danh mục không đổi qua {len(hf)} lần lấy giá (ngoài giờ giao dịch hoặc giá chưa khớp mới).")
    elif is_live:
        st.caption("Lịch sử giá trị trong phiên sẽ hiện sau lần làm mới thứ hai.")

    st.subheader("Lãi/lỗ theo mã")
    show = pos.assign(basis=pos["from_cost"].map({True: "giá vốn", False: f"đóng cửa {D.fmt_date(as_of)}"}))
    tbl = pd.DataFrame({"Mã": show["ticker"], "Số cổ phiếu": show["shares"].map(D.fmt_num), "Giá (đồng)": show["price"].map(D.fmt_num),
                        "Giá trị (đồng)": show["value"].map(D.fmt_num), "Lãi/lỗ (đồng)": show["pnl"].map(D.fmt_num),
                        "Lãi/lỗ (%)": show["pnl_pct"].map(D.fmt_pct)}).set_index("Mã")
    if expert:
        tbl.insert(3, "Giá so sánh (đồng)", show["base"].map(D.fmt_num).to_numpy())
        tbl["So với"] = show["basis"].to_numpy()
    st.table(tbl)

    if b4 is not None:
        render_nowcast(is_live, when)

    st.subheader("Tỷ trọng so với khuyến nghị")
    if drift is None:
        st.write("Chưa có khuyến nghị còn hiệu lực cho thiết lập này. Chạy Khuyến nghị ở trang Khuyến nghị để có tỷ trọng mục tiêu.")
        warns = monitor.alerts(pd.DataFrame({"current": cur, "target": cur, "drift": 0.0}), D.market_info(conn)[3], setup.w_max, setup.g_max)
    else:
        warns = monitor.alerts(drift, D.market_info(conn)[3], setup.w_max, setup.g_max)
        shown = drift[(drift[["current", "target"]].abs() > 1e-9).any(axis=1)]
        st.dataframe(shown.rename(columns={"current": "Hiện tại", "target": "Mục tiêu", "drift": "Lệch"}).map(D.fmt_pct))
    warns = warns + monitor.pnl_alerts(pos, loss_thr, gain_thr)
    if not warns:
        st.write("Đèn Xanh: không có cảnh báo." if drift is not None else "Đèn Xanh: không mã hay ngành nào vượt trần.")
    else:
        light = "Đỏ" if any(k == "tran" for k, _ in warns) else "Vàng"
        st.write(f"Đèn {light}: có {len(warns)} cảnh báo.")
        for _, m in warns:
            st.warning(m)
    common.note(f"Ngưỡng lệch {D.fmt_pct(monitor.DRIFT_THRESHOLD, 0)} (giả định A66), trần mỗi mã {D.fmt_pct(setup.w_max, 1)} và mỗi ngành "
                f"{D.fmt_pct(setup.g_max, 1)} lấy từ Thiết lập. Trang này chỉ đọc dữ liệu, không đặt lệnh.", expert)

    meta = {"Thời điểm giá": f"{when:%H:%M:%S %d/%m/%Y}" if is_live else D.fmt_date(when), "Nguồn giá": src,
            "Giá trị danh mục (đồng)": nav, "Lãi/lỗ tổng (đồng)": pnl, "Tiền mặt (đồng)": cash, "Hồ sơ": setup.profile,
            "Trần mỗi mã": setup.w_max, "Trần mỗi ngành": setup.g_max}
    stamp = pd.Timestamp(when).strftime("%Y%m%d_%H%M")
    row = common.button_row()
    row.download_button("Tải Excel theo dõi", export.monitor_to_excel(pos, drift, warns, hf, meta), f"theo_doi_{stamp}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_mon_xlsx")
    row.download_button("Tải CSV vị thế", pos.to_csv(index=False).encode("utf-8-sig"), f"vi_the_{stamp}.csv", "text/csv",
                       key="dl_mon_csv")
    store.log_read("page8_render", src_kind if is_live else "close", age_s if is_live else None, (time.perf_counter() - t_render) * 1000)


st.fragment(run_every=EVERY[st.session_state["mon_every"]])(render)()
common.glossary(["Luật cứng"])
