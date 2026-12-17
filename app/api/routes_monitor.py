"""Trang 8 (Theo dõi danh mục): vị thế, NAV, lệch so với khuyến nghị, cảnh báo. Chỉ đọc, không ghi DB, không gọi Jev.

Logic chép từ `app/ui/pages/8_Theo_doi.py` (phần không dùng `st`); phép tính do `app/ui/monitor.py`. Lịch sử NAV trong phiên do client giữ và
gửi lại (server không trạng thái). Chưa làm: dự báo B4 trong phiên (nowcast) — phải huấn luyện B4 (~15 giây) nên không đưa vào API.
"""
import logging
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from typing import Literal

import pandas as pd
from fastapi import APIRouter

from app.api import deps
from app.api.errors import ApiError
from app.api.files import attachment
from app.api.jsonutil import clean
from app.api.schemas import MonitorIn
from app.data import intraday
from app.data import intraday_store as store
from app.data.vci_client import ICT
from app.db import repository
from app.dss import intraday as ID
from app.ui import data as D
from app.ui import export, monitor
from app.ui import jev_live as JL

router = APIRouter(prefix="/monitor")
_log = logging.getLogger(__name__)
STORE_MAX_AGE = 120
STORE_SOURCE = "bộ thu thập nền (bảng giá VCI, scripts/intraday_collector.py)"
ATO_NOTE = ("9:00–9:15 là phiên khớp lệnh định kỳ mở cửa (ATO): giá trên bảng giá trong khoảng này là giá dự kiến khớp nên có thể dao "
            "động mạnh rồi trở lại ngay khi vào khớp lệnh liên tục.")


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


def store_nav(held, cash, day):
    """NAV theo từng lần lấy giá trong ngày từ kho; Series rỗng nếu không có."""
    try:
        with closing(store.connect(readonly=True)) as sc:
            return store.nav_series(sc, held, cash, day)
    except (FileNotFoundError, sqlite3.Error):
        return pd.Series(dtype=float)


def in_ato(ts):
    t = pd.Timestamp(ts)
    return (t.hour, t.minute) >= (9, 0) and (t.hour, t.minute) < (9, 15)


def _naive(ts):
    t = pd.Timestamp(ts)
    return t.tz_localize(None) if t.tzinfo else t


def _compute(conn, body: MonitorIn):
    deps.require_data(conn)
    setup = deps.resolve_setup(conn, body.setup)
    held = setup.held
    if not held:
        raise ApiError(422, "Chưa có danh mục đang giữ. Nhập mã và số cổ phiếu ở trang Thiết lập rồi quay lại trang này.")
    rec = deps.RECS.get(body.run_id) if body.run_id else None
    target_ok = rec is not None and rec["setup"] == setup
    latest = D.latest_date(conn)
    as_of = rec["as_of"] if target_ok else latest
    tickers = list(held)
    close = repository.load_panel(as_of, field="close", conn=conn).ffill().iloc[-1].reindex(tickers)
    latest_close = repository.load_panel(latest, field="close", conn=conn).ffill().iloc[-1].reindex(tickers)
    if close.isna().any():
        raise ApiError(409, "Thiếu giá trong CSDL cho: " + ", ".join(close.index[close.isna()]) + ". Kiểm tra ở trang Dữ liệu và mô hình.")
    vn30 = repository.load_index(latest, codes=("VN30",), conn=conn)["VN30"].dropna()
    cost = {t: body.cost.get(t, 0.0) for t in tickers}
    loss_thr, gain_thr = body.loss_pct / 100, body.gain_pct / 100
    sectors = D.market_info(conn)[3]

    shares_cash = setup.capital - sum(n * close[t] for t, n in held.items())
    panel = repository.load_panel(latest, field="close", conn=conn).tail(60)
    val = monitor.holdings_value_series(panel, held, shares_cash)
    curve = None
    if len(val) >= 2:
        vn = pd.Series(vn30.to_numpy(), index=pd.to_datetime(vn30.index)).reindex(pd.to_datetime(val.index)) if len(vn30) else None
        curve = pd.DataFrame({"Danh mục đang giữ": val.to_numpy() / val.iloc[0]}, index=pd.to_datetime(val.index))
        if vn is not None and vn.notna().all():
            curve["VN30-Index"] = vn.to_numpy() / vn.iloc[0]
        curve = curve - 1

    live = store_prices(tickers) if body.live else None
    src_kind, age_s = ("store", live.attrs.get("age_s")) if live is not None else ("vci", 0.0)
    if live is None and body.live:
        live = intraday.latest_prices(tickers)
    is_live = live is not None and set(tickers) <= set(live["ticker"])
    warn_close = None
    if is_live:
        price = live.set_index("ticker")["price"].reindex(tickers)
        when, src = live["time"].iloc[0], live["source"].iloc[0] if "source" in live else "bảng giá VCI"
    else:
        price, when, src = latest_close, pd.Timestamp(latest), "giá đóng cửa trong CSDL (giá cuối ngày, không phải giá trong phiên)"
        if live is not None:
            warn_close = "Bảng giá VCI thiếu một số mã đang giữ nên dùng giá đóng cửa."
    pos = monitor.positions(held, price, close, cost)
    nav, cash = monitor.nav_and_cash(setup.capital, held, price, close)
    pnl = float(pos["pnl"].sum())
    cur = pd.concat([pos.set_index("ticker")["value"] / nav, pd.Series({monitor.CASH: cash / nav})])
    drift = None
    if target_ok:
        d = rec["res"].decision
        tw = pd.Series(d.weights if d.weights is not None else rec["hold"], index=rec["weights"])
        tw[monitor.CASH] = max(1.0 - float(tw.sum()), 0.0)
        drift = monitor.drift_table(cur, tw)

    iv = intraday.latest_index() if is_live else None
    if iv is not None:
        base = vn30.iloc[-1] if iv[1].date() > pd.Timestamp(latest).date() else vn30.iloc[-2]
        vn_txt = f"VN30-Index {D.fmt_num(iv[0], 2)} điểm, {D.fmt_pct(iv[0] / base - 1)} so với phiên trước (lúc {iv[1]:%H:%M %d/%m/%Y})"
    elif len(vn30) >= 2:
        vn_txt = (f"VN30-Index đóng cửa {D.fmt_num(vn30.iloc[-1], 2)} điểm, {D.fmt_pct(vn30.iloc[-1] / vn30.iloc[-2] - 1)} "
                  f"so với phiên trước (ngày {D.fmt_date(vn30.index[-1])})")
    else:
        vn_txt = "Chưa đủ dữ liệu VN30-Index."

    hist = monitor.append_history([(_naive(h.time), h.nav, h.pnl) for h in body.history], _naive(when), nav, pnl)
    delta = nav - hist[-2][1] if len(hist) >= 2 else None
    hf = monitor.history_frame(hist)
    sn = store_nav(held, cash, when) if is_live else pd.Series(dtype=float)
    if len(sn) >= 2:
        hf = pd.DataFrame({"nav": sn, "pnl": pnl + (sn - nav)}).rename_axis("time")
        note = f"{len(sn)} lần lấy giá hôm nay từ bộ thu thập nền (lưu bền trong {store.db_path().name})."
    else:
        note = (f"{len(hf)} lần lấy giá trong phiên làm việc này (lưu tạm trong trình duyệt, tối đa {monitor.MAX_POINTS} điểm). "
                "Chạy bộ thu thập nền để có lịch sử cả ngày.")
    if len(hf) >= 2 and float(hf["nav"].max() - hf["nav"].min()) >= 1.0:
        hist_status = "chart"
    elif len(hf) >= 2:
        hist_status = "flat"
        note = f"Giá trị danh mục không đổi qua {len(hf)} lần lấy giá (ngoài giờ giao dịch hoặc giá chưa khớp mới)."
    else:
        hist_status = "wait" if is_live else "none"
        if is_live:
            note = "Lịch sử giá trị trong phiên sẽ hiện sau lần làm mới thứ hai."

    if drift is None:
        warns = monitor.alerts(pd.DataFrame({"current": cur, "target": cur, "drift": 0.0}), sectors, setup.w_max, setup.g_max)
    else:
        warns = monitor.alerts(drift, sectors, setup.w_max, setup.g_max)
    warns = warns + monitor.pnl_alerts(pos, loss_thr, gain_thr)
    meta = {"Thời điểm giá": f"{when:%H:%M:%S %d/%m/%Y}" if is_live else D.fmt_date(when), "Nguồn giá": src,
            "Giá trị danh mục (đồng)": nav, "Lãi/lỗ tổng (đồng)": pnl, "Tiền mặt (đồng)": cash, "Hồ sơ": setup.profile,
            "Trần mỗi mã": setup.w_max, "Trần mỗi ngành": setup.g_max}
    return {"src_kind": src_kind if is_live else "close", "age_s": age_s if is_live else None,
            "setup": setup, "target_ok": target_ok, "as_of": as_of, "pos": pos, "nav": nav, "cash": cash, "pnl": pnl, "delta": delta,
            "drift": drift, "warns": warns, "hist": hist, "hf": hf, "hist_status": hist_status, "hist_note": note, "curve": curve,
            "is_live": is_live, "when": when, "src": src, "vn_txt": vn_txt, "meta": meta, "warn_close": warn_close,
            "stamp": pd.Timestamp(when).strftime("%Y%m%d_%H%M")}


INTRADAY_NOTE = "Chỉ tham khảo: khuyến nghị chính thức chốt theo giá đóng cửa (trang Khuyến nghị)."
_ISTATE = {}


def intraday_rec(conn, r):
    """Khuyến nghị trong phiên từ giá hiện tại của các mã đang giữ (mã khác dùng giá đóng cửa) + view lưu. Jev theo `jev.mode` của cấu hình
    (OFF → hệ luật); chỉ gọi khi khoá quyết định đổi (trạng thái giữ trong `_ISTATE`).
    Lỗi tính toán không làm hỏng ảnh chụp theo dõi (trả {"error": ...})."""
    try:
        b = deps.get_bundle(conn, r["setup"])
        cfg, client, extras, mode = JL.intraday_jev(conn, b)
        k = (r["setup"], str(D.latest_date(conn)))
        if k not in _ISTATE and len(_ISTATE) >= 8:
            _ISTATE.clear()
        res = ID.decide_intraday(b, r["pos"].set_index("ticker")["price"].to_dict(), b.view, _ISTATE.setdefault(k, ID.IntradayState()),
                                 client, cfg=cfg, extras=extras)
    except Exception:  # noqa: BLE001
        _log.exception("intraday_rec lỗi")
        return {"error": "Không tính được khuyến nghị trong phiên (chi tiết trong log máy chủ).", "note": INTRADAY_NOTE}
    ID.log_tick(res, pd.Timestamp(r["when"]).isoformat(), mode, "-" if mode == "OFF" else "REAL")
    d = res.decision
    return {"portfolio": d.portfolio, "status": d.status, "source": d.source, "ms": res.timing["ms_e2e"], "note": INTRADAY_NOTE,
            "jev_mode": mode, "jev_status": res.jev_status, "jev_ms": res.jev_ms, "rule_portfolio": d.rule_portfolio,
            "weights": [{"ticker": t, "current": c, "target": g} for t, (c, g) in ID.weights_table(res).items()],
            "orders": [{"ticker": o.ticker, "side": o.side, "shares": o.shares, "value": o.est_value} for o in res.orders]}


@router.post("")
def monitor_snapshot(body: MonitorIn, *, conn: deps.Db):
    """Ảnh chụp theo dõi: vị thế, lãi/lỗ, NAV, tỷ trọng so với khuyến nghị (nếu `run_id` khớp thiết lập), cảnh báo và lịch sử NAV mới."""
    t0 = time.perf_counter()
    r = _compute(conn, body)
    store.log_read("api_monitor", r["src_kind"], r["age_s"], (time.perf_counter() - t0) * 1000)
    pos, setup, when, is_live, as_of = r["pos"], r["setup"], r["when"], r["is_live"], r["as_of"]
    basis = pos["from_cost"].map({True: "giá vốn", False: f"đóng cửa {D.fmt_date(as_of)}"})
    tbl = pd.DataFrame({"Mã": pos["ticker"], "Số cổ phiếu": pos["shares"].map(D.fmt_num), "Giá (đồng)": pos["price"].map(D.fmt_num),
                        "Giá so sánh (đồng)": pos["base"].map(D.fmt_num), "Giá trị (đồng)": pos["value"].map(D.fmt_num),
                        "Lãi/lỗ (đồng)": pos["pnl"].map(D.fmt_num), "Lãi/lỗ (%)": pos["pnl_pct"].map(D.fmt_pct),
                        "So với": basis}).set_index("Mã")
    drift = r["drift"]
    drift_view = None
    if drift is not None:
        shown = drift[(drift[["current", "target"]].abs() > 1e-9).any(axis=1)]
        drift_view = shown.rename(columns={"current": "Hiện tại", "target": "Mục tiêu", "drift": "Lệch"})
    warns = r["warns"]
    light = "Xanh" if not warns else "Đỏ" if any(k == "tran" for k, _ in warns) else "Vàng"
    hf = r["hf"]
    return clean({
        "as_of": as_of, "target_ok": r["target_ok"], "is_live": is_live, "when": when, "when_fmt": f"{when:%H:%M:%S %d/%m/%Y}" if is_live else D.fmt_date(when),
        "source": r["src"], "warning": r["warn_close"], "vn30_text": r["vn_txt"],
        "nav": r["nav"], "cash": r["cash"], "pnl": r["pnl"], "delta": r["delta"], "nav_fmt": D.fmt_num(r["nav"]), "cash_fmt": D.fmt_num(r["cash"]),
        "pnl_fmt": D.fmt_num(r["pnl"]),
        "delta_fmt": None if r["delta"] is None or abs(r["delta"]) < 0.5 else f"{D.fmt_num(r['delta'])} đồng so với lần trước",
        "positions": pos, "positions_fmt": tbl, "curve60": r["curve"], "drift": drift_view,
        "drift_fmt": None if drift_view is None else drift_view.map(D.fmt_pct),
        "alerts": [{"level": k, "message": m} for k, m in warns], "light": light,
        "light_text": (f"Đèn {light}: có {len(warns)} cảnh báo." if warns else
                       "Đèn Xanh: không có cảnh báo." if drift is not None else "Đèn Xanh: không mã hay ngành nào vượt trần."),
        "drift_threshold": monitor.DRIFT_THRESHOLD, "w_max": setup.w_max, "g_max": setup.g_max,
        "history": [{"time": t, "nav": n, "pnl": p} for t, n, p in r["hist"]], "history_chart": hf if r["hist_status"] == "chart" else None,
        "history_status": r["hist_status"], "history_note": r["hist_note"] + (" " + ATO_NOTE if any(in_ato(t) for t in hf.index) and
                                                                               r["hist_status"] == "chart" else ""),
        "ato_note": ATO_NOTE, "intraday": intraday_rec(conn, r) if is_live else None})


@router.post("/export/{kind}")
def export_monitor(kind: Literal["xlsx", "csv"], body: MonitorIn, *, conn: deps.Db):
    """Xuất theo dõi: Excel (Tóm tắt, Vị thế, Tỷ trọng, Cảnh báo, Lịch sử NAV) hoặc CSV vị thế."""
    r = _compute(conn, body)
    if kind == "xlsx":
        return attachment(export.monitor_to_excel(r["pos"], r["drift"], r["warns"], r["hf"], r["meta"]), f"theo_doi_{r['stamp']}.xlsx", "xlsx")
    return attachment(r["pos"].to_csv(index=False).encode("utf-8-sig"), f"vi_the_{r['stamp']}.csv", "csv")
