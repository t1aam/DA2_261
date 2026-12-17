"""Dự báo tạm thời trong phiên bằng B4 đã huấn luyện. Hàm thuần, không đọc DB/mạng.

Ý tưởng: B4 không cần huấn luyện lại khi thị trường đổi trạng thái vì hypernetwork sinh trọng số lớp đầu ra từ s_t. Trong phiên, ta
ghép một "phiên tạm" = lợi suất log từ giá đóng cửa gần nhất tới giá khớp hiện tại (và mức VN30-Index hiện tại) vào cuối chuỗi, tính
lại s_t rồi gọi `predict` — chỉ một lượt suy luận, không fit. Mã chưa có giá trong phiên coi như đứng giá (lợi suất 0).

Giới hạn (ghi rõ trên giao diện): mô hình học trên lợi suất cả ngày nên phiên tạm là dữ liệu chưa trọn ngày; nếu hôm nay mã giao dịch
không hưởng quyền thì giá đóng cửa điều chỉnh có thể lệch. Khuyến nghị chính thức vẫn chốt theo giá đóng cửa.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Nowcast:
    """Kết quả một lần dự báo trong phiên."""
    day: pd.Timestamp
    views: object
    base: object
    ms: float
    coverage: float
    ms_extend: float = 0.0
    ms_predict: float = 0.0


def extend(returns, market, live_prices, last_close, live_index, day, live_extra=None):
    """(returns, market) có thêm dòng `day`: lợi suất log = ln(giá hiện tại / đóng cửa gần nhất) (thiếu giá → 0), VN30 = `live_index`
    (thiếu → giữ mức đóng cửa gần nhất). `day` phải sau ngày cuối của `returns`. Trả thêm tỷ lệ mã có giá trong phiên.

    Cột bổ sung của `market` (phái sinh, khối ngoại — hypernet_lstm.EXTRA_NEEDS) ở dòng tạm lấy từ `live_extra`
    (intraday_store.latest_extra); không có thì NaN — không giữ giá trị hôm qua vì basis = giá HĐ hôm qua / chỉ số hôm nay là sai.
    Khối lượng HĐ trong phiên chưa trọn ngày nên VN30F1M_VOL luôn NaN ở dòng tạm."""
    day = pd.Timestamp(day)
    if len(returns) and day <= pd.Timestamp(returns.index[-1]):
        raise ValueError("phiên tạm phải sau ngày dữ liệu cuối")
    lp = pd.Series(live_prices, dtype=float).reindex(returns.columns)
    lc = pd.Series(last_close, dtype=float).reindex(returns.columns)
    ok = lp.notna() & lc.notna() & (lp > 0) & (lc > 0)
    row = pd.Series(np.where(ok, np.log(lp.where(ok) / lc.where(ok)), 0.0), index=returns.columns)
    known = returns.iloc[-1].notna()
    row = row.where(known | ok)
    r2 = pd.concat([returns, row.to_frame(day).T])
    r2.index = pd.DatetimeIndex(r2.index)
    m2 = market.copy()
    m2.index = pd.DatetimeIndex(m2.index)
    last = m2.ffill().iloc[-1].copy()
    if live_index is not None and np.isfinite(live_index) and live_index > 0:
        last["VN30"] = float(live_index)
    from app.models.hypernet_lstm import EXTRA_NEEDS
    for c in {c for cols in EXTRA_NEEDS.values() for c in cols} & set(last.index):
        last[c] = float((live_extra or {}).get(c, np.nan)) if c != "VN30F1M_VOL" else np.nan
    m2.loc[day] = last
    return r2, m2.sort_index(), float(ok[known].mean()) if known.any() else 0.0


def nowcast(model, returns, market, live_prices, last_close, live_index, day, base=None, live_extra=None):
    """Dự báo B4 tại phiên tạm `day`; `base` = ViewSet theo đóng cửa (None → tính luôn). Không fit lại."""
    t_e = time.perf_counter()
    r2, m2, cov = extend(returns, market, live_prices, last_close, live_index, day, live_extra)
    ms_extend = (time.perf_counter() - t_e) * 1000
    if base is None:
        base = model.predict(returns, returns.index[-1], market)
    t0 = time.perf_counter()
    v = model.predict(r2, pd.Timestamp(day), m2)
    ms = (time.perf_counter() - t0) * 1000
    return Nowcast(pd.Timestamp(day), v, base, ms, cov, ms_extend, ms)


def compare_table(nc, tickers=None):
    """DataFrame theo mã: dự báo theo đóng cửa, dự báo trong phiên, thay đổi (lợi suất H phiên); chỉ mã có view ở ít nhất một bên."""
    b = pd.Series(np.where(nc.base.kept, nc.base.q, np.nan), index=nc.base.tickers)
    n = pd.Series(np.where(nc.views.kept, nc.views.q, np.nan), index=nc.views.tickers)
    df = pd.DataFrame({"close": b, "live": n.reindex(b.index)})
    df["change"] = df["live"] - df["close"]
    df = df[df[["close", "live"]].notna().any(axis=1)]
    if tickers is not None:
        df = df.reindex([t for t in tickers if t in df.index])
    return df.sort_values("live", ascending=False, na_position="last")
