"""Giá khớp gần nhất từ bảng giá công khai của VCI (chỉ đọc).

`POST {TRADING}/api/price/v1/w/priceboard/tickers/price/group` {"group": "VN30"} trả snapshot 30 mã (s = mã, c = giá khớp gần nhất,
ref = giá tham chiếu; 0 khi chưa khớp) và `gap-chart` ONE_MINUTE cho VN30-Index. Snapshot không kèm giờ khớp nên cột `time` là giờ
lấy dữ liệu (ICT). Timeout ngắn, không thử lại: mọi lỗi trả None để giao diện rơi về giá đóng cửa trong DuckDB.
"""
import time
from collections import deque
from datetime import datetime

import httpx
import numpy as np
import pandas as pd

from app.data.vci_client import HEADERS, ICT, TRADING

SOURCE = "VCI bảng giá (giá khớp gần nhất)"
TIMEOUT = 5.0


TIMING = deque(maxlen=200)


def _kind(e):
    if isinstance(e, httpx.TimeoutException):
        return "timeout"
    if isinstance(e, httpx.HTTPStatusError):
        return f"http_{e.response.status_code}"
    if isinstance(e, httpx.HTTPError):
        return "net"
    return "json" if isinstance(e, ValueError) else "other"


def _post(path, body, transport=None):
    t_send, t0, kind = time.time(), time.perf_counter(), "ok"
    try:
        with httpx.Client(timeout=TIMEOUT, headers=HEADERS, transport=transport) as http:
            r = http.post(f"{TRADING}{path}", json=body)
            r.raise_for_status()
            return r.json()
    except Exception as e:
        kind = _kind(e)
        raise
    finally:
        TIMING.append((path, t_send, (time.perf_counter() - t0) * 1000, kind))


def latest_prices(tickers, transport=None, now=None):
    """DataFrame(ticker, price, time, source) cho các mã trong rổ VN30 có giá (`tickers` None = cả rổ); None nếu lỗi mạng/định dạng
    hoặc không có mã nào."""
    try:
        data = _post("/api/price/v1/w/priceboard/tickers/price/group", {"group": "VN30"}, transport)
        want = None if tickers is None else set(tickers)
        t = pd.Timestamp(now or datetime.now(ICT)).tz_localize(None)
        rows = [{"ticker": x["s"], "price": float(x["c"] or x["ref"]), "time": t, "source": SOURCE}
                for x in data if (want is None or x["s"] in want) and (x.get("c") or x.get("ref"))]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None
    return pd.DataFrame(rows) if rows else None


def latest_board(symbols, transport=None):
    """Bảng giá chi tiết `POST /api/price/symbols/getList`: DataFrame(symbol, price,
    acc_volume, foreign_buy_vol, foreign_sell_vol, foreign_buy_val, foreign_sell_val, room, open_interest, ticker) — `ticker` là mã
    giao dịch thật (với VN30F1M là mã KRX của hợp đồng hiện hành). Khối ngoại và khối lượng cộng dồn từ đầu phiên. Lỗi → None."""
    try:
        data = _post("/api/price/symbols/getList", {"symbols": list(symbols)}, transport)
        rows = []
        for x in data:
            m, li = x.get("matchPrice") or {}, x.get("listingInfo") or {}
            rows.append({"symbol": li.get("symbol") or m.get("symbol"), "ticker": li.get("ticker"),
                         "price": float(m.get("matchPrice") or 0) or float(li.get("refPrice") or 0),
                         "acc_volume": float(m.get("accumulatedVolume") or 0),
                         "foreign_buy_vol": float(m.get("foreignBuyVolume") or 0),
                         "foreign_sell_vol": float(m.get("foreignSellVolume") or 0),
                         "foreign_buy_val": float(m.get("foreignBuyValue") or 0),
                         "foreign_sell_val": float(m.get("foreignSellValue") or 0),
                         "room": float(m["currentRoom"]) if m.get("currentRoom") is not None else np.nan,
                         "open_interest": float(m["openInterest"]) if m.get("openInterest") is not None else np.nan})
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return pd.DataFrame(rows) if rows else None


def latest_futures(transport=None):
    """Bảng giá hợp đồng tương lai VN30 tháng gần: tra mã KRX hiện hành qua `VN30F1M` rồi đọc chính mã đó (gọi `VN30F1M` trực
    tiếp thì phần khớp lệnh rỗng). Trả 1 dòng như latest_board (symbol = VN30F1M) hoặc None."""
    m = latest_board(["VN30F1M"], transport)
    if m is None or m.empty or not m.loc[0, "ticker"]:
        return None
    code = m.loc[0, "ticker"]
    live = latest_board([code], transport) if code != "VN30F1M" else m
    if live is None or live.empty:
        return None
    return live.assign(symbol="VN30F1M", ticker=code).iloc[[0]].reset_index(drop=True)


def latest_index(code="VN30", transport=None):
    """(điểm chỉ số, thời điểm nến phút cuối theo ICT, naive) hoặc None nếu lỗi."""
    try:
        res = _post("/api/chart/OHLCChart/gap-chart", {"timeFrame": "ONE_MINUTE", "symbols": [code], "to": int(time.time()),
                                                       "countBack": 2}, transport)
        t = pd.to_datetime(int(res[0]["t"][-1]), unit="s", utc=True).tz_convert(ICT).tz_localize(None)
        return float(res[0]["c"][-1]), t
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
        return None
