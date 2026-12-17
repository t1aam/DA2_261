"""Dữ liệu bổ sung: hợp đồng tương lai VN30 (VCI) và khối ngoại theo mã (CafeF).

    python -m app.data.extra_sources futures [--db PATH] [--start 2017-08-01]          # VN30F1M ngày (1 request VCI)
    python -m app.data.extra_sources foreign [--db PATH] [--start ...] [--tickers ...]  # lịch sử khối ngoại CafeF (nhiều request)

- VN30F1M: `gap-chart` của VCI (đã xác minh: nến ngày từ 2017-08-10), ghi `market.futures_daily`.
- Khối ngoại: endpoint web KHÔNG chính thức của CafeF, mỗi trang tối đa 30 dòng, tham số ngày MM/dd/yyyy; dữ liệu một số năm bị
  trùng dòng (FPT 2019–2021). Mọi dòng qua `clean_foreign` (bỏ trùng giống hệt, bỏ ngày trùng mâu thuẫn, bỏ ngày ngoài lịch VNINDEX,
  bỏ dòng âm, gắn cờ giá ngầm định lệch) trước khi ghi `market.foreign_daily`; báo cáo chất lượng trả về cho người chạy.
- Không gửi thông tin cá nhân: UA trình duyệt chung. Nghỉ ≥ `pause` giây giữa các request.
"""
import argparse
import time
from datetime import date, datetime

import httpx
import numpy as np
import pandas as pd

from app.db import engine, repository
from app.db.repository import FUT_SYMBOL, upsert

CAFEF_URL = "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/GDKhoiNgoai.ashx"
CAFEF_PAGE = 30
UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json, text/plain, */*"}
FOREIGN_COLS = ["ticker", "date", "buy_vol", "sell_vol", "buy_val", "sell_val", "room", "own_pct", "close_raw"]
PRICE_BAND = (0.7, 1.3)


def load_futures(client, conn, end, start="2017-08-01", symbol=FUT_SYMBOL):
    """Tải nến ngày `symbol` trong [start, end] qua VciClient.get_ohlcv và upsert market.futures_daily. Trả số dòng ghi."""
    repository.ensure_extra_tables(conn)
    df = client.get_ohlcv(symbol, start, end)
    df = df[df["close"] > 0].copy()
    if df.empty:
        return 0
    df["date"] = df["date"].dt.date
    df.insert(0, "symbol", symbol)
    df["volume"] = df["volume"].fillna(0).astype("int64")
    return upsert("market.futures_daily", df[["symbol", "date", "open", "high", "low", "close", "volume"]], ["symbol", "date"], conn)


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _close_raw(s):
    """'46,30 (+3,81%)' → 46300.0 (đồng; CafeF ghi nghìn đồng, dấu phẩy thập phân). Không đọc được → NaN."""
    try:
        return float(str(s).split("(")[0].strip().replace(".", "").replace(",", ".")) * 1000.0
    except ValueError:
        return np.nan


def parse_cafef(payload, ticker):
    """JSON một trang CafeF → (DataFrame FOREIGN_COLS, TotalCount). Dòng không đọc được ngày bị bỏ."""
    data = (payload or {}).get("Data") or {}
    rows = []
    for r in data.get("Data") or []:
        try:
            d = datetime.strptime(r["Ngay"], "%d/%m/%Y").date()
        except (KeyError, TypeError, ValueError):
            continue
        rows.append({"ticker": ticker, "date": d, "buy_vol": _num(r.get("KLMua")), "sell_vol": _num(r.get("KLBan")),
                     "buy_val": _num(r.get("GtMua")), "sell_val": _num(r.get("GtBan")), "room": _num(r.get("RoomConLai")),
                     "own_pct": _num(r.get("DangSoHuu")), "close_raw": _close_raw(r.get("ThayDoi"))})
    return pd.DataFrame(rows, columns=FOREIGN_COLS), int(data.get("TotalCount") or 0)


class CafefForeign:
    """Đọc lịch sử khối ngoại một mã theo từng khung năm (giới hạn trang 30 dòng)."""

    def __init__(self, transport=None, pause=0.8, sleep=time.sleep, max_pages=60):
        """Nhận transport (để test), thời gian nghỉ giữa request, hàm ngủ, số trang tối đa mỗi khung năm."""
        self._http = httpx.Client(timeout=20, headers=UA, transport=transport)
        self.pause, self._sleep, self.max_pages = pause, sleep, max_pages
        self.requests = 0

    def close(self):
        """Đóng kết nối HTTP."""
        self._http.close()

    def _page(self, ticker, a, b, page):
        q = {"Symbol": ticker, "StartDate": a.strftime("%m/%d/%Y"), "EndDate": b.strftime("%m/%d/%Y"),
             "PageIndex": page, "PageSize": CAFEF_PAGE}
        r = self._http.get(CAFEF_URL, params=q)
        self.requests += 1
        self._sleep(self.pause)
        r.raise_for_status()
        body = r.json()
        if body.get("Success") is not True:
            raise ValueError(f"CafeF {ticker} {a}–{b} trang {page}: Success != true ({body.get('Message')})")
        return parse_cafef(body, ticker)

    def fetch(self, ticker, start, end):
        """Mọi dòng (chưa làm sạch) của `ticker` trong [start, end]; đọc từng khung năm, mỗi khung đọc đến khi đủ TotalCount dòng
        hoặc trang rỗng hoặc chạm max_pages."""
        start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
        out = []
        for y in range(start.year, end.year + 1):
            a, b = max(start, date(y, 1, 1)), min(end, date(y, 12, 31))
            got, total, page = 0, None, 1
            while page <= self.max_pages:
                df, tc = self._page(ticker, a, b, page)
                total = tc if total is None else total
                if df.empty:
                    break
                out.append(df)
                got += len(df)
                if got >= total:
                    break
                page += 1
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=FOREIGN_COLS)


def clean_foreign(raw, calendar):
    """Làm sạch dữ liệu thô một hoặc nhiều mã → (DataFrame sạch, dict báo cáo theo mã).

    Bỏ: dòng trùng giống hệt (giữ 1); mọi dòng của (mã, ngày) có giá trị mâu thuẫn; ngày ngoài lịch VNINDEX `calendar`; dòng có số âm
    hoặc thiếu cả mua lẫn bán. Không bỏ nhưng đếm: giá ngầm định GT/KL lệch giá đóng cửa thô ngoài PRICE_BAND."""
    cal = {pd.Timestamp(d).date() for d in calendar}
    rep = {}
    keep = []
    for t, g in raw.groupby("ticker", sort=True):
        r = {"raw": len(g)}
        u = g.drop_duplicates()
        r["exact_dup"] = len(g) - len(u)
        n_per = u.groupby("date").size()
        bad_dates = set(n_per[n_per > 1].index)
        r["conflict_dates"] = len(bad_dates)
        u = u[~u["date"].isin(bad_dates)]
        off = ~u["date"].isin(cal)
        r["off_calendar"] = int(off.sum())
        u = u[~off]
        val = u[["buy_vol", "sell_vol", "buy_val", "sell_val"]]
        neg = (val < 0).any(axis=1) | (val[["buy_val", "sell_val"]].isna().all(axis=1))
        r["negative_or_empty"] = int(neg.sum())
        u = u[~neg]
        px = pd.concat([u["buy_val"] / u["buy_vol"].where(u["buy_vol"] > 0),
                        u["sell_val"] / u["sell_vol"].where(u["sell_vol"] > 0)], axis=1).mean(axis=1)
        ratio = px / u["close_raw"]
        r["price_flag"] = int(((ratio < PRICE_BAND[0]) | (ratio > PRICE_BAND[1])).sum())
        r["kept"] = len(u)
        if len(u):
            span = [d for d in cal if u["date"].min() <= d <= u["date"].max()]
            r["first"], r["last"] = str(u["date"].min()), str(u["date"].max())
            r["coverage"] = round(len(u) / max(len(span), 1), 4)
        rep[t] = r
        keep.append(u)
    clean = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=FOREIGN_COLS)
    return clean.sort_values(["ticker", "date"]).reset_index(drop=True), rep


def load_foreign(conn, fetcher, tickers, start, end, log=print):
    """Tải + làm sạch + upsert market.foreign_daily cho `tickers`; trả {mã: báo cáo chất lượng}. Lỗi một mã không dừng mã khác."""
    repository.ensure_extra_tables(conn)
    cal = [d[0] for d in conn.execute("SELECT date FROM market.index_daily WHERE index_code = 'VNINDEX'").fetchall()]
    report = {}
    for t in tickers:
        try:
            clean, rep = clean_foreign(fetcher.fetch(t, start, end), cal)
            r = rep.get(t, {"raw": 0, "kept": 0})
            if len(clean):
                upsert("market.foreign_daily", clean.assign(source="CAFEF"), ["ticker", "date"], conn)
        except (httpx.HTTPError, ValueError) as e:
            r = {"error": str(e)[:200]}
        report[t] = r
        log(t, r)
    return report


def main(argv=None):
    """Điểm vào dòng lệnh."""
    from app.data.jobs import default_end
    from app.data.vci_client import VciClient
    ap = argparse.ArgumentParser(prog="python -m app.data.extra_sources")
    ap.add_argument("cmd", choices=["futures", "foreign"])
    ap.add_argument("--db")
    ap.add_argument("--start", default="2017-08-01")
    ap.add_argument("--end")
    ap.add_argument("--tickers", nargs="+", help="mặc định: mọi mã có trong market.prices_daily")
    a = ap.parse_args(argv)
    conn = engine.get_conn(a.db)
    end = pd.Timestamp(a.end).date() if a.end else default_end()
    if a.cmd == "futures":
        c = VciClient()
        try:
            print({"rows": load_futures(c, conn, end, a.start)})
        finally:
            c.close()
        return
    tickers = a.tickers or [r[0] for r in conn.execute("SELECT DISTINCT ticker FROM market.prices_daily ORDER BY 1").fetchall()]
    f = CafefForeign()
    try:
        rep = load_foreign(conn, f, tickers, a.start, end)
    finally:
        f.close()
    print({"tickers": len(rep), "requests": f.requests, "errors": [t for t, r in rep.items() if "error" in r]})


if __name__ == "__main__":
    main()
