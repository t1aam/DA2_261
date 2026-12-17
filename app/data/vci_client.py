"""Client HTTP cho API công khai Vietcap (VCI) (reverse-engineering, không có tài liệu chính thức).

Không gửi thông tin cá nhân hay khoá: chỉ UA trình duyệt chung cố định. Thử lại: 5xx/lỗi mạng backoff 1,2,4 s (tối đa 3 lần);
429 theo Retry-After (tối đa 30 s); body chứa "1015" (Cloudflare) chờ >= 30 s; 403 dừng ngay (VciBlocked).
"""
import time
from datetime import UTC, datetime, timedelta, timezone

import httpx
import pandas as pd

TRADING = "https://trading.vietcap.com.vn"
IQ = "https://iq.vietcap.com.vn/api/iq-insight-service"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0.0.0 Safari/537.36")
HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9,vi-VN;q=0.8,vi;q=0.7",
    "Content-Type": "application/json",
    "Origin": "https://trading.vietcap.com.vn",
    "Referer": "https://trading.vietcap.com.vn/",
    "User-Agent": UA,
}
ICT = timezone(timedelta(hours=7))


class VciError(RuntimeError):
    """Lỗi khi gọi API VCI."""


class VciBlocked(VciError):
    """HTTP 403: không thử lại."""


class VciClient:
    """Client HTTP đọc dữ liệu công khai từ VCI (có nghỉ giữa các lần gọi và thử lại)."""
    def __init__(self, transport=None, pause=0.7, sleep=time.sleep, max_retries=3):
        """Nhận transport (để test), thời gian nghỉ, hàm ngủ và số lần thử lại tối đa."""
        self._http = httpx.Client(timeout=15, headers=HEADERS, transport=transport)
        self.pause, self._sleep, self.max_retries = pause, sleep, max_retries
        self.retries = 0
        self.failures = 0

    def close(self):
        """Đóng kết nối HTTP."""
        self._http.close()

    @staticmethod
    def _rate_wait(r):
        """Thời gian chờ khi bị giới hạn tốc độ (429/1015)."""
        try:
            wait = min(float(r.headers.get("Retry-After", 5)), 30.0)
        except ValueError:
            wait = 5.0
        if "1015" in r.text[:300]:
            wait = max(wait, 30.0)
        return wait

    def _request(self, method, url, **kw):
        for attempt in range(self.max_retries + 1):
            wait = None
            try:
                r = self._http.request(method, url, **kw)
            except httpx.TransportError as e:
                err, wait = f"mạng: {type(e).__name__}", 2 ** attempt
            else:
                if r.status_code == 403:
                    self.failures += 1
                    raise VciBlocked(f"403 {url}")
                if r.status_code == 429 or (r.status_code >= 400 and "1015" in r.text[:300]):
                    err = f"HTTP {r.status_code}"
                    wait = self._rate_wait(r)
                elif r.status_code >= 500:
                    err, wait = f"HTTP {r.status_code}", 2 ** attempt
                elif r.status_code >= 400:
                    self.failures += 1
                    raise VciError(f"HTTP {r.status_code} {url}")
                else:
                    self._sleep(self.pause)
                    return r
            if attempt == self.max_retries:
                self.failures += 1
                raise VciError(f"{err} sau {attempt + 1} lần: {url}")
            self.retries += 1
            self._sleep(wait)

    def _iq(self, path, **params):
        body = self._request("GET", f"{IQ}/{path}", params=params).json()
        if body.get("successful") is not True:
            self.failures += 1
            raise VciError(f"iq {path}: successful != true ({body.get('msg')})")
        return body["data"]

    def ohlcv_raw(self, symbols, start, end):
        """POST gap-chart; trả về list theo mã (mảng song song t,o,h,l,c,v). `to` = cuối ngày `end` UTC, countBack = số ngày lịch."""
        s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
        to = int(datetime(e.year, e.month, e.day, 23, 59, 59, tzinfo=UTC).timestamp())
        to = min(to, int(time.time()))
        frm = int(datetime(s.year, s.month, s.day, tzinfo=UTC).timestamp())
        body = {"timeFrame": "ONE_DAY", "symbols": list(symbols), "to": to, "from": frm,
                "countBack": (e - s).days + 1}
        return self._request("POST", f"{TRADING}/api/chart/OHLCChart/gap-chart", json=body).json()

    @staticmethod
    def to_frame(item, start=None):
        """Một phần tử gap-chart → DataFrame(date, open, high, low, close, volume); ngày theo ICT, lọc date >= start."""
        t = pd.to_datetime(pd.to_numeric(pd.Series(item["t"])), unit="s", utc=True)
        df = pd.DataFrame({"date": t.dt.tz_convert(ICT).dt.tz_localize(None).dt.normalize(),
                           "open": item["o"], "high": item["h"], "low": item["l"], "close": item["c"],
                           "volume": item["v"]})
        if start is not None:
            df = df[df["date"] >= pd.Timestamp(start)]
        return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)

    def get_ohlcv(self, symbol, start, end):
        """OHLCV ngày của một mã hoặc chỉ số (VN30, VNINDEX) trong [start, end]. countBack tính theo ngày lịch >= số phiên
        nên một request đủ (smoke: FPT trả 4335 nến trong một lần)."""
        res = self.ohlcv_raw([symbol], start, end)
        if not res or not res[0].get("t"):
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        return self.to_frame(res[0], start)

    def get_vn30_members(self):
        """Danh sách mã thuộc rổ VN30 (đã sắp xếp)."""
        r = self._request("GET", f"{TRADING}/api/price/symbols/getByGroup", params={"group": "VN30"}).json()
        return sorted(x["symbol"] for x in r)

    def get_icb(self):
        """Toàn thị trường: list dict bản ghi search-bar (có icbLv1..4)."""
        return self._iq("v2/company/search-bar", language=1)

    def get_company(self, ticker):
        """Thông tin chi tiết công ty của `ticker`."""
        return self._iq("v1/company/details", ticker=ticker, language=1)

    def get_market_cap_quarterly(self, ticker):
        """Vốn hoá theo quý của `ticker`."""
        return self._iq(f"v1/company/{ticker}/statistics-financial", period="Q")

    def get_events(self, ticker, start, end):
        """Sự kiện quyền (mọi trang) của `ticker`."""
        fmt = lambda d: pd.Timestamp(d).strftime("%Y%m%d")
        rows, page = [], 0
        while True:
            d = self._iq("v1/events", ticker=ticker, fromDate=fmt(start), toDate=fmt(end), page=page, size=50)
            rows += d["content"]
            if d.get("last", True) or not d["content"]:
                return rows
            page += 1
