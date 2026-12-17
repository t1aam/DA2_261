"""Tiêu đề tin theo mã từ CafeF (jev-news-tone).

    python -m app.data.news_sources --db PATH --tickers FPT HPG ... [--since 2017-11-01]

- Endpoint web KHÔNG chính thức `Events_RelatedNews_New.aspx`, 30 tin mỗi trang, mới trước cũ sau, trang quá cuối trả danh sách rỗng
  (vd. FPT: trang 40 về 08/2018). Chỉ lưu tiêu đề, giờ đăng (giờ Việt Nam, theo trang) và đường dẫn.
- Thuộc tính `title` của thẻ có thể chứa dấu ngoặc kép không thoát, nên tiêu đề lấy từ nội dung thẻ `<a>`.
- Không gửi thông tin cá nhân: UA trình duyệt chung. Nghỉ ≥ `pause` giây giữa các request.
"""
import argparse
import html
import re
import time
from datetime import datetime

import httpx
import pandas as pd

from app.db import engine
from app.db.repository import upsert

NEWS_URL = "https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx"
UA = {"User-Agent": "Mozilla/5.0"}
NEWS_DDL = ("CREATE TABLE IF NOT EXISTS market.news_cafef (ticker VARCHAR NOT NULL, url VARCHAR NOT NULL, "
            "published_at TIMESTAMP NOT NULL, title VARCHAR NOT NULL, PRIMARY KEY (ticker, url))")
ITEM = re.compile(r'class="timeTitle">\s*(\d{2}/\d{2}/\d{4} \d{2}:\d{2})\s*</span>.*?<a[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', re.DOTALL)
ABS = re.compile(r"^https?://(?:www\.)?cafef\.vn(?=/)", re.IGNORECASE)


def safe_path(href):
    """Đường dẫn gốc trên cafef.vn (một `/` đầu, không `//`, `@`, `\\`, khoảng trắng hay ký tự điều khiển) hoặc None.
    Liên kết tuyệt đối của cafef.vn được rút về đường dẫn."""
    path = ABS.sub("", href.strip()).split("?")[0]
    if not path.startswith("/") or path.startswith("//") or "@" in path or "\\" in path or re.search(r"[\s\x00-\x1f]", path):
        return None
    return path


def cafef_link(url):
    """Liên kết https an toàn tới tin CafeF từ đường dẫn đã lưu, hoặc None nếu đường dẫn không an toàn."""
    path = safe_path(url or "")
    return None if path is None else "https://cafef.vn" + path


def parse_news(text):
    """[(giờ đăng, tiêu đề, đường dẫn bỏ tham số)] của một trang; đọc theo từng `<li>`; mục hỏng (ngày sai, tiêu đề rỗng,
    không có liên kết, đường dẫn không an toàn) bị bỏ."""
    out = []
    for chunk in re.split(r"(?i)<li\b", text):
        m = ITEM.search(chunk)
        if m is None:
            continue
        ts, href, title = m.groups()
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", "", title)).split())
        path = safe_path(href)
        try:
            when = datetime.strptime(ts, "%d/%m/%Y %H:%M")
        except ValueError:
            continue
        if title and path:
            out.append((when, title, path))
    return out


class CafefNews:
    """Đọc mọi trang tin của một mã tới trang rỗng hoặc `max_pages`."""

    def __init__(self, transport=None, pause=1.0, sleep=time.sleep, max_pages=150):
        """Nhận transport (để test), thời gian nghỉ giữa request, hàm ngủ, số trang tối đa mỗi mã."""
        self._http = httpx.Client(timeout=30, headers=UA, transport=transport, follow_redirects=True)
        self.pause, self._sleep, self.max_pages = pause, sleep, max_pages
        self.requests = 0

    def close(self):
        """Đóng kết nối HTTP."""
        self._http.close()

    def page(self, ticker, i):
        """Các mục của trang `i` (đánh số từ 1)."""
        r = self._http.get(NEWS_URL, params={"symbol": ticker, "floorID": 0, "configID": 0, "PageIndex": i, "PageSize": 30,
                                             "Type": 1})
        self.requests += 1
        self._sleep(self.pause)
        r.raise_for_status()
        return parse_news(r.text)

    def fetch(self, ticker, since=None):
        """DataFrame (ticker, url, published_at, title), bỏ đường dẫn trùng (giữ lần gặp đầu). Dừng ở trang rỗng, hoặc sau trang mà
        mọi mục cũ hơn `since` (mục không xếp đúng thứ tự tuyệt đối nên không cắt giữa trang)."""
        rows, since = [], pd.Timestamp(since) if since is not None else None
        for i in range(1, self.max_pages + 1):
            items = self.page(ticker, i)
            if not items:
                break
            rows += items
            if since is not None and max(w for w, _, _ in items) < since:
                break
        df = pd.DataFrame(rows, columns=["published_at", "title", "url"]).drop_duplicates("url")
        df.insert(0, "ticker", ticker)
        return df[["ticker", "url", "published_at", "title"]]


def load_news(conn, fetcher, tickers, since=None, log=print, max_errors=None):
    """Tải và ghi `market.news_cafef` cho từng mã; lỗi một mã không dừng mã khác, trừ khi có `max_errors` mã lỗi liên tiếp (các mã
    còn lại bị bỏ qua). Trả {mã: số tin hoặc thông báo lỗi}."""
    conn.execute(NEWS_DDL)
    rep, run = {}, 0
    for t in tickers:
        if max_errors and run >= max_errors:
            rep[t] = "Skipped"
            continue
        try:
            df = fetcher.fetch(t, since)
            if len(df):
                upsert("market.news_cafef", df, ["ticker", "url"], conn)
            rep[t] = len(df)
            run = 0
            span = f"{df['published_at'].min():%Y-%m-%d} → {df['published_at'].max():%Y-%m-%d}" if len(df) else ""
            log(t, len(df), span)
        except (httpx.HTTPError, ValueError) as e:
            rep[t] = f"{type(e).__name__}"
            run += 1
            log(t, "lỗi", type(e).__name__)
    return rep


def main(argv=None):
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(prog="python -m app.data.news_sources")
    ap.add_argument("--db")
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--since", default="2017-11-01")
    a = ap.parse_args(argv)
    f = CafefNews()
    try:
        print(load_news(engine.get_conn(a.db), f, a.tickers, a.since), {"requests": f.requests})
    finally:
        f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
