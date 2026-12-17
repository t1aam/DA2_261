"""Red-team news-alerts: phần cảnh báo mềm từ tin trong payload `/api/recommendation/*`.

DB tạm trong tmp_path (fixture `conn`/`client` của tests/test_api.py: dữ liệu tổng hợp, không mạng, không đọc .env).
Trang CafeF giả bằng `httpx.MockTransport`, Jev giả bằng `MockJev` (nhãn MOCK). Mỗi test một lỗi; docstring ghi kịch bản và
kết quả mong đợi đúng.
"""
# ruff: noqa: F811
from urllib.parse import urlsplit

import httpx
import pandas as pd

from app.backtest import jev_news as JN
from app.data.news_sources import CafefNews, load_news
from app.dss.monitoring import news_alerts as NA
from app.dss.monitoring.jev_client import MockJev
from tests.test_api import client, conn, setup_body  # noqa: F401


def _all_bad(state, questions):
    """Jev giả: mọi tiêu đề đều là tin xấu cho cổ đông."""
    p = {JN.NEUTRAL: 0.05, JN.POS: 0.05, JN.NEG: 0.9}
    return {q: {"type": "choice", "choice": JN.NEG, "probabilities": p} for q in questions}


def test_scraped_href_cannot_point_alert_link_to_foreign_host(client, conn):
    """Kịch bản: trang tin (endpoint web không chính thức, đầu vào ngoài không tin cậy) trả `href` không phải đường dẫn gốc
    của cafef.vn: `@evil.com/x.chn`, `:443@evil.com/y.chn`, `.evil.com/z.chn`. `parse_news` giữ nguyên href (chỉ cắt `?`),
    `alerts` trả nguyên, Streamlit (`"https://cafef.vn" + url`, LinkColumn hiện chữ "CafeF") và React
    (`<a href={`https://cafef.vn${url}`}>`) ghép thành `https://cafef.vn@evil.com/x.chn` (host evil.com, "cafef.vn" chỉ là
    userinfo) hoặc `https://cafef.vn.evil.com/z.chn` (host cafef.vn.evil.com): liên kết mang nhãn CafeF dẫn sang máy chủ lạ.
    Mong đợi đúng: mọi url trong `news_alerts.items` là đường dẫn gốc trên cafef.vn (ghép với `https://cafef.vn` ra host đúng
    `cafef.vn`); mục có href lạ bị bỏ hoặc chuẩn hoá. Tin hợp lệ `/ok.chn` vẫn được cảnh báo."""
    r0 = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()
    held, as_of = r0["news_alerts"]["tickers"], pd.Timestamp(r0["as_of"])
    assert held
    ts = f"{as_of:%d/%m/%Y} 09:00"
    page = "".join(f'<li><span class="timeTitle">{ts}</span><a class="docnhanhTitle" href="{h}">{held[0]} bị xử phạt {i}</a></li>'
                   for i, h in enumerate(["/ok.chn", "@evil.com/x.chn", ":443@evil.com/y.chn", ".evil.com/z.chn"]))

    def handler(req):
        one = req.url.params["symbol"] == held[0] and req.url.params["PageIndex"] == "1"
        return httpx.Response(200, text="<ul>" + (page if one else "") + "</ul>")

    f = CafefNews(transport=httpx.MockTransport(handler), pause=0, sleep=lambda s: None)
    load_news(conn, f, [held[0]], since=as_of - pd.Timedelta(days=40), log=lambda *a: None)
    f.close()
    assert NA.label_new(conn, MockJev(_all_bad), as_of.date(), [held[0]]) == {held[0]: "OK"}
    items = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()["news_alerts"]["items"]
    urls = [i["url"] for i in items]
    assert "/ok.chn" in urls, urls
    hosts = {u: urlsplit("https://cafef.vn" + u).hostname for u in urls}
    assert all(h == "cafef.vn" for h in hosts.values()), hosts


def test_news_step_failure_does_not_break_recommendation_run(client, conn):
    """Kịch bản: CSDL tạo bởi bản v1.1 (migration 001–004, chưa có 005_news) được mở bằng mã mới mà không chạy `make migrate`
    (`make demo`, chạy API trực tiếp: chỉ `scripts/launch.py` tự migrate). Cảnh báo tin là phần "chỉ để tham khảo" nhưng
    `_payload` gọi `NA.alerts` không bọc lỗi: `dss.news_labels` không tồn tại → CatalogException → POST /recommendation/run
    trả 500 SAU KHI `run_recommendation` đã ghi run vào dss.runs (bấm lại sinh thêm run). Streamlit tương tự: `common.guard` gọi
    `st.stop()` nên mục "Xuất báo cáo" và phần Jev phía sau biến mất.
    Mong đợi đúng: lỗi ở bước tin không làm hỏng khuyến nghị — API trả 200 với quyết định và lệnh không đổi, `news_alerts` ở trạng
    thái không đọc được (không có mục nào), không có cảnh báo giả."""
    conn.execute("DROP TABLE dss.news_labels")
    conn.execute("DROP TABLE market.news_cafef")
    conn.execute("DROP TABLE market.events_vci")
    conn.execute("DELETE FROM meta.schema_version WHERE version = 5")
    before = conn.execute("SELECT count(*) FROM dss.runs").fetchone()[0]
    r = client.post("/api/recommendation/run", json={"setup": setup_body()})
    persisted = conn.execute("SELECT count(*) FROM dss.runs").fetchone()[0] - before
    assert r.status_code == 200, (r.status_code, r.text[:200], f"run đã ghi: {persisted}")
    body = r.json()
    assert body["decision"]["status"] and body["news_alerts"]["items"] == []
