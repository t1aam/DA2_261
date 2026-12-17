"""Red-team news-alerts: job `news_alerts.update` (chạy mỗi lần `scripts/launch.py` khởi động) so với cảnh báo đọc ở ngày dữ liệu.

DB tạm trong tmp_path (`app.db.migrate`), trang CafeF giả bằng `httpx.MockTransport`, Jev giả bằng `MockJev` (nhãn MOCK).
Mỗi test một lỗi; docstring ghi kịch bản và kết quả mong đợi đúng.
"""
from datetime import date

import httpx
import pandas as pd
import pytest

from app.backtest import jev_news as JN
from app.data.news_sources import CafefNews
from app.db import engine, migrate, repository
from app.dss.monitoring import news_alerts as NA
from app.dss.monitoring.jev_client import MockJev

DAYS = pd.bdate_range("2026-10-01", "2026-12-18")
FRI, SUN = date(2026, 12, 18), date(2026, 12, 20)
BAD = ("AAA", "/fri.chn", "2026-12-18 10:00", "AAA bị khởi tố lãnh đạo")
WEEKEND = [("AAA", f"/w{i}.chn", f"2026-12-{19 + i % 2} {8 + i}:00", f"AAA họp đại hội cổ đông lần {i}") for i in range(10)]


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "news_update.duckdb")
    migrate.migrate(c)
    c.executemany("INSERT INTO market.index_daily VALUES ('VNINDEX', ?, 1000, 1)", [[d.date()] for d in DAYS])
    repository.upsert("market.prices_daily", pd.DataFrame({"ticker": "AAA", "date": [d.date() for d in DAYS], "close": 10_000.0,
                                                           "adj_close": 10_000.0, "volume": 1000}), ["ticker", "date"], c)
    c.execute("INSERT INTO market.vn30_membership VALUES ('AAA', '2020-01-01', NULL)")
    c.executemany("INSERT INTO market.news_cafef VALUES (?, ?, ?, ?)", [list(r) for r in [BAD, *WEEKEND]])
    yield c
    engine.close()


def _answers(state, questions):
    """Jev giả: 'khởi tố' → xấu, còn lại trung tính."""
    out = {}
    for q in questions:
        k = JN.NEG if "khởi tố" in state["tin"][q[2:]] else JN.NEUTRAL
        out[q] = {"type": "choice", "choice": k, "probabilities": {JN.NEUTRAL: 0.1, JN.POS: 0.1, JN.NEG: 0.1, k: 0.8}}
    return out


def test_weekend_update_labels_window_of_data_date(conn, monkeypatch):
    """Kịch bản: người dùng mở ứng dụng Chủ nhật 20/12. `launch.py` chạy `news_alerts update` không có --as-of nên
    `as_of = date.today()` = 20/12, còn trang Khuyến nghị đọc cảnh báo ở ngày dữ liệu `b.ctx.as_of` = thứ Sáu 18/12 (
    caption: "10 tin mới nhất mỗi mã trong 20 phiên tới ngày dữ liệu"). Cuối tuần có 10 tin mới của AAA, nên lời gọi Jev chỉ
    gửi 10 tin thứ Bảy/Chủ nhật (sau ngày dữ liệu t) và tin xấu thứ Sáu "AAA bị khởi tố lãnh đạo" — nằm trong cửa sổ của t —
    không bao giờ được xếp loại: trang hiện 0/1 tin đã xếp loại, không có cảnh báo. Lời gọi Jev dùng tin đăng sau t.
    (Cũng xảy ra mọi buổi sáng ngày thường và khi giá VCI trễ mà CafeF vẫn tải được.)
    Mong đợi đúng: `update` xếp loại cửa sổ tin của ngày dữ liệu (phiên mới nhất ≤ hôm nay) — tin thứ Sáu có nhãn và hiện
    trong cảnh báo ở t; không lời gọi Jev nào chứa tin đăng sau t."""
    class Sunday(date):
        @classmethod
        def today(cls):
            return SUN

    monkeypatch.setattr(NA, "date", Sunday)

    def handler(req):
        return httpx.Response(200, text="<ul></ul>")

    f = CafefNews(transport=httpx.MockTransport(handler), pause=0, sleep=lambda s: None)
    jev = MockJev(_answers)
    NA.update(conn, fetcher=f, client=jev, log=lambda *a: None)
    f.close()
    t = NA.calendar(conn, SUN)[-1].date()
    assert t == FRI
    a = NA.alerts(conn, t, ["AAA"])
    sent_after_t = sorted({ti for s, _ in jev.calls for ti in s["tin"].values() if ti in {w[3] for w in WEEKEND}})
    assert [i["url"] for i in a["items"]] == ["/fri.chn"] and not sent_after_t, (a, len(sent_after_t))
