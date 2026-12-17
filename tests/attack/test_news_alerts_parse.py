"""Red-team news-alerts: bộ đọc trang tin CafeF `app.data.news_sources.parse_news` (đầu vào ngoài, endpoint web không chính thức).

Không gọi mạng: trang HTML dựng trong test. Mỗi test một lỗi; docstring ghi kịch bản và kết quả mong đợi đúng.
"""
import time
from datetime import datetime

from app.data.news_sources import parse_news


def test_parse_news_malformed_page_is_not_catastrophic_backtracking():
    """Kịch bản: phản hồi hỏng hoặc độc (trang lỗi, bố cục đổi, thẻ `<a>` không đóng) gồm 400 mục
    `<span class="timeTitle">…</span><a href="…">…` mà không có `</a>` (~28 KB, cỡ một trang thật vài chục KB).
    Regex `ITEM` có hai đoạn lười `.*?` lồng sau mỗi `timeTitle`: khi `(.*?)</a>` thất bại, máy regex lùi vào `.*?` trước để thử
    từng `<a` kế tiếp rồi lại quét tới cuối trang ⇒ O(n³) theo số mục (đo: 200 mục 0,4 s, 400 mục 3,4 s, mỗi lần gấp đôi ×8;
    ~230 KB ≈ 30 phút). Không có giới hạn cỡ phản hồi; bước tin trong `scripts/launch.py` treo tới `NEWS_TIMEOUT_S` = 600 s,
    `python -m app.data.news_sources` không có hạn giờ.
    Mong đợi đúng: thời gian đọc tuyến tính theo cỡ trang — trang 28 KB đọc xong dưới 1 giây, không mục nào hợp lệ."""
    page = '<li><span class="timeTitle">17/12/2026 09:00</span><a href="/x.chn">tin' * 400
    t0 = time.perf_counter()
    rows = parse_news(page)
    dt = time.perf_counter() - t0
    assert rows == [] and dt < 1.0, (len(rows), round(dt, 2))


def test_parse_news_item_without_link_does_not_lend_its_time_to_next_item():
    """Kịch bản: trong trang có một mục không có thẻ `<a>` (tin đã gỡ liên kết, mục video, bố cục khác), mục sau là tin có link.
    Regex `timeTitle … .*? <a href>` (DOTALL) vượt qua ranh giới `<li>`: giờ đăng của mục không có link (10/12 09:00) bị gán cho
    tiêu đề của mục sau (đăng thật 17/12 08:00), còn giờ thật của mục sau bị nuốt. Trang "không xếp đúng thứ tự tuyệt đối"
    (docstring `fetch`) nên giờ gán sai có thể SỚM hơn giờ thật ⇒ tin đăng 17/12 lọt vào cửa sổ `window_news` của các mốc
    10/12–16/12 (look-ahead trong backtest jevN_p28, và cảnh báo ở ngày dữ liệu trước khi tin xuất hiện).
    Mong đợi đúng: mỗi tiêu đề mang đúng giờ đăng trong mục `<li>` của chính nó (mục không có link bị bỏ)."""
    page = ('<ul><li><span class="timeTitle">10/12/2026 09:00</span><span class="video">Video: họp báo</span></li>'
            '<li><span class="timeTitle">17/12/2026 08:00</span><a class="docnhanhTitle" href="/b.chn">B bị khởi tố</a></li></ul>')
    rows = parse_news(page)
    assert rows == [(datetime(2026, 12, 17, 8, 0), "B bị khởi tố", "/b.chn")], rows
