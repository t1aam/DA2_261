"""Red-team news-alerts: mục "Tin cần lưu ý" của trang Streamlit 5_Khuyen_nghi.py.

DB tạm (fixture `conn` của tests/test_ui.py: dữ liệu tổng hợp 6 mã, không mạng, không đọc .env); AppTest chạy trang thật.
Mỗi test một lỗi; docstring ghi kịch bản và kết quả mong đợi đúng.
"""
# ruff: noqa: F811
import pandas as pd

from scripts import prepare_demo
from tests.test_ui import DAYS, TICK, FakeModel, click, conn, page  # noqa: F401

ALL_CLEAR = "Không có tin nào được Jev xếp là xấu"


def test_unlabeled_news_is_not_presented_as_all_clear(conn):
    """Kịch bản: mọi mã có tin CafeF trong cửa sổ tới ngày dữ liệu nhưng Jev chưa xếp loại tin nào (không có khoá
    OPENROUTER_API_KEY, hết ngân sách hay lỗi mạng lúc `news_alerts update` chạy ⇒ JEV_UNAVAILABLE ⇒ không ghi nhãn — đúng
    bất biến "lỗi Jev → chưa có nhãn"). Trang Khuyến nghị vẫn in câu chính "Không có tin nào được Jev xếp là xấu cho cổ đông
    trong 20 phiên gần nhất." (chỉ chú thích nhỏ ghi "đã xếp loại 0/N tin"): tin CHƯA đọc được trình bày như tin đã đọc và
    không xấu, tức lỗi Jev hiện ra giống "trung tính". React (`NewsAlerts`) có cùng nhánh `items.length ? … : "Không có tin…"`.
    Mong đợi đúng: khi còn tin trong cửa sổ chưa có nhãn (ở đây 0 tin có nhãn), trang không in câu "không có tin xấu" mà nói
    rõ tin chưa được Jev xếp loại."""
    prepare_demo.prepare(conn, models=(FakeModel,))
    day = DAYS[-1]
    conn.executemany("INSERT INTO market.news_cafef VALUES (?, ?, ?, ?)",
                     [[t, f"/{t.lower()}.chn", day + pd.Timedelta(hours=9), f"{t} bị xử phạt thuế"] for t in TICK])
    assert conn.execute("SELECT count(*) FROM dss.news_labels").fetchone()[0] == 0
    at = page("5_Khuyen_nghi.py").run()
    at = click(at, "Chạy khuyến nghị")
    assert not at.exception
    texts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    cap = next(c for c in texts if "đã xếp loại" in c)
    assert "đã xếp loại 0/" in cap, cap
    assert not any(ALL_CLEAR in t for t in texts), [t for t in texts if ALL_CLEAR in t or "đã xếp loại" in t]
