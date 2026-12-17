"""Red-team: trang Thiết lập / kiểm tra đầu vào (`D.check_setup`) và hệ quả trên trang 3-5.

DB tạm trong tmp_path (DUCKDB_PATH), dữ liệu tổng hợp 6 mã của tests/test_ui.py; không mạng.
"""
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.db import engine, migrate
from app.ui import data as D
from scripts import prepare_demo
from tests.test_ui import DAYS, UI, FakeModel, seed

EMPTY = pd.DataFrame({"ticker": [], "shares": []})


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "attack.duckdb"))
    engine.close()
    st.cache_data.clear()
    st.cache_resource.clear()
    c = engine.get_conn()
    migrate.migrate(c)
    seed(c)
    prepare_demo.prepare(c, models=(FakeModel,))
    yield c
    engine.close()


def test_w_max_feasibility_checked_on_tradable_universe(conn):
    """Kịch bản: mã FFF không có giá ở ngày mới nhất (tạm ngừng giao dịch / tải thiếu) nên lõi chỉ xét 5 mã.
    Người dùng nhập w_max = 0,18, g_max = 0,40. `check_setup` kiểm khả thi trên `members` (6 mã, data.py:195-202):
    6 × 0,18 = 1,08 ≥ 1 → chấp nhận, nút Lưu bật. Nhưng 5 × 0,18 = 0,90 < 1: trang 3 và 4 traceback
    "w_max quá nhỏ: n·w_max < 1", trang 5 báo "Không tính được khuyến nghị".
    Đúng: check_setup trả Setup None và lỗi ở w_max/g_max (kiểm trên tập mã giao dịch được, cùng tập lõi dùng)."""
    conn.execute("DELETE FROM market.prices_daily WHERE date = ? AND ticker = 'FFF'", [DAYS[-1].date()])
    setup, err = D.check_setup(5e8, "Cân bằng", 3.0, 0.18, 0.40, EMPTY, D.market_info(conn))
    assert setup is None and ("w_max" in err or "g_max" in err), (setup, err)


def test_small_capital_explanation_matches_orders(conn):
    """Kịch bản: nhà đầu tư nhỏ nhập vốn 10 triệu đồng, chưa giữ mã nào (giá 14-29 nghìn, lô 100 = 1,4-2,9 triệu).
    check_setup chấp nhận; decide_session ra REBALANCE/BALANCED nhưng R08 co lệnh mua rồi làm tròn lô → 0 lệnh.
    `facts_of` (data.py:445-449) lấy số mã và tỷ trọng từ `d.weights` (mục tiêu) chứ không từ danh mục sau lệnh, nên lời
    diễn giải nói "Danh mục đề xuất ... gồm 6 mã; mã lớn nhất: AAA 20,00% ..." ngay trước "Không có lệnh nào cần đặt",
    và bảng "Tỷ trọng sau quyết định" (5_Khuyen_nghi.py:73) hiện 20%/mã trong khi sau quyết định vẫn 100% tiền mặt.
    Đúng: số mã trong diễn giải bằng số mã thực có sau khi đặt các lệnh (ở đây 0), hoặc check_setup chặn vốn này."""
    s, _err = D.check_setup(1e7, "Cân bằng", 3.0, 0.2, 0.4, EMPTY, D.market_info(conn))
    if s is None:
        return
    _, views = D.load_live_views(conn)
    b = D.build_bundle(conn, s, views)
    res = D.run_recommendation(conn, b)
    f = D.facts_of(b, res)
    shares = b.ctx.shares.copy()
    for o in res.orders:
        i = b.ctx.tickers.index(o.ticker)
        shares[i] += o.shares if o.side == "BUY" else -o.shares
    held_after = int((shares > 0).sum())
    assert f.get("n_names", held_after) == held_after, (f.get("n_names"), held_after, len(res.orders), D.explain(f))


def test_page5_after_weights_table_matches_orders(conn):
    """Kịch bản như trên, qua giao diện: lưu thiết lập vốn 10 triệu, trang 5 bấm "Chạy khuyến nghị".
    Bảng "Tỷ trọng sau quyết định" lấy `d.weights` (5_Khuyen_nghi.py:73) → cột "Sau quyết định" tổng 100% dù không có lệnh
    nào và danh mục hiện tại rỗng. Đúng: tổng cột "Sau quyết định" khớp danh mục sau lệnh (≈ 0%) hoặc trang cảnh báo rõ
    rằng vốn không đủ mua một lô (không có bảng tỷ trọng ảo)."""
    s, _ = D.check_setup(1e7, "Cân bằng", 3.0, 0.2, 0.4, EMPTY, D.market_info(conn))
    if s is None:
        return
    at = AppTest.from_file(str(UI / "pages" / "5_Khuyen_nghi.py"), default_timeout=60)
    at.session_state["setup"] = s
    at.run()
    next(b for b in at.button if b.label == "Chạy khuyến nghị").click().run()
    assert not at.exception
    res = at.session_state["rec"]["res"]
    assert not res.orders
    tables = [df.value for df in at.dataframe if "Sau quyết định" in df.value.columns]
    if not tables:
        return
    after = tables[0]["Sau quyết định"].map(lambda x: float(x.replace("%", "").replace(".", "").replace(",", ".")) / 100)
    assert np.isclose(after.sum(), 0.0, atol=0.01), tables[0]
