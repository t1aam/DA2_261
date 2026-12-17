"""Red-team: dữ liệu biên trong DB → trang Streamlit phải hiện thông báo, không traceback.

DB tạm trong tmp_path (DUCKDB_PATH), dữ liệu tổng hợp của tests/test_ui.py; không mở data/dss_vn30.duckdb, không mạng.
"""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.db import engine, migrate
from scripts import prepare_demo
from tests.test_ui import DAYS, UI, FakeModel, seed

PAGES = sorted((UI / "pages").glob("[1-7]_*.py"))


def _reset(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "attack.duckdb"))
    engine.close()
    st.cache_data.clear()
    st.cache_resource.clear()
    return engine.get_conn()


@pytest.fixture
def conn(tmp_path, monkeypatch):
    c = _reset(tmp_path, monkeypatch)
    migrate.migrate(c)
    seed(c)
    prepare_demo.prepare(c, models=(FakeModel,))
    yield c
    engine.close()


def run_page(name):
    return AppTest.from_file(str(UI / "pages" / name), default_timeout=60).run()


def _no_vn30(c):
    c.execute("DELETE FROM market.index_daily WHERE index_code = 'VN30'")


def _short_history(c):
    c.execute("DELETE FROM market.prices_daily WHERE date < ?", [DAYS[-10].date()])
    c.execute("DELETE FROM market.index_daily WHERE date < ?", [DAYS[-10].date()])


@pytest.mark.parametrize("mutate", [_no_vn30, _short_history], ids=["thieu_VN30_Index", "lich_su_10_phien"])
@pytest.mark.parametrize("page", ["3_Phuong_an.py", "4_Kich_ban.py", "5_Khuyen_nghi.py"])
def test_bundle_error_is_shown_not_traceback(conn, mutate, page):
    """Kịch bản: DB có giá nhưng (a) thiếu chuỗi VN30-Index, hoặc (b) mới có 10 phiên (vừa tải lần đầu / tải dở).
    `D.build_bundle` ném ValueError ("thiếu VN30-Index trong dữ liệu" / "không đủ dữ liệu VN30-Index để ước lượng λ_mkt").
    Trang 3, 4, 5 gọi `common.bundle(...)` ở đầu trang, ngoài mọi try (3_Phuong_an.py:16, 4_Kich_ban.py:17,
    5_Khuyen_nghi.py:19 — trang 5 chỉ bọc decide_session, không bọc bundle) → Streamlit hiện traceback.
    Đúng: trang không có exception, hiện st.error/st.info nêu vấn đề và cách sửa (UI_RULES: lỗi nêu vấn đề và cách sửa)."""
    mutate(conn)
    at = run_page(page)
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.error or at.info


@pytest.mark.parametrize("mutate", [
    lambda c: c.execute("DELETE FROM market.index_daily"),
    lambda c: (c.execute("DELETE FROM market.prices_daily WHERE date < ?", [DAYS[-1].date()]),
               c.execute("DELETE FROM market.index_daily WHERE date < ?", [DAYS[-1].date()])),
], ids=["khong_co_chi_so", "moi_1_phien"])
def test_page1_market_overview_error_is_shown(conn, mutate):
    """Kịch bản: trang 1 (trang mặc định khi mở app) trên DB (a) có giá cổ phiếu nhưng chưa có dòng nào trong
    market.index_daily, hoặc (b) mới tải được 1 phiên. `common.overview` → `D.market_overview` ném KeyError 'date' /
    IndexError "single positional indexer is out-of-bounds"; 1_Tong_quan.py:20 không bắt → traceback ngay trang đầu.
    Đúng: không exception; trang báo chưa đủ dữ liệu chỉ số / chưa đủ kỳ để so sánh."""
    mutate(conn)
    at = run_page("1_Tong_quan.py")
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.error or at.info or at.warning


def test_partial_latest_day_pages_3_4_do_not_crash(conn):
    """Kịch bản: lần tải ngày mới nhất bị dở, chỉ AAA có giá ở ngày đó (5 mã còn lại có giá tới hôm trước).
    build_bundle lấy universe = mã có giá ở ngày cuối → 1 mã; `D.evaluate` → generate_candidates ném
    ValueError "w_max quá nhỏ: n·w_max < 1". Trang 3 gọi `D.evaluate(b)` ngoài try (3_Phuong_an.py:23), trang 4 gọi
    `D.scenario_table` ngoài try (4_Kich_ban.py:62) → traceback. (Trang 5 thì bắt được và báo lỗi.)
    Đúng: trang 3 và 4 không exception, hiện thông báo lỗi thân thiện như trang 5."""
    conn.execute("DELETE FROM market.prices_daily WHERE date = ? AND ticker <> 'AAA'", [DAYS[-1].date()])
    for page in ("3_Phuong_an.py", "4_Kich_ban.py"):
        st.cache_resource.clear()
        at = run_page(page)
        assert not at.exception, (page, [str(e.value) for e in at.exception])


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_unmigrated_db_pages_tell_user(tmp_path, monkeypatch, path):
    """Kịch bản: DUCKDB_PATH trỏ tới file chưa có lược đồ (gõ nhầm đường dẫn → engine.get_conn tự tạo file rỗng,
    hoặc quên `make migrate`). `common.require_data` chỉ xử lý max(date) IS NULL; truy vấn market.prices_daily /
    dss.backtest_metrics ném duckdb.CatalogException → mọi trang hiện traceback.
    Đúng: không exception; trang báo CSDL chưa có lược đồ/dữ liệu và chỉ lệnh `make migrate` hoặc tải dữ liệu."""
    _reset(tmp_path, monkeypatch)
    try:
        at = AppTest.from_file(str(path), default_timeout=60).run()
        assert not at.exception, [str(e.value)[:200] for e in at.exception]
        assert at.error or at.info
    finally:
        engine.close()
