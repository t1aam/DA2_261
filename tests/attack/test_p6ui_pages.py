"""Red-team: tương tác trên trang Kịch bản (4) và Khuyến nghị (5).

DB tạm trong tmp_path (DUCKDB_PATH), dữ liệu tổng hợp của tests/test_ui.py; Jev OFF, không mạng.
"""
import re

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.db import engine, migrate
from app.ui import data as D
from scripts import prepare_demo
from tests.test_ui import UI, FakeModel, seed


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


def page(name):
    return AppTest.from_file(str(UI / "pages" / name), default_timeout=60)


def click(at, label):
    return next(b for b in at.button if b.label == label).click().run()


def test_page5_stale_recommendation_after_setup_change(conn):
    """Kịch bản: ở trang 5 bấm "Chạy khuyến nghị" với thiết lập mặc định (Cân bằng, 500 triệu). Sang trang Thiết lập
    đổi sang Tăng trưởng, vốn 2 tỷ, lưu; quay lại trang 5. `st.session_state["rec"]` cũ vẫn được hiển thị
    (5_Khuyen_nghi.py:38-43 không so rec với thiết lập/ngày hiện hành): đầu trang ghi "hồ sơ Tăng trưởng", ngay dưới là
    diễn giải "hồ sơ Cân bằng", lệnh tính cho vốn 500 triệu, và nút "Phê duyệt" vẫn bật → người dùng phê duyệt một
    khuyến nghị không thuộc thiết lập đang hiện.
    Đúng: khi thiết lập (hoặc ngày dữ liệu) khác lần chạy, trang bỏ kết quả cũ hoặc cảnh báo rõ và không cho phê duyệt."""
    at = page("5_Khuyen_nghi.py").run()
    click(at, "Chạy khuyến nghị")
    assert at.session_state["rec"]["facts"]["profile"] == "Cân bằng"
    at.session_state["setup"] = D.Setup(**{**D.default_setup().__dict__, "profile": "Tăng trưởng", "risk_lambda": 1.5,
                                          "g_max": 0.5, "capital": 2e9})
    at.run()
    assert not at.exception
    shown = [m.value for m in at.markdown if m.value.startswith("Tại ngày dữ liệu")]
    stale_shown = any("hồ sơ Cân bằng" in s for s in shown)
    warned = any("thiết lập" in w.value.lower() for w in at.warning)
    assert not stale_shown or warned, (shown, [(b.label, b.disabled) for b in at.button])


def test_page4_infinite_manual_view_is_rejected_not_traceback(conn):
    """Kịch bản: ở bảng "Nhận định tay" của trang 4 nhập q = ∞ cho AAA (giá trị trạng thái của data_editor gán qua
    session_state, đúng đường AppTest khuyến nghị). Trang chỉ kiểm `pd.isna(q)` (4_Kich_ban.py:42) nên ∞ lọt qua,
    `D.manual_posterior` ném ValueError "q của ['AAA'] phải là số" và lời gọi ở 4_Kich_ban.py:58 nằm ngoài try → traceback.
    (Trình duyệt thật có gửi được ∞ hay không: chưa xác minh; lỗi kiểm tra đầu vào của trang thì tái hiện được.)
    Đúng: không exception; st.error nêu "AAA: lợi suất phải là số hữu hạn" và kịch bản nhận định tay không được tính."""
    at = page("4_Kich_ban.py")
    at.session_state["ui_mode"] = "Chuyên gia"
    at.session_state["manual_q"] = {"edited_rows": {}, "added_rows": [{"ticker": "AAA", "q": float("inf")}],
                                    "deleted_rows": []}
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any("AAA" in e.value for e in at.error)


def test_page4_invalid_index_shock_does_not_drop_sector_scenario(conn):
    """Kịch bản: trang 4 nhập sốc VN30-Index = −100% (không hợp lệ), sốc ngành giữ −15% (hợp lệ).
    Hai lời gọi shock_mu nằm chung một try (4_Kich_ban.py:52-56): sốc chỉ số ném ValueError nên sốc ngành không bao giờ
    được tính, bảng so sánh chỉ còn "Gốc" mà không báo kịch bản ngành bị bỏ.
    Đúng: báo lỗi cho sốc chỉ số, kịch bản "Sốc ngành ..." vẫn được tính và hiển thị."""
    at = page("4_Kich_ban.py").run()
    at.number_input(key="shock_ix").set_value(-100.0).run()
    assert not at.exception
    assert any("sốc" in e.value.lower() for e in at.error)
    txt = " ".join(str(df.value) for df in at.dataframe)
    assert "Sốc ngành" in txt, txt[:500]


def test_page5_numbers_in_vi_locale(conn):
    """Kịch bản: demo mặc định (vốn 500 triệu, toàn tiền mặt) → R08 co lệnh mua; trang 5 in nguyên thông điệp lõi vào
    caption "Điều chỉnh lệnh: R08 tiền mua 500,678,076 > khả dụng 500,000,000; co lệnh mua theo 0.999"
    (5_Khuyen_nghi.py:69; cùng kiểu ở dòng 49, 57). Số dạng en-US cạnh số vi-VN ("1.234,5") ngay trên cùng trang:
    "500,678,076" đọc theo vi-VN là 500,678 đồng. UI_RULES: định dạng số theo locale; data.py tự nhận chuẩn vi-VN.
    Đúng: không có số kiểu en-US (nhóm nghìn bằng dấu phẩy như 500,678,076; thập phân bằng dấu chấm như 0.999)."""
    at = page("5_Khuyen_nghi.py").run()
    click(at, "Chạy khuyến nghị")
    assert not at.exception
    texts = [c.value for c in at.caption] + [e.value for e in at.error] + [m.value for m in at.markdown]
    bad = [t for t in texts if re.search(r"\b\d{1,3}(?:,\d{3}){2,}\b", t) or re.search(r"\b0\.\d+\b", t)]
    assert not bad, bad
