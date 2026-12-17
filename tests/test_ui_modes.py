"""Chế độ Cơ bản / Chuyên gia: 8 trang x 2 chế độ không lỗi, khuyến nghị giống nhau, ánh xạ câu hỏi -> hồ sơ ở các biên."""
# ruff: noqa: F811, I001
import pytest
from streamlit.testing.v1 import AppTest

from app.ui import basic
from tests.test_ui import UI, FakeModel, PAGES, click, conn, prepare_demo  # noqa: F401

MODES = ["Cơ bản", "Chuyên gia"]
FILES = [UI / "Home.py", *PAGES]


def run(path, mode):
    at = AppTest.from_file(str(path), default_timeout=60)
    at.session_state["ui_mode"] = mode
    return at.run()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_pages_run_in_both_modes(conn, path, mode):
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = run(path, mode)
    assert not at.exception, [e.value for e in at.exception]


def test_default_mode_is_basic(conn):
    at = AppTest.from_file(str(UI / "pages" / "1_Tong_quan.py"), default_timeout=60).run()
    assert at.session_state["ui_mode"] == "Cơ bản"


def test_recommendation_identical_in_both_modes(conn):
    prepare_demo.prepare(conn, models=(FakeModel,))
    out = []
    for mode in MODES:
        at = run(UI / "pages" / "5_Khuyen_nghi.py", mode)
        at = click(at, "Chạy khuyến nghị")
        assert not at.exception
        rec = at.session_state["rec"]
        d = rec["res"].decision
        out.append((d.action, d.portfolio, d.source, tuple(round(float(x), 9) for x in d.weights),
                    [(o.ticker, o.side, o.shares) for o in rec["res"].orders]))
    assert out[0] == out[1]


@pytest.mark.parametrize("answers,expect", [
    ([0, 0, 0, 0], "Thận trọng"), ([1, 0, 0, 0], "Thận trọng"),
    ([1, 1, 0, 0], "Thận trọng"), ([1, 1, 1, 0], "Cân bằng"),
    ([1, 1, 1, 1], "Cân bằng"), ([2, 1, 1, 1], "Cân bằng"),
    ([2, 2, 1, 1], "Tăng trưởng"), ([2, 2, 2, 2], "Tăng trưởng")])
def test_questions_map_to_profile(answers, expect):
    assert basic.profile_from_answers(answers) == expect


@pytest.mark.parametrize("bad", [[0, 0, 0], [0, 0, 0, 3], [0, 0, 0, None]])
def test_questions_reject_bad_answers(bad):
    with pytest.raises(ValueError):
        basic.profile_from_answers(bad)


def test_profiles_exist_in_config():
    from app.config import load_settings
    assert set(basic.PROFILES) <= set(load_settings()["profiles"])


@pytest.mark.parametrize("vol,expect", [(0.9, "Xanh"), (0.91, "Vàng"), (1.1, "Vàng"), (1.11, "Đỏ"), (0.0, "Xanh")])
def test_risk_light_edges(vol, expect):
    assert basic.risk_light(vol, 1.0)[0] == expect


def test_risk_light_missing_data():
    assert basic.risk_light(float("nan"), 1.0)[0] == "–" and basic.risk_light(1.0, 0.0)[0] == "–"


def test_shock_loss_vnd():
    assert basic.shock_loss_vnd([0.5, 0.0], [1.2, 1.0], 1e9, -0.1) == pytest.approx(-6e7)


def _reg_rows(conn):
    from app.models import retrain
    retrain.ensure_schema(conn)
    for mid, st_, cut, ts in (("B4_old", "retired", "2026-01-02", "2026-01-05 10:00:00"),
                              ("B4_new", "champion", "2026-06-01", "2026-06-03 09:00:00")):
        conn.execute(f"INSERT INTO {retrain.TABLE} (model_id, model_name, data_cutoff, trained_at, status, reason) "
                     "VALUES (?, 'B4', ?, ?, ?, 'theo lịch')", [mid, cut, ts, st_])


@pytest.mark.parametrize("mode", MODES)
def test_page7_registry_empty(conn, mode):
    at = run(UI / "pages" / "7_Du_lieu_mo_hinh.py", mode)
    assert not at.exception and any("Chưa có lần huấn luyện lại" in i.value for i in at.info)
    assert conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'retrain_registry'").fetchone()[0] == 0


@pytest.mark.parametrize("mode", MODES)
def test_page7_registry_two_rows(conn, mode):
    _reg_rows(conn)
    at = run(UI / "pages" / "7_Du_lieu_mo_hinh.py", mode)
    assert not at.exception, [e.value for e in at.exception]
    if mode == "Cơ bản":
        assert any("Mô hình B4 cập nhật lần cuối ngày 03/06/2026, dùng dữ liệu tới 01/06/2026" in m.value for m in at.markdown)
    else:
        assert any("B4_new" in str(df.value) and "B4_old" in str(df.value) for df in at.dataframe)
