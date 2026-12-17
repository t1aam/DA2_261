"""Logic thăng cấp / rollback / gọi lặp trên `model.retrain_registry`."""
from pathlib import Path

import pytest
from p7retrain_common import DAYS, Bad, Broken, Good, champion_row, make_cfg, make_conn, run

from app.data import jobs
from app.db import engine
from app.models import retrain as rt


@pytest.fixture
def tmp_env(tmp_path):
    yield tmp_path
    engine.close()


def test_nan_champion_blocks_promotion_forever(tmp_env):
    """Kịch bản: champion hỏng, mọi dự báo NaN → IC/hit = NaN. `retrain` với challenger tốt so
    `m_new['ic'] >= NaN + margin` → luôn False → challenger không bao giờ được thăng cấp; `should_retrain` cũng không
    phát hiện trôi dạt (n = 0). Mô hình hỏng bị kẹt làm champion vĩnh viễn.
    Đúng: champion không chấm được (chỉ số NaN) thì challenger có chỉ số hữu hạn phải được thăng cấp."""
    conn, cfg = make_conn(tmp_env), make_cfg(tmp_env)
    run(conn, cfg, Broken, 100)
    r = run(conn, cfg, Good, 130)
    assert r["promoted"], f"challenger tốt bị từ chối trước champion NaN: {r['reason']}"


def test_nan_challenger_promoted_when_registry_empty(tmp_env):
    """Kịch bản: registry rỗng, challenger hỏng (mọi dự báo NaN → metrics NaN, n = 0). `retrain` thăng cấp vô điều
    kiện ('chưa có champion') → mô hình không chấm được thành champion, chỉ số NaN ghi vào registry.
    Đúng: không thăng cấp khi chỉ số ngoài mẫu không hữu hạn (n = 0) — từ chối (ValueError) hoặc lưu challenger."""
    conn, cfg = make_conn(tmp_env), make_cfg(tmp_env)
    try:
        r = run(conn, cfg, Broken, 100)
    except ValueError:
        return
    assert not r["promoted"], f"mô hình NaN (n={r['metrics']['n']}) được thăng cấp champion"


def test_rollback_resurrects_rolled_back_model(tmp_env):
    """Kịch bản: A(100) → B(125) → C(130) lần lượt thăng cấp; rollback (C bị gỡ, B lại là champion). Sau đó D(135) thăng
    cấp, B về retired. Rollback D: truy vấn lấy bản retired có promoted_at lớn nhất < promoted_at(D) → chọn C — chính bản
    đã bị rollback vì lỗi — thay vì B (champion ngay trước D). rollback không cập nhật promoted_at/thứ tự kế nhiệm.
    Đúng: rollback D trả lại champion ngay trước D, tức B."""
    conn, cfg = make_conn(tmp_env), make_cfg(tmp_env)
    ids = {}
    for name, day in (("A", 100), ("B", 125), ("C", 130)):
        assert run(conn, cfg, Good, day)["promoted"]
        ids[name] = champion_row(conn)[0]
    assert rt.rollback(conn, "B3") == ids["B"]
    assert run(conn, cfg, Good, 135)["promoted"]
    back = rt.rollback(conn, "B3")
    assert back == ids["B"], f"rollback hồi sinh {back} (bản C đã bị gỡ) thay vì B={ids['B']}"


def test_check_retrain_repeats_after_rejected_challenger(tmp_env, monkeypatch):
    """Kịch bản: `run_daily --check-retrain` (= `jobs.retrain_models`). Champion cutoff ngày 100, DB tới ngày 130 →
    'theo lịch' → challenger tệ hơn, không thăng cấp. Gọi lại ngay (không có dữ liệu mới): `should_retrain` chỉ nhìn
    data_cutoff của champion nên lại kích hoạt theo lịch → fit lại và ghi thêm một challenger + một file pickle; lặp mỗi
    ngày cho tới khi có challenger thắng (registry và runs/models/ phình vô hạn, tốn thời gian fit LSTM thật).
    Đúng: gọi lặp với cùng dữ liệu không ghi thêm bản ghi (lần 2 trả 'skipped')."""
    conn, cfg = make_conn(tmp_env, n=131), make_cfg(tmp_env)
    run(conn, cfg, Good, 100)
    monkeypatch.setattr(rt, "default_factory", lambda name: Bad)
    monkeypatch.setattr(rt, "load_settings", lambda: cfg)
    first = jobs.retrain_models(conn, ["B3"])["B3"]
    assert first.get("promoted") is False
    n1 = len(rt.list_registry(conn, "B3"))
    second = jobs.retrain_models(conn, ["B3"])["B3"]
    n2 = len(rt.list_registry(conn, "B3"))
    assert n2 == n1 and "skipped" in second, f"gọi lặp ghi thêm bản ghi: {n1} → {n2}; {second}"


def test_missing_champion_artifact_blocks_retrain(tmp_env, monkeypatch):
    """Kịch bản: `runs/models/` bị xoá/không đi kèm khi chép dự án (thư mục chạy, không nằm trong DB) nhưng registry
    vẫn còn champion. `jobs.retrain_models(..., force=True)` (CLI `retrain --force`) gọi `_load` champion →
    FileNotFoundError → không thể huấn luyện lại nữa nếu không sửa tay DB; với `run_daily --check-retrain`, lỗi ở B3
    còn chặn luôn B4.
    Đúng: artifact champion mất thì coi như champion không dùng được — vẫn huấn luyện và thăng cấp bản mới."""
    conn, cfg = make_conn(tmp_env, n=131), make_cfg(tmp_env)
    run(conn, cfg, Good, 100)
    Path(champion_row(conn)[1]).unlink()
    monkeypatch.setattr(rt, "default_factory", lambda name: Good)
    monkeypatch.setattr(rt, "load_settings", lambda: cfg)
    out = jobs.retrain_models(conn, ["B3"], force=True)["B3"]
    assert out["promoted"]
    assert rt.list_registry(conn, "B3").query("status == 'champion'").data_cutoff.iloc[0] == DAYS[130]
