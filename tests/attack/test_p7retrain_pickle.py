"""Tấn công deserialize pickle champion (đường dẫn lấy từ `model.retrain_registry`)."""
import contextlib
import pickle
from pathlib import Path

import pytest
from p7retrain_common import Evil, Good, champion_row, make_cfg, make_conn, run

from app.db import engine


@pytest.fixture
def env(tmp_path):
    conn, cfg = make_conn(tmp_path), make_cfg(tmp_path)
    run(conn, cfg, Good, 100)
    yield conn, cfg, tmp_path
    engine.close()


@pytest.mark.parametrize("where", ["absolute_outside", "traversal"])
def test_load_refuses_artifact_path_outside_models_dir(env, where):
    """Kịch bản: ai đó sửa bảng registry (DuckDB là file thường, không ký) cho `artifact_path` của champion trỏ ra
    ngoài `retrain.models_dir` — đường dẫn tuyệt đối tới thư mục khác, hoặc `models_dir/../evil.pkl`. Lần
    `retrain` kế tiếp gọi `_load` → `pickle.load` file đó → thực thi mã tuỳ ý.
    Đúng: `_load` chỉ mở file nằm trong `models_dir` (resolve rồi kiểm tra cha), ngoài ra từ chối (ValueError);
    tuyệt đối không unpickle — file đánh dấu không được tạo ra."""
    conn, cfg, tmp = env
    marker = tmp / "pwned.txt"
    if where == "absolute_outside":
        evil = tmp / "outside" / "evil.pkl"
        evil.parent.mkdir()
        stored = str(evil)
    else:
        evil = tmp / "evil.pkl"
        stored = str(Path(cfg["retrain"]["models_dir"]) / ".." / "evil.pkl")
    evil.write_bytes(pickle.dumps(Evil(marker)))
    mid, _ = champion_row(conn)
    conn.execute("UPDATE model.retrain_registry SET artifact_path = ? WHERE model_id = ?", [stored, mid])
    with contextlib.suppress(Exception):
        run(conn, cfg, Good, 130)
    assert not marker.exists(), f"đã unpickle file ngoài models_dir: {stored}"


def test_load_detects_replaced_artifact(env):
    """Kịch bản: file pickle của champion trong `runs/models/` bị thay bằng pickle độc (cùng tên, cùng chỗ). Docstring
    module hứa 'chỉ đọc lại file do chính hệ thống ghi', nhưng registry không lưu băm nội dung artifact nên `_load`
    không phân biệt được → thực thi mã tuỳ ý ở lần `retrain`/`should_retrain` kế tiếp.
    Đúng: registry lưu SHA-256 của file lúc `_save`; `_load` so băm trước khi unpickle, lệch thì từ chối."""
    conn, cfg, tmp = env
    marker = tmp / "pwned.txt"
    _, path = champion_row(conn)
    Path(path).write_bytes(pickle.dumps(Evil(marker)))
    with contextlib.suppress(Exception):
        run(conn, cfg, Good, 130)
    assert not marker.exists(), "đã unpickle artifact bị thay mà không kiểm tra toàn vẹn"
