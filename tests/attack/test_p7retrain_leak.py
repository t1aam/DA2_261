"""Rò rỉ dữ liệu: mô hình được chấm phải chỉ dùng thông tin ≤ mốc chấm."""
import pytest
from p7retrain_common import CALLS, DAYS, Good, make_cfg, make_conn, run

from app.db import engine
from app.models import retrain as rt


@pytest.fixture
def env(tmp_path):
    conn, cfg = make_conn(tmp_path), make_cfg(tmp_path)
    CALLS.clear()
    yield conn, cfg
    engine.close()


def test_retrain_as_of_before_champion_cutoff_uses_future_model(env):
    """Kịch bản: champion đã thăng cấp với data_cutoff = ngày 140; sau đó chạy `retrain` tại as_of = ngày 110 (chạy lại
    lịch sử/backfill, hoặc DB được khôi phục từ bản sao lưu). `retrain` vẫn `_load` champion (đã fit bằng dữ liệu tới ngày 140)
    và chấm nó trên các mốc ≤ 110 → quyết định thăng cấp tại 110 dùng dữ liệu tương lai.
    Đúng: không mô hình nào có ngày cắt > as_of được dùng trong lần retrain tại as_of (từ chối bằng ValueError hoặc bỏ
    qua champion đó)."""
    conn, cfg = env
    run(conn, cfg, Good, 140)
    CALLS.clear()
    try:
        run(conn, cfg, Good, 110)
    except ValueError:
        pass
    bad = [(c, d) for c, d in CALLS if c > DAYS[110]]
    assert not bad, f"mô hình fit tới {bad[0][0].date()} được chấm trong retrain tại {DAYS[110].date()}"


def test_should_retrain_as_of_before_champion_cutoff_uses_future_model(env):
    """Kịch bản: champion data_cutoff = ngày 140, gọi `should_retrain` tại as_of = ngày 110. `p - c` âm (< H) nên không
    kích hoạt theo lịch, rơi vào nhánh trôi dạt: chấm champion (đã thấy dữ liệu tới 140) trên mốc ≤ 110 → kết luận
    trôi dạt tại 110 dựa trên mô hình biết tương lai.
    Đúng: as_of < data_cutoff của champion thì không chấm champion đó (báo lỗi hoặc coi là cần huấn luyện lại)."""
    conn, cfg = env
    run(conn, cfg, Good, 140)
    CALLS.clear()
    try:
        rt.should_retrain(conn, "B3", DAYS[110], cfg)
    except ValueError:
        pass
    bad = [(c, d) for c, d in CALLS if c > DAYS[110]]
    assert not bad, f"should_retrain tại {DAYS[110].date()} chấm mô hình fit tới {bad[0][0].date()}"


def test_champion_scored_in_sample_against_out_of_sample_challenger(env):
    """Kịch bản: champion thăng cấp tại ngày 125 (bản lưu fit lại tới as_of=125). `retrain` tại ngày 130 chấm
    challenger (fit ≤ ngày 90) và champion trên cùng các mốc 95..110, nhãn thực hiện tới 130. Champion đã thấy toàn bộ
    nhãn của các mốc 95, 100, 105 (≤ 125) khi fit → điểm của champion là trong mẫu, challenger là ngoài mẫu; so sánh
    thiên vị giữ champion (LSTM quá khớp sẽ gần như không bao giờ bị thay). Docstring `retrain` nói 'chấm với champion
    ngoài mẫu'.
    Đúng: mọi lần predict dùng để chấm trong `retrain` phải ở mốc ≥ ngày cắt dữ liệu của mô hình được chấm."""
    conn, cfg = env
    run(conn, cfg, Good, 125)
    CALLS.clear()
    run(conn, cfg, Good, 130)
    insample = [(c, d) for c, d in CALLS if d < c]
    assert not insample, (f"{len(insample)} lần chấm trong mẫu, ví dụ mô hình fit tới {insample[0][0].date()} "
                          f"được chấm tại {insample[0][1].date()}")
