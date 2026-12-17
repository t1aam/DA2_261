"""Red-team: nhận định người dùng — `posterior_with_user_views`, `user_view_omega`."""
from datetime import date

import numpy as np
import pytest

from app.models import strategies as S


def _inp():
    return S.Inputs(["A", "B", "C"], np.array([True, True, True]), np.diag([0.01, 0.02, 0.03]), np.zeros(3),
                    np.array([0.01, 0.02, 0.03]), np.ones(3) / 3, 3.0, "equal", None)


def test_duplicate_user_view_ticker_silently_last_wins():
    """Kịch bản: API nhận hai nhận định trái chiều cho cùng mã A: (+10%, c = 0,5) và (−10%, c = 0,9).

    Hiện tại: vòng lặp ghi đè q[i], ω[i] → dòng sau thắng âm thầm (μ_A ≈ −0,089), dòng đầu bị bỏ mà không báo.
    Đúng: ValueError (tiếng Việt) như `parse_user_views` đã làm ở giao diện ("có nhiều dòng nhận định"), vì nhận định trùng
    là đầu vào mơ hồ; hàm lõi không được dựa vào việc giao diện đã lọc.
    """
    with pytest.raises(ValueError):
        S.posterior_with_user_views(_inp(), None, 0.05, ["A", "B", "C"], date(2026, 1, 5), [("A", 0.10, 0.5), ("A", -0.10, 0.9)])


@pytest.mark.parametrize("c", [-1.0, 50.0])
def test_confidence_outside_unit_interval_silently_clamped(c):
    """Kịch bản: mức tin c ngoài [0; 1] — c = −1 (vô nghĩa) hoặc c = 50 (truyền % thay vì phân số, lỗi đơn vị hay gặp).

    Hiện tại: `user_view_omega` kẹp âm thầm về 0,01 hoặc 0,99 → c = 50 thành nhận định gần như chắc chắn (ω ≈ τΣ/99) mà không
    báo lỗi. Hàm chỉ kẹp để giữ Ω ≻ 0 cho c ∈ (0; 1); giá trị ngoài [0; 1] là đầu vào sai.
    Đúng: ValueError (tiếng Việt) cho c < 0 hoặc c > 1.
    """
    with pytest.raises(ValueError):
        S.user_view_omega(0.01, 0.05, c)
