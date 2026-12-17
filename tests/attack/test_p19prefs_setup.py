"""Red-team: kiểm tra cận ở trang Thiết lập (`check_setup`/`_check_prefs`) so với bối cảnh thật (`build_bundle`/`with_bounds`)."""
# ruff: noqa: F811
from datetime import date

import pandas as pd
import pytest

from app.ui import data as D
from tests.test_ui import DAYS, conn, good  # noqa: F401


def _short_history(c, ticker="FFF", keep=200):
    """Mã vẫn giao dịch hôm nay (thuộc rổ, có giá, không cờ xấu) nhưng chỉ có `keep` < 252 phiên → loại khỏi Σ (inp.ok = False)."""
    cut = DAYS[len(DAYS) - keep].date()
    c.execute("DELETE FROM market.prices_daily WHERE ticker = ? AND date < ?", [ticker, cut])


def bdf(*rows):
    return pd.DataFrame(rows, columns=["ticker", "lo", "hi"])


@pytest.mark.parametrize("bounds", [bdf(("FFF", 5.0, None)), bdf(("AAA", None, 0.0))],
                         ids=["floor_on_short_history_ticker", "exclude_one_more_ticker"])
def test_setup_accepted_but_build_bundle_rejects_bounds(conn, bounds):
    """Kịch bản: FFF thuộc VN30, có giá hôm nay nhưng chỉ 200 phiên lịch sử (< 252) nên `build_bundle` đưa FFF vào
    ctx.non_members (loại khỏi tối ưu). Người dùng đặt (a) FFF tối thiểu 5%, hoặc (b) AAA tối đa 0% (mặc định w_max 20%: còn
    BBB, CCC, DDD, EEE = 80% < 100%).

    Hiện tại: `_check_prefs` kiểm khả thi trên tập `tradable` (6 mã, gồm FFF) → trang 2 báo hợp lệ, cho Lưu; sau đó
    `with_bounds` trong `build_bundle` ném ValueError ("mã bị loại (chất lượng xấu/ngoài VN30)…" — sai, FFF vẫn trong VN30;
    hoặc "không đủ sức chứa") → mọi trang dùng bối cảnh (3, 4, 5, 9) đều hỏng, dù không có cận thì hệ thống vẫn chạy.
    Đúng: hai bước nhất quán — đã nhận thiết lập thì `build_bundle` dựng được bối cảnh; nếu không thì `check_setup` phải chặn
    ngay ở trang 2 với lời nhắn đúng nguyên nhân.
    """
    _short_history(conn)
    D.build_bundle(conn, D.default_setup(), None, date.today())
    s, _err = good(conn, bounds=bounds)
    if s is None:
        return
    D.build_bundle(conn, s, None, date.today())
