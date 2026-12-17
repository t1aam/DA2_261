"""Hồi quy: `views.prepare` lọc mã có độ lệch chuẩn suy biến qua nhiều vòng phải chia lại khúc sau mỗi lần lọc.

Lỗi gặp khi chạy probe B4 với dữ liệu từ 2017-08: hai mã niêm yết muộn bị loại ở hai vòng khác nhau (loại mã A làm khúc huấn luyện ngắn
lại → mã B hết dữ liệu trong khúc mới); nếu chỉ lặp 2 vòng và thoát mà không chia lại → mặt nạ `tr` lệch kích thước mảng mẫu
→ IndexError ở `i[tr]`.
"""
import numpy as np
import pandas as pd

from app.models.views import prepare


def _late_listed(a0=280, b0=270, T=400, seed=0):
    R = 0.01 * np.random.default_rng(seed).standard_normal((T, 5))
    R[:a0, 3] = np.nan
    R[:b0, 4] = np.nan
    return pd.DataFrame(R, index=pd.bdate_range("2020-01-01", periods=T), columns=["a", "b", "c", "A", "B"])


def test_prepare_two_rounds_of_degenerate_scale_keeps_masks_aligned():
    df = _late_listed()
    P = prepare(df, df.index[-1], 10, 5, 0.4)
    n = len(P.s)
    assert len(P.i) == len(P.X) == len(P.y) == len(P.tr) == len(P.es) == len(P.va) == n
    assert np.isfinite(P.scale[P.i]).all()
    kept = {P.tickers[j] for j in np.unique(P.i)}
    assert {"a", "b", "c"} <= kept and not {"A", "B"} & kept
    tr_end = P.s[P.tr].max()
    assert P.s[P.es].min() >= tr_end + 5 and P.s[P.va].min() >= P.s[P.es].max() + 5


def test_prepare_unchanged_when_no_ticker_dropped():
    df = _late_listed().drop(columns=["A", "B"])
    a, b = prepare(df, df.index[-1], 10, 5, 0.4), prepare(df, df.index[-1], 10, 5, 0.4)
    assert np.array_equal(a.s, b.s) and np.array_equal(a.tr, b.tr) and np.allclose(a.scale, b.scale)
    assert np.isfinite(a.scale).all() and len(np.unique(a.i)) == 3
