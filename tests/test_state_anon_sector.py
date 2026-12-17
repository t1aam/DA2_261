"""Ẩn danh ngành: ngành chỉ có 1 mã không lộ trong state ẩn danh; tổng tỷ trọng ngành bảo toàn."""
import json

from test_rules import TICKERS, ctx_

from app.dss.monitoring.state_builder import build_state


class Cand:
    name = "X"
    passed_hard_rules = True

    def __init__(self):
        self.metrics = {"top5": [], "sector_weights": {"Ngân hàng": 0.3, "Bất động sản": 0.3, "Công nghệ Thông tin": 0.4}}


def _ctx():
    return ctx_(sectors=dict(zip(TICKERS, ["Ngân hàng", "Ngân hàng", "Bất động sản", "Bất động sản", "Công nghệ Thông tin"])))


def test_single_ticker_sector_merged_when_anonymous():
    ctx = _ctx()
    st = build_state(ctx, [Cand()], [], anonymous=True)
    text = json.dumps(st, ensure_ascii=False)
    assert "Công nghệ Thông tin" not in text
    assert not any(t in text for t in TICKERS)
    sw = st["candidates"]["X"]["sector_weights"]
    assert sw == {"Ngân hàng": 0.3, "Bất động sản": 0.3, "Khác": 0.4}
    assert abs(sum(sw.values()) - 1.0) < 1e-9


def test_non_anonymous_state_unchanged():
    st = build_state(_ctx(), [Cand()], [])
    assert "Công nghệ Thông tin" in st["candidates"]["X"]["sector_weights"]
