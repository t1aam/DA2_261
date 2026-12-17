"""Trang Theo dõi danh mục: hàm thuần tính tay, intraday lỗi -> None (httpx.MockTransport, không mạng), AppTest 2 chế độ."""
import httpx
import pandas as pd
import pytest

from app.data import intraday
from app.ui import data as D
from app.ui import monitor
from tests.test_ui import TICK, FakeModel, conn, page  # noqa: F401


def _px(**kw):
    return pd.Series(kw, dtype=float)


def test_positions_pnl_by_hand():
    """100 AAA giá 11, tham chiếu 10, vốn 9 -> lãi 200 (22,2%); 50 BBB giá 8, không giá vốn, tham chiếu 10 -> lỗ 100 (-20%)."""
    p = monitor.positions({"AAA": 100, "BBB": 50}, _px(AAA=11, BBB=8), _px(AAA=10, BBB=10), {"AAA": 9.0, "BBB": None})
    a, b = p.set_index("ticker").loc["AAA"], p.set_index("ticker").loc["BBB"]
    assert (a.value, a.pnl, a.from_cost) == (1100, 200, True) and a.pnl_pct == pytest.approx(11 / 9 - 1)
    assert (b.value, b.pnl, b.from_cost) == (400, -100, False) and b.pnl_pct == pytest.approx(-0.2)


def test_nav_and_cash_by_hand():
    """Vốn 3000, 100 AAA tham chiếu 10 (1000) -> tiền mặt 2000; giá mới 11 -> NAV 3100."""
    assert monitor.nav_and_cash(3000, {"AAA": 100}, _px(AAA=11), _px(AAA=10)) == (3100, 2000)


def test_drift_and_alerts_by_hand():
    """Hiện tại AAA 0,40, BBB 0,10, tiền 0,50; mục tiêu AAA 0,30, CCC 0,20, tiền 0,50. Lệch AAA +0,10, BBB +0,10, CCC -0,20;
    w_max 0,35 -> AAA vượt trần; ngành X (AAA+BBB = 0,50) vượt g_max 0,45."""
    cur = pd.Series({"AAA": 0.4, "BBB": 0.1, monitor.CASH: 0.5})
    tgt = pd.Series({"AAA": 0.3, "CCC": 0.2, monitor.CASH: 0.5})
    d = monitor.drift_table(cur, tgt)
    assert d["drift"].round(10).to_dict() == {"AAA": 0.1, "BBB": 0.1, "CCC": -0.2, monitor.CASH: 0.0}
    w = monitor.alerts(d, {"AAA": "X", "BBB": "X", "CCC": "Y"}, 0.35, 0.45)
    assert [k for k, _ in w].count("lech") == 3
    assert any(k == "tran" and m.startswith("AAA chiếm") for k, m in w)
    assert any(k == "tran" and m.startswith("Ngành X") for k, m in w)


def test_alerts_quiet_below_threshold():
    """Lệch đúng bằng ngưỡng 5 điểm và dưới trần -> không cảnh báo."""
    d = monitor.drift_table(pd.Series({"AAA": 0.25, monitor.CASH: 0.75}), pd.Series({"AAA": 0.20, monitor.CASH: 0.80}))
    assert monitor.alerts(d, {"AAA": "X"}, 0.35, 0.45) == []


def _t(handler):
    return httpx.MockTransport(handler)


def test_latest_prices_parses_board():
    """Bảng giá hợp lệ: c = 0 (chưa khớp) lấy ref; mã ngoài danh sách bị bỏ."""
    body = [{"s": "AAA", "c": 100, "ref": 90}, {"s": "BBB", "c": 0, "ref": 50}, {"s": "ZZZ", "c": 1, "ref": 1}]
    df = intraday.latest_prices(["AAA", "BBB"], _t(lambda r: httpx.Response(200, json=body)))
    assert df.set_index("ticker")["price"].to_dict() == {"AAA": 100.0, "BBB": 50.0}
    assert set(df.columns) == {"ticker", "price", "time", "source"}


@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(500, text="x"),
    lambda r: httpx.Response(200, text="<html>không phải JSON"),
    lambda r: httpx.Response(200, json={"lỗi": 1}),
    lambda r: httpx.Response(200, json=[{"x": 1}]),
    lambda r: httpx.Response(200, json=[]),
    lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("hết giờ")),
    lambda r: (_ for _ in ()).throw(httpx.ConnectError("mất mạng")),
])
def test_latest_prices_errors_return_none(handler):
    """Lỗi HTTP, định dạng, timeout, mất mạng, rỗng -> None (UI rơi về giá đóng cửa)."""
    assert intraday.latest_prices(["AAA"], _t(handler)) is None


def test_latest_index():
    """Nến phút cuối của VN30; lỗi -> None."""
    ok = [{"symbol": "VN30", "c": [1.0, 1788.5], "t": ["1795073340", "1795074300"]}]
    v, t = intraday.latest_index(transport=_t(lambda r: httpx.Response(200, json=ok)))
    assert v == 1788.5 and t == pd.Timestamp(1795074300, unit="s") + pd.Timedelta(hours=7)
    assert intraday.latest_index(transport=_t(lambda r: httpx.Response(503))) is None


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(intraday, "latest_prices", lambda *a, **k: None)
    monkeypatch.setattr(intraday, "latest_index", lambda *a, **k: None)


@pytest.mark.parametrize("mode", ["Cơ bản", "Chuyên gia"])
def test_page8_no_holdings_shows_guidance(conn, offline, mode):  # noqa: F811
    """Chưa lưu thiết lập -> hướng dẫn sang trang Thiết lập, không exception."""
    at = page("8_Theo_doi.py")
    at.session_state["ui_mode"] = mode
    at.run()
    assert not at.exception and any("Thiết lập" in i.value for i in at.info)


@pytest.mark.parametrize("mode", ["Cơ bản", "Chuyên gia"])
def test_page8_with_holdings_eod(conn, offline, mode):  # noqa: F811
    """Có danh mục, nguồn chỉ là giá cuối ngày: bảng hiện, ghi rõ giá cuối ngày, tự làm mới tắt, không exception."""
    at = page("8_Theo_doi.py")
    at.session_state["ui_mode"] = mode
    at.session_state["setup"] = D.default_setup().__class__(**{**D.default_setup().__dict__, "holdings": ((TICK[0], 1000.0), (TICK[2], 500.0))})
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox[0].value == "Tắt"
    assert any("giá cuối ngày" in c.value for c in at.caption)
    assert len(at.table) >= 1 and len(at.metric) == 3
    assert (len(at.table[0].value.columns) > 6) == (mode == "Chuyên gia")


def test_page8_live_prices_label(conn, monkeypatch):  # noqa: F811
    """Có giá trong phiên: nguồn VCI, thời điểm hiển thị, tự làm mới mặc định 60 giây."""
    now = pd.Timestamp("2026-11-19 10:30:00")
    monkeypatch.setattr(intraday, "latest_prices", lambda t, **k: pd.DataFrame(
        {"ticker": list(t), "price": 21000.0, "time": now, "source": intraday.SOURCE}))
    monkeypatch.setattr(intraday, "latest_index", lambda *a, **k: (1790.0, now))
    at = page("8_Theo_doi.py")
    at.session_state["setup"] = D.default_setup().__class__(**{**D.default_setup().__dict__, "holdings": ((TICK[0], 1000.0),)})
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox[0].value == "60 giây"
    assert any("10:30:00 19/11/2026" in c.value and "VCI" in c.value for c in at.caption)


def _holding_setup():
    return D.default_setup().__class__(**{**D.default_setup().__dict__, "holdings": ((TICK[0], 1000.0), (TICK[2], 500.0))})


def test_page8_nowcast_toggle_eod_keeps_page(conn, offline):  # noqa: F811
    """Bật dự báo trong phiên khi chỉ có giá cuối ngày → không lỗi, phần theo dõi vẫn đủ, nói rõ chỉ chạy trong giờ giao dịch
    (hoặc cảnh báo không bật được B4 mà không dừng trang)."""
    at = page("8_Theo_doi.py")
    at.session_state["setup"], at.session_state["mon_nowcast"] = _holding_setup(), True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.table) >= 1 and len(at.metric) >= 3
    assert (any("giờ giao dịch" in c.value for c in at.caption) or any("Chưa bật được" in w.value for w in at.warning))


def test_page8_nowcast_live_shows_latency(conn, monkeypatch):  # noqa: F811
    """Có giá trong phiên của ngày sau ngày cuối trong CSDL → bảng so sánh dự báo + thẻ thời gian dự báo (ms)."""
    now = pd.Timestamp(D.latest_date(conn)) + pd.offsets.BDay(1) + pd.Timedelta(hours=9, minutes=5)
    monkeypatch.setattr(intraday, "latest_prices", lambda t=None, **k: pd.DataFrame(
        {"ticker": list(t) if t is not None else TICK, "price": 21000.0, "time": now, "source": intraday.SOURCE}))
    monkeypatch.setattr(intraday, "latest_index", lambda *a, **k: (1790.0, now))
    from app.models import hypernet_lstm as hl

    class SmallB4(hl.HypernetLSTMViews):
        def __init__(self, **kw):
            super().__init__(**{"hidden": 8, "emb_dim": 3, "hyper_hidden": 8, "epochs": 3, "lookback": 20, "horizon": 5,
                                "val_frac": 0.4, **kw})
    monkeypatch.setattr(hl, "HypernetLSTMViews", SmallB4)
    at = page("8_Theo_doi.py")
    at.session_state["setup"], at.session_state["mon_nowcast"] = _holding_setup(), True
    at.session_state["ui_mode"] = "Chuyên gia"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not any("Chưa bật được" in w.value for w in at.warning), [w.value for w in at.warning]
    assert any(m.label == "Thời gian dự báo" and m.value.endswith("ms") for m in at.metric)
    assert any("ATO" in c.value for c in at.caption)
    assert (any("Cập nhật trong phiên" in str(df.value.columns.tolist()) for df in at.dataframe)
            or any("không có bảng so sánh" in c.value for c in at.caption))


def test_page8_with_recommendation_shows_drift(conn, offline):  # noqa: F811
    """Có khuyến nghị còn hiệu lực: bảng độ lệch hiện ra và có cảnh báo khi lệch > 5 điểm (mục tiêu 0 với mã đang giữ)."""
    from types import SimpleNamespace

    import numpy as np
    setup = D.default_setup().__class__(**{**D.default_setup().__dict__, "holdings": ((TICK[0], 1000.0),)})
    rec = {"res": SimpleNamespace(decision=SimpleNamespace(weights=np.array([0.0, 0.5, 0, 0, 0, 0]))), "weights": TICK,
           "hold": np.zeros(6), "as_of": D.latest_date(conn), "setup": setup}
    at = page("8_Theo_doi.py")
    at.session_state["ui_mode"] = "Chuyên gia"
    at.session_state["setup"], at.session_state["rec"] = setup, rec
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.dataframe) == 2 and any("lệch" in w.value for w in at.warning)
