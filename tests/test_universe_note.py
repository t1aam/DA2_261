"""Ghi chú rổ VN30 trong báo cáo tự sinh khớp `backtest.universe` thật của các run."""
from app.backtest.report import universe_note


def _rows(*unis):
    return [{"config": {"backtest": {"universe": u}} if u else {}} for u in unis]


def test_historical_only():
    assert universe_note(_rows("historical", "historical")).startswith("A63/A65")


def test_current_and_missing_key_mean_current():
    assert universe_note(_rows("current", None)).startswith("A32")


def test_mixed_warns():
    assert "khác nhau" in universe_note(_rows("current", "historical"))
