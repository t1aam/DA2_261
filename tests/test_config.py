import math

from app import config


def test_settings_mode_is_string_and_theta():
    s = config.load_settings()
    assert s["jev"]["mode"] == "OFF"
    assert math.isclose(s["candidates"]["BALANCED"]["theta"], 1 / 3)
    assert math.isclose(s["candidates"]["CONSERVATIVE"]["theta"], 1 / 6)
    assert s["candidates"]["MIN_VAR"]["theta"] == 0.0
    assert s["candidates"]["MAX_RET"]["theta"] == math.inf


def test_rules_14():
    rules = config.load_rules()["rules"]
    assert len(rules) == 14
    assert sum(r["kind"] == "hard" for r in rules) == 9
    assert sum(r["kind"] == "soft" for r in rules) == 5


def test_questions_v1():
    q = config.load_questions("v1")["questions"]
    assert len(q) == 5
    for v in q.values():
        if v["type"] == "noul":
            assert set(v["criteria"]) == {"true", "false"}


def test_load_env(tmp_path, monkeypatch):
    f = tmp_path / "e.env"
    f.write_text("# c\n\nP2_A=1\nP2_B=keep\nP2_C = \"x y\"\n")
    monkeypatch.delenv("P2_A", raising=False)
    monkeypatch.delenv("P2_C", raising=False)
    monkeypatch.setenv("P2_B", "orig")
    config.load_env(f)
    import os
    assert (os.environ["P2_A"], os.environ["P2_B"], os.environ["P2_C"]) == ("1", "orig", "x y")
    monkeypatch.delenv("P2_A")
    monkeypatch.delenv("P2_C")
    config.load_env(tmp_path / "missing.env")


def test_dss_universe_env_overrides_only_backtest_universe(monkeypatch):
    """DSS_UNIVERSE ghi đè đúng backtest.universe; giá trị lạ bị bỏ qua; không có biến → giá trị file."""
    from app.config import load_settings
    base = load_settings()
    monkeypatch.setenv("DSS_UNIVERSE", "historical")
    s = load_settings()
    assert s["backtest"]["universe"] == "historical"
    s["backtest"]["universe"] = base["backtest"]["universe"]
    assert s == base
    monkeypatch.setenv("DSS_UNIVERSE", "bogus")
    import pytest
    with pytest.raises(ValueError):
        load_settings()


def test_dss_b4_state_extra_env_overrides_only_state_extra(monkeypatch):
    """DSS_B4_STATE_EXTRA ghi đè đúng models.b4.state_extra (tách dấu phẩy, bỏ khoảng trắng); chuỗi rỗng = không có đặc trưng;
    không có biến → giá trị file (để tiến trình con prefit đọc cùng cấu hình với tiến trình chính)."""
    from app.config import load_settings
    monkeypatch.delenv("DSS_B4_STATE_EXTRA", raising=False)
    base = load_settings()
    monkeypatch.setenv("DSS_B4_STATE_EXTRA", "basis0, basis5_0,fut_live")
    s = load_settings()
    assert s["models"]["b4"]["state_extra"] == ["basis0", "basis5_0", "fut_live"]
    s["models"]["b4"]["state_extra"] = base["models"]["b4"]["state_extra"]
    assert s == base
    monkeypatch.setenv("DSS_B4_STATE_EXTRA", "")
    assert load_settings()["models"]["b4"]["state_extra"] == []
