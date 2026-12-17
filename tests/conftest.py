"""Cấu hình pytest chung.

Phần lớn test client/backtest Jev giả lập máy chủ
theo định dạng Decisions (đọc `state`/`questions` trong thân request, trả `answers`), nên mặc định test chạy với `DSS_JEV_API=decisions`.
Test của API chat (`tests/test_jev_chat.py`) tự đặt lại biến này.
"""
import pytest


@pytest.fixture(autouse=True)
def _jev_wire_format(monkeypatch):
    monkeypatch.setenv("DSS_JEV_API", "decisions")


@pytest.fixture(autouse=True)
def _no_real_key(monkeypatch):
    """Khoá rỗng mặc định: `load_env()` (trang Trợ lý, script) dùng setdefault nên không nạp khoá thật từ .env vào test → không test nào
    gọi mạng tốn tiền. Test cần khoá tự đặt khoá giả."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.delenv("ASSISTANT_BUDGET_USD", raising=False)


@pytest.fixture(autouse=True)
def _p17_forecast_config(request, monkeypatch):
    """`config/settings.yaml` bật 5 thay đổi tầng dự báo (train_universe=members, ensemble 5 seed, target=excess, label_shift=1).
    Phần lớn test kiểm hành vi khi tắt các thay đổi này (một seed, nhãn thô, không dịch) nên mặc định đọc cấu hình đã tắt chúng;
    file `test_p18_*.py` đọc cấu hình thật."""
    if request.node.path.name.startswith("test_p18"):
        return
    from app import config
    real = config._yaml

    def pinned(path):
        s = real(path)
        if getattr(path, "name", "") == "settings.yaml":
            s.setdefault("views", {}).update(target="raw", label_shift=0)
            s.setdefault("models", {})["ensemble_seeds"] = []
            s.setdefault("backtest", {})["train_universe"] = "members_or_held"
        return s
    monkeypatch.setattr(config, "_yaml", pinned)
