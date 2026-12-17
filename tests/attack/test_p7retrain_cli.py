"""CLI `python -m app.data.jobs` với cờ mới (--model, --force, --check-retrain)."""
import pytest

from app.data import jobs
from app.db import engine


class _Client:
    def close(self):
        pass


@pytest.fixture
def spy(monkeypatch, tmp_path):
    calls = {"run": 0, "retrain": 0}

    def fake_run(*a, **k):
        calls["run"] += 1
        return {}

    def fake_retrain(*a, **k):
        calls["retrain"] += 1
        return {}

    monkeypatch.setattr(jobs, "VciClient", _Client)
    monkeypatch.setattr(jobs, "run", fake_run)
    monkeypatch.setattr(jobs, "retrain_models", fake_retrain)
    monkeypatch.setattr(jobs, "export_raw", lambda conn: {})
    yield calls, str(tmp_path / "cli.duckdb")
    engine.close()


def test_run_daily_default_does_not_retrain(spy):
    """Kịch bản (hồi quy, kỳ vọng xanh): `run_daily` không cờ chỉ tải dữ liệu, không huấn luyện."""
    calls, db = spy
    jobs.main(["run_daily", "--db", db])
    assert calls == {"run": 1, "retrain": 0}


@pytest.mark.parametrize("argv", [["full", "--check-retrain"], ["export_raw", "--check-retrain"],
                                  ["run_daily", "--force"], ["run_daily", "--model", "B4"],
                                  ["export_raw", "--model", "B3"]])
def test_retrain_flags_silently_ignored_with_other_cmd(spy, argv):
    """Kịch bản: cờ retrain đi với lệnh không dùng nó (vd. `full --check-retrain`, `run_daily --model B4`,
    `run_daily --force`). `main` chấp nhận rồi lặng lẽ bỏ qua: người vận hành tưởng đã kiểm tra/huấn luyện lại (hoặc
    chỉ B4) nhưng không có gì xảy ra, không cảnh báo.
    Đúng: tổ hợp cờ không hợp lệ → argparse báo lỗi (SystemExit ≠ 0) trước khi tải dữ liệu."""
    calls, db = spy
    with pytest.raises(SystemExit) as e:
        jobs.main(argv + ["--db", db])
    assert e.value.code != 0
    assert calls["run"] == 0
