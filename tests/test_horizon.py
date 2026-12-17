"""Override H cho run_horizon (số mốc, config không bị sửa, dạng run_id). Dữ liệu tổng hợp, mô hình giả."""
import copy
import json
from pathlib import Path

import pandas as pd

from app.config import load_settings
from scripts import run_horizon as RH
from tests.test_backtest import DAYS, I0, N_DAYS, bt_settings, conn, fake_model_factory, seed_db  # noqa: F401


def test_horizon_override(conn, tmp_path, monkeypatch):  # noqa: F811
    seed_db(conn)
    fake = fake_model_factory([])
    monkeypatch.setattr(RH, "GROUPS", {"b3": ({"B3": fake}, ["B3", "R"]), "b4": ({"B4": fake}, ["B4", "R_B4"])})
    yml = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"
    before = yml.read_bytes()
    base = bt_settings(H=20)
    base_copy = copy.deepcopy(base)
    runs = RH.run_horizons([5, 10], "T", tmp_path / "b.duckdb", base=base, log=lambda *_: None)
    assert yml.read_bytes() == before and base == base_copy and load_settings()["portfolio"]["rebalance_every_h"] == 20
    for h in (5, 10):
        assert runs[h] == {"b3": f"horizon_H{h}_T_b3", "b4": f"horizon_H{h}_T_b4"}
        cfg = json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = ?", [runs[h]["b3"]]).fetchone()[0])
        assert len(cfg["rebalance_dates"]) == len(range(I0, N_DAYS, h))
        assert cfg["portfolio"]["rebalance_every_h"] == h
        assert cfg["backtest"]["retrain_every"] == round(2 * 20 / h)
    tab, navs = RH.collect(conn, runs)
    assert set(tab.strategy) == {"B3", "R", "B4", "R_B4"} and set(tab.H) == {5, 10}
    assert (tab[tab.H == 5].n_rebalances == len(range(I0, N_DAYS, 5))).all()
    assert isinstance(navs[(5, "B4")], pd.Series)
