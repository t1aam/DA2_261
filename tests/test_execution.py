"""Ràng buộc khớp lệnh thực tế — trần/sàn, trần ADV, trượt giá; tắt = trùng từng bit với khớp đủ ở giá đóng cửa t+1; bật thì run khác và có thống kê."""
import json

import numpy as np
import pandas as pd

from app.backtest import execution as XC
from app.backtest.backtest import _execute, _State, run_backtest
from app.dss.orders import Order
from tests.test_backtest import bt_settings, conn, seed_db  # noqa: F401
from tests.test_prefit import DetModel

CFG = {**XC.DEFAULTS, "enabled": True, "window": 5}


def _model():
    px = np.array([[10.0, 20.0]] * 6 + [[10.7, 18.6]])
    vol = np.full((7, 2), 10_000.0)
    return XC.ExecModel.build(px, vol, CFG)


def test_limit_blocks_buy_at_ceiling_and_sell_at_floor():
    m = _model()
    col = {"A": 0, "B": 1}
    orders = [Order("A", "BUY", 100, 1.0), Order("B", "SELL", 100, 1.0), Order("A", "SELL", 100, 1.0), Order("B", "BUY", 100, 1.0)]
    out = m.constrain(orders, 6, col, 100)
    assert [(o.ticker, o.side) for o in out] == [("A", "SELL"), ("B", "BUY")]
    assert m.stats["blocked_ceiling"] == 1 and m.stats["blocked_floor"] == 1


def test_adv_cap_rounds_to_lot_and_drops_zero():
    m = _model()
    out = m.constrain([Order("A", "BUY", 5_000, 1.0)], 5, {"A": 0}, 100)
    assert out[0].shares == 1_000 and m.stats["capped_adv"] == 1
    m2 = XC.ExecModel.build(np.full((7, 1), 10.0), np.full((7, 1), 500.0), CFG)
    assert m2.constrain([Order("A", "BUY", 100, 1.0)], 6, {"A": 0}, 100) == []


def test_adv_and_sigma_use_only_past_sessions():
    px = np.linspace(10, 11, 30)[:, None]
    vol = np.arange(30, dtype=float)[:, None] * 100
    m = XC.ExecModel.build(px, vol, CFG)
    assert np.isclose(m.adv[10, 0], vol[5:10, 0].mean())
    vol2 = vol.copy()
    vol2[10:] = 1e9
    assert XC.ExecModel.build(px, vol2, CFG).adv[10, 0] == m.adv[10, 0]


def test_slip_formula_by_hand():
    rng = np.random.default_rng(0)
    px = 10 * np.cumprod(1 + rng.normal(0, 0.02, (30, 1)), axis=0)
    m = XC.ExecModel.build(px, np.full((30, 1), 10_000.0), CFG)
    r = pd.Series(px[:, 0]).pct_change()
    assert np.isclose(m.sigma[12, 0], r.iloc[7:12].std())
    assert np.isclose(m.slip(0, 2_500, 12), 5e-4 + r.iloc[7:12].std() * np.sqrt(2_500 / 10_000))
    assert m.slip(0, 2_500, 3) == 5e-4


def test_execute_with_slip_prices_and_cost():
    st = _State(1, 1_000_000.0)
    fills = []
    cost = _execute(st, [Order("A", "BUY", 100, 0.0)], 0, {"A": 0}, np.array([1000.0]), 0.001, 0.001, 100, "X", pd.Timestamp("2024-01-02"),
                    fills, slip=lambda c, n, i: 0.01)
    assert fills[0]["price"] == 1010.0 and st.sh[0] == 100
    assert np.isclose(cost, 100 * 10.0 + 100 * 1010.0 * 0.001)
    assert np.isclose(st.cash, 1_000_000 - 100 * 1010.0 * 1.001)


def test_disabled_identical_and_enabled_differs_with_stats(conn):  # noqa: F811
    seed_db(conn)
    s0 = bt_settings()
    run_backtest({"B3": DetModel}, settings=s0, run_id="ex_off_default", conn=conn)
    s1 = bt_settings()
    s1["backtest"]["execution"] = {"enabled": False}
    run_backtest({"B3": DetModel}, settings=s1, run_id="ex_off", conn=conn)
    s2 = bt_settings()
    s2["backtest"]["execution"] = {"enabled": True, "base_bps": 20.0}
    run_backtest({"B3": DetModel}, settings=s2, run_id="ex_on", conn=conn)
    q = "SELECT nav FROM dss.backtest_results WHERE run_id = ? ORDER BY strategy, date"
    a, b, c = (conn.execute(q, [r]).df()["nav"].to_numpy() for r in ("ex_off_default", "ex_off", "ex_on"))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    cfg = json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = 'ex_on'").fetchone()[0])
    assert cfg["execution"]["enabled"] is True and {"blocked_ceiling", "blocked_floor", "capped_adv"} <= set(cfg["execution"])
    assert "execution" not in json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = 'ex_off'").fetchone()[0])
