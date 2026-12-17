"""Dải không giao dịch `portfolio.no_trade_band` : band 0 = tắt; lệnh nhỏ bị bỏ; mã phải bán vẫn bán; vi phạm luật cứng → đầy đủ."""
import copy

import numpy as np
from test_backtest import bt_settings, fake_model_factory, seed_db
from test_rules import CFG, ctx_

from app.backtest.backtest import run_backtest
from app.config import load_rules, load_settings
from app.db import engine, migrate
from app.dss.orders import make_orders
from app.dss.rules.engine import make_cfg

CUR = np.array([0.2, 0.2, 0.15, 0.16, 0.10])


def cfg_band(band):
    s = copy.deepcopy(load_settings())
    s["portfolio"]["no_trade_band"] = band
    return make_cfg(s, load_rules())


def tick(orders):
    return {(o.ticker, o.side) for o in orders}


def test_default_key_is_zero_and_band0_identical():
    """Khoá mặc định = 0 và band 0 cho lệnh y hệt khi không có khoá."""
    assert load_settings()["portfolio"]["no_trade_band"] == 0.0
    w = np.array([0.25, 0.2, 0.1, 0.2, 0.1])
    s = copy.deepcopy(load_settings())
    del s["portfolio"]["no_trade_band"]
    assert make_orders(w, ctx_(), cfg_band(0.0)) == make_orders(w, ctx_(), make_cfg(s, load_rules())) == make_orders(w, ctx_(), CFG)


def test_large_band_fewer_orders_inside_band_untouched():
    """Mã trong dải (T4 +4đ%) không có lệnh; mã ngoài dải vẫn có."""
    w = np.array([0.25, 0.2, 0.1, 0.2, 0.1])
    full, _ = make_orders(w, ctx_(), cfg_band(0.0))
    band, _ = make_orders(w, ctx_(), cfg_band(0.045))
    assert tick(full) == {("T1", "BUY"), ("T3", "SELL"), ("T4", "BUY")}
    assert tick(band) == {("T1", "BUY"), ("T3", "SELL")}


def test_total_deviation_within_band_no_orders():
    """½Σ|Δw| ≤ band → không giao dịch cả mốc."""
    w = CUR + np.array([0.02, -0.02, 0, 0, 0])
    assert make_orders(w, ctx_(), cfg_band(0.0))[0]
    assert make_orders(w, ctx_(), cfg_band(0.025))[0] == []


def test_forced_sell_ignores_band():
    """Mã ngoài VN30 đang giữ luôn bị bán dù band lớn; mã khác trong dải không đổi."""
    w = np.array([0.2, 0.0, 0.15, 0.16, 0.10])
    orders, _ = make_orders(w, ctx_(non_members={"T2"}), cfg_band(0.5))
    assert tick(orders) == {("T2", "SELL")}


def test_hard_rule_violation_falls_back_to_full():
    """T1 đang 31% > w_max 30%: bỏ lệnh bán nhỏ sẽ giữ vi phạm → giao dịch đầy đủ, ghi sự kiện BAND."""
    ctx = ctx_(shares=np.array([3100.0, 1000.0, 500.0, 400.0, 200.0]), cash=8e6)
    w = np.array([0.28, 0.2, 0.15, 0.16, 0.10])
    orders, ev = make_orders(w, ctx, cfg_band(0.05))
    assert tick(orders) == {("T1", "SELL")} and any(e.rule_id == "BAND" for e in ev)
    assert orders == make_orders(w, ctx, cfg_band(0.0))[0]


def test_backtest_band0_same_nav_as_without_key(tmp_path):
    """DuckDB tạm: NAV backtest với band 0 trùng NAV khi không có khoá; band lớn giảm turnover."""
    navs = {}
    for name, band in (("none", None), ("zero", 0.0), ("big", 0.05)):
        c = engine.get_conn(tmp_path / f"{name}.duckdb")
        migrate.migrate(c)
        seed_db(c)
        s = bt_settings()
        s["portfolio"].pop("no_trade_band", None)
        if band is not None:
            s["portfolio"]["no_trade_band"] = band
        r = run_backtest({"B3": fake_model_factory([])}, strategies=["B3", "R"], settings=s, run_id=name, conn=c)
        navs[name] = r
        engine.close()
    assert navs["none"].nav.equals(navs["zero"].nav)
    assert navs["big"].turnover["B3"].sum() <= navs["none"].turnover["B3"].sum()
