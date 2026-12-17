"""Tái cân bằng theo ngưỡng lệch `portfolio.drift_rebalance` : δ = 0 trùng kết quả khi tắt; δ > 0 sinh lệnh giữa hai mốc, khớp phiên sau; T+2; HOLD; không nhìn trước."""
import dataclasses

import numpy as np
from test_backtest import DAYS, I0, N_DAYS, bt_settings, fake_model_factory, seed_db
from test_rules import ctx_

from app.backtest import backtest as BT
from app.db import engine, migrate
from app.dss.orders import max_drift

MOC = {DAYS[i] for i in range(I0, N_DAYS, 20)}


def run(tmp_path, name, delta=None, strategies=("B1", "B3", "R"), **seed):
    c = engine.get_conn(tmp_path / f"{name}.duckdb")
    migrate.migrate(c)
    seed_db(c, **seed)
    s = bt_settings()
    s["portfolio"].pop("drift_rebalance", None)
    if delta is not None:
        s["portfolio"]["drift_rebalance"] = delta
    try:
        return BT.run_backtest({"B3": fake_model_factory([])}, strategies=list(strategies), settings=s, run_id=name, conn=c)
    finally:
        engine.close()


def test_max_drift_unit():
    """ctx_() có tỷ trọng hiện tại [.2,.2,.15,.16,.10]: lệch lớn nhất = |0.30 − 0.15|."""
    assert abs(max_drift(np.array([0.2, 0.2, 0.30, 0.16, 0.10]), ctx_()) - 0.15) < 1e-9
    assert max_drift(np.array([0.2, 0.2, 0.15, 0.16, 0.10]), ctx_()) < 1e-12


def test_delta0_bit_identical(tmp_path):
    """δ = 0 trùng từng bit với run không có khoá (NAV, turnover, chi phí, fills)."""
    a, b = run(tmp_path, "none"), run(tmp_path, "zero", 0.0)
    assert a.nav.equals(b.nav) and a.turnover.equals(b.turnover) and a.cost.equals(b.cost) and a.fills == b.fills
    assert "n_drift_rebalances" not in b.metrics["B1"]["operations"]


def test_small_delta_trades_between_moc_next_day(tmp_path):
    """δ nhỏ: có fills ngoài (mốc + 1); mỗi ngày khớp lệch đứng ngay sau một phiên không phải mốc; đếm kích hoạt khớp số ngày lệch."""
    a, b = run(tmp_path, "none"), run(tmp_path, "d01", 0.01)
    idx = list(DAYS)
    ok = {DAYS[DAYS.get_loc(m) + 1] for m in MOC if DAYS.get_loc(m) + 1 < N_DAYS}
    for s in ("B1", "B3"):
        extra = {f["date"] for f in b.fills if f["strategy"] == s} - ok
        assert extra, s
        assert all(idx[idx.index(d) - 1] not in MOC for d in extra)
        n = b.metrics[s]["operations"]["n_drift_rebalances"]
        assert n >= len(extra) and n > 0
    assert b.turnover["B1"].sum() > a.turnover["B1"].sum()
    assert (b.turnover["B1"][b.turnover["B1"] > 0].index.isin(b.cost.index)).all()


def test_t_plus_2_never_sells_unsettled(tmp_path):
    """Mỗi lệnh bán chỉ bán cổ phiếu đã mua cách ≥ 2 phiên (R09), kể cả lệnh lệch."""
    b = run(tmp_path, "t2", 0.01)
    pos = {d: i for i, d in enumerate(DAYS)}
    for s in ("B1", "B3"):
        hist = {}
        for f in sorted((f for f in b.fills if f["strategy"] == s), key=lambda f: pos[f["date"]]):
            t = f["ticker"]
            if f["side"] == "BUY":
                hist.setdefault(t, []).append([pos[f["date"]], f["shares"]])
            else:
                settled = sum(q for d, q in hist.get(t, []) if pos[f["date"]] - d >= 2)
                sold = f["shares"]
                assert sold <= settled, (s, t, f["date"])
                left = sold
                for h in hist[t]:
                    take = min(h[1], left)
                    h[1] -= take
                    left -= take


def test_hold_does_not_trigger(tmp_path, monkeypatch):
    """R có quyết định HOLD ở mọi mốc → không kích hoạt lệch (B3 vẫn kích hoạt)."""
    real = BT.decide_session

    def hold(*a, **k):
        res = real(*a, **k)
        return dataclasses.replace(res, decision=dataclasses.replace(res.decision, portfolio="HOLD"), orders=[])
    monkeypatch.setattr(BT, "decide_session", hold)
    b = run(tmp_path, "hold", 0.01)
    assert b.metrics["R"]["operations"]["n_drift_rebalances"] == 0
    assert b.metrics["B3"]["operations"]["n_drift_rebalances"] > 0


def test_no_lookahead_with_drift(tmp_path):
    """Đầu độc giá từ phiên 100: NAV và fills trước phiên 100 không đổi khi δ > 0."""
    a = run(tmp_path, "clean", 0.01)
    b = run(tmp_path, "tamp", 0.01, tamper_from=100)
    cut = DAYS[100]
    assert a.nav[a.nav.index < cut].equals(b.nav[b.nav.index < cut])
    assert [f for f in a.fills if f["date"] < cut] == [f for f in b.fills if f["date"] < cut]
