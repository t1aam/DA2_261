"""ω = MSE ngoài mẫu (gồm bias²); skill_raw = S_i thô trước bộ lọc; ViewSet cũ không có skill_raw."""
import datetime as dt

import numpy as np

from app.dss.types import ViewSet
from app.models import views as v
from app.models.views import MIN_VAL, Prepared


def _P(b, var, n=200, H=5, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 0.05, n)
    err = rng.normal(b, np.sqrt(var), n)
    z = np.zeros(n, bool)
    va = np.ones(n, bool)
    P = Prepared(["A"], n, None, np.full(1, 1.0 / np.sqrt(H)), np.arange(n), np.zeros(n, int), None, y, z, z, va,
                 np.array([0.0]))
    return P, y + err, y, err


def test_omega_includes_bias():
    b, var, H = 0.02, 4e-4, 5
    P, mu, _y, err = _P(b, var)
    omega, _, _ = v.oos_stats(P, mu, H, "positive")
    assert omega[0] == np.mean(err ** 2)
    assert omega[0] == np.var(err) + np.mean(err) ** 2 or abs(omega[0] - (np.var(err) + np.mean(err) ** 2)) < 1e-15
    assert omega[0] > np.var(err) + 0.5 * b ** 2


def test_skill_raw_before_filter_and_nan_when_missing():
    H = 5
    P, _, y, _ = _P(0.0, 1e-4)
    mu = y + np.random.default_rng(1).normal(0, 0.05, len(y)) * 1.0
    mu = mu + 0.0
    _, raw_pos, rr_pos = v.oos_stats(P, mu, H, "positive")
    _, _sk, rr_sig = v.oos_stats(P, mu, H, "significant", 0.10)
    np.testing.assert_array_equal(rr_pos, rr_sig)
    np.testing.assert_array_equal(rr_pos, raw_pos)
    P2, mu2, _, _ = _P(0.0, 1e-4)
    P2.va[:] = False
    P2.va[:MIN_VAL - 1] = True
    _, sk, rr = v.oos_stats(P2, mu2, H, "positive")
    assert np.isnan(rr).all() and (sk == 0).all()


def test_significant_filter_zeroes_skill_but_not_raw():
    P, _, y, _ = _P(0.0, 1e-4, seed=35)
    mu = 0.1 * y + np.random.default_rng(35 + 99).normal(0, 0.03, len(y))
    _, sk, raw = v.oos_stats(P, mu, 5, "significant", 0.10)
    assert sk[0] == 0.0 and raw[0] > 0


def test_old_viewset_without_skill_raw():
    vs = ViewSet("B3", dt.date(2024, 1, 2), ["A"], np.zeros(1), np.ones(1), np.zeros(1), np.zeros(1, bool))
    assert getattr(vs, "skill_raw", None) is None


def _db(tmp_path):
    from app.db import engine
    return engine.get_conn(tmp_path / "t.duckdb")


def _row(run, t, sr):
    return {"run_id": run, "rebalance_date": dt.date(2024, 1, 2), "ticker": t, "q": 0.01, "omega": 1e-3, "skill": 0.1,
            "kept": True, "model": "B3", "skill_raw": sr}


def test_migrate_003_on_db_with_001_002_only(tmp_path, monkeypatch):
    import shutil

    from app.db import engine, migrate
    old = tmp_path / "m"
    old.mkdir()
    for f in sorted(migrate.MIGRATIONS.glob("00[12]_*.sql")):
        shutil.copy(f, old / f.name)
    c = _db(tmp_path)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(migrate, "MIGRATIONS", old)
            assert len(migrate.migrate(c)) == 2
        c.execute("INSERT INTO model.views (run_id, rebalance_date, ticker, model) VALUES ('r', DATE '2024-01-02', 'A', 'B3')")
        assert migrate.migrate(c) == ["003_views_skill_raw.sql", "004_views_q_raw_members.sql", "005_news.sql"]
        assert c.execute("SELECT skill_raw FROM model.views").fetchone()[0] is None
    finally:
        engine.close()


def test_skill_raw_roundtrip_and_null_is_none(tmp_path):
    import pandas as pd

    from app.backtest import experiments as E
    from app.db import engine, migrate, repository
    c = _db(tmp_path)
    try:
        migrate.migrate(c)
        for run, sr in (("new", [0.2, None]), ("old", [None, None])):
            df = pd.DataFrame([_row(run, "A", sr[0]), _row(run, "B", sr[1])]).astype(object)
            repository.upsert("model.views", df.where(df.notna(), None), ["run_id", "rebalance_date", "ticker", "model"], c)
        rets = pd.DataFrame(np.zeros((3, 2)), columns=["A", "B"], index=pd.date_range("2024-01-01", periods=3))
        for run, expect_none in (("new", False), ("old", True)):
            cls = E.replay_class("B3", E.load_views(c, run, "B3"), tau=0.025)
            vs = cls().predict(rets, pd.Timestamp("2024-01-02"))
            assert (vs.skill_raw is None) == expect_none
            if not expect_none:
                assert vs.skill_raw[0] == 0.2 and np.isnan(vs.skill_raw[1])
    finally:
        engine.close()
