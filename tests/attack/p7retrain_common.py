"""Dụng cụ dùng chung cho test tấn công: DuckDB tạm, dữ liệu giả có động lượng, mô hình giả nhanh.

Không mở data/dss_vn30.duckdb, không fit mô hình thật.
"""
import numpy as np
import pandas as pd

from app.config import load_settings
from app.db import engine, migrate, repository
from app.dss.types import ViewSet
from app.models import retrain as rt

N_DAYS = 160
DAYS = pd.bdate_range("2023-01-02", periods=N_DAYS)
TICK = [f"T{i}" for i in range(8)]
CALLS = []


class Fake:
    """Động lượng (sign=+1) / phản động lượng (sign=-1); ghi lại ngày cắt khi fit và mọi lần predict."""
    sign = 1

    def fit(self, returns, as_of, market=None):
        self.cutoff = pd.Timestamp(as_of)
        return self

    def predict(self, returns, as_of, market=None):
        CALLS.append((self.cutoff, pd.Timestamp(as_of)))
        n = returns.shape[1]
        q = self.sign * returns.tail(40).mean().to_numpy()
        return ViewSet("B3", pd.Timestamp(as_of).date(), list(returns.columns), q, np.ones(n), np.full(n, 0.1),
                       np.ones(n, bool))


class Good(Fake):
    sign = 1


class Bad(Fake):
    sign = -1


class Broken(Fake):
    """Mô hình hỏng: mọi dự báo NaN (không chấm được)."""

    def predict(self, returns, as_of, market=None):
        v = super().predict(returns, as_of, market)
        v.q = np.full(len(v.tickers), np.nan)
        return v


class Evil:
    """Pickle độc: khi unpickle sẽ tạo file `marker` (chứng minh thực thi mã tuỳ ý)."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (open, (self.marker, "w"))


def seed(conn, n=N_DAYS):
    rng = np.random.default_rng(0)
    mu = np.linspace(-0.004, 0.004, len(TICK))
    r = rng.normal(mu, 0.004, (N_DAYS, len(TICK)))
    px = 20000 * np.exp(np.cumsum(r, axis=0))
    d = DAYS.date
    repository.upsert("market.prices_daily", pd.DataFrame(
        [{"ticker": t, "date": d[i], "close": px[i, j], "adj_close": px[i, j], "volume": 1000}
         for i in range(n) for j, t in enumerate(TICK)]), ["ticker", "date"], conn)
    repository.upsert("market.index_daily", pd.DataFrame(
        [{"index_code": c, "date": d[i], "close": 1000.0 + i} for i in range(n) for c in ("VN30", "VNINDEX")]),
        ["index_code", "date"], conn)


def make_cfg(tmp_path):
    s = load_settings()
    s["retrain"]["models_dir"] = str(tmp_path / "models")
    return s


def make_conn(tmp_path, n=N_DAYS):
    c = engine.get_conn(tmp_path / "attack.duckdb")
    migrate.migrate(c)
    seed(c, n)
    return c


def run(conn, cfg, factory, day):
    return rt.retrain(conn, "B3", DAYS[day], settings=cfg, factory=factory)


def champion_row(conn):
    return conn.execute("SELECT model_id, artifact_path FROM model.retrain_registry "
                        "WHERE model_name = 'B3' AND status = 'champion'").fetchone()
