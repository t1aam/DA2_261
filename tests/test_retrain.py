"""Huấn luyện lại có kiểm soát: kích hoạt lịch/trôi dạt, không rò dữ liệu > as_of, thăng cấp, rollback, migrate lặp lại."""

import numpy as np
import pandas as pd
import pytest

from app.config import load_settings
from app.data import jobs
from app.db import engine, migrate, repository
from app.dss.types import ViewSet
from app.models import retrain as rt

N_DAYS = 160
DAYS = pd.bdate_range("2023-01-02", periods=N_DAYS)
TICK = [f"T{i}" for i in range(8)]
SEEN = []


class Fake:
    """Động lượng (sign=+1) hoặc phản động lượng (sign=-1); ghi ngày lớn nhất đã thấy."""
    sign = 1

    def fit(self, returns, as_of, market=None):
        assert returns.index.max() <= pd.Timestamp(as_of) and market.index.max() <= pd.Timestamp(as_of)
        SEEN.append(returns.index.max())
        return self

    def predict(self, returns, as_of, market=None):
        assert returns.index.max() <= pd.Timestamp(as_of)
        n = returns.shape[1]
        q = self.sign * returns.tail(40).mean().to_numpy()
        return ViewSet("B3", as_of.date(), list(returns.columns), q, np.ones(n), np.full(n, 0.1), np.ones(n, bool))


class Good(Fake):
    sign = 1


class Bad(Fake):
    sign = -1


def seed(conn, n=N_DAYS, poison_from=None):
    rng = np.random.default_rng(0)
    mu = np.linspace(-0.004, 0.004, len(TICK))
    r = rng.normal(mu, 0.004, (N_DAYS, len(TICK)))
    if poison_from is not None:
        r[poison_from:] = rng.normal(0, 0.5, (N_DAYS - poison_from, len(TICK)))
    px = 20000 * np.exp(np.cumsum(r, axis=0))
    d = DAYS.date
    repository.upsert("market.prices_daily", pd.DataFrame(
        [{"ticker": t, "date": d[i], "close": px[i, j], "adj_close": px[i, j], "volume": 1000}
         for i in range(n) for j, t in enumerate(TICK)]), ["ticker", "date"], conn)
    repository.upsert("market.index_daily", pd.DataFrame(
        [{"index_code": c, "date": d[i], "close": 1000.0 + i} for i in range(n) for c in ("VN30", "VNINDEX")]),
        ["index_code", "date"], conn)


@pytest.fixture
def cfg(tmp_path):
    s = load_settings()
    s["retrain"]["models_dir"] = str(tmp_path / "models")
    return s


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "r.duckdb")
    migrate.migrate(c)
    seed(c)
    yield c
    engine.close()


def run(conn, cfg, factory, day, **kw):
    return rt.retrain(conn, "B3", DAYS[day], settings=cfg, factory=factory, **kw)


def test_first_retrain_creates_champion_and_migrate_twice(conn, cfg):
    assert migrate.migrate(conn) == []
    assert rt.should_retrain(conn, "B3", DAYS[100], cfg) == (True, "chưa có champion")
    r = run(conn, cfg, Good, 100)
    assert r["promoted"]
    df = rt.list_registry(conn, "B3")
    assert len(df) == 1 and df.status[0] == "champion" and df.data_cutoff[0] == DAYS[100]
    assert df.seed[0] == 42 and df.config_hash[0]
    rt.ensure_schema(conn)
    rt.ensure_schema(conn)


def test_schedule_trigger(conn, cfg):
    run(conn, cfg, Good, 100)
    assert rt.should_retrain(conn, "B3", DAYS[105], cfg) == (False, "không cần")
    ok, why = rt.should_retrain(conn, "B3", DAYS[120], cfg)
    assert ok and why.startswith("theo lịch")


def test_drift_trigger_hit_rate(conn, cfg):
    run(conn, cfg, Bad, 100)
    ok, why = rt.should_retrain(conn, "B3", DAYS[105], cfg)
    assert ok and why.startswith("trôi dạt")
    cfg["retrain"]["drift_min_ic"], cfg["retrain"]["drift_min_hit"] = -2.0, 0.0
    assert rt.should_retrain(conn, "B3", DAYS[105], cfg)[0] is False


def test_drift_trigger_vol(conn, cfg):
    run(conn, cfg, Good, 100)
    cfg["retrain"]["drift_min_ic"], cfg["retrain"]["drift_min_hit"] = -2.0, 0.0
    cfg["retrain"]["vol_band"] = 1.0001
    ok, why = rt.should_retrain(conn, "B3", DAYS[105], cfg)
    assert ok and "biến động" in why


def test_promote_better_not_worse(conn, cfg):
    run(conn, cfg, Good, 100)
    r = run(conn, cfg, Bad, 130)
    assert not r["promoted"]
    df = rt.list_registry(conn, "B3")
    assert df.status.tolist().count("champion") == 1 and "challenger" in df.status.tolist()
    champ_before = df[df.status == "champion"].model_id.iloc[0]
    conn.execute("DELETE FROM model.retrain_registry")
    run(conn, cfg, Bad, 100)
    r = run(conn, cfg, Good, 130)
    assert r["promoted"]
    df = rt.list_registry(conn, "B3")
    assert df.status.tolist().count("champion") == 1 and "retired" in df.status.tolist()
    assert df[df.status == "champion"].data_cutoff.iloc[0] == DAYS[130]
    assert champ_before not in df[df.status == "champion"].model_id.tolist()


def test_rollback(conn, cfg):
    run(conn, cfg, Bad, 100)
    first = rt.list_registry(conn).model_id[0]
    run(conn, cfg, Good, 130)
    assert rt.rollback(conn, "B3") == first
    df = rt.list_registry(conn, "B3").set_index("model_id")
    assert df.loc[first, "status"] == "champion" and (df.status == "champion").sum() == 1
    with pytest.raises(ValueError):
        rt.rollback(conn, "B3")


def test_evaluate_ignores_filtered_views(conn):
    """Hồi quy: mã bị lọc S_i có q = 0 từng bị tính là 'đoán sai' → hit rate ≈ tỷ lệ giữ view, trôi dạt luôn bật.
    Mô hình biết trước dấu nhưng chỉ giữ 4/8 view: hit phải = 1 trên view được giữ; kept_rate vẫn tính trên mọi mã."""
    ret, mkt = rt._data(conn, DAYS[150])

    class Oracle:
        every = 2

        def predict(self, returns, as_of, market=None):
            s = returns.index.get_loc(as_of)
            y = ret.iloc[s + 1:s + 21].sum().to_numpy()
            kept = np.arange(len(y)) % self.every == 0
            return ViewSet("B3", as_of.date(), list(returns.columns), np.where(kept, y, 0.0), np.ones(len(y)),
                           np.full(len(y), 0.1), kept)

    m = rt._evaluate(Oracle(), ret, mkt, 20, 150, [110, 115, 120, 125])
    assert m["n"] == 4 and m["hit_rate"] == 1.0 and m["kept_rate"] == 0.5 and m["ic"] > 0.9

    class Sparse(Oracle):
        every = 4

    m = rt._evaluate(Sparse(), ret, mkt, 20, 150, [110, 115, 120, 125])
    assert m["n"] == 4 and m["hit_rate"] == 1.0 and np.isfinite(m["ic"]) and m["kept_rate"] == 0.25


@pytest.mark.parametrize("old", [r"E:\Portfolio\runs\models", "/Volumes/XS2000/Portfolio/runs/models"])
def test_load_after_project_moved(conn, cfg, old):
    """Hồi quy: registry giữ đường dẫn tuyệt đối của ổ cũ → should_retrain từng báo 'ngoài models_dir'.
    Đúng: tìm cùng tên trong models_dir (băm vẫn khớp); tên không có trong models_dir → không mở."""
    run(conn, cfg, Good, 100)
    reg = rt.list_registry(conn, "B3")
    mid, sha = reg.model_id[0], reg.artifact_sha256[0]
    sep = "\\" if "\\" in old else "/"
    conn.execute("UPDATE model.retrain_registry SET artifact_path = ? WHERE model_id = ?", [f"{old}{sep}{mid}.pkl", mid])
    assert rt.should_retrain(conn, "B3", DAYS[105], cfg) == (False, "không cần")
    assert isinstance(rt._load({"artifact_path": f"{old}{sep}{mid}.pkl", "artifact_sha256": sha}, cfg), Good)
    with pytest.raises(FileNotFoundError):
        rt._load({"artifact_path": f"{old}{sep}khac.pkl", "artifact_sha256": sha}, cfg)


def test_no_leak_beyond_as_of(tmp_path, cfg):
    """Đầu độc dữ liệu từ ngày 111: retrain tại as_of = ngày 110 cho kết quả y hệt, và fit không thấy ngày > as_of."""
    out = []
    for poison in (None, 111):
        c = engine.get_conn(tmp_path / f"p{poison}.duckdb")
        migrate.migrate(c)
        seed(c, poison_from=poison)
        SEEN.clear()
        r = run(c, cfg, Good, 110)
        out.append((r["metrics"], r["promoted"], max(SEEN)))
        engine.close()
    assert out[0] == out[1] and out[0][2] == DAYS[110]


def test_jobs_retrain_only_when_needed(conn, cfg, monkeypatch):
    monkeypatch.setattr(rt, "default_factory", lambda name: Good)
    monkeypatch.setattr(rt, "load_settings", lambda: cfg)
    out = jobs.retrain_models(conn, ["B3"])
    assert out["B3"]["promoted"]
    assert "skipped" in jobs.retrain_models(conn, ["B3"])["B3"]
    assert jobs.retrain_models(conn, ["B3"], force=True)["B3"]["model_id"]
