"""Kiểm thử app/models/views_v2.py trên dữ liệu tổng hợp nhỏ: giao diện/kích thước, không nhìn trước,
nhãn xếp hạng chéo, tái lập theo seed."""
import numpy as np
import pandas as pd
import pytest

from app.models import views_v2 as V

N, T, H = 8, 360, 5


def _data(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=T)
    cols = [f"T{k}" for k in range(N)]
    ret = pd.DataFrame(rng.normal(0, 0.02, (T, N)), index=idx, columns=cols)
    ret.iloc[:30, 0] = np.nan
    vol = pd.DataFrame(rng.lognormal(10, 0.5, (T, N)), index=idx, columns=cols)
    mkt = pd.DataFrame({"VN30": 1000 * np.exp(ret.mean(axis=1).cumsum()), "VNINDEX": 900.0}, index=idx)
    return ret, vol, mkt


def _models(vol):
    return {"lstm": V.LSTMViewsV2(volume=vol, horizon=H, lookback=10, epochs=2, patience=1, n_seeds=2, weight_decay=1e-3,
                                  dropout=0.1, hidden=4),
            "lstm_raw": V.LSTMViewsV2(target="raw", features=("ret",), volume=vol, horizon=H, lookback=10, epochs=2, patience=1,
                                      hidden=4),
            "ridge": V.RidgeViews(volume=vol, horizon=H),
            "signal": V.SignalViews("rev5", horizon=H)}


@pytest.mark.parametrize("name", ["lstm", "lstm_raw", "ridge", "signal"])
def test_interface_shape(name):
    ret, vol, mkt = _data()
    day = ret.index[300]
    m = _models(vol)[name].fit(ret, day, mkt)
    v = m.predict(ret, day, mkt)
    assert v.tickers == list(ret.columns)
    assert v.as_of == day.date()
    for a in (v.q, v.omega, v.skill, v.kept):
        assert a.shape == (N,)
    assert np.all(np.isfinite(v.q))
    assert np.all(np.isfinite(v.omega[v.kept])) and np.all(np.isinf(v.omega[~v.kept]))
    assert np.all(v.q[~v.kept] == 0)


@pytest.mark.parametrize("name", ["lstm", "ridge", "signal"])
def test_no_lookahead(name):
    """Đổi mọi dữ liệu sau as_of (lợi suất, khối lượng, chỉ số) không đổi fit/predict tại as_of."""
    ret, vol, mkt = _data()
    day = ret.index[300]
    v1 = _models(vol)[name].fit(ret, day, mkt).predict(ret, day, mkt)
    ret2, vol2, mkt2 = ret.copy(), vol.copy(), mkt.copy()
    ret2.iloc[301:] = 0.5
    vol2.iloc[301:] = 1.0
    mkt2.iloc[301:] = 1.0
    v2 = _models(vol2)[name].fit(ret2, day, mkt2).predict(ret2, day, mkt2)
    np.testing.assert_array_equal(v1.q, v2.q)
    np.testing.assert_array_equal(v1.omega, v2.omega)
    np.testing.assert_array_equal(v1.kept, v2.kept)


def test_features_causal():
    """Đặc trưng tại dòng t không phụ thuộc dòng > t."""
    ret, vol, mkt = _data()
    F1 = V.build_features(ret, mkt, vol, V.FEATURES)
    F2 = V.build_features(ret.iloc[:200], mkt.iloc[:200], vol.iloc[:200], V.FEATURES)
    np.testing.assert_array_equal(F1[:200], F2)


def test_rank_target():
    s = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    y = np.array([0.3, -0.1, 0.2, 0.0, 0.2, 5, 4, 3, 2, 1, 1, 2])
    u = V.cs_rank(s, y, min_n=5)
    exp0 = ((np.array([5, 1, 3.5, 2, 3.5]) - 0.5) / 5 - 0.5) * np.sqrt(12)
    np.testing.assert_allclose(u[:5], exp0)
    np.testing.assert_allclose(u[5:10], ((np.array([5, 4, 3, 2, 1]) - 0.5) / 5 - 0.5) * np.sqrt(12))
    assert np.isnan(u[10:]).all()
    assert abs(u[:10].mean()) < 1e-12


def test_date_ic():
    s = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    a = np.array([1, 2, 3, 1, 2, 3, 1, 2])
    b = np.array([10, 20, 30, 3, 2, 1, 5, 6])
    ic = V.date_ic(s, a, b)
    assert list(ic.index) == [0, 1]
    np.testing.assert_allclose(ic.to_numpy(), [1.0, -1.0])


def test_seed_reproducible(monkeypatch):
    from app.models import views as v
    cfg = v.load_settings()
    monkeypatch.setattr(v, "load_settings", lambda: {**cfg, "views": {**cfg.get("views", {}), "model_gate": False}})
    ret, vol, mkt = _data()
    day = ret.index[300]
    q = [V.LSTMViewsV2(volume=vol, horizon=H, lookback=10, epochs=2, patience=1, n_seeds=2, hidden=4, seed=s)
         .fit(ret, day, mkt).predict(ret, day, mkt).q for s in (7, 7, 8)]
    np.testing.assert_array_equal(q[0], q[1])
    assert not np.array_equal(q[0], q[2])


def test_signal_sign():
    """rev20 = −mom20 nên điểm thô đối dấu."""
    ret, _, mkt = _data()
    day = ret.index[300]
    a = V.SignalViews("mom20", horizon=H).fit(ret, day, mkt)
    b = V.SignalViews("rev20", horizon=H).fit(ret, day, mkt)
    X = np.ones((3, 1, 1), np.float32) * np.array([-1.0, 0.0, 2.0], np.float32)[:, None, None]
    np.testing.assert_allclose(a._score(X), -b._score(X))
