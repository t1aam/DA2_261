"""Kiểm B3 (LSTM NumPy) và B4 (Hypernetwork-LSTM) trên dữ liệu tổng hợp: gradient, nhân quả, tái lập, kỹ năng, đầu ra."""
import os
import time

import numpy as np
import pandas as pd
import pytest

from app.dss.types import ViewSet
from app.models import hypernet_lstm as hl
from app.models import views as v

L, H, N, T = 10, 5, 6, 700


def make_returns(seed=0, signal=True, n=N, t=T):
    """Lợi suất log tổng hợp. signal=True: thành phần AR(1) bền + nhiễu; signal=False: nhiễu trắng."""
    rng = np.random.default_rng(seed)
    noise = 0.01 * rng.standard_normal((t, n))
    if signal:
        m = np.zeros((t, n))
        for k in range(1, t):
            m[k] = 0.97 * m[k - 1] + 0.0015 * rng.standard_normal(n)
        noise = noise + m
    idx = pd.bdate_range("2018-01-01", periods=t)
    return pd.DataFrame(noise, index=idx, columns=[f"T{j:02d}" for j in range(n)])


def make_market(ret):
    lp = np.cumsum(ret.mean(axis=1).to_numpy())
    return pd.DataFrame({"VN30": 1000 * np.exp(lp)}, index=ret.index)


KW = {"lookback": L, "horizon": H, "epochs": 12, "seed": 7}
B3 = {"hidden": 8, "lr": 0.01, "val_frac": 0.4, **KW}
B4 = {"hidden": 8, "emb_dim": 3, "hyper_hidden": 8, "lr": 0.005, "val_frac": 0.4, **KW}


def test_gradient_check_numpy_lstm():
    rng = np.random.default_rng(1)
    h, B, Ls = 4, 5, 6
    P = {k: x.astype(np.float64) for k, x in v.init_params(h, rng).items()}
    for k, a in list(P.items()):
        P[k] = a + 0.5 * rng.standard_normal(a.shape)
    X, y = rng.standard_normal((B, Ls)), rng.standard_normal(B)
    _, G = v.mse_loss_grads(P, X, y)
    worst = {}
    for k in list(P):
        num = np.zeros_like(P[k])
        it = np.nditer(P[k], flags=["multi_index"])
        for _ in it:
            ix, old, eps = it.multi_index, P[k][it.multi_index], 1e-6
            P[k][ix] = old + eps
            lp = v.mse_loss_grads(P, X, y)[0]
            P[k][ix] = old - eps
            lm = v.mse_loss_grads(P, X, y)[0]
            P[k][ix] = old
            num[ix] = (lp - lm) / (2 * eps)
        worst[k] = np.linalg.norm(G[k] - num) / (np.linalg.norm(G[k]) + np.linalg.norm(num) + 1e-30)
    print("gradient rel err:", worst)
    assert set(worst) == {"Wx", "Wh", "b", "Wo", "bo"}
    assert max(worst.values()) < 1e-6


def test_label_cutoff_boundaries():
    d = pd.bdate_range("2020-01-01", periods=100)
    assert v.label_cutoff(d, d[50], 5) == 44
    assert v.label_cutoff(d, d[50] + pd.Timedelta(hours=5), 5) == 44
    assert v.label_cutoff(d, d[5], 5) == -1
    assert v.label_cutoff(d, d[99], 20) == 78
    assert v.label_cutoff(d, d[0] - pd.Timedelta(days=3), 5) == -1


def _same(a, b):
    for f in ("q", "omega", "skill", "kept"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def _models():
    return [(v.LSTMViews, B3), (hl.HypernetLSTMViews, B4)]


@pytest.mark.parametrize("cls,kw", _models())
def test_no_leak_after_as_of(cls, kw):
    r = make_returns()
    mk = make_market(r)
    as_of = r.index[500]
    r2, mk2 = r.copy(), mk.copy()
    r2.iloc[501:] = np.random.default_rng(5).standard_normal(r2.iloc[501:].shape)
    mk2.iloc[501:] = 1.0
    a = cls(**kw).fit(r, as_of, mk).predict(r, as_of, mk)
    b = cls(**kw).fit(r2, as_of, mk2).predict(r2, as_of, mk2)
    _same(a, b)


@pytest.mark.parametrize("cls,kw", _models())
def test_no_leak_inside_embargo(cls, kw):
    """Dòng trong (e_max, as_of] không được ảnh hưởng tới fit; predict cùng đầu vào => kết quả y hệt."""
    r = make_returns()
    mk = make_market(r)
    as_of = r.index[500]
    cut = v.label_cutoff(r.index, as_of, H)
    r2 = r.copy()
    r2.iloc[cut + 1:] = np.random.default_rng(5).standard_normal(r2.iloc[cut + 1:].shape)
    a = cls(**kw).fit(r, as_of, mk)
    b = cls(**kw).fit(r2, as_of, mk)
    np.testing.assert_array_equal(a.skill_, b.skill_)
    np.testing.assert_array_equal(a.omega_, b.omega_)
    _same(a.predict(r, as_of, mk), b.predict(r, as_of, mk))


def test_market_state_is_causal():
    r = make_returns()
    mk = make_market(r)
    base = hl.market_state(r, mk)
    r2, mk2 = r.copy(), mk.copy()
    r2.iloc[400:] = 0.5
    mk2.iloc[400:] = 3.0
    pd.testing.assert_frame_equal(base.iloc[:400], hl.market_state(r2, mk2).iloc[:400])
    assert base.iloc[80:].notna().all().all()


def test_reproducible_b3_exact():
    r = make_returns()
    a = v.LSTMViews(**B3).fit(r, r.index[500]).predict(r, r.index[500])
    b = v.LSTMViews(**B3).fit(r, r.index[500]).predict(r, r.index[500])
    _same(a, b)
    c = v.LSTMViews(**{**B3, "seed": 8}).fit(r, r.index[500]).predict(r, r.index[500])
    assert not np.array_equal(a.q, c.q)


def test_reproducible_b4():
    r, mk = make_returns(), make_market(make_returns())
    a = hl.HypernetLSTMViews(**B4).fit(r, r.index[500], mk).predict(r, r.index[500], mk)
    b = hl.HypernetLSTMViews(**B4).fit(r, r.index[500], mk).predict(r, r.index[500], mk)
    np.testing.assert_allclose(a.q, b.q, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.skill, b.skill, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(a.kept, b.kept)


@pytest.mark.parametrize("cls,kw", _models())
def test_learns_signal(cls, kw):
    r = make_returns(signal=True)
    vs = cls(**{**kw, "epochs": 25}).fit(r, r.index[600], make_market(r)).predict(r, r.index[600], make_market(r))
    print(cls.__name__, "skill:", np.round(vs.skill, 3))
    assert (vs.skill > 0).sum() > N // 2
    assert vs.kept.sum() > N // 2


@pytest.mark.parametrize("cls,kw", _models())
def test_white_noise_no_skill(cls, kw):
    r = make_returns(signal=False, seed=3)
    vs = cls(**kw).fit(r, r.index[600], make_market(r)).predict(r, r.index[600], make_market(r))
    print(cls.__name__, "noise skill:", np.round(vs.skill, 3))
    assert vs.skill.mean() <= 0.02


@pytest.mark.parametrize("cls,kw", _models())
def test_viewset_valid_and_nan_window(cls, kw):
    r = make_returns()
    mk = make_market(r)
    as_of = r.index[600]
    m = cls(**kw).fit(r, as_of, mk)
    r2 = r.copy()
    r2.iloc[600 - 3:601, 2] = np.nan
    r2.iloc[:300, 0] = np.nan
    vs = m.predict(r2, as_of, mk)
    assert isinstance(vs, ViewSet) and vs.model == m.name and vs.as_of == as_of.date()
    assert vs.tickers == list(r.columns)
    for a in (vs.q, vs.omega, vs.skill, vs.kept):
        assert a.shape == (N,)
    assert not np.isnan(vs.q).any() and not np.isnan(vs.omega).any() and not np.isnan(vs.skill).any()
    assert (vs.omega > 0).all()
    np.testing.assert_array_equal(np.isinf(vs.omega), ~vs.kept)
    assert not vs.kept[2]
    np.testing.assert_array_equal(vs.kept, vs.kept & (vs.skill > 0))


def test_fit_with_late_listed_ticker_and_errors():
    r = make_returns()
    r.iloc[:300, 0] = np.nan
    vs = v.LSTMViews(**B3).fit(r, r.index[600]).predict(r, r.index[600])
    assert np.isfinite(vs.skill).all()
    with pytest.raises(ValueError):
        v.LSTMViews(**B3).fit(r, r.index[20])
    with pytest.raises(ValueError):
        hl.HypernetLSTMViews(**B4).fit(r, r.index[600], None)


def test_b4_params_hyper_and_nll():
    r = make_returns()
    mk = make_market(r)
    m = hl.HypernetLSTMViews(**{**B4, "epochs": 20}).fit(r, r.index[600], mk)
    assert 0 < m.n_params <= 50000
    assert m.nll_history_[-1] < m.nll_history_[0]
    s = np.vstack([np.zeros(5), np.ones(5) * 2.0]).astype(np.float32)
    import torch
    W, b = m.net_.head(torch.as_tensor(s))
    assert not torch.allclose(W[0], W[1], atol=1e-6) and not torch.allclose(b[0], b[1], atol=1e-6)
    f = torch.randn(1, m.net_.nf).repeat(2, 1)
    out = torch.einsum("bof,bf->bo", W, f) + b
    assert not torch.allclose(out[0], out[1], atol=1e-6)
    with pytest.raises(ValueError):
        hl.HypernetLSTMViews(**{**B4, "max_params": 10}).fit(r, r.index[600], mk)


def test_b4_omega_sources():
    r = make_returns()
    mk = make_market(r)
    out = {s: hl.HypernetLSTMViews(**B4, omega_source=s).fit(r, r.index[600], mk).predict(r, r.index[600], mk)
           for s in ("oos", "sigma", "mean")}
    k = out["oos"].kept
    assert k.any() and (out["sigma"].kept == k).all()
    np.testing.assert_allclose(out["sigma"].omega[k], out["sigma"].sigma_hat[k] ** 2)
    np.testing.assert_allclose(out["mean"].omega[k], 0.5 * (out["oos"].omega[k] + out["sigma"].omega[k]))
    assert np.isinf(out["sigma"].omega[~k]).all()
    with pytest.raises(ValueError):
        hl.HypernetLSTMViews(omega_source="x")


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="đặt RUN_SLOW=1 để đo thời gian cỡ thật")
def test_timing_full_size():
    r = make_returns(n=30, t=2800)
    mk = make_market(r)
    as_of = r.index[-1]
    t0 = time.time()
    v.LSTMViews().fit(r, as_of)
    t3 = time.time() - t0
    t0 = time.time()
    m = hl.HypernetLSTMViews().fit(r, as_of, mk)
    t4 = time.time() - t0
    print(f"TIMING B3 fit={t3:.1f}s  B4 fit={t4:.1f}s  B4 params={m.n_params}  x18 total={(t3 + t4) * 18 / 60:.1f} min")
    assert (t3 + t4) * 18 < 2 * 3600


def test_estimation_chunk_does_not_affect_weights():
    """Đổi dữ liệu ở khúc ước lượng ω/S chỉ đổi ω, S; trọng số đã học (kể cả chọn epoch) giữ nguyên."""
    r = make_returns()
    mk = make_market(r)
    as_of = r.index[600]
    P = v.prepare(r, as_of, L, H, B3["val_frac"])
    pos = int(P.s[P.va].min())
    r2 = r.copy()
    r2.iloc[pos + 1:] = np.random.default_rng(9).standard_normal(r2.iloc[pos + 1:].shape)
    a, b = v.LSTMViews(**B3).fit(r, as_of), v.LSTMViews(**B3).fit(r2, as_of)
    for k in a.params_:
        np.testing.assert_array_equal(a.params_[k], b.params_[k])
    assert a.best_epoch_ == b.best_epoch_
    assert not np.array_equal(a.skill_, b.skill_) and not np.array_equal(a.omega_, b.omega_)
    st = hl.market_state(r.iloc[:601], mk).to_numpy(float)
    P4 = v.prepare(r, as_of, L, H, B4["val_frac"], st)
    r4 = r.copy()
    r4.iloc[int(P4.s[P4.va].min()) + 1:] = np.random.default_rng(9).standard_normal(r4.iloc[int(P4.s[P4.va].min()) + 1:].shape)
    c, d = hl.HypernetLSTMViews(**B4).fit(r, as_of, mk), hl.HypernetLSTMViews(**B4).fit(r4, as_of, mk)
    for k, x in c.net_.state_dict().items():
        np.testing.assert_array_equal(x.numpy(), d.net_.state_dict()[k].numpy())
    assert c.best_epoch_ == d.best_epoch_
    assert not np.array_equal(c.skill_, d.skill_)


def test_early_stopping_stops_and_keeps_best_b3():
    r = make_returns(signal=False, seed=4)
    kw = {**B3, "epochs": 60, "lr": 0.03, "hidden": 16, "patience": 2}
    as_of = r.index[600]
    m = v.LSTMViews(**kw).fit(r, as_of)
    n = len(m.es_history_)
    assert n < 60 and len(m.loss_history_) == n
    assert m.best_epoch_ == int(np.argmax(m.es_history_)) and n == m.best_epoch_ + 1 + 2
    P = v.prepare(r, as_of, L, H, kw["val_frac"])
    assert v.es_skill(P, v.lstm_predict(m.params_, P.X), H) == m.es_history_[m.best_epoch_]


def test_early_stopping_b4():
    r = make_returns(signal=False, seed=4)
    mk = make_market(r)
    m = hl.HypernetLSTMViews(**{**B4, "epochs": 60, "lr": 0.02, "patience": 2}).fit(r, r.index[600], mk)
    n = len(m.es_history_)
    assert n < 60 and m.best_epoch_ == int(np.argmax(m.es_history_)) and n == m.best_epoch_ + 3


@pytest.mark.parametrize("cls,kw", _models())
def test_predict_with_changed_universe(cls, kw):
    r = make_returns(n=7)
    mk = make_market(r)
    as_of = r.index[600]
    fit_cols = list(r.columns[:6])
    m = cls(**kw).fit(r[fit_cols], as_of, mk)
    ref = m.predict(r[fit_cols], as_of, mk)
    assert ref.kept.any()

    new = m.predict(r[fit_cols + ["T06"]], as_of, mk)
    assert new.tickers == fit_cols + ["T06"]
    _same_view(new, ref, range(6))
    assert (new.q[6], new.omega[6], new.skill[6], new.kept[6]) == (0.0, np.inf, 0.0, False)
    if new.sigma_hat is not None:
        assert np.isinf(new.sigma_hat[6])

    perm = ["T05", "T06", "T02", "T00", "T04", "T01", "T03"]
    sh = m.predict(r[perm], as_of, mk)
    assert sh.tickers == perm
    for k, t in enumerate(perm[:1] + perm[2:]):
        j = perm.index(t)
        for f in ("q", "omega", "skill", "kept"):
            a, b = getattr(sh, f)[j], getattr(ref, f)[fit_cols.index(t)]
            assert a == b if f == "kept" or not np.isfinite(b) else np.isclose(a, b, rtol=1e-12, atol=0)
    assert not sh.kept[1] and sh.omega[1] == np.inf

    drop = ["T04", "T01", "T03", "T00"]
    dr = m.predict(r[drop], as_of, mk)
    assert dr.tickers == drop
    for a in (dr.q, dr.omega, dr.skill):
        assert not np.isnan(a).any()
    if cls is v.LSTMViews:
        for t in drop:
            for f in ("q", "omega", "skill", "kept"):
                assert getattr(dr, f)[drop.index(t)] == getattr(ref, f)[fit_cols.index(t)]
    np.testing.assert_array_equal(np.isinf(dr.omega), ~dr.kept)


def _same_view(a, b, idx):
    for f in ("q", "omega", "skill", "kept"):
        np.testing.assert_array_equal(getattr(a, f)[list(idx)], getattr(b, f)[list(idx)])
