"""Núm điều chuẩn của B4 — weight_decay (AdamW) và dropout trên f = [h_T; e_mã]; mặc định 0 giữ đường cũ."""
import numpy as np
import pandas as pd
import torch

from app.models import hparam as HP
from app.models import hypernet_lstm as hl

L, H = 10, 5
B4 = {"hidden": 8, "emb_dim": 3, "hyper_hidden": 8, "lr": 0.005, "val_frac": 0.4, "lookback": L, "horizon": H, "epochs": 4, "seed": 7}


def gen(seed=0, t=500, n=5):
    rng = np.random.default_rng(seed)
    m = np.zeros((t, n))
    for k in range(1, t):
        m[k] = 0.97 * m[k - 1] + 0.002 * rng.standard_normal(n)
    x = 0.006 * rng.standard_normal((t, n)) + m
    return pd.DataFrame(x, index=pd.bdate_range("2018-01-01", periods=t), columns=[f"T{j:02d}" for j in range(n)])


def market_of(r):
    return pd.DataFrame({"VN30": 1000 * np.exp(np.cumsum(r.mean(axis=1).to_numpy()))}, index=r.index)


def fit_q(r, **kw):
    mk, as_of = market_of(r), r.index[400]
    m = hl.HypernetLSTMViews(**{**B4, **kw}).fit(r, as_of, mk)
    return m, m.predict(r, as_of, mk).q_raw


def test_defaults_are_zero_and_explicit_zero_is_identical():
    r = gen(1)
    m0, q0 = fit_q(r)
    _m1, q1 = fit_q(r, weight_decay=0.0, dropout=0.0)
    assert m0.weight_decay == 0.0 and m0.dropout == 0.0 and m0.net_.drop is None
    assert np.array_equal(q0, q1, equal_nan=True)


def test_regularization_changes_training_and_eval_is_deterministic():
    r = gen(2)
    _, q0 = fit_q(r)
    _m_wd, q_wd = fit_q(r, weight_decay=0.05)
    m_dr, q_dr = fit_q(r, dropout=0.2)
    assert not np.allclose(q0, q_wd, equal_nan=True) and not np.allclose(q0, q_dr, equal_nan=True)
    assert isinstance(m_dr.net_.drop, torch.nn.Dropout) and m_dr.net_.drop.p == 0.2
    mk = market_of(r)
    again = m_dr.predict(r, r.index[400], mk).q_raw
    assert np.array_equal(q_dr, again, equal_nan=True)
    _m_dr2, q_dr2 = fit_q(r, dropout=0.2)
    assert np.array_equal(q_dr, q_dr2, equal_nan=True)


def test_net_saved_before_p20_without_drop_attribute_still_runs():
    net = hl.HyperNet(4, 8, 3, 8)
    del net.drop
    net.eval()
    mu, sg = net(torch.zeros(2, L), torch.tensor([0, 1]), torch.zeros(2, 5))
    assert mu.shape == (2,) and bool((sg > 0).all())


def test_full_grid_has_32_configs_and_contains_default():
    g = HP.grid(HP.B4_FULL_GRID)
    assert len(g) == 32 and len({HP.config_id(c) for c in g}) == 32
    assert HP.B4_FULL_DEFAULT in g
