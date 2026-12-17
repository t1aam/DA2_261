"""Bộ lọc view theo ý nghĩa S_i: tín hiệu thật vẫn giữ, positive (chỉ cần S_i > 0), α biên."""
import numpy as np
import pytest

from app.models import views as v
from tests.test_nets_independent import B3, gen, market_of


def _prep_stats(r, **kw):
    m = v.LSTMViews(**{**B3, "epochs": 15}).fit(r, r.index[600], market_of(r))
    P = v.prepare(r, r.index[600], m.L, m.H, m.val_frac)
    mu = v.lstm_predict(m.params_, P.X)
    return P, mu, m.H


def test_signal_keeps_most_tickers():
    r = gen(3, n=6)
    P, mu, H = _prep_stats(r)
    _, sk, _ = v.oos_stats(P, mu, H, "significant", 0.10)
    assert (sk > 0).sum() >= 3


def test_positive_matches_old_rule_and_significant_is_subset():
    r = gen(100, signal=None)
    P, mu, H = _prep_stats(r)
    _, raw, _ = v.oos_stats(P, mu, H, "positive")
    _, sig, _ = v.oos_stats(P, mu, H, "significant", 0.10)
    assert np.any(raw != 0)
    assert ((sig > 0) <= (raw > 0)).all()
    np.testing.assert_array_equal(sig[sig > 0], raw[sig > 0])


def test_alpha_boundaries():
    r = gen(3, n=6)
    P, mu, H = _prep_stats(r)
    _, raw, _ = v.oos_stats(P, mu, H, "positive")
    _, a_half, _ = v.oos_stats(P, mu, H, "significant", 0.5)
    _, a_tiny, _ = v.oos_stats(P, mu, H, "significant", 1e-12)
    np.testing.assert_array_equal(a_half > 0, raw > 0)
    assert (a_tiny > 0).sum() <= (raw > 0).sum()
    with pytest.raises(ValueError):
        v.oos_stats(P, mu, H, "bogus")
