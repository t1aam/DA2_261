"""Cổng kỹ năng mức mô hình: một kiểm định S gộp mọi mã trước bộ lọc từng mã; đóng → không view (μ_BL = Π)."""
import numpy as np
import pytest

from app.models import hypernet_lstm as hl
from app.models import strategies as S
from app.models import views as v
from tests.test_nets_independent import B3 as B3KW
from tests.test_nets_independent import B4 as B4KW
from tests.test_nets_independent import gen, market_of

L, H = 20, 5


def _prep(seed=3):
    r = gen(seed, n=6)
    return v.prepare(r, r.index[600], L, H, 0.4)


def _one_good_rest_bad(P, rng):
    """Mã 0 dự báo đúng nhãn (qua bộ lọc từng mã), các mã khác dự báo nhiễu lớn (S gộp âm)."""
    mu = 3.0 * rng.standard_normal(len(P.y))
    mu[P.i == 0] = P.y[P.i == 0]
    return mu


def test_gate_closes_when_pooled_skill_absent_even_if_one_ticker_passes():
    P = _prep()
    mu = _one_good_rest_bad(P, np.random.default_rng(0))
    _, sk_off, _ = v.oos_stats(P, mu, H, "significant", 0.10, model_gate=False)
    assert sk_off[0] > 0
    s_m, se_m = v.model_skill(P, mu, H, np.isfinite(v.oos_stats(P, mu, H, "positive", model_gate=False)[2]))
    assert s_m < 0 < se_m
    _, sk_on, _ = v.oos_stats(P, mu, H, "significant", 0.10, model_gate=True)
    assert (sk_on == 0).all()


def test_gate_open_with_real_skill_matches_no_gate():
    P = _prep()
    mu = P.y + 0.3 * np.random.default_rng(1).standard_normal(len(P.y))
    off = v.oos_stats(P, mu, H, "significant", 0.10, model_gate=False)
    on = v.oos_stats(P, mu, H, "significant", 0.10, model_gate=True)
    assert (off[1] > 0).sum() >= 3
    for a, b in zip(off, on, strict=True):
        np.testing.assert_array_equal(a, b)


def test_gate_keeps_omega_and_raw_skill():
    P = _prep()
    mu = _one_good_rest_bad(P, np.random.default_rng(2))
    off = v.oos_stats(P, mu, H, "significant", 0.10, model_gate=False)
    on = v.oos_stats(P, mu, H, "significant", 0.10, model_gate=True)
    np.testing.assert_array_equal(off[0], on[0])
    np.testing.assert_array_equal(off[2], on[2])


def test_model_skill_formula_without_lags():
    """H = 1 → Newey–West 0 độ trễ: se = √(n·Var(D))/B với D tổng theo ngày; S = 1 − Σe²/Σ(y − base)²."""
    P = _prep()
    mu = P.y + 0.5 * np.random.default_rng(3).standard_normal(len(P.y))
    ok = np.isfinite(P.base)
    s_m, se_m = v.model_skill(P, mu, 1, ok)
    m = P.va & ok[P.i]
    b = P.base[P.i[m]] / P.scale[P.i[m]]
    y, e = P.y[m], mu[m] - P.y[m]
    B = np.sum((y - b) ** 2)
    assert np.isclose(s_m, 1 - np.sum(e ** 2) / B)
    days = np.unique(P.s[m])
    D = np.array([np.sum(((y - b) ** 2 - e ** 2)[P.s[m] == d]) for d in days])
    assert np.isclose(se_m, np.sqrt(len(D) * D.var()) / B)


def test_model_skill_empty_is_nan_and_gate_closes():
    P = _prep()
    s_m, se_m = v.model_skill(P, P.y, H, np.zeros(len(P.tickers), bool))
    assert np.isnan(s_m) and np.isnan(se_m)


def test_default_reads_config(monkeypatch):
    P = _prep()
    mu = _one_good_rest_bad(P, np.random.default_rng(4))
    for flag, closed in ((True, True), (False, False)):
        monkeypatch.setattr(v, "load_settings", lambda f=flag: {"views": {"skill_filter": "significant", "skill_alpha": 0.10,
                                                                          "model_gate": f}})
        _, sk, _ = v.oos_stats(P, mu, H)
        assert (sk == 0).all() == closed
    monkeypatch.setattr(v, "load_settings", lambda: {"views": {}})
    assert v.oos_stats(P, mu, H)[1][0] > 0


MODELS = [(v.LSTMViews, B3KW), (hl.HypernetLSTMViews, B4KW)]


def _gate(monkeypatch, on=True):
    """Bật/tắt cổng trên cấu hình tầng dự báo THẬT (nhãn vượt trội lát cắt, dịch 1 phiên). conftest ghim mọi test về cấu hình tắt
    (nhãn thô, base = trung bình huấn luyện): khi đó dự báo ≈ 0 'thắng' base trên nhiễu trắng (trung bình mẫu có sai số) nên S > 0
    hợp lệ theo định nghĩa nhưng không phải kỹ năng — không phải cấu hình đang chạy."""
    cfg = v.load_settings()
    monkeypatch.setattr(v, "load_settings", lambda: {**cfg, "views": {**cfg.get("views", {}), "model_gate": on, "target": "excess",
                                                                      "label_shift": 1}})


def _fit(cls, kw, r):
    return cls(**{**kw, "epochs": 25}).fit(r, r.index[600], market_of(r))


@pytest.mark.parametrize("cls,kw", MODELS)
def test_real_model_white_noise_gate_rarely_opens(monkeypatch, cls, kw):
    """H0 (nhiễu trắng, 6 seed): cổng mở (còn ≥ 1 view) ở ≤ 2/6 lần fit. Ngưỡng đặt TRƯỚC khi chạy: dưới H0 mỗi lần fit mở nhầm
    với xác suất ≈ α = 0,1 nên P(Bin(6; 0,1) ≥ 3) ≈ 1,6%; không cổng thì P(≥ 1/6 mã lọt) ≈ 1 − 0,9⁶ ≈ 47% mỗi lần fit."""
    _gate(monkeypatch)
    opened = [bool((_fit(cls, kw, gen(100 + s, signal=None)).skill_ > 0).any()) for s in range(6)]
    assert sum(opened) <= 2, opened


@pytest.mark.parametrize("cls,kw", MODELS)
def test_real_model_signal_gate_opens(monkeypatch, cls, kw):
    """Có tín hiệu (AR bền, như test_sfilter): cổng mở ở ≥ 2/3 seed — cổng không chặn kỹ năng thật."""
    _gate(monkeypatch)
    opened = [bool((_fit(cls, kw, gen(s, n=6)).skill_ > 0).any()) for s in (3, 4, 5)]
    assert sum(opened) >= 2, opened


@pytest.mark.parametrize("cls,kw", MODELS)
def test_real_model_closed_gate_gives_bl_prior(monkeypatch, cls, kw):
    """Chuỗi đầy đủ: cổng đóng → ViewSet không view (q = 0, ω = ∞) → BL trả đúng (Π, (1+τ)Σ) (Mệnh đề)."""
    _gate(monkeypatch)
    for s in range(6):
        r = gen(100 + s, signal=None)
        m = _fit(cls, kw, r)
        if not (m.skill_ > 0).any():
            break
    else:
        pytest.fail("không có seed nhiễu trắng nào đóng cổng")
    vs = m.predict(r, r.index[600], market_of(r))
    assert not vs.kept.any() and (vs.q == 0).all() and np.isinf(vs.omega).all()
    n = len(r.columns)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n))
    inp = S.Inputs(list(r.columns), np.ones(n, bool), A @ A.T / n + 0.01 * np.eye(n), np.zeros(n), rng.normal(0, 0.01, n),
                   np.full(n, 1 / n), 3.0, "equal", None)
    mu, sig = S.bl_posterior(inp, vs, 0.05)
    np.testing.assert_allclose(mu, inp.pi)
    np.testing.assert_allclose(sig, 1.05 * inp.Sigma)
