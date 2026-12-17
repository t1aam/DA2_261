"""Bộ đọc nhân quả, đầu vào BL và chiến lược B0–B3, B5 trên dữ liệu tổng hợp (không mạng, không Jev)."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import LedoitWolf

from app.config import load_settings
from app.db import engine, migrate, repository
from app.dss.optimization.qp import solve_qp
from app.dss.types import ViewSet
from app.models import strategies as S

TICK = ["A", "B", "C", "D", "E", "F"]
SECT = {"A": "bank", "B": "bank", "C": "tech", "D": "tech", "E": "oil", "F": "oil"}


def settings(w_max=0.4, g_max=0.8):
    s = load_settings()
    s["portfolio"]["w_max"] = w_max
    s["profiles"]["Cân bằng"]["g_max"] = g_max
    return s


def make_returns(n=300, seed=0, tickers=TICK):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(rng.normal(0.0005, 0.01, (n, len(tickers))), index=idx, columns=tickers)


def index_close(n=300, seed=1):
    rng = np.random.default_rng(seed)
    return pd.Series(1000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n))), index=pd.bdate_range("2018-01-01", periods=n))


def caps_frame(ff=None):
    return pd.DataFrame({"market_cap": [60, 30, 20, 10, 5, 5.0], "free_float": ff or [np.nan] * 6}, index=TICK)


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "s.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def test_loaders_never_return_rows_after_as_of(conn):
    days = pd.bdate_range("2024-01-01", periods=10).date
    px = pd.DataFrame([{"ticker": t, "date": d, "close": 10.0 + i, "adj_close": 10.0 + i + j, "quality_flag": "BAD" if (t, i) == ("A", 6) else "OK"}
                       for i, d in enumerate(days) for j, t in enumerate(["A", "B"])])
    repository.upsert("market.prices_daily", px, ["ticker", "date"], conn)
    repository.upsert("market.index_daily", pd.DataFrame(
        [{"index_code": c, "date": d, "close": 100.0 + i} for i, d in enumerate(days) for c in ("VN30", "VNINDEX")]),
        ["index_code", "date"], conn)
    repository.upsert("market.market_cap", pd.DataFrame(
        [{"ticker": "A", "date": days[i], "market_cap": float(i), "free_float": 0.5} for i in (0, 3, 8)]),
        ["ticker", "date"], conn)
    repository.upsert("market.vn30_membership", pd.DataFrame(
        [{"ticker": "A", "valid_from": days[0], "valid_to": days[4]}, {"ticker": "B", "valid_from": days[5], "valid_to": None},
         {"ticker": "A", "valid_from": days[7], "valid_to": None}]), ["ticker", "valid_from"], conn)
    repository.upsert("market.tickers", pd.DataFrame([{"ticker": "A", "icb_sector": "bank"}, {"ticker": "B", "icb_sector": None}]),
                      ["ticker"], conn)
    as_of = pd.Timestamp(days[4])
    r = repository.load_returns(as_of, conn=conn)
    assert r.index.max() == as_of and r.shape == (4, 2)
    assert repository.load_returns(as_of, ["A"], conn).columns.tolist() == ["A"]
    assert repository.load_index(as_of, conn=conn).index.max() == as_of
    assert repository.load_index(as_of, ("VN30",), conn).columns.tolist() == ["VN30"]
    cap = repository.load_market_cap(as_of, conn)
    assert cap.loc["A", "market_cap"] == 3.0 and cap.loc["A", "date"] == pd.Timestamp(days[3])
    assert repository.load_market_cap(pd.Timestamp(days[2]), conn).loc["A", "market_cap"] == 0.0
    assert repository.load_members(days[4], conn) == ["A"]
    assert repository.load_members(days[5], conn) == ["B"]
    assert repository.load_members(days[8], conn) == ["A", "B"]
    assert repository.load_sectors(conn).to_dict() == {"A": "bank"}
    assert repository.load_quality_flags(days[5], conn).empty
    fl = repository.load_quality_flags(days[6], conn)
    assert fl["ticker"].tolist() == ["A"] and fl["date"].max() <= pd.Timestamp(days[6])


def test_shrunk_cov_is_sklearn_ledoit_wolf_and_pd():
    X = make_returns(200).values
    Sg = S.shrunk_cov(X)
    assert np.allclose(Sg, LedoitWolf().fit(X).covariance_)
    assert np.allclose(Sg, Sg.T) and np.linalg.eigvalsh(Sg).min() > 0


def test_market_lambda_formula_and_clip():
    c = index_close()
    r = np.log(c).diff().dropna()
    assert S.market_lambda(c) == pytest.approx(np.clip(r.mean() / r.var(), 1.0, 10.0))
    assert S.market_lambda(c, rf_annual=0.05) == pytest.approx(np.clip((r.mean() - 0.05 / 252) / r.var(), 1.0, 10.0))
    down = pd.Series(np.exp(-0.01 * np.arange(300) + np.sin(np.arange(300))), index=c.index)
    assert S.market_lambda(down) == 1.0
    with pytest.raises(ValueError):
        S.market_lambda(c.head(10))


def test_market_weights_free_float_fallbacks():
    ok = np.ones(6, bool)
    w, basis = S.market_weights(caps_frame(), TICK, ok)
    assert basis == "market_cap" and w == pytest.approx(np.array([60, 30, 20, 10, 5, 5]) / 130)
    w, basis = S.market_weights(caps_frame([0.5] * 6), TICK, ok)
    assert basis == "free_float" and w.sum() == pytest.approx(1)
    w, basis = S.market_weights(caps_frame([0.5, np.nan, 1.5, 1, 1, 1]), TICK, ok)
    assert basis == "mixed"
    w, basis = S.market_weights(None, TICK, np.array([1, 1, 1, 1, 0, 0], bool))
    assert basis == "equal" and w == pytest.approx([0.25] * 4 + [0, 0])
    w, _ = S.market_weights(caps_frame(), TICK, np.array([1, 1, 0, 0, 0, 0], bool))
    assert w == pytest.approx([2 / 3, 1 / 3, 0, 0, 0, 0])


def test_build_inputs_horizon_scaling_and_prior():
    st = settings()
    R = make_returns(300)
    inp = S.build_inputs(R, index_close(), caps_frame(), TICK, set(TICK), st)
    H = st["portfolio"]["rebalance_every_h"]
    assert inp.ok.all()
    assert np.allclose(inp.Sigma, S.shrunk_cov(R.values) * H)
    assert np.allclose(inp.mu_hist, R.mean().values * H)
    assert np.allclose(inp.pi, inp.lam_mkt * inp.Sigma @ inp.w_mkt)
    assert inp.hist.shape[1] == 6 and inp.hist.shape[0] == 300 - H + 1


def test_build_inputs_excludes_short_history_and_not_allowed():
    st = settings()
    R = make_returns(300)
    R.loc[R.index[:-30], "F"] = np.nan
    inp = S.build_inputs(R, index_close(), caps_frame(), TICK, {"A", "B", "C", "D", "F"}, st)
    assert inp.ok.tolist() == [True, True, True, True, False, False]
    assert inp.w_mkt[4:].sum() == 0 and inp.mu_hist[4:].sum() == 0
    assert np.linalg.eigvalsh(inp.Sigma).min() > 0 and inp.Sigma[0, 5] == 0


def valid(w, st, ok=None, tol=1e-6):
    groups = S.sector_groups(TICK, SECT)
    assert w.min() >= -tol and abs(w.sum() - 1) < tol and w.max() <= st["portfolio"]["w_max"] + tol
    assert all(w[g].sum() <= st["profiles"]["Cân bằng"]["g_max"] + tol for g in groups)
    if ok is not None:
        assert w[~ok].sum() == 0


@pytest.fixture(scope="module")
def inp():
    return S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, set(TICK), settings())


@pytest.mark.parametrize("name", ["B0", "B1", "B2", "B3", "B5"])
def test_every_strategy_satisfies_constraints(name, inp):
    st = settings()
    w = S.target_weights(name, inp, st, SECT)
    valid(w, st)


def test_b0_equal_weight_and_b5_capped_cap_weights(inp):
    st = settings()
    assert S.target_weights("B0", inp, st, SECT) == pytest.approx(np.full(6, 1 / 6), abs=1e-9)
    w5 = S.target_weights("B5", inp, st, SECT)
    assert w5[0] == pytest.approx(0.4, abs=1e-9)
    assert w5[0] + w5[1] <= 0.8 + 1e-9
    assert np.all(np.diff(w5[[0, 2, 3]]) <= 1e-9)
    loose = settings(w_max=1.0, g_max=1.0)
    assert S.target_weights("B5", inp, loose, SECT) == pytest.approx(inp.w_mkt, abs=1e-9)


def test_b1_b2_match_cvxpy(inp):
    st = settings()
    groups = S.sector_groups(TICK, SECT)
    theta = 1 / st["profiles"]["Cân bằng"]["lambda"]
    w1 = S.target_weights("B1", inp, st, SECT)
    w2 = S.target_weights("B2", inp, st, SECT)
    assert np.abs(w1 - solve_qp(inp.mu_hist, inp.Sigma, 0.0, 0.4, groups, 0.8)).sum() < 1e-6
    assert np.abs(w2 - solve_qp(inp.mu_hist, inp.Sigma, theta, 0.4, groups, 0.8)).sum() < 1e-6
    assert w1 @ inp.Sigma @ w1 <= w2 @ inp.Sigma @ w2 + 1e-12


def test_excluded_tickers_get_zero_and_infeasible_returns_none():
    st = settings()
    ok4 = S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, {"A", "C", "D", "E", "F"}, st)
    for name in ("B0", "B1", "B2", "B5"):
        w = S.target_weights(name, ok4, st, SECT)
        assert w[1] == 0
        valid(w, st, ok4.ok)
    few = S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, {"A", "B"}, st)
    assert S.target_weights("B0", few, st, SECT) is None


def view(tickers, q, omega, kept=None):
    n = len(tickers)
    kept = np.ones(n, bool) if kept is None else np.asarray(kept)
    return ViewSet("B3", dt.date(2024, 1, 2), list(tickers), np.array(q, float), np.where(kept, omega, np.inf),
                   np.full(n, 0.1), kept)


def test_bl_posterior_no_view_is_prior_and_view_pulls_mu(inp):
    tau = S.tau_of(inp, settings())
    mu, sig = S.bl_posterior(inp, None, tau)
    assert np.allclose(mu, inp.pi) and np.allclose(sig, (1 + tau) * inp.Sigma)
    v = view(TICK[::-1], [0.5, 0, 0, 0, 0, 0.5], np.full(6, 1e-12), [True, False, False, False, False, True])
    mu, _ = S.bl_posterior(inp, v, tau)
    assert mu[0] == pytest.approx(0.5, abs=1e-6) and mu[5] == pytest.approx(0.5, abs=1e-6)
    _, om = S.align_view(v, TICK, np.array([1, 1, 1, 1, 1, 0], bool))
    assert np.isinf(om[5]) and np.isinf(om[1]) and om[0] == 1e-12


def test_b3_without_view_tilts_toward_prior_and_with_view_changes_weights(inp):
    st = settings()
    w0 = S.target_weights("B3", inp, st, SECT)
    v = view(TICK, [0.3, -0.3, 0, 0, 0, 0], np.full(6, 1e-4))
    w1 = S.target_weights("B3", inp, st, SECT, v)
    valid(w1, st)
    assert w1[0] >= w0[0] - 1e-9 and w1[1] < w0[1]


def test_unknown_strategy_raises(inp):
    with pytest.raises(ValueError):
        S.target_weights("B9", inp, settings(), SECT)


def test_pi_uses_fixed_delta_regardless_of_index_and_user_lambda():
    st = settings()
    R = make_returns(300)
    a = S.build_inputs(R, index_close(seed=1), caps_frame(), TICK, set(TICK), st)
    b = S.build_inputs(R, index_close(seed=7), caps_frame(), TICK, set(TICK), st)
    lam = st["portfolio"]["delta_mkt"]
    assert lam == 3.0 == st["profiles"]["Cân bằng"]["lambda"]
    assert a.lam_mkt == b.lam_mkt == lam and a.delta_source == "fixed_delta_mkt"
    assert np.allclose(a.pi, lam * a.Sigma @ a.w_mkt) and np.allclose(a.pi, b.pi)
    st["profiles"]["Cân bằng"]["lambda"] = 7.0
    c = S.build_inputs(R, index_close(seed=1), caps_frame(), TICK, set(TICK), st)
    assert np.allclose(c.pi, a.pi)


def test_short_history_ticker_does_not_shorten_sigma_window_and_is_not_ok():
    st = settings()
    H = st["portfolio"]["rebalance_every_h"]
    tk = [f"T{i:02d}" for i in range(30)]
    R = make_returns(400, tickers=tk)
    R.loc[R.index[:-70], "T29"] = np.nan
    inp = S.build_inputs(R, index_close(), None, tk, set(tk), st)
    assert inp.ok.tolist() == [True] * 29 + [False]
    assert inp.hist.shape[0] == 400 - H + 1
    assert np.allclose(inp.Sigma[:29, :29], S.shrunk_cov(R[tk[:29]].values) * H)
    assert inp.w_mkt[29] == 0 and inp.Sigma[29, :29].sum() == 0
    groups = S.sector_groups(tk, {})
    w = S.target_weights("B1", inp, st, {})
    assert w is None or w[29] == 0
    assert S.optimise(inp.mu_hist, inp.Sigma, 1.0, 0.4, 0.8, groups, inp.ok)[29] == 0


def test_sigma_unchanged_when_all_tickers_have_enough_history():
    st = settings()
    R = make_returns(300)
    inp = S.build_inputs(R, index_close(), caps_frame(), TICK, set(TICK), st)
    assert np.allclose(inp.Sigma, S.shrunk_cov(R.dropna().values) * st["portfolio"]["rebalance_every_h"])
