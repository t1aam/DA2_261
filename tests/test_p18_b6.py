"""B6 = BL với view chuyên gia giả lập: Ω = τΣ_ii, q = μ_hist, nằm giữa π và μ_hist, ràng buộc, có trong run baseline."""
import numpy as np

from app.models import strategies as S
from tests.test_backtest import bt_settings, seed_db
from tests.test_strategies import SECT, TICK, caps_frame, index_close, make_returns, settings, valid


def _inp(st):
    return S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, set(TICK), st)


def test_b6_constraints():
    st = settings()
    inp = _inp(st)
    w = S.target_weights("B6", inp, st, SECT)
    valid(w, st)
    assert w.min() >= 0 and abs(w.sum() - 1) < 1e-9 and w.max() <= 0.4 + 1e-9


def test_b6_view_is_mu_hist_with_omega_tau_sigma_and_posterior_between(monkeypatch):
    st = settings()
    inp = _inp(st)
    tau = S.tau_of(inp, st)
    seen = {}
    real = S.bl_posterior

    def spy(i, view, t, absolute=None):
        seen["q"], seen["om"] = S.align_view(view, i.tickers, i.ok)
        return real(i, view, t, absolute)
    monkeypatch.setattr(S, "bl_posterior", spy)
    S.target_weights("B6", inp, st, SECT)
    assert np.allclose(seen["q"], inp.mu_hist) and np.allclose(seen["om"], tau * np.diag(inp.Sigma))
    mu, _ = real(inp, S.ViewSet("B6", None, TICK, inp.mu_hist, tau * np.diag(inp.Sigma), np.zeros(6), inp.ok), tau)
    one = S.bl_closed_form(inp.pi[:1], inp.Sigma[:1, :1], tau, inp.mu_hist[:1], tau * np.diag(inp.Sigma)[:1])[0]
    assert np.allclose(one, inp.pi[:1] + 0.5 * (inp.mu_hist[:1] - inp.pi[:1]))
    assert np.all(mu.shape == inp.pi.shape)


def test_b6_in_baseline_run(tmp_path):
    from app.backtest.backtest import run_backtest
    from app.db import engine, migrate
    c = engine.get_conn(tmp_path / "b6.duckdb")
    migrate.migrate(c)
    seed_db(c)
    r = run_backtest(settings=bt_settings(), strategies=["B6"], run_id="b6only", conn=c)
    engine.close()
    assert list(r.nav.columns) == ["B6"] and r.metrics["B6"]["operations"]["hard_violations"] == 0
