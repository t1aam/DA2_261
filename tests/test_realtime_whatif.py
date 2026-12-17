"""What-if thời gian thực: D.rebind dựng lại bối cảnh từ bộ nhớ phải cho đúng quyết định như build_bundle đọc DB."""
import dataclasses
import time
from datetime import date

import numpy as np
import pytest

from app.ui import data as D
from scripts import prepare_demo
from tests.test_ui import TICK, FakeModel, conn, page  # noqa: F401


@pytest.fixture
def world(conn):  # noqa: F811
    prepare_demo.prepare(conn, models=(FakeModel,))
    _, views = D.load_live_views(conn)
    s = D.default_setup()
    base = dataclasses.replace(s, holdings=((TICK[0], 1000.0), (TICK[2], 500.0)))
    return conn, views, base, D.build_bundle(conn, base, views, date.today())


ALTS = [{"risk_lambda": 8.0}, {"w_max": 0.25, "g_max": 0.6}, {"profile": "Thận trọng", "risk_lambda": 6.0, "g_max": 0.9},
        {"profile": "Tăng trưởng", "risk_lambda": 1.5, "g_max": 1.0, "w_max": 0.3}, {"capital": 2.0e9}]


@pytest.mark.parametrize("change", ALTS)
def test_rebind_matches_full_rebuild(world, change):
    db, views, base, b = world
    alt = dataclasses.replace(base, **change)
    fast, full = D.rebind(b, base, alt), D.build_bundle(db, alt, views, date.today())
    for f in ("profile", "risk_lambda", "w_max", "g_max", "nav", "cash", "tickers"):
        assert getattr(fast.ctx, f) == getattr(full.ctx, f), f
    assert fast.cfg == full.cfg
    np.testing.assert_array_equal(fast.mu, full.mu)
    np.testing.assert_array_equal(fast.sigma, full.sigma)
    c1, d1, o1 = D.evaluate(fast)
    c2, d2, o2 = D.evaluate(full)
    assert (d1.status, d1.action, d1.portfolio, d1.source) == (d2.status, d2.action, d2.portfolio, d2.source)
    assert (d1.weights is None) == (d2.weights is None)
    if d1.weights is not None:
        assert np.abs(d1.weights - d2.weights).max() < 1e-12
    assert o1 == o2
    assert [c.passed_hard_rules for c in c1] == [c.passed_hard_rules for c in c2]


def test_rebind_does_not_mutate_base_bundle(world):
    _, _, base, b = world
    before = (b.ctx.profile, b.ctx.risk_lambda, b.ctx.w_max, b.ctx.nav, b.cfg["settings"]["portfolio"]["w_max"])
    D.rebind(b, base, dataclasses.replace(base, risk_lambda=9.0, w_max=0.1, capital=3e9))
    assert (b.ctx.profile, b.ctx.risk_lambda, b.ctx.w_max, b.ctx.nav, b.cfg["settings"]["portfolio"]["w_max"]) == before


def test_rebind_refuses_holdings_or_view_change(world):
    _, _, base, b = world
    for bad in ({"holdings": ((TICK[1], 100.0),)}, {"view_model": "none"}):
        with pytest.raises(ValueError, match="build_bundle"):
            D.rebind(b, base, dataclasses.replace(base, **bad))


def test_rebind_is_much_faster_than_rebuild(world):
    """Không đọc DB: dựng lại bối cảnh ≪ build_bundle (ngưỡng rộng để không chập chờn trên máy chậm)."""
    db, views, base, b = world
    alt = dataclasses.replace(base, risk_lambda=7.0)
    D.rebind(b, base, alt)

    def med(f, n=7):
        xs = []
        for _ in range(n):
            t = time.perf_counter()
            f()
            xs.append(time.perf_counter() - t)
        return float(np.median(xs))
    fast = med(lambda: D.rebind(b, base, alt))
    full = med(lambda: D.build_bundle(db, alt, views, date.today()), 3)
    assert fast < 0.02 and fast * 5 < full, (fast, full)


def test_page4_whatif_shows_latency_badge(world):
    at = page("4_Kich_ban.py", timeout=120)
    at.session_state["ui_mode"] = "Chuyên gia"
    at.run()
    key = next(w.key for w in at.number_input if w.key and w.key.startswith("wi_lam_"))
    at.number_input(key=key).set_value(8.0).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("tính lại trong" in m.value and "ms" in m.value for m in at.markdown)
    assert any("Lệnh dự kiến" in m.value for m in at.markdown)
