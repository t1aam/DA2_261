"""6 tham số điều chỉnh sau tầng dự báo (τ, d, CVaR95/drawdown/turnover, phí) — mặc định trùng hiện tại, tác động đúng chiều."""
import dataclasses
from datetime import date

import numpy as np
import pytest

from app.dss.decision.jev_gate import run_gate
from app.dss.monitoring.jev_client import MockJev
from app.dss.rules.engine import soft_warnings
from app.models import strategies as S
from app.ui import data as D
from app.ui import jev_live as JL
from tests.test_api import HOLD, client, conn, setup_body  # noqa: F401
from tests.test_judge import ans, cands, cfg_for
from tests.test_realtime_whatif import world  # noqa: F401
from tests.test_rules import ctx_

DEFAULTS = {"tau": "auto", "fee_rate": 0.0025}


def test_explicit_defaults_equal_none_bit_for_bit(world):  # noqa: F811
    db, views, base, b = world
    eff = D.effective_levers(base)
    assert eff["tau"] == DEFAULTS["tau"] and eff["fee_rate"] == DEFAULTS["fee_rate"]
    explicit = dataclasses.replace(base, **{k: v for k, v in eff.items() if v != "auto"})
    b2 = D.build_bundle(db, explicit, views, date.today())
    np.testing.assert_array_equal(b.mu, b2.mu)
    np.testing.assert_array_equal(b.sigma, b2.sigma)
    assert b.cfg == b2.cfg
    _, d1, o1 = D.evaluate(b)
    _, d2, o2 = D.evaluate(b2)
    np.testing.assert_array_equal(d1.weights, d2.weights)
    assert o1 == o2 and (d1.status, d1.portfolio) == (d2.status, d2.portfolio)


def test_old_setup_without_lever_fields_loads():
    s = D.Setup(1e9, "Cân bằng", 3.0, 0.2, 0.4)
    assert D.lever_dict(s) == dict.fromkeys(D.LEVERS)
    assert D.effective_levers(s)["tau"] == DEFAULTS["tau"]


def test_default_reject_cost_is_one_minus_theta_hi():
    from app.backtest.jev_backtest import load_thresholds
    assert D.lever_defaults("Cân bằng")["reject_cost"] == pytest.approx(1 - load_thresholds()[0]["theta_hi"])


def test_tau_to_zero_gives_pi_and_rebind_matches_rebuild(world):  # noqa: F811
    db, views, base, b = world
    assert b.view is not None
    mu0, _ = S.bl_posterior(b.inp, b.view, 1e-9)
    np.testing.assert_allclose(mu0, b.inp.pi, atol=1e-6)
    low = dataclasses.replace(base, tau=0.005)
    fast, full = D.rebind(b, base, low), D.build_bundle(db, low, views, date.today())
    np.testing.assert_array_equal(fast.mu, full.mu)
    np.testing.assert_array_equal(fast.sigma, full.sigma)
    assert fast.tau == full.tau == 0.005
    gap = lambda m: np.abs(m - b.inp.pi).max()
    assert gap(full.mu) < gap(b.mu)


def test_cvar_limit_relaxed_clears_r12_and_tight_triggers(world):  # noqa: F811
    _, _, base, b = world
    for lim, expect in ((0.5, False), (0.01, True)):
        b2 = D.rebind(b, base, dataclasses.replace(base, cvar_limit=lim))
        cands, _, _ = D.evaluate(b2)
        assert any(e.rule_id == "R12" for e in soft_warnings(cands, b2.ctx, b2.cfg)) is expect


def test_turnover_warn_override_reaches_cfg_not_rules_file(world):  # noqa: F811
    _, _, base, b = world
    b2 = D.rebind(b, base, dataclasses.replace(base, turnover_warn=0.05))
    b3 = D.rebind(b, base, dataclasses.replace(base, turnover_warn=1.0))
    cands, _, _ = D.evaluate(b2)
    assert any(e.rule_id == "R10" for e in soft_warnings(cands, b2.ctx, b2.cfg))
    assert not any(e.rule_id == "R10" for e in soft_warnings(cands, b3.ctx, b3.cfg))
    assert b.cfg["params"]["R10"]["turnover_warn"] == "auto"


def test_fee_up_raises_est_cost(world):  # noqa: F811
    _, _, base, b = world
    lo, hi = (D.evaluate(D.rebind(b, base, dataclasses.replace(base, fee_rate=f)))[0] for f in (0.001, 0.005))
    pairs = [(a.metrics["est_cost"], c.metrics["est_cost"]) for a, c in zip(lo, hi, strict=True) if a.name != "HOLD"]
    assert all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)


def test_reject_cost_large_means_fewer_inconclusive():
    base = {"theta_hi": 0.5, "theta_lo": 0.3, "theta_alert": 0.8}
    answers = ans(ac=0.6, pc=0.6)
    st = {}
    for d in (0.2, 0.5, 0.6):
        cfg = cfg_for()
        cfg["settings"]["jev"]["thresholds"] = JL.with_reject_cost(base, d)
        st[d] = run_gate(ctx_(), cands(), MockJev(answers), cfg).verdict.status
    assert st == {0.2: "INCONCLUSIVE", 0.5: "PASS", 0.6: "PASS"}
    assert JL.with_reject_cost(base, 0.2)["theta_hi"] == 0.8 and base["theta_hi"] == 0.5
    assert JL.with_reject_cost(base, 0.5)["theta_lo"] == 0.3


@pytest.mark.parametrize("k,v", [("tau", 0.0), ("tau", 0.5), ("reject_cost", 0.9), ("cvar_limit", 0.0), ("dd_limit", 2.0),
                                 ("turnover_warn", 0.0), ("fee_rate", 0.05)])
def test_check_setup_rejects_out_of_range_in_vietnamese(conn, k, v):  # noqa: F811
    import pandas as pd
    s = D.default_setup()
    new, errs = D.check_setup(s.capital, s.profile, s.risk_lambda, s.w_max, s.g_max, pd.DataFrame({"ticker": [], "shares": []}),
                              D.market_info(conn), levers={k: v})
    assert new is None and k in errs and "khoảng" in errs[k][0]


def test_api_422_out_of_range_and_old_body_ok(client):  # noqa: F811
    r = client.post("/api/setup/check", json=setup_body(tau=0.9))
    assert r.status_code == 200 and not r.json()["ok"] and "τ" in r.json()["errors"]["tau"][0]
    r = client.post("/api/recommendation/preview", json={"setup": setup_body(fee_rate=0.5)})
    assert r.status_code == 422 and "Phí" in r.text
    assert client.post("/api/recommendation/preview", json={"setup": setup_body(tau="abc")}).status_code == 422
    assert client.post("/api/recommendation/preview", json={"setup": setup_body()}).status_code == 200


def test_api_defaults_check_preview_and_whatif_carry_levers(client):  # noqa: F811
    d = client.get("/api/setup/defaults").json()
    assert set(d["levers"]["ranges"]) == set(D.LEVERS) and d["default"]["tau"] is None
    assert d["levers"]["defaults_by_profile"]["Thận trọng"]["cvar_limit"] == "auto"
    chk = client.post("/api/setup/check", json=setup_body(tau=0.05)).json()
    assert chk["ok"] and chk["setup"]["tau"] == 0.05
    p = client.post("/api/recommendation/preview", json={"setup": setup_body(tau=0.05)}).json()
    row = next(x for x in p["levers"] if x["key"] == "tau")
    assert row["custom"] and row["value_fmt"] == "0,050"
    assert not next(x for x in p["levers"] if x["key"] == "fee_rate")["custom"]
    w = client.post("/api/scenarios/whatif", json={"setup": setup_body(), "alt": {
        "profile": "Cân bằng", "risk_lambda": 3.0, "w_max": 0.2, "g_max": 0.4, "tau": 0.005}}).json()
    assert not w["same"] and any(c["label"].startswith("τ") for c in w["changed"])


def test_whatif_alt_equal_to_default_is_same_and_unknown_profile_reports_error(client):  # noqa: F811
    alt = {"profile": "Cân bằng", "risk_lambda": 3.0, "w_max": 0.2, "g_max": 0.4}
    w = client.post("/api/scenarios/whatif", json={"setup": setup_body(), "alt": {**alt, "tau": None, "fee_rate": None}}).json()
    assert w["same"] is True
    r = client.post("/api/scenarios/whatif", json={"setup": setup_body(), "alt": {**alt, "profile": "Không có"}})
    assert r.status_code < 500


def test_reject_kwargs_only_when_set():
    s = D.default_setup()
    assert JL.reject_kwargs(s) == {} and JL.reject_kwargs(dataclasses.replace(s, reject_cost=0.3)) == {"reject_cost": 0.3}
