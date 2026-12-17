"""Bộ kiểm cấu hình theo lý thuyết (check_settings), τ = H/T, hạn mức R12 suy từ điểm hiệu quả của hồ sơ."""
import copy

import numpy as np
import pytest

from app.config import check_settings, load_rules, load_settings
from app.dss.rules.engine import make_cfg, soft_warnings
from app.dss.types import Candidate
from app.models import strategies as S
from tests.test_rules import OK_W, ctx_, metrics
from tests.test_strategies import SECT, TICK, caps_frame, index_close, make_returns


def base():
    return copy.deepcopy(load_settings())


def test_real_config_passes():
    check_settings(base())


def _set(s, path, v):
    *head, last = path
    d = s
    for k in head:
        d = d[k]
    d[last] = v


@pytest.mark.parametrize("path,v,msg", [
    (("portfolio", "w_max"), 0.0, "w_max"),
    (("portfolio", "w_max"), 1.2, "w_max"),
    (("portfolio", "g_max"), -0.1, "g_max"),
    (("portfolio", "fee_rate"), -0.001, "fee_rate"),
    (("portfolio", "sell_tax"), 1.0, "sell_tax"),
    (("portfolio", "rebalance_every_h"), 0, "rebalance_every_h"),
    (("portfolio", "lookback_l"), 2.5, "lookback_l"),
    (("portfolio", "lot_size"), True, "lot_size"),
    (("portfolio", "tau_bl"), 0.0, "tau_bl"),
    (("portfolio", "tau_bl"), "tự", "tau_bl"),
    (("portfolio", "delta_mkt"), -3.0, "delta_mkt"),
    (("portfolio", "cost_amortization_k"), 0.5, "cost_amortization_k"),
    (("profiles", "Cân bằng", "lambda"), 0.0, "λ"),
    (("profiles", "Cân bằng", "g_max"), 1.5, "g_max"),
    (("profiles", "Cân bằng", "drawdown_limit"), 1.0, "drawdown_limit"),
    (("profiles", "Cân bằng", "cvar95_limit"), -0.05, "cvar95_limit"),
    (("candidates", "MIN_VAR", "theta"), 0.1, "MIN_VAR"),
    (("candidates", "MAX_RET", "theta"), 100.0, "MAX_RET"),
    (("candidates", "BALANCED", "profile"), "Không có", "không tồn tại"),
    (("views", "skill_alpha"), 0.5, "skill_alpha"),
    (("views", "label_shift"), 99, "label_shift"),
])
def test_each_violation_rejected(path, v, msg):
    s = base()
    _set(s, path, v)
    with pytest.raises(ValueError, match=msg):
        check_settings(s)


def test_profile_limits_must_be_monotone_in_lambda():
    """Hồ sơ ngại rủi ro hơn (λ lớn hơn) không được có hạn mức drawdown/CVaR lỏng hơn."""
    s = base()
    s["profiles"]["Thận trọng"]["drawdown_limit"] = 0.25
    s["profiles"]["Tăng trưởng"]["drawdown_limit"] = 0.20
    with pytest.raises(ValueError, match="drawdown_limit phải không giảm"):
        check_settings(s)
    s = base()
    for k, v in {"Thận trọng": 0.10, "Cân bằng": 0.08, "Tăng trưởng": 0.06}.items():
        s["profiles"][k]["cvar95_limit"] = v
    with pytest.raises(ValueError, match="cvar95_limit phải không giảm"):
        check_settings(s)
    s = base()
    for k, v in {"Thận trọng": 0.06, "Cân bằng": 0.08, "Tăng trưởng": 0.10}.items():
        s["profiles"][k]["cvar95_limit"] = v
    check_settings(s)


def test_jev_thresholds_order():
    s = base()
    s["jev"]["thresholds"] = {"theta_hi": 0.4, "theta_lo": 0.6}
    with pytest.raises(ValueError, match="θ_lo ≤ θ_hi"):
        check_settings(s)


def test_all_violations_listed_together():
    s = base()
    s["portfolio"]["w_max"], s["portfolio"]["delta_mkt"] = 2.0, 0.0
    with pytest.raises(ValueError) as e:
        check_settings(s)
    assert "w_max" in str(e.value) and "delta_mkt" in str(e.value)


def _inp(st, n=300):
    return S.build_inputs(make_returns(n), index_close(n), caps_frame(), TICK, set(TICK), st)


def test_build_inputs_records_sample_length():
    st = base()
    assert _inp(st, 300).n_obs == 300 and _inp(st, 400).n_obs == 400


def test_tau_auto_is_h_over_t_and_number_overrides():
    st = base()
    assert st["portfolio"]["tau_bl"] == "auto"
    H = st["portfolio"]["rebalance_every_h"]
    inp = _inp(st)
    assert S.tau_of(inp, st) == pytest.approx(H / 300)
    assert S.tau_of(_inp(st, 400), st) < S.tau_of(inp, st)
    st["portfolio"]["tau_bl"] = 0.05
    assert S.tau_of(inp, st) == 0.05


def test_tau_auto_without_sample_falls_back_to_min_obs():
    st = base()
    inp = S.Inputs(**{**_inp(st).__dict__, "n_obs": 0})
    assert S.tau_of(inp, st) == pytest.approx(st["portfolio"]["rebalance_every_h"] / S.MIN_SIGMA_OBS)


@pytest.mark.parametrize("name", ["B3", "B6"])
def test_strategies_pass_tau_of_to_posterior(name, monkeypatch):
    st = base()
    inp = _inp(st)
    seen = []
    real = S.bl_posterior

    def spy(i, view, t, absolute=None):
        seen.append(t)
        return real(i, view, t, absolute)
    monkeypatch.setattr(S, "bl_posterior", spy)
    S.target_weights(name, inp, st, SECT)
    assert seen and all(t == pytest.approx(S.tau_of(inp, st)) for t in seen)


def test_no_view_posterior_uses_auto_tau():
    """Không view → Σ_BL = (1 + τ)Σ với τ = H/T."""
    st = base()
    inp = _inp(st)
    tau = S.tau_of(inp, st)
    mu, sig = S.bl_posterior(inp, None, tau)
    assert np.allclose(mu, inp.pi) and np.allclose(sig, (1 + tau) * inp.Sigma)


def _cands(cvar):
    return [Candidate(n, OK_W.copy(), metrics(cvar95_param=v)) for n, v in cvar.items()]


def r12(cs, profile="Cân bằng", cfg=None):
    return {e.candidate for e in soft_warnings(cs, ctx_(profile=profile), cfg) if e.rule_id == "R12"}


def test_r12_auto_flags_only_candidates_riskier_than_profile_point():
    cs = _cands({"MIN_VAR": 0.04, "CONSERVATIVE": 0.05, "BALANCED": 0.07, "GROWTH": 0.09, "MAX_RET": 0.12})
    assert r12(cs) == {"GROWTH", "MAX_RET"}
    assert r12(cs, "Thận trọng") == {"BALANCED", "GROWTH", "MAX_RET"}
    assert r12(cs, "Tăng trưởng") == {"MAX_RET"}


def test_r12_auto_message_names_reference():
    cs = _cands({"BALANCED": 0.07, "GROWTH": 0.09})
    e = next(e for e in soft_warnings(cs, ctx_()) if e.rule_id == "R12")
    assert "BALANCED" in e.message and "7.0%" in e.message


def test_r12_auto_skipped_when_profile_candidate_missing():
    cs = _cands({"MIN_VAR": 0.04, "GROWTH": 0.30})
    assert r12(cs) == set()


def test_r12_numeric_override_still_applies():
    s = base()
    for k, v in {"Thận trọng": 0.06, "Cân bằng": 0.08, "Tăng trưởng": 0.10}.items():
        s["profiles"][k]["cvar95_limit"] = v
    cfg = make_cfg(s, load_rules())
    cs = _cands({"BALANCED": 0.07, "GROWTH": 0.09})
    assert r12(cs, cfg=cfg) == {"GROWTH"}
    assert r12(_cands({"BALANCED": 0.085}), cfg=cfg) == {"BALANCED"}
