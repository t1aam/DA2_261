"""State v4 không phán quyết, chọn T bằng code, binning, lưới θ có ràng buộc độ phủ, cổng 3 kết cục, lỗi → hệ luật, v1–v3 giữ nguyên.
Chỉ MockJev + DB tạm (không gọi Jev thật)."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from app.backtest import jev_backtest as JB
from app.backtest import jev_eval as JE
from app.backtest import jev_v4_report as JV4
from app.config import load_questions, load_rules, load_settings
from app.dss.decision import calibration as C
from app.dss.decision.jev_gate import run_gate
from app.dss.decision.trade_gate import choose_target, judge_v4
from app.dss.monitoring.jev_client import JevResult, MockJev
from app.dss.monitoring.state_builder import build_questions, build_state_v4
from app.dss.rules.engine import apply_hard_rules, make_cfg, soft_warnings
from tests.test_jev_client import conn  # noqa: F401
from tests.test_judge import WEIGHTS, ans, cands, ctx_

TH = {"theta_hi": 0.6, "theta_lo": 0.3}


def cfg_v4(mode="ENFORCE", **th):
    s = copy.deepcopy(load_settings())
    s["jev"].update(mode=mode, blend="hard", questions_version="v4")
    s["jev"]["thresholds"] = {**s["jev"]["thresholds"], **TH, **th}
    return make_cfg(s, load_rules())


def a4(p):
    return {"Q_TRADE": {"type": "noul", "noul": p}}


def run(p_or_client, ctx=None, cs=None, mode="ENFORCE", **th):
    cl = p_or_client if isinstance(p_or_client, MockJev) else MockJev(a4(p_or_client))
    return run_gate(ctx or ctx_(), cs or cands(), cl, cfg_v4(mode, **th)), cl


def test_state_v4_facts_only_no_verdict_no_eu():
    cs, ctx = cands(), ctx_()
    apply_hard_rules(cs, ctx)
    st = build_state_v4(ctx, cs, soft_warnings(cs, ctx), "BALANCED", market_regime={"vn30_vol20": 0.2},
                        forecast_quality={"rolling_hit_rate": 0.55}, views={"x": 1}, anonymous=True, cost_k=8)
    txt = json.dumps(st, ensure_ascii=False)
    assert set(st["candidates"]) == {"HOLD", "BALANCED"} and st["target"] == "BALANCED"
    assert set(st["candidates"]["HOLD"]) == {"exp_ret_h", "vol_h", "est_cost", "turnover", "cvar95_param", "n_names"}
    assert st["investor"] == {"lambda": 3.0, "cost_amortization_k": 8} and "session" not in st and "views" not in st
    for bad in ("expected_utility", "ranking", "statements", "decision_facts", "policy", "cao nhất", "dương", "không dương", "có/không"):
        assert bad not in txt
    assert st["forecast_quality"]["rolling_hit_rate"] == 0.55 and st["market_regime"]["vn30_vol20"] == 0.2


def test_questions_v4_single_noul_true_false():
    q = load_questions("v4")["questions"]
    assert list(q) == ["Q_TRADE"] and q["Q_TRADE"]["type"] == "noul" and set(q["Q_TRADE"]["criteria"]) == {"true", "false"}
    assert "policy" not in json.dumps(q).lower() and build_questions(list(WEIGHTS), version="v4") == q


@pytest.mark.parametrize("feas,rule,want", [
    (["HOLD", "MIN_VAR", "BALANCED"], "MIN_VAR", "MIN_VAR"),
    (["HOLD", "MIN_VAR", "BALANCED"], "HOLD", "BALANCED"),
    (["HOLD", "MIN_VAR", "GROWTH"], "HOLD", "MIN_VAR"),
    (["HOLD"], "HOLD", None),
    (["BALANCED"], "BALANCED", None),
])
def test_choose_target(feas, rule, want):
    assert choose_target(set(feas), rule) == want


def test_hold_infeasible_not_asked_rules_decide():
    empty = ctx_(shares=np.zeros(5), cash=100e6)
    cs = cands()
    cs[0].weights = np.zeros(5)
    d, cl = run(0.9, empty, cs)
    assert cl.calls == [] and d.source == "RULES" and d.portfolio == "BALANCED" and d.verdict.status == "INCONCLUSIVE"


def test_fit_bins_small_bin_gets_base_rate():
    p = [0.1] * 12 + [0.5] * 9 + [0.9] * 10
    y = [0] * 12 + [1] * 9 + [1] * 5 + [0] * 5
    f = C.fit_bins(p, y)
    assert f["n"] == [12, 9, 10] and f["base_rate"] == pytest.approx(14 / 31)
    assert f["p"] == [0.0, pytest.approx(14 / 31), 0.5]
    assert [C.apply_bins(x, f) for x in (0.0, 0.299, 0.3, 0.699, 0.7, 1.0)] == [0.0, 0.0, f["p"][1], f["p"][1], 0.5, 0.5]
    assert C.apply_bins(0.42, None) == 0.42 and C.fit_bins([], []) is None


def rec(p, y, in_sample=True, target="BALANCED", rule="BALANCED", **kw):
    U = {"HOLD": 0.0, target: 0.02 if y else -0.02}
    return {"status": "INCONCLUSIVE", "portfolio": rule, "rule_portfolio": rule, "target": target, "in_sample": in_sample,
            "answers": a4(p) if p is not None else None, "U": U, "label_trade": y, "argmax_eu": "HOLD", **kw}


def mixed(n_dec, n=100):
    """n_dec mốc quyết đoán (một nửa p=0,1/y=0, một nửa p=0,9/y=1) + mốc giữa p=0,5 (tần suất y ≈ 0,5)."""
    return ([rec(0.1, 0) for _ in range(n_dec // 2)] + [rec(0.9, 1) for _ in range(n_dec // 2)]
            + [rec(0.5, i % 2) for i in range(n - n_dec)])


def test_calibrate_trade_picks_cell_with_coverage_and_admits():
    cal = JE.calibrate_trade(mixed(40))
    assert len(cal["grid"]) == 9 and cal["constraint_met"] and cal["v4_admitted"]
    assert cal["thresholds"] == {"theta_hi": 0.6, "theta_lo": 0.2} and cal["v4_bins"]["n"] == [20, 60, 20]
    assert all(r["coverage"] == pytest.approx(0.4) for r in cal["grid"])


def test_calibrate_trade_coverage_below_30_never_accepts():
    cal = JE.calibrate_trade(mixed(26))
    assert not cal["constraint_met"] and cal["thresholds"] == {"theta_hi": None, "theta_lo": None} and not cal["v4_admitted"]
    th = {**cal["thresholds"], "v4_bins": cal["v4_bins"], "v4_admitted": cal["v4_admitted"]}
    assert JE.trade_metrics(mixed(26), th)["rate_PASS"] == 0.0


def test_calibrate_trade_ignores_out_of_sample():
    r = mixed(40) + [rec(0.9, 0, in_sample=False) for _ in range(50)]
    assert JE.calibrate_trade(r)["n_moc"] == 100


def test_trade_metrics_oos_baselines_and_binary_scores():
    cal = JE.calibrate_trade(mixed(40))
    th = {**cal["thresholds"], "v4_bins": cal["v4_bins"], "v4_admitted": True}
    m = JE.trade_metrics(mixed(40), th)
    assert m["coverage"] == pytest.approx(0.4) and m["value_added_vs_rules"] > 0 and m["u_accepted"] > m["u_rules_accepted"]
    assert m["auc"] > 0.5 and m["brier"] < m["brier_base"] and 0 <= m["ece"] <= 0.1
    assert m["u_hold"] == 0.0 and m["u_random"] == pytest.approx(0.5 * (0.0 + m["u_trade"])) and m["u_argmax_eu"] == 0.0


def test_gate_three_outcomes_enforce():
    d, cl = run(0.9)
    assert (d.status, d.source, d.portfolio, d.action) == ("PASS", "JEV", "BALANCED", "REBALANCE") and len(cl.calls) == 1
    state, qs = cl.calls[0]
    assert state["target"] == "BALANCED" and list(qs) == ["Q_TRADE"]
    d, _ = run(0.1)
    assert (d.status, d.source, d.portfolio) == ("PASS", "JEV", "HOLD") and np.allclose(d.weights, WEIGHTS["HOLD"])
    d, _ = run(0.5)
    assert (d.status, d.source, d.portfolio, d.needs_review) == ("INCONCLUSIVE", "RULES", "BALANCED", True)


def test_gate_target_when_rules_hold():
    cs = cands(**{n: {"exp_ret_h": 0.0} for n in ("MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH")})
    d, cl = run(0.9, cs=cs)
    assert cl.calls[0][0]["target"] == "BALANCED" and d.portfolio == "BALANCED" and d.rule_portfolio == "HOLD"


def test_gate_shadow_applies_rules_but_records_verdict():
    d, _ = run(0.1, mode="SHADOW")
    assert d.source == "RULES" and d.portfolio == "BALANCED" and d.verdict.status == "PASS" and d.verdict.portfolio == "HOLD"


def test_gate_error_is_unavailable_then_rules_never_p0():
    d, _ = run(MockJev(fail="timeout"))
    assert (d.status, d.source, d.portfolio) == ("JEV_UNAVAILABLE", "RULES", "BALANCED")
    for bad in (a4(1.5), {"Q_TRADE": {"type": "choice", "choice": "true"}}, {}):
        d, _ = run(MockJev(bad))
        assert (d.status, d.source) == ("JEV_UNAVAILABLE", "RULES")
    assert judge_v4(None, "BALANCED", TH).status == "JEV_UNAVAILABLE"


def test_gate_no_authority_or_no_thresholds_is_inconclusive():
    ok = JevResult("OK", a4(0.99))
    assert judge_v4(ok, "BALANCED", {**TH, "v4_admitted": False}).status == "INCONCLUSIVE"
    assert judge_v4(ok, "BALANCED", {"theta_hi": None, "theta_lo": None}).status == "INCONCLUSIVE"
    assert judge_v4(ok, "BALANCED", {**TH, "v4_admitted": True}).status == "PASS"


def test_gate_uses_calibrated_p():
    th = {**TH, "v4_bins": {"edges": [0.3, 0.7], "p": [0.1, 0.5, 0.2], "n": [20, 20, 20], "base_rate": 0.3}}
    v = judge_v4(JevResult("OK", a4(0.95)), "BALANCED", th)
    assert (v.status, v.portfolio) == ("PASS", "HOLD")
    assert judge_v4(JevResult("OK", a4(0.5)), "BALANCED", th).status == "INCONCLUSIVE"


def test_v3_path_unchanged():
    s = copy.deepcopy(load_settings())
    assert s["jev"]["questions_version"] == "v3"
    assert {"Q_ACTION", "Q_PORTFOLIO", "Q_RISK", "Q_ALERT", "Q_VIEW_TRUST"} == set(build_questions(list(WEIGHTS), version="v3"))
    cl = MockJev(ans())
    d = run_gate(ctx_(), cands(), cl, make_cfg({**s, "jev": {**s["jev"], "mode": "ENFORCE"}}, load_rules()))
    assert d.source == "JEV" and "Q_ACTION" in cl.calls[0][1] and "target" not in cl.calls[0][0]


def test_split_calls_accepts_v4_main_answer():
    out = JB.split_calls([("2020-01-02", json.dumps(a4(0.7)))])
    assert out[next(iter(out))]["main"] == a4(0.7)


def test_holm():
    assert JV4.holm([0.01, 0.04]) == [0.02, 0.04] and JV4.holm([0.04, None])[1] is None


def test_report_writes_all_k_with_verdicts(conn, tmp_path):  # noqa: F811
    base = mixed(40)
    recs = [*base, *({**r, "in_sample": False} for r in base)]
    cal = JE.calibrate_trade(recs)
    th = {**cal["thresholds"], "v4_bins": cal["v4_bins"], "v4_admitted": cal["v4_admitted"]}
    for rid in ("jevS_t_R_shadow", "jevS_t_R_B4_shadow", "jevE_t_J", "jevE_t_J_B4"):
        JB.save_records(conn, rid, [{**r, "strategy": "x", "date": str((pd.Timestamp("2015-01-01") + pd.Timedelta(days=i)).date())}
                                    for i, r in enumerate(recs)])
    txt = JV4.build(conn, "t", th, cal, tmp_path / "r.md").read_text(encoding="utf-8")
    assert all(f"| K{i} | **" in txt for i in range(1, 7)) and "ĐẠT" in txt and "argmax E[U]" in txt
