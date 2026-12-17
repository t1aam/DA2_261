"""Settings Jev thật, bộ câu hỏi v3 khớp nhãn chấm, decision_facts, hoán vị tất định, Judge dùng probabilities[choice]."""
import copy

import httpx
import numpy as np
import pytest

from app.backtest.jev_eval import make_labels
from app.config import load_questions, load_settings
from app.dss.decision.judge import judge
from app.dss.monitoring.jev_client import JevResult, state_hash
from app.dss.monitoring.state_builder import build_questions, build_state, decision_facts
from app.dss.types import Candidate
from tests.test_jev_client import KEY, QUESTIONS, STATE, Server, conn, good_body  # noqa: F401
from tests.test_judge import WEIGHTS, ans, cands, ctx_
from tests.test_rules import metrics

TH = {"theta_hi": 0.5, "theta_lo": 0.3, "theta_alert": 0.5}


def test_settings_jev_real():
    j = load_settings()["jev"]
    assert (j["api"], j["model"], j["questions_version"], j["timeout_s"]) == (
        "decisions", "typesafe/jev-1.14", "v3", 30)
    assert j["base_url"] == "https://openrouter.ai/api/alpha/decisions" and j["mode"] == "OFF"


def test_v3_criteria_match_label_sets():
    q = load_questions("v3")["questions"]
    assert set(q["Q_ACTION"]["criteria"]) == {"HOLD", "REDUCE_RISK", "REBALANCE", "REVIEW"}
    assert set(q["Q_PORTFOLIO"]["criteria"]) == {"MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH", "MAX_RET"}
    U = {"HOLD": 0.0, "MIN_VAR": 0.02, "CONSERVATIVE": 0.01, "BALANCED": -0.01, "GROWTH": 0.0, "MAX_RET": 0.0}
    pf, act = make_labels(U, dict.fromkeys(U, True))
    assert pf in q["Q_PORTFOLIO"]["criteria"] and act in q["Q_ACTION"]["criteria"]


def test_decision_facts_exact():
    cs = [Candidate("HOLD", WEIGHTS["HOLD"], metrics(exp_ret_h=0.01, vol_h=0.05, est_cost=0.0), True),
          Candidate("MIN_VAR", WEIGHTS["MIN_VAR"], metrics(exp_ret_h=0.005, vol_h=0.02, est_cost=0.002), True),
          Candidate("BALANCED", WEIGHTS["BALANCED"], metrics(exp_ret_h=0.02, vol_h=0.04, est_cost=0.002), True),
          Candidate("GROWTH", WEIGHTS["GROWTH"], metrics(exp_ret_h=0.05, vol_h=0.06), False)]
    f = decision_facts(cs, 3.0, {"rolling_hit_rate": 0.45})
    eu = f["expected_utility"]
    assert set(eu) == {"HOLD", "MIN_VAR", "BALANCED"}
    assert np.isclose(eu["HOLD"], 0.01 - 1.5 * 0.05 ** 2)
    assert np.isclose(eu["MIN_VAR"], 0.005 - 0.002 - 1.5 * 0.02 ** 2)
    assert np.isclose(eu["BALANCED"], 0.02 - 0.002 - 1.5 * 0.04 ** 2)
    assert f["ranking"] == ["BALANCED", "HOLD", "MIN_VAR"]
    st = f["statements"]
    assert "U kỳ vọng cao nhất theo mô hình: BALANCED" in st
    assert "U kỳ vọng(BALANCED) − U kỳ vọng(HOLD) = +0,9%: dương" in st
    assert "σ(MIN_VAR) ≤ σ(danh mục hiện tại): có" in st
    assert "tỷ lệ đúng chiều gần đây so với 50%: thấp hơn" in st


def _state(version, **kw):
    cs = cands()
    for c in cs:
        c.passed_hard_rules = True
    return build_state(ctx_(), cs, [], version=version, anonymous=True, **kw)


def test_v3_adds_facts_anonymous_and_v1_v2_unchanged():
    s3 = _state("v3")
    assert "decision_facts" in s3 and "session" not in s3
    assert not any(t in str(s3["decision_facts"]) for t in ("AAA", "2026"))
    s1 = _state(None)
    assert "decision_facts" not in s1 and _state("v1") == s1 and _state("v2") == s1
    assert {k: v for k, v in s3.items() if k != "decision_facts"} == s1


def test_rotation_deterministic_and_state_dependent():
    s = _state("v3")
    names = list(WEIGHTS)
    q1, q2 = build_questions(names, version="v3", state=s), build_questions(names, version="v3", state=s)
    assert q1 == q2 and state_hash("m", s, q1) == state_hash("m", s, q2)
    assert set(q1["Q_PORTFOLIO"]["criteria"]) == {"MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH"}
    orders = {tuple(build_questions(names, version="v3", state={**s, "k": i})["Q_PORTFOLIO"]["criteria"]) for i in range(30)}
    assert len(orders) > 1
    assert build_questions(names, version="v1") == build_questions(names, version="v1", state=s)


def test_judge_uses_probabilities_not_confidence():
    cs = cands()
    for c in cs:
        c.passed_hard_rules = True
    probs = {"MIN_VAR": 0.1, "CONSERVATIVE": 0.1, "BALANCED": 0.2, "GROWTH": 0.6}
    a = ans(ac=0.9, pc=0.99, probs=probs)
    a["Q_ACTION"]["probabilities"] = {"HOLD": 0.1, "REDUCE_RISK": 0.1, "REBALANCE": 0.7, "REVIEW": 0.1}
    v = judge(False, JevResult("OK", a), cs, TH)
    assert v.status == "INCONCLUSIVE"
    a["Q_PORTFOLIO"]["probabilities"]["BALANCED"] = 0.7
    assert judge(False, JevResult("OK", a), cs, TH).status == "PASS"
    b = copy.deepcopy(a)
    del b["Q_PORTFOLIO"]["probabilities"]
    assert judge(False, JevResult("OK", b), cs, TH).status == "INCONCLUSIVE"


def _client(conn, srv, **over):  # noqa: F811
    from app.dss.monitoring.jev_client import JevClient
    s = load_settings()
    s["jev"].update(over)
    return JevClient(conn, s, api_key=KEY, budget_usd=1.0, transport=httpx.MockTransport(srv), sleep=lambda x: None)


@pytest.mark.parametrize("over", [{"model": "deepseek/deepseek-v4.1-flash-1017"}, {"model": "typesafe/jev-router"},
                                  {"model": "deepseek/jev-1.14"}])
def test_guard_blocks_non_jev_without_network(conn, over):  # noqa: F811
    srv = Server()
    r = _client(conn, srv, **over).ask(STATE, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.reason == "model_not_jev" and srv.requests == []


def test_guard_blocks_chat_api(conn, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DSS_JEV_API", "chat")
    srv = Server()
    r = _client(conn, srv).ask(STATE, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.reason == "model_not_jev" and srv.requests == []


def test_guard_accepts_jev_and_checks_returned_model(conn):  # noqa: F811
    srv = Server()
    r = _client(conn, srv).ask(STATE, QUESTIONS)
    assert r.status == "OK" and r.model.startswith("typesafe/jev-") and len(srv.requests) == 1
    bad = Server(lambda req: httpx.Response(200, json=good_body(QUESTIONS, model="deepseek/deepseek-v4.1-flash-1017")))
    r = _client(conn, bad).ask({**STATE, "x": 2}, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.reason == "model_not_jev"
