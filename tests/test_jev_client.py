"""JevClient: lỗi → JEV_UNAVAILABLE, cache, ngân sách, không lộ khoá. Không dùng mạng thật (httpx.MockTransport)."""
import json
import logging

import httpx
import numpy as np
import pytest

from app.config import load_settings
from app.db import engine, migrate
from app.dss.decision.jev_gate import run_gate
from app.dss.monitoring.jev_client import JevClient
from tests.test_judge import WEIGHTS, cands, cfg_for
from tests.test_rules import ctx_

KEY = "sk-or-v1-SECRETKEY-1234567890"
STATE = {"session": "2026-11-13", "x": 1}
QUESTIONS = {
    "Q_ACTION": {"type": "choice", "instructions": "?", "criteria": {"HOLD": "h", "REBALANCE": "r"}},
    "Q_ALERT": {"type": "noul", "instructions": "?", "criteria": {"true": "t", "false": "f"}},
    "Q_RISK": {"type": "score", "instructions": "?", "criteria": ["a", "b"]},
}


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "t.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def good_body(questions, cost=0.00002, model="typesafe/jev-1.14-20260917"):
    answers = {}
    for k, q in questions.items():
        if q["type"] == "choice":
            answers[k] = {"type": "choice", "choice": list(q["criteria"])[-1], "confidence": 0.9}
        elif q["type"] == "noul":
            answers[k] = {"type": "noul", "noul": 0.2}
        else:
            answers[k] = {"type": "score", "score": 1.0}
    usage = {"input_tokens": 100, "output_tokens": 10}
    if cost is not None:
        usage["cost"] = cost
    return {"answers": answers, "model": model, "usage": usage}


class Server:
    """Handler đếm request; `script` là list phản hồi (callable(request) hoặc httpx.Response / ngoại lệ)."""

    def __init__(self, *script, cost=0.00002):
        self.script, self.n, self.cost, self.requests = list(script), 0, cost, []

    def __call__(self, request):
        self.n += 1
        self.requests.append(request)
        step = self.script[min(self.n - 1, len(self.script) - 1)] if self.script else None
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(request)
        if step is not None:
            return step
        return httpx.Response(200, json=good_body(json.loads(request.content)["questions"], self.cost))


def client(conn, server, key=KEY, budget_usd=1.0, **kw):
    return JevClient(conn, load_settings(), api_key=key, transport=httpx.MockTransport(server),
                     sleep=lambda s: None, budget_usd=budget_usd, **kw)


def rows(conn):
    return conn.execute("SELECT status, cache_hit, usd, model_version FROM dss.jev_calls ORDER BY rowid").fetchall()


def test_success_writes_usage_and_dated_model(conn):
    srv = Server()
    r = client(conn, srv).ask(STATE, QUESTIONS, run_id="r1")
    assert r.status == "OK" and not r.cache_hit and r.usage["input_tokens"] == 100
    assert srv.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert rows(conn) == [("OK", False, pytest.approx(0.00002), "typesafe/jev-1.14-20260917")]


def test_optional_fields_absent_still_ok(conn):
    def noconf(request):
        b = good_body(json.loads(request.content)["questions"])
        del b["answers"]["Q_ACTION"]["confidence"]
        return httpx.Response(200, json=b)
    r = client(conn, Server(noconf)).ask(STATE, QUESTIONS)
    assert r.status == "OK" and "confidence" not in r.answers["Q_ACTION"]
    assert rows(conn)[0][2] == 0.00002


def test_cache_hit_makes_no_request(conn):
    srv = Server()
    c = client(conn, srv)
    first = c.ask(STATE, QUESTIONS)
    second = c.ask(STATE, QUESTIONS)
    assert srv.n == 1 and second.cache_hit and second.answers == first.answers
    assert [r[1] for r in rows(conn)] == [False, True]
    client(conn, srv, key=None).ask(STATE, QUESTIONS)
    assert srv.n == 1
    c.ask({**STATE, "x": 2}, QUESTIONS)
    assert srv.n == 2


def test_cache_key_covers_model_and_questions(conn):
    srv = Server()
    c = client(conn, srv)
    c.ask(STATE, QUESTIONS)
    q2 = json.loads(json.dumps(QUESTIONS))
    q2["Q_ALERT"]["instructions"] = "khác"
    c.ask(STATE, q2)
    assert srv.n == 2


FAILURES = {
    "timeout": lambda: Server(httpx.ReadTimeout("t")),
    "401": lambda: Server(httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}})),
    "429": lambda: Server(httpx.Response(429, json={})),
    "500": lambda: Server(httpx.Response(500, text="boom")),
    "400": lambda: Server(httpx.Response(400, json={})),
    "bad_json": lambda: Server(httpx.Response(200, text="not json")),
    "not_object": lambda: Server(httpx.Response(200, json=[1, 2])),
    "no_answers": lambda: Server(httpx.Response(200, json={"model": "m", "usage": {"input_tokens": 1, "output_tokens": 1}})),
    "missing_question": lambda: Server(httpx.Response(200, json={"model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 1}})),
    "no_usage": lambda: Server(httpx.Response(200, json={"model": "m", "answers": good_body(QUESTIONS)["answers"]})),
    "unknown_choice": lambda: Server(httpx.Response(200, json={**good_body(QUESTIONS), "answers": {
        **good_body(QUESTIONS)["answers"], "Q_ACTION": {"type": "choice", "choice": "NOPE"}}})),
    "connect": lambda: Server(httpx.ConnectError("c")),
    "other": lambda: Server(RuntimeError(f"leak {KEY}")),
}


@pytest.mark.parametrize("name", FAILURES)
def test_failures_are_unavailable_never_raise(conn, name):
    r = client(conn, FAILURES[name]()).ask(STATE, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.answers is None and r.reason
    want = "COST_UNKNOWN" if name in ("no_answers", "missing_question", "no_usage") else "JEV_UNAVAILABLE"
    assert [x[0] for x in rows(conn)] == [want]


def test_missing_key_no_request(conn):
    srv = Server()
    r = client(conn, srv, key=None).ask(STATE, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.reason == "no_key" and srv.n == 0


def test_missing_key_from_env_absent(conn, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    srv = Server()
    c = JevClient(conn, load_settings(), transport=httpx.MockTransport(srv), sleep=lambda s: None)
    assert c.ask(STATE, QUESTIONS).status == "JEV_UNAVAILABLE" and srv.n == 0


def test_no_budget_blocks_calls(conn, monkeypatch):
    """Không đặt ngân sách (tham số lẫn JEV_BUDGET_USD) → chặn gọi, không còn 'không giới hạn'."""
    monkeypatch.delenv("JEV_BUDGET_USD", raising=False)
    srv = Server()
    r = client(conn, srv, budget_usd=None).ask(STATE, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.reason == "no_budget" and srv.n == 0
    assert rows(conn)[-1][0] == "BUDGET_EXCEEDED"


def test_missing_cost_is_unavailable_and_stops_further_calls(conn):
    """Phản hồi thiếu usage.cost → JEV_UNAVAILABLE (COST_UNKNOWN), mọi lần gọi sau bị chặn."""
    def no_cost(request):
        b = good_body(json.loads(request.content)["questions"], cost=None)
        b["usage"].pop("cost", None)
        return httpx.Response(200, json=b)
    srv = Server(no_cost)
    c = client(conn, srv)
    r = c.ask({"a": 1}, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.reason == "no_cost" and srv.n == 1
    assert rows(conn)[-1][0] == "COST_UNKNOWN"
    r2 = c.ask({"a": 2}, QUESTIONS)
    assert r2.reason == "cost_unknown" and srv.n == 1


def test_retry_policy(conn):
    srv = Server(httpx.Response(429, json={}))
    client(conn, srv).ask(STATE, QUESTIONS)
    assert srv.n == load_settings()["jev"]["max_retries"] + 1
    srv = Server(httpx.Response(401, json={}))
    client(conn, srv).ask({"a": 1}, QUESTIONS)
    assert srv.n == 1
    srv = Server(httpx.Response(503, text="x"), None)
    assert client(conn, srv).ask({"a": 2}, QUESTIONS).status == "OK" and srv.n == 2


def test_budget_exceeded_stops_calls(conn):
    srv = Server(cost=0.00002)
    c = client(conn, srv, budget_usd=0.00003)
    assert c.ask({"a": 1}, QUESTIONS).status == "OK"
    assert c.ask({"a": 2}, QUESTIONS).status == "OK"
    n = srv.n
    r = c.ask({"a": 3}, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE" and r.reason == "budget" and srv.n == n
    assert rows(conn)[-1][0] == "BUDGET_EXCEEDED"
    assert c.ask({"a": 1}, QUESTIONS).cache_hit


def test_budget_from_env_and_cache_hits_not_counted(conn, monkeypatch):
    monkeypatch.setenv("JEV_BUDGET_USD", "0.00003")
    srv = Server(cost=0.00002)
    c = client(conn, srv, budget_usd=None)
    for _ in range(3):
        assert c.ask(STATE, QUESTIONS).status == "OK"
    assert srv.n == 1
    monkeypatch.setenv("JEV_BUDGET_USD", "abc")
    assert client(conn, srv, budget_usd=None).ask({"z": 1}, QUESTIONS).reason == "budget"


def test_api_key_never_leaks(conn, caplog):
    caplog.set_level(logging.DEBUG)
    results = []
    for name in ("401", "other", "timeout", "500"):
        results.append(client(conn, FAILURES[name]()).ask({"n": name}, QUESTIONS))
    results.append(client(conn, Server()).ask(STATE, QUESTIONS))
    assert KEY not in caplog.text
    for r in results:
        assert KEY not in repr(r)
    dump = json.dumps(conn.execute("SELECT * FROM dss.jev_calls").fetchall(), default=str)
    assert KEY not in dump and "SECRETKEY" not in dump
    assert "SECRETKEY" not in repr(client(conn, Server()))


@pytest.mark.parametrize("name", ["timeout", "401", "429", "500", "bad_json", "no_usage", "missing_question"])
def test_gate_falls_back_to_rules_on_any_jev_failure(conn, name):
    d = run_gate(ctx_(), cands(), client(conn, FAILURES[name]()), cfg_for("ENFORCE"))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    assert np.allclose(d.weights, WEIGHTS["BALANCED"])


def test_gate_no_key_and_budget_fall_back_to_rules(conn):
    d = run_gate(ctx_(), cands(), client(conn, Server(), key=None), cfg_for("ENFORCE"))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    d = run_gate(ctx_(), cands(), client(conn, Server(), budget_usd=0.0), cfg_for("ENFORCE"))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"


def test_gate_with_real_client_end_to_end(conn):
    """Server chọn khoá cuối của mỗi criteria: Q_ACTION=REVIEW (conf 0,9) → INCONCLUSIVE → hệ luật + cờ xem xét;
    noul 0,2 ≤ θ_lo nên có thêm 1 lần hỏi lại Q_PORTFOLIO."""
    srv = Server()
    d = run_gate(ctx_(), cands(), client(conn, srv), cfg_for("ENFORCE"))
    assert d.status == "INCONCLUSIVE" and d.source == "RULES" and d.needs_review and srv.n == 2
    assert np.allclose(d.weights, WEIGHTS["BALANCED"])
