"""JevClient qua API chat (OpenRouter /api/v1/chat/completions, structured output). Không dùng mạng thật."""
import json

import httpx
import pytest

from app.config import load_settings
from app.dss.monitoring import jev_client as J
from app.dss.monitoring.state_builder import build_questions
from tests.test_jev_client import KEY, QUESTIONS, STATE, conn, rows  # noqa: F401


@pytest.fixture(autouse=True)
def _chat(monkeypatch):
    monkeypatch.setenv("DSS_JEV_API", "chat")
    monkeypatch.setattr(J.JevClient, "_not_jev", lambda self: False)


def answers_for(questions):
    out = {}
    for k, q in questions.items():
        if q["type"] == "choice":
            crit = list(q["criteria"])
            out[k] = {"type": "choice", "choice": crit[0], "confidence": 0.7, "probabilities": {c: 1 / len(crit) for c in crit}}
        else:
            out[k] = {"type": q["type"], q["type"]: 0.3}
    return out


class ChatServer:
    """Máy chủ giả trả phản hồi kiểu chat completions; `content` callable(questions) → chuỗi nội dung."""

    def __init__(self, content=None, cost=0.0003, model="typesafe/jev-1.14-20261101", status=200):
        self.content, self.cost, self.model, self.status, self.requests = content, cost, model, status, []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "x"}})
        qs = json.loads(body["messages"][1]["content"])["questions"]
        text = self.content(qs) if self.content else json.dumps(answers_for(qs))
        usage = {"prompt_tokens": 900, "completion_tokens": 60}
        if self.cost is not None:
            usage["cost"] = self.cost
        return httpx.Response(200, json={"id": "gen-1", "model": self.model, "usage": usage,
                                         "choices": [{"message": {"role": "assistant", "content": text}}]})


def client(conn, srv, **kw):  # noqa: F811
    return J.JevClient(conn, load_settings(), api_key=KEY, budget_usd=1.0, transport=httpx.MockTransport(srv),
                       sleep=lambda s: None, **kw)


def test_settings_default_is_decisions_pinned_jev(monkeypatch):
    """Cấu hình mặc định là Decisions API + `typesafe/jev-1.14` (không còn chat/deepseek, không router)."""
    monkeypatch.delenv("DSS_JEV_API")
    j = load_settings()["jev"]
    assert j["api"] == "decisions" and j["base_url"].endswith("/api/alpha/decisions")
    assert j["model"] == "typesafe/jev-1.14" and "router" not in j["model"]


def test_request_has_schema_state_and_no_key(conn):  # noqa: F811
    srv = ChatServer()
    res = client(conn, srv).ask(STATE, QUESTIONS)
    assert res.status == "OK", res.reason
    b = srv.requests[0]
    assert b["model"] == load_settings()["jev"]["model"]
    sch = b["response_format"]["json_schema"]
    assert sch["strict"] is True and set(sch["schema"]["required"]) == set(QUESTIONS)
    user = json.loads(b["messages"][1]["content"])
    assert user["state"] == STATE and user["questions"] == QUESTIONS
    assert KEY not in json.dumps(b)


def test_answers_usage_cost_and_routed_model_recorded(conn):  # noqa: F811
    res = client(conn, ChatServer()).ask(STATE, QUESTIONS)
    assert res.status == "OK" and res.model == "typesafe/jev-1.14-20261101"
    assert res.usage["input_tokens"] == 900 and res.usage["output_tokens"] == 60
    assert rows(conn)[-1] == ("OK", False, pytest.approx(0.0003), "typesafe/jev-1.14-20261101")


def test_real_question_set_schema_matches_validator(conn):  # noqa: F811
    qs = build_questions(["HOLD", "MIN_VAR", "BALANCED"])
    sch = J.answer_schema(qs)
    assert set(sch["properties"]["Q_PORTFOLIO"]["properties"]["choice"]["enum"]) == {"MIN_VAR", "BALANCED"}
    J.validate_answers(answers_for(qs), qs)
    assert client(conn, ChatServer()).ask(STATE, qs).status == "OK"


def test_code_fenced_json_is_accepted(conn):  # noqa: F811
    srv = ChatServer(content=lambda qs: "```json\n" + json.dumps(answers_for(qs)) + "\n```")
    assert client(conn, srv).ask(STATE, QUESTIONS).status == "OK"


@pytest.mark.parametrize("content", [lambda qs: "không phải JSON", lambda qs: json.dumps({"Q_ACTION": {"type": "choice", "choice": "SELL"}})])
def test_bad_content_is_unavailable_but_cost_counted(conn, content):  # noqa: F811
    res = client(conn, ChatServer(content=content)).ask(STATE, QUESTIONS)
    assert res.status == "JEV_UNAVAILABLE" and res.reason == "bad_schema"
    st, _hit, usd, _ = rows(conn)[-1]
    assert st == "JEV_UNAVAILABLE" and usd == pytest.approx(0.0003)


def test_missing_cost_stops_further_calls(conn):  # noqa: F811
    srv = ChatServer(cost=None)
    cl = client(conn, srv)
    assert cl.ask(STATE, QUESTIONS).status == "JEV_UNAVAILABLE"
    assert cl.ask({**STATE, "x": 2}, QUESTIONS).reason == "cost_unknown" and len(srv.requests) == 1


def test_http_error_and_cache_hit(conn):  # noqa: F811
    assert client(conn, ChatServer(status=400)).ask(STATE, QUESTIONS).reason == "http_400"
    srv = ChatServer()
    cl = client(conn, srv)
    assert cl.ask(STATE, QUESTIONS).status == "OK" and cl.ask(STATE, QUESTIONS).cache_hit and len(srv.requests) == 1


def test_key_echo_in_content_is_rejected(conn):  # noqa: F811
    def echo(qs):
        a = answers_for(qs)
        a["Q_ACTION"]["note"] = KEY
        return json.dumps(a)
    res = client(conn, ChatServer(content=echo)).ask(STATE, QUESTIONS)
    assert res.status == "JEV_UNAVAILABLE"
    assert KEY not in json.dumps(conn.execute("SELECT * FROM dss.jev_calls").fetchall(), default=str)
