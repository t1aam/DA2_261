""""Hỏi Jev (tham khảo)" trên trang Khuyến nghị — đúng chuỗi DSS-Jev ENFORCE với state ẩn danh, KHÔNG ghi quyết định/lệnh/phương án
(chỉ dss.jev_calls), θ đã hiệu chỉnh làm Judge rơi về hệ luật, cache, ngân sách; trang 5 Chuyên gia. API chat giả, không gọi mạng."""
import dataclasses
import json

import httpx
import pytest

from app.config import load_settings
from app.dss.monitoring import jev_client as J
from app.ui import data as D
from app.ui import jev_live as JL
from tests.test_assistant import conn, counts  # noqa: F401
from tests.test_jev_chat import ChatServer
from tests.test_ui import click, page

KEY = "sk-test-khong-that-123"
TH = {"theta_hi": 0.5, "theta_lo": 0.3, "theta_alert": 0.5}
FLAT = {**TH, "prob_calibration": {"action": {"eps": 100.0, "T": 20.0}}}


@pytest.fixture(autouse=True)
def _chat(monkeypatch):
    monkeypatch.setenv("DSS_JEV_API", "chat")
    monkeypatch.setattr(J.JevClient, "_not_jev", lambda self: False)


def bundle(conn):  # noqa: F811
    setup = dataclasses.replace(D.default_setup(), holdings=(("AAA", 100.0),))
    return D.build_bundle(conn, setup, D.load_live_views(conn)[1])


def client(conn, srv, budget=1.0):  # noqa: F811
    return J.JevClient(conn, load_settings(), api_key=KEY, budget_usd=budget, transport=httpx.MockTransport(srv), sleep=lambda s: None)


def test_ask_jev_enforce_chain_anonymous_state_no_decision_writes(conn):  # noqa: F811
    b = bundle(conn)
    before = counts(conn)
    srv = ChatServer(cost=0.002)
    jl = JL.ask_jev(conn, b, client=client(conn, srv), thresholds=TH)
    assert counts(conn) == before
    assert srv.requests and jl.calls and all(c["status"] == "OK" for c in jl.calls)
    assert jl.main is not None and "Q_ACTION" in jl.main
    assert jl.usd == pytest.approx(0.002 * len(srv.requests))
    state = json.loads(srv.requests[0]["messages"][1]["content"])["state"]
    assert "session" not in state and "capital_vnd" not in state["investor"]
    assert state["market_regime"].get("vn30_vol20") is not None
    assert all(isinstance(w, float) for w in state["holdings"]["weights"])
    v = jl.decision.verdict
    assert v is not None and v.status in ("PASS", "INCONCLUSIVE", "JEV_UNAVAILABLE")
    assert jl.rule_portfolio is not None and jl.thresholds == TH
    if jl.decision.source == "JEV":
        asked = set(json.loads(srv.requests[0]["messages"][1]["content"])["questions"]["Q_PORTFOLIO"]["criteria"]) | {"HOLD"}
        assert jl.decision.portfolio in asked


def test_calibrated_flat_action_falls_back_to_rules_and_cache_is_free(conn):  # noqa: F811
    b = bundle(conn)
    srv = ChatServer(cost=0.002)
    jl = JL.ask_jev(conn, b, client=client(conn, srv), thresholds=FLAT)
    assert jl.decision.verdict.status == "INCONCLUSIVE"
    assert jl.decision.source == "RULES" and jl.decision.portfolio == jl.rule_portfolio
    n = len(srv.requests)
    again = JL.ask_jev(conn, b, client=client(conn, srv), thresholds=FLAT)
    assert len(srv.requests) == n and again.usd == 0.0 and all(c["cache_hit"] for c in again.calls)


def test_unavailable_jev_shows_no_main_answer(conn):  # noqa: F811
    jl = JL.ask_jev(conn, bundle(conn), client=client(conn, ChatServer(status=500)), thresholds=TH)
    assert jl.main is None and jl.decision.verdict.status == "JEV_UNAVAILABLE" and jl.decision.source == "RULES"


def test_budget_status(conn):  # noqa: F811
    conn.execute("INSERT INTO dss.jev_calls (call_id, run_id, state_hash, status, usd, cache_hit) VALUES ('c1', 'x', 'h', 'OK', 0.4, FALSE)")
    assert JL.budget_status(conn, {})[:2] == (False, "no_key")
    assert JL.budget_status(conn, {J.ENV_KEY: KEY})[:2] == (False, "no_budget")
    assert JL.budget_status(conn, {J.ENV_KEY: KEY, J.ENV_BUDGET: "0.3"})[:2] == (False, "budget")
    assert JL.budget_status(conn, {J.ENV_KEY: KEY, J.ENV_BUDGET: "abc"})[:2] == (False, "budget")
    ok = JL.budget_status(conn, {J.ENV_KEY: KEY, J.ENV_BUDGET: "1"})
    assert ok[:2] == (True, None) and ok[2] == pytest.approx(0.4) and ok[3] == 1.0


def test_budget_status_loads_dotenv_without_overriding(conn, monkeypatch):  # noqa: F811
    """Tiến trình Streamlit mới mở chưa nạp .env (trang 5 không gọi load_env) không được báo 'chưa có khoá' khi .env có khoá.
    budget_status(conn) phải tự nạp .env; biến đã đặt (bản công khai JEV_BUDGET_USD=0) không bị ghi đè."""
    monkeypatch.delenv(J.ENV_KEY, raising=False)
    monkeypatch.delenv(J.ENV_BUDGET, raising=False)
    monkeypatch.setattr(JL, "load_env", lambda: (monkeypatch.setenv(J.ENV_KEY, KEY), monkeypatch.setenv(J.ENV_BUDGET, "1")))
    assert JL.budget_status(conn)[:2] == (True, None)
    monkeypatch.setattr(JL, "load_env", lambda: None)
    monkeypatch.setenv(J.ENV_BUDGET, "0")
    assert JL.budget_status(conn)[:2] == (False, "budget")


def test_page5_expert_ask_jev_button_and_locked_budget(conn, monkeypatch):  # noqa: F811
    monkeypatch.setenv(J.ENV_KEY, KEY)
    monkeypatch.setenv(J.ENV_BUDGET, "0")
    at = page("5_Khuyen_nghi.py", timeout=120)
    at.session_state["ui_mode"] = "Chuyên gia"
    at.run()
    click(at, "Chạy khuyến nghị")
    assert not at.exception and not any(x.label == "Hỏi Jev" for x in at.button)
    assert any("khoá" in i.value for i in at.info)

    monkeypatch.setenv(J.ENV_BUDGET, "1")
    srv = ChatServer(cost=0.002)
    real = JL.ask_jev
    monkeypatch.setattr(JL, "ask_jev", lambda c, b: real(c, b, client=client(c, srv), thresholds=FLAT))
    at.run()
    rec_run = at.session_state["rec"]["res"].run_id
    before = conn.execute("SELECT count(*) FROM dss.decisions").fetchone()[0]
    click(at, "Hỏi Jev")
    assert not at.exception, [e.value for e in at.exception]
    assert srv.requests and at.session_state["jev_live"]["rec_run"] == rec_run
    labels = [m.label for m in at.metric]
    assert {"Jev đề xuất", "Jev chọn phương án", "Judge", "Nếu áp dụng Jev"} <= set(labels)
    assert any(m.label == "Judge" and m.value == "Chưa đủ tin cậy" for m in at.metric)
    assert conn.execute("SELECT count(*) FROM dss.decisions").fetchone()[0] == before
