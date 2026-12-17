"""Red-team: chi phí không kiểm được nhưng không kích hoạt COST_UNKNOWN.
Không dùng mạng thật (httpx.MockTransport), DuckDB tạm trong tmp_path."""
import json

import httpx
import pytest

from app.config import load_settings
from app.db import engine, migrate
from app.dss.monitoring.jev_client import JevClient
from tests.test_jev_client import good_body

KEY = "sk-or-v1-ATTACKKEY-C1-000000000"
QUESTIONS = {
    "Q_ACTION": {"type": "choice", "instructions": "?", "criteria": {"HOLD": "h", "REBALANCE": "r"}},
    "Q_ALERT": {"type": "noul", "instructions": "?", "criteria": {"true": "t", "false": "f"}},
}


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "cost.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


class Server:
    def __init__(self, mutate):
        self.n, self.mutate = 0, mutate

    def __call__(self, request):
        self.n += 1
        b = self.mutate(good_body(json.loads(request.content)["questions"], cost=None))
        return httpx.Response(200, content=json.dumps(b).encode(), headers={"content-type": "application/json"})


def ask_n(conn, srv, n, budget=1.0):
    cl = JevClient(conn, load_settings(), api_key=KEY, budget_usd=budget, transport=httpx.MockTransport(srv),
                   sleep=lambda s: None)
    return [cl.ask({"session": "2026-11-13", "i": i}, QUESTIONS) for i in range(n)]


@pytest.mark.parametrize("cost", ["0.6", -0.6, 10 ** 400, [0.6]], ids=["str", "neg", "huge", "list"])
def test_unparseable_cost_on_valid_answers_stops_further_calls(conn, cost):
    """Kịch bản: server trả 200, answers hợp lệ, nhưng `usage.cost` có mặt mà không đọc được ("0.6" dạng chuỗi —
    nhiều API trả decimal dạng chuỗi —, số âm, số nguyên tràn float, mảng). `_call` đổi thành `bad_schema`
    với usd = NULL, status JEV_UNAVAILABLE (không phải COST_UNKNOWN) → SUM(usd) mãi 0 → gọi tiếp không giới hạn.
    Không kiểm được chi phí → dừng gọi tiếp. Đúng: sau lần đầu không gọi mạng nữa (srv.n == 1)."""
    srv = Server(lambda b: {**b, "usage": {**b["usage"], "cost": cost}})
    rs = ask_n(conn, srv, 5)
    assert all(r.status == "JEV_UNAVAILABLE" for r in rs)
    assert srv.n == 1, f"chi phí không đọc được nhưng đã gọi mạng {srv.n} lần"


def test_charged_bad_schema_without_cost_stops_further_calls(conn):
    """Kịch bản: server trả 200 (đã chạy mô hình, có thể đã tính tiền) nhưng answers sai schema VÀ không có
    `usage.cost`. Nhánh COST_UNKNOWN chỉ chạy khi answers hợp lệ → dòng ghi JEV_UNAVAILABLE/usd NULL → gọi tiếp
    không giới hạn với chi phí không rõ. Đúng: phản hồi 200 thiếu `usage.cost` → dừng gọi tiếp (srv.n == 1)."""
    srv = Server(lambda b: {**b, "answers": {"Q_ACTION": {"type": "choice", "choice": "???"}}})
    rs = ask_n(conn, srv, 5)
    assert all(r.status == "JEV_UNAVAILABLE" for r in rs)
    assert srv.n == 1, f"chi phí không rõ nhưng đã gọi mạng {srv.n} lần"
