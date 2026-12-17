"""Red-team: JevClient — exception lọt ra ngoài và vượt ngân sách. Không dùng mạng thật (httpx.MockTransport)."""
import json
import threading

import httpx
import pytest

from app.config import load_settings
from app.db import engine, migrate
from app.dss.decision.jev_gate import run_gate
from app.dss.monitoring.jev_client import JevClient
from tests.test_jev_client import good_body
from tests.test_judge import cands, cfg_for
from tests.test_rules import ctx_

KEY = "sk-or-v1-ATTACKKEY-0000000000"
QUESTIONS = {
    "Q_ACTION": {"type": "choice", "instructions": "?", "criteria": {"HOLD": "h", "REBALANCE": "r"}},
    "Q_ALERT": {"type": "noul", "instructions": "?", "criteria": {"true": "t", "false": "f"}},
}


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "attack.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def make_client(conn, handler, **kw):
    return JevClient(conn, load_settings(), api_key=KEY, transport=httpx.MockTransport(handler),
                     sleep=lambda s: None, **kw)


class CostServer:
    """Trả lời hợp lệ; `costs[i]` là usage.cost của request thứ i (phần tử cuối lặp lại; MISSING = không có trường)."""
    MISSING = object()

    def __init__(self, *costs, body=None):
        self.costs, self.n, self.body = list(costs), 0, body

    def __call__(self, request):
        cost = self.costs[min(self.n, len(self.costs) - 1)]
        self.n += 1
        b = good_body(json.loads(request.content)["questions"], cost=None)
        if cost is not self.MISSING:
            b["usage"]["cost"] = cost
        if self.body:
            b = self.body(b)
        return httpx.Response(200, content=json.dumps(b).encode(), headers={"content-type": "application/json"})


def ask_n(cl, n):
    return [cl.ask({"session": "2026-11-13", "i": i}, QUESTIONS) for i in range(n)]


def test_deeply_nested_json_response_does_not_raise(conn):
    """Kịch bản: server trả 200 với JSON lồng 100 000 tầng. `r.json()` ném RecursionError (không phải ValueError)
    nên lọt khỏi `_post`/`ask`. Đúng: ask trả JEV_UNAVAILABLE, không ném."""
    deep = ("[" * 100_000 + "]" * 100_000).encode()
    cl = make_client(conn, lambda r: httpx.Response(200, content=deep))
    r = cl.ask({"session": "2026-11-13"}, QUESTIONS)
    assert r.status == "JEV_UNAVAILABLE"


def test_huge_integer_in_answer_does_not_crash_gate(conn):
    """Kịch bản: Jev trả Q_VIEW_TRUST.noul = 10**400 (số nguyên JSON hợp lệ). validate_answers chấp nhận (int),
    judge gọi float() → OverflowError lọt khỏi run_gate. Đúng: cổng không ném; quyết định theo hệ luật (RULES)."""
    def handler(request):
        b = good_body(json.loads(request.content)["questions"])
        b["answers"]["Q_VIEW_TRUST"]["noul"] = 10 ** 400
        return httpx.Response(200, content=json.dumps(b).encode())

    d = run_gate(ctx_(), cands(), make_client(conn, handler), cfg_for("ENFORCE"))
    assert d.source == "RULES" and d.status == "JEV_UNAVAILABLE"


def test_charged_response_with_bad_schema_counts_toward_budget(conn):
    """Kịch bản: server trả 200, usage.cost = 0.6 USD nhưng answers sai schema → `_fail` ghi usd = NULL, tiền đã tiêu
    không được cộng. Ngân sách 1.0: đúng ra sau 2 lần (1.2 USD) phải chặn; thực tế gọi mãi."""
    srv = CostServer(0.6, body=lambda b: {**b, "answers": {}})
    cl = make_client(conn, srv, budget_usd=1.0)
    rs = ask_n(cl, 4)
    assert all(r.status == "JEV_UNAVAILABLE" for r in rs)
    assert srv.n <= 2, f"đã gọi mạng {srv.n} lần, tiêu {0.6 * srv.n:.1f} USD > ngân sách 1.0"


def test_negative_cost_cannot_refill_budget(conn):
    """Kịch bản: lần đầu server trả usage.cost = -10 (âm); `_num` chấp nhận → SUM(usd) âm → ngân sách được 'nạp lại'.
    Sau đó mỗi lần 0.6 USD, ngân sách 1.0. Đúng: cost âm bị coi là không hợp lệ → tối đa 3 lần gọi."""
    srv = CostServer(-10.0, 0.6)
    cl = make_client(conn, srv, budget_usd=1.0)
    ask_n(cl, 6)
    assert srv.n <= 3, f"đã gọi mạng {srv.n} lần"


def test_nan_cost_does_not_disable_budget(conn):
    """Kịch bản: server trả usage.cost = NaN (JSON `NaN`, json.loads chấp nhận). usd = NaN → SUM = NaN →
    `NaN >= budget` luôn False → ngân sách vô hiệu vĩnh viễn. Ngân sách 1.0, các lần sau 0.6. Đúng: ≤ 3 lần gọi."""
    srv = CostServer(float("nan"), 0.6)
    cl = make_client(conn, srv, budget_usd=1.0)
    ask_n(cl, 6)
    assert srv.n <= 3, f"đã gọi mạng {srv.n} lần"


def test_missing_cost_cannot_bypass_budget(conn):
    """Kịch bản: server không gửi usage.cost (usd NULL) → SUM luôn 0 → ngân sách 0.01 USD không bao giờ chặn.
    Đúng: chi phí không rõ không được coi là 0 vô hạn lần → phải chặn trước 5 lần gọi."""
    srv = CostServer(CostServer.MISSING)
    cl = make_client(conn, srv, budget_usd=0.01)
    ask_n(cl, 5)
    assert srv.n < 5, f"đã gọi mạng {srv.n} lần với chi phí không rõ"


def test_budget_env_nan_blocks_calls(conn, monkeypatch):
    """Kịch bản: JEV_BUDGET_USD='nan' → float() không ném ValueError → budget = NaN → `spent >= NaN` luôn False →
    không giới hạn. Code chủ ý chặn khi giá trị hỏng ('an toàn chi phí'). Đúng: sau lần tiêu 0.6 thì chặn."""
    monkeypatch.setenv("JEV_BUDGET_USD", "nan")
    srv = CostServer(0.6)
    cl = make_client(conn, srv)
    ask_n(cl, 3)
    assert srv.n <= 1, f"đã gọi mạng {srv.n} lần với ngân sách 'nan'"


def test_concurrent_calls_cannot_overspend_budget(conn):
    """Kịch bản: 3 luồng (mỗi luồng một JevClient trên cursor riêng, state khác nhau) cùng gọi khi spent = 0,
    ngân sách 0.5, mỗi lần 1.0 USD. Kiểm-rồi-gọi không khoá → cả 3 vượt qua kiểm ngân sách. Tuần tự chỉ 1 lần được gọi.
    Đúng: tổng số lần gọi mạng = 1."""
    barrier = threading.Barrier(3, timeout=2)
    lock, count = threading.Lock(), [0]

    def handler(request):
        with lock:
            count[0] += 1
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        b = good_body(json.loads(request.content)["questions"], cost=1.0)
        return httpx.Response(200, content=json.dumps(b).encode())

    errors = []

    def worker(i):
        try:
            make_client(conn.cursor(), handler, budget_usd=0.5).ask({"session": "2026-11-13", "t": i}, QUESTIONS)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(15)
    assert not errors
    assert count[0] == 1, f"{count[0]} lần gọi song song, tiêu {count[0]:.1f} USD > ngân sách 0.5"
