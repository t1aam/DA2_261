"""Red-team: `decide_session` ghi DuckDB. Chỉ MockJev / httpx.MockTransport, DuckDB tạm trong tmp_path."""
import dataclasses
import datetime as dt
import json

import httpx
import pytest

from app.config import load_settings
from app.db import engine, migrate
from app.dss import session
from app.dss.monitoring.jev_client import JevClient, MockJev
from tests.test_jev_client import good_body
from tests.test_p2core_integration import TICKERS, N, cfg_for, make_answers, world

KEY = "sk-or-v1-ATTACKKEY-C2-000000000"


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "c2.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def jev(**kw):
    return MockJev(lambda s, q: make_answers(s, q, **kw))


def count(conn, table, run_id):
    return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", [run_id]).fetchone()[0]


def test_backtest_same_run_id_keeps_earlier_dates(conn):
    """Kịch bản: backtest walk-forward dùng MỘT run_id cho nhiều ngày tái cân bằng (lược đồ thiết kế đúng như vậy:
    PK dss.decisions = (run_id, date), model.candidates = (run_id, rebalance_date, name), rule_events có date).
    `decide_session(mode='backtest')` gọi cho 2026-11-12 rồi 2026-11-13 cùng run_id 'bt'. Bước "chạy lại" xoá
    `WHERE run_id = ?` (không lọc theo ngày) nên ngày 2026-11-12 bị xoá âm thầm.
    Đúng: còn đủ 2 quyết định, 12 phương án (6/ngày) — chạy lại chỉ thay chuỗi của đúng (run_id, date)."""
    days = [dt.date(2026, 11, 12), dt.date(2026, 11, 13)]
    for day in days:
        ctx, mu, sig, pi = world(as_of=day)
        session.decide_session(ctx, mu, sig, pi, jev(), cfg=cfg_for("ENFORCE"), conn=conn, run_id="bt",
                               mode="backtest")
    got = [r[0] for r in conn.execute("SELECT date FROM dss.decisions WHERE run_id = 'bt' ORDER BY date").fetchall()]
    assert got == days, f"quyết định còn lại: {got}"
    assert count(conn, "model.candidates", "bt") == 12


def test_caller_transaction_rollback_does_not_erase_jev_cost(conn):
    """Kịch bản: lớp điều phối (scheduler/API) bọc `decide_session` trong `engine.write` của mình (ví dụ để ghi kèm
    narration) rồi lỗi sau đó. `JevClient._log` tái nhập giao dịch ngoài → dòng `dss.jev_calls` (usd = 0.6) bị
    ROLLBACK cùng → ngân sách "quên" khoản đã tiêu; lặp lại thì tiêu không giới hạn. Báo cáo C2 chỉ dặn
    "người gọi không được bọc", không có gì chặn.
    Đúng: hoặc `decide_session` từ chối chạy trong giao dịch đang mở (không gọi mạng), hoặc chi phí vẫn còn sau
    rollback (SUM(usd) ≥ 0.6 × số lần gọi mạng)."""
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, content=json.dumps(good_body(json.loads(request.content)["questions"],
                                                                 cost=0.6)).encode())

    cl = JevClient(conn, load_settings(), api_key=KEY, budget_usd=1.0, transport=httpx.MockTransport(handler),
                   sleep=lambda s: None)
    ctx, mu, sig, pi = world()
    with pytest.raises(Exception):  # noqa: B017, SIM117
        with engine.write(conn):
            session.decide_session(ctx, mu, sig, pi, cl, cfg=cfg_for("ENFORCE"), conn=conn, run_id="r1")
            raise RuntimeError("lỗi của người gọi sau khi quyết định")
    spent = conn.execute("SELECT COALESCE(SUM(usd), 0) FROM dss.jev_calls WHERE NOT cache_hit").fetchone()[0]
    assert len(calls) == 0 or spent >= 0.6 * len(calls) - 1e-9, \
        f"gọi mạng {len(calls)} lần (tiêu {0.6 * len(calls):.1f} USD) nhưng dss.jev_calls chỉ ghi {spent} USD"


def test_rerun_same_run_id_invalidates_old_approval(conn):
    """Kịch bản: run 'r1' ra quyết định REBALANCE có lệnh; người dùng duyệt (dss.approvals PK (run_id, user_id)).
    Chạy lại 'r1' (dữ liệu trễ → BLOCKED, hoặc bất kỳ quyết định khác): chuỗi candidates/decisions/orders bị thay,
    nhưng bản duyệt cũ vẫn gắn với run_id → hệ thống thấy 'r1' đã được duyệt dù người dùng chưa từng thấy quyết định
    mới. Đúng: chạy lại không để lại bản duyệt của quyết định đã bị thay (xoá/vô hiệu, hoặc từ chối chạy lại run đã
    được duyệt)."""
    ctx, mu, sig, pi = world()
    session.decide_session(ctx, mu, sig, pi, jev(), cfg=cfg_for("ENFORCE"), conn=conn, run_id="r1")
    assert count(conn, "dss.orders", "r1") > 0
    conn.execute("INSERT INTO dss.approvals (run_id, user_id, decision) VALUES ('r1', 'u1', 'APPROVE')")
    ctx2, mu2, sig2, pi2 = world(stale_sessions=99)
    try:
        session.decide_session(ctx2, mu2, sig2, pi2, jev(), cfg=cfg_for("ENFORCE"), conn=conn, run_id="r1")
    except Exception:  # noqa: BLE001
        return
    src = conn.execute("SELECT source FROM dss.decisions WHERE run_id = 'r1'").fetchone()[0]
    assert count(conn, "dss.approvals", "r1") == 0, f"quyết định mới source={src} nhưng vẫn còn bản duyệt cũ"


def test_invalid_mode_rejected_before_paid_jev_call(conn):
    """Kịch bản: gọi `decide_session(mode='LIVE')` (sai chữ hoa; CHECK của dss.runs chỉ nhận 'live'|'backtest').
    Cổng Jev chạy trước (tiền đã tiêu), tới bước ghi DB mới vỡ CHECK → không có quyết định nào được ghi.
    Đúng: tham số sai bị từ chối trước khi gọi Jev (client không nhận lần hỏi nào)."""
    cl = jev()
    ctx, mu, sig, pi = world()
    with pytest.raises(Exception):  # noqa: B017
        session.decide_session(ctx, mu, sig, pi, cl, cfg=cfg_for("ENFORCE"), conn=conn, run_id="r1", mode="LIVE")
    assert cl.calls == [], f"đã hỏi Jev {len(cl.calls)} lần cho một phiên chắc chắn không ghi được"


def test_shadow_with_no_feasible_candidate_records_blocked_status(conn):
    """Kịch bản (mã xấu + SHADOW): sau khi loại 26 mã xấu chỉ còn sức chứa 0,8 → chỉ sinh HOLD; HOLD giữ mã xấu → R02
    chặn → không phương án nào khả thi, hệ luật BLOCKED. C1 sửa `apply_policy` để status = BLOCKED khi hệ luật
    BLOCKED, nhưng nhánh SHADOW trong `run_gate` không qua apply_policy: ghi judge_status = verdict
    (INCONCLUSIVE/JEV_UNAVAILABLE) kèm source = BLOCKED, và vẫn gọi Jev dù không có gì để chọn.
    Đúng: dss.decisions ghi ('BLOCKED', 'BLOCKED') như ở ENFORCE/OFF."""
    ctx, mu, sig, pi = world()
    ctx = dataclasses.replace(ctx, bad_quality=set(TICKERS[:N - 4]))
    r = session.decide_session(ctx, mu, sig, pi, jev(), cfg=cfg_for("SHADOW"), conn=conn, run_id="r1")
    assert r.decision.source == "BLOCKED" and r.orders == []
    row = conn.execute("SELECT judge_status, source FROM dss.decisions WHERE run_id = 'r1'").fetchone()
    assert row == ("BLOCKED", "BLOCKED"), row
