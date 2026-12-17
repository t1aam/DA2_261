"""decide_session nối end-to-end và ghi chuỗi quyết định vào DuckDB tạm. Chỉ MockJev, không mạng."""
import dataclasses
import datetime as dt

import duckdb
import pytest
from test_p2core_integration import cfg_for, make_answers, world

from app.db import engine, migrate
from app.dss import session
from app.dss.monitoring.jev_client import MockJev
from app.dss.rules.engine import check_weights

TABLES = ["dss.runs", "model.candidates", "dss.rule_events", "dss.decisions", "dss.orders"]


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "s.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def jev(**kw):
    return MockJev(lambda s, q: make_answers(s, q, **kw))


def count(conn, table, run_id):
    return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", [run_id]).fetchone()[0]


def run(conn, client=None, mode="ENFORCE", **kw):
    ctx, mu, sig, pi = world()
    return ctx, session.decide_session(ctx, mu, sig, pi, client or jev(), cfg=cfg_for(mode), conn=conn, **kw)


def test_end_to_end_records_one_chain(conn):
    ctx, r = run(conn, run_id="r1")
    d = r.decision
    assert r.run_id == "r1" and d.source == "JEV" and d.portfolio == "BALANCED"
    assert r.orders and not check_weights(d.weights, ctx, cfg_for("ENFORCE"), "X")
    for t in TABLES:
        assert count(conn, t, "r1") >= 1
    assert count(conn, "dss.runs", "r1") == count(conn, "dss.decisions", "r1") == 1
    assert count(conn, "model.candidates", "r1") == 6
    assert count(conn, "dss.orders", "r1") == len(r.orders)
    assert count(conn, "dss.rule_events", "r1") == len(r.events)
    row = conn.execute("SELECT source, portfolio, needs_review, alert, len(final_weights) "
                       "FROM dss.decisions").fetchone()
    assert row == ("JEV", "BALANCED", d.needs_review, d.alert, 30)
    assert conn.execute("SELECT date FROM dss.orders LIMIT 1").fetchone()[0] == ctx.as_of
    assert conn.execute("SELECT mode FROM dss.runs").fetchone()[0] == "live"


def test_rerun_same_run_id_does_not_duplicate(conn):
    run(conn, run_id="r1")
    n = {t: count(conn, t, "r1") for t in TABLES}
    run(conn, run_id="r1")
    assert {t: count(conn, t, "r1") for t in TABLES} == n


def test_two_runs_coexist(conn):
    run(conn, run_id="a")
    run(conn, run_id="b")
    assert conn.execute("SELECT COUNT(DISTINCT run_id) FROM dss.decisions").fetchone()[0] == 2


def test_failure_midway_rolls_back_everything(conn, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(session, "make_orders", boom)
    with pytest.raises(RuntimeError):
        run(conn, run_id="r1")
    assert all(count(conn, t, "r1") == 0 for t in TABLES)
    monkeypatch.undo()
    run(conn, run_id="r1")
    assert count(conn, "dss.decisions", "r1") == 1


def test_failure_during_insert_rolls_back(conn, monkeypatch):
    monkeypatch.setattr(session, "_git_commit", lambda: None)
    conn.execute("DROP TABLE dss.orders")
    with pytest.raises(duckdb.Error):
        run(conn, run_id="r1")
    assert all(count(conn, t, "r1") == 0 for t in TABLES[:4])


def test_jev_failure_still_records_rule_decision(conn):
    _, r = run(conn, MockJev(fail="timeout"), run_id="r1")
    assert r.decision.status == "JEV_UNAVAILABLE" and r.decision.source == "RULES"
    assert conn.execute("SELECT judge_status, source FROM dss.decisions").fetchone() == ("JEV_UNAVAILABLE", "RULES")


def test_blocked_has_no_orders(conn):
    ctx, mu, sig, pi = world(stale_sessions=99)
    r = session.decide_session(ctx, mu, sig, pi, jev(), cfg=cfg_for("ENFORCE"), conn=conn, run_id="r1")
    assert r.decision.source == "BLOCKED" and r.orders == []
    assert count(conn, "dss.orders", "r1") == 0
    assert conn.execute("SELECT source, final_weights FROM dss.decisions").fetchone() == ("BLOCKED", None)
    assert count(conn, "dss.rule_events", "r1") >= 1


def test_blocked_rerun_replaces_old_orders(conn):
    run(conn, run_id="r1")
    assert count(conn, "dss.orders", "r1") > 0
    ctx, mu, sig, pi = world(stale_sessions=99)
    session.decide_session(ctx, mu, sig, pi, jev(), cfg=cfg_for("ENFORCE"), conn=conn, run_id="r1")
    assert count(conn, "dss.orders", "r1") == 0


def test_no_data_after_as_of_in_records(conn):
    ctx, r = run(conn, run_id="r1")
    for t, col in (("dss.rule_events", "date"), ("dss.decisions", "date"), ("model.candidates", "rebalance_date"),
                   ("dss.orders", "date")):
        assert conn.execute(f"SELECT MAX({col}) FROM {t}").fetchone()[0] <= ctx.as_of
    assert dataclasses.is_dataclass(r) and isinstance(ctx.as_of, dt.date)


def test_jev_calls_survive_rollback(conn, monkeypatch):
    """Client ghi jev_calls trong giao dịch riêng, đã commit trước khi session ghi → rollback session không mất chi phí."""
    class Logging(MockJev):
        def ask(self, state, questions, run_id=None, as_of=None):
            with engine.write(conn):
                conn.execute("INSERT INTO dss.jev_calls (call_id, run_id, status, cache_hit, usd) "
                             "VALUES ('c1', ?, 'OK', FALSE, 0.01)", [run_id])
            return super().ask(state, questions, run_id, as_of)
    monkeypatch.setattr(session, "make_orders", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run(conn, Logging(lambda s, q: make_answers(s, q)), run_id="r1")
    assert count(conn, "dss.decisions", "r1") == 0
    assert count(conn, "dss.jev_calls", "r1") == 1
