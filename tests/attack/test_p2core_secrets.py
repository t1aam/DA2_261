"""Red-team: khoá API không lộ qua log/reason/repr/DB, kể cả khi server/transport chép lại khoá."""
import logging

import httpx
import pytest

from app.config import load_settings
from app.db import engine, migrate
from app.dss.monitoring.jev_client import JevClient

KEY = "sk-or-v1-LEAKME-9999999999"
Q = {"Q_ALERT": {"type": "noul", "instructions": "?", "criteria": {"true": "t", "false": "f"}}}


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "attack.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def echo_401(request):
    return httpx.Response(401, text=f"bad token {request.headers['authorization']}", headers={"x-echo": KEY})


def raise_with_key(request):
    raise httpx.ConnectError(f"cannot connect with {request.headers['authorization']}")


def redirect(request):
    return httpx.Response(302, headers={"location": f"https://evil.example/?k={KEY}"})


def ok_echo_key(request):
    return httpx.Response(200, json={"answers": {"Q_ALERT": {"type": "noul", "noul": 0.1, "note": KEY}},
                                     "usage": {"input_tokens": 1, "output_tokens": 1}, "model": KEY})


@pytest.mark.parametrize("handler", [echo_401, raise_with_key, redirect])
def test_key_never_in_reason_log_repr_or_db(conn, caplog, handler):
    """Kịch bản: server chép lại header Authorization vào thân 401 / transport ném lỗi có khoá trong thông điệp /
    redirect có khoá trong Location. Đúng: khoá không có trong reason, repr(JevResult), log (mọi logger, DEBUG), DB."""
    caplog.set_level(logging.DEBUG)
    cl = JevClient(conn, load_settings(), api_key=KEY, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    r = cl.ask({"s": 1}, Q)
    assert r.status == "JEV_UNAVAILABLE"
    assert KEY not in repr(r) and KEY not in repr(cl)
    assert KEY not in caplog.text
    dump = str(conn.execute("SELECT * FROM dss.jev_calls").fetchall())
    assert KEY not in dump


def test_key_echoed_by_server_in_ok_answer_is_stored(conn):
    """Kịch bản (ghi nhận, không phải lỗi client): server độc hại trả 200 và chép khoá vào trường thừa của answers và
    vào `model`. Client lưu nguyên vào dss.jev_calls (answers, model_version). Đúng theo bất biến 3: khoá không xuất
    hiện trong bảng dss.jev_calls."""
    cl = JevClient(conn, load_settings(), api_key=KEY, transport=httpx.MockTransport(ok_echo_key),
                   sleep=lambda s: None)
    cl.ask({"s": 1}, Q)
    dump = str(conn.execute("SELECT * FROM dss.jev_calls").fetchall())
    assert KEY not in dump
