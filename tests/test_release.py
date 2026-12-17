"""Chế độ demo (ngày quyết định = ngày sau phiên dữ liệu mới nhất), API phục vụ giao diện React đã build (web/dist),
quyết định của trình khởi động `scripts/launch.py`."""
from datetime import date, timedelta

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import deps, errors
from app.api.main import app, mount_web
from app.ui import data as D
from scripts import launch
from tests.test_ui import DAYS, click, conn, page  # noqa: F401


def make_stale(c, k=6):
    """Bỏ k − 1 phiên cuối: dữ liệu trễ vài phiên so với hôm nay."""
    c.execute("DELETE FROM market.prices_daily WHERE date > ?", [DAYS[-k].date()])
    c.execute("DELETE FROM market.index_daily WHERE date > ?", [DAYS[-k].date()])


def test_today_is_machine_date_unless_demo(conn, monkeypatch):  # noqa: F811
    make_stale(conn)
    monkeypatch.delenv(D.DEMO_ENV, raising=False)
    assert not D.demo_mode() and D.today(conn) == date.today()
    assert D.stale_sessions(D.latest_date(conn), D.today(conn)) > 1
    monkeypatch.setenv(D.DEMO_ENV, "1")
    latest = pd.Timestamp(D.latest_date(conn)).date()
    assert D.demo_mode() and D.today(conn) == latest + timedelta(days=1)
    assert D.stale_sessions(latest, D.today(conn)) == 0
    monkeypatch.setenv(D.DEMO_ENV, "0")
    assert not D.demo_mode()


def test_page5_stale_data_demo_mode_not_blocked_and_banner(conn, monkeypatch):  # noqa: F811
    make_stale(conn)
    monkeypatch.setenv(D.DEMO_ENV, "1")
    at = page("5_Khuyen_nghi.py").run()
    click(at, "Chạy khuyến nghị")
    assert not at.exception
    assert at.session_state["rec"]["res"].decision.source != "BLOCKED"
    assert any("Chế độ demo" in w.value for w in at.sidebar.warning)


def test_page5_no_demo_banner_by_default(conn, monkeypatch):  # noqa: F811
    monkeypatch.delenv(D.DEMO_ENV, raising=False)
    at = page("5_Khuyen_nghi.py").run()
    assert not at.exception and not any("Chế độ demo" in w.value for w in at.sidebar.warning)


def test_api_status_reports_demo_and_unlocks(conn, monkeypatch):  # noqa: F811
    make_stale(conn)
    for c in (deps.BUNDLES, deps.MISC, deps.RECS):
        c.clear()
    cl = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False)
    monkeypatch.delenv(D.DEMO_ENV, raising=False)
    s = cl.get("/api/status").json()
    assert s["demo"] is False and s["locked"] is True
    monkeypatch.setenv(D.DEMO_ENV, "1")
    s = cl.get("/api/status").json()
    assert s["demo"] is True and s["locked"] is False and s["lag"] == 0
    assert s["today"] == str(pd.Timestamp(D.latest_date(conn)).date() + timedelta(days=1))


@pytest.fixture
def web(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>INDEX</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("BI MAT", encoding="utf-8")
    api = FastAPI()
    errors.install(api)

    @api.get("/api/health")
    def health():
        return {"ok": True}
    assert mount_web(api, dist)
    return TestClient(api, base_url="http://127.0.0.1", raise_server_exceptions=False)


def test_web_serves_index_assets_and_spa_routes(web):
    assert web.get("/").text == "<html>INDEX</html>"
    assert web.get("/assets/app.js").text == "console.log(1)"
    assert web.get("/khuyen-nghi").text == "<html>INDEX</html>"
    assert web.get("/api/health").json() == {"ok": True}


def test_web_keeps_api_404_and_does_not_escape_dist(web):
    for m in ("get", "post"):
        r = getattr(web, m)("/api/khong-co")
        assert r.status_code == 404 and r.json() == {"detail": "Không tìm thấy."}, m
    for p in ("/../secret.txt", "/%2e%2e/secret.txt", "/assets/..%2f..%2fsecret.txt", "/..\\secret.txt"):
        assert "BI MAT" not in web.get(p).text, p


def test_mount_web_skips_missing_dist(tmp_path):
    assert mount_web(FastAPI(), tmp_path / "khong_co") is False


@pytest.mark.parametrize("stale, demo", [(0, False), (1, False), (2, True), (30, True)])
def test_launch_demo_only_when_r01_would_block(stale, demo):
    """Ngưỡng R01 = 1 phiên: trễ ≤ 1 → chạy thật (R01 cho qua); trễ hơn → demo."""
    assert launch.need_demo(stale, max_stale=1) is demo
