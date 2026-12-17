"""Cảnh báo mềm từ tin: Jev gán nhãn tin trong cửa sổ ≤ t, chỉ tin chưa có nhãn mới gọi Jev, lỗi Jev không thành trung tính,
cảnh báo chỉ đọc. Chạy bằng MockJev (nhãn MOCK) và transport giả, không gọi mạng."""
import httpx
import pandas as pd
import pytest

from app.backtest import jev_news as JN
from app.data.news_sources import CafefNews
from app.db import engine, migrate
from app.dss.monitoring import news_alerts as NA
from app.dss.monitoring.jev_client import JevClient, MockJev

DAYS = pd.bdate_range("2026-10-01", "2026-12-17")
NEWS = [("AAA", "/a1.chn", "2026-12-16 09:00", "AAA bị khởi tố lãnh đạo"),
        ("AAA", "/a2.chn", "2026-12-15 09:00", "AAA lãi kỷ lục"),
        ("AAA", "/a0.chn", "2026-10-02 09:00", "AAA tin cũ ngoài cửa sổ"),
        ("BBB", "/b1.chn", "2026-12-17 08:00", "BBB họp đại hội cổ đông"),
        ("ZZZ", "/z1.chn", "2026-12-17 08:00", "ZZZ ngoài rổ bị phạt"),
        ("AAA", "/a3.chn", "2026-12-18 09:00", "AAA tin sau ngày t bị phạt")]


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "news.duckdb")
    migrate.migrate(c)
    c.executemany("INSERT INTO market.index_daily VALUES ('VNINDEX', ?, 1000, 1)", [[d.date()] for d in DAYS])
    c.executemany("INSERT INTO market.vn30_membership VALUES (?, '2020-01-01', NULL)", [["AAA"], ["BBB"]])
    c.executemany("INSERT INTO market.news_cafef VALUES (?, ?, ?, ?)", [list(r) for r in NEWS])
    yield c
    engine.close()


def _answers(state, questions):
    """Tin có 'khởi tố' hoặc 'phạt' → xấu; 'lãi' → tốt; còn lại trung tính."""
    out = {}
    for q in questions:
        t = state["tin"][q[2:]]
        k = JN.NEG if ("khởi tố" in t or "phạt" in t) else JN.POS if "lãi" in t else JN.NEUTRAL
        out[q] = {"choice": k, "probabilities": {JN.NEUTRAL: 0.1, JN.POS: 0.1, JN.NEG: 0.1, k: 0.8}}
    return out


def test_label_new_window_only_and_once(conn):
    """Chỉ tin trong 20 phiên tới t (không tin sau t, không tin cũ), mỗi mã một lời gọi; chạy lại không gọi Jev nữa."""
    jev = MockJev(_answers)
    assert NA.label_new(conn, jev, "2026-12-17", ["AAA", "BBB"]) == {"AAA": "OK", "BBB": "OK"}
    assert [sorted(s["tin"].values()) for s, _ in jev.calls] == [["AAA bị khởi tố lãnh đạo", "AAA lãi kỷ lục"],
                                                                 ["BBB họp đại hội cổ đông"]]
    lab = dict(conn.execute("SELECT url, choice FROM dss.news_labels").fetchall())
    assert lab == {"/a1.chn": JN.NEG, "/a2.chn": JN.POS, "/b1.chn": JN.NEUTRAL}
    assert NA.label_new(conn, jev, "2026-12-17", ["AAA", "BBB"]) == {} and len(jev.calls) == 2


def test_jev_error_leaves_news_unlabeled(conn):
    """Lỗi Jev → JEV_UNAVAILABLE, tin không có nhãn (không coi là trung tính), không có cảnh báo giả."""
    assert NA.label_new(conn, MockJev(fail="timeout"), "2026-12-17", ["AAA"]) == {"AAA": "JEV_UNAVAILABLE"}
    assert conn.execute("SELECT COUNT(*) FROM dss.news_labels").fetchone()[0] == 0
    a = NA.alerts(conn, "2026-12-17", ["AAA"])
    assert a == {"items": [], "n_news": 2, "n_labeled": 0}


def test_no_key_no_call(conn, monkeypatch):
    """Không có khoá → không gọi mạng, không ghi nhãn."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = {"jev": {"base_url": "http://x", "model": "typesafe/jev-1.14-20261014", "api": "decisions", "timeout_s": 1,
                 "user_agent": "t", "questions_version": "v6", "max_retries": 0}}

    def boom(req):
        raise AssertionError("không được gọi mạng")
    client = JevClient(conn, s, budget_usd=1.0, transport=httpx.MockTransport(boom))
    assert NA.label_new(conn, client, "2026-12-17", ["AAA"]) == {"AAA": "JEV_UNAVAILABLE"}
    assert conn.execute("SELECT COUNT(*) FROM dss.news_labels").fetchone()[0] == 0


def test_alerts_bad_news_of_given_tickers(conn):
    """Cảnh báo = tin Jev xếp xấu của các mã được hỏi, trong cửa sổ tới t, mới nhất trước; chỉ đọc."""
    NA.label_new(conn, MockJev(_answers), "2026-12-17", ["AAA", "BBB", "ZZZ"])
    a = NA.alerts(conn, "2026-12-17", ["AAA", "BBB"])
    assert [i["url"] for i in a["items"]] == ["/a1.chn"] and a["items"][0]["p_bad"] == 0.8
    assert a["n_news"] == 3 and a["n_labeled"] == 3
    assert NA.alerts(conn, "2026-12-17", [])["items"] == []
    n = conn.execute("SELECT COUNT(*) FROM dss.jev_calls").fetchone()[0]
    NA.alerts(conn, "2026-12-17", ["AAA"])
    assert conn.execute("SELECT COUNT(*) FROM dss.jev_calls").fetchone()[0] == n


def test_update_fetches_members_and_labels(conn):
    """`update`: tải tin của rổ hiện hành (không mã ngoài rổ), rồi gán nhãn; lỗi tải một mã không dừng mã khác."""
    def handler(req):
        if req.url.params["symbol"] == "BBB":
            return httpx.Response(500)
        if req.url.params["PageIndex"] != "1":
            return httpx.Response(200, text="<ul></ul>")
        return httpx.Response(200, text='<li><span class="timeTitle">17/12/2026 10:00</span>'
                                        '<a href="/a9.chn">AAA bị xử phạt thuế</a></li>')
    f = CafefNews(transport=httpx.MockTransport(handler), pause=0, sleep=lambda s: None)
    res = NA.update(conn, "2026-12-17", fetcher=f, client=MockJev(_answers), log=lambda *a: None)
    assert res["news"] == {"AAA": 1, "BBB": "HTTPStatusError"} and res["jev"] == {"AAA": "OK", "BBB": "OK"}
    assert [i["url"] for i in NA.alerts(conn, "2026-12-17", ["AAA", "BBB"])["items"]] == ["/a9.chn", "/a1.chn"]


def test_update_stops_after_three_consecutive_ticker_errors(conn):
    """CafeF treo hay lỗi: sau 3 mã lỗi liên tiếp `update` không tải thêm mã nào (mã còn lại ghi "Skipped")."""
    conn.executemany("INSERT INTO market.vn30_membership VALUES (?, '2020-01-01', NULL)", [["CCC"], ["DDD"], ["EEE"], ["FFF"]])
    seen = []

    def handler(req):
        seen.append(req.url.params["symbol"])
        return httpx.Response(500)
    f = CafefNews(transport=httpx.MockTransport(handler), pause=0, sleep=lambda s: None)
    res = NA.update(conn, "2026-12-17", fetcher=f, client=MockJev(_answers), log=lambda *a: None)
    assert len(seen) == 3 and list(res["news"].values()).count("Skipped") == 3
