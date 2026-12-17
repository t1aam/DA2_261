"""Jev đọc tiêu đề tin: đọc trang CafeF, cửa sổ tin ≤ t, câu hỏi v6, điểm gộp, giao dịch nội bộ, Holm, tiêu chí K0–K3.
Chạy bằng MockJev (nhãn MOCK, không vào báo cáo)."""
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from app.backtest import jev_news as JN
from app.data.news_sources import NEWS_DDL, CafefNews, load_news, parse_news
from app.db import engine, migrate, repository
from app.dss.monitoring.jev_client import MockJev

TICK = ["AAA", "BBB", "CCC", "DDD"]
DAYS = pd.bdate_range("2017-01-02", periods=420)
ANCHOR = DAYS[300]


def _li(ts, href, title):
    return (f'<li><span class="timeTitle">{ts}</span><img src="x.gif">'
            f'<a class=\'docnhanhTitle\' href="{href}?utm_source=du-lieu.chn" title="{title}">{title}</a></li>')


def test_parse_news_keeps_quotes_and_strips_query():
    """Tiêu đề lấy từ nội dung thẻ <a> (thuộc tính title có thể chứa ngoặc kép không thoát); ngày sai bị bỏ."""
    page = ('<div id="divEvents"><ul>' + _li("17/12/2026 09:04", "/a-1.chn", 'FPT báo tin vui từ "cỗ máy" mới')
            + _li("32/13/2026 00:00", "/b.chn", "hỏng") + _li("03/12/2026 00:00", "/du-lieu/c.chn", "VNM: GDKHQ &amp; cổ tức")
            + "</ul></div>")
    rows = parse_news(page)
    assert [r[1] for r in rows] == ['FPT báo tin vui từ "cỗ máy" mới', "VNM: GDKHQ & cổ tức"]
    assert rows[0][0] == pd.Timestamp("2026-12-17 09:04") and rows[0][2] == "/a-1.chn"


def test_fetch_stops_on_empty_page_or_since(tmp_path):
    """Dừng ở trang rỗng; với `since`, dừng sau trang mà mọi mục cũ hơn mốc; lỗi một mã không dừng mã khác."""
    pages = {1: [_li("10/02/2018 10:00", "/n1.chn", "Tin 1"), _li("09/02/2018 10:00", "/n2.chn", "Tin 2")],
             2: [_li("01/10/2017 10:00", "/n3.chn", "Tin 3"), _li("01/10/2017 10:00", "/n1.chn", "Tin 1 trùng")],
             3: [_li("01/09/2017 10:00", "/n4.chn", "Tin 4")]}

    def handler(req):
        if req.url.params["symbol"] == "BAD":
            return httpx.Response(500)
        return httpx.Response(200, text="<ul>" + "".join(pages.get(int(req.url.params["PageIndex"]), [])) + "</ul>")

    f = CafefNews(transport=httpx.MockTransport(handler), pause=0, sleep=lambda s: None)
    assert len(f.fetch("AAA")) == 4 and f.requests == 4
    f.requests = 0
    assert len(f.fetch("AAA", since="2017-11-01")) == 3 and f.requests == 2
    conn = engine.get_conn(tmp_path / "n.duckdb")
    migrate.migrate(conn)
    rep = load_news(conn, f, ["AAA", "BAD"], since="2017-11-01", log=lambda *a: None)
    assert rep["AAA"] == 3 and rep["BAD"] == "HTTPStatusError"
    assert conn.execute("SELECT COUNT(*) FROM market.news_cafef").fetchone()[0] == 3
    engine.close()


def test_lex():
    """Từ khoá tính theo từ (không khớp 'lỗ' trong 'lỗi'), 'lãi suất' không phải tin tốt."""
    assert JN.lex("FPT lãi kỷ lục quý 3") == 1
    assert JN.lex("HPG báo lỗ, cổ phiếu giảm sàn") == -1
    assert JN.lex("Sửa lỗi hệ thống giao dịch") == 0
    assert JN.lex("Ngân hàng tăng lãi suất huy động") == 0
    assert JN.lex("Bắt đầu xây hạ tầng khu công nghiệp") == 0
    assert JN.lex_label("VNM: ngày GDKHQ trả cổ tức") == JN.NEUTRAL


def test_questions_v6_and_state():
    """Mỗi tiêu đề một câu choice ba lớp, lớp trung tính đặt đầu; state chỉ có mã và tiêu đề."""
    state, ids = JN.state_of("FPT", ["A", "B"])
    assert state == {"ma": "FPT", "tin": {"h01": "A", "h02": "B"}} and ids == ["h01", "h02"]
    q = JN.questions(ids)
    assert list(q) == ["Q_h01", "Q_h02"] and q["Q_h01"]["type"] == "choice"
    assert list(q["Q_h01"]["criteria"]) == [JN.NEUTRAL, JN.POS, JN.NEG]
    assert "state.tin.h02" in q["Q_h02"]["instructions"]


def test_tone():
    assert JN.tone({"choice": JN.POS, "probabilities": {JN.POS: 0.7, JN.NEG: 0.1, JN.NEUTRAL: 0.2}}) == pytest.approx(0.6)
    assert JN.tone({"choice": JN.POS}) is None


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "j.duckdb")
    migrate.migrate(c)
    c.execute(repository.HIST_DDL)
    c.execute(NEWS_DDL)
    rng = np.random.default_rng(0)
    px = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (len(DAYS), len(TICK))), axis=0)) * 10_000, index=DAYS, columns=TICK)
    long = px.stack().rename("adj_close").reset_index().rename(columns={"level_0": "date", "level_1": "ticker"})
    long["date"] = long["date"].dt.date
    long["close"] = long["adj_close"]
    repository.upsert("market.prices_daily", long[["ticker", "date", "close", "adj_close"]], ["ticker", "date"], c)
    repository.upsert("market.vn30_membership_hist",
                      pd.DataFrame({"ticker": TICK, "valid_from": [pd.Timestamp("2016-01-01").date()] * 4}), ["ticker", "valid_from"], c)
    news = [("AAA", f"/a{i}.chn", ANCHOR - pd.Timedelta(days=i), f"AAA tin {i}") for i in range(12)]
    news += [("BBB", "/future.chn", ANCHOR + pd.Timedelta(days=1), "BBB tin tương lai"),
             ("BBB", "/old.chn", DAYS[270], "BBB tin quá cũ"),
             ("CCC", "/c.chn", ANCHOR + pd.Timedelta(hours=20), "CCC tin tối ngày mốc")]
    repository.upsert("market.news_cafef", pd.DataFrame(news, columns=["ticker", "url", "published_at", "title"]), ["ticker", "url"], c)
    yield c
    engine.close()


def test_window_news_only_past_20_sessions_max_10(conn):
    """Chỉ tin đăng từ phiên thứ 20 tính lùi tới hết ngày mốc; tối đa 10 tin mới nhất mỗi mã."""
    w = JN.window_news(conn, ANCHOR, DAYS)
    assert set(w) == {"AAA", "CCC"}
    assert len(w["AAA"]) == 10 and list(w["AAA"]["url"][:2]) == ["/a0.chn", "/a1.chn"]


def test_run_and_score_frame_with_mock(conn):
    """Một lời gọi cho mỗi mã có tin; mã không tin → JEV = 0; lời gọi lỗi → mã bị bỏ; điểm = Σ (p_tốt − p_xấu)."""
    def answers(state, questions):
        p = {JN.NEUTRAL: 0.2, JN.POS: 0.7, JN.NEG: 0.1} if state["ma"] == "AAA" else {JN.NEUTRAL: 0.1, JN.POS: 0.1, JN.NEG: 0.8}
        return {k: {"choice": max(p, key=p.get), "probabilities": p} for k in questions}

    mock = MockJev(answers=answers)
    assert JN.run(conn, mock, [ANCHOR.date()], "t", log=lambda *a: None) == 2
    assert sorted(s["ma"] for s, _ in mock.calls) == ["AAA", "CCC"]
    px = repository.load_panel("2100-01-01", conn=conn)
    ev = pd.DataFrame(columns=["ticker", "event_code", "public_date", "action"])
    df = JN.score_frame(conn, "t", px, ev).set_index("ticker")
    assert df.loc["AAA", "JEV"] == pytest.approx(10 * 0.6) and df.loc["CCC", "JEV"] == pytest.approx(-0.7)
    assert df.loc["BBB", "JEV"] == 0.0 and set(df.index) == set(TICK)
    JN.run(conn, MockJev(fail="error"), [ANCHOR.date()], "t2", log=lambda *a: None)
    assert set(JN.score_frame(conn, "t2", px, ev)["ticker"]) == {"BBB", "DDD"}


def test_insider_score_window_and_codes():
    ev = pd.DataFrame({"ticker": ["A", "A", "A", "A", "B"], "event_code": ["DDIND", "DDRP", "DDINS", "DIV", "DDIND"],
                       "public_date": pd.to_datetime(["2020-03-01", "2020-03-05", "2019-11-01", "2020-03-02", "2020-03-11"]),
                       "action": ["Mua", "Bán", "Mua", None, "Mua"]})
    assert JN.insider_score(ev, "2020-03-10") == {"A": 0}


def test_holm():
    adj = JN.holm({"JEV": 0.03, "INS": 0.01})
    assert adj == {"INS": pytest.approx(0.02), "JEV": pytest.approx(0.03)}


def _synthetic(signal_strength, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2019-01-01", periods=80, freq="20B"):
        y = rng.normal(0, 1, 30)
        for i in range(30):
            rows.append({"date": d, "ticker": f"T{i}", "y": y[i], "JEV": signal_strength * y[i] + rng.normal(),
                         "INS": rng.normal(), "MOM": rng.normal(), "B3": rng.normal(), "B4": rng.normal(), "LEX": rng.normal(),
                         "in_sample": d < pd.Timestamp("2022-01-01")})
    df = pd.DataFrame(rows)
    df["up"] = (df["y"] - df.groupby("date")["y"].transform("mean") > 0).astype(int)
    return df


def test_evaluate_signal_vs_noise():
    """Điểm có tín hiệu đạt K1, K2, K3; điểm nhiễu không đạt K1."""
    res = JN.evaluate(_synthetic(1.0))
    assert res["out"]["JEV"]["K1"] and res["out"]["JEV"]["K2"] and res["logloss"]["JEV"]["K3"]
    assert not res["out"]["INS"]["K1"]
    assert res["logloss"]["JEV"]["mean"] < res["logloss"]["CONST"]["mean"] < 0.7


def test_role_check():
    lab = pd.DataFrame({"url": ["u1", "u2", "u3", "u4", "u5"], "title": ["lãi kỷ lục", "báo lỗ", "họp đại hội", "x", "y"],
                        "label": [JN.POS, JN.NEG, JN.NEUTRAL, JN.POS, JN.NEG]})
    r = JN.role_check(lab, {"u1": JN.POS, "u2": JN.NEG, "u3": JN.NEUTRAL, "u4": JN.POS})
    assert r["acc_jev"] == pytest.approx(0.8) and r["K0"] and r["missing"] == 1
    assert r["acc_lex"] == pytest.approx(0.6) and (r["only_jev"], r["only_lex"]) == (1, 0)
    assert json.dumps(r, default=float)
