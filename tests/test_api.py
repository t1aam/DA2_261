"""API FastAPI: TestClient trên DuckDB tạm với dữ liệu tổng hợp nhỏ của tests/test_ui.py.

Mỗi nhóm endpoint có ít nhất một test "số khớp hàm Python gốc" (dựng lại bằng chính `app/ui/*`); đầu vào sai → 422 tiếng Việt; file xuất đúng
media type; Jev/LLM không bị gọi khi chưa đủ cổng; không test nào gọi mạng (MockTransport, monkeypatch)."""
import dataclasses
import io
import json
import types

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.api import deps, routes_assistant, routes_eval, routes_monitor
from app.api.jsonutil import clean, frame
from app.api.main import app
from app.config import load_settings
from app.data import intraday
from app.db import engine, migrate, repository
from app.ui import assistant as A
from app.ui import basic
from app.ui import data as D
from app.ui import jev_live as JL
from app.ui import monitor as MON
from app.ui import scenario as SC
from scripts import prepare_demo
from tests.test_ui import FakeModel, seed, seed_backtest

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
HOLD = [["AAA", 100], ["CCC", 50]]


def setup_body(holdings=HOLD, **kw):
    s = D.default_setup()
    return {"capital": s.capital, "profile": s.profile, "risk_lambda": s.risk_lambda, "w_max": s.w_max, "g_max": s.g_max,
            "holdings": holdings, "view_model": "B4", **kw}


def py_setup(holdings=HOLD):
    return dataclasses.replace(D.default_setup(), holdings=tuple((t, float(n)) for t, n in holdings), view_model="B4")


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "api.duckdb"))
    monkeypatch.setenv("INTRADAY_DB_PATH", str(tmp_path / "no_such_intraday.sqlite"))
    engine.close()
    for c in (deps.BUNDLES, deps.MISC, deps.RECS):
        c.clear()
    c = engine.get_conn()
    migrate.migrate(c)
    seed(c)
    prepare_demo.prepare(c, models=(FakeModel,))
    monkeypatch.setattr(JL, "load_env", lambda *a, **k: None)
    monkeypatch.setattr(routes_assistant, "load_env", lambda *a, **k: None)
    monkeypatch.setattr(intraday, "latest_prices", lambda *a, **k: None)
    monkeypatch.setattr(intraday, "latest_index", lambda *a, **k: None)
    yield c
    engine.close()


@pytest.fixture
def client(conn):
    return TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False)


def bundle_py(conn, setup=None):
    _, views = D.load_live_views(conn)
    return D.build_bundle(conn, setup or py_setup(), views, deps.today())


def table(fr):
    """{giá trị cột đầu: {cột: giá trị}} từ {columns, rows} của API."""
    cols = fr["columns"]
    return {r[0]: dict(zip(cols[1:], r[1:], strict=True)) for r in fr["rows"]}


def counts(conn, *tables):
    return {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}


def test_clean_nan_inf_dates_and_frame():
    df = pd.DataFrame({"a": [1.0, float("nan"), float("inf")], "d": pd.to_datetime(["2026-01-02"] * 3)}, index=pd.Index(["x", "y", "z"], name="k"))
    out = clean({"v": np.float64("nan"), "i": np.int64(3), "t": pd.Timestamp("2026-01-02 09:30"), "f": frame(df), "n": [np.nan, 1.5]})
    assert out["v"] is None and out["i"] == 3 and out["t"] == "2026-01-02T09:30:00" and out["n"] == [None, 1.5]
    assert out["f"] == {"columns": ["k", "a", "d"], "rows": [["x", 1.0, "2026-01-02"], ["y", None, "2026-01-02"], ["z", None, "2026-01-02"]]}
    json.dumps(out, allow_nan=False)


def test_ttl_cache_lru_and_expiry():
    now = [0.0]
    c = deps.TTLCache(2, 10, clock=lambda: now[0])
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    now[0] = 11
    assert c.get("a") is None
    assert deps.BUNDLE_SIZE == 8 and deps.TTL_S == 600


def test_bundle_cache_reuses_object(conn):
    s = py_setup()
    assert deps.get_bundle(conn, s) is deps.get_bundle(conn, s)
    assert deps.get_bundle(conn, dataclasses.replace(s, w_max=0.3)) is not deps.get_bundle(conn, s)


def test_422_vietnamese_short_messages(client):
    cases = [
        {"capital": 0}, {"capital": 1e14}, {"profile": "x" * 501}, {"holdings": [["aaa", 1]]}, {"holdings": [["AAA", -1]]},
        {"holdings": [["AAA", 1]] * 31}, {"view_model": "B9"}, {"unknown": 1}, {"risk_lambda": "abc"}]
    for kw in cases:
        r = client.post("/api/setup/check", json=setup_body(**kw))
        assert r.status_code == 422, kw
        d = r.json()["detail"]
        assert d.startswith("Dữ liệu gửi lên không hợp lệ") and "Traceback" not in d and len(d) < 300, d
    nan = json.dumps(setup_body()).replace(str(D.default_setup().w_max), "NaN", 1)
    r = client.post("/api/setup/check", content=nan, headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["detail"].startswith("Dữ liệu")


def test_unknown_route_json_vietnamese(client):
    r = client.get("/api/khong-co")
    assert r.status_code == 404 and r.json() == {"detail": "Không tìm thấy."}


def test_no_schema_gives_503_without_path(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "empty.duckdb"))
    engine.close()
    try:
        r = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False).get("/api/status")
        assert r.status_code == 503 and "lược đồ" in r.json()["detail"] and str(tmp_path) not in r.text
    finally:
        engine.close()


def raiser(exc):
    def f(*a, **k):
        raise exc
    return f


def test_internal_errors_hide_paths_and_keys(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-bi-mat-123456")
    monkeypatch.setattr(D, "data_status", raiser(RuntimeError("C:\\Users\\a\\x.py sk-bi-mat-123456")))
    r = client.get("/api/status")
    assert r.status_code == 500 and "sk-bi-mat" not in r.text and "C:\\" not in r.text and "Traceback" not in r.text
    monkeypatch.setattr(D, "data_status", raiser(ValueError("lỗi ở C:\\Users\\a\\x.py và /home/u/data/x.csv sk-bi-mat-123456")))
    r = client.get("/api/status")
    assert r.status_code == 422 and "C:\\" not in r.text and "/home/u" not in r.text and "sk-bi-mat" not in r.text


def test_cors_only_for_vite_origins(client):
    ok = client.options("/api/status", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"
    ok2 = client.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert ok2.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    bad = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_status_matches_python(client, conn):
    r = client.get("/api/status").json()
    s = D.data_status(conn, deps.today())
    assert r["latest"] == str(s["latest"]) and r["lag"] == s["lag"] and r["n_latest"] == s["n_latest"] == 6
    assert r["locked"] is (s["lag"] > 1)


@pytest.mark.parametrize("period", ["W", "M", "Q"])
def test_overview_matches_python(client, conn, period):
    r = client.get("/api/market/overview", params={"period": period}).json()
    ov = D.market_overview(conn, period)
    assert r["index_return"]["VN30"] == pytest.approx(ov["index_return"]["VN30"])
    assert r["breadth"] == pytest.approx(ov["breadth"]) and r["period_start"] == str(ov["period_start"])
    assert r["kpis"][0]["value"] == D.fmt_pct(ov["index_return"]["VN30"]) and r["kpis"][2]["value"] == D.fmt_pct(ov["breadth"], 0)
    assert [x["name"] for x in r["top_gain"]] == list(ov["top_gain"].index)
    assert table(r["index_chart"])[str(ov["index_chart"].index[-1].date())]["VN30-Index"] == pytest.approx(ov["index_chart"]["VN30"].iloc[-1])


def test_overview_rejects_bad_period(client):
    assert client.get("/api/market/overview", params={"period": "X"}).status_code == 422


def test_market_info_and_defaults_match(client, conn):
    r = client.get("/api/market/info").json()
    as_of, _, last_px, sectors, _ = D.market_info(conn)
    assert [t["ticker"] for t in r["tickers"]] == sorted(last_px.index) and r["as_of"] == str(as_of)
    aaa = next(t for t in r["tickers"] if t["ticker"] == "AAA")
    assert aaa["last_price"] == pytest.approx(float(last_px["AAA"])) and aaa["sector"] == sectors["AAA"] and aaa["tradable"]
    d = client.get("/api/setup/defaults").json()
    s = load_settings()
    assert d["profiles"]["Cân bằng"]["risk_lambda"] == s["profiles"]["Cân bằng"]["lambda"]
    assert d["default"]["capital"] == D.default_setup().capital and len(d["questions"]) == 4


def test_suggest_profile_and_bad_answers(client):
    r = client.post("/api/setup/suggest-profile", json={"answers": [0, 0, 0, 0]}).json()
    assert r["profile"] == basic.profile_from_answers([0, 0, 0, 0]) == "Thận trọng"
    assert client.post("/api/setup/suggest-profile", json={"answers": [0, 0]}).status_code == 422
    bad = client.post("/api/setup/suggest-profile", json={"answers": [0, 0, 0, 9]})
    assert bad.status_code == 422 and "trả lời" in bad.json()["detail"]


def test_setup_check_ok_matches_python(client, conn):
    r = client.post("/api/setup/check", json=setup_body()).json()
    info = D.market_info(conn)
    d = D.default_setup()
    new, _ = D.check_setup(d.capital, d.profile, d.risk_lambda, d.w_max, d.g_max, pd.DataFrame(HOLD, columns=["ticker", "shares"]), info)
    assert r["ok"] and r["setup"]["holdings"] == [[t, float(n)] for t, n in new.holdings]
    value = sum(n * float(info[2][t]) for t, n in new.holdings)
    assert r["holdings_value"] == pytest.approx(value) and r["cash"] == pytest.approx(new.capital - value)


def test_setup_check_errors_match_python(client, conn):
    r = client.post("/api/setup/check", json=setup_body(w_max=0.1, holdings=[["ZZZ", 5], ["AAA", 10.5]])).json()
    d = D.default_setup()
    _, err = D.check_setup(d.capital, d.profile, d.risk_lambda, 0.1, d.g_max,
                           pd.DataFrame([("ZZZ", 5), ("AAA", 10.5)], columns=["ticker", "shares"]), D.market_info(conn))
    assert not r["ok"] and r["errors"] == err and r["setup"] is None and "g_max" in err and "holdings" in err


def test_dependent_endpoint_rejects_invalid_setup_with_message(client):
    r = client.post("/api/portfolio/candidates", json={"setup": setup_body(w_max=0.1)})
    assert r.status_code == 422 and "w_max" in r.json()["detail"]


def test_candidates_match_python(client, conn):
    r = client.post("/api/portfolio/candidates", params={"with_frontier": "true"}, json={"setup": setup_body()}).json()
    b = bundle_py(conn)
    cands, d, _ = D.evaluate(b)
    assert [c["name"] for c in r["candidates"]] == [c.name for c in cands]
    assert table(r["table_expert"]) == D.candidate_table(cands, d.events).to_dict("index")
    w = D.weight_table(b.ctx.tickers, {c.name: c.weights for c in cands})
    got = table(r["weights"])
    for t in w.index:
        for c in w.columns:
            assert got[t][c] == pytest.approx(w.loc[t, c])
    assert table(r["weights_fmt"])[w.index[0]] == w.map(D.fmt_pct).loc[w.index[0]].to_dict()
    f = D.frontier(b)
    assert r["frontier"]["curve"]["rows"][0][1:] == pytest.approx(list(f["curve"].iloc[0]))
    assert r["frontier"]["points"][cands[0].name]["vol"] == pytest.approx(cands[0].metrics["vol_h"])
    assert "Giữ nguyên" in {c["label"] for c in r["candidates"]} and r["view_note"] == b.view_note


SCEN = {"setup": setup_body(), "shock_ix_pct": -10, "shock_sec_pct": -15, "sector": "Ngân hàng", "hist_periods": [],
        "mc": {"n": 1000, "names": ["Gốc", "Sốc VN30"]}}


def test_scenarios_analyze_match_python(client, conn):
    r = client.post("/api/scenarios/analyze", json=SCEN)
    assert r.status_code == 200, r.text
    r = r.json()
    b = bundle_py(conn)
    scen = {"Gốc": (b.mu, b.sigma), "Sốc VN30": (D.shock_mu(b, "index", -0.10), b.sigma),
            "Sốc ngành Ngân hàng": (D.shock_mu(b, "sector", -0.15, "Ngân hàng"), b.sigma)}
    tab, w = D.scenario_table(b, scen)
    nav = float(b.ctx.nav)
    num = SC.scenario_numeric(w, scen, nav, b.ctx.shares * b.ctx.prices / nav)
    assert r["scenarios"] == list(scen) and r["errors"] == []
    assert table(r["decision_table"]) == tab.to_dict("index")
    assert table(r["risk"])["Sốc VN30"]["var95_vnd"] == pytest.approx(num.loc["Sốc VN30", "var95_vnd"])
    assert table(r["risk_fmt"])["Gốc"]["VaR 95% (đồng)"] == D.fmt_num(num.loc["Gốc", "var95_vnd"])
    assert r["shock_loss"]["value"] == pytest.approx(basic.shock_loss_vnd(w["Gốc"], b.beta, nav, -0.10))
    pnl = SC.stress_test(w[["Gốc"]], scen["Sốc VN30"], nav)["Gốc"]
    assert next(x for x in r["pnl_base"] if x["name"] == "Sốc VN30")["value"] == pytest.approx(pnl)
    mc = SC.monte_carlo(w["Sốc VN30"].to_numpy(float), *scen["Sốc VN30"], nav, n=1000, seed=20261125)
    assert table(r["monte_carlo"]["stats"])["Sốc VN30"]["var95"] == pytest.approx(mc["var95"])
    h = r["monte_carlo"]["histograms"]["Sốc VN30"]
    assert sum(h["counts"]) == 1000 and len(h["edges"]) == len(h["counts"]) + 1


def test_scenarios_combined_manual_and_history(client, conn):
    body = {**SCEN, "combined": [{"kind": "Mã", "target": "AAA", "shock_pct": -5}, {"kind": "VN30", "target": "", "shock_pct": -3}],
            "vol_mult": 1.5, "manual": [{"ticker": "BBB", "q_pct": 2.0}], "hist_periods": None, "mc": {"n": 1000}}
    r = client.post("/api/scenarios/analyze", json=body).json()
    assert {"Sốc kết hợp", "Nhận định tay"} <= set(r["scenarios"]) and r["errors"] == []
    b = bundle_py(conn)
    mu_c = SC.multi_shock_mu(b.mu, b.beta, list(b.ctx.tickers), b.ctx.sectors, [("ticker", "AAA", -0.05), ("index", "", -0.03)])
    scen = {"Gốc": (b.mu, b.sigma), "Sốc kết hợp": (mu_c, SC.shock_sigma(b.sigma, 1.5, 0.0))}
    _, w = D.scenario_table(b, scen)
    assert table(r["weights"])["AAA"]["Sốc kết hợp"] == pytest.approx(w.loc["AAA", "Sốc kết hợp"], nan_ok=True)


def test_scenarios_input_errors_reported_not_crash(client):
    body = {**SCEN, "combined": [{"kind": "Mã", "target": "ZZZ", "shock_pct": -5}],
            "manual": [{"ticker": "AAA", "q_pct": 1}, {"ticker": "AAA", "q_pct": 2}]}
    r = client.post("/api/scenarios/analyze", json=body).json()
    assert any("không khớp" in e for e in r["errors"]) and any("nhiều lần" in e for e in r["errors"])
    for bad in ({"shock_ix_pct": -100}, {"mc": {"n": 20001}}, {"mc": {"n": 99}}, {"vol_mult": 9}, {"combined": [{"kind": "Khác", "shock_pct": 1}]},
                {"manual": [{"ticker": "AAA", "q_pct": 1}] * 31}):
        assert client.post("/api/scenarios/analyze", json={**SCEN, **bad}).status_code == 422, bad


def test_scenario_exports_media_types(client):
    for kind, mt, name in (("xlsx", XLSX, "kich_ban_"), ("pdf", "application/pdf", "kich_ban_"), ("csv", "text/csv", "ty_trong_kich_ban_")):
        r = client.post(f"/api/scenarios/export/{kind}", json=SCEN)
        assert r.status_code == 200 and r.headers["content-type"].startswith(mt), (kind, r.text[:100])
        assert r.headers["content-disposition"].startswith(f'attachment; filename="{name}') and r.headers["content-disposition"].endswith(f'.{kind}"')
        if kind == "pdf":
            assert r.content[:5] == b"%PDF-"
        if kind == "csv":
            assert r.content.startswith(b"\xef\xbb\xbf") and b"AAA" in r.content
        if kind == "xlsx":
            assert {"Quyết định", "Rủi ro", "Tỷ trọng"} <= set(load_workbook(io.BytesIO(r.content)).sheetnames)
    assert client.post("/api/scenarios/export/zip", json=SCEN).status_code == 422


WI = {"setup": setup_body(), "alt": {"profile": "Tăng trưởng", "risk_lambda": 2.0, "w_max": 0.3, "g_max": 0.6}}


def test_whatif_matches_python_and_same_is_flagged(client, conn):
    r = client.post("/api/scenarios/whatif", json=WI).json()
    assert r["errors"] == {} and not r["same"] and {c["label"] for c in r["changed"]} >= {"Hồ sơ", "λ"}
    b, s = bundle_py(conn), py_setup()
    alt = dataclasses.replace(s, profile="Tăng trưởng", risk_lambda=2.0, w_max=0.3, g_max=0.6)
    b2 = D.rebind(b, s, alt)
    _, d1, o1 = D.evaluate(b2)
    _, d0, o0 = D.evaluate(b)
    cmp = SC.whatif_compare({"Hiện tại": {"setup": s, "decision": d0, "orders": o0, "w": d0.weights, "mu": b.mu, "sigma": b.sigma, "nav": b.ctx.nav}},
                            {"Thử": {"setup": alt, "decision": d1, "orders": o1, "w": d1.weights, "mu": b2.mu, "sigma": b2.sigma, "nav": alt.capital}})
    assert table(r["compare"])["VaR 95% (đồng)"]["Thử"] == pytest.approx(cmp.loc["VaR 95% (đồng)", "Thử"])
    assert r["cards"]["ret"] == D.fmt_pct(cmp.loc["Lợi suất kỳ vọng", "Thử"]) and r["cards"]["n_orders"] == str(len(o1))
    assert len(r["orders"]["rows"]) == len(o1)
    same_alt = {k: WI["setup"][k] for k in ("profile", "risk_lambda", "w_max", "g_max")}
    same = client.post("/api/scenarios/whatif", json={"setup": WI["setup"], "alt": same_alt}).json()
    assert same["same"] is True and "compare" not in same
    bad = client.post("/api/scenarios/whatif", json={**WI, "alt": {**WI["alt"], "w_max": 0.1}}).json()
    assert "g_max" in bad["errors"]


def test_whatif_exports(client):
    for kind, mt in (("xlsx", XLSX), ("pdf", "application/pdf"), ("csv", "text/csv")):
        r = client.post(f"/api/scenarios/whatif/export/{kind}", json=WI)
        assert r.status_code == 200 and r.headers["content-type"].startswith(mt) and "what_if_" in r.headers["content-disposition"]
    same_alt = {k: WI["setup"][k] for k in ("profile", "risk_lambda", "w_max", "g_max")}
    assert client.post("/api/scenarios/whatif/export/xlsx", json={"setup": WI["setup"], "alt": same_alt}).status_code == 409


def test_preview_matches_python_and_writes_nothing(client, conn):
    before = counts(conn, "dss.runs", "dss.decisions", "dss.orders")
    r = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()
    assert counts(conn, "dss.runs", "dss.decisions", "dss.orders") == before and r["run_id"] is None and not r["persisted"]
    _, d, orders = D.evaluate(bundle_py(conn))
    assert r["decision"]["action"] == d.action and r["decision"]["portfolio"] == d.portfolio
    assert [o["ticker"] for o in r["orders"]] == [o.ticker for o in orders]
    assert [o["shares"] for o in r["orders"]] == [o.shares for o in orders]


def test_preview_news_alerts_read_only(client, conn):
    """Tin Jev đã xếp là xấu của mã đang giữ hoặc sẽ giữ hiện ở news_alerts; không gọi Jev, lệnh và quyết định không đổi."""
    r0 = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()
    held = r0["news_alerts"]["tickers"]
    assert held and r0["news_alerts"]["items"] == []
    conn.execute("INSERT INTO market.news_cafef VALUES (?, '/x.chn', ?, 'Tin xấu'), (?, '/y.chn', ?, 'Tin thường')",
                 [held[0], r0["as_of"], held[0], r0["as_of"]])
    conn.execute("INSERT INTO dss.news_labels (ticker, url, choice, p_bad) VALUES (?, '/x.chn', 'tin_xau_cho_co_dong', 0.9), "
                 "(?, '/y.chn', 'trung_tinh_hoac_khong_lien_quan', 0.1)", [held[0], held[0]])
    before = counts(conn, "dss.jev_calls")
    r = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()
    assert [(i["ticker"], i["url"], i["p_bad"]) for i in r["news_alerts"]["items"]] == [(held[0], "/x.chn", 0.9)]
    assert r["news_alerts"]["n_news"] == 2 and r["news_alerts"]["n_labeled"] == 2
    assert r["orders"] == r0["orders"] and r["decision"] == r0["decision"] and counts(conn, "dss.jev_calls") == before


def test_run_writes_db_approval_and_exports(client, conn):
    r = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()
    rid = r["run_id"]
    assert rid.startswith("rec_") and r["persisted"]
    assert conn.execute("SELECT count(*) FROM dss.runs WHERE run_id = ?", [rid]).fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM dss.decisions WHERE run_id = ?", [rid]).fetchone()[0] >= 1
    _, d, orders = D.evaluate(bundle_py(conn))
    assert r["decision"]["portfolio"] == d.portfolio and [o["ticker"] for o in r["orders"]] == [o.ticker for o in orders]
    assert r["explain_plain"].startswith("Với hồ sơ") and r["explain"].startswith("Tại ngày dữ liệu")
    if "vol" in r["facts"]:
        assert r["vol"] == pytest.approx(r["facts"]["vol"]) and r["kpis"][0]["value"] == D.fmt_pct(r["exp_ret"])
    assert client.get(f"/api/recommendation/{rid}/approval").json()["approval"] is None
    ap = client.post(f"/api/recommendation/{rid}/approval", json={"decision": "APPROVE"}).json()
    assert ap["approval"]["decision"] == "APPROVE"
    assert conn.execute("SELECT decision FROM dss.approvals WHERE run_id = ?", [rid]).fetchone()[0] == "APPROVE"
    assert client.post(f"/api/recommendation/{rid}/approval", json={"decision": "SKIP"}).json()["approval"]["decision"] == "SKIP"
    assert client.post(f"/api/recommendation/{rid}/approval", json={"decision": "DELETE"}).status_code == 422
    x = client.get(f"/api/recommendation/{rid}/export/xlsx")
    assert x.headers["content-type"].startswith(XLSX) and x.headers["content-disposition"] == f'attachment; filename="khuyen_nghi_{rid}.xlsx"'
    assert "Tóm tắt" in load_workbook(io.BytesIO(x.content)).sheetnames
    p = client.get(f"/api/recommendation/{rid}/export/pdf")
    assert p.headers["content-type"].startswith("application/pdf") and p.content[:5] == b"%PDF-"
    c = client.get(f"/api/recommendation/{rid}/export/csv")
    assert c.headers["content-type"].startswith("text/csv") and f'filename="lenh_{rid}.csv"' in c.headers["content-disposition"]
    assert c.content.startswith(b"\xef\xbb\xbf")


def test_unknown_or_malformed_run_id(client):
    assert client.get("/api/recommendation/rec_khong_co/export/xlsx").status_code == 404
    assert client.post("/api/recommendation/rec_khong_co/approval", json={"decision": "APPROVE"}).status_code == 404
    assert client.get("/api/recommendation/a%20b/approval").status_code == 422
    assert client.get("/api/recommendation/" + "x" * 121 + "/approval").status_code == 422


def test_recommendation_get_reopens_run_and_404_when_expired(client):
    run = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()
    r = client.get(f"/api/recommendation/{run['run_id']}")
    assert r.status_code == 200
    again = r.json()
    for k in ("run_id", "as_of", "decision", "orders", "weights", "persisted"):
        assert again[k] == run[k]
    deps.RECS.clear()
    gone = client.get(f"/api/recommendation/{run['run_id']}")
    assert gone.status_code == 404 and "hết hạn" in gone.json()["detail"]


def test_jev_not_called_while_gate_closed(client, monkeypatch):
    calls = []
    monkeypatch.setattr(JL, "ask_jev", lambda *a, **k: calls.append(1))
    run = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()
    st = client.get("/api/recommendation/jev/status").json()
    assert st["allowed"] is False and st["reason"] == "no_key" and "OPENROUTER_API_KEY" in st["message"]
    r = client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": run["run_id"]})
    assert r.status_code == 403 and "khoá" in r.json()["detail"] and calls == []
    monkeypatch.setattr(JL, "budget_status", lambda c, env=None: (False, "budget", 1.0, 1.0))
    assert client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": run["run_id"]}).status_code == 403 and calls == []
    assert "Đã dùng" in client.get("/api/recommendation/jev/status").json()["message"]


def test_jev_called_once_when_gate_open_and_setup_must_match(client, conn, monkeypatch):
    calls = []
    fake = JL.JevLive("uijev_x", types.SimpleNamespace(verdict=None, portfolio=None, source="RULES"), None, [], {}, 0.1)
    monkeypatch.setattr(JL, "budget_status", lambda c, env=None: (True, None, 0.0, 1.0))
    monkeypatch.setattr(JL, "ask_jev", lambda c, b: calls.append(b) or fake)
    run = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()
    other = client.post("/api/recommendation/jev/ask", json={"setup": setup_body(holdings=[["BBB", 10]]), "run_id": run["run_id"]})
    assert other.status_code == 409 and calls == []
    r = client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": run["run_id"]})
    assert r.status_code == 200 and len(calls) == 1 and r.json()["answered"] is False and "Khuyến nghị ở trên không đổi" in r.json()["message"]
    assert counts(conn, "dss.decisions")["dss.decisions"] >= 1


def test_backtest_empty_then_with_run(client, conn):
    r = client.get("/api/backtest/runs").json()
    assert r["runs"] is None and "Chưa có kết quả backtest" in r["message"]
    seed_backtest(conn)
    runs = client.get("/api/backtest/runs").json()
    assert runs["runs"]["rows"][0][runs["runs"]["columns"].index("run_id")] == "bt_test"
    r = client.get("/api/backtest/runs/bt_test").json()
    rows = D.run_rows(conn, "bt_test")
    nav = D.run_nav(conn, "bt_test")
    assert [s["code"] for s in r["strategies"]] == ["B0", "B5"] and r["seed"] == 42 and r["jev_mode"] == "OFF"
    got = table(r["nav"])
    assert got[str(nav.index[-1])[:10]]["B5"] == pytest.approx(nav["B5"].iloc[-1]) and got[str(nav.index[0])[:10]]["B0"] == 100.0
    assert "VN30-Index" in r["nav"]["columns"] and r["performance"]["B0"]["ann_return"]["fmt"] == "12,00%"
    assert r["performance"]["B0"]["sharpe"]["fmt"] == D.metric_tables(rows)["Hiệu quả danh mục (đề cương)"].loc["B0", "sharpe"] == "0,600"
    assert table(r["basic_table"])["Chia đều (1/N) (B0)"]["Lợi suất năm"] == "12,00%"
    assert "Hiệu quả danh mục (đề cương)" in r["expert_tables"]
    assert table(r["drawdown"])[str(nav.index[-1])[:10]]["B0"] <= 0


def test_backtest_unknown_and_bad_id(client):
    assert client.get("/api/backtest/runs/khong_co").status_code == 404
    assert client.get("/api/backtest/runs/" + "x" * 200).status_code == 422
    assert client.get("/api/backtest/runs/a%20b").status_code == 422


def test_metrics_xlsx_download(client, tmp_path, monkeypatch):
    monkeypatch.setattr(routes_eval, "METRICS_XLSX", tmp_path / "no.xlsx")
    assert client.get("/api/backtest/metrics.xlsx").status_code == 404
    f = tmp_path / "metrics.xlsx"
    f.write_bytes(b"PK-gia")
    monkeypatch.setattr(routes_eval, "METRICS_XLSX", f)
    r = client.get("/api/backtest/metrics.xlsx")
    assert r.status_code == 200 and r.headers["content-type"].startswith(XLSX) and r.content == b"PK-gia"


def test_data_model_matches_python(client, conn):
    r = client.get("/api/data-model").json()
    s = D.data_status(conn, deps.today())
    assert r["kpis"][0]["value"] == D.fmt_date(s["latest"]) and r["status"]["n_latest"] == 6
    rid, sk = D.skill_table(conn)
    sk_t = r["skill"]["table"]
    assert r["skill"]["run_id"] == rid and len(sk_t["rows"]) == len(sk) == 6
    assert sum(1 for x in sk_t["rows"] if x[sk_t["columns"].index("kept")]) == int(sk["kept"].sum())
    assert r["jev_calls"] is None and r["jev_total_usd"] == 0.0 and r["registry"] is None and r["ingestion"] is None
    conn.execute("INSERT INTO dss.runs (run_id, mode, config, git_commit) VALUES ('r1', 'backtest', '{}', 'x')")
    conn.execute("INSERT INTO dss.jev_calls (call_id, date, run_id, status, usd, cache_hit) VALUES ('c1', current_date, 'r1', 'OK', 0.0123, false)")
    jc = client.get("/api/data-model").json()
    assert jc["jev_total_usd"] == pytest.approx(0.0123) and jc["jev_total_usd_fmt"] == D.fmt_num(0.0123, 4)


def monitor_body(**kw):
    return {"setup": setup_body(), "live": False, **kw}


def test_monitor_matches_python(client, conn):
    r = client.post("/api/monitor", json=monitor_body(cost={"AAA": 10000})).json()
    s = py_setup()
    close = repository.load_panel(D.latest_date(conn), field="close", conn=conn).ffill().iloc[-1].reindex(["AAA", "CCC"])
    pos = MON.positions(s.held, close, close, {"AAA": 10000.0, "CCC": 0.0})
    nav, cash = MON.nav_and_cash(s.capital, s.held, close, close)
    assert r["nav"] == pytest.approx(nav) and r["cash"] == pytest.approx(cash) and r["pnl"] == pytest.approx(float(pos["pnl"].sum()))
    assert r["nav_fmt"] == D.fmt_num(nav) and not r["is_live"] and r["target_ok"] is False and r["drift"] is None
    cols = r["positions"]["columns"]
    assert r["positions"]["rows"][0][cols.index("pnl")] == pytest.approx(pos["pnl"].iloc[0])
    assert r["curve60"]["columns"] == ["date", "Danh mục đang giữ", "VN30-Index"] and r["light"] in ("Xanh", "Vàng", "Đỏ")
    assert r["history"][0]["nav"] == pytest.approx(nav) and r["history_status"] == "none"
    r2 = client.post("/api/monitor", json=monitor_body(history=r["history"])).json()
    assert len(r2["history"]) == 1


def test_monitor_drift_after_recommendation_and_alerts(client):
    rec = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()
    r = client.post("/api/monitor", json=monitor_body(run_id=rec["run_id"], loss_pct=0.0)).json()
    assert r["target_ok"] and r["drift"] is not None and "Hiện tại" in r["drift"]["columns"]
    other = client.post("/api/monitor", json={**monitor_body(run_id=rec["run_id"]), "setup": setup_body(holdings=[["AAA", 99]])}).json()
    assert other["target_ok"] is False
    big = client.post("/api/monitor", json={"setup": setup_body(holdings=[["AAA", 20000]]), "live": False}).json()
    assert any(a["level"] == "tran" for a in big["alerts"]) and big["light"] == "Đỏ"


def test_monitor_live_prices_and_no_holdings(client, conn, monkeypatch):
    when = pd.Timestamp.now().normalize() + pd.Timedelta(hours=10)
    df = pd.DataFrame({"ticker": ["AAA", "CCC"], "price": [30000.0, 40000.0], "time": [when, when], "source": ["kho giả", "kho giả"]})
    monkeypatch.setattr(routes_monitor, "store_prices", lambda tickers: df)
    r = client.post("/api/monitor", json={"setup": setup_body(), "live": True}).json()
    s = py_setup()
    close = repository.load_panel(D.latest_date(conn), field="close", conn=conn).ffill().iloc[-1]
    nav, _ = MON.nav_and_cash(s.capital, s.held, pd.Series({"AAA": 30000.0, "CCC": 40000.0}), close)
    assert r["is_live"] and r["source"] == "kho giả" and r["nav"] == pytest.approx(nav)
    none = client.post("/api/monitor", json={"setup": setup_body(holdings=[]), "live": False})
    assert none.status_code == 422 and "Chưa có danh mục" in none.json()["detail"]
    too_long = [{"time": "2026-01-01T09:00:00", "nav": 1.0, "pnl": 0.0}] * 501
    assert client.post("/api/monitor", json={"setup": setup_body(), "history": too_long}).status_code == 422
    assert client.post("/api/monitor", json={"setup": setup_body(), "cost": {"aaa": 1}}).status_code == 422


def test_monitor_exports(client):
    x = client.post("/api/monitor/export/xlsx", json=monitor_body())
    assert x.status_code == 200 and x.headers["content-type"].startswith(XLSX) and "theo_doi_" in x.headers["content-disposition"]
    assert {"Tóm tắt", "Vị thế", "Cảnh báo"} <= set(load_workbook(io.BytesIO(x.content)).sheetnames)
    c = client.post("/api/monitor/export/csv", json=monitor_body())
    assert c.headers["content-type"].startswith("text/csv") and c.content.startswith(b"\xef\xbb\xbf") and b"AAA" in c.content
    assert client.post("/api/monitor/export/pdf", json=monitor_body()).status_code == 422


def no_network(monkeypatch):
    monkeypatch.setattr(A.httpx, "Client", raiser(AssertionError("không được gọi mạng")))


def test_assistant_offline_without_key(client, conn, monkeypatch):
    no_network(monkeypatch)
    st = client.get("/api/assistant/status").json()
    assert st["live"] is False and "khoá" in st["reason"] and st["model"] is None and set(st["quick"]) == set(A.QUICK)
    before = counts(conn, "dss.runs", "dss.decisions")
    ctx = A.ToolContext(conn, py_setup(), deps.today(), bundle_fn=lambda: bundle_py(conn))
    for kind in A.QUICK:
        out = client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": kind}).json()
        assert out["offline"] is True and out["live"] is False and out["content"] == A.offline_answer(kind, ctx)
    assert counts(conn, "dss.runs", "dss.decisions") == before
    free = client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "Hôm nay mua gì?"})
    assert free.status_code == 409 and "trả lời mẫu" in free.json()["detail"]
    assert client.post("/api/assistant/ask", json={"setup": setup_body()}).status_code == 422
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "khac"}).status_code == 422
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "x" * 1001}).status_code == 422


def test_assistant_conversations_do_not_mix(client, conn, monkeypatch):
    """Nguồn đã kiểm giữ theo `conversation_id`: hai hội thoại không lẫn; id lạ → hội thoại mới, không lỗi; trần LRU."""
    seen = []

    class Bot:
        available, budget, cfg = True, 1.0, {"model": "mock"}

        def spent(self):
            return 0.0

        def ask(self, question, history, ctx, known):
            seen.append(list(known))
            return A.Reply(True, text="ok", sources=[question], tools=[], unverified=[], usd=0.0, rounds=1)
    monkeypatch.setattr(routes_assistant, "make_bot", lambda c: Bot())

    def ask(q, cid=None):
        r = client.post("/api/assistant/ask", json={"setup": setup_body(), "question": q, **({"conversation_id": cid} if cid else {})})
        assert r.status_code == 200, r.text[:200]
        return r.json()
    a, b = ask("A1"), ask("B1")
    assert a["conversation_id"] != b["conversation_id"] and seen == [[], []]
    ask("A2", a["conversation_id"])
    ask("B2", b["conversation_id"])
    assert seen[2:] == [["A1"], ["B1"]]
    assert ask("X", "id-la-khong-ton-tai")["conversation_id"] != "id-la-khong-ton-tai" and seen[-1] == []
    monkeypatch.setattr(routes_assistant, "CONVERSATION_TTL", -1.0)
    ask("A3", a["conversation_id"])
    assert seen[-1] == []
    monkeypatch.setattr(routes_assistant, "MAX_CONVERSATIONS", 2)
    ids = [ask(f"Q{i}")["conversation_id"] for i in range(4)]
    assert len(routes_assistant._CONV) <= 2 and ids[0] not in routes_assistant._CONV


def test_assistant_with_fake_key_uses_mock_transport_only(client, conn, monkeypatch):
    key = "sk-test-khong-that-123"
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(200, json={"model": "mock", "choices": [{"message": {"role": "assistant", "content": "Dữ liệu đã cập nhật."}}],
                                         "usage": {"cost": 0.001, "prompt_tokens": 10, "completion_tokens": 5}})

    def bot_with(h):
        return lambda c: A.Assistant(c, api_key=key, budget_usd=1.0, transport=httpx.MockTransport(h))
    monkeypatch.setattr(routes_assistant, "make_bot", bot_with(handler))
    st = client.get("/api/assistant/status").json()
    assert st["live"] is True and key not in json.dumps(st)
    r = client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "Dữ liệu mới chưa?",
                                                "history": [{"role": "user", "content": "chào"}]})
    assert r.status_code == 200 and key not in r.text
    r = r.json()
    assert r["content"] == "Dữ liệu đã cập nhật." and r["offline"] is False and r["live"] is True and len(seen) == 1
    monkeypatch.setattr(routes_assistant, "make_bot", bot_with(lambda req: httpx.Response(500)))
    q = client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "du_lieu"}).json()
    assert q["offline"] is True and "trợ lý không phản hồi" in q["content"]
    conn.execute(A.DDL)
    conn.execute("INSERT INTO dss.assistant_calls (call_id, usd) VALUES ('c1', 5.0)")
    monkeypatch.setattr(routes_assistant, "make_bot", bot_with(handler))
    n = len(seen)
    out = client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "du_lieu"}).json()
    assert out["offline"] is True and len(seen) == n


def test_assistant_free_text_routed_by_jev_gets_template_answer(client, conn, monkeypatch):
    """Câu hỏi tự do Jev xếp được vào một câu hỏi nhanh → câu trả lời mẫu của câu hỏi đó, không gọi trợ lý sinh văn bản,
    kể cả khi không có khoá trợ lý; Jev không xếp được → đường cũ (409 khi không có khoá)."""
    no_network(monkeypatch)
    asked = []
    monkeypatch.setattr(routes_assistant, "route_question", lambda c, q: asked.append(q) or ("du_lieu", 0.97))
    ctx = A.ToolContext(conn, py_setup(), deps.today(), bundle_fn=lambda: bundle_py(conn))
    out = client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "data cập nhật tới ngày nào rồi"}).json()
    assert out["content"] == A.offline_answer("du_lieu", ctx) and out["offline"] is True and out["live"] is False
    assert out["jev_kind"] == A.QUICK["du_lieu"] and out["jev_p"] == 0.97 and asked == ["data cập nhật tới ngày nào rồi"]
    quick = client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "rui_ro"}).json()
    assert asked == ["data cập nhật tới ngày nào rồi"] and "jev_kind" not in quick
    monkeypatch.setattr(routes_assistant, "route_question", lambda c, q: (None, None))
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "Giá vàng?"}).status_code == 409


def test_health_and_openapi(client):
    assert client.get("/api/health").json() == {"ok": True}
    assert client.get("/api/openapi.json").status_code == 200


def test_every_data_endpoint_returns_strict_json(client, conn):
    """Không NaN/inf trong JSON ở các phản hồi lớn."""
    seed_backtest(conn)
    calls = [("get", "/api/status", None), ("get", "/api/market/overview", None), ("get", "/api/data-model", None),
             ("get", "/api/backtest/runs/bt_test", None), ("post", "/api/scenarios/analyze", SCEN),
             ("post", "/api/portfolio/candidates", {"setup": setup_body()}), ("post", "/api/monitor", monitor_body())]
    for m, path, body in calls:
        r = client.request(m, path, json=body)
        assert r.status_code == 200, (path, r.text[:200])
        json.loads(r.text, parse_constant=raiser(AssertionError(path)))
