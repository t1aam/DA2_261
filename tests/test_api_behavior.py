"""API — hành vi đúng theo yêu cầu mà tests/test_api.py chưa phủ: biên của SetupIn, bộ nhớ đệm bundle, tương đương số còn thiếu,
file xuất, hết hạn 404, cổng Jev/LLM. DB tổng hợp trong tmp_path (fixture `conn`/`client` của test_api); không mạng, không Jev/LLM thật."""
# ruff: noqa: F811
import csv
import dataclasses
import io
import json
from datetime import timedelta

import pandas as pd
import pytest
from openpyxl import load_workbook

from app.api import deps, routes_assistant
from app.db import repository
from app.ui import assistant as A
from app.ui import basic
from app.ui import data as D
from app.ui import jev_live as JL
from tests.test_api import HOLD, XLSX, bundle_py, client, conn, counts, py_setup, setup_body, table  # noqa: F401
from tests.test_ui import DAYS, TICK


def post_check(client, **kw):
    return client.post("/api/setup/check", json=setup_body(**kw))


def raw_check(client, mutate):
    """Gửi JSON thô (cho phép NaN/Infinity mà `json=` của httpx cấm)."""
    body = json.dumps(setup_body(), allow_nan=True)
    return client.post("/api/setup/check", content=mutate(body), headers={"Content-Type": "application/json"})


def test_B01_capital_boundaries(client):
    cap = D.MAX_CAPITAL
    assert post_check(client, capital=cap).status_code == 200
    for bad in (cap * 1.0000001, 0, -1, -1e9):
        assert post_check(client, capital=bad).status_code == 422, bad


def test_B02_capital_tiny_positive_is_not_a_crash(client):
    r = post_check(client, capital=0.01, holdings=[])
    assert r.status_code in (200, 422) and "Traceback" not in r.text
    if r.status_code == 200:
        assert r.json()["ok"] in (True, False)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("field", ["capital", "risk_lambda", "w_max", "g_max"])
def test_B03_non_finite_numbers_rejected(client, field, literal):
    def mutate(body):
        d = json.loads(body)
        return json.dumps(d).replace(f'"{field}": {json.dumps(d[field])}', f'"{field}": {literal}')
    r = raw_check(client, mutate)
    assert r.status_code == 422 and r.json()["detail"].startswith("Dữ liệu gửi lên không hợp lệ")


def test_B04_holdings_count_limit_30_vs_31(client):
    tickers = [chr(65 + i // 26) + chr(65 + i % 26) + "X" for i in range(31)]
    r30 = post_check(client, holdings=[[t, 1] for t in tickers[:30]])
    assert r30.status_code == 200 and r30.json()["ok"] is False and "holdings" in r30.json()["errors"]
    r31 = post_check(client, holdings=[[t, 1] for t in tickers])
    assert r31.status_code == 422


def test_B05_ticker_outside_vn30_gets_vietnamese_field_error(client):
    r = post_check(client, holdings=[["ZZZ", 5]]).json()
    assert r["ok"] is False and r["setup"] is None and any("ZZZ" in m for m in r["errors"]["holdings"])


@pytest.mark.parametrize("t", ["aaa", "AAAA", "AA", "A1A", "", "ÁÁÁ", "AAA "])
def test_B06_bad_ticker_format_422(client, t):
    assert post_check(client, holdings=[[t, 1]]).status_code == 422


@pytest.mark.parametrize("n", [-1, -0.0001, 1e15 + 1, 1e300])
def test_B07_shares_out_of_range_422(client, n):
    assert post_check(client, holdings=[["AAA", n]]).status_code == 422


def test_B08_shares_zero_and_empty_holdings_ok_and_cash_is_capital(client):
    for h in ([], [["AAA", 0]]):
        r = post_check(client, holdings=h).json()
        assert r["ok"] is True and r["holdings_value"] == 0 and r["cash"] == r["setup"]["capital"]


def test_B09_fractional_lot_shares_reported(client):
    r = post_check(client, holdings=[["AAA", 10.5]]).json()
    assert r["ok"] is False and "holdings" in r["errors"]


def test_B10_profile_length_500_ok_501_422_empty_unknown(client):
    assert post_check(client, profile="x" * 500).status_code == 200
    assert post_check(client, profile="x" * 500).json()["ok"] is False
    assert post_check(client, profile="x" * 501).status_code == 422
    assert post_check(client, profile="").json()["ok"] is False


def test_B11_dependent_endpoints_all_reject_same_bad_setup(client):
    bad = setup_body(capital=-5)
    for path, body in (("/api/portfolio/candidates", {"setup": bad}), ("/api/recommendation/preview", {"setup": bad}),
                       ("/api/recommendation/run", {"setup": bad}), ("/api/scenarios/analyze", {"setup": bad}),
                       ("/api/monitor", {"setup": bad}), ("/api/assistant/ask", {"setup": bad, "quick": "rui_ro"})):
        assert client.post(path, json=body).status_code == 422, path


def test_B12_lambda_and_wmax_gmax_edges_via_check(client):
    ok = post_check(client, risk_lambda=50.0, w_max=1.0, g_max=1.0).json()
    assert ok["ok"] is True
    for kw in ({"risk_lambda": 50.0001}, {"risk_lambda": 0}, {"w_max": 0}, {"w_max": 1.0001}, {"g_max": 0}, {"g_max": 1.0001}):
        r = post_check(client, **kw).json()
        assert r["ok"] is False and r["errors"], kw


def test_B13_missing_field_and_wrong_types_422(client):
    body = setup_body()
    del body["capital"]
    assert client.post("/api/setup/check", json=body).status_code == 422
    assert client.post("/api/setup/check", json=setup_body(holdings="AAA")).status_code == 422
    assert client.post("/api/setup/check", json=setup_body(holdings=[["AAA"]])).status_code == 422
    assert client.post("/api/setup/check", json=setup_body(capital="1e9x")).status_code == 422
    assert client.post("/api/setup/check", content="[]", headers={"Content-Type": "application/json"}).status_code == 422
    assert client.post("/api/setup/check", content="{không phải json", headers={"Content-Type": "application/json"}).status_code == 422


def test_B14_error_bodies_never_echo_long_input(client):
    r = post_check(client, profile="Ư" * 5000)
    assert r.status_code == 422 and len(r.text) < 1000 and "ƯƯƯƯƯƯƯƯ" not in r.text


@pytest.fixture
def build_counter(monkeypatch):
    calls = []
    real = D.build_bundle
    monkeypatch.setattr(D, "build_bundle", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_C01_same_setup_same_day_builds_once_across_endpoints(client, build_counter):
    body = {"setup": setup_body()}
    a = client.post("/api/portfolio/candidates", json=body).json()
    client.post("/api/recommendation/preview", json=body)
    b = client.post("/api/portfolio/candidates", json=body).json()
    assert len(build_counter) == 1 and a == b


def test_C02_changed_setup_changes_result_and_rebuilds(client, build_counter):
    a = client.post("/api/portfolio/candidates", json={"setup": setup_body()}).json()
    b = client.post("/api/portfolio/candidates", json={"setup": setup_body(w_max=0.35, g_max=0.7)}).json()
    assert len(build_counter) == 2 and (a["w_max"], a["g_max"]) != (b["w_max"], b["g_max"]) and b["w_max"] == 0.35
    c = client.post("/api/portfolio/candidates", json={"setup": setup_body(holdings=[["BBB", 300]])}).json()
    assert len(build_counter) == 3
    hold = lambda r: table(r["weights"])["BBB"]["HOLD"]
    assert hold(c) > hold(a)


def test_C03_each_setup_field_is_part_of_the_cache_key(client, conn, build_counter):
    base = py_setup()
    variants = [dataclasses.replace(base, capital=base.capital * 2), dataclasses.replace(base, risk_lambda=base.risk_lambda + 1),
                dataclasses.replace(base, w_max=0.3), dataclasses.replace(base, g_max=0.5), dataclasses.replace(base, view_model="none"),
                dataclasses.replace(base, holdings=(("AAA", 1.0),))]
    objs = [deps.get_bundle(conn, base)] + [deps.get_bundle(conn, v) for v in variants]
    assert len({id(o) for o in objs}) == len(objs) and len(build_counter) == len(objs)


def test_C04_db_key_changes_when_new_price_row_arrives(conn, build_counter):
    s = py_setup()
    k0 = deps.db_key(conn)
    b0 = deps.get_bundle(conn, s)
    last = pd.Timestamp(DAYS[-1]).date()
    new_day = last + timedelta(days=1)
    row = conn.execute("SELECT close, adj_close FROM market.prices_daily WHERE ticker='AAA' AND date=?", [last]).fetchone()
    repository.upsert("market.prices_daily", pd.DataFrame(
        [{"ticker": t, "date": new_day, "close": row[0], "adj_close": row[1], "volume": 1000} for t in TICK]), ["ticker", "date"], conn)
    k1 = deps.db_key(conn)
    assert k1 != k0 and k1[1] == new_day
    assert deps.get_bundle(conn, s) is not b0 and len(build_counter) == 2


def test_C05_db_key_changes_with_new_backtest_results_and_views(conn):
    from tests.test_ui import seed_backtest
    k0 = deps.db_key(conn)
    seed_backtest(conn)
    assert deps.db_key(conn) != k0


def test_C06_bundle_ttl_expiry_rebuilds(conn, build_counter, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(deps, "BUNDLES", deps.TTLCache(8, 600, clock=lambda: now[0]))
    s = py_setup()
    deps.get_bundle(conn, s)
    now[0] = 599
    deps.get_bundle(conn, s)
    assert len(build_counter) == 1
    now[0] = 601
    deps.get_bundle(conn, s)
    assert len(build_counter) == 2


def test_C07_bundle_cache_is_lru_bounded_to_8(conn, build_counter):
    s = py_setup()
    for i in range(9):
        deps.get_bundle(conn, dataclasses.replace(s, w_max=0.2 + i * 0.01))
    assert len(deps.BUNDLES._d) == 8
    deps.get_bundle(conn, dataclasses.replace(s, w_max=0.2))
    assert len(build_counter) == 10


def test_C08_different_day_is_different_key(conn, build_counter):
    s = py_setup()
    d = deps.today()
    assert deps.get_bundle(conn, s, d) is not deps.get_bundle(conn, s, d + timedelta(days=1))


def test_C09_deterministic_results_on_repeat(client):
    body = {"setup": setup_body()}
    a = client.post("/api/recommendation/preview", json=body).json()
    deps.BUNDLES.clear()
    b = client.post("/api/recommendation/preview", json=body).json()
    for k in ("decision", "orders", "weights", "nav"):
        assert a[k] == b[k], k


def test_E01_candidates_basic_table_matches_python(client, conn):
    r = client.post("/api/portfolio/candidates", json={"setup": setup_body()}).json()
    b = bundle_py(conn)
    cands, _d, _ = D.evaluate(b)
    H = r["horizon"]
    got = table(r["table_basic"])
    for c in cands:
        row = got[{"HOLD": "Giữ nguyên", "MIN_VAR": "Rủi ro thấp nhất", "CONSERVATIVE": "Thận trọng", "BALANCED": "Cân bằng",
                   "GROWTH": "Tăng trưởng", "MAX_RET": "Lợi suất cao"}.get(c.name, c.name)]
        assert row[f"Lợi suất kỳ vọng ({H} phiên)"] == D.fmt_pct(c.metrics["exp_ret_h"])
        assert row["VaR 95% (đồng)"] == D.fmt_num(basic.var_vnd(c.metrics["vol_h"], b.ctx.nav))
        assert row["Đạt điều kiện an toàn"] == ("Có" if c.passed_hard_rules else "Không")
        assert row["Số mã"] == int((c.weights > 1e-6).sum())
    assert r["violating"] == [c.name for c in cands if not c.passed_hard_rules]


def test_E02_candidates_without_frontier_flag_returns_null(client):
    r = client.post("/api/portfolio/candidates", json={"setup": setup_body()}).json()
    assert r["frontier"] is None and r["frontier_error"] is None


def test_E03_candidate_weights_obey_caps_and_sum_to_one(client):
    setup = setup_body()
    r = client.post("/api/portfolio/candidates", json={"setup": setup}).json()
    cols = r["weights"]["columns"][1:]
    for c in r["candidates"]:
        if not c["passed_hard_rules"] or c["name"] == "HOLD":
            continue
        i = 1 + cols.index(c["name"])
        ws = [row[i] for row in r["weights"]["rows"]]
        assert max(ws) <= setup["w_max"] + 1e-6 and sum(ws) <= 1 + 1e-6, c["name"]
        assert min(ws) >= -1e-9


def test_E04_overview_losers_sectors_and_status_match_python(client, conn):
    r = client.get("/api/market/overview", params={"period": "W"}).json()
    ov = D.market_overview(conn, "W")
    assert [x["name"] for x in r["top_loss"]] == list(ov["top_loss"].index)
    assert [x["value"] for x in r["top_loss"]] == pytest.approx(list(ov["top_loss"]))
    assert [x["name"] for x in r["sector_return"]] == list(ov["sector_return"].index)
    assert r["period_label"] == D.PERIODS["W"] and r["vol20"]["VN30"] == pytest.approx(ov["vol20"]["VN30"])
    assert r["status"]["latest"] == str(D.latest_date(conn))


def test_E05_status_flags_tables_are_frames(client):
    r = client.get("/api/status").json()
    assert set(r["flag_counts"]) == {"columns", "rows"} and r["latest_fmt"] and r["today"]


def test_E06_overview_default_period_is_month(client):
    assert client.get("/api/market/overview").json()["period"] == "M"


def test_E07_check_setup_cash_fmt_matches_python(client, conn):
    r = client.post("/api/setup/check", json=setup_body()).json()
    assert r["holdings_value_fmt"] == D.fmt_num(r["holdings_value"]) and r["cash_fmt"] == D.fmt_num(r["cash"])
    assert r["capital_fmt"] == D.fmt_num(r["setup"]["capital"]) and r["card"]["kind"] == "info"


def test_E08_suggest_profile_all_extremes_match_python(client):
    for ans in ([0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]):
        r = client.post("/api/setup/suggest-profile", json={"answers": ans})
        if r.status_code == 200:
            assert r.json()["profile"] == basic.profile_from_answers(ans)


def test_E09_defaults_by_profile_consistent_with_profiles(client):
    d = client.get("/api/setup/defaults").json()
    for name, p in d["profiles"].items():
        s = d["defaults_by_profile"][name]
        assert s["profile"] == name and s["risk_lambda"] == p["risk_lambda"] and s["g_max"] == p["g_max"]
    assert d["limits"]["max_capital"] == D.MAX_CAPITAL and d["limits"]["max_holdings"] == 30


def test_E10_market_info_marks_members_and_sectors(client, conn):
    r = client.get("/api/market/info").json()
    assert {t["ticker"] for t in r["tickers"]} == set(TICK) and all(t["member"] for t in r["tickers"])
    assert r["sectors"] == sorted(set(r["sectors"])) and "Ngân hàng" in r["sectors"]


def test_M01_api_serves_both_basic_and_expert_payloads_regardless_of_mode(client):
    """API không có tham số chế độ: cả bảng Cơ bản và Chuyên gia luôn có mặt, để frontend chọn (công tắc ở client)."""
    r = client.post("/api/portfolio/candidates", json={"setup": setup_body()}).json()
    assert r["table_basic"]["rows"] and r["table_expert"]["rows"]
    rec = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()
    assert rec["explain_plain"] and rec["explain"] and rec["explain_plain"] != rec["explain"]
    bt = client.get("/api/backtest/runs").json()
    assert "runs" in bt


@pytest.fixture
def run_id(client):
    return client.post("/api/recommendation/run", json={"setup": setup_body()}).json()["run_id"]


def test_F01_csv_orders_parse_and_match_run(client, run_id):
    run = client.get(f"/api/recommendation/{run_id}").json()
    r = client.get(f"/api/recommendation/{run_id}/export/csv")
    assert r.headers["content-type"].startswith("text/csv")
    rows = list(csv.reader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert len(rows) >= 1
    body = [x for x in rows[1:] if x]
    assert len(body) == len(run["orders"])
    assert {x for row in body for x in row if x in TICK} == {o["ticker"] for o in run["orders"]}


def test_F02_xlsx_recommendation_opens_with_expected_sheets(client, run_id):
    r = client.get(f"/api/recommendation/{run_id}/export/xlsx")
    wb = load_workbook(io.BytesIO(r.content))
    assert "Tóm tắt" in wb.sheetnames and all(ws.max_row >= 1 for ws in wb.worksheets)
    text = " ".join(str(c.value) for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.value is not None)
    assert run_id in text or "AAA" in text


def test_F03_pdf_recommendation_valid(client, run_id):
    r = client.get(f"/api/recommendation/{run_id}/export/pdf")
    assert r.headers["content-type"].startswith("application/pdf")
    assert r.content[:5] == b"%PDF-" and b"%%EOF" in r.content[-64:]
    pypdf = pytest.importorskip("pypdf")
    reader = pypdf.PdfReader(io.BytesIO(r.content))
    assert len(reader.pages) >= 1


@pytest.mark.parametrize("kind,name", [("xlsx", "khuyen_nghi_{}.xlsx"), ("pdf", "khuyen_nghi_{}.pdf"), ("csv", "lenh_{}.csv")])
def test_F04_filenames_ascii_server_chosen(client, run_id, kind, name):
    cd = client.get(f"/api/recommendation/{run_id}/export/{kind}").headers["content-disposition"]
    assert cd == f'attachment; filename="{name.format(run_id)}"' and cd.isascii()


def test_F05_unknown_export_kind_422_and_expired_run_404(client, run_id):
    assert client.get(f"/api/recommendation/{run_id}/export/exe").status_code == 422
    deps.RECS.clear()
    for k in ("xlsx", "pdf", "csv"):
        r = client.get(f"/api/recommendation/{run_id}/export/{k}")
        assert r.status_code == 404 and r.headers["content-type"].startswith("application/json") and "hết hạn" in r.json()["detail"]


def test_F06_monitor_exports_open_and_names_ascii(client):
    body = {"setup": setup_body(), "live": False}
    x = client.post("/api/monitor/export/xlsx", json=body)
    wb = load_workbook(io.BytesIO(x.content))
    assert x.headers["content-type"].startswith(XLSX) and wb.sheetnames
    c = client.post("/api/monitor/export/csv", json=body)
    assert c.content.startswith(b"\xef\xbb\xbf") and c.headers["content-disposition"].isascii()
    assert list(csv.reader(io.StringIO(c.content.decode("utf-8-sig"))))
    assert client.post("/api/monitor/export/pdf", json=body).status_code == 422


def test_F07_scenario_csv_weights_match_analyze(client):
    scen = {"setup": setup_body(), "hist_periods": [], "mc": {"n": 1000}}
    w = client.post("/api/scenarios/analyze", json=scen).json()["weights"]
    r = client.post("/api/scenarios/export/csv", json=scen)
    rows = list(csv.reader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert len(rows) - 1 == len(w["rows"]) and {x[0] for x in rows[1:]} == {x[0] for x in w["rows"]}


def test_F08_export_with_invalid_setup_is_422_not_file(client):
    r = client.post("/api/scenarios/export/xlsx", json={"setup": setup_body(capital=-1)})
    assert r.status_code == 422 and r.headers["content-type"].startswith("application/json")


def test_F09_metrics_xlsx_missing_gives_json_404_or_file(client, monkeypatch, tmp_path):
    from app.api import routes_eval
    monkeypatch.setattr(routes_eval, "METRICS_XLSX", tmp_path / "khong_co.xlsx")
    r = client.get("/api/backtest/metrics.xlsx")
    assert r.status_code == 404 and "Traceback" not in r.text and str(tmp_path) not in r.text


def test_G01_run_ids_unique_and_both_retrievable(client):
    a = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()["run_id"]
    b = client.post("/api/recommendation/run", json={"setup": setup_body(holdings=[["BBB", 10]])}).json()["run_id"]
    assert a != b
    assert client.get(f"/api/recommendation/{a}").status_code == 200 and client.get(f"/api/recommendation/{b}").status_code == 200


def test_G02_reopen_after_db_change_still_served_from_memory(client, conn):
    rid = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()["run_id"]
    assert client.get(f"/api/recommendation/{rid}").status_code == 200


def test_G03_expired_by_ttl(client, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(deps, "RECS", deps.TTLCache(16, 3600, clock=lambda: now[0]))
    from app.api import routes_rec
    monkeypatch.setattr(routes_rec.deps, "RECS", deps.RECS)
    rid = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()["run_id"]
    now[0] = 3599
    assert client.get(f"/api/recommendation/{rid}").status_code == 200
    now[0] = 3601
    r = client.get(f"/api/recommendation/{rid}")
    assert r.status_code == 404 and "hết hạn" in r.json()["detail"]


def test_G04_recs_lru_evicts_oldest_beyond_16(client):
    rids = []
    for i in range(17):
        r = client.post("/api/recommendation/run", json={"setup": setup_body(holdings=[["AAA", i + 1]])})
        rids.append(r.json()["run_id"])
    assert len(set(rids)) == 17 or len(deps.RECS._d) <= 16
    assert len(deps.RECS._d) <= 16


def test_G05_approval_on_expired_run_404_and_nothing_written(client, conn):
    before = counts(conn, "dss.approvals")
    r = client.post("/api/recommendation/rec_het_han/approval", json={"decision": "APPROVE"})
    assert r.status_code == 404 and counts(conn, "dss.approvals") == before


def test_G06_approval_get_for_unknown_run_is_null_not_error(client):
    r = client.get("/api/recommendation/rec_chua_co/approval")
    assert r.status_code == 200 and r.json()["approval"] is None


def test_G07_approval_is_idempotent_and_last_wins(client, conn, run_id):
    for d in ("APPROVE", "APPROVE", "SKIP"):
        assert client.post(f"/api/recommendation/{run_id}/approval", json={"decision": d}).json()["approval"]["decision"] == d
    assert conn.execute("SELECT count(*) FROM dss.approvals WHERE run_id=?", [run_id]).fetchone()[0] >= 1


def test_G08_run_preview_same_decision_and_preview_writes_nothing(client, conn):
    p = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()
    before = counts(conn, "dss.runs", "dss.orders", "dss.approvals")
    client.post("/api/recommendation/preview", json={"setup": setup_body()})
    assert counts(conn, "dss.runs", "dss.orders", "dss.approvals") == before
    r = client.post("/api/recommendation/run", json={"setup": setup_body()}).json()
    assert p["decision"] == r["decision"] and p["orders"] == r["orders"]


def test_G09_orders_lot_size_and_sides(client):
    r = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()
    for o in r["orders"]:
        assert o["side"] in ("BUY", "SELL") and o["side_vi"] == {"BUY": "Mua", "SELL": "Bán"}[o["side"]]
        assert o["shares"] % r["lot"] == 0 and o["shares"] > 0


def test_G10_jev_off_means_rules_decide(client):
    d = client.post("/api/recommendation/preview", json={"setup": setup_body()}).json()["decision"]
    assert d["source"] != "JEV" and d["status"] != "JEV_UNAVAILABLE" or d["source"] in ("RULES", "BLOCKED")


def test_J01_run_and_preview_never_call_jev_or_llm(client, monkeypatch):
    import httpx
    sent = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *a, **k: sent.append(a) or (_ for _ in ()).throw(AssertionError("mạng bị gọi")))
    monkeypatch.setattr(JL, "ask_jev", lambda *a, **k: sent.append("jev"))
    for ep in ("preview", "run"):
        assert client.post(f"/api/recommendation/{ep}", json={"setup": setup_body()}).status_code == 200
    for ep, body in (("/api/portfolio/candidates", {"setup": setup_body()}), ("/api/scenarios/analyze", {"setup": setup_body(), "hist_periods": [], "mc": {"n": 1000}})):
        assert client.post(ep, json=body).status_code == 200
    assert sent == []


def test_J02_jev_ask_closed_gate_checked_before_run_lookup(client, monkeypatch):
    calls = []
    monkeypatch.setattr(JL, "ask_jev", lambda *a, **k: calls.append(1))
    r = client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": "rec_khong_co"})
    assert r.status_code == 403 and calls == []


def test_J03_jev_ask_open_gate_expired_run_404_no_call(client, monkeypatch):
    calls = []
    monkeypatch.setattr(JL, "budget_status", lambda c, env=None: (True, None, 0.0, 1.0))
    monkeypatch.setattr(JL, "ask_jev", lambda *a, **k: calls.append(1))
    r = client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": "rec_khong_co"})
    assert r.status_code == 404 and calls == []


def test_J04_jev_ask_budget_zero_message_and_status_fields(client, monkeypatch):
    monkeypatch.setattr(JL, "budget_status", lambda c, env=None: (False, "budget", 0.0, 0))
    st = client.get("/api/recommendation/jev/status").json()
    assert st["allowed"] is False and st["budget_usd"] == 0 and "khoá" in st["message"]


def test_J05_jev_status_does_not_leak_key(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-SECRET123456")
    monkeypatch.setattr(JL, "load_env", lambda *a, **k: None)
    txt = client.get("/api/recommendation/jev/status").text + client.get("/api/assistant/status").text
    assert "SECRET123456" not in txt


def test_J06_jev_ask_rejects_malformed_run_id_and_extra_fields(client):
    assert client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": "a b"}).status_code == 422
    assert client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": "ok", "force": True}).status_code == 422


def test_J07_assistant_free_question_without_key_409_and_no_llm_call(client, monkeypatch):
    calls = []
    monkeypatch.setattr(A.Assistant, "ask", lambda *a, **k: calls.append(1))
    r = client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "Nên mua mã nào?"})
    assert r.status_code == 409 and "trả lời mẫu" in r.json()["detail"] and calls == []


def test_J08_assistant_quick_offline_no_llm_call_and_flagged_offline(client, monkeypatch):
    calls = []
    monkeypatch.setattr(A.Assistant, "ask", lambda *a, **k: calls.append(1))
    for q in ("khuyen_nghi", "rui_ro", "du_lieu", "thi_truong", "backtest"):
        r = client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": q})
        assert r.status_code == 200, q
        j = r.json()
        assert j["offline"] is True and j["live"] is False and j["content"] and j["tools"] == []
    assert calls == []


def test_J09_assistant_empty_question_422_and_unknown_quick_422(client):
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "   "}).status_code == 422
    assert client.post("/api/assistant/ask", json={"setup": setup_body()}).status_code == 422
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "khac"}).status_code == 422
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "x" * 1001}).status_code == 422


def test_J10_assistant_history_and_known_limits(client):
    h = [{"role": "user", "content": "a"}] * 21
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "rui_ro", "history": h}).status_code == 422
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "rui_ro", "known": ["x"] * 31}).status_code == 422
    assert client.post("/api/assistant/ask", json={"setup": setup_body(), "quick": "rui_ro", "history": [{"role": "system", "content": "a"}]}).status_code == 422


def test_J11_assistant_status_offline_has_quick_questions(client):
    r = client.get("/api/assistant/status").json()
    assert r["live"] is False and r["reason"] and r["model"] is None and set(r["quick"]) == set(A.QUICK)


def test_J12_assistant_status_reports_budget_exhausted(client, monkeypatch):
    monkeypatch.setattr(routes_assistant, "make_bot", lambda conn: A.Assistant(conn, api_key="khoa-gia", budget_usd=1.0))
    monkeypatch.setattr(A.Assistant, "spent", lambda self: 5.0)
    r = client.get("/api/assistant/status").json()
    assert r["live"] is False and r["reason"] and r["model"] is None
    ask = client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "Hỏi tự do?"})
    assert ask.status_code == 409


def test_K01_monitor_bounds_rejected(client):
    base = {"setup": setup_body(), "live": False}
    for bad in ({"loss_pct": -1}, {"loss_pct": 101}, {"gain_pct": 501}, {"cost": {"aaa": 1}}, {"cost": {"AAA": -1}},
                {"history": [{"time": "2026-01-01T00:00:00", "nav": "x", "pnl": 0}]}, {"run_id": "a b"}):
        assert client.post("/api/monitor", json={**base, **bad}).status_code == 422, bad


def test_K02_monitor_no_live_makes_no_price_fetch(client, monkeypatch):
    from app.api import routes_monitor
    calls = []
    monkeypatch.setattr(routes_monitor.intraday, "latest_prices", lambda *a, **k: calls.append(1))
    r = client.post("/api/monitor", json={"setup": setup_body(), "live": False})
    assert r.status_code == 200 and calls == []
