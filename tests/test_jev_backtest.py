"""Backtest Jev SHADOW/ENFORCE: bất biến (Jev chỉ chọn trong phương án đã qua luật cứng, lỗi → hệ luật, state ẩn danh,
chỉ dữ liệu ≤ t, khoá không lộ), cache SHADOW→ENFORCE, chỉ số (Brier/ECE/nhãn/regret) khớp tính tay, hiệu chỉnh θ.
Dữ liệu tổng hợp + MockJev/httpx.MockTransport: KHÔNG gọi Jev thật."""
import json
import logging
import re

import httpx
import numpy as np
import pytest
from test_backtest import TICK, bt_settings, fake_model_factory, seed_db
from test_jev_client import KEY, Server

from app.backtest import experiments as E
from app.backtest import jev_backtest as JB
from app.backtest import jev_eval as JE
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine, migrate, repository
from app.dss.monitoring.jev_client import JevClient, MockJev
from app.dss.monitoring.state_builder import build_state


@pytest.fixture
def env(tmp_path):
    c = engine.get_conn(tmp_path / "j.duckdb")
    migrate.migrate(c)
    seed_db(c)
    s = bt_settings()
    orig = run_backtest({"B3": fake_model_factory([])}, strategies=["B3", "R"], settings=s, run_id="orig", conn=c)
    views = {"B3": E.load_views(c, "orig", "B3")}
    yield c, s, views, orig
    engine.close()


def mock_answers(action="REBALANCE", pick="BALANCED", conf=0.9, trust=0.9):
    def f(state, questions):
        crit = list(questions["Q_PORTFOLIO"]["criteria"]) if "Q_PORTFOLIO" in questions else []
        p = pick if pick in crit else (crit[0] if crit else None)
        a = {"Q_ACTION": {"type": "choice", "choice": action, "confidence": conf,
                          "probabilities": {"REBALANCE": 0.5, "HOLD": 0.2, "REDUCE_RISK": 0.2, "REVIEW": 0.1}},
             "Q_RISK": {"type": "score", "score": 2.0}, "Q_ALERT": {"type": "noul", "noul": 0.1},
             "Q_VIEW_TRUST": {"type": "noul", "noul": trust}}
        if p:
            a["Q_PORTFOLIO"] = {"type": "choice", "choice": p, "confidence": conf, "probabilities": {c: (conf if c == p else (1 - conf) / max(len(crit) - 1, 1)) for c in crit}}
        return a
    return f


def run(env, strategy, client, run_id, thresholds=None):
    c, s, views, _ = env
    st = JB.jev_settings(thresholds)
    st["portfolio"].update(s["portfolio"])
    st["profiles"]["Cân bằng"]["g_max"] = s["profiles"]["Cân bằng"]["g_max"]
    st["backtest"] = s["backtest"]
    return JB.run_strategy(c, strategy, "B3", views["B3"], st, client, run_id)


def test_shadow_follows_rules_and_equals_rules_nav(env):
    """SHADOW: gọi Jev mỗi mốc nhưng quyết định + NAV đúng bằng hệ luật (R ở run gốc), nguồn RULES."""
    _, _, _, orig = env
    m = MockJev(mock_answers())
    r = run(env, "R_shadow", m, "sh")
    assert len(m.calls) >= len(r.rebalance_dates)
    assert all(d["source"] == "RULES" for d in r.decisions)
    assert np.allclose(r.nav["R_shadow"], orig.nav["R"], rtol=1e-12)


def test_enforce_choice_is_an_existing_hard_rule_passing_candidate(env):
    """ENFORCE: tỷ trọng cuối = đúng tỷ trọng của phương án khả thi Jev chọn (không tạo/sửa tỷ trọng)."""
    c = env[0]
    r = run(env, "J", MockJev(mock_answers(pick="BALANCED")), "en")
    assert any(d["source"] == "JEV" for d in r.decisions)
    for d in r.decisions:
        if d["source"] != "JEV":
            continue
        fw = c.execute("SELECT final_weights FROM dss.decisions WHERE run_id = 'en' AND date = ?", [d["date"].date()]).fetchone()[0]
        cw, ok = c.execute("SELECT weights, passed_hard_rules FROM model.candidates WHERE run_id = 'en' AND rebalance_date = ? "
                           "AND name = ?", [d["date"].date(), d["portfolio"]]).fetchone()
        assert ok and np.allclose(fw, cw, atol=1e-12)
    assert r.metrics["J"]["operations"]["hard_violations"] == 0


def test_enforce_choice_outside_asked_set_is_unavailable_then_rules(env):
    """Jev trả phương án không có trong tập đã hỏi (không hợp lệ) → JEV_UNAVAILABLE, quyết định = hệ luật (không áp dụng)."""
    def bad(state, questions):
        a = mock_answers()(state, questions)
        a["Q_PORTFOLIO"]["choice"] = "KHONG_CO"
        return a
    _, _, _, orig = env
    r = run(env, "J", MockJev(bad), "bad")
    assert all(d["source"] == "RULES" and d["status"] == "JEV_UNAVAILABLE" for d in r.decisions)
    assert np.allclose(r.nav["J"], orig.nav["R"], rtol=1e-12)


@pytest.mark.parametrize("client", [MockJev(fail="timeout"), MockJev(answers=None)])
def test_jev_failure_falls_back_to_rules_not_probability_zero(env, client):
    _, _, _, orig = env
    r = run(env, "J", client, "fail")
    assert {d["status"] for d in r.decisions} == {"JEV_UNAVAILABLE"} and {d["source"] for d in r.decisions} == {"RULES"}
    assert np.allclose(r.nav["J"], orig.nav["R"], rtol=1e-12)


def test_budget_exhausted_falls_back_to_rules(env):
    """Ngân sách = 0 (JevClient thật, transport giả): không request nào, mọi mốc JEV_UNAVAILABLE → hệ luật."""
    c, _, _, orig = env
    srv = Server()
    cl = JevClient(c, load_settings(), api_key=KEY, budget_usd=0.0, transport=httpx.MockTransport(srv), sleep=lambda s: None)
    r = run(env, "J", cl, "nobudget")
    assert srv.n == 0 and {d["status"] for d in r.decisions} == {"JEV_UNAVAILABLE"}
    assert np.allclose(r.nav["J"], orig.nav["R"], rtol=1e-12)


def test_state_sent_to_jev_has_no_date_ticker_or_absolute_price(env):
    """Quét payload (state + câu hỏi) của mọi lời gọi: không ngày, không mã cổ phiếu, không giá tuyệt đối."""
    c, _, _, _ = env
    m = MockJev(mock_answers())
    run(env, "J", m, "scan")
    prices = c.execute("SELECT DISTINCT adj_close FROM market.prices_daily").fetchall()
    assert m.calls
    for state, q in m.calls:
        text = json.dumps({"state": state, "questions": q}, ensure_ascii=False)
        assert not re.search(r"\d{4}-\d{2}-\d{2}", text) and "session" not in state and "capital_vnd" not in text
        for t in TICK:
            assert not re.search(rf"\b{t}\b", text), t
        nums = {float(x) for x in re.findall(r"\d+\.?\d*", text)}
        assert not any(round(p[0]) in {round(x) for x in nums if x >= 1000} for p in prices[:200])
    assert state["holdings"]["weights"] == sorted(state["holdings"]["weights"], reverse=True)


def test_non_anonymous_state_would_leak_so_scan_is_meaningful(env):
    """Đối chứng: build_state mặc định (không ẩn danh) có ngày phiên."""
    from test_rules import ctx_
    ctx = ctx_()
    assert "session" in build_state(ctx, [], []) and "session" not in build_state(ctx, [], [], anonymous=True)


def test_extras_only_use_data_up_to_t(env):
    """Ngữ cảnh gửi Jev tại mốc i không đổi khi giá SAU i bị đổi (không nhìn trước)."""
    c, _, views, _ = env
    px = c.execute("SELECT * FROM market.prices_daily").df()
    P = repository.load_panel("2100-01-01", conn=c)
    raw = P.to_numpy(dtype=float)
    cols, dates = list(P.columns), P.index
    i = list(dates).index(dates[90])
    rets = repository.load_returns(dates[i], conn=c)
    idx = repository.load_index(dates[i], conn=c)
    v = E.replay_class("B3", views["B3"], tau=0.025)().predict(rets, dates[90])
    vl = [(70, E.replay_class("B3", views["B3"], tau=0.025)().predict(rets, dates[70])), (90, v)]
    base = {"i": 90, "H": 20, "raw": raw, "cols": cols, "ret": rets, "idx": idx, "view": v, "view_log": vl, "pnl": 0.01}
    raw2 = raw.copy()
    raw2[91:] *= np.random.default_rng(1).uniform(0.3, 3, raw2[91:].shape)
    a, b = JB.jev_extras(base), JB.jev_extras({**base, "raw": raw2})
    assert a == b and a["forecast_quality"]["n_hits"] > 0 and len(px)


def test_api_key_not_in_db_or_logs(env, caplog):
    c = env[0]
    caplog.set_level(logging.DEBUG)
    cl = JevClient(c, load_settings(), api_key=KEY, budget_usd=1.0, transport=httpx.MockTransport(Server()), sleep=lambda s: None)
    run(env, "J", cl, "key")
    assert KEY not in caplog.text
    for t, in c.execute("SELECT table_schema || '.' || table_name FROM information_schema.tables WHERE table_schema IN "
                        "('dss', 'model')").fetchall():
        assert KEY not in json.dumps(c.execute(f"SELECT * FROM {t}").fetchall(), default=str), t


def test_enforce_reuses_shadow_cache_for_same_state(env):
    """Mốc đầu có cùng state ở SHADOW và ENFORCE (danh mục rỗng) → ENFORCE không gọi lại; request mạng = số state khác nhau."""
    c = env[0]
    srv = Server()
    cl = JevClient(c, load_settings(), api_key=KEY, budget_usd=1.0, transport=httpx.MockTransport(srv), sleep=lambda s: None)
    r1 = run(env, "R_shadow", cl, "s")
    n1 = srv.n
    assert n1 >= len(r1.rebalance_dates) > 0
    r2 = run(env, "J", cl, "e")
    n_new = srv.n - n1
    hits = c.execute("SELECT COUNT(*) FROM dss.jev_calls WHERE run_id = 'e' AND cache_hit").fetchone()[0]
    assert hits >= 1 and n_new + hits >= len(r2.rebalance_dates)
    assert n_new < len(r2.rebalance_dates) + 2


def test_capped_client_stops_run(env):
    with pytest.raises(RuntimeError, match="vượt trần"):
        run(env, "J", JB.CappedClient(MockJev(mock_answers()), 1), "cap")


def test_realized_utilities_and_labels_by_hand():
    """HOLD 100% mã 1 (+10%), phương án A 50/50 (+5% bình quân) với chi phí 0,01: U = R − cost − λ/2·var."""
    P = np.array([[100.0, 100.0], [102.0, 100.0], [110.0, 100.0]])
    U, R, DD = JE.realized_utilities({"HOLD": np.array([1.0, 0.0]), "A": np.array([0.5, 0.5])}, P, 2.0, {"A": 0.01}, 2)
    r = np.array([0.02, 110 / 102 - 1])
    assert R["HOLD"] == pytest.approx(0.10) and R["A"] == pytest.approx(0.05)
    assert U["HOLD"] == pytest.approx(0.10 - 1.0 * np.var(r, ddof=1) * 2)
    ra = np.array([1.01 / 1.0 - 1, 1.05 / 1.01 - 1])
    assert U["A"] == pytest.approx(0.05 - 0.01 - 1.0 * np.var(ra, ddof=1) * 2) and DD["HOLD"] == 0.0
    assert JE.make_labels({"HOLD": 0.1, "A": 0.05, "MIN_VAR": 0.07}, {"HOLD": True, "A": True, "MIN_VAR": True}) == ("MIN_VAR", "HOLD")
    assert JE.make_labels({"HOLD": 0.0, "MIN_VAR": 0.07, "A": 0.02}, {"HOLD": True, "A": True, "MIN_VAR": True}) == (
        "MIN_VAR", "REDUCE_RISK")
    assert JE.make_labels({"HOLD": 0.0, "BALANCED": 0.07, "MIN_VAR": 0.2}, {"HOLD": True, "BALANCED": True, "MIN_VAR": False}) == (
        "BALANCED", "REBALANCE")
    assert JE.make_labels({"HOLD": 0.0}, {"HOLD": False}) == (None, None)


def test_brier_and_ece_by_hand():
    items = [({"probabilities": {"X": 0.8, "Y": 0.2}}, "X", ["X", "Y"]), ({"probabilities": {"X": 0.6, "Y": 0.4}}, "Y", ["X", "Y"])]
    assert JE.brier(items) == pytest.approx(((0.2**2 + 0.2**2) + (0.6**2 + 0.6**2)) / 2)
    ece, bins = JE.reliability([0.85, 0.85, 0.55, 0.55], [1, 1, 1, 0])
    assert ece == pytest.approx(0.5 * abs(1 - 0.85) + 0.5 * abs(0.5 - 0.55)) and sum(b[2] for b in bins) == 4
    assert JE.reliability([], []) == (None, [])


def rec(date, ins, answers, U, rule="BALANCED", status="PASS", portfolio="BALANCED", trust=None, alert=None):
    cands = {n: {"passed": True, "vol_h": 0.1} for n in U}
    pf, act = JE.make_labels(U, {n: True for n in U})
    return {"strategy": "R_shadow", "date": date, "in_sample": ins, "source": "RULES", "status": status, "portfolio": portfolio,
            "rule_portfolio": rule, "cands": cands, "U": U, "label_portfolio": pf, "label_action": act, "label_untrusted": trust,
            "label_alert": alert, "realized_vol": 0.2, "answers": answers, "reask": None, "reask_set": None}


def ans(action="REBALANCE", pick="MIN_VAR", conf=0.9, trust=0.9, alert=0.1, risk=2.0):
    return {"Q_ACTION": {"type": "choice", "choice": action, "confidence": conf,
                         "probabilities": {action: conf, "REVIEW": 1 - conf}},
            "Q_PORTFOLIO": {"type": "choice", "choice": pick, "confidence": conf, "probabilities": {pick: conf, "BALANCED": 1 - conf}},
            "Q_RISK": {"type": "score", "score": risk}, "Q_ALERT": {"type": "noul", "noul": alert},
            "Q_VIEW_TRUST": {"type": "noul", "noul": trust}}


U1 = {"HOLD": 0.00, "MIN_VAR": 0.04, "BALANCED": 0.01}
U2 = {"HOLD": 0.03, "MIN_VAR": 0.01, "BALANCED": 0.02}


def test_jev_metrics_by_hand():
    recs = [rec("2018-01-02", True, ans("REDUCE_RISK", "MIN_VAR"), U1), rec("2018-02-01", True, ans("REBALANCE", "MIN_VAR"), U2)]
    m = JE.jev_metrics(recs)
    assert m["top1_portfolio"] == 0.5 and m["top1_action"] == 0.5
    assert m["regret_portfolio"] == pytest.approx((0.0 + (0.02 - 0.01)) / 2)
    assert m["regret_rules"] == pytest.approx(((0.04 - 0.01) + (0.03 - 0.02)) / 2)
    assert m["regret"] == m["regret_rules"] and m["value_added_vs_rules"] == 0.0
    assert m["value_added_raw"] == pytest.approx(((0.04 - 0.01) + (0.01 - 0.02)) / 2)
    assert m["rate_PASS"] == 1.0 and m["n_labeled"] == 2
    assert m["brier_portfolio"] == pytest.approx((2 * 0.1**2 + (2 * 0.9**2)) / 2)


def test_q_risk_spearman_and_unavailable_rate():
    recs = [rec(f"2018-0{k}-01", True, ans(risk=k), U1, status="JEV_UNAVAILABLE" if k == 5 else "PASS") for k in range(1, 6)]
    for k, r in enumerate(recs):
        r["realized_vol"] = 0.1 * (k + 1)
    m = JE.jev_metrics(recs)
    assert m["q_risk_spearman"] == pytest.approx(1.0) and m["rate_JEV_UNAVAILABLE"] == pytest.approx(0.2)


TH0 = {"theta_hi": 0.5, "theta_lo": 0.3, "theta_alert": 0.5}


def test_calibrate_chooses_threshold_with_lowest_regret_and_writes_file(tmp_path):
    """Jev tự tin cao (0,8) và đúng; tự tin thấp (0,4) và sai: θ_hi trong (0,4; 0,8] cho regret thấp nhất → chọn gần mặc định 0,5."""
    good, bad = ans("REBALANCE", "MIN_VAR", conf=0.8), ans("REBALANCE", "GROWTH", conf=0.4)
    U = {"HOLD": 0.0, "MIN_VAR": 0.05, "BALANCED": 0.02, "GROWTH": -0.05}
    recs = [rec(f"2018-{k:02d}-01", True, good if k % 2 else bad, U, trust=0, alert=0) for k in range(1, 9)]
    cal = JE.calibrate(recs, TH0, max_inconclusive=1.0)
    assert cal["thresholds"]["theta_hi"] == 0.5 and cal["constraint_met"] and cal["thresholds"]["theta_lo"] <= 0.5
    reg = {r["theta_hi"]: r["regret"] for r in cal["grid_hi"]}
    assert reg[0.3] > reg[0.5] and reg[0.5] == reg[0.8]
    strict = JE.calibrate(recs, TH0)
    assert strict["thresholds"]["theta_hi"] <= 0.4 and strict["constraint_met"]
    path = JB.write_thresholds(cal, {"run_ids": ["x"], "from": "2018", "to": "2021"}, tmp_path / "t.yaml")
    th, meta = JB.load_thresholds(path)
    assert th == cal["thresholds"] and meta["run_ids"] == ["x"]
    assert load_settings()["jev"]["thresholds"] == TH0


def test_calibrate_alert_threshold_by_binary_brier():
    """Q_ALERT cao đúng khi nhãn = 1: ngưỡng chọn phân tách hai nhóm (0,2 và 0,8)."""
    recs = [rec(f"2018-{k:02d}-01", True, ans(alert=0.8 if k % 2 else 0.2), U1, trust=0, alert=1 if k % 2 else 0) for k in range(1, 9)]
    th = JE.calibrate(recs, TH0)["thresholds"]
    assert 0.3 <= th["theta_alert"] <= 0.8
    assert {t["theta"]: t["brier_binary"] for t in JE.calibrate(recs, TH0)["grid_alert"]}[th["theta_alert"]] == 0.0


def test_calibration_uses_only_in_sample_records(env):
    """build_records gắn in_sample theo CAL_END; thay đổi bản ghi ngoài mẫu không đổi θ (calibrate chỉ nhận tập truyền vào)."""
    c, s, views, _ = env
    st = JB.jev_settings()
    cl = JevClient(c, load_settings(), api_key=KEY, budget_usd=1.0, transport=httpx.MockTransport(Server()), sleep=lambda s: None)
    r = run(env, "R_shadow", cl, "rec")
    recs = JB.build_records(c, "rec", "R_shadow", "B3", r, views, {**st, "profiles": s["profiles"], "portfolio": s["portfolio"]})
    assert len(recs) == len(r.decisions) and all(x["in_sample"] is False for x in recs)
    assert recs[0]["answers"] is not None and recs[0]["U"] and recs[0]["label_portfolio"]
    assert recs[-1]["U"] == {}
    JB.save_records(c, "rec", recs)
    assert JB.load_records(c, "rec")[0]["date"] == recs[0]["date"]
    ops = JB.call_stats(c, "rec", len(recs))
    assert ops["requests_real"] >= len(recs) and ops["usd_total"] == pytest.approx(ops["requests_real"] * 0.00002)


def test_update_workbook_replaces_jev_sheets_keeps_others(env, tmp_path):
    """update_workbook chỉ thay các sheet do report.sheets sinh; sheet khác (vd. exp_*, stats) còn nguyên."""
    from openpyxl import Workbook, load_workbook

    from app.backtest import jev_report as JR
    c = env[0]
    wb = Workbook()
    wb.active.title = "stats"
    wb.active["A1"] = "giữ nguyên"
    wb.create_sheet("jev")["A1"] = "cũ"
    path = tmp_path / "m.xlsx"
    wb.save(path)
    from app.backtest import report
    run(env, "R_shadow", MockJev(mock_answers()), "wb")
    names = JR.update_workbook(c, path)
    out = load_workbook(path)
    assert out["stats"]["A1"].value == "giữ nguyên" and out["jev"]["A1"].value != "cũ" and "jev" in names
    assert report.latest_runs(c, "all")


def test_enforce_estimate_counts_requests_after_first_divergence():
    """Ước tính ENFORCE: từ mốc đầu quyết định khác hệ luật, mọi mốc sau cần request mới (số request/mốc của SHADOW)."""
    from app.backtest import jev_report as JR
    same = rec("2018-01-02", True, ans("HOLD", conf=0.9), U1, rule="HOLD")
    diff = rec("2018-02-01", True, ans("REDUCE_RISK", "MIN_VAR", conf=0.9), U1, rule="BALANCED")
    recs = {"R_shadow": [same, same, diff, same], "R_B4_shadow": [same] * 4}
    txt = JR.enforce_estimate(recs, TH0, {})
    assert "lệch hệ luật lần đầu ở mốc 3/4 (1 mốc lệch) → ước tính ~2 request mới" in txt
    assert "mốc 5/4" in txt and "~0 request mới" in txt


def test_split_calls_rerun_orphan_reask_and_hostile_extra_key():
    """Chạy lại cùng run_id → dòng gọi thật cũ của lượt hỏi lại đứng TRƯỚC dòng cache câu chính (bị bỏ qua); đồng thời phản hồi hỏi
    lại kèm khoá thừa Q_ACTION vẫn là hỏi lại (thứ tự sau câu chính, không theo khoá — tests/attack/test_p6e3_records.py)."""
    import pandas as pd
    main = {"Q_ACTION": {"type": "choice", "choice": "HOLD", "confidence": 0.8}, "Q_PORTFOLIO": {"type": "choice", "choice": "MIN_VAR"}}
    reask = {"Q_PORTFOLIO": {"type": "choice", "choice": "CONSERVATIVE", "confidence": 0.66}}
    reask_new = {"Q_PORTFOLIO": {"type": "choice", "choice": "MIN_VAR", "confidence": 0.7}}
    hostile = {"Q_PORTFOLIO": reask["Q_PORTFOLIO"], "Q_ACTION": {"type": "choice", "choice": "HOLD", "confidence": 0.99}}
    calls = [("2018-01-30", json.dumps(reask)), ("2018-01-30", json.dumps(main)), ("2018-01-30", json.dumps(reask_new)),
             ("2018-02-28", json.dumps(main)), ("2018-03-01", "null"), ("2018-03-02", json.dumps(reask)),
             ("2018-04-02", json.dumps(main)), ("2018-04-02", json.dumps(hostile))]
    by = JB.split_calls(calls)
    assert by[pd.Timestamp("2018-01-30")] == {"main": main, "reask": reask_new}
    assert by[pd.Timestamp("2018-02-28")] == {"main": main}
    assert pd.Timestamp("2018-03-01") not in by and pd.Timestamp("2018-03-02") not in by
    assert by[pd.Timestamp("2018-04-02")] == {"main": main, "reask": hostile}
