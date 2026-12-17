"""Kiểm thử đầu-cuối: migrate -> dữ liệu -> view -> quyết định -> lệnh -> phê duyệt -> xuất -> giao diện
-> huấn luyện lại -> Makefile. DuckDB tạm, MockJev/mô hình giả, không mạng, không ghi data/dss_vn30.duckdb."""
# ruff: noqa: F811
import io
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from app.config import load_settings
from app.db import engine, repository
from app.dss import session
from app.dss.monitoring.jev_client import MockJev
from app.dss.orders import make_orders
from app.dss.rules.engine import check_weights
from app.models import retrain as rt
from app.ui import data as D
from app.ui import export
from tests.test_p2core_integration import TICKERS, cfg_for, make_answers, world
from tests.test_ui import DAYS, PAGES, UI, FakeModel, click, conn, prepare_demo  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
FILES = [UI / "Home.py", *PAGES]
LOT = 100


def jev(**kw):
    return MockJev(lambda s, q: make_answers(s, q, **kw))


def decide(conn, client, run_id, mode="ENFORCE", **world_kw):
    ctx, mu, sig, pi = world(**world_kw)
    cfg = cfg_for(mode)
    return ctx, cfg, session.decide_session(ctx, mu, sig, pi, client, cfg=cfg, conn=conn, run_id=run_id)


def recommend(conn):
    """Khuyến nghị Jev OFF (hệ luật) như trang 5, dựng `rec` đủ cho export."""
    prepare_demo.prepare(conn, models=(FakeModel,))
    _, views = D.load_live_views(conn)
    setup = D.default_setup()
    b = D.build_bundle(conn, setup, views)
    res = D.run_recommendation(conn, b)
    rec = {"res": res, "facts": D.facts_of(b, res), "seconds": 0.0, "weights": list(b.ctx.tickers),
           "hold": b.ctx.shares * b.ctx.prices / b.ctx.nav, "as_of": b.ctx.as_of, "setup": setup}
    return b, res, rec


def test_E01_migrate_load_panel_no_future(conn):
    """Kịch bản: DB rỗng -> migrate -> nạp giá fixture. Kỳ vọng: load_panel/returns/index(as_of) không có ngày > as_of."""
    as_of = pd.Timestamp(DAYS[150])
    for name in ("load_panel", "load_returns", "load_index"):
        df = getattr(repository, name)(as_of, conn=conn)
        assert len(df) > 0 and pd.Timestamp(df.index.max()) <= as_of, name
    assert conn.execute("SELECT count(*) FROM market.prices_daily WHERE date > ?", [as_of.date()]).fetchone()[0] > 0
    assert pd.Timestamp(repository.load_panel(as_of, conn=conn).index.max()) == as_of


def test_E02_fit_views_written_to_model_views(conn):
    """Kịch bản: fit view bằng mô hình giả cỡ nhỏ ở ngày mới nhất. Kỳ vọng: model.views có bản ghi live_<ngày>, đủ mã, ≥1 kept."""
    run_id, info = prepare_demo.prepare(conn, models=(FakeModel,))
    assert run_id == f"live_{DAYS[-1].date()}" and info["B4"]["n"] == 6
    n, kept = conn.execute("SELECT count(*), sum(kept::INT) FROM model.views WHERE run_id = ?", [run_id]).fetchone()
    assert n == 6 and kept >= 1
    assert conn.execute("SELECT max(rebalance_date) FROM model.views").fetchone()[0] <= DAYS[-1].date()
    rid, views = D.load_live_views(conn)
    assert rid == run_id and views["B4"].kept.sum() == kept


@pytest.mark.parametrize("name,client_fn,source,status", [
    ("ok", lambda: jev(pick="BALANCED"), "JEV", "PASS"),
    ("timeout", lambda: MockJev(fail="timeout"), "RULES", "JEV_UNAVAILABLE"),
])
def test_E03_decide_ok_and_unavailable(conn, name, client_fn, source, status):
    """Kịch bản: Jev OK chọn BALANCED / Jev timeout. Kỳ vọng: OK -> trọng số = nguyên văn phương án BALANCED đã qua luật cứng;
    timeout -> JEV_UNAVAILABLE, nguồn RULES; mọi trường hợp 0 vi phạm luật cứng và ghi DB."""
    ctx, cfg, r = decide(conn, client_fn(), f"e3_{name}")
    d = r.decision
    assert d.source == source and d.status == status
    rows = conn.execute("SELECT name, weights, passed_hard_rules FROM model.candidates WHERE run_id = ?", [r.run_id]).fetchall()
    passed = {n: np.array(w) for n, w, p in rows if p}
    assert d.portfolio in passed
    if d.portfolio != "HOLD":
        assert not check_weights(d.weights, ctx, cfg, "X")
    if source == "JEV":
        assert d.portfolio == "BALANCED" and d.portfolio in passed
        assert np.array_equal(np.array(d.weights), passed[d.portfolio])
    else:
        assert np.array_equal(np.array(d.weights), passed[d.portfolio])
    assert conn.execute("SELECT judge_status, source FROM dss.decisions WHERE run_id = ?", [r.run_id]).fetchone() == (status, source)


def test_E03_decide_blocked_and_inconclusive(conn):
    """Kịch bản: dữ liệu trễ -> BLOCKED (không lệnh, không gọi Jev); Jev chọn HOLD khi HOLD bất khả thi -> INCONCLUSIVE về RULES.
    Kỳ vọng: BLOCKED weights None, 0 lệnh; INCONCLUSIVE needs_review, tỷ trọng thoả luật cứng."""
    client = jev()
    _ctx, cfg, r = decide(conn, client, "e3_blocked", stale_sessions=99)
    assert r.decision.status == "BLOCKED" and r.decision.source == "BLOCKED" and r.decision.weights is None
    assert r.orders == [] and client.calls == []
    assert conn.execute("SELECT count(*) FROM dss.orders WHERE run_id = 'e3_blocked'").fetchone()[0] == 0
    ctx0, mu, sig, pi = world()
    import dataclasses
    ctx0 = dataclasses.replace(ctx0, shares=np.zeros(len(TICKERS)), cash=ctx0.nav)
    cfg = cfg_for("ENFORCE")
    r2 = session.decide_session(ctx0, mu, sig, pi, jev(action="HOLD", ac=0.95), cfg=cfg, conn=conn, run_id="e3_inc")
    d = r2.decision
    assert d.status == "INCONCLUSIVE" and d.source == "RULES" and d.needs_review
    assert not check_weights(d.weights, ctx0, cfg, "X")


def test_E04_lot_orders_invariants(conn):
    """Kịch bản: lệnh từ phiên ENFORCE và từ danh mục có nắm giữ lẻ. Kỳ vọng: số CP là bội 100, bán ≤ nắm giữ,
    tổng mua*(1+phí) ≤ tiền mặt + bán*(1-phí-thuế)."""
    p = load_settings()["portfolio"]
    for kw in ({}, {"cash_frac": 0.6}, {"cash_frac": 0.0, "seed": 3}):
        ctx, mu, sig, pi = world(**kw)
        cfg = cfg_for("ENFORCE")
        r = session.decide_session(ctx, mu, sig, pi, jev(), cfg=cfg, conn=conn, run_id=f"e4_{len(kw)}_{kw.get('seed', 0)}")
        orders, _ = make_orders(r.decision.weights, ctx, cfg)
        assert orders == r.orders
        idx = {t: i for i, t in enumerate(ctx.tickers)}
        buy = sell = 0.0
        for o in orders:
            assert o.shares > 0 and o.shares % LOT == 0
            i = idx[o.ticker]
            if o.side == "SELL":
                assert o.shares <= ctx.shares[i]
                sell += o.shares * ctx.prices[i]
            else:
                buy += o.shares * ctx.prices[i]
        assert buy * (1 + p["fee_rate"]) <= ctx.cash + sell * (1 - p["fee_rate"] - p["sell_tax"]) + 1e-6


def test_E05_approval_blocks_rerun(conn):
    """Kịch bản: chạy khuyến nghị, duyệt, chạy lại cùng run_id. Kỳ vọng: approval_of ghi nhận; decide_session ném ValueError và
    quyết định cũ còn nguyên."""
    _ctx, cfg, _r = decide(conn, jev(), "e5")
    assert D.approval_of(conn, "e5") is None
    D.save_approval(conn, "e5", "APPROVE", "ok")
    assert D.approval_of(conn, "e5")["decision"] == "APPROVE"
    w0 = conn.execute("SELECT final_weights FROM dss.decisions WHERE run_id = 'e5'").fetchone()[0]
    c2, mu, sig, pi = world()
    with pytest.raises(ValueError, match="đã có bản duyệt"):
        session.decide_session(c2, mu, sig, pi, jev(pick="MIN_VAR"), cfg=cfg, conn=conn, run_id="e5")
    assert conn.execute("SELECT final_weights FROM dss.decisions WHERE run_id = 'e5'").fetchone()[0] == w0
    with pytest.raises(ValueError):
        D.save_approval(conn, "e5", "MAYBE")


def test_E06_export_excel_pdf_match_recommendation(conn):
    """Kịch bản: khuyến nghị thật trên DB tạm -> to_excel/to_pdf. Kỳ vọng: Excel khớp tỷ trọng sau quyết định và từng lệnh; PDF hợp lệ."""
    _b, res, rec = recommend(conn)
    wb = load_workbook(io.BytesIO(export.to_excel(rec, LOT)))
    assert wb.sheetnames == ["Tóm tắt", "Danh mục", "Lệnh", "Luật"]
    summ = dict(wb["Tóm tắt"].iter_rows(min_row=2, values_only=True))
    assert summ["Mã lần chạy (run_id)"] == res.run_id and summ["Số lệnh lô 100"] == len(res.orders)
    rows = list(wb["Lệnh"].iter_rows(min_row=2, values_only=True))
    assert [(r[0], r[2]) for r in rows] == [(o.ticker, o.shares) for o in res.orders]
    assert all(r[1] == ("Mua" if o.side == "BUY" else "Bán") for r, o in zip(rows, res.orders, strict=True))
    if res.decision.weights is not None:
        after = res.decision.weights if res.orders else rec["hold"]
        port = {r[0]: r[2] for r in wb["Danh mục"].iter_rows(min_row=2, values_only=True)}
        for t, w in zip(rec["weights"], after, strict=True):
            if t in port:
                assert port[t] == pytest.approx(float(w), abs=1e-9)
            else:
                assert w < 0.005
    assert export.to_pdf(rec, LOT)[:4] == b"%PDF"


@pytest.mark.parametrize("mode", ["Cơ bản", "Chuyên gia"])
@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_E07_pages_render_in_both_modes(conn, path, mode):
    """Kịch bản: Home + 7 trang trên chính DB tạm, hai chế độ. Kỳ vọng: 0 exception."""
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = AppTest.from_file(str(path), default_timeout=60)
    at.session_state["ui_mode"] = mode
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_E07_page5_button_matches_rules_decision(conn):
    """Kịch bản: bấm 'Chạy khuyến nghị' ở trang 5. Kỳ vọng: nguồn RULES (Jev OFF), tỷ trọng và lệnh trùng evaluate() hệ luật."""
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = AppTest.from_file(str(UI / "pages" / "5_Khuyen_nghi.py"), default_timeout=60).run()
    at = click(at, "Chạy khuyến nghị")
    assert not at.exception
    rec = at.session_state["rec"]
    d = rec["res"].decision
    assert d.source == "RULES"
    _, views = D.load_live_views(conn)
    b = D.build_bundle(conn, rec["setup"], views)
    _, d2, orders2 = D.evaluate(b)
    assert d.portfolio == d2.portfolio and d.action == d2.action
    assert np.allclose(d.weights, d2.weights, atol=1e-9)
    assert [(o.ticker, o.side, o.shares) for o in rec["res"].orders] == [(o.ticker, o.side, o.shares) for o in orders2]


def test_E08_retrain_registry_and_page7(conn, tmp_path):
    """Kịch bản: should_retrain/retrain với mô hình giả trên DB tạm, rồi trang 7. Kỳ vọng: chưa champion -> True; retrain ghi
    champion vào registry (artifact trong thư mục tạm); trang 7 render không lỗi."""
    cfg = load_settings()
    cfg["retrain"]["models_dir"] = str(tmp_path / "models")
    as_of = pd.Timestamp(DAYS[-1])
    assert rt.should_retrain(conn, "B3", as_of, cfg) == (True, "chưa có champion")
    r = rt.retrain(conn, "B3", as_of, settings=cfg, factory=FakeModel)
    assert r["promoted"]
    df = rt.list_registry(conn, "B3")
    assert len(df) == 1 and df.status[0] == "champion" and pd.Timestamp(df.data_cutoff[0]) == as_of
    assert Path(conn.execute("SELECT artifact_path FROM model.retrain_registry").fetchone()[0]).exists()
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = AppTest.from_file(str(UI / "pages" / "7_Du_lieu_mo_hinh.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_E09_dev_copy_bundle_and_pages(tmp_path, monkeypatch):
    """Kịch bản: bản sao data/ui_dev_copy.duckdb (sao ra thư mục tạm, không ghi bản gốc). Kỳ vọng: build_bundle + run_recommendation
    < 5 s; 8 trang không exception."""
    src = ROOT / "data" / "ui_dev_copy.duckdb"
    if not src.exists():
        pytest.skip("không có data/ui_dev_copy.duckdb")
    dst = tmp_path / "copy.duckdb"
    shutil.copy(src, dst)
    monkeypatch.setenv("DUCKDB_PATH", str(dst))
    engine.close()
    try:
        c = engine.get_conn()
        t0 = time.perf_counter()
        _, views = D.load_live_views(c)
        b = D.build_bundle(c, D.default_setup(), views)
        D.run_recommendation(c, b)
        assert time.perf_counter() - t0 < 5
        for f in FILES:
            at = AppTest.from_file(str(f), default_timeout=60).run()
            assert not at.exception, (f.name, [e.value for e in at.exception])
    finally:
        engine.close()


@pytest.mark.skipif(shutil.which("make") is None, reason="máy không có `make` (Windows): chuỗi tương đương chạy bằng script p10")
def test_E10_make_all_dry_run_chain():
    """Kịch bản: `make -n all`. Kỳ vọng: liệt kê đủ các bước theo thứ tự migrate, data, backtest, experiments, report, không chạy thật."""
    out = subprocess.run(["make", "-n", "all"], check=False, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    text = out.stdout
    marks = ["app.db.migrate", "app.data.jobs run_daily", "run_backtest.py baseline", "run_backtest.py proposed",
             "run_experiments.py", "app.backtest.report", "run_stats.py", "run_jev_backtest.py --stage report", "final_results.py"]
    pos = []
    for m in marks:
        assert m in text, f"thiếu bước {m}"
        pos.append(text.index(m))
    assert pos == sorted(pos)
