"""Sở thích người dùng (cận tỷ trọng, nhận định + mức tin) và phương án USER trên giao diện Streamlit."""
# ruff: noqa: F811, I001
import dataclasses
import json
import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.ui import data as D
from scripts import prepare_demo
from tests.test_ui import TICK, FakeModel, click, conn, page, good  # noqa: F401

MODES = ["Cơ bản", "Chuyên gia"]
BOUNDS = (("AAA", None, 0.08), ("CCC", 0.10, None))
VIEWS = (("BBB", 0.20, 0.8),)


def bdf(*rows):
    return pd.DataFrame(rows, columns=["ticker", "lo", "hi"])


def vdf(*rows):
    return pd.DataFrame(rows, columns=["ticker", "q", "c"])


@pytest.fixture
def world(conn):
    prepare_demo.prepare(conn, models=(FakeModel,))
    _, views = D.load_live_views(conn)
    base = dataclasses.replace(D.default_setup(), holdings=((TICK[0], 1000.0), (TICK[2], 500.0)))
    return conn, views, base, D.build_bundle(conn, base, views, date.today())


def test_check_setup_without_prefs_has_empty_prefs(conn):
    s, err = good(conn)
    assert err == {} and s.user_views == () and s.bounds == ()


def test_check_setup_accepts_prefs_and_converts_units(conn):
    s, err = good(conn, bounds=bdf((" aaa", None, 8.0), ("CCC", 10.0, None), (None, None, None)),
                  user_views=vdf(("bbb", 20.0, 80.0), ("DDD", -5.0, None)))
    assert err == {}
    assert s.bounds == (("AAA", None, 0.08), ("CCC", 0.10, None))
    assert s.user_views == (("BBB", 0.20, 0.8), ("DDD", -0.05, 0.5))


@pytest.mark.parametrize("bounds,needle", [
    (bdf(("ZZZ", None, 5.0)), "VN30"), (bdf(("AAA", 20.0, 10.0)), "lớn hơn"), (bdf(("AAA", None, 150.0)), "0% đến 100%"),
    (bdf(("AAA", -1.0, None)), "0% đến 100%"), (bdf(("AAA", None, 5.0), ("AAA", 1.0, None)), "nhiều dòng"),
    (bdf((None, 5.0, 10.0)), "thiếu mã"), (bdf(("AAA", None, 30.0)), "vượt"),
    (bdf(*[(t, 20.0, None) for t in TICK]), "không khả thi"),
    (bdf(("AAA", None, 0.0), ("BBB", None, 0.0), ("CCC", None, 0.0)), "không khả thi")])
def test_check_setup_blocks_bad_bounds(conn, bounds, needle):
    s, err = good(conn, bounds=bounds)
    assert s is None and any(needle in m for m in err["bounds"]), err


@pytest.mark.parametrize("views,needle", [
    (vdf(("AAA", 5.0, 0.0)), "mức tin"), (vdf(("AAA", 5.0, 100.0)), "mức tin"), (vdf(("AAA", 5.0, -3.0)), "mức tin"),
    (vdf(("AAA", None, 50.0)), "lợi suất"), (vdf(("AAA", 500.0, 50.0)), "lợi suất"), (vdf(("AAA", float("inf"), 50.0)), "lợi suất"),
    (vdf(("ZZZ", 5.0, 50.0)), "VN30"), (vdf(("AAA", 5.0, 50.0), ("AAA", 6.0, 50.0)), "nhiều dòng"), (vdf((None, 5.0, 50.0)), "thiếu mã")])
def test_check_setup_blocks_bad_user_views(conn, views, needle):
    s, err = good(conn, user_views=views)
    assert s is None and any(needle in m for m in err["user_views"]), err


def test_build_bundle_without_prefs_is_unchanged(world):
    db, views, base, b = world
    assert not b.prefs and b.ctx.w_lo is None and b.ctx.w_hi is None
    np.testing.assert_array_equal(b.mu, D.build_bundle(db, base, views, date.today()).mu)


def test_build_bundle_with_prefs_bounds_respected_and_view_moves_mu(world):
    db, views, base, b0 = world
    s = dataclasses.replace(base, bounds=BOUNDS, user_views=VIEWS)
    b = D.build_bundle(db, s, views, date.today())
    t = b.ctx.tickers
    assert b.prefs and b.ctx.w_hi[t.index("AAA")] == 0.08 and b.ctx.w_lo[t.index("CCC")] == 0.10
    i = t.index("BBB")
    assert b.mu[i] > b0.mu[i] + 1e-4
    assert D.prefs_lines(s) and any("BBB" in x for x in D.prefs_lines(s))
    cands, d, _ = D.evaluate(b)
    ok = [c for c in cands if c.passed_hard_rules]
    assert ok and d.weights is not None
    for c in ok + [type("C", (), {"weights": d.weights})]:
        assert c.weights[t.index("AAA")] <= 0.08 + 1e-7 and c.weights[t.index("CCC")] >= 0.10 - 1e-7


def test_build_bundle_infeasible_bounds_raise_vietnamese_error(world):
    db, views, base, _ = world
    s = dataclasses.replace(base, bounds=tuple((t, 0.2, None) for t in TICK))
    with pytest.raises(ValueError, match="sàn"):
        D.build_bundle(db, s, views, date.today())


def _same(fast, full):
    for f in ("w_max", "g_max", "nav", "cash", "tickers"):
        assert getattr(fast.ctx, f) == getattr(full.ctx, f), f
    for f in ("w_lo", "w_hi"):
        a, b = getattr(fast.ctx, f), getattr(full.ctx, f)
        assert (a is None) == (b is None) and (a is None or np.array_equal(a, b)), f
    np.testing.assert_array_equal(fast.mu, full.mu)
    np.testing.assert_array_equal(fast.sigma, full.sigma)
    assert fast.prefs == full.prefs
    _, d1, o1 = D.evaluate(fast)
    _, d2, o2 = D.evaluate(full)
    assert (d1.status, d1.action, d1.portfolio) == (d2.status, d2.action, d2.portfolio) and o1 == o2
    assert (d1.weights is None) == (d2.weights is None)
    if d1.weights is not None:
        assert np.abs(d1.weights - d2.weights).max() < 1e-12


CHANGES = [{"bounds": BOUNDS}, {"user_views": VIEWS}, {"bounds": BOUNDS, "user_views": VIEWS},
           {"bounds": BOUNDS, "user_views": VIEWS, "w_max": 0.25, "tau": 0.1}]


@pytest.mark.parametrize("change", CHANGES)
def test_rebind_with_prefs_equals_build_bundle(world, change):
    db, views, base, b = world
    alt = dataclasses.replace(base, **change)
    _same(D.rebind(b, base, alt), D.build_bundle(db, alt, views, date.today()))


def test_rebind_can_remove_prefs_and_from_prefs_base(world):
    db, views, base, _ = world
    with_p = dataclasses.replace(base, bounds=BOUNDS, user_views=VIEWS)
    b_p = D.build_bundle(db, with_p, views, date.today())
    fast = D.rebind(b_p, with_p, base)
    _same(fast, D.build_bundle(db, base, views, date.today()))
    assert not fast.prefs


def test_rebind_with_prefs_still_refuses_holdings_change_and_is_fast(world):
    _, _, base, b = world
    alt = dataclasses.replace(base, bounds=BOUNDS, user_views=VIEWS)
    with pytest.raises(ValueError, match="build_bundle"):
        D.rebind(b, base, dataclasses.replace(alt, holdings=((TICK[1], 100.0),)))
    D.rebind(b, base, alt)
    xs = []
    for _ in range(7):
        t = time.perf_counter()
        D.rebind(b, base, alt)
        xs.append(time.perf_counter() - t)
    assert float(np.median(xs)) < 0.02, xs


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("with_prefs", [False, True])
def test_page2_renders_and_saves_with_and_without_prefs(world, mode, with_prefs):
    _, _, base, _ = world
    at = page("2_Thiet_lap.py")
    at.session_state["ui_mode"] = mode
    if with_prefs:
        at.session_state["setup"] = dataclasses.replace(base, bounds=BOUNDS, user_views=VIEWS)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Sở thích của tôi" in e.label for e in at.expander)
    click(at, "Lưu thiết lập")
    saved = at.session_state["setup"]
    assert (saved.bounds, saved.user_views) == ((BOUNDS, VIEWS) if with_prefs else ((), ()))


def test_page2_shows_bounds_error_outside_expander(world):
    _, _, base, _ = world
    at = page("2_Thiet_lap.py")
    at.session_state["setup"] = dataclasses.replace(base, bounds=(("AAA", 0.05, 0.5),))
    at.run()
    assert any("vượt" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Lưu thiết lập").disabled


def run_page5(world, mode, setup=None):
    at = page("5_Khuyen_nghi.py", timeout=120)
    at.session_state["ui_mode"] = mode
    if setup is not None:
        at.session_state["setup"] = setup
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at = click(at, "Chạy khuyến nghị")
    assert not at.exception, [e.value for e in at.exception]
    return at


def user_w_key(at):
    return f"user_w_{at.session_state['rec']['res'].run_id}"


@pytest.mark.parametrize("mode", MODES)
def test_page5_without_prefs_has_no_prefs_text_but_has_user_section(world, mode):
    at = run_page5(world, mode)
    assert not any("sở thích của bạn" in m.value for m in at.markdown)
    assert any(s.value == "Phương án của tôi" for s in at.subheader)
    assert [b.label for b in at.button if b.label == "Đánh giá"]


@pytest.mark.parametrize("mode", MODES)
def test_page5_shows_active_prefs_and_respects_them(world, mode):
    _, _, base, _ = world
    at = run_page5(world, mode, dataclasses.replace(base, bounds=BOUNDS, user_views=VIEWS))
    assert any("sở thích của bạn" in m.value for m in at.markdown) or any("sở thích của bạn" in m.value for m in at.text)
    assert any("AAA: tối đa 8" in m.value for m in at.markdown) and any("BBB: bạn kỳ vọng" in m.value for m in at.markdown)
    rec = at.session_state["rec"]
    w = rec["res"].decision.weights
    t = rec["weights"]
    assert w[t.index("AAA")] <= 0.08 + 1e-7 and w[t.index("CCC")] >= 0.10 - 1e-7


@pytest.mark.parametrize("mode", MODES)
def test_page5_user_feasible_flow_writes_user_approval(world, mode):
    db = world[0]
    at = run_page5(world, mode)
    run_id = at.session_state["rec"]["res"].run_id
    at = click(at, "Đánh giá")
    assert not at.exception, [e.value for e in at.exception]
    ev = at.session_state["user_eval"]["ev"]
    assert not ev.hard and any("đạt mọi điều kiện" in s.value for s in at.success)
    assert not any(b.label == "Chọn bản chiếu khả thi" for b in at.button)
    at = click(at, "Chọn phương án của tôi")
    assert not at.exception, [e.value for e in at.exception]
    dec, note = db.execute("SELECT decision, note FROM dss.approvals WHERE run_id = ?", [run_id]).fetchone()
    assert dec == "USER" and json.loads(note)["projected"] is False and json.loads(note)["weights"]
    assert any("Đã ghi lựa chọn của bạn" in s.value for s in at.success)
    assert any("Chọn phương án của tôi" in s.value for s in at.success)


def test_page5_approve_after_user_overwrites_and_clears_user_message(world):
    """Chọn USER rồi bấm Phê duyệt → CSDL là APPROVE, không còn báo 'Đã ghi lựa chọn của bạn'."""
    db = world[0]
    at = run_page5(world, MODES[0])
    run_id = at.session_state["rec"]["res"].run_id
    at = click(click(at, "Đánh giá"), "Chọn phương án của tôi")
    at = click(at, "Phê duyệt")
    assert not at.exception, [e.value for e in at.exception]
    assert db.execute("SELECT decision FROM dss.approvals WHERE run_id = ?", [run_id]).fetchall() == [("APPROVE",)]
    assert not any("Đã ghi lựa chọn của bạn" in s.value for s in at.success)
    assert "user_choice" not in at.session_state


@pytest.mark.parametrize("mode", MODES)
def test_page5_user_infeasible_shows_projection_and_is_not_selectable(world, mode):
    db = world[0]
    at = run_page5(world, mode)
    run_id = at.session_state["rec"]["res"].run_id
    at.session_state[user_w_key(at)] = {"edited_rows": {0: {"w": 100.0}}, "added_rows": [], "deleted_rows": []}
    at = click(at, "Đánh giá")
    assert not at.exception, [e.value for e in at.exception]
    ev = at.session_state["user_eval"]["ev"]
    assert ev.hard and ev.projected is not None
    assert any("chưa đạt điều kiện an toàn" in e.value for e in at.error)
    assert any("Bản chiếu khả thi" in m.value for m in at.markdown)
    assert not any(b.label == "Chọn phương án của tôi" for b in at.button)
    assert db.execute("SELECT COUNT(*) FROM dss.approvals WHERE run_id = ?", [run_id]).fetchone()[0] == 0
    at = click(at, "Chọn bản chiếu khả thi")
    dec, note = db.execute("SELECT decision, note FROM dss.approvals WHERE run_id = ?", [run_id]).fetchone()
    assert dec == "USER" and json.loads(note)["projected"] is True
    assert max(json.loads(note)["weights"].values()) <= 0.2 + 1e-6


def test_page5_user_negative_weight_is_error_not_crash(world):
    at = run_page5(world, "Cơ bản")
    at.session_state[user_w_key(at)] = {"edited_rows": {0: {"w": -5.0}}, "added_rows": [], "deleted_rows": []}
    at = click(at, "Đánh giá")
    assert not at.exception and any("âm" in e.value for e in at.error)
    assert "user_eval" not in at.session_state


def test_system_recommendation_unchanged_by_user_section(world):
    """Đánh giá/chọn USER không đổi khuyến nghị của hệ thống."""
    at = run_page5(world, "Chuyên gia")
    before = (at.session_state["rec"]["res"].decision.portfolio, tuple(at.session_state["rec"]["res"].decision.weights))
    at = click(at, "Đánh giá")
    at = click(at, "Chọn phương án của tôi")
    d = at.session_state["rec"]["res"].decision
    assert (d.portfolio, tuple(d.weights)) == before and d.source != "USER"


def test_save_approval_accepts_user_only_with_known_values(conn):
    D.save_approval(conn, "r", "USER", '{"weights": {"AAA": 1.0}}')
    assert D.approval_of(conn, "r")["decision"] == "USER"
    with pytest.raises(ValueError):
        D.save_approval(conn, "r", "AUTO")


def test_parse_user_weights():
    ok, err = D.parse_user_weights(pd.DataFrame({"ticker": [" aaa", "BBB", None], "w": [60.0, 40.0, None]}))
    assert err == [] and ok == {"AAA": 0.6, "BBB": 0.4}
    _, err = D.parse_user_weights(pd.DataFrame({"ticker": ["AAA", "AAA", "BBB", None], "w": [10.0, 5.0, None, 3.0]}))
    assert len(err) == 3
