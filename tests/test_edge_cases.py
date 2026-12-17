"""Ca góc cấp hệ thống, viết từ yêu cầu, KHÔNG trùng test_p2core_edges.py.

Nhóm V: view bị loại / ít mã có dữ liệu. Nhóm S: kích thước vốn, lệnh, HOLD không lệnh. Nhóm D: dữ liệu (load_panel,
dữ liệu cũ, thiếu phiên, lợi suất cực đoan). Nhóm J: Jev lỗi / xác suất không cộng 1 → hệ luật.
Chỉ dùng DuckDB tạm, MockJev, httpx.MockTransport. Không mở data/dss_vn30.duckdb, không gọi Jev thật.
"""
import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from app.data import quality
from app.db import engine, migrate, repository
from app.dss import session
from app.dss.monitoring.jev_client import MockJev
from app.dss.optimization.candidates import generate_candidates
from app.dss.orders import make_orders
from app.dss.types import ViewSet
from app.models import strategies as S
from tests.test_p2core_integration import TICKERS, N, cfg_for, make_answers, mock, run, world
from tests.test_strategies import SECT, TICK, caps_frame, index_close, make_returns, settings, view


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "edge.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def fully_invested(seed=0):
    ctx, mu, sig, pi = world(seed)
    nav = float((ctx.shares * ctx.prices).sum())
    return dataclasses.replace(ctx, nav=nav, cash=0.0), mu, sig, pi


def test_V01_all_views_excluded_posterior_is_prior_and_equals_no_view():
    """Mọi view bị loại (kept = False, S_i ≤ 0 hết) -> μ_BL = π, Σ_BL = (1+τ)Σ, giống hệt view None."""
    st = settings()
    inp = S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, set(TICK), st)
    v = view(TICK, np.full(6, 0.05), np.full(6, 1e-4), kept=np.zeros(6, bool))
    tau = S.tau_of(inp, st)
    m, s = S.bl_posterior(inp, v, tau)
    m0, s0 = S.bl_posterior(inp, None, tau)
    assert np.array_equal(m, inp.pi) and np.allclose(s, (1 + tau) * inp.Sigma, atol=1e-15)
    assert np.array_equal(m, m0) and np.array_equal(s, s0)


def test_V02_all_views_excluded_b3_weights_equal_b3_without_view():
    """B3 với toàn bộ view bị loại cho đúng tỷ trọng như B3 không có view (view S_i ≤ 0 không được lọt vào)."""
    st = settings()
    inp = S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, set(TICK), st)
    v = view(TICK, np.full(6, 0.2), np.full(6, 1e-6), kept=np.zeros(6, bool))
    assert np.allclose(S.target_weights("B3", inp, st, SECT, view=v), S.target_weights("B3", inp, st, SECT), atol=1e-12)


@pytest.mark.parametrize("q,om", [(np.nan, 1e-4), (0.02, np.nan), (0.02, 0.0), (0.02, -1e-4), (0.02, np.inf), (np.inf, 1e-4)])
def test_V03_align_view_drops_non_finite_or_non_positive_omega(q, om):
    """View có q hoặc ω không hữu hạn / ω ≤ 0 bị coi là không có view (ω = inf, q = 0); không làm hỏng mã khác."""
    ok = np.ones(2, bool)
    vs = ViewSet("B3", dt.date(2024, 1, 2), ["A", "B"], np.array([q, 0.03]), np.array([om, 2e-4]),
                 np.array([0.1, 0.1]), np.ones(2, bool))
    qq, oo = S.align_view(vs, ["A", "B"], ok)
    assert oo[0] == np.inf and qq[0] == 0.0
    assert oo[1] == pytest.approx(2e-4) and qq[1] == pytest.approx(0.03)


def test_V04_single_ticker_with_data_gets_full_weight_when_caps_allow():
    """Chỉ 1 mã có đủ dữ liệu, w_max = g_max = 1 -> ok có đúng 1 mã và mọi chiến lược dồn 100% vào mã đó."""
    st = settings(w_max=1.0, g_max=1.0)
    inp = S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, {"C"}, st)
    assert inp.ok.tolist() == [False, False, True, False, False, False]
    for name in ("B0", "B1", "B2", "B5"):
        w = S.target_weights(name, inp, st, SECT)
        assert w[2] == pytest.approx(1.0, abs=1e-9) and abs(w.sum() - 1) < 1e-9, name


@pytest.mark.parametrize("allowed", [{"A"}, {"A", "B"}])
def test_V05_one_or_two_tickers_with_default_caps_infeasible_returns_none(allowed):
    """1–2 mã có dữ liệu mà w_max = 0,4 (hoặc g_max) -> không đủ sức chứa -> None (giữ nguyên), không ném lỗi, không nới."""
    st = settings(w_max=0.4, g_max=0.8)
    inp = S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, allowed, st)
    for name in ("B0", "B1", "B2", "B5"):
        assert S.target_weights(name, inp, st, SECT) is None, name


def test_V06_no_ticker_has_history_nothing_ok_and_no_target():
    """Không mã nào đủ L phiên lịch sử -> ok toàn False, Σ khả nghịch, mọi chiến lược trả None (không NaN)."""
    st = settings()
    inp = S.build_inputs(make_returns(30), index_close(), caps_frame(), TICK, set(TICK), st)
    assert not inp.ok.any() and np.all(np.isfinite(inp.Sigma)) and inp.w_mkt.sum() == 0
    for name in ("B0", "B1", "B2", "B5"):
        assert S.target_weights(name, inp, st, SECT) is None, name


def test_V07_infeasible_sector_cap_in_baselines_returns_none():
    """g_max · (số ngành) < 1 (ở đây 2 ngành × 0,3) -> baseline trả None thay vì nghiệm vi phạm trần ngành."""
    st = settings(w_max=0.5, g_max=0.3)
    sect = {"A": "x", "B": "x", "C": "x", "D": "y", "E": "y", "F": "y"}
    inp = S.build_inputs(make_returns(300), index_close(), caps_frame(), TICK, set(TICK), st)
    assert S.target_weights("B0", inp, st, sect) is None


def test_V08_constant_returns_ticker_and_collinear_tickers_keep_sigma_positive_definite():
    """Mã có lợi suất không đổi (phương sai 0) và hai mã trùng hệt nhau -> Σ co Ledoit–Wolf vẫn xác định dương,
    B1/B2 ra tỷ trọng hữu hạn, khả thi."""
    st = settings()
    R = make_returns(300)
    R["B"] = R["A"]
    R["F"] = 0.001
    inp = S.build_inputs(R, index_close(), caps_frame(), TICK, set(TICK), st)
    assert np.linalg.eigvalsh(inp.Sigma).min() > 0
    for name in ("B1", "B2"):
        w = S.target_weights(name, inp, st, SECT)
        assert w is not None and np.all(np.isfinite(w)) and abs(w.sum() - 1) < 1e-6
        assert w.min() >= -1e-9 and w.max() <= st["portfolio"]["w_max"] + 1e-6


def test_V09_flat_index_raises_clear_error_for_market_lambda():
    """VN30-Index đứng yên (phương sai 0) hoặc quá ngắn -> ValueError rõ ràng, không chia cho 0 âm thầm."""
    flat = pd.Series(1000.0, index=pd.bdate_range("2018-01-01", periods=300))
    with pytest.raises(ValueError):
        S.market_lambda(flat)
    with pytest.raises(ValueError):
        S.market_lambda(flat.iloc[:10])


def test_S01_capital_below_one_lot_yields_no_orders_and_no_negative_cash():
    """NAV = 500.000 đ (< giá 1 lô 100 cp của mọi mã, ≥ 1.000.000 đ) -> 0 lệnh, không lỗi, không lệnh âm."""
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, nav=5e5, shares=np.zeros(N), cash=5e5)
    cs = generate_candidates(ctx, mu, sig, pi)
    d, _ = run(ctx, mu, sig, pi, MockJev(fail="x"))
    assert d.weights is not None
    orders, _ev = make_orders(d.weights, ctx)
    assert orders == []
    assert all(c.metrics["n_names"] >= 0 for c in cs)


def test_S02_capital_one_lot_for_cheapest_name_orders_respect_cash():
    """NAV đủ mua vài lô mã rẻ: mọi lệnh là bội của 100, tổng tiền mua + phí ≤ tiền mặt; không bán khống."""
    ctx, mu, sig, pi = world(0)
    nav = 3e7
    ctx = dataclasses.replace(ctx, nav=nav, shares=np.zeros(N), cash=nav)
    d, _ = run(ctx, mu, sig, pi, MockJev(fail="x"))
    orders, _ev = make_orders(d.weights, ctx)
    cfg = cfg_for()["settings"]["portfolio"]
    assert all(o.shares % 100 == 0 and o.shares > 0 and o.side == "BUY" for o in orders)
    assert sum(o.est_value for o in orders) * (1 + cfg["fee_rate"]) <= nav + 1e-6


def test_S03_nav_zero_or_negative_makes_no_orders():
    """NAV ≤ 0 -> make_orders trả ([], []) thay vì chia cho 0."""
    ctx, *_ = world(0)
    for nav in (0.0, -1e6):
        assert make_orders(np.full(N, 1 / N), dataclasses.replace(ctx, nav=nav)) == ([], [])


def test_S04_hold_decision_through_session_records_zero_orders(conn):
    """Danh mục đầu tư 100% NAV, Jev chọn HOLD (conf cao) -> quyết định HOLD/JEV, 0 lệnh, dss.orders trống,
    dss.decisions ghi action HOLD."""
    ctx, mu, sig, pi = fully_invested()
    r = session.decide_session(ctx, mu, sig, pi, mock(action="HOLD", ac=0.95), cfg=cfg_for("ENFORCE"), conn=conn,
                               run_id="h1")
    assert r.decision.action == "HOLD" and r.decision.portfolio == "HOLD" and r.orders == []
    assert conn.execute("SELECT COUNT(*) FROM dss.orders WHERE run_id = 'h1'").fetchone()[0] == 0
    assert conn.execute("SELECT action FROM dss.decisions WHERE run_id = 'h1'").fetchone()[0] == "HOLD"


def test_S05_target_equal_to_current_yields_no_orders_and_no_events():
    """Tỷ trọng đích = tỷ trọng hiện tại -> không lệnh và không sự kiện R07–R09 (bất biến: giữ nguyên thì im lặng)."""
    ctx, *_ = world(0)
    cur = ctx.shares * ctx.prices / ctx.nav
    assert make_orders(cur, ctx) == ([], [])


def test_S06_holding_non_member_with_zero_target_sells_it_but_never_buys_it():
    """Mã ngoài VN30 đang nắm giữ: tỷ trọng đích 0 -> chỉ có lệnh BÁN mã đó (R03); hệ luật không mua thêm."""
    ctx, mu, sig, pi = world(0)
    ctx = dataclasses.replace(ctx, non_members={TICKERS[3]})
    d, _ = run(ctx, mu, sig, pi, MockJev(fail="x"))
    orders, _ = make_orders(d.weights, ctx)
    assert d.weights is not None
    assert not [o for o in orders if o.ticker == TICKERS[3] and o.side == "BUY"]
    assert d.weights[3] <= ctx.shares[3] * ctx.prices[3] / ctx.nav + 1e-6


def test_S07_non_member_sale_limited_by_unsettled_shares():
    """Mã ngoài VN30 mua chưa về hết (T+2): lệnh bán ≤ phần đã về, làm tròn xuống lô; không bán phần chưa về."""
    ctx, *_ = world(0)
    k = 3
    sh = ctx.shares.copy()
    uns = np.zeros(N)
    uns[k] = sh[k] - 100
    ctx = dataclasses.replace(ctx, non_members={TICKERS[k]}, unsettled=uns)
    tgt = np.full(N, 1 / N)
    tgt[k] = 0.0
    tgt /= tgt.sum()
    orders, _ev = make_orders(tgt, ctx)
    sold = [o for o in orders if o.ticker == TICKERS[k] and o.side == "SELL"]
    assert all(o.shares <= 100 for o in sold)


def _seed_prices(conn, days, tickers=("FPT", "VCB")):
    df = pd.DataFrame([{"ticker": t, "date": d, "close": 10.0 + i, "adj_close": 10.0 + i, "volume": 100}
                       for i, d in enumerate(days) for t in tickers])
    repository.upsert("market.prices_daily", df, ["ticker", "date"], conn)
    return df


def test_D01_load_panel_on_first_date_returns_exactly_one_row_and_before_is_empty(conn):
    """as_of = ngày đầu tiên có dữ liệu -> đúng 1 dòng (≤ as_of gồm cả biên); as_of trước ngày đầu -> rỗng."""
    days = pd.bdate_range("2026-01-05", periods=5).date
    _seed_prices(conn, days)
    p = repository.load_panel(days[0], conn=conn)
    assert p.shape == (1, 2) and p.index[0] == pd.Timestamp(days[0])
    assert repository.load_panel(days[0] - dt.timedelta(days=1), conn=conn).empty


def test_D02_load_panel_weekend_as_of_uses_last_session_and_ignores_time_of_day(conn):
    """as_of rơi vào Chủ nhật (hoặc có giờ) -> gồm đến phiên Thứ Sáu, không có phiên tương lai."""
    days = pd.bdate_range("2026-01-05", periods=10).date
    _seed_prices(conn, days)
    sunday = dt.date(2026, 1, 11)
    assert repository.load_panel(sunday, conn=conn).index.max() == pd.Timestamp(days[4])
    assert repository.load_panel(pd.Timestamp("2026-01-09 23:59:59"), conn=conn).index.max() == pd.Timestamp(days[4])


def test_D03_load_panel_missing_session_for_one_ticker_is_nan_not_filled(conn):
    """Một mã thiếu phiên (nghỉ/halt): ô tương ứng là NaN, không điền tiến (không bịa giá), mã kia vẫn có giá."""
    days = pd.bdate_range("2026-01-05", periods=5).date
    df = _seed_prices(conn, days)
    conn.execute("DELETE FROM market.prices_daily WHERE ticker = 'VCB' AND date = ?", [days[2]])
    p = repository.load_panel(days[4], conn=conn)
    assert np.isnan(p.loc[pd.Timestamp(days[2]), "VCB"]) and not np.isnan(p.loc[pd.Timestamp(days[2]), "FPT"])
    assert p["VCB"].isna().sum() == 1 and len(df) == 10


def test_D04_load_panel_unknown_ticker_filter_and_bad_field(conn):
    """Lọc mã không tồn tại -> DataFrame rỗng; field sai -> ValueError (không nội suy SQL)."""
    _seed_prices(conn, pd.bdate_range("2026-01-05", periods=3).date)
    assert repository.load_panel(dt.date(2026, 2, 1), tickers=["ZZZ"], conn=conn).empty
    with pytest.raises(ValueError):
        repository.load_panel(dt.date(2026, 2, 1), field="close; DROP TABLE x", conn=conn)


def test_D05_stale_sessions_boundary_one_allowed_two_blocked():
    """R01: trễ đúng 1 phiên vẫn chạy (có phương án); trễ 2 phiên -> BLOCKED, không gọi Jev, không trọng số."""
    ctx, mu, sig, pi = world(0)
    jev = mock()
    d1, _ = run(dataclasses.replace(ctx, stale_sessions=1), mu, sig, pi, jev)
    assert d1.source != "BLOCKED" and d1.weights is not None and len(jev.calls) >= 1
    jev2 = mock()
    d2, _ = run(dataclasses.replace(ctx, stale_sessions=2), mu, sig, pi, jev2)
    assert d2.source == "BLOCKED" and d2.weights is None and jev2.calls == []


@pytest.mark.parametrize("jump,expected", [(0.07, "OK"), (0.15, "OK"), (0.16, "BAD_JUMP"), (-0.16, "BAD_JUMP")])
def test_D06_price_jump_flag_boundaries(jump, expected):
    """Bước giá ±7% (trần/sàn HOSE) và ±15% (UPCoM) là hợp lệ; ±16% vượt biên -> BAD_JUMP."""
    close = [100.0] * 5 + [100.0 * (1 + jump)]
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    assert quality.flag_quality(df).iloc[-1] == expected


def test_D07_extreme_hist_returns_keep_candidate_metrics_finite():
    """Lịch sử lợi suất cực đoan (±7%/ngày × 20 phiên, tức ±~140% kỳ H) -> VaR/CVaR lịch sử hữu hạn, không NaN."""
    ctx, mu, sig, pi = world(0)
    rng = np.random.default_rng(5)
    hist = rng.choice([-0.07 * 20, 0.07 * 20], size=(250, N))
    cs = generate_candidates(ctx, mu, sig, pi, hist_returns=hist)
    for c in cs:
        for k in ("var95_hist", "cvar95_hist", "vol_h", "exp_ret_h"):
            assert c.metrics[k] is None or np.isfinite(c.metrics[k]), (c.name, k)


def test_D08_nan_prices_in_hist_returns_do_not_poison_metrics():
    """hist_returns có NaN (mã thiếu phiên) -> chỉ số lịch sử vẫn hữu hạn hoặc None, không NaN lan sang quyết định."""
    ctx, mu, sig, pi = world(0)
    hist = np.random.default_rng(6).normal(0, 0.05, (250, N))
    hist[10:40, 4] = np.nan
    d, cs = run(ctx, mu, sig, pi, MockJev(fail="x"), hist=hist)
    for c in cs:
        for k in ("var95_hist", "cvar95_hist"):
            assert c.metrics[k] is None or np.isfinite(c.metrics[k]), (c.name, k)
    assert d.weights is not None and np.all(np.isfinite(d.weights))


def _pool_weights(cs):
    return [c.weights for c in cs if c.passed_hard_rules]


@pytest.mark.parametrize("fail", ["timeout", "429", "schema", "budget", "COST_UNKNOWN"])
def test_J01_any_jev_failure_is_unavailable_and_weights_equal_rule_decision(fail):
    """Mọi lỗi Jev -> status JEV_UNAVAILABLE (không phải xác suất 0), nguồn RULES, trọng số trùng nguyên văn một
    phương án đã qua luật cứng và trùng quyết định hệ luật."""
    ctx, mu, sig, pi = world(0)
    d, cs = run(ctx, mu, sig, pi, MockJev(fail=fail))
    ref, _ = run(ctx, mu, sig, pi, MockJev(fail="other"))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    assert any(np.array_equal(d.weights, w) for w in _pool_weights(cs))
    assert np.array_equal(d.weights, ref.weights) and d.portfolio == ref.portfolio


@pytest.mark.parametrize("probs", [{"BALANCED": 0.6, "GROWTH": 0.1}, {"BALANCED": 5.0, "GROWTH": 5.0},
                                   {"BALANCED": 0.6}, {"BALANCED": 0.6, "GROWTH": 0.6, "MAX_RET": 0.6}])
def test_J02_soft_blend_probabilities_not_summing_to_one_are_normalised(probs):
    """Xác suất Jev không cộng 1 (0,6 / 10 / 0,2 / 1,8): trộn mềm chuẩn hoá theo tổng -> tỷ trọng cuối là tổ hợp lồi
    của các phương án đã qua luật cứng, Σw = 1, khả thi."""
    ctx, mu, sig, pi = world(0)
    d, cs = run(ctx, mu, sig, pi, mock(pick="BALANCED", probs=probs), blend="soft")
    assert d.status == "PASS" and d.source == "JEV" and d.blend is not None
    assert sum(d.blend.values()) == pytest.approx(1.0, abs=1e-12)
    by = {c.name: c.weights for c in cs}
    expect = sum(p * by[n] for n, p in d.blend.items())
    assert np.allclose(d.weights, expect, atol=1e-12) and abs(d.weights.sum() - 1) < 1e-9
    assert d.weights.max() <= ctx.w_max + 1e-9


def test_J03_soft_blend_all_zero_or_negative_probabilities_falls_back_to_hard_choice():
    """Xác suất toàn 0 / âm (khối lượng 0): không chia cho 0; p[nhãn chọn] ≤ 0 nên không đạt θ_hi → INCONCLUSIVE, hệ luật quyết định."""
    ctx, mu, sig, pi = world(0)
    for probs in ({"BALANCED": 0.0, "GROWTH": 0.0}, {"BALANCED": -1.0, "GROWTH": -2.0}):
        d, _cs = run(ctx, mu, sig, pi, mock(pick="GROWTH", probs=probs), blend="soft")
        assert d.status == "INCONCLUSIVE" and d.source == "RULES"


def test_J04_probabilities_for_unasked_candidates_are_ignored():
    """Xác suất cho phương án không được hỏi / không tồn tại (HOLD, 'FOO') không tạo tỷ trọng mới: bị bỏ qua."""
    ctx, mu, sig, pi = world(0)
    jev = MockJev(lambda s, q: {**make_answers(s, q), "Q_PORTFOLIO": {
        "type": "choice", "choice": "BALANCED", "confidence": 0.9,
        "probabilities": {"BALANCED": 0.5, "HOLD": 0.3, "FOO": 0.2}}})
    d, cs = run(ctx, mu, sig, pi, jev, blend="soft")
    assert d.status == "PASS"
    assert set(d.blend or {"BALANCED": 1}) <= {"BALANCED"}
    assert np.allclose(d.weights, {c.name: c.weights for c in cs}["BALANCED"], atol=1e-12)


@pytest.mark.parametrize("bad", [None, [], "text", {"Q_ACTION": "HOLD"}, {"Q_ACTION": {"type": "noul", "noul": 0.5}}])
def test_J05_malformed_answers_object_is_unavailable_and_rules_decide(bad):
    """Trả lời sai cấu trúc (None, list, chuỗi, kiểu câu hỏi sai) -> JEV_UNAVAILABLE, hệ luật quyết định, không ném lỗi."""
    ctx, mu, sig, pi = world(0)
    d, cs = run(ctx, mu, sig, pi, MockJev(lambda s, q: bad))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES"
    assert d.weights is not None and any(np.array_equal(d.weights, w) for w in _pool_weights(cs))


def test_J06_jev_unavailable_session_records_no_jev_weights_and_has_orders(conn):
    """Phiên có Jev lỗi: bản ghi quyết định ghi nguồn RULES + judge_status JEV_UNAVAILABLE; vẫn có lệnh theo hệ luật."""
    ctx, mu, sig, pi = world(0)
    r = session.decide_session(ctx, mu, sig, pi, MockJev(fail="timeout"), cfg=cfg_for("ENFORCE"), conn=conn,
                               run_id="j6")
    assert conn.execute("SELECT source, judge_status FROM dss.decisions WHERE run_id = 'j6'").fetchone() == (
        "RULES", "JEV_UNAVAILABLE")
    assert r.decision.weights is not None


def test_J07_budget_exhausted_real_client_falls_back_without_network(conn):
    """JevClient thật, ngân sách 0 (hết): không có request nào ra mạng, quyết định JEV_UNAVAILABLE -> hệ luật."""
    import httpx

    from app.dss.monitoring.jev_client import JevClient
    hits = []

    def handler(req):
        hits.append(req)
        return httpx.Response(200, json={})

    ctx, mu, sig, pi = world(0)
    cl = JevClient(conn, api_key="sk-test-key", budget_usd=0.0, transport=httpx.MockTransport(handler))
    d, _ = run(ctx, mu, sig, pi, cl)
    assert hits == [] and d.status == "JEV_UNAVAILABLE" and d.source == "RULES" and d.weights is not None


def test_J08_shadow_mode_never_applies_jev_even_when_jev_would_pass():
    """SHADOW: Jev trả lời hợp lệ (PASS) nhưng quyết định áp dụng vẫn là hệ luật, nguồn RULES; không đụng tỷ trọng Jev."""
    ctx, mu, sig, pi = world(0)
    d, _cs = run(ctx, mu, sig, pi, mock(pick="GROWTH"), mode="SHADOW")
    ref, _ = run(ctx, mu, sig, pi, MockJev(fail="x"))
    assert d.source == "RULES" and np.array_equal(d.weights, ref.weights)
