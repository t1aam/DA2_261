"""5 thay đổi tầng dự báo — tập huấn luyện độc lập danh mục, ensemble seed, nhãn vượt trội + view tương đối, lưu μ thô,
dịch nhãn. Mỗi thay đổi nằm sau một khoá cấu hình; giá trị tắt (members_or_held, [], raw, 0) phải tái tạo từng bit kết quả khi chưa có thay đổi.
File `test_p18_*.py` đọc cấu hình thật (xem tests/conftest.py)."""
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from app.backtest import ic_test
from app.backtest import prefit as PF
from app.backtest.backtest import RUN_TABLES, run_backtest
from app.db import engine, migrate
from app.dss.optimization.fast_path import bl_closed_form
from app.dss.types import ViewSet
from app.models import hypernet_lstm as hl
from app.models import strategies as S
from app.models import views as v
from tests.test_backtest import DAYS, I0, TICK, bt_settings, count, seed_db
from tests.test_nets import B3, B4, H, L, make_market, make_returns

SMALL3 = {**B3, "epochs": 3, "hidden": 4}
SMALL4 = {**B4, "epochs": 3, "hidden": 4, "hyper_hidden": 4}


@pytest.fixture
def opts(monkeypatch):
    """opts(target, shift, seeds) đặt cấu hình tầng dự báo cho B3/B4."""
    def set_(target="raw", shift=0, seeds=()):
        f = lambda: (target, shift, list(seeds))
        monkeypatch.setattr(v, "view_options", f)
        monkeypatch.setattr(hl, "view_options", f)
    return set_


def _legacy_samples(R, L_, H_, e_max):
    """Bản chép nguyên văn của make_samples (đối chứng)."""
    win = np.lib.stride_tricks.sliding_window_view(R[:e_max - H_ + 1], L_, axis=0)
    lab = np.lib.stride_tricks.sliding_window_view(R[L_:e_max + 1], H_, axis=0).sum(-1)
    ok = np.isfinite(win).all(-1) & np.isfinite(lab)
    k, i = np.nonzero(ok)
    return k + (L_ - 1), i, win[k, i], lab[k, i]


def test_p17_values_reproduce_legacy_samples_bit_for_bit():
    rng = np.random.default_rng(0)
    R = rng.normal(0, 0.01, (80, 5))
    R[10:14, 2] = np.nan
    got, ref = v.make_samples(R, L, H, 70), _legacy_samples(R, L, H, 70)
    for a, b in zip(got, ref, strict=True):
        np.testing.assert_array_equal(a, b)
    assert v.label_cutoff(pd.bdate_range("2020-01-01", periods=100), "2020-03-02", H) == v.label_cutoff(
        pd.bdate_range("2020-01-01", periods=100), "2020-03-02", H, 0)


def test_prepare_p17_values_equal_default_and_base_is_mean_label():
    ret = make_returns(1)
    a = v.prepare(ret, ret.index[500], L, H, 0.4)
    b = v.prepare(ret, ret.index[500], L, H, 0.4, target="raw", shift=0)
    for f in ("s", "i", "X", "y", "scale", "base", "tr", "es", "va"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    j = int(a.i[a.tr][0])
    np.testing.assert_allclose(a.base[j], (a.y[a.tr & (a.i == j)] * a.scale[j] * np.sqrt(H)).mean(), rtol=1e-12)


def test_label_shift_window_is_sum_r_s_plus_1_plus_shift_to_s_plus_h_plus_shift():
    rng = np.random.default_rng(1)
    R = rng.normal(0, 0.01, (90, 4))
    for sh in (0, 1, 3):
        s, i, X, y = v.make_samples(R, L, H, 80, sh)
        assert (s + H + sh).max() <= 80 and len(s)
        for k in (0, len(s) // 2, len(s) - 1):
            np.testing.assert_allclose(y[k], R[s[k] + 1 + sh:s[k] + H + sh + 1, i[k]].sum(), atol=1e-15)
            np.testing.assert_array_equal(X[k], R[s[k] - L + 1:s[k] + 1, i[k]])


@pytest.mark.parametrize("target", ["raw", "excess"])
@pytest.mark.parametrize("shift", [0, 1])
def test_no_lookahead_poisoning_after_label_cutoff_changes_nothing(target, shift):
    """Mọi đại lượng tại t chỉ dùng dữ liệu ≤ t, và dữ liệu sau ngày cuối nhãn cho phép không ảnh hưởng mẫu/chuẩn hoá."""
    ret = make_returns(2)
    t = ret.index[500]
    e_max = v.label_cutoff(ret.index, t, H, shift)
    assert e_max <= 500
    a = v.prepare(ret, t, L, H, 0.4, target=target, shift=shift)
    assert a.s.max() + H + shift <= e_max
    poisoned = ret.copy()
    poisoned.iloc[e_max + 1:501] = 5.0
    future = ret.copy()
    future.iloc[501:] = 9.0
    for other in (poisoned, future):
        c = v.prepare(other, t, L, H, 0.4, target=target, shift=shift)
        for f in ("s", "i", "X", "y", "scale", "base"):
            np.testing.assert_array_equal(getattr(a, f), getattr(c, f))


def test_label_shift_changes_labels_and_cutoff_but_keeps_embargo_gap():
    ret = make_returns(3)
    t = ret.index[400]
    a = v.prepare(ret, t, L, H, 0.4, shift=0)
    b = v.prepare(ret, t, L, H, 0.4, shift=1)
    assert a.s.max() == b.s.max() == 400 - 2 * H - 1
    assert not np.array_equal(a.y, b.y)
    assert v.label_cutoff(ret.index, t, H, 1) == v.label_cutoff(ret.index, t, H, 0) + 1


def test_excess_labels_sum_to_zero_per_date_inputs_demeaned_base_zero():
    ret = make_returns(4)
    ret.iloc[100:130, 2] = np.nan
    P = v.prepare(ret, ret.index[600], L, H, 0.4, target="excess")
    raw_y = P.y * (P.scale[P.i] * np.sqrt(H))
    for s in np.unique(P.s)[::37]:
        assert abs(raw_y[P.s == s].sum()) < 1e-12
    assert not np.isin(2, P.i[(P.s >= 100) & (P.s < 130 + H)])
    R = ret.to_numpy(float)
    Rx = R - np.nanmean(R, axis=1, keepdims=True)
    k = 17
    np.testing.assert_allclose(P.X[k], np.clip(Rx[P.s[k] - L + 1:P.s[k] + 1, P.i[k]] / P.scale[P.i[k]], -10, 10), atol=1e-12)
    assert (P.base[np.unique(P.i[P.tr])] == 0).all()


def test_excess_single_ticker_is_degenerate_error_and_bad_target_rejected():
    """Một mã: r − TB = 0 ⇒ độ lệch chuẩn 0 ⇒ mã bị loại ⇒ ValueError rõ ràng (không phải IndexError)."""
    ret = make_returns(5, n=1)
    with pytest.raises(ValueError, match="quá ít mẫu"):
        v.prepare(ret, ret.index[500], L, H, 0.4, target="excess")
    with pytest.raises(ValueError, match="target"):
        v.prepare(ret, ret.index[500], L, H, 0.4, target="rank")


def test_predict_inputs_excess_matches_training_window():
    ret = make_returns(6)
    t = ret.index[450]
    P = v.prepare(ret, t, L, H, 0.4, target="excess")
    Xs, valid, _, p, _idx = v.predict_inputs(ret, t, P.tickers, L, P.scale, excess=True)
    Rx = v.excess_returns(ret.to_numpy(float)[:p + 1])
    np.testing.assert_allclose(Xs, v.standardize(Rx[p - L + 1:].T, P.scale[:, None]), atol=1e-15)
    assert valid.all()
    X0, *_ = v.predict_inputs(ret, t, P.tickers, L, P.scale)
    assert not np.allclose(X0, Xs)


def _inp(n=5, ok=None):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n, n))
    Sig = A @ A.T / n * 0.01 + np.eye(n) * 0.01
    ok = np.ones(n, bool) if ok is None else np.asarray(ok)
    return S.Inputs([f"T{j}" for j in range(n)], ok, Sig, np.zeros(n), 0.05 * Sig @ (ok / ok.sum()), ok / ok.sum(), 3.0, "equal", None)


def _view(inp, q, om, kept, rel):
    return ViewSet("B3", None, list(inp.tickers), np.where(kept, q, 0.0), np.where(kept, om, np.inf), np.zeros(len(q)),
                   np.asarray(kept, bool), relative=rel)


def test_relative_P_rows_are_ei_minus_mean_over_ok():
    P = S.relative_P([1, 1, 1, 0])
    np.testing.assert_allclose(P[0], [2 / 3, -1 / 3, -1 / 3, 0])
    np.testing.assert_allclose(P[3], [-1 / 3, -1 / 3, -1 / 3, 1])
    np.testing.assert_allclose(P[:3].sum(1), 0, atol=1e-15)
    Pa = S.relative_P([1, 1, 1, 0], absolute=[0, 1, 0, 0])
    np.testing.assert_array_equal(Pa[1], np.eye(4)[1])
    assert S.relative_P([0, 0]).shape == (2, 2)


def test_bl_posterior_relative_equals_explicit_general_P_and_absolute_unchanged():
    ok = [1, 1, 1, 1, 0]
    inp = _inp(5, ok)
    q, om, kept = np.array([0.02, -0.01, 0.0, 0.03, 0.5]), np.array([1e-3, 2e-3, 1e-3, 5e-4, 1e-3]), np.array([1, 1, 0, 1, 1], bool)
    mu_r, sg_r = S.bl_posterior(inp, _view(inp, q, om, kept, True), 0.05)
    sel = [0, 1, 3]
    P = np.eye(5)[sel] - np.asarray(ok, float) / 4
    mu_e, sg_e = bl_closed_form(inp.pi, inp.Sigma, 0.05, q[sel], om[sel], P)
    np.testing.assert_allclose(mu_r, mu_e, atol=1e-15)
    np.testing.assert_allclose(sg_r, sg_e, atol=1e-15)
    mu_a, _ = S.bl_posterior(inp, _view(inp, q, om, kept, False), 0.05)
    mu_i, _ = bl_closed_form(inp.pi, inp.Sigma, 0.05, np.where(kept & np.asarray(ok, bool), q, 0.0),
                             np.where(kept & np.asarray(ok, bool), om, np.inf))
    np.testing.assert_array_equal(mu_a, mu_i)
    assert not np.allclose(mu_r, mu_a)
    mu_n, sg_n = S.bl_posterior(inp, _view(inp, q, om, np.zeros(5, bool), True), 0.05)
    np.testing.assert_allclose(mu_n, inp.pi)
    np.testing.assert_allclose(sg_n, 1.05 * inp.Sigma)


def test_relative_view_does_not_move_market_level_only_spread():
    """Một view tương đối +x cho mã 0 không đổi trung bình μ_BL theo w_mkt ngoài phần lan qua Σ: tổng hàng P = 0."""
    inp = _inp(4)
    kept = np.array([1, 0, 0, 0], bool)
    mu, _ = S.bl_posterior(inp, _view(inp, np.array([0.05, 0, 0, 0]), np.full(4, 1e-3), kept, True), 0.05)
    P0 = S.relative_P(inp.ok)[0]
    assert abs(P0.sum()) < 1e-15 and (mu - inp.pi)[0] > 0


def _mk(cls, base, kw):
    base = {k: x for k, x in base.items() if k != "seed"}
    return cls(**base, **kw)


def test_b3_ensemble_forecast_is_mean_of_members_and_stats_on_mean(opts):
    ret = make_returns(7)
    t = ret.index[600]
    opts("raw", 0, [3, 4, 5])
    m = _mk(v.LSTMViews, SMALL3, {}).fit(ret, t)
    vs = m.predict(ret, t)
    assert m.member_seeds_ == [3, 4, 5] and set(vs.q_members) == {3, 4, 5}
    np.testing.assert_allclose(vs.q_raw, np.mean([vs.q_members[s] for s in (3, 4, 5)], axis=0), rtol=1e-12)
    P = v.prepare(ret, t, L, H, SMALL3["val_frac"])
    mean_std = np.mean([v.lstm_predict(p, P.X) for p in m.members_], axis=0)
    om, _sk, skr = v.oos_stats(P, mean_std, H)
    np.testing.assert_array_equal(m.omega_, om)
    np.testing.assert_array_equal(m.skill_raw_, skr)
    one = v.oos_stats(P, v.lstm_predict(m.members_[0], P.X), H)[0]
    assert not np.allclose(one[np.isfinite(one)], om[np.isfinite(om)])
    np.testing.assert_array_equal(np.where(vs.kept, vs.q, 0), np.where(vs.kept, vs.q_raw, 0))


def test_b3_ensemble_deterministic_and_member_equals_single_seed_model(opts):
    ret = make_returns(8)
    t = ret.index[600]
    opts("raw", 0, [11, 12])
    a = _mk(v.LSTMViews, SMALL3, {}).fit(ret, t).predict(ret, t)
    b = _mk(v.LSTMViews, SMALL3, {}).fit(ret, t).predict(ret, t)
    np.testing.assert_array_equal(a.q_raw, b.q_raw)
    opts("raw", 0, [])
    single = _mk(v.LSTMViews, SMALL3, {"seed": 11}).fit(ret, t).predict(ret, t)
    assert list(single.q_members) == [11] and single.relative is False
    np.testing.assert_array_equal(single.q_members[11], a.q_members[11])
    p17 = _mk(v.LSTMViews, SMALL3, {"seed": 11}).fit(ret, t)
    np.testing.assert_array_equal(single.omega, p17.predict(ret, t).omega)
    np.testing.assert_array_equal(single.q, np.where(single.kept, single.q_raw, 0))


def test_b3_empty_seed_list_uses_models_seed_and_explicit_seed_disables_ensemble(opts):
    opts("raw", 0, [])
    assert v.LSTMViews().seeds == [v.load_settings()["models"]["seed"]]
    opts("raw", 0, [1, 2, 3])
    assert v.LSTMViews().seeds == [1, 2, 3] and v.LSTMViews(seed=9).seeds == [9]


def test_b4_ensemble_mean_determinism_and_single_member_equals_p17(opts):
    ret = make_returns(9, n=5, t=400)
    mkt = make_market(ret)
    t = ret.index[330]
    opts("raw", 0, [21, 22])
    m = _mk(hl.HypernetLSTMViews, SMALL4, {}).fit(ret, t, mkt)
    vs = m.predict(ret, t, mkt)
    m2 = _mk(hl.HypernetLSTMViews, SMALL4, {}).fit(ret, t, mkt)
    np.testing.assert_array_equal(vs.q_raw, m2.predict(ret, t, mkt).q_raw)
    np.testing.assert_allclose(vs.q_raw, np.mean([vs.q_members[21], vs.q_members[22]], axis=0), rtol=1e-12)
    assert len(m.members_) == 2 and m.net_ is m.members_[0]
    opts("raw", 0, [])
    one = _mk(hl.HypernetLSTMViews, SMALL4, {"seed": 21}).fit(ret, t, mkt).predict(ret, t, mkt)
    np.testing.assert_array_equal(one.q_raw, vs.q_members[21])
    np.testing.assert_array_equal(one.q, np.where(one.kept, one.q_raw, 0))


def test_b4_excess_target_flags_view_relative(opts):
    ret = make_returns(10, n=5, t=400)
    opts("excess", 1, [])
    m = _mk(hl.HypernetLSTMViews, SMALL4, {"seed": 3}).fit(ret, ret.index[330], make_market(ret))
    vs = m.predict(ret, ret.index[330], make_market(ret))
    assert vs.relative and (m.target, m.shift) == ("excess", 1)
    assert np.isfinite(vs.q_raw).all()


def _px(n=60, k=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0)), index=idx, columns=list("ABCDEF"))


def test_realized_uses_shifted_window():
    px = _px()
    d = px.index[10]
    np.testing.assert_allclose(ic_test.realized(px, d, 5, 0), np.log(px.iloc[15] / px.iloc[10]))
    np.testing.assert_allclose(ic_test.realized(px, d, 5, 1), np.log(px.iloc[16] / px.iloc[11]))
    assert ic_test.realized(px, px.index[-6], 5, 1) is None and ic_test.realized(px, px.index[-6], 5, 0) is not None


def test_ic_series_raw_mode_uses_all_forecast_tickers_not_only_kept():
    px = _px()
    d = px.index[10]
    y = ic_test.realized(px, d, 5, 1)
    q_raw = y.rank().to_numpy()
    df = pd.DataFrame({"q": 0.0, "omega": np.inf, "skill": 0.0, "kept": [True, True, False, False, False, False],
                       "skill_raw": 0.0, "q_raw": q_raw}, index=px.columns)
    views = {d: df}
    assert ic_test.ic_series(views, px, 5, 1).empty
    r = ic_test.ic_series(views, px, 5, 1, raw=True)
    assert r.iloc[0] == pytest.approx(1.0)
    assert ic_test.ic_series(views, px, 5, 1, raw=True, excess=True).iloc[0] == pytest.approx(r.iloc[0])
    wrong = ic_test.ic_series(views, px, 5, 0, raw=True).iloc[0]
    assert wrong < 1.0
    df2 = df.copy()
    df2.loc[["C", "D"], "q_raw"] = np.nan
    assert len(ic_test.ic_series({d: df2}, px, 5, 1, raw=True)) == 1
    df2.loc[["A", "B"], "q_raw"] = np.nan
    assert ic_test.ic_series({d: df2}, px, 5, 1, raw=True).empty


class _Rec:
    """Mô hình giả ghi tập cột mỗi lần fit; trả q_raw và q_members cho mọi mã."""
    log: ClassVar[list] = []

    def fit(self, returns, as_of, market=None):
        _Rec.log.append((pd.Timestamp(as_of), tuple(returns.columns)))
        return self

    def predict(self, returns, as_of, market=None):
        n = returns.shape[1]
        q = returns.tail(20).mean().to_numpy() * 20
        kept = np.arange(n) % 2 == 0
        return ViewSet("B3", as_of.date(), list(returns.columns), np.where(kept, q, 0.0), np.where(kept, 1e-3, np.inf),
                       np.where(kept, 0.2, 0.0), kept, skill_raw=np.full(n, 0.1), q_raw=q, q_members={1: q, 2: q + 1e-4},
                       relative=False)


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "p18.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def _delisted_db(conn):
    """F ngừng có giá từ ngày I0+25 (mốc 3 = I0+40 không có giá F) nhưng B0 vẫn giữ F từ mốc đầu."""
    seed_db(conn)
    conn.execute("DELETE FROM market.prices_daily WHERE ticker = 'F' AND date >= ?", [DAYS[I0 + 25].date()])


def _fits(conn, train_universe, strategies, run_id):
    _Rec.log = []
    s = bt_settings(train_universe=train_universe)
    run_backtest({"B3": _Rec}, strategies=strategies, settings=s, conn=conn, end=DAYS[I0 + 59].date(), run_id=run_id)
    return dict(_Rec.log)


def test_train_universe_members_ignores_holdings_and_p17_value_keeps_held(conn):
    _delisted_db(conn)
    late = DAYS[I0 + 40]
    held = _fits(conn, "members_or_held", ["B0", "B3"], "p17")
    assert "F" in held[late]
    a = _fits(conn, "members", ["B0", "B3"], "m1")
    b = _fits(conn, "members", ["B3"], "m2")
    assert a[late] == b[late] == tuple(c for c in TICK if c != "F")
    assert a[DAYS[I0]] == tuple(TICK)


def test_prefit_plan_members_has_no_held_variant():
    dates = pd.bdate_range("2024-01-01", periods=100)
    raw = np.ones((100, 3))
    raw[40, 1] = np.nan
    both = PF.plan(dates, raw, ["A", "B", "C"], 0, 20, 2)
    mem = PF.plan(dates, raw, ["A", "B", "C"], 0, 20, 2, train_universe="members")
    assert [i for i, _ in both] == [0, 40, 40, 80] and [i for i, _ in mem] == [0, 40, 80]
    assert mem[1][1] == ["A", "C"] and mem == [x for x in both if x[1] != ["A", "B", "C"] or x[0] != 40]


def test_backtest_writes_q_raw_members_and_reruns_clean(conn):
    seed_db(conn)
    assert "model.views_members" in RUN_TABLES
    s = bt_settings()
    run_backtest({"B3": _Rec}, strategies=["B3"], settings=s, conn=conn, end=DAYS[I0 + 45].date(), run_id="w")
    n_views, n_mem = count(conn, "model.views", "w"), count(conn, "model.views_members", "w")
    assert n_views > 0 and n_mem == 2 * n_views
    nq = conn.execute("SELECT COUNT(*) FROM model.views WHERE run_id = 'w' AND q_raw IS NOT NULL").fetchone()[0]
    assert nq == n_views
    kept_zero = conn.execute("SELECT COUNT(*) FROM model.views WHERE run_id = 'w' AND NOT kept AND q = 0 AND q_raw <> 0").fetchone()[0]
    assert kept_zero > 0
    seeds = {r[0] for r in conn.execute("SELECT DISTINCT seed FROM model.views_members WHERE run_id = 'w'").fetchall()}
    assert seeds == {1, 2}
    run_backtest({"B3": _Rec}, strategies=["B3"], settings=s, conn=conn, end=DAYS[I0 + 45].date(), run_id="w")
    assert count(conn, "model.views_members", "w") == n_mem and count(conn, "model.views", "w") == n_views


def test_old_viewset_without_q_raw_writes_null_and_no_member_rows(conn):
    seed_db(conn)

    class Old(_Rec):
        def predict(self, returns, as_of, market=None):
            n = returns.shape[1]
            return ViewSet("B3", as_of.date(), list(returns.columns), np.zeros(n), np.full(n, np.inf), np.zeros(n), np.zeros(n, bool))
    run_backtest({"B3": Old}, strategies=["B3"], settings=bt_settings(), conn=conn, end=DAYS[I0 + 45].date(), run_id="o")
    assert count(conn, "model.views_members", "o") == 0
    assert conn.execute("SELECT COUNT(*) FROM model.views WHERE run_id = 'o' AND q_raw IS NOT NULL").fetchone()[0] == 0


def test_migration_004_creates_members_table_and_q_raw_column(conn):
    cols = {r[0] for r in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'views'").fetchall()}
    assert "q_raw" in cols
    assert conn.execute("SELECT COUNT(*) FROM model.views_members").fetchone()[0] == 0


def test_relative_views_flow_through_backtest_without_error(conn):
    """Mô hình trả view tương đối: backtest R chạy được và chỉ số dự báo dùng lợi suất vượt trội."""
    seed_db(conn)

    class Rel(_Rec):
        def predict(self, returns, as_of, market=None):
            vs = super().predict(returns, as_of, market)
            vs.relative = True
            return vs
    r = run_backtest({"B3": Rel}, strategies=["B3", "B0"], settings=bt_settings(), conn=conn, end=DAYS[I0 + 59].date(), run_id="rel")
    assert np.isfinite(r.nav["B3"]).all() and r.metrics["B3"]["forecast"]["n_obs"] > 0
