"""Dữ liệu phái sinh VN30 + khối ngoại (nạp, làm sạch, đọc nhân quả), đặc trưng s_t thêm của B4, nowcast và bộ thu thập."""
import json
from datetime import date, datetime

import httpx
import numpy as np
import pandas as pd
import pytest

from app.data import extra_sources as X
from app.data import intraday
from app.data import intraday_store as store
from app.db import repository as R
from app.models import hypernet_lstm as hl
from app.models import nowcast as NC
from tests.test_nets import B4, make_market, make_returns
from tests.test_ui import DAYS, TICK, conn  # noqa: F401


def _row(d, kl_mua, gt_mua, kl_ban, gt_ban, px="46,30 (+3,81%)"):
    return {"Symbol": "FPT", "Ngay": d, "KLMua": kl_mua, "GtMua": gt_mua, "KLBan": kl_ban, "GtBan": gt_ban, "KLGDRong": 0,
            "GTDGRong": 0, "ThayDoi": px, "RoomConLai": 100.0, "DangSoHuu": 24.7}


def _payload(rows, total=None):
    return {"Data": {"TotalCount": len(rows) if total is None else total, "Data": rows}, "Message": None, "Success": True}


def test_parse_cafef_fields_and_price():
    df, tc = X.parse_cafef(_payload([_row("30/11/2026", 3074000, 140984405000, 1049900, 48229070000),
                                      {"Ngay": "sai"}], total=7), "FPT")
    assert tc == 7 and len(df) == 1 and list(df.columns) == X.FOREIGN_COLS
    r = df.iloc[0]
    assert r["date"] == date(2026, 11, 30) and r["buy_vol"] == 3074000 and r["sell_val"] == 48229070000
    assert r["close_raw"] == pytest.approx(46300.0)


def test_fetch_pages_by_30_per_year_with_mmddyyyy_params():
    seen = []
    days = pd.bdate_range("2025-01-02", periods=70)

    def handler(req):
        q = dict(req.url.params)
        seen.append(q)
        y = int(q["StartDate"][-4:])
        rows = [_row(d.strftime("%d/%m/%Y"), 10, 460000, 5, 230000) for d in days if d.year == y]
        p = int(q["PageIndex"])
        return httpx.Response(200, json=_payload(rows[(p - 1) * 30:p * 30], total=len(rows)))

    f = X.CafefForeign(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    out = f.fetch("FPT", "2025-01-01", "2025-04-30")
    assert len(out) == 70 and f.requests == 3
    assert seen[0]["StartDate"] == "01/01/2025" and seen[0]["EndDate"] == "04/30/2025" and seen[0]["PageSize"] == "30"


def test_fetch_success_false_raises():
    f = X.CafefForeign(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"Success": False, "Message": "x"})),
                       sleep=lambda s: None)
    with pytest.raises(ValueError, match="Success"):
        f.fetch("FPT", "2025-01-01", "2025-01-31")


def test_clean_foreign_dups_conflicts_calendar_negative_price():
    cal = [date(2025, 1, d) for d in (2, 3, 6, 7, 8)]
    rows = [_row("02/01/2025", 10, 463000, 5, 231500)] * 3
    rows += [_row("03/01/2025", 10, 463000, 5, 231500), _row("03/01/2025", 99, 463000, 5, 231500)]
    rows += [_row("04/01/2025", 10, 463000, 5, 231500)]
    rows += [_row("06/01/2025", -1, 463000, 5, 231500)]
    rows += [_row("07/01/2025", 10, 4630000, 5, 231500)]
    rows += [_row("08/01/2025", 10, 463000, 5, 231500)]
    raw, _ = X.parse_cafef(_payload(rows), "FPT")
    clean, rep = X.clean_foreign(raw, cal)
    r = rep["FPT"]
    assert (r["raw"], r["exact_dup"], r["conflict_dates"], r["off_calendar"], r["negative_or_empty"]) == (9, 2, 1, 1, 1)
    assert r["kept"] == 3 and r["price_flag"] == 1
    assert list(clean["date"]) == [date(2025, 1, 2), date(2025, 1, 7), date(2025, 1, 8)]
    assert r["coverage"] == pytest.approx(3 / 5)


class _FakeVci:
    def get_ohlcv(self, symbol, start, end):
        d = pd.to_datetime(list(DAYS[-30:]))
        return pd.DataFrame({"date": d, "open": 1000.0, "high": 1010.0, "low": 990.0, "close": np.linspace(1000, 1030, 30),
                             "volume": np.arange(30) * 100.0})


def _seed_foreign(db):
    R.ensure_extra_tables(db)
    d = DAYS.date
    rows = [{"ticker": t, "date": d[i], "buy_vol": 1.0, "sell_vol": 1.0, "buy_val": 100.0 + (j == 0) * 50, "sell_val": 80.0,
             "room": 0.0, "own_pct": 0.0, "close_raw": 1.0} for i in range(-10, 0) for j, t in enumerate(TICK[:2] + ["ZZZ"])]
    R.upsert("market.foreign_daily", pd.DataFrame(rows), ["ticker", "date"], db)


def test_futures_and_foreign_readers_are_causal_and_member_filtered(conn):  # noqa: F811
    assert R.load_futures(DAYS[-1], conn).empty and R.load_foreign_basket(DAYS[-1], conn, "current").empty
    assert X.load_futures(_FakeVci(), conn, DAYS[-1].date()) == 30
    f = R.load_futures(DAYS[-5], conn)
    assert f.index.max() <= DAYS[-5] and list(f.columns) == ["VN30F1M", "VN30F1M_VOL"]
    _seed_foreign(conn)
    b = R.load_foreign_basket(DAYS[-1], conn, "current")
    assert len(b) == 10 and b["FOREIGN_BUY"].iloc[-1] == 250.0 and b["FOREIGN_SELL"].iloc[-1] == 160.0
    assert R.load_foreign_basket(DAYS[-3], conn, "current").index.max() <= DAYS[-3]


def test_load_model_market_equals_load_index_by_default(conn):  # noqa: F811
    from app.config import load_settings
    s = load_settings()
    assert s["models"]["b4"]["state_extra"] == []
    pd.testing.assert_frame_equal(R.load_model_market(DAYS[-1], conn, s), R.load_index(DAYS[-1], conn=conn))
    X.load_futures(_FakeVci(), conn, DAYS[-1].date())
    _seed_foreign(conn)
    s["models"]["b4"]["state_extra"] = ["basis", "foreign5"]
    m = R.load_model_market(DAYS[-1], conn, s)
    assert {"VN30", "VN30F1M", "VN30F1M_VOL", "FOREIGN_BUY", "FOREIGN_SELL"} <= set(m.columns)
    assert m["VN30F1M"].notna().sum() == 30 and m.index.max() <= DAYS[-1]


def _extra_market(ret, seed=3):
    rng = np.random.default_rng(seed)
    mk = make_market(ret)
    mk["VN30F1M"] = mk["VN30"] * (1 + 0.003 * rng.standard_normal(len(mk)))
    mk["VN30F1M_VOL"] = rng.integers(1000, 5000, len(mk)).astype(float)
    mk["FOREIGN_BUY"] = rng.uniform(50, 150, len(mk))
    mk["FOREIGN_SELL"] = rng.uniform(50, 150, len(mk))
    return mk


def test_extra_state_by_hand_and_causal():
    r = make_returns(t=200)
    mk = _extra_market(r)
    ex = ("basis", "basis5", "fut_vol", "foreign5")
    s = hl.market_state(r, mk, extra=ex)
    assert list(s.columns) == hl.STATE_COLS + list(ex)
    t = 150
    assert s["basis"].iloc[t] == pytest.approx(mk["VN30F1M"].iloc[t] / mk["VN30"].iloc[t] - 1)
    assert s["basis5"].iloc[t] == pytest.approx(np.mean(mk["VN30F1M"].iloc[t - 4:t + 1] / mk["VN30"].iloc[t - 4:t + 1] - 1))
    v = mk["VN30F1M_VOL"]
    assert s["fut_vol"].iloc[t] == pytest.approx(np.log(v.iloc[t] / v.iloc[t - 19:t + 1].mean()))
    b, q = mk["FOREIGN_BUY"].iloc[t - 4:t + 1], mk["FOREIGN_SELL"].iloc[t - 4:t + 1]
    assert s["foreign5"].iloc[t] == pytest.approx((b - q).sum() / (b + q).sum())
    mk2 = mk.copy()
    mk2.iloc[t + 1:, 1:] *= 3.0
    s2 = hl.market_state(r, mk2, extra=ex)
    pd.testing.assert_frame_equal(s.iloc[:t + 1], s2.iloc[:t + 1])
    rows = hl.market_state(r, mk, rows=[t], extra=ex).iloc[t]
    assert np.array_equal(rows.to_numpy(), s.iloc[t].to_numpy(), equal_nan=True)


def test_extra_state_missing_column_or_name_raises():
    r = make_returns(t=120)
    with pytest.raises(ValueError, match="VN30F1M"):
        hl.market_state(r, make_market(r), extra=("basis",))
    with pytest.raises(ValueError, match="không hỗ trợ"):
        hl.market_state(r, _extra_market(r), extra=("xyz",))
    with pytest.raises(ValueError, match="không hỗ trợ"):
        hl.HypernetLSTMViews(**B4, state_extra=("xyz",))


def test_fill_features_zero_before_listing_flag_causal_and_nan_after():
    r = make_returns(t=200)
    mk = _extra_market(r)
    mk.loc[: r.index[79], "VN30F1M"] = np.nan
    mk.loc[r.index[120], "VN30F1M"] = np.nan
    s = hl.market_state(r, mk, extra=("basis0", "basis5_0", "fut_live"))
    assert (s["fut_live"].iloc[:80] == 0).all() and (s["fut_live"].iloc[80:] == 1).all()
    assert (s["basis0"].iloc[:80] == 0).all() and np.isnan(s["basis0"].iloc[120])
    assert s["basis0"].iloc[100] == pytest.approx(mk["VN30F1M"].iloc[100] / mk["VN30"].iloc[100] - 1)
    assert s["basis5_0"].iloc[60] == 0 and np.isnan(s["basis5_0"].iloc[122])
    trunc = hl.market_state(r.iloc[:90], mk.iloc[:90], extra=("basis0", "fut_live"))
    pd.testing.assert_frame_equal(trunc, s.iloc[:90][list(trunc.columns)])


def test_extra_state_missing_days_are_nan_not_filled():
    r = make_returns(t=120)
    mk = _extra_market(r)
    mk.loc[r.index[100], "VN30F1M"] = np.nan
    s = hl.market_state(r, mk, extra=("basis",))
    assert np.isnan(s["basis"].iloc[100]) and np.isfinite(s["basis"].iloc[101])


def test_b4_fits_and_predicts_with_extra_state():
    r = make_returns()
    mk = _extra_market(r)
    m = hl.HypernetLSTMViews(**B4, state_extra=("basis", "foreign5")).fit(r, r.index[600], mk)
    assert m.net_.hyper[0].in_features == 7 and m.s_mean_.shape == (7,)
    v = m.predict(r, r.index[600], mk)
    assert np.isfinite(v.q).all()
    mk_nan = mk.copy()
    mk_nan.loc[r.index[600], "VN30F1M"] = np.nan
    assert np.isfinite(m.predict(r, r.index[600], mk_nan).q).all()


def test_b4_default_unchanged_and_old_pickle_without_attr_predicts():
    r = make_returns()
    mk = make_market(r)
    a = hl.HypernetLSTMViews(**B4).fit(r, r.index[600], mk)
    assert a.state_extra == () and a.net_.hyper[0].in_features == 5
    del a.state_extra
    v = a.predict(r, r.index[600], mk)
    b = hl.HypernetLSTMViews(**B4, state_extra=()).fit(r, r.index[600], mk).predict(r, r.index[600], mk)
    np.testing.assert_array_equal(v.q, b.q)


def test_probe_drops_anchor_where_any_variant_failed_and_never_selects_prod():
    from app.models import probe_state as PS
    rng = np.random.default_rng(0)

    def rec(v, d, sp):
        return {"variant": v, "set": "sparse", "split": sp, "date": pd.Timestamp(d), "q": rng.normal(size=20), "y": rng.normal(size=20),
                "omega": np.ones(20), "kept_frac": 1.0, "epochs_run": 3.0, "best_epoch": 1.0, "secs": 1.0}
    recs = [rec(v, d, "sel" if d < "2022" else "test") for v in ("B4_base", "B4_fut", "B4_prod_2015")
            for d in ("2019-01-02", "2020-01-02", "2022-01-04", "2022-07-01")]
    recs.append({"variant": "B4_fut", "split": "sel", "date": pd.Timestamp("2019-06-03"), "error": "quá ít mẫu", "secs": 0.0})
    recs.append(rec("B4_base", "2019-06-03", "sel"))
    assert pd.Timestamp("2019-06-03") not in {r["date"] for r in PS.usable(recs)}
    sc = PS.scores(recs)
    assert set(sc[sc.split == "sel"].n_dates) == {2}
    sc.loc[sc.variant == "B4_prod_2015", "ic_mean"] = 9.0
    assert PS.select(sc, PS.FAMILIES["từ 2017-08"]) in ("B4_base", "B4_fut")
    assert PS.select(sc, PS.FAMILIES["từ 2015"]) == "B4_prod_2015"
    assert PS.paired(recs, "B4_fut", "B4_base")[2] == 2


def test_nowcast_extend_uses_live_extra_and_never_carries_yesterday():
    r = make_returns(t=120)
    mk = _extra_market(r)
    day = r.index[-1] + pd.offsets.BDay(1)
    last_close = pd.Series(100.0, index=r.columns)
    _, m2, _ = NC.extend(r, mk, last_close * 1.01, last_close, 1500.0, day,
                         {"VN30F1M": 1505.0, "FOREIGN_BUY": 10.0, "FOREIGN_SELL": 4.0})
    row = m2.loc[day]
    assert (row["VN30"], row["VN30F1M"], row["FOREIGN_BUY"], row["FOREIGN_SELL"]) == (1500.0, 1505.0, 10.0, 4.0)
    assert np.isnan(row["VN30F1M_VOL"])
    _, m3, _ = NC.extend(r, mk, last_close, last_close, 1500.0, day)
    assert m3.loc[day, ["VN30F1M", "FOREIGN_BUY", "FOREIGN_SELL", "VN30F1M_VOL"]].isna().all()


BOARD = [{"listingInfo": {"symbol": "FPT", "ticker": "FPT", "refPrice": 44600},
          "matchPrice": {"matchPrice": 46300, "accumulatedVolume": 17323800, "foreignBuyVolume": 3074229, "foreignSellVolume": 1050070,
                         "foreignBuyValue": 140995091300, "foreignSellValue": 48236858800, "currentRoom": 454243820, "openInterest": None}}]


def test_latest_board_and_futures_two_step_lookup():
    calls = []

    def handler(req):
        sym = json.loads(req.content)["symbols"]
        calls.append(sym)
        if sym == ["VN30F1M"]:
            return httpx.Response(200, json=[{"listingInfo": {"symbol": "VN30F1M", "ticker": "41I1GC000"}, "matchPrice": {}}])
        if sym == ["41I1GC000"]:
            return httpx.Response(200, json=[{"listingInfo": {"symbol": "41I1GC000", "ticker": "41I1GC000"},
                                              "matchPrice": {"matchPrice": 1761, "accumulatedVolume": 244465, "openInterest": 33915}}])
        return httpx.Response(200, json=BOARD)

    tr = httpx.MockTransport(handler)
    b = intraday.latest_board(["FPT"], tr)
    assert b.loc[0, "foreign_buy_val"] == 140995091300 and b.loc[0, "price"] == 46300 and np.isnan(b.loc[0, "open_interest"])
    f = intraday.latest_futures(tr)
    assert calls[-2:] == [["VN30F1M"], ["41I1GC000"]]
    assert (f.loc[0, "symbol"], f.loc[0, "ticker"], f.loc[0, "price"], f.loc[0, "open_interest"]) == ("VN30F1M", "41I1GC000", 1761, 33915)
    assert intraday.latest_board(["FPT"], httpx.MockTransport(lambda r: httpx.Response(500))) is None


def test_store_extra_roundtrip_and_staleness(tmp_path):
    c = store.connect(tmp_path / "i.sqlite")
    now = datetime(2026, 12, 1, 10, 0, 0)
    board = pd.DataFrame([{"symbol": "AAA", "foreign_buy_val": 10.0, "foreign_sell_val": 4.0, "foreign_buy_vol": 1.0,
                           "foreign_sell_vol": 1.0, "room": np.nan},
                          {"symbol": "BBB", "foreign_buy_val": 5.0, "foreign_sell_val": 6.0, "foreign_buy_vol": 1.0,
                           "foreign_sell_vol": 1.0, "room": 3.0}])
    fut = pd.DataFrame([{"symbol": "VN30F1M", "ticker": "41I1GC000", "price": 1761.0, "acc_volume": 1.0, "open_interest": 2.0,
                         "foreign_buy_vol": 0.0, "foreign_sell_vol": 0.0}])
    assert store.save_extra(c, now, board, fut) == (2, 1)
    assert store.latest_extra(c, now, 60) == {"VN30F1M": 1761.0, "FOREIGN_BUY": 15.0, "FOREIGN_SELL": 10.0}
    assert store.latest_extra(c, now + pd.Timedelta(minutes=5), 60) == {}
    c.close()


def test_collector_saves_extra_and_notes_failures(tmp_path):
    import scripts.intraday_collector as C
    c = store.connect(tmp_path / "i.sqlite")
    now = datetime(2026, 12, 1, 10, 0, 0)
    px = lambda *a, **k: pd.DataFrame({"ticker": ["AAA"], "price": [10.0], "time": [now]})
    board = pd.DataFrame([{"symbol": "AAA", "foreign_buy_val": 1.0, "foreign_sell_val": 1.0, "foreign_buy_vol": 1.0,
                           "foreign_sell_vol": 1.0, "room": 1.0}])
    assert C.collect_once(c, now, px, lambda: None, fetch_board=lambda s: board, fetch_futures=lambda: None) == 1
    assert c.execute("SELECT COUNT(*) FROM foreign_ticks").fetchone()[0] == 1
    note = c.execute("SELECT note FROM collector_log ORDER BY ts DESC LIMIT 1").fetchone()[0]
    assert "khối ngoại 1 mã" in note and "LỖI phái sinh" in note
    assert C.collect_once(c, now + pd.Timedelta(seconds=15), px, lambda: None) == 1
    assert c.execute("SELECT COUNT(*) FROM foreign_ticks").fetchone()[0] == 1
    c.close()
