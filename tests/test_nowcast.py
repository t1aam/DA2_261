"""s_t chỉ dòng cần dùng trùng bit bản đầy đủ, predict không đổi, dự báo trong phiên (phiên tạm) đúng và không fit lại."""
import numpy as np
import pandas as pd
import pytest

from app.models import hypernet_lstm as hl
from app.models import nowcast as NC
from tests.test_nets import B4, make_market, make_returns


@pytest.fixture(scope="module")
def fitted():
    r = make_returns(3)
    mk = make_market(r)
    as_of = r.index[600]
    r, mk = r.loc[:as_of], mk.loc[:as_of]
    return hl.HypernetLSTMViews(**B4).fit(r, as_of, mk), r, mk


def test_market_state_rows_bit_identical():
    r = make_returns(1)
    mk = make_market(r)
    full = hl.market_state(r, mk).to_numpy()
    for rows in ([len(r) - 1], [59, 300, len(r) - 1]):
        part = hl.market_state(r, mk, rows=rows).to_numpy()
        assert np.array_equal(part[rows], full[rows], equal_nan=True)
        others = np.setdiff1d(np.arange(len(r)), rows)
        assert np.isnan(part[others, 4]).all() and np.array_equal(part[:, :4], full[:, :4], equal_nan=True)


def test_predict_unchanged_by_fast_state(fitted, monkeypatch):
    m, r, mk = fitted
    new = m.predict(r, r.index[-1], mk)
    orig = hl.market_state
    monkeypatch.setattr(hl, "market_state", lambda ret, mkt, rows=None: orig(ret, mkt))
    old = m.predict(r, r.index[-1], mk)
    assert np.array_equal(new.q, old.q) and np.array_equal(new.kept, old.kept) and np.array_equal(new.omega, old.omega)


def test_extend_appends_live_row():
    r = make_returns(2).iloc[:200]
    mk = make_market(r)
    close = pd.Series(100.0, index=r.columns)
    live = {r.columns[0]: 110.0, r.columns[1]: 90.0}
    day = r.index[-1] + pd.offsets.BDay(1)
    r2, m2, cov = NC.extend(r, mk, live, close, 1234.5, day)
    assert r2.index[-1] == day and len(r2) == len(r) + 1
    assert r2.iloc[-1][r.columns[0]] == pytest.approx(np.log(1.1)) and r2.iloc[-1][r.columns[1]] == pytest.approx(np.log(0.9))
    assert (r2.iloc[-1][r.columns[2:]] == 0).all() and cov == pytest.approx(2 / len(r.columns))
    assert m2["VN30"].iloc[-1] == 1234.5 and r2.iloc[:-1].equals(r.set_axis(pd.DatetimeIndex(r.index)))
    with pytest.raises(ValueError):
        NC.extend(r, mk, live, close, None, r.index[-1])


def test_nowcast_no_refit_and_reacts_to_prices(fitted, monkeypatch):
    m, r, mk = fitted
    close = pd.Series(100.0, index=r.columns)
    day = r.index[-1] + pd.offsets.BDay(1)
    monkeypatch.setattr(type(m), "fit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("không được fit lại")))
    flat = NC.nowcast(m, r, mk, close.to_dict(), close, None, day)
    up = NC.nowcast(m, r, mk, (close * 1.05).to_dict(), close, float(mk["VN30"].iloc[-1]) * 1.05, day, base=flat.base)
    assert flat.ms >= 0 and flat.coverage == 1.0 and str(flat.views.as_of) == str(day.date())
    assert not np.allclose(flat.views.q, up.views.q)
    tbl = NC.compare_table(up)
    assert list(tbl.columns) == ["close", "live", "change"] and np.allclose(tbl["change"], tbl["live"] - tbl["close"], equal_nan=True)
    held = list(tbl.index[:2])
    assert list(NC.compare_table(up, held).index) == held
