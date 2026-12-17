import numpy as np
import pandas as pd
from scipy import stats

from app.analysis import describe_returns, log_returns, market_trend, regime_stats, wide_close


def _prices(data: dict[str, list[float]], dates: list[str]) -> pd.DataFrame:
    rows = [(t, d, c) for t, cs in data.items() for d, c in zip(dates, cs)]
    return pd.DataFrame(rows, columns=["ticker", "date", "close"])


def test_describe_matches_numpy_scipy():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=300).strftime("%Y-%m-%d").tolist()
    px = 100 * np.exp(np.cumsum(rng.standard_t(5, 300) * 0.01))
    ret = log_returns(wide_close(_prices({"AAA": list(px)}, dates)))
    d = describe_returns(ret).loc["AAA"]
    r = np.diff(np.log(px))
    assert d["n"] == 299
    assert np.isclose(d["mean_daily"], r.mean())
    assert np.isclose(d["vol_ann"], r.std(ddof=1) * np.sqrt(252))
    assert np.isclose(d["skew"], stats.skew(r))
    assert np.isclose(d["kurt_excess"], stats.kurtosis(r))
    assert np.isclose(d["jb_p"], stats.jarque_bera(r).pvalue)


def test_regime_boundaries():
    dates = pd.to_datetime(["2017-12-29", "2018-01-02", "2018-12-28", "2019-01-02", "2019-06-03"])
    c = pd.Series([100.0, 110.0, 80.0, 90.0, 99.0], index=dates)
    r = regime_stats(c, {"2018": ("2018-01-01", "2018-12-31"), "2019": ("2019-01-01", "2019-12-31")})
    assert str(r.loc["2018", "start"]) == "2018-01-02" and str(r.loc["2018", "end"]) == "2018-12-28"
    assert r.loc["2018", "n_days"] == 2
    assert np.isclose(r.loc["2018", "return"], 80 / 100 - 1)
    assert np.isclose(r.loc["2018", "mdd"], 80 / 110 - 1)
    assert np.isclose(r.loc["2019", "return"], 99 / 80 - 1)
    assert r.loc["2019", "n_days"] == 2


def _trend_inputs():
    dates = ["2024-01-31", "2024-02-01", "2024-02-07", "2024-02-29", "2024-04-02"]
    prices = _prices({"A": [100, 110, 120, 130, 143], "B": [100, 100, 90, 80, 88], "C": [50, 50, 50, 50, 55]}, dates)
    index = pd.DataFrame({"index_code": "VN30", "date": dates, "close": [1000, 1010, 1020, 1040, 1066]})
    index = pd.concat([index, index.assign(index_code="VNINDEX", close=index["close"] / 2)])
    return prices, index


def test_market_trend_week_month_quarter():
    prices, index = _trend_inputs()
    sectors = pd.Series({"A": "X", "B": "X", "C": "Y"})
    w = market_trend(prices, index, "W", sectors)
    assert np.isclose(w["index_return"]["VN30"], 1066 / 1040 - 1)
    assert np.isclose(w["breadth"], 1.0)
    q = market_trend(prices, index, "Q", sectors)
    assert np.isclose(q["index_return"]["VN30"], 1066 / 1040 - 1)
    m = market_trend(prices.query("date < '2024-04-01'"), index.query("date < '2024-04-01'"), "M", sectors)
    assert np.isclose(m["index_return"]["VN30"], 1040 / 1000 - 1)
    assert np.isclose(m["index_return"]["VNINDEX"], 520 / 500 - 1)
    assert np.isclose(m["breadth"], 1 / 3)
    assert m["top_gain"].index[0] == "A" and m["top_loss"].index[0] == "B"
    assert np.isclose(m["sector_return"]["X"], (0.30 - 0.20) / 2) and np.isclose(m["sector_return"]["Y"], 0.0)
    assert m["period_start"].isoformat() == "2024-02-01"


def test_market_trend_week_uses_prior_week_close():
    prices, index = _trend_inputs()
    p = prices.query("date <= '2024-02-07'")
    w = market_trend(p, index.query("date <= '2024-02-07'"), "W")
    assert np.isclose(w["index_return"]["VN30"], 1020 / 1010 - 1)
    assert np.isclose(w["breadth"], 1 / 3)
