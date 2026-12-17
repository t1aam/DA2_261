"""Tinh chỉnh siêu tham số sơ bộ (`app/models/hparam.py`): lưới, mốc tách ≤ 2021 / ≥ 2022 có purge, chọn chỉ trên trong mẫu,
tái lập theo seed, không rò rỉ dữ liệu sau mốc."""
import numpy as np
import pandas as pd
import pytest

from app.dss.types import ViewSet
from app.models import hparam as HP
from app.models.views import LSTMViews

H = 20


def synth(seed=0, n_tickers=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2017-01-02", "2023-06-30")
    return pd.DataFrame(rng.normal(0, 0.01, (len(idx), n_tickers)), index=idx, columns=[f"T{j}" for j in range(n_tickers)])


def tiny(cfg):
    return LSTMViews(hidden=cfg["hidden"], lr=cfg["lr"], lookback=cfg["lookback"], epochs=2, horizon=H, seed=42)


def test_grid_enumeration():
    b3, b4 = HP.grid(HP.B3_GRID), HP.grid(HP.B4_GRID)
    assert len(b3) == 18 and len(b4) == 8
    assert len({HP.config_id(c) for c in b3}) == 18 and len({HP.config_id(c) for c in b4}) == 8
    assert {"hidden": 16, "lr": 0.01, "lookback": 60} in b3
    assert {"hidden": 16, "emb_dim": 4, "lr": 0.003} in b4
    assert HP.grid({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


def test_anchors_split_and_purge():
    dates = synth().index
    a = HP.make_anchors(dates, H, 8, 6, "2019-01-01", "2021-12-31", "2022-01-01")
    sel, test = a[a.split == "sel"], a[a.split == "test"]
    assert len(sel) == 8 and len(test) == 6
    end_pos = int(dates.searchsorted(pd.Timestamp("2021-12-31"), side="right")) - 1
    assert (sel.date >= "2019-01-01").all() and (sel.pos + H <= end_pos).all()
    assert (test.date >= "2022-01-01").all() and (test.pos + H <= len(dates) - 1).all()
    assert (np.diff(sel.pos) >= H).all() and (np.diff(test.pos) >= H).all()
    assert (dates[a.pos] == a.date).all()
    with pytest.raises(ValueError):
        HP.make_anchors(dates, H, 200, 6, "2019-01-01", "2021-12-31", "2022-01-01")
    with pytest.raises(ValueError):
        HP.make_anchors(dates, H, 2, 2, "2019-01-01", "2021-12-31", "2021-06-01")


def test_select_uses_only_in_sample():
    sc = pd.DataFrame({"config_id": ["a", "b", "c"] * 2, "split": ["sel"] * 3 + ["test"] * 3,
                       "ic_spearman": [0.05, 0.10, np.nan, 0.9, -0.5, 0.99]})
    assert HP.select(sc) == "b"
    sc2 = sc.copy()
    sc2.loc[sc2.split == "test", "ic_spearman"] = [-1.0, -1.0, 5.0]
    assert HP.select(sc2) == "b"
    tie = pd.DataFrame({"config_id": ["x", "y"], "split": ["sel", "sel"], "mae": [0.1, 0.1]})
    assert HP.select(tie, "mae", higher=False) == "x"
    with pytest.raises(ValueError):
        HP.select(sc[sc.split == "test"])


def test_record_reproducible_no_lookahead_and_skill_restored():
    R = synth(1)
    a = HP.make_anchors(R.index, H, 2, 1, "2019-01-01", "2021-12-31", "2022-01-01").iloc[0]
    cfg = {"hidden": 4, "lr": 0.01, "lookback": 10}
    uni = list(R.columns)
    r1 = HP.anchor_record(tiny, cfg, R, None, (a.date, int(a.pos)), H, uni, uni[:4])
    r2 = HP.anchor_record(tiny, cfg, R, None, (a.date, int(a.pos)), H, uni, uni[:4])
    np.testing.assert_array_equal(r1["q"], r2["q"])
    assert len(r1["q"]) == 4 and np.isfinite(r1["q"]).all()
    np.testing.assert_allclose(r1["y"], R[uni[:4]].iloc[int(a.pos) + 1:int(a.pos) + H + 1].sum().to_numpy())
    R2 = R.copy()
    R2.iloc[int(a.pos) + 1:] = R2.iloc[int(a.pos) + 1:] * 5 + 0.03
    r3 = HP.anchor_record(tiny, cfg, R2, None, (a.date, int(a.pos)), H, uni, uni[:4])
    np.testing.assert_array_equal(r1["q"], r3["q"])
    m = tiny(cfg).fit(R.iloc[:int(a.pos) + 1], a.date)
    before = m.skill_.copy()
    HP.raw_forecast(m, R.iloc[:int(a.pos) + 1], a.date)
    np.testing.assert_array_equal(m.skill_, before)
    p = int(a.pos)
    rw = HP.anchor_record(tiny, cfg, R, None, (a.date, p), H, uni, uni, window=400)
    rs = HP.anchor_record(tiny, cfg, R.iloc[p + 1 - 400:], None, (a.date, 399), H, uni, uni)
    np.testing.assert_array_equal(rw["q"], rs["q"])
    np.testing.assert_array_equal(rw["y"], rs["y"])
    s = HP.score([r1, r2])
    assert s["n_obs"] == 8 and s["log_loss_chance"] == pytest.approx(np.log(2))


def test_record_scores_with_model_label_excess_shift():
    """Mô hình target=excess, shift=1 → nhãn chấm = Σ r_{t+2..t+H+1} trừ TB lát cắt của các mã được chấm."""
    R = synth(2)
    a = HP.make_anchors(R.index, H, 2, 1, "2019-01-01", "2021-12-31", "2022-01-01").iloc[0]
    p, uni = int(a.pos), list(R.columns)

    class Stub:
        target, shift, es_history_, best_epoch_ = "excess", 1, [0.0], 0

        def __init__(self, cfg):
            self.skill_ = np.ones(len(uni))

        def fit(self, returns, as_of, market=None):
            return self

        def predict(self, returns, as_of, market=None):
            n = returns.shape[1]
            return ViewSet("B3", as_of.date(), list(returns.columns), np.linspace(-1, 1, n), np.ones(n), self.skill_, self.skill_ > 0)

    r = HP.anchor_record(Stub, {}, R, None, (a.date, p), H, uni, uni[:4])
    y = R[uni[:4]].iloc[p + 2:p + H + 2].sum().to_numpy()
    np.testing.assert_allclose(r["y"], y - y.mean())
