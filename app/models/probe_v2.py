"""Giao thức probe mức dự báo cho `views_v2`: biến thể, dữ liệu, tác vụ cho tiến trình con, chỉ số.

Hàm gửi sang tiến trình con nằm ở đây (module import được), không ở `__main__`. Mốc và nhãn chấm dùng lại `app/models/hparam.py`
(`make_anchors`, `realized`, `raw_forecast`): fit trên returns ≤ t (cửa sổ mở rộng từ đầu dữ liệu, như cấu hình chính), predict tại
t, chấm μ thô của mọi mã hợp lệ thuộc rổ tại t (không qua bộ lọc S_i).
"""
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.backtest.metrics import forecast_quality
from app.models import hparam as HP
from app.models import views_v2 as V
from app.models.views import _nw_var

V2_NN = {"epochs": 20, "patience": 3}
REG = {"weight_decay": 0.05, "dropout": 0.2, "n_seeds": 5}

VARIANTS = {
    "B3_default": "LSTMViews mặc định (NumPy, 1 đặc trưng, L 60, nhãn thô)",
    "a_rank_ret": "(a) LSTM torch, nhãn hạng chéo, 1 đặc trưng ret, L 60",
    "b_raw_feat": "(b) LSTM torch, nhãn thô, 5 đặc trưng, L 20",
    "ab_rank_feat": "(a)+(b) nhãn hạng, 5 đặc trưng, L 20",
    "bc_raw_feat_reg": "(b)+(c) nhãn thô, 5 đặc trưng, WD 0,05 + dropout 0,2 + 5 seed",
    "abc_rank_feat_reg": "(a)+(b)+(c) nhãn hạng, 5 đặc trưng, WD 0,05 + dropout 0,2 + 5 seed",
    "ridge_raw": "Ridge, nhãn thô, 5 đặc trưng tại t",
    "ridge_rank": "Ridge, nhãn hạng, 5 đặc trưng tại t",
    "mom20": "Tín hiệu momentum 20 phiên",
    "rev20": "Tín hiệu đảo chiều 20 phiên (= −mom20)",
    "rev5": "Tín hiệu đảo chiều ngắn hạn 5 phiên",
}
CHEAP = ("ridge_raw", "ridge_rank", "mom20", "rev20", "rev5")
COST = {"B3_default": 100, "a_rank_ret": 110, "b_raw_feat": 40, "ab_rank_feat": 40, "bc_raw_feat_reg": 200,
        "abc_rank_feat_reg": 200}


def make_model(name, volume):
    """Dựng mô hình của biến thể `name` (siêu tham số khác theo settings)."""
    from app.models.views import LSTMViews
    if name == "B3_default":
        return LSTMViews()
    if name == "a_rank_ret":
        return V.LSTMViewsV2(target="rank", features=("ret",), lookback=60, **V2_NN)
    if name == "b_raw_feat":
        return V.LSTMViewsV2(target="raw", volume=volume, **V2_NN)
    if name == "ab_rank_feat":
        return V.LSTMViewsV2(target="rank", volume=volume, **V2_NN)
    if name == "bc_raw_feat_reg":
        return V.LSTMViewsV2(target="raw", volume=volume, **V2_NN, **REG)
    if name == "abc_rank_feat_reg":
        return V.LSTMViewsV2(target="rank", volume=volume, **V2_NN, **REG)
    if name == "ridge_raw":
        return V.RidgeViews(target="raw", volume=volume)
    if name == "ridge_rank":
        return V.RidgeViews(target="rank", volume=volume)
    if name in V.SIGNALS:
        return V.SignalViews(name)
    raise ValueError(name)


def load_data(conn, settings, sel_start, sel_end, test_start, n_sel, n_test):
    """Lợi suất/khối lượng/chỉ số; mốc thưa (mọi biến thể) và mốc dày cách H (chỉ biến thể rẻ); rổ huấn luyện (giá ≠ NaN tại t,
    như run_backtest) và rổ chấm (thành viên tại t) — cùng cách với scripts/run_hparam_probe.py."""
    from app.db import repository as R
    uni_kind = settings["backtest"]["universe"]
    ret = R.load_returns("2100-01-01", conn=conn)
    px = R.load_panel("2100-01-01", conn=conn)
    if R.has_members(conn, uni_kind):
        keep = set(R.load_member_tickers(uni_kind, conn=conn))
        px = px[[c for c in px.columns if c in keep]]
    ret = ret[[c for c in px.columns if c in ret.columns]]
    H = settings["portfolio"]["rebalance_every_h"]
    sparse = HP.make_anchors(ret.index, H, n_sel, n_test, sel_start, sel_end, test_start).assign(set="sparse")
    d = pd.DatetimeIndex(ret.index)
    lo_s, end_s = int(d.searchsorted(pd.Timestamp(sel_start))), int(d.searchsorted(pd.Timestamp(sel_end), side="right")) - 1
    lo_t = int(d.searchsorted(pd.Timestamp(test_start)))
    n_ds, n_dt = (end_s - H - lo_s) // H, (len(d) - 1 - H - lo_t) // H
    dense = HP.make_anchors(ret.index, H, n_ds, n_dt, sel_start, sel_end, test_start).assign(set="dense")
    anchors = pd.concat([sparse, dense], ignore_index=True)
    universe, members = [], []
    for day in anchors["date"]:
        row = px.loc[day] if day in px.index else px.loc[:day].iloc[-1]
        universe.append([c for c in ret.columns if np.isfinite(row.get(c, np.nan))])
        members.append(R.load_members(day, conn=conn, universe=uni_kind))
    vol = R.load_panel("2100-01-01", "volume", conn=conn)
    return {"returns": ret, "volume": vol[[c for c in ret.columns if c in vol.columns]],
            "market": R.load_index("2100-01-01", conn=conn).astype(float), "anchors": anchors, "H": H,
            "universe": universe, "members": members}


_W = {}


def init_worker(data):
    """Khởi tạo tiến trình con với dữ liệu chung."""
    _W.update(data)


def run_job(job):
    """(biến thể, chỉ số mốc) -> record chấm (q, y, ω chỉ trên mã thuộc rổ tại t) + thông tin huấn luyện."""
    name, k = job
    a = _W["anchors"].iloc[k]
    day, pos = a["date"], int(a["pos"])
    uni, mem = _W["universe"][k], _W["members"][k]
    t0 = time.time()
    ret = _W["returns"][uni].iloc[:pos + 1]
    mkt = _W["market"].loc[:day]
    model = make_model(name, _W["volume"]).fit(ret, day, mkt)
    q, om = HP.raw_forecast(model, ret, day, mkt)
    m = np.isin(uni, list(mem))
    y = HP.realized(_W["returns"], pos, _W["H"], uni)
    hist = model.es_history_
    if isinstance(model, V.LSTMViewsV2):
        ep = np.mean([len(h) for h in hist])
    else:
        ep = len(hist) if name == "B3_default" else 0
    return {"variant": name, "set": a["set"], "split": a["split"], "date": day, "q": q[m], "y": y[m], "omega": om[m],
            "kept_frac": float(np.mean(np.asarray(model.skill_) > 0)), "epochs_run": float(ep),
            "best_epoch": float(model.best_epoch_), "secs": time.time() - t0}


def _t(x, nw_lags=0):
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return None
    v = _nw_var(x, nw_lags) if nw_lags else x.var(ddof=1)
    return float(x.mean() / np.sqrt(v / len(x)))


def date_stats(r):
    """Chỉ số một mốc: IC Spearman, chênh lệch tercile (TB y nhóm q cao nhất − thấp nhất), hit tuyệt đối/tương đối."""
    q, y = np.asarray(r["q"], float), np.asarray(r["y"], float)
    m = np.isfinite(q) & np.isfinite(y)
    q, y = q[m], y[m]
    out = {"n": int(m.sum()), "ic": None, "spread": None, "hit_abs": None, "hit_rel": None}
    if len(q) >= 3 and np.ptp(q) > 0 and np.ptp(y) > 0:
        out["ic"] = float(spearmanr(q, y)[0])
        o = np.argsort(q, kind="stable")
        k = len(q) // 3
        out["spread"] = float(y[o[-k:]].mean() - y[o[:k]].mean())
        out["hit_rel"] = float(np.mean(np.sign(q - q.mean()) == np.sign(y - y.mean())))
    if len(q):
        out["hit_abs"] = float(np.mean(np.sign(q) == np.sign(y)))
    return out


def split_metrics(recs):
    """Chỉ số một biến thể × một tập mốc: IC TB theo ngày (+ t thường và t Newey–West 1 trễ), IC gộp, hit, log loss hướng, tercile."""
    ds = [date_stats(r) for r in recs]
    ic = [d["ic"] for d in ds if d["ic"] is not None]
    sp = [d["spread"] for d in ds if d["spread"] is not None]
    q = np.concatenate([np.asarray(r["q"], float) for r in recs])
    y = np.concatenate([np.asarray(r["y"], float) for r in recs])
    m = np.isfinite(q) & np.isfinite(y)
    fq = forecast_quality([{k: r[k] for k in ("q", "y", "omega")} for r in recs])
    w = [d["n"] for d in ds]
    hr = [(d["hit_rel"], d["n"]) for d in ds if d["hit_rel"] is not None]
    return {"n_dates": len(ic), "n_obs": int(m.sum()),
            "ic_mean": float(np.mean(ic)) if ic else None, "ic_sd": float(np.std(ic, ddof=1)) if len(ic) > 1 else None,
            "ic_t": _t(ic), "ic_t_nw1": _t(ic, 1),
            "ic_pooled": float(spearmanr(q[m], y[m])[0]) if m.sum() > 2 else None,
            "hit_abs": float(np.average([d["hit_abs"] for d in ds if d["n"]], weights=[n for n in w if n])) if sum(w) else None,
            "hit_rel": float(np.average([v for v, _ in hr], weights=[n for _, n in hr])) if hr else None,
            "log_loss_dir": fq.get("log_loss_dir"), "log_loss_chance": fq.get("log_loss_dir_chance"),
            "spread_mean": float(np.mean(sp)) if sp else None, "spread_t": _t(sp),
            "kept_frac": float(np.mean([r["kept_frac"] for r in recs])),
            "epochs_run": float(np.mean([r["epochs_run"] for r in recs])),
            "best_epoch": float(np.mean([r["best_epoch"] for r in recs])),
            "secs_mean": float(np.mean([r["secs"] for r in recs]))}


def paired_ic(recs_a, recs_b):
    """Hiệu IC theo ngày (a − b) trên các ngày chung -> (TB, t, số ngày)."""
    ia = {r["date"]: date_stats(r)["ic"] for r in recs_a}
    ib = {r["date"]: date_stats(r)["ic"] for r in recs_b}
    d = [ia[k] - ib[k] for k in ia if k in ib and ia[k] is not None and ib[k] is not None]
    return (float(np.mean(d)) if d else None), _t(d), len(d)
