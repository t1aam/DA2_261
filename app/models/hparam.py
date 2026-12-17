"""Tinh chỉnh siêu tham số sơ bộ: lưới, mốc chấm thưa tách trong mẫu / ngoài mẫu, chấm dự báo, chọn cấu hình.

Giao thức lồng (không chọn trên tập kiểm tra):
- Mốc chọn (`sel`): vị trí p trong [sel_start, sel_end] với p + H ≤ vị trí ngày cuối ≤ sel_end, nên nhãn thực hiện của mốc chọn
  kết thúc trước mốc kiểm tra đầu tiên (purge). Mốc kiểm tra (`test`): p ≥ vị trí ngày đầu ≥ test_start, p + H ≤ ngày cuối dữ liệu.
  Hai mốc liên tiếp cách nhau ≥ H phiên (nhãn không chồng lấn).
- Tại mỗi mốc t: `fit(returns ≤ t)` (embargo/purge/3 khúc của views.py giữ nguyên) rồi `predict(t)`; nhãn chấm = nhãn của mô hình:
  tổng lợi suất log H phiên t+1+shift..t+H+shift, trừ TB lát cắt nếu target = excess (chỉ dùng để chấm, không vào huấn luyện).
- Chấm trên dự báo THÔ μ của mọi mã hợp lệ thuộc rổ tại t (không qua bộ lọc S_i, vì bộ lọc làm tập mã chấm khác nhau giữa cấu
  hình) bằng `metrics.forecast_quality`: IC Spearman, hit, MAE, log loss hướng Φ(q/√ω) so với ln 2.
- `select` chỉ đọc các dòng `split == "sel"`.
"""
import itertools

import numpy as np
import pandas as pd

from app.backtest.metrics import forecast_quality

B3_GRID = {"hidden": [8, 16, 32], "lr": [0.003, 0.01], "lookback": [40, 60, 120]}
B4_GRID = {"hidden": [8, 16], "emb_dim": [2, 4], "lr": [0.001, 0.003]}
B4_FULL_GRID = {"hidden": [8, 16], "hyper_hidden": [8, 16], "emb_dim": [2, 4], "lr": [0.003],
                "weight_decay": [0.0, 0.05], "dropout": [0.0, 0.2]}
B4_FULL_DEFAULT = {"hidden": 16, "hyper_hidden": 16, "emb_dim": 4, "lr": 0.003, "weight_decay": 0.0, "dropout": 0.0}
SCORE_KEYS = ("ic_spearman", "hit_rate", "mae", "log_loss_dir", "n_obs")


def grid(spec):
    """Tích Descartes của lưới {tham số: [giá trị]} -> list dict, theo thứ tự khai báo."""
    keys = list(spec)
    return [dict(zip(keys, v, strict=True)) for v in itertools.product(*(spec[k] for k in keys))]


def config_id(cfg):
    """Mã cấu hình ổn định, vd 'hidden=16, lr=0.01, lookback=60'."""
    return ", ".join(f"{k}={v}" for k, v in cfg.items())


def _spaced(lo, hi, n, H):
    """n vị trí nguyên rải đều trong [lo, hi], cách nhau ≥ H; không đủ chỗ -> ValueError."""
    if hi < lo or (n > 1 and (hi - lo) < (n - 1) * H):
        raise ValueError(f"không đủ chỗ cho {n} mốc cách nhau ≥ {H} phiên trong [{lo}, {hi}]")
    if n == 1:
        return [hi]
    pos = np.round(np.linspace(lo, hi, n)).astype(int)
    if np.diff(pos).min() < H:
        raise ValueError("mốc cách nhau < H sau khi làm tròn")
    return [int(p) for p in pos]


def make_anchors(dates, H, n_sel, n_test, sel_start, sel_end, test_start):
    """-> DataFrame(date, pos, split ∈ {sel, test}). Nhãn của mốc `sel` kết thúc ≤ sel_end (purge); mốc `test` ≥ test_start,
    nhãn kết thúc ≤ ngày cuối của `dates`."""
    dates = pd.DatetimeIndex(dates)
    last = len(dates) - 1
    lo_s = int(dates.searchsorted(pd.Timestamp(sel_start)))
    end_s = int(dates.searchsorted(pd.Timestamp(sel_end), side="right")) - 1
    lo_t = int(dates.searchsorted(pd.Timestamp(test_start)))
    if lo_t <= end_s:
        raise ValueError("test_start phải sau sel_end")
    sel = _spaced(lo_s, end_s - H, n_sel, H)
    test = _spaced(lo_t, last - H, n_test, H)
    rows = [(dates[p], p, "sel") for p in sel] + [(dates[p], p, "test") for p in test]
    return pd.DataFrame(rows, columns=["date", "pos", "split"])


def raw_forecast(model, returns, as_of, market=None):
    """(μ thô, ω) theo cột `returns` từ `model.predict` với bộ lọc S_i tắt tạm thời (μ của mã hợp lệ, không bị đặt 0)."""
    skill = model.skill_
    model.skill_ = np.ones_like(skill)
    try:
        v = model.predict(returns, as_of, market)
    finally:
        model.skill_ = skill
    q = np.where(v.kept, v.q, np.nan)
    return q, np.where(v.kept, v.omega, np.nan)


def realized(returns_full, pos, H, tickers, shift=0):
    """Tổng lợi suất log H phiên pos+1+shift..pos+H+shift của `tickers` (NaN nếu thiếu ngày nào)."""
    win = returns_full[tickers].iloc[pos + 1 + shift:pos + H + 1 + shift].to_numpy(float)
    return win.sum(0) if len(win) == H else np.full(len(tickers), np.nan)


def anchor_record(make_model, cfg, returns_full, market_full, anchor, H, universe, score_on, window=None):
    """Fit + predict một cấu hình tại một mốc; -> record cho `forecast_quality` (chỉ mã trong `score_on`).
    window: chỉ dùng `window` phiên cuối ≤ t để huấn luyện (None = cửa sổ mở rộng như cấu hình chính)."""
    day, pos = anchor
    lo = 0 if window is None else max(0, pos + 1 - int(window))
    ret = returns_full[universe].iloc[lo:pos + 1]
    mkt = None if market_full is None else market_full.loc[:day]
    model = make_model(cfg).fit(ret, day, mkt)
    q, om = raw_forecast(model, ret, day, mkt)
    m = np.isin(universe, list(score_on))
    y = realized(returns_full, pos, H, universe, getattr(model, "shift", 0))
    if getattr(model, "target", "raw") == "excess":
        y = y - np.nanmean(y[m])
    return {"q": q[m], "y": y[m], "omega": om[m], "kept_frac": float(np.mean(np.asarray(model.skill_) > 0)),
            "epochs_run": len(model.es_history_), "best_epoch": int(model.best_epoch_)}


def anchor_ic(record):
    """IC Spearman mặt cắt của một mốc (None nếu không xác định)."""
    return forecast_quality([{k: record[k] for k in ("q", "y")}])["ic_spearman"]


def score(records):
    """Chỉ số chấm từ list record (một cấu hình × một split); kèm độ lệch chuẩn và thống kê t của IC theo mốc."""
    fq = forecast_quality([{k: r[k] for k in ("q", "y", "omega")} for r in records])
    out = {k: fq.get(k) for k in SCORE_KEYS}
    out["log_loss_chance"] = fq.get("log_loss_dir_chance")
    ic = np.array([x for x in map(anchor_ic, records) if x is not None], dtype=float)
    out["ic_std"] = float(ic.std(ddof=1)) if len(ic) > 1 else None
    out["ic_t"] = float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))) if len(ic) > 1 and ic.std(ddof=1) > 0 else None
    out["kept_frac"] = float(np.mean([r["kept_frac"] for r in records])) if records else None
    out["epochs_run"] = float(np.mean([r["epochs_run"] for r in records])) if records else None
    return out


def select(scores, metric="ic_spearman", higher=True):
    """Cấu hình chọn = tốt nhất theo `metric` CHỈ trên dòng split == 'sel' (hoà -> cấu hình xuất hiện trước).
    `scores`: DataFrame có cột config_id, split, metric."""
    s = scores[scores["split"] == "sel"].reset_index(drop=True)
    if s.empty:
        raise ValueError("không có điểm trong mẫu để chọn")
    v = s[metric].astype(float).fillna(-np.inf if higher else np.inf)
    return s.loc[int(v.idxmax() if higher else v.idxmin()), "config_id"]
