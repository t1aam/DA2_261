"""Kiểm định ý nghĩa của tín hiệu dự báo: IC Spearman theo mặt cắt tại từng mốc có trung bình khác 0 không, và đặc trưng
phái sinh (B4F) có làm IC của B4 tăng có ý nghĩa không.

IC_t = tương quan hạng Spearman giữa dự báo q_{i,t} và lợi suất log thực hiện y_{i,t} = ln(P_{i,t+H} / P_{i,t}) trên các mã có view
được giữ tại mốc t (đúng định nghĩa `metrics.forecast_quality` đang báo cáo, cần ≥ 3 mã). Chỉ tính được trên view được giữ: model.views
lưu q = 0 cho mã không được giữ, dự báo thô không được lưu (muốn IC trên mọi mã phải huấn luyện lại). Kiểm định H0: E[IC] = 0 bằng thống
kê t với sai số chuẩn Newey–West trọng số Bartlett (`lags` độ trễ) trên chuỗi IC theo mốc; cặp B4F − B4 dùng chuỗi hiệu trên các mốc
chung. Đọc view đã lưu (model.views) và giá (load_panel); không huấn luyện lại.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from app.backtest import experiments as E
from app.db import repository

LAGS = 3


def realized(px, day, H, shift=0):
    """y_{i,t} = ln(P_{t+shift+H} / P_{t+shift}) theo lịch phiên của `px` (ma trận rộng giá điều chỉnh) = Σ r_{t+1+shift..t+H+shift},
    cùng cửa sổ với nhãn huấn luyện (views.label_shift); không đủ phiên sau → None."""
    i = px.index.get_loc(pd.Timestamp(day)) + shift
    if i + H >= len(px):
        return None
    return np.log(px.iloc[i + H] / px.iloc[i])


def ic_series(views, px, H, shift=0, raw=False, excess=False):
    """Chuỗi IC theo mốc (index ngày mốc); mốc có < 3 mã hoặc q/y không biến thiên bị bỏ.

    Mặc định chỉ trên mã có view được giữ (q). raw=True: chấm μ thô `q_raw` trên MỌI mã có dự báo (cột q_raw, bỏ view cũ không có).
    excess=True: y trừ trung bình lát cắt của các mã đang chấm (Spearman bất biến với phép trừ này nhưng giữ tường minh)."""
    out = {}
    for day, v in sorted(views.items()):
        y = realized(px, day, H, shift)
        if y is None:
            continue
        df = pd.DataFrame({"q": v["q_raw" if raw else "q"].astype(float), "y": y.reindex(v.index).astype(float),
                           "kept": v["kept"].fillna(False).astype(bool)}).dropna(subset=["q", "y"])
        if not raw:
            df = df[df["kept"]]
        if excess:
            df["y"] = df["y"] - df["y"].mean()
        if len(df) >= 3 and np.ptp(df["q"]) > 0 and np.ptp(df["y"]) > 0:
            out[day] = float(spearmanr(df["q"], df["y"])[0])
    return pd.Series(out, dtype=float)


def nw_tstat(x, lags=LAGS):
    """(trung bình, sai số chuẩn Newey–West Bartlett, t, p hai phía theo phân phối t với n − 1 bậc tự do, n) của chuỗi x."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": float(x.mean()) if n else np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": n}
    e = x - x.mean()
    lr = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        lr += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    se = float(np.sqrt(max(lr, 0.0) / n))
    tt = float(x.mean() / se) if se > 0 else np.nan
    return {"mean": float(x.mean()), "se": se, "t": tt, "p": float(2 * student_t.sf(abs(tt), n - 1)) if np.isfinite(tt) else np.nan,
            "n": n}


def run(conn, sources, end, H=20, lags=LAGS, shift=0, raw=False, excess=False):
    """sources: {tên: (run_id, khoá mô hình)}; có "B4" và "B4F" thì thêm kiểm định cặp B4F − B4. `end` = ngày cuối của backtest nguồn
    (mốc thiếu H phiên sau `end` bị bỏ, như forecast_quality). `shift`, `raw`, `excess`: xem `ic_series` (mặc định: chỉ view được giữ, nhãn thô, không dịch). Trả {"single": {tên: kết quả}, "paired": kết quả hoặc None,
    "series": {tên: Series}}."""
    views = {k: E.load_views(conn, rid, m) for k, (rid, m) in sources.items()}
    px = repository.load_panel(end, conn=conn)
    series = {k: ic_series(v, px, H, shift, raw, excess) for k, v in views.items()}
    single = {k: nw_tstat(s.to_numpy(), lags) for k, s in series.items()}
    paired = None
    if "B4" in series and "B4F" in series:
        a, b = series["B4F"], series["B4"]
        common = a.index.intersection(b.index)
        paired = nw_tstat((a[common] - b[common]).to_numpy(), lags)
    return {"single": single, "paired": paired, "series": series}
