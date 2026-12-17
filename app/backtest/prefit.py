"""Huấn luyện trước song song các mô hình view của backtest walk-forward.

`run_backtest` huấn luyện lại B3/B4 mỗi `retrain_every` mốc, tuần tự trên một lõi (~19 lần fit B3 × 2–4 phút). Các lần fit độc lập
(mỗi lần chỉ dùng dữ liệu ≤ ngày mốc, seed cố định) nên chạy song song được. Tập mã của lần fit phụ thuộc danh mục đang giữ
(`universe` = mã có giá hôm đó hoặc đang giữ), chưa biết trước, nên ở đây đoán tập = mã có giá hôm đó; `run_backtest` chỉ dùng mô hình
huấn luyện trước khi khoá (mô hình, ngày, tập cột) khớp CHÍNH XÁC, nếu không thì fit tại chỗ ⇒ kết quả giống hệt bản tuần tự.

Tiến trình con không mở DuckDB (tiến trình chính đang giữ khoá ghi): tiến trình chính đọc lợi suất/chỉ số rồi chuyển sang.
Số luồng BLAS không đổi bit kết quả fit B3 (kiểm: tham số trùng tuyệt đối 1 luồng vs 24 luồng); B4 tự cố định 4 luồng torch.
"""
from __future__ import annotations

import contextlib
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from app.db import repository

TORCH_MAX_WORKERS = 6
BLAS_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def plan(dates, raw, cols, i0, H, retrain_every, since=None, train_universe="members_or_held"):
    """[(chỉ số ngày i, tập cột dự đoán)] cho các mốc có huấn luyện lại (k % retrain_every == 0). Tập 1 = mã có giá ngày đó. Nếu có mã
    không có giá ngày đó nhưng từng có giá trong [i0, i) (có thể đang bị kẹt trong danh mục, ví dụ ROS huỷ niêm yết 2022), thêm tập 2
    = tập 1 ∪ các mã đó (đúng thứ tự cột) — run_backtest dùng tập khớp chính xác với `universe` thật.
    `since` (M2): {mã: ngày đầu thuộc rổ}; tập 1 và tập 2 chỉ gồm mã có since ≤ ngày mốc (None = không lọc), khớp tập cột run_backtest.
    `train_universe` = 'members': tập huấn luyện không phụ thuộc danh mục → chỉ tập 1, không có tập 2."""
    out = []
    for k, i in enumerate(range(i0, len(dates), H)):
        if k % retrain_every == 0:
            priced = ~np.isnan(raw[i])
            mem = np.array([since is None or (cc in since and since[cc] <= dates[i]) for cc in cols])
            out.append((i, [cc for j, cc in enumerate(cols) if priced[j] and mem[j]]))
            stuck = ~priced & (~np.isnan(raw[i0:i])).any(axis=0) & mem if i > i0 else np.zeros_like(priced)
            if stuck.any() and train_universe != "members":
                out.append((i, [cc for j, cc in enumerate(cols) if (priced[j] and mem[j]) or stuck[j]]))
    return out


def key(model_name, day, columns):
    """Khoá tra mô hình huấn luyện trước: (tên mô hình, ngày, tuple cột lợi suất đúng thứ tự)."""
    return model_name, pd.Timestamp(day), tuple(columns)


@contextlib.contextmanager
def _no_main():
    """Tạm thay `sys.modules['__main__']` bằng module rỗng (không __file__/__spec__) khi tạo tiến trình con: spawn khi đó không chạy lại
    script chính trong con. Cần vì (1) Streamlit AppTest đặt __main__ là script trang (con chạy lại trang và lỗi); (2) script chính có
    thể import torch dù mô hình không cần. Hàm/lớp gửi sang con phải nằm trong module import được (không định nghĩa ở __main__)."""
    main = sys.modules.get("__main__")
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        if main is not None:
            sys.modules["__main__"] = main


def _fit_one(task):
    """Tiến trình con: fit một mô hình, trả (khoá, mô hình đã fit, giây). Giới hạn BLAS 1 luồng để không tranh lõi."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from threadpoolctl import threadpool_limits

    name, factory, day, ret_u, mkt = task
    t = time.perf_counter()
    with threadpool_limits(1):
        m = factory()
        m.fit(ret_u, day, mkt)
    return key(name, day, ret_u.columns), m, time.perf_counter() - t


def prefit(conn, models, dates, raw, cols, i0, H, retrain_every, workers, log=print, since=None, train_universe="members_or_held"):
    """{khoá: mô hình đã fit} cho mọi (mô hình × mốc huấn luyện lại), chạy `workers` tiến trình. Dữ liệu đọc ở tiến trình chính
    bằng đúng các hàm repository mà run_backtest dùng (load_returns(day), load_model_market(day))."""
    tasks = []
    for i, c in plan(dates, raw, cols, i0, H, retrain_every, since, train_universe):
        day = dates[i]
        returns = repository.load_returns(day, conn=conn)
        mkt = repository.load_model_market(day, conn=conn).astype(float)
        ret_u = returns[[x for x in c if x in returns.columns]]
        tasks += [(name, f, day, ret_u, mkt) for name, f in models.items()]
    if not tasks:
        return {}
    if any("torch" in vars(sys.modules.get(f.__module__, sys)) for f in models.values()):
        workers = min(workers, TORCH_MAX_WORKERS)
    t0, out = time.perf_counter(), {}
    saved = {v: os.environ.get(v) for v in BLAS_VARS}
    os.environ.update(dict.fromkeys(BLAS_VARS, "1"))
    try:
        with _no_main(), ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for k, m, sec in ex.map(_fit_one, tasks):
                out[k] = m
                log(f"prefit {k[0]} {k[1].date()} ({len(k[2])} mã): {sec:.0f}s")
    finally:
        for v, x in saved.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x
    log(f"prefit xong {len(out)} mô hình, {workers} tiến trình, {time.perf_counter() - t0:.0f}s")
    return out
