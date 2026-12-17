"""Chạy backtest walk-forward trên DB dự án và ghi kết quả (job dài — bọc `caffeinate -is`).

    PYTHONPATH=. python scripts/run_backtest.py baseline   # B0, B1, B2, B3, B5, B6, R   (R = B3 + 14 luật, Jev OFF)
    PYTHONPATH=. python scripts/run_backtest.py proposed   # B4, R_B4                (R_B4 = B4 + 14 luật, Jev OFF)
    PYTHONPATH=. python scripts/run_backtest.py baseline --workers 12   # huấn luyện trước song song, kết quả trùng tuần tự

Số tiến trình mặc định lấy từ biến môi trường DSS_WORKERS (không có = 1, chạy tuần tự).
"""
import argparse
import logging
import os
import time

from app.backtest.backtest import run_backtest

GROUPS = {
    "baseline": (("app.models.views", "LSTMViews", "B3"), ["B0", "B1", "B2", "B3", "B5", "B6", "R"]),
    "b6": (None, ["B6"]),
    "proposed": (("app.models.hypernet_lstm", "HypernetLSTMViews", "B4"), ["B4", "R_B4"]),
}


def load_models(group):
    """({tên: lớp mô hình}, chiến lược) của nhóm, import muộn."""
    import importlib
    spec, strategies = GROUPS[group]
    if spec is None:
        return {}, strategies
    mod, cls, name = spec
    return {name: getattr(importlib.import_module(mod), cls)}, strategies


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python scripts/run_backtest.py")
    ap.add_argument("group", nargs="?", default="baseline", choices=list(GROUPS))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("DSS_WORKERS", "1")),
                    help="số tiến trình huấn luyện trước song song (1 = tuần tự)")
    ap.add_argument("--prefix", default=None, help="tiền tố run_id (mặc định = tên nhóm); khác 'proposed' để không thành nguồn mặc định")
    ap.add_argument("--end", default=None, help="ngày cuối backtest YYYY-MM-DD (mặc định hết dữ liệu)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    models, strategies = load_models(a.group)
    t0 = time.time()
    r = run_backtest(models, strategies=strategies, run_id=f"{a.prefix or a.group}_{time.strftime('%Y%m%d_%H%M')}",
                     prefit_workers=a.workers, end=a.end)
    print(f"run_id={r.run_id} xong sau {(time.time() - t0) / 60:.1f} phút")
    for s, m in r.metrics.items():
        print(s, {k: m["performance"].get(k) for k in ("ann_return", "ann_vol", "sharpe", "mdd")})
