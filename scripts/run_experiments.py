"""Thực nghiệm (replay view đã lưu, không huấn luyện lại, không gọi Jev) — bọc `caffeinate -is`, log `runs/experiments.log`.

    PYTHONPATH=. python scripts/run_experiments.py --probe           # đo thời gian ô gốc (replay + đối chiếu NAV), không ghi gì
    PYTHONPATH=. python scripts/run_experiments.py --parts periods,ablation,sensitivity
    DSS_UNIVERSE=historical PYTHONPATH=. python scripts/run_experiments.py --band [--db <bản sao>]   # không ghi DB
"""
import argparse
import time

from app.backtest import experiments as E
from app.backtest import experiments_report as R

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", default="periods,ablation,sensitivity,minvar", help="periods | ablation | sensitivity | minvar (cách nhau dấu phẩy)")
    ap.add_argument("--band", action="store_true", help="dải không giao dịch (A68): replay band ∈ BANDS → reports/band_report.md + sheet `band`")
    ap.add_argument("--probe", action="store_true", help="chỉ chạy ô gốc để đo thời gian, không ghi DB/báo cáo")
    ap.add_argument("--db", help="đường dẫn DuckDB (mặc định DB dự án)")
    ap.add_argument("--baseline-run", help="run_id baseline_* nguồn view B3 (mặc định: mới nhất có B3)")
    ap.add_argument("--proposed-run", help="run_id proposed_* nguồn view B4 (mặc định: mới nhất có B4)")
    a = ap.parse_args()
    src = {"B3": a.baseline_run, "B4": a.proposed_run}
    t0 = time.time()
    if a.band:
        res = E.run_band_experiment(a.db, sources=src)
        print(R.build_band(res))
        print({s: b for s, b in res["chosen"].items()}, f"xong sau {(time.time() - t0) / 60:.1f} phút")
    elif a.probe:
        res = E.run_experiments(a.db, parts=("periods",), sources=src, persist=False)
        n = len(E.grid_cells()) + len(E.ablation_cells()) - 1
        print(f"ô gốc {res['timing']['base']:.0f}s; ước lượng {n} ô còn lại ≈ {n * res['timing']['base'] / 60:.0f} phút")
    else:
        res = E.run_experiments(a.db, parts=tuple(a.parts.split(",")), sources=src)
        print(R.build(res, a.db))
        print(f"run_id={res['run_id']} xong sau {(time.time() - t0) / 60:.1f} phút")
