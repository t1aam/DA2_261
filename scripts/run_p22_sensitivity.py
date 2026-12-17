"""Lưới độ nhạy (replay view đã lưu), ghi reports/p22/ để không ghi đè experiments_report.md.

DSS_UNIVERSE=historical PYTHONPATH=. python scripts/run_p22_sensitivity.py p22b_20261210_0055 p22p_20261210_0126 2026-11-23
"""
import sys
import time

from app.backtest import experiments as E
from app.backtest import experiments_report as R
from app.config import ROOT

b3, b4, END = sys.argv[1:4]
OUT = sys.argv[4] if len(sys.argv) > 4 else "p22"
_rb = E.run_backtest
E.run_backtest = lambda *a, **k: _rb(*a, **{"end": END, **k})
t0 = time.time()
res = E.run_experiments(parts=("periods", "sensitivity"), sources={"B3": b3, "B4": b4})
md = R.build(res, out=ROOT / "reports" / OUT)
print(md, f"run_id={res['run_id']} xong sau {(time.time() - t0) / 60:.1f} phút")
