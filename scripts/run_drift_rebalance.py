"""Tái cân bằng theo ngưỡng lệch → reports/drift_rebalance_report.md.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_drift_rebalance.py [--workers 16] [--db PATH]

Chạy backtest đầy đủ trên BẢN SAO DB tạm cho lưới δ ∈ {0; 3; 5; 7,5; 10; 15}%, baseline (B0–B3, B5, R) và proposed (B4, R_B4), cùng ngày kết thúc
với run gốc mới nhất. Chọn δ theo Sharpe trong mẫu ≤ 2021-12-31 (hoà → δ lớn hơn); báo ngoài mẫu ≥ 2022-01-01. JOB DÀI: chạy khi được phép.
"""
import argparse
import copy
import importlib
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest.backtest import run_backtest
from app.config import ROOT, load_settings
from app.db import engine

GRID = [0.0, 0.03, 0.05, 0.075, 0.10, 0.15]
SPLIT = pd.Timestamp("2021-12-31")
GROUPS = {"baseline": ("app.models.views", "LSTMViews", "B3", ["B0", "B1", "B2", "B3", "B5", "R"]),
          "proposed": ("app.models.hypernet_lstm", "HypernetLSTMViews", "B4", ["B4", "R_B4"])}


def perf(nav, turnover, cost):
    """(Sharpe, MDD, lợi suất năm, tổng turnover, tổng phí) trên đoạn NAV; r_f = 0."""
    r = nav.pct_change().dropna()
    sd = r.std(ddof=1)
    return {"sharpe": float(r.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
            "mdd": float((1 - nav / nav.cummax()).max()),
            "ann": float((nav.iloc[-1] / nav.iloc[0]) ** (252 / max(len(r), 1)) - 1),
            "turnover": float(turnover.sum()), "cost": float(cost.sum())}


def main():
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", help="DuckDB nguồn (mặc định DB dự án; chỉ đọc qua bản sao)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="drift_"))
    db = tmp / "drift.duckdb"
    shutil.copy2(Path(a.db or engine.db_path()), db)
    conn = engine.get_conn(db)
    rows = []
    try:
        src = E.resolve_sources(conn)
        for group, (mod, cls, m, strategies) in GROUPS.items():
            end = conn.execute("SELECT max(date) FROM dss.backtest_results WHERE run_id = ?", [src[m]]).fetchone()[0]
            model = getattr(importlib.import_module(mod), cls)
            for d in GRID:
                s = copy.deepcopy(load_settings())
                s["portfolio"]["drift_rebalance"] = d
                r = run_backtest({m: model}, strategies=strategies, settings=s, run_id=f"drift_{group}_{d}", conn=conn,
                                 end=str(end), prefit_workers=a.workers)
                for st in strategies:
                    n = r.metrics[st]["operations"].get("n_drift_rebalances", 0)
                    for part, sel in (("in", r.nav.index <= SPLIT), ("out", r.nav.index > SPLIT)):
                        rows.append({"group": group, "strategy": st, "delta": d, "part": part, "n_drift": n,
                                     **perf(r.nav[st][sel], r.turnover[st][sel], r.cost[st][sel])})
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
    df = pd.DataFrame(rows)
    out = ROOT / "reports"
    df.to_csv(out / "tables" / "drift_rebalance.csv", index=False, encoding="utf-8")
    (out / "drift_rebalance_report.md").write_text(markdown(df, src, time.perf_counter() - t0), encoding="utf-8")


def choose(df, st):
    """δ có Sharpe trong mẫu cao nhất; hoà → δ lớn hơn."""
    x = df[(df.strategy == st) & (df.part == "in")].sort_values(["sharpe", "delta"], ascending=[False, False])
    return float(x.iloc[0]["delta"])


def markdown(df, src, seconds):
    """Báo cáo markdown."""
    f = lambda v, nd=3: "–" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")
    pc = lambda v: "–" if pd.isna(v) else f"{100 * v:.2f}%".replace(".", ",")
    L = ["# Tái cân bằng theo ngưỡng lệch (p15, A91)", "",
         (f"Sinh bởi `scripts/run_drift_rebalance.py` ngày {time.strftime('%Y-%m-%d')} ({seconds / 60:.1f} phút), bản sao DB tạm, "
          f"run gốc `{src['B3']}`, `{src['B4']}`. δ chọn theo Sharpe mẫu ≤ {SPLIT.date()} (hoà → δ lớn hơn); ngoài mẫu từ {(SPLIT + pd.Timedelta(days=1)).date()}. "
          "δ là giả định (A91); chỉ một lần chia mẫu."), "",
         "| Chiến lược | δ chọn | Sharpe trong mẫu (δ=0 → δ) | Sharpe ngoài mẫu (δ=0 → δ) | MDD ngoài mẫu | Lợi suất năm ngoài mẫu | Turnover ngoài mẫu | Phí ngoài mẫu (đồng) | Số lần kích hoạt |",
         "|---|---|---|---|---|---|---|---|---|"]
    for st in df.strategy.unique():
        d = choose(df, st)
        g = lambda part, dd, st=st: df[(df.strategy == st) & (df.part == part) & (df.delta == dd)].iloc[0]
        i0, i1, o0, o1 = g("in", 0.0), g("in", d), g("out", 0.0), g("out", d)
        L.append(f"| {st} | {pc(d)} | {f(i0.sharpe)} → {f(i1.sharpe)} | {f(o0.sharpe)} → {f(o1.sharpe)} | {pc(o0.mdd)} → {pc(o1.mdd)} | "
                 f"{pc(o0.ann)} → {pc(o1.ann)} | {f(o0.turnover, 2)} → {f(o1.turnover, 2)} | {o0.cost:,.0f} → {o1.cost:,.0f} | {int(o1.n_drift)} |".replace(",", "."))
    L += ["", "Toàn bộ lưới: `reports/tables/drift_rebalance.csv`."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
