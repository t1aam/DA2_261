"""Độ nhạy theo chu kỳ tái cân bằng H ∈ {5, 10, 20}: backtest walk-forward huấn luyện lại thật, Jev OFF.

    caffeinate -is env PYTHONPATH=. python scripts/run_horizon.py [--db PATH] [--end YYYY-MM-DD] [--out DIR] [--horizons 5 10]

Mỗi H ∈ {5, 10} chạy hai run (mỗi run chỉ một chiến lược hệ luật): `horizon_H<h>_<stamp>_b3` (B3, R) và
`horizon_H<h>_<stamp>_b4` (B4, R_B4). H = 20 = run `baseline_*` / `proposed_*` mới nhất (không chạy lại). H chỉ bị ghi đè trong bản sao
settings truyền vào run_backtest (config/settings.yaml không đổi). retrain_every tính theo SỐ PHIÊN tương đương với cấu hình chính
(retrain_every × 20 phiên): retrain_every(H) = round(retrain_every × 20 / H) để chi phí huấn luyện không bùng khi H nhỏ.
Ghi `reports/horizon_report.md` + sheet `horizon` của metrics.xlsx.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import stats as S
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine
from app.models.hypernet_lstm import HypernetLSTMViews
from app.models.views import LSTMViews

GROUPS = {"b3": ({"B3": LSTMViews}, ["B3", "R"]), "b4": ({"B4": HypernetLSTMViews}, ["B4", "R_B4"])}
H_REF = 20
STRATS = ["B3", "R", "B4", "R_B4"]
ANN, SEED, M = 252, 20261114, 4999
OUT = Path(__file__).resolve().parents[1] / "reports"


def horizon_settings(h, base=None):
    """Bản sao settings với H = h và retrain_every quy đổi theo số phiên (không sửa `base`)."""
    s = copy.deepcopy(base or load_settings())
    sessions = s["backtest"]["retrain_every"] * H_REF
    s["portfolio"]["rebalance_every_h"] = h
    s["backtest"]["retrain_every"] = max(1, round(sessions / h))
    return s


def run_horizons(horizons, stamp, db_path=None, end=None, log=print, base=None):
    """Chạy các run cho từng H; trả {h: {"b3": run_id, "b4": run_id}}."""
    out = {}
    for h in horizons:
        out[h] = {}
        for g, (models, strategies) in GROUPS.items():
            rid = f"horizon_H{h}_{stamp}_{g}"
            t0 = time.time()
            run_backtest(models, strategies=strategies, run_id=rid, db_path=db_path, end=end, settings=horizon_settings(h, base),
                         prefit_workers=int(os.environ.get("DSS_WORKERS", "1")))
            log(f"{rid} xong sau {(time.time() - t0) / 60:.1f} phút")
            out[h][g] = rid
    return out


def collect(conn, runs):
    """(bảng độ nhạy, NAV {(h, strategy): Series}); runs: {h: {"b3": run_id, "b4": run_id}}."""
    rows, navs = [], {}
    for h, rr in sorted(runs.items()):
        full = E.load_full(conn, list(rr.values()))
        fc = {}
        for rid in rr.values():
            for s, m in conn.cursor().execute("SELECT strategy, metrics FROM dss.backtest_metrics WHERE run_id = ?", [rid]).fetchall():
                fc[s] = json.loads(m).get("forecast") or {}
        nav = E.load_nav(conn, list(rr.values()))[0]
        for g, rid in rr.items():
            cfg = json.loads(conn.cursor().execute("SELECT config FROM dss.runs WHERE run_id = ?", [rid]).fetchone()[0])
            for s in GROUPS[g][1]:
                navs[(h, s)] = nav[s]
                f = fc.get(s, {})
                rows.append({"H": h, "strategy": s, "run_id": rid, "n_rebalances": len(cfg["rebalance_dates"]),
                             "retrain_every": cfg["backtest"]["retrain_every"], "sharpe": full.loc[s, "sharpe"],
                             "ann_return": full.loc[s, "ann_return"], "mdd": full.loc[s, "mdd"],
                             "turnover_annual": full.loc[s, "turnover_annual"], "hit_rate": f.get("hit_rate"),
                             "ic_spearman": f.get("ic_spearman"), "n_obs": f.get("n_obs")})
    return pd.DataFrame(rows), navs


def tests(navs, runs, horizons):
    """LW bootstrap: R_B4(H) vs R_B4(20) với H ≠ 20; B4(H) vs B3(H) cho mọi H. Kèm run_id hai phía."""
    rid = lambda h, s: runs[h]["b4" if s in ("B4", "R_B4") else "b3"]
    jobs = [((h, "R_B4"), (H_REF, "R_B4")) for h in horizons if h != H_REF] + [((h, "B4"), (h, "B3")) for h in horizons]
    rows = []
    for a, b in jobs:
        r = pd.concat([navs[a], navs[b]], axis=1).dropna().pct_change().dropna().to_numpy()
        res = S.sharpe_diff_boot(r[:, 0], r[:, 1], M=M, seed=SEED)
        rows.append({"pair": f"{a[1]}(H={a[0]}) vs {b[1]}(H={b[0]})", "run_a": rid(a[0], a[1]), "run_b": rid(b[0], b[1]), "n_days": len(r),
                     "sharpe_a": res["sr1"] * np.sqrt(ANN), "sharpe_b": res["sr2"] * np.sqrt(ANN), "delta_annual": res["delta"] * np.sqrt(ANN),
                     "p_boot": res["p"], "p_hac": res["p_hac"]})
    return pd.DataFrame(rows)


def report(tab, lw, stamp):
    """Dựng báo cáo markdown (mỗi số kèm run_id)."""
    f = lambda v: "n/a" if v is None or pd.isna(v) else f"{v:.3f}".replace(".", ",")
    L = ["# Độ nhạy theo chu kỳ tái cân bằng H", "",
         (f"Sinh bởi `scripts/run_horizon.py` ({stamp}). Jev OFF, huấn luyện lại thật. H = 20 lấy run chính `baseline_*`/`proposed_*` mới nhất; "
          "H = 5, 10 chạy lại với retrain_every quy đổi theo số phiên (retrain_every × 20 / H) để giữ chi phí huấn luyện. "
          "Sharpe, lợi suất, MDD, vòng quay năm: `dss.backtest_metrics`; hit/IC: `forecast_quality` (view giữ, nhìn trước H phiên của chính run đó, "
          "nên không so trực tiếp giữa các H)."), "",
         "## 1. Bảng độ nhạy", "",
         "| H | Chiến lược | Sharpe | Lợi suất năm | MDD | Vòng quay năm | Số mốc | retrain_every | Hit | IC | n_obs | run_id |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        L.append(f"| {r.H} | {r.strategy} | {f(r.sharpe)} | {f(r.ann_return)} | {f(r.mdd)} | {f(r.turnover_annual)} | {r.n_rebalances} | "
                 f"{r.retrain_every} | {f(r.hit_rate)} | {f(r.ic_spearman)} | {f(r.n_obs)} | `{r.run_id}` |")
    L += ["", "## 2. Kiểm định Ledoit–Wolf (bootstrap khối, Sharpe năm hoá, r_f = 0)", "",
          "| Cặp | run A | run B | Ngày | Sharpe A | Sharpe B | Δ | p bootstrap | p HAC |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in lw.iterrows():
        L.append(f"| {r.pair} | `{r.run_a}` | `{r.run_b}` | {r.n_days} | {f(r.sharpe_a)} | {f(r.sharpe_b)} | {f(r.delta_annual)} | "
                 f"{f(r.p_boot)} | {f(r.p_hac)} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    """Điểm vào: chạy (H = 5, 10), dựng bảng độ nhạy, kiểm định, ghi báo cáo + sheet."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", help="DuckDB (mặc định DB dự án)")
    ap.add_argument("--end", help="ngày cuối backtest (chỉ để thử nhanh)")
    ap.add_argument("--out", default=str(OUT), help="thư mục ghi horizon_report.md và tables/metrics.xlsx")
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 10])
    a = ap.parse_args(argv)
    stamp = time.strftime("%Y%m%d_%H%M")
    runs = run_horizons(a.horizons, stamp, a.db, a.end)
    conn = engine.get_conn(a.db)
    src = E.resolve_sources(conn)
    runs[H_REF] = {"b3": src["B3"], "b4": src["B4"]}
    hs = sorted(runs)
    tab, navs = collect(conn, runs)
    lw = tests(navs, runs, hs)
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    xl = out / "tables" / "metrics.xlsx"
    sheet = pd.concat([tab.assign(table="horizon"), lw.assign(table="lw_pairs")], ignore_index=True)
    kw = {"mode": "a", "if_sheet_exists": "replace"} if xl.exists() else {}
    with pd.ExcelWriter(xl, engine="openpyxl", **kw) as xw:
        sheet.to_excel(xw, sheet_name="horizon", index=False)
    (out / "horizon_report.md").write_text(report(tab, lw, stamp), encoding="utf-8")
    print(tab.round(3).to_string(), lw.round(4).to_string(), sep="\n")


if __name__ == "__main__":
    sys.exit(main())
