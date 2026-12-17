"""So sánh chất lượng dự báo (view) B3/B4 giữa các run trong `RUNS` → reports/p17-forecast-eval.md.

    PYTHONPATH=. python scripts/run_p17_forecast_eval.py

Chỉ đọc DuckDB (read_only); không huấn luyện, không gọi Jev/VCI. y = ln(P_{t+H}/P_t) = Σ r_{t+1..t+H} (giá điều chỉnh, chỉ dùng ≤ t+H).
Hit rate: dấu q = dấu y trên view được giữ (gộp mã-mốc); IC: Spearman theo mốc rồi trung bình. CI 95% và p một phía: bootstrap theo cụm
ngày (resample mốc quyết định; p theo phân phối bootstrap đã dịch về giả thuyết H0).
"""
import json
import math
import time

import duckdb
import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import ic_test as IT
from app.config import ROOT, load_settings
from app.db import engine, repository

SPLIT = pd.Timestamp("2022-01-01")
B, SEED = 5000, 17
RUNS = [("TRƯỚC p17", "baseline_20261125_1255", "B3"), ("TRƯỚC p17", "proposed_20261125_1339", "B4"),
        ("SAU p17 (lần 1)", "baseline_20261208_0206", "B3"), ("SAU p17", "baseline_20261208_0221", "B3"),
        ("SAU p17", "proposed_20261208_0230", "B4")]


def cluster_boot(num, den, null, b=B, seed=SEED):
    """Bootstrap theo cụm ngày: thống kê = Σnum/Σden trên các mốc được rút lại. -> (ước lượng, lo, hi, p một phía của H1: > null)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan
    obs = num.sum() / den.sum()
    idx = np.random.default_rng(seed).integers(0, n, size=(b, n))
    bs = num[idx].sum(1) / den[idx].sum(1)
    p = (1 + np.sum(bs - obs + null >= obs)) / (b + 1)
    return float(obs), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p)


def per_date(views, px, H):
    """DataFrame index mốc: hits, n (view được giữ, q ≠ 0), ic (NaN nếu < 3 mã hoặc không biến thiên)."""
    ic = IT.ic_series(views, px, H)
    rows = {}
    for day, v in sorted(views.items()):
        y = IT.realized(px, day, H)
        if y is None:
            continue
        df = pd.DataFrame({"q": v["q"].astype(float), "y": y.reindex(v.index).astype(float), "kept": v["kept"].fillna(False).astype(bool)})
        df = df[df["kept"]].dropna(subset=["q", "y"])
        rows[day] = {"hits": float((np.sign(df["q"]) == np.sign(df["y"])).sum()), "n": float(len(df)), "ic": ic.get(day, np.nan)}
    return pd.DataFrame.from_dict(rows, orient="index")


def stats(d):
    h = d[d["n"] > 0]
    ic = d["ic"].dropna()
    return (cluster_boot(h["hits"], h["n"], 0.5), len(h), int(h["n"].sum()),
            cluster_boot(ic, np.ones(len(ic)), 0.0), len(ic))


def f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def ci(t):
    return f"{f(t[0])} [{f(t[1])}; {f(t[2])}] p={f(t[3], 4)}"


if __name__ == "__main__":
    db = str(engine.db_path())
    conn = duckdb.connect(db, read_only=True)
    H = int(load_settings()["portfolio"]["rebalance_every_h"])
    end = str(E.load_nav(conn, ["proposed_20261208_0230"])[0].index.max().date())
    px = repository.load_panel(end, conn=conn)
    sharpe, tables, skill_rows, dist = {}, [], [], []
    for label, rid, model in RUNS:
        views = E.load_views(conn, rid, model)
        d = per_date(views, px, H)
        for part, sub in (("trong mẫu (< 2022-01-01)", d[d.index < SPLIT]), ("ngoài mẫu (≥ 2022-01-01, đã từng được xem)", d[d.index >= SPLIT]),
                          ("cả kỳ", d)):
            hit, nd, nobs, ic, nic = stats(sub)
            tables.append(f"| {label} | `{rid}` | {model} | {part} | {nd} / {nobs} | {ci(hit)} | {nic} | {ci(ic)} |")
        allv = pd.concat([v.assign(day=day) for day, v in views.items()])
        k = allv[allv["kept"].fillna(False).astype(bool)]
        sk, sr = allv["skill"].astype(float), allv["skill_raw"].astype(float)
        skill_rows.append(f"| `{rid}` | {model} | {len(views)} | {f(sk.mean(), 4)} | {f(sk.median(), 4)} | {f(sk.quantile(.9), 4)} | "
                          f"{f(sr.mean(), 4) if sr.notna().any() else 'NULL'} | {f(sr.median(), 4) if sr.notna().any() else 'NULL'} | "
                          f"{f(sr.quantile(.9), 4) if sr.notna().any() else 'NULL'} | {f(len(k) / len(allv), 4)} | "
                          f"{f(k['omega'].astype(float).replace(np.inf, np.nan).mean(), 5)} |")
        m = json.loads(conn.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = ? AND strategy = ?", [rid, model]).fetchone()[0])
        sharpe[rid] = m["performance"]["sharpe"]
    conn.close()
    s6, s1 = sharpe["baseline_20261208_0206"], sharpe["baseline_20261208_0221"]
    md = ["# p17 — chất lượng dự báo (view) B3/B4 trước và sau sửa\n",
          (f"Sinh bởi `scripts/run_p17_forecast_eval.py` ngày {time.strftime('%Y-%m-%d %H:%M')} từ `{db}` (read_only), seed {SEED}, "
           f"{B} lần bootstrap theo cụm ngày (resample mốc quyết định). H = {H}; y = ln(P_(t+H)/P_t) = Σ r_(t+1..t+H); kỳ → {end}. "
           "Hit rate = tỷ lệ dấu q = dấu y trên view được giữ (gộp mã–mốc, cụm theo mốc); IC = Spearman theo mốc (≥ 3 mã) rồi trung bình. "
           "Ô: ước lượng [CI 95% percentile]; p một phía của hit > 0,5 hoặc IC > 0 (bootstrap dịch về H0). "
           "Phần ngoài mẫu từng được xem khi thiết kế (không phải kiểm định độc lập).\n"),
          "| Giai đoạn | run_id | Mô hình | Phần | Số mốc / số mã-mốc (hit) | Hit rate | Số mốc IC | IC |\n|---|---|---|---|---|---|---|---|",
          *tables,
          "\n## Phân bố S_i, bộ lọc và ω\n",
          ("S_i = skill sau bộ lọc (0 nếu không qua); skill_raw = S_i thô (NULL với run trước p17). Thống kê trên mọi dòng (mốc, mã) của model.views; "
          "tỷ lệ qua lọc = tỷ lệ dòng kept; ω trung bình trên view được giữ.\n"),
          ("| run_id | Mô hình | Số mốc | S_i TB | S_i median | S_i P90 | skill_raw TB | skill_raw median | skill_raw P90 | Tỷ lệ qua lọc | ω TB (giữ) |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|"), *skill_rows,
          "\n## Biến thiên do huấn luyện không tái lập (cùng code)\n",
          (f"Sharpe B3: `baseline_20261208_0206` = {f(s6)}, `baseline_20261208_0221` = {f(s1)}; chênh {f(s1 - s6)}. "
          f"Sharpe B4: `proposed_20261208_0230` = {f(sharpe['proposed_20261208_0230'])} (trước p17 `proposed_20261125_1339` = "
          f"{f(sharpe['proposed_20261125_1339'])}); B3 trước p17 `baseline_20261125_1255` = {f(sharpe['baseline_20261125_1255'])}. "
          "Chênh giữa hai lần chạy B3 cùng code là thước biến thiên huấn luyện: chênh trước/sau p17 nhỏ hơn mức này không phân biệt được với nhiễu.\n")]
    (ROOT / "reports" / "p17-forecast-eval.md").write_text("\n".join(md), encoding="utf-8")
    print("-> reports/p17-forecast-eval.md")
