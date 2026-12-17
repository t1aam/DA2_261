"""So run có cổng kỹ năng mức mô hình với run không có cổng → reports/p21_model_gate_report.md (chỉ đọc CSDL, không gọi Jev).

    PYTHONPATH=. python scripts/run_p21_compare.py --b3 p21b_... --b4 p21p_... [--old-b3 baseline_20261208_1243 --old-b4 proposed_20261208_1311]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import stats as S
from app.db import engine

OOS_START = pd.Timestamp("2022-01-01")
ANN, SEED, M = 252, 20261114, 4999
RETRAIN_EVERY = 6
OUT = Path(__file__).resolve().parents[1] / "reports" / "p21_model_gate_report.md"


def sharpe(r):
    """Sharpe năm hoá, r_f = 0."""
    return S._sr(np.asarray(r, float)) * np.sqrt(ANN)


def view_rows(conn, run, model):
    """Số liệu view của một run: mốc không có view, lần fit có view, tỷ lệ giữ (trong/ngoài mẫu)."""
    vs = E.load_views(conn, run, model)
    days = sorted(vs)
    kept = np.array([int(vs[d]["kept"].fillna(False).sum()) for d in days])
    valid = np.array([int(vs[d]["q_raw"].notna().sum()) for d in days])
    oos = np.array([d >= OOS_START for d in days])
    fits = [kept[k:k + RETRAIN_EVERY].sum() > 0 for k in range(0, len(days), RETRAIN_EVERY)]
    def rate(m):
        return kept[m].sum() / max(valid[m].sum(), 1)
    return {"mốc": len(days), "mốc không view": int((kept == 0).sum()), "lần fit có view": f"{sum(fits)}/{len(fits)}",
            "view/mốc TB": round(kept.mean(), 2), "tỷ lệ giữ trong mẫu": round(rate(~oos), 4), "tỷ lệ giữ ngoài mẫu": round(rate(oos), 4)}


def main():
    """Điểm vào."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--b3", required=True)
    ap.add_argument("--b4", required=True)
    ap.add_argument("--old-b3", default="baseline_20261208_1243")
    ap.add_argument("--old-b4", default="proposed_20261208_1311")
    ap.add_argument("--old-label", default="P18", help="nhãn của run so sánh (vd. 'đối chứng')")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    conn = engine.get_conn(read_only=True)
    cfg = {r: json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = ?", [r]).fetchone()[0])
           for r in (a.b3, a.b4, a.old_b3, a.old_b4)}
    if len({(c["backtest"]["universe"], c["end"]) for c in cfg.values()}) != 1:
        sys.exit("run khác rổ hoặc ngày cuối: " + str({r: (c["backtest"]["universe"], c["end"]) for r, c in cfg.items()}))
    new = E.load_nav(conn, [a.b3, a.b4])[0]
    old = E.load_nav(conn, [a.old_b3, a.old_b4])[0]
    t_new = E.load_full(conn, [a.b3, a.b4])
    t_old = E.load_full(conn, [a.old_b3, a.old_b4])
    rn, ro = new.pct_change().dropna(), old.pct_change().dropna()
    idx = rn.index.intersection(ro.index)
    rn, ro = rn.loc[idx], ro.loc[idx]
    oos = idx >= OOS_START

    L = ["# p21 — Cổng kỹ năng mức mô hình (A106)\n",
         (f"Sinh bởi `scripts/run_p21_compare.py` từ CSDL (chỉ đọc). Run mới (cổng bật): B3 = `{a.b3}`, B4 = `{a.b4}`. "
         f"Run {a.old_label} (cổng tắt): B3 = `{a.old_b3}`, B4 = `{a.old_b4}`. {len(idx)} ngày chung, "
         f"{idx[0].date()} → {idx[-1].date()}; trong mẫu < {OOS_START.date()}, ngoài mẫu ≥ {OOS_START.date()} (đã được xem ở các phase trước, "
         f"không phải kiểm định sạch). Sharpe năm hoá r_f = 0; p = Ledoit–Wolf bootstrap khối vòng studentize, M = {M}, seed {SEED}. "
          "Đăng ký trước: PROGRESS.md `### Task: p21-model-gate`.\n"),
         "Lệnh: `PYTHONPATH=. python scripts/run_p21_compare.py " + " ".join(sys.argv[1:]) + "`\n",
         "## 1. View\n",
         "| mô hình | run | mốc | mốc không view | lần fit có view | view/mốc TB | tỷ lệ giữ trong mẫu | tỷ lệ giữ ngoài mẫu |",
         "|---|---|---|---|---|---|---|---|"]
    for model, rid_new, rid_old in (("B3", a.b3, a.old_b3), ("B4", a.b4, a.old_b4)):
        for tag, rid in ((a.old_label, rid_old), ("p21", rid_new)):
            v = view_rows(conn, rid, model)
            L.append(f"| {model} ({tag}) | `{rid}` | " + " | ".join(str(x) for x in v.values()) + " |")

    o = a.old_label
    L += [f"\n## 2. Hiệu quả: run mới so với {o} (cùng chiến lược)\n",
          (f"| chiến lược | Sharpe {o} | Sharpe p21 | Δ | p | Sharpe ngoài mẫu {o} | p21 | Δ ngoài mẫu | p ngoài mẫu | turnover năm {o} | p21 "
           f"| MDD {o} | p21 |"),
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("B3", "B4", "R", "R_B4"):
        full = S.sharpe_diff_boot(rn[s].to_numpy(), ro[s].to_numpy(), M=M, seed=SEED)
        out = S.sharpe_diff_boot(rn[s][oos].to_numpy(), ro[s][oos].to_numpy(), M=M, seed=SEED)
        so, sn, oo, on = sharpe(ro[s]), sharpe(rn[s]), sharpe(ro[s][oos]), sharpe(rn[s][oos])
        L.append(f"| {s} | {so:.3f} | {sn:.3f} | {sn - so:+.3f} | {full['p']:.3f} | {oo:.3f} | {on:.3f} | {on - oo:+.3f} | {out['p']:.3f} | "
                 f"{t_old.loc[s, 'turnover_annual']:.3f} | {t_new.loc[s, 'turnover_annual']:.3f} | {t_old.loc[s, 'mdd']:.3f} | {t_new.loc[s, 'mdd']:.3f} |")

    L += ["\n## 3. Các cặp chính trong run mới\n",
          "| cặp | Sharpe A | Sharpe B | Δ | p | Δ ngoài mẫu | p ngoài mẫu |", "|---|---|---|---|---|---|---|"]
    for x, y in (("B3", "B5"), ("B4", "B5"), ("B4", "B3"), ("R", "B3"), ("R_B4", "B4"), ("R", "B5"), ("R_B4", "B5")):
        full = S.sharpe_diff_boot(rn[x].to_numpy(), rn[y].to_numpy(), M=M, seed=SEED)
        out = S.sharpe_diff_boot(rn[x][oos].to_numpy(), rn[y][oos].to_numpy(), M=M, seed=SEED)
        L.append(f"| {x} vs {y} | {sharpe(rn[x]):.3f} | {sharpe(rn[y]):.3f} | {full['delta'] * np.sqrt(ANN):+.3f} | {full['p']:.3f} | "
                 f"{out['delta'] * np.sqrt(ANN):+.3f} | {out['p']:.3f} |")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"ghi {a.out}")


if __name__ == "__main__":
    main()
