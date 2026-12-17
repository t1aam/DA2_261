"""Tiện ích thực hiện của các cách chọn phương án trên cùng mốc SHADOW — Jev (thô, chưa qua ngưỡng), hệ luật, ngẫu nhiên đều
trên phương án khả thi, luôn BALANCED, oracle. Ghi reports/p17-decision-eval.md.

    PYTHONPATH=. python scripts/run_p17_decision_eval.py [--stamp p17]

Chỉ đọc DuckDB (read_only) bảng dss.jev_eval; không gọi Jev. U = tiện ích thực hiện H phiên sau mốc (đã lưu trong bản ghi).
Lựa chọn của Jev = `jev_eval.raw_portfolio` (cùng định nghĩa với kiểm định năng lực); chọn phương án không qua luật cứng → hệ luật.
"""
import argparse
import time

import duckdb
import numpy as np
from scipy.stats import ttest_1samp

from app.backtest.jev_backtest import PAIRS
from app.backtest.jev_baselines import load_records
from app.backtest.jev_eval import raw_portfolio
from app.config import ROOT
from app.db import engine

OOS_FROM = "2022-01-01"


def rows(recs):
    """Mỗi mốc: U của từng cách chọn (None nếu mốc không có U/câu trả lời)."""
    out = []
    for r in recs:
        U, a = r.get("U"), r.get("answers")
        if not U or not a or "Q_ACTION" not in a:
            continue
        feas = [n for n, c in r["cands"].items() if c.get("passed") and U.get(n) is not None]
        if not feas:
            continue
        j = raw_portfolio(a, r["rule_portfolio"])
        j = j if j in feas else r["rule_portfolio"]
        out.append({"date": r["date"], "oos": r["date"] >= OOS_FROM, "jev": U.get(j), "rules": U.get(r["rule_portfolio"]),
                    "random": float(np.mean([U[n] for n in feas])), "balanced": U.get("BALANCED") if "BALANCED" in feas else None,
                    "oracle": max(U[n] for n in feas)})
    return out


def summary(rs, key):
    x = [r[key] for r in rs if r[key] is not None]
    return (float(np.mean(x)), len(x)) if x else (None, 0)


def diff(rs, a, b):
    d = [r[a] - r[b] for r in rs if r[a] is not None and r[b] is not None]
    if len(d) < 5 or np.std(d) == 0:
        return None, None, len(d)
    return float(np.mean(d)), float(ttest_1samp(d, 0.0, alternative="greater").pvalue), len(d)


def fmt(x, pct=True):
    return "–" if x is None else (f"{100 * x:+.2f}%" if pct else f"{x:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default="p17")
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    db = a.db or str(engine.db_path())
    c = duckdb.connect(db, read_only=True)
    lines = ["# Tiện ích thực hiện theo cách chọn phương án (p17)\n",
             (f"Sinh bởi `scripts/run_p17_decision_eval.py --stamp {a.stamp}` lúc {time.strftime('%Y-%m-%d %H:%M')} từ `{db}` (read_only), "
             "bảng `dss.jev_eval`. Không gọi Jev. U = tiện ích thực hiện H phiên sau mốc (A15/A50). Jev = lựa chọn thô chưa qua ngưỡng "
             "(`raw_portfolio`, như kiểm định năng lực A90); ngẫu nhiên = kỳ vọng chọn đều trên phương án qua luật cứng. "
             f"Trong mẫu < {OOS_FROM} ≤ ngoài mẫu (ngoài mẫu đã từng được xem ở các phase trước). p: t một phía, mốc cách nhau H phiên coi gần độc lập.\n")]
    for _, shadow, _ in PAIRS:
        rid = f"jevS_{a.stamp}_{shadow}"
        rs = rows(load_records(c, rid))
        if not rs:
            continue
        lines.append(f"\n## {shadow} (`{rid}`)\n")
        lines.append("| Mẫu | n | Jev | Hệ luật | Ngẫu nhiên | Luôn BALANCED | Oracle | Jev − luật (p) | Jev − ngẫu nhiên (p) | Luật − ngẫu nhiên (p) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for name, sub in (("Trong mẫu", [r for r in rs if not r["oos"]]), ("Ngoài mẫu", [r for r in rs if r["oos"]]), ("Cả kỳ", rs)):
            m = {k: summary(sub, k)[0] for k in ("jev", "rules", "random", "balanced", "oracle")}
            cells = []
            for x, y in (("jev", "rules"), ("jev", "random"), ("rules", "random")):
                d, p, _ = diff(sub, x, y)
                cells.append(f"{fmt(d)} ({fmt(p, False)})")
            lines.append(f"| {name} | {len(sub)} | {fmt(m['jev'])} | {fmt(m['rules'])} | {fmt(m['random'])} | {fmt(m['balanced'])} | "
                         f"{fmt(m['oracle'])} | " + " | ".join(cells) + " |")
    out = ROOT / "reports" / "p17-decision-eval.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
