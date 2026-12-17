"""Sinh config/jev_competence.yaml và reports/jev_competence.md: kiểm định năng lực Jev trước khi trao quyền.

    PYTHONPATH=. python scripts/run_jev_competence.py [--stamp p11] [--db data/dss_vn30.duckdb]

Chỉ đọc DuckDB (read_only) và config/jev_thresholds_calibrated.yaml; không gọi Jev.
"""
import argparse
import math
import sys
import time

import duckdb
import numpy as np
from scipy.stats import spearmanr

from app.backtest import jev_competence as JC
from app.backtest import jev_eval as JE
from app.backtest.jev_backtest import PAIRS, load_thresholds
from app.backtest.jev_baselines import load_records
from app.config import ROOT
from app.db import engine

ALPHA = 0.05
OOS_FROM = "2022-01-01"
ROBUST = ("p8", "p9fs", "p10", "20261114", "20261119")
ROLES = (("decision", "Quyết định (Q_ACTION + Q_PORTFOLIO), TB d = U(Jev) − U(luật)"),
         ("view_trust", "Q_VIEW_TRUST → thu hẹp (AUC)"), ("alert", "Q_ALERT → cảnh báo (AUC)"))


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def table(res, title=""):
    rows = ["| Vai trò | n | Thống kê | p | Đạt (α = 0,05) | Đạt (α/3 = 0,0167, tham khảo) |", "|---|---|---|---|---|---|"]
    for k, name in ROLES:
        r = res[k]
        bon = r["admitted"] and r["p"] < ALPHA / 3
        rows.append(f"| {name} | {r['n']} | {f(r['stat'], 4)} | {f(r['p'], 4)} | {'ĐẠT' if r['admitted'] else 'không'} | {'ĐẠT' if bon else 'không'} |")
    return "\n".join(rows)


def vol20(vn30, day):
    """Độ lệch chuẩn log-lợi suất 20 phiên × √252 của VN30, chỉ dữ liệu ≤ day."""
    r = np.log(vn30[vn30.index <= np.datetime64(day)]).diff().dropna().iloc[-20:]
    return float(r.std() * math.sqrt(252)) if len(r) == 20 else None


def risk_rows(recs, vn30):
    out = []
    for r in recs:
        if r["answers"] is not None and "Q_RISK" in r["answers"] and r.get("realized_vol") is not None:
            v = vol20(vn30, r["date"])
            if v is not None:
                out.append((r["answers"]["Q_RISK"]["score"], r["realized_vol"], v))
    return out


def rho(x, y):
    return float(spearmanr(x, y)[0]) if len(x) >= 5 and len(set(x)) > 1 else None


def main(stamp, db):
    conn = duckdb.connect(db, read_only=True)
    runs = [f"jevS_{stamp}_{s}" for _, s, _ in PAIRS]
    by = {r: load_records(conn, r) for r in runs}
    if not all(by.values()):
        raise SystemExit(f"thiếu bản ghi SHADOW cho stamp {stamp}")
    allr = [r for v in by.values() for r in v]
    ins = [r for r in allr if r["in_sample"]]
    oos = {r: [x for x in v if x["date"] >= OOS_FROM] for r, v in by.items()}
    oos_all = [x for v in oos.values() for x in v]
    res_in, res_oos = JC.assess(ins, ALPHA), JC.assess(oos_all, ALPHA)
    meta = {"run_ids": runs, "in_sample_from": min(r["date"] for r in ins), "in_sample_to": max(r["date"] for r in ins),
            "n_records": len(ins), "alpha": ALPHA, "generated": time.strftime("%Y-%m-%d %H:%M")}
    JC.write_competence(res_in, meta)
    th, _ = load_thresholds(competence_path=JC.COMPETENCE_FILE)
    th0 = {k: v for k, v in th.items() if k != "competence"}
    vn30 = conn.execute("SELECT date, close FROM market.index_daily WHERE index_code = 'VN30' ORDER BY date").df() \
        .set_index("date")["close"]
    vn30.index = vn30.index.astype("datetime64[ns]")

    md = ["# Kiểm định năng lực Jev trước khi trao quyền (A90, p14)\n",
          (f"Sinh bởi `PYTHONPATH=. python scripts/run_jev_competence.py --stamp {stamp}` lúc {meta['generated']} từ `{db}` (read_only): "
           f"`dss.jev_eval` của {', '.join(f'`{r}`' for r in runs)}. Không gọi Jev. Mọi số trong file này do script sinh. "
           "Ghi ra `config/jev_competence.yaml` (không sửa tay).\n"),
          f"## (a) Cấp quyền trong mẫu ({meta['in_sample_from']} → {meta['in_sample_to']}, {len(ins)} bản ghi gộp hai chiến lược)\n",
          table(res_in), ("\nThống kê: TB d (decision) hoặc AUC (view_trust, alert). Mốc cách nhau H phiên, coi gần độc lập; "
                          "hai chiến lược cùng giai đoạn nên p gộp hơi lạc quan. Bonferroni chỉ để tham khảo (A90).\n"),
          f"## (b) Cùng chỉ số ngoài mẫu (≥ {OOS_FROM}, chỉ báo cáo, không dùng để cấp quyền)\n", table(res_oos)]
    rin, rout = risk_rows(ins, vn30), risk_rows(oos_all, vn30)
    md += ["\n## (c) Q_RISK (không dùng trong Judge): Spearman với biến động thực hiện\n",
           "| Mẫu | n | ρ(Q_RISK, realized_vol) | ρ(vol20 VN30, realized_vol) |", "|---|---|---|---|"]
    for name, rr in (("Trong mẫu", rin), ("Ngoài mẫu", rout)):
        md.append(f"| {name} | {len(rr)} | {f(rho([a for a, _, _ in rr], [b for _, b, _ in rr]))} | "
                  f"{f(rho([c for _, _, c in rr], [b for _, b, _ in rr]))} |")
    md += ["\nvol20 = độ lệch chuẩn log-lợi suất VN30 20 phiên × √252, chỉ dữ liệu ≤ ngày mốc.\n",
           "## (d) Độ vững: cùng kiểm định trong mẫu trên các run SHADOW khác (chỉ báo cáo)\n",
           "| Run (cặp B3 + B4) | n decision | TB d | p | n view_trust | AUC | p | n alert | AUC | p | Quyền |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in (stamp, *ROBUST):
        rs = [load_records(conn, f"jevS_{st}_{s}") for _, s, _ in PAIRS]
        rows = [x for v in rs for x in v if x["in_sample"]]
        if not rs[0] or len(rs[0]) != len(rs[1]):
            continue
        a = JC.assess(rows, ALPHA)
        md.append(f"| {st} | {a['decision']['n']} | {f(a['decision']['stat'], 5)} | {f(a['decision']['p'], 3)} | {a['view_trust']['n']} | "
                  f"{f(a['view_trust']['stat'])} | {f(a['view_trust']['p'])} | {a['alert']['n']} | {f(a['alert']['stat'])} | "
                  f"{f(a['alert']['p'])} | {', '.join(k for k, _ in ROLES if a[k]['admitted']) or 'không'} |")
    md += [f"\n## (e) Judge chạy lại ngoài mẫu (≥ {OOS_FROM}) với ngưỡng đã hiệu chỉnh, có và không có cổng năng lực\n",
           "| Chiến lược | Cổng | n mốc | rate_PASS | regret | value_added_vs_rules |", "|---|---|---|---|---|---|"]
    for (_, s, _), run in zip(PAIRS, runs, strict=True):
        for name, t in (("không có", th0), ("có", th)):
            m = JE.jev_metrics(oos[run], t, "sim")
            md.append(f"| {s} | {name} | {m['n_moc']} | {f(m['rate_PASS'])} | {f(m['regret'], 5)} | {f(m['value_added_vs_rules'], 5)} |")
    path = ROOT / "reports" / "jev_competence.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {JC.COMPETENCE_FILE}\n-> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python scripts/run_jev_competence.py")
    ap.add_argument("--stamp", default="p11")
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    sys.exit(main(a.stamp, a.db or str(engine.db_path())))
