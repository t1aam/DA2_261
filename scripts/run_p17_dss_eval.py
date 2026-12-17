"""Đánh giá DSS (trình bày phương án → chọn), đường rủi ro–độ phủ của Jev, độ nhạy d và 4 tham số điều chỉnh. Ghi reports/p17-dss-eval.md
và reports/figures/p17_risk_coverage.png.

    PYTHONPATH=. python scripts/run_p17_dss_eval.py [--stamp p17] [--asof-max 2026-11-23] [--repeat 20]

Chỉ đọc DuckDB (read_only); không gọi Jev/VCI, không ghi DB/config. (c) là phân tích độ nhạy SAU khi xem số liệu, không dùng để chọn tham số.
"""
import argparse
import dataclasses
import json
import re
import statistics
import time
from datetime import timedelta

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.backtest import jev_eval as JE
from app.backtest.jev_backtest import PAIRS, load_thresholds
from app.backtest.jev_baselines import load_records
from app.config import ROOT
from app.db import engine
from app.dss.types import ViewSet
from app.ui import data as D

OOS_FROM = "2022-01-01"
TS = tuple(round(0.1 * i, 1) for i in range(11))
TS_FINE = tuple(np.linspace(0, 1, 101))
D_GRID = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
LEVERS = {"tau": (0.005, 0.025, 0.1, 0.2), "fee_rate": (0.0, 0.0025, 0.005), "cvar_limit": (0.06, 0.08, 0.12),
          "turnover_warn": (0.2, 0.3, 0.5)}
TRACE = re.compile(r"hệ luật|Q_|R\d\d")
Q = {"action": ("Q_ACTION", "label_action"), "portfolio": ("Q_PORTFOLIO", "label_portfolio")}


def rc_items(recs, key, pc=None):
    """[(độ tin cậy p[choice], đúng nhãn ex-post?, U(Jev) − U(hệ luật))] trên các mốc có câu trả lời, nhãn và U. `pc` → co nhiệt độ."""
    q, lab = Q[key]
    out = []
    for r in recs:
        a = (r.get("answers") or {}).get(q)
        if not a or not r.get(lab) or not r.get("U") or r["U"].get(r["rule_portfolio"]) is None:
            continue
        if pc:
            a = JE.recal_answer(a, JE._classes(r, key), pc)
        c = JE.confidence(a)
        if c is None:
            continue
        feas = [n for n, v in r["cands"].items() if v.get("passed") and r["U"].get(n) is not None]
        j = JE.raw_portfolio(r["answers"], r["rule_portfolio"]) if key == "action" else a["choice"]
        j = j if j in feas else r["rule_portfolio"]
        out.append((c, a["choice"] == r[lab], r["U"][j] - r["U"][r["rule_portfolio"]]))
    return out


def risk_coverage(items, ts):
    """[(t, độ phủ, rủi ro = 1 − đúng trong mốc chấp nhận, TB ΔU trên mốc chấp nhận, n chấp nhận)]; chấp nhận khi p ≥ t."""
    n = len(items)
    out = []
    for t in ts:
        acc = [(ok, u) for c, ok, u in items if c >= t - 1e-12]
        out.append((t, len(acc) / n if n else None, 1 - float(np.mean([o for o, _ in acc])) if acc else None,
                    float(np.mean([u for _, u in acc])) if acc else None, len(acc)))
    return out


def split(recs):
    return {"Trong mẫu": [r for r in recs if r["date"] < OOS_FROM], "Ngoài mẫu": [r for r in recs if r["date"] >= OOS_FROM]}


def d_sweep(recs, th, d):
    """Judge chạy lại với θ_hi = 1 − d, θ_lo = min(θ_lo, d): (tỷ lệ PASS, TB U quyết định cuối, TB U hệ luật, n)."""
    t = {**th, "theta_hi": 1.0 - d, "theta_lo": min(th["theta_lo"], d)}
    n_pass = 0
    fin, rul = [], []
    for r in recs:
        st, pf = JE.simulate_decision(r, t)
        n_pass += st == "PASS"
        if r.get("U") and r["U"].get(pf) is not None and r["U"].get(r["rule_portfolio"]) is not None:
            fin.append(r["U"][pf])
            rul.append(r["U"][r["rule_portfolio"]])
    return (n_pass / len(recs) if recs else None, float(np.mean(fin)) if fin else None, float(np.mean(rul)) if rul else None, len(fin))


def pc(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def sp(x):
    return "–" if x is None else f"{100 * x:+.2f}%"


def section_a(c, runs):
    L = ["## (a) DSS: trình bày phương án khả thi, lý do truy được, vết kiểm toán\n",
         ("Nguồn: `dss.decisions`, `model.candidates` (phương án qua luật cứng, kèm chỉ số exp_ret_h, vol_h, cvar95_param, turnover, est_cost), "
         "`dss.rule_events`, `dss.jev_calls`, `dss.approvals`. 'Lý do truy được' = `reasons` không rỗng và nêu luật (R..)/hệ luật/câu hỏi Jev (Q_..).\n"),
         "| Run | Số mốc | Khả thi TB | min | max | Có đủ 5 chỉ số | Lý do không rỗng | Lý do nêu luật/Jev | Cần xem xét | INCONCLUSIVE |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    dist, audit, rules = [], [], {}
    keys = ("exp_ret_h", "vol_h", "cvar95_param", "turnover", "est_cost")
    for rid in runs:
        nf = [x[0] for x in c.execute("SELECT count(*) FILTER (WHERE passed_hard_rules) FROM model.candidates WHERE run_id = ? "
                                      "GROUP BY rebalance_date", [rid]).fetchall()]
        ms = [json.loads(m) for (m,) in c.execute("SELECT metrics FROM model.candidates WHERE run_id = ? AND passed_hard_rules", [rid]).fetchall()]
        full = np.mean([all(m.get(k) is not None and np.isfinite(m[k]) for k in keys) for m in ms]) if ms else None
        dec = c.execute("SELECT judge_status, action, portfolio, source, needs_review, reasons FROM dss.decisions WHERE run_id = ?", [rid]).fetchall()
        rs = [json.loads(x[5]) if x[5] else [] for x in dec]
        n = len(dec)
        L.append(f"| `{rid}` | {n} | {np.mean(nf):.2f} | {min(nf)} | {max(nf)} | {pc(full)} | {pc(sum(bool(x) for x in rs) / n)} | "
                 f"{pc(sum(any(TRACE.search(s) for s in x) for x in rs) / n)} | {pc(sum(bool(x[4]) for x in dec) / n)} | "
                 f"{pc(sum(x[0] == 'INCONCLUSIVE' for x in dec) / n)} |")
        dist.append((rid, [{v: sum(x[i] == v for x in dec) for v in sorted({str(x[i]) for x in dec})} for i in (0, 1, 2, 3)]))
        audit.append((rid, [c.execute(f"SELECT count(*) FROM dss.{t} WHERE run_id = ?", [rid]).fetchone()[0]
                            for t in ("decisions", "rule_events", "jev_calls", "approvals")]))
        for r_id, sev, k, nd in c.execute("SELECT rule_id, severity, count(*), count(DISTINCT date) FROM dss.rule_events WHERE run_id = ? "
                                         "GROUP BY 1, 2", [rid]).fetchall():
            rules.setdefault((r_id, sev), {})[rid] = f"{k} ({nd} ngày)"
    L += ["\n### Phân bố quyết định\n", "| Run | judge_status | action | portfolio | source |", "|---|---|---|---|---|"]
    for rid, ds in dist:
        L.append(f"| `{rid}` | " + " | ".join(", ".join(f"{k} {v}" for k, v in d.items()) for d in ds) + " |")
    L += ["\n### Số dòng vết kiểm toán\n", "| Run | decisions | rule_events | jev_calls | approvals |", "|---|---|---|---|---|"]
    L += [f"| `{rid}` | " + " | ".join(map(str, v)) + " |" for rid, v in audit]
    L += ["\n### Tần suất luật (số sự kiện, số ngày có sự kiện)\n", "| Luật | Mức | " + " | ".join(f"`{r}`" for r in runs) + " |",
          "|---|---|" + "---|" * len(runs)]
    L += [f"| {r} | {s} | " + " | ".join(v.get(rid, "0") for rid in runs) + " |" for (r, s), v in sorted(rules.items())]
    return L


def section_b(recs_by, th, fig):
    pcal = th.get("prob_calibration") or {}
    L = ["\n## (b) Đường rủi ro–độ phủ của Jev (SHADOW)\n",
         "Độ tin cậy = p[choice] THÔ (`jev_eval.confidence`); chấp nhận khi p ≥ t. Độ phủ = tỷ lệ mốc chấp nhận; rủi ro = 1 − top-1 đúng nhãn ex-post "
         "trong mốc chấp nhận; ΔU = TB U(Jev) − U(hệ luật) trên mốc chấp nhận (Q_ACTION: `raw_portfolio`; Q_PORTFOLIO: phương án Jev chọn, "
         "không khả thi → hệ luật). 'Co nhiệt độ' dùng p' ∝ (p+ε)^(1/T) với "
         "ε, T trong `config/jev_thresholds_calibrated.yaml`: " + "; ".join(f"{k} ε={v['eps']:g}, T={v['T']:.4g}" for k, v in pcal.items()) +
         f". Trong mẫu < {OOS_FROM} ≤ ngoài mẫu. Mỗi ô: độ phủ / rủi ro / ΔU (n chấp nhận).\n"]
    fig_, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
    for j, (key, (qn, _)) in enumerate(Q.items()):
        for i, (_, shadow, _) in enumerate(PAIRS):
            recs = recs_by[shadow]
            ax = axes[j][i]
            L.append(f"\n### {shadow}, {qn}\n")
            for name, sub in split(recs).items():
                raw, cal = rc_items(sub, key), rc_items(sub, key, pcal.get(key))
                L += [f"\n{name} (n = {len(raw)})\n", "| t | Thô: phủ / rủi ro / ΔU (n) | Co nhiệt độ: phủ / rủi ro / ΔU (n) |", "|---|---|---|"]
                a, b = risk_coverage(raw, TS), risk_coverage(cal, TS)
                cell = lambda x: f"{pc(x[1])} / {pc(x[2])} / {sp(x[3])} ({x[4]})"
                L += [f"| {x[0]:.1f} | {cell(x)} | {cell(y)} |" for x, y in zip(a, b, strict=True)]
                for items, ls, tag in ((raw, "-", "thô"), (cal, "--", "co nhiệt độ")):
                    pts = [p for p in risk_coverage(items, TS_FINE) if p[1] is not None and p[2] is not None]
                    ax.plot([p[1] for p in pts], [p[2] for p in pts], ls, label=f"{name}, {tag}", marker=".", ms=3)
            ax.set_title(f"{shadow}: {qn}")
            ax.set_xlabel("Độ phủ (tỷ lệ mốc chấp nhận)")
            ax.set_ylabel("Rủi ro (1 − top-1 đúng)")
            ax.set_ylim(0, 1)
            ax.legend(fontsize=7)
    fig_.tight_layout()
    fig.parent.mkdir(exist_ok=True)
    fig_.savefig(fig, dpi=130)
    return L


def section_c(recs_by, th):
    L = ["\n## (c) Độ nhạy theo tham số d (Chow), Judge chạy lại offline\n",
         ("**Phân tích độ nhạy SAU khi xem số liệu, không dùng để chọn tham số.** θ_hi = 1 − d, θ_lo = min(θ_lo, d) (θ_lo gốc "
         f"{th['theta_lo']:g}); `jev_eval.simulate_decision` trên câu trả lời đã lưu. U = tiện ích thực hiện của quyết định cuối; ΔU = U − U(hệ luật).\n")]
    nocal = {k: v for k, v in th.items() if k != "prob_calibration"}
    for _, shadow, _ in PAIRS:
        for lab, t in (("không hiệu chỉnh xác suất", nocal), ("có hiệu chỉnh xác suất", th)):
            L += [f"\n### {shadow}, {lab}\n", "| d | " + " | ".join(f"{s}: PASS / U / U hệ luật / ΔU (n)" for s in ("Trong mẫu", "Ngoài mẫu")) + " |",
                  "|---|---|---|"]
            for d in D_GRID:
                cells = []
                for sub in split(recs_by[shadow]).values():
                    r, u, ur, n = d_sweep(sub, t, d)
                    cells.append(f"{pc(r)} / {sp(u)} / {sp(ur)} / {sp(None if u is None else u - ur)} ({n})")
                L.append(f"| {d:g} | " + " | ".join(cells) + " |")
    return L


def live_views(c, run_id):
    df = c.execute("SELECT * FROM model.views WHERE run_id = ? ORDER BY rebalance_date, model, ticker", [run_id]).df()
    out = {}
    for m, g in df[df["rebalance_date"] == df["rebalance_date"].max()].groupby("model"):
        g = g.reset_index(drop=True)
        out[m] = ViewSet(m, g["rebalance_date"].iloc[0].date(), g["ticker"].tolist(), g["q"].to_numpy(float),
                         g["omega"].fillna(np.inf).to_numpy(float), g["skill"].to_numpy(float), g["kept"].to_numpy(bool))
    return out


def section_d(c, asof_max, repeat):
    as_of = c.execute("SELECT max(date) FROM market.prices_daily WHERE date <= ?", [asof_max]).fetchone()[0]
    D.latest_date = lambda conn: as_of
    views = live_views(c, f"live_{as_of}")
    base = D.default_setup()
    view_model = "B4" if "B4" in views and views["B4"].as_of == as_of else "none"
    base = dataclasses.replace(base, view_model=view_model)
    b0 = D.build_bundle(c, base, views, today=as_of + timedelta(days=1))
    L = ["\n## (d) Độ nhạy 4 tham số điều chỉnh trên một phiên\n",
         f"Phiên {as_of} (ngày dữ liệu mới nhất ≤ {asof_max}); `default_setup()` hồ sơ Cân bằng, danh mục rỗng, vốn {base.capital:,.0f}; "
         f"view_model = `{view_model}` ({b0.view_note}); Jev OFF. Mỗi dòng đổi MỘT tham số, các tham số khác mặc định (`lever_defaults`: "
         + ", ".join(f"{k}={v:g}" for k, v in D.lever_defaults(base.profile).items()) + f"). Đi qua `rebind` + `evaluate`; thời gian = trung vị {repeat} lần "
         "(`time.perf_counter`, một tiến trình, máy hiện tại; không gồm dựng bundle ban đầu).\n",
         "| Tham số | Giá trị | ‖μ_BL − π‖ | Top-5 BALANCED | Quyết định (action / portfolio / source) | Luật mềm bật | Thời gian (ms) |", "|---|---|---|---|---|---|---|"]
    ok = b0.inp.ok
    for lev, vals in LEVERS.items():
        for v in vals:
            s = dataclasses.replace(base, **{lev: v})
            ts = []
            for _ in range(repeat):
                t0 = time.perf_counter()
                b = D.rebind(b0, base, s)
                cands, dec, _ = D.evaluate(b)
                ts.append(1000 * (time.perf_counter() - t0))
            bal = next(x for x in cands if x.name == "BALANCED")
            top = np.argsort(-bal.weights)[:5]
            soft = sorted({e.rule_id for e in dec.events if e.severity == "soft"})
            L.append(f"| {lev} | {v:g} | {np.linalg.norm((b.mu - b.inp.pi)[ok]):.5f} | "
                     + ", ".join(f"{b.ctx.tickers[i]} {100 * bal.weights[i]:.1f}%" for i in top)
                     + f" | {dec.action} / {dec.portfolio} / {dec.source} | {', '.join(soft) or '–'} | {statistics.median(ts):.1f} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default="p17")
    ap.add_argument("--asof-max", default="2026-11-23")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    db = a.db or str(engine.db_path())
    c = duckdb.connect(db, read_only=True)
    th, _ = load_thresholds()
    shadows = {s: f"jevS_{a.stamp}_{s}" for _, s, _ in PAIRS}
    runs = [*shadows.values(), *(f"jevE_{a.stamp}_{e}" for _, _, e in PAIRS), "baseline_20261208_0221", "proposed_20261208_0230"]
    recs_by = {s: load_records(c, rid) for s, rid in shadows.items()}
    fig = ROOT / "reports" / "figures" / "p17_risk_coverage.png"
    L = ["# Đánh giá DSS p17: phương án, rủi ro–độ phủ, tham số d, độ nhạy\n",
         (f"Sinh bởi `scripts/run_p17_dss_eval.py --stamp {a.stamp}` lúc {time.strftime('%Y-%m-%d %H:%M')} từ `{db}` (read_only). Không gọi Jev/VCI. "
         f"Run: {', '.join(f'`{r}`' for r in runs)}. Ngưỡng: `config/jev_thresholds_calibrated.yaml` (θ_hi={th['theta_hi']:g}, "
         f"θ_lo={th['theta_lo']:g}, θ_alert={th['theta_alert']:g}).\n"),
         *section_a(c, runs), *section_b(recs_by, th, fig), *section_c(recs_by, th), *section_d(c, a.asof_max, a.repeat),
         "\nHình: `reports/figures/p17_risk_coverage.png`.\n"]
    out = ROOT / "reports" / "p17-dss-eval.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
