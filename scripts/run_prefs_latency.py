"""Đo độ trễ what-if khi người dùng nhập sở thích trên CSDL thật, chỉ đọc → `runs/prefs_latency_<giờ>/`.

    PYTHONPATH=. python scripts/run_prefs_latency.py [--db PATH] [--n 200] [--warmup 20]

Mỗi kịch bản đo một lần what-if đầy đủ như trang Thiết lập/Khuyến nghị: `rebind` (không đọc DB) + `evaluate` (sinh phương án + hệ luật),
hoặc `evaluate_user` (đánh giá phương án người dùng, kèm bản chiếu Euclid khi vi phạm luật cứng). Không gọi Jev, không ghi DB.
"""
import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from app.db.engine import get_conn
from app.ui import data as D

ROOT = Path(__file__).resolve().parents[1]


def timed(fn, n, warmup):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append(1000 * (time.perf_counter() - t0))
    a = np.asarray(out)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "max": float(a.max()), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="đường dẫn DuckDB (mặc định data/dss_vn30.duckdb)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    a = ap.parse_args()
    conn = get_conn(a.db, read_only=True)
    base = D.default_setup()
    b0 = D.build_bundle(conn, base, D.load_live_views(conn)[1])
    _, d0, _ = D.evaluate(b0)
    t, w = b0.ctx.tickers, np.asarray(d0.weights, float)
    ok = [x for x in t if x not in b0.ctx.bad_quality | b0.ctx.non_members]
    top = t[int(np.argmax(w))]
    zero = next(x for x in ok if w[t.index(x)] < 1e-6)
    hi = round(float(w.max()) / 2, 4)
    bounds = tuple(sorted([(top, None, hi), (zero, 0.05, None)]))
    v1, v2 = sorted(ok)[:2]
    views = ((v1, 0.02, 0.6), (v2, -0.01, 0.4))
    s_lam = replace(base, risk_lambda=base.risk_lambda + 1)
    s_bnd = replace(s_lam, bounds=bounds)
    s_view = replace(s_lam, user_views=views)
    s_both = replace(s_lam, bounds=bounds, user_views=views)
    b_both = D.rebind(b0, base, s_both)
    system = next(c for c in D.evaluate(b_both)[0] if c.name == D.evaluate(b_both)[1].portfolio)
    feas = {x: float(v) for x, v in zip(t, system.weights, strict=True) if v > 1e-9}
    infeas = {top: 0.6, zero: 0.4}
    cases = {
        "whatif_no_prefs": lambda: D.evaluate(D.rebind(b0, base, s_lam)),
        "whatif_bounds": lambda: D.evaluate(D.rebind(b0, base, s_bnd)),
        "whatif_user_views": lambda: D.evaluate(D.rebind(b0, base, s_view)),
        "whatif_bounds_and_views": lambda: D.evaluate(D.rebind(b0, base, s_both)),
        "user_eval_feasible": lambda: D.evaluate_user(b_both, feas, system),
        "user_eval_infeasible_projection": lambda: D.evaluate_user(b_both, infeas, system),
    }
    ev_inf = D.evaluate_user(b_both, infeas, system)
    res = {k: timed(f, a.n, a.warmup) for k, f in cases.items()}
    meta = {"as_of": str(b0.ctx.as_of), "n_tickers": len(t), "bounds": bounds, "user_views": views, "infeasible_input": infeas,
            "infeasible_hard_rules": sorted({e.rule_id for e in ev_inf.hard}), "projection_found": ev_inf.projected is not None,
            "python": platform.python_version(), "machine": platform.platform(), "processor": platform.processor()}
    out = ROOT / "runs" / f"prefs_latency_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"meta": meta, "ms": res}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, default=str))
    for k, v in res.items():
        print(f"{k:34s} p50 {v['p50']:7.2f}  p95 {v['p95']:7.2f}  max {v['max']:7.2f} ms")
    print("->", out)


if __name__ == "__main__":
    main()
