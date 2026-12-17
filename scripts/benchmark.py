"""Đo hiệu năng các thành phần quyết định: p50/p95/mean theo ms, cProfile cho đường UI và decide_session.

Chạy: PYTHONPATH=. ~/.venvs/dss_vn30/bin/python scripts/benchmark.py [--reps 30] [--warmup 3] [--no-ui]
Dữ liệu tổng hợp hạt giống cố định (tests.test_p2core_integration.world); UI dùng BẢN SAO tạm của data/ui_dev_copy.duckdb
(run_recommendation ghi DB nên không đo trực tiếp trên file gốc; không đụng data/dss_vn30.duckdb). MockJev, không mạng.
"""
import argparse
import cProfile
import io
import json
import platform
import pstats
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_fast_path import make_problem
from test_p2core_integration import cfg_for, make_answers, world

from app.db import engine, migrate
from app.dss import session
from app.dss.monitoring.jev_client import MockJev
from app.dss.optimization.candidates import generate_candidates
from app.dss.optimization.cla import cla
from app.dss.optimization.fast_path import bl_closed_form, fast_long_only
from app.dss.optimization.qp import solve_qp
from app.dss.rules.engine import apply_hard_rules, soft_warnings

UI_DB = ROOT / "data" / "ui_dev_copy.duckdb"


def timeit(fn, reps, warmup):
    """Thời gian trung bình của `fn` qua `reps` lần (sau `warmup` lần khởi động)."""
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        t.append((time.perf_counter() - a) * 1e3)
    t = np.array(t)
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)), "mean_ms": float(t.mean()), "reps": reps}


def top(profiler, n=15):
    """Bảng `n` hàm tốn thời gian nhất của profiler."""
    s = io.StringIO()
    pstats.Stats(profiler, stream=s).sort_stats("cumulative").print_stats(n)
    rows = [{"func": f"{Path(f).name}:{ln}({fn})", "ncalls": nc, "cumtime_s": ct}
            for (f, ln, fn), (_, nc, _, ct, _) in pstats.Stats(profiler).stats.items()]
    return sorted(rows, key=lambda r: -r["cumtime_s"])[:n]


def main():
    """Điểm vào: chạy benchmark và ghi báo cáo."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-ui", action="store_true")
    a = ap.parse_args()
    reps, wu = a.reps, a.warmup
    res, prof = {}, {}

    rng = np.random.default_rng(0)
    mu, S, wm = make_problem(rng, 30)
    n = 30
    pi, q, om = rng.normal(0.005, 0.01, n), rng.normal(0.01, 0.02, n), np.full(n, 1e-4)
    res["fast_path_bl_closed_form"] = timeit(lambda: bl_closed_form(pi, S, 0.025, q, om), reps, wu)
    res["fast_path_fast_long_only"] = timeit(lambda: fast_long_only(mu, S, 0.33, wm), reps, wu)
    def _bl_lo():
        m, sg = bl_closed_form(pi, S, 0.025, q, om)
        return fast_long_only(m, sg, 0.33, wm)
    res["fast_path_bl+long_only"] = timeit(_bl_lo, reps, wu)
    res["cla"] = timeit(lambda: cla(mu, S, wm), reps, wu)
    res["qp_cvxpy"] = timeit(lambda: solve_qp(mu, S, 0.33, wm), max(reps // 3, 5), wu)

    ctx, mu_bl, sig_bl, pi_w = world()
    cfg = cfg_for("OFF")
    hist = np.random.default_rng(1).normal(0.005, 0.03, (250, len(ctx.tickers)))
    res["candidates"] = timeit(lambda: generate_candidates(ctx, mu_bl, sig_bl, pi_w, hist, settings=cfg["settings"]), reps, wu)
    cands = generate_candidates(ctx, mu_bl, sig_bl, pi_w, hist, settings=cfg["settings"])
    res["rules_engine"] = timeit(lambda: (apply_hard_rules(cands, ctx, cfg), soft_warnings(cands, ctx, cfg)), reps, wu)

    tmp = Path(tempfile.mkdtemp())
    conn = engine.get_conn(tmp / "bench.duckdb")
    migrate.migrate(conn)
    mock = MockJev(lambda s, qs: make_answers(s, qs))
    cfg_e = cfg_for("ENFORCE")

    def decide():
        return session.decide_session(ctx, mu_bl, sig_bl, pi_w, mock, hist, run_id="bench", cfg=cfg_e, conn=conn)
    res["decide_session_mock"] = timeit(decide, reps, wu)
    p = cProfile.Profile()
    p.runcall(decide)
    prof["decide_session"] = top(p)
    engine.close()

    if not a.no_ui:
        from app.ui import data as D
        ui_db = tmp / "ui.duckdb"
        shutil.copy(UI_DB, ui_db)
        conn = engine.get_conn(ui_db)
        setup = D.default_setup()
        _, views = D.load_live_views(conn)
        res["ui_build_bundle"] = timeit(lambda: D.build_bundle(conn, setup, views), max(reps // 3, 5), 1)
        b = D.build_bundle(conn, setup, views)
        res["ui_run_recommendation"] = timeit(lambda: D.run_recommendation(conn, b), max(reps // 3, 5), 1)
        p = cProfile.Profile()
        p.runcall(lambda: D.run_recommendation(conn, D.build_bundle(conn, setup, views)))
        prof["ui_recommendation(build_bundle+run_recommendation)"] = top(p)
        engine.close()
    shutil.rmtree(tmp, ignore_errors=True)

    print(f"{'bước':34s} {'p50 ms':>9s} {'p95 ms':>9s} {'mean ms':>9s}")
    for k, v in res.items():
        print(f"{k:34s} {v['p50_ms']:9.2f} {v['p95_ms']:9.2f} {v['mean_ms']:9.2f}")
    for k, rows in prof.items():
        print(f"\ncProfile top cumtime: {k}")
        for r in rows:
            print(f"  {r['cumtime_s']:8.4f}s {r['ncalls']:7d}  {r['func']}")
    out = ROOT / "runs" / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"machine": platform.platform(), "python": platform.python_version(), "reps": reps,
                               "warmup": wu, "results": res, "cprofile": prof}, indent=1, ensure_ascii=False))
    print("\nghi", out)


if __name__ == "__main__":
    main()
