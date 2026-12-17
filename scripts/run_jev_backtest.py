"""Backtest Jev thật (TỐN TIỀN, chặn bởi JEV_BUDGET_USD + trần số request) — chỉ chạy khi người dùng cho phép; bọc `caffeinate -is`,
log `runs/jev_backtest.log`. Replay view đã lưu (không huấn luyện lại). Các giai đoạn, chạy lần lượt cùng một --stamp:

    PYTHONPATH=. python scripts/run_jev_backtest.py --stage shadow    --stamp S [--end 2018-04-30]   # R, R_B4 với jev SHADOW
    PYTHONPATH=. python scripts/run_jev_backtest.py --stage calibrate --stamp S                      # θ + hiệu chỉnh xác suất từ SHADOW ≤ 2021 → config/jev_thresholds_calibrated.yaml
    PYTHONPATH=. python scripts/run_jev_backtest.py --stage enforce   --stamp S                      # DSS-Jev (J, J_B4) với θ đã hiệu chỉnh
    PYTHONPATH=. python scripts/run_jev_backtest.py --stage report    --stamp S                      # calibration_report.md, hình, xlsx, md
    PYTHONPATH=. python scripts/run_jev_backtest.py --stage shadow --stamp p9fs --questions v2 --models B3   # few-shot v2, chỉ B3
    # v4: thêm --questions v4 cho cả bốn giai đoạn; calibrate ghi config/jev_thresholds_v4.yaml, report ghi reports/jev_v4_report.md
    PYTHONPATH=. python scripts/run_jev_backtest.py --stage compare   --stamp p9fs --base-stamp p8          # reports/fewshot_report.md
"""
import argparse
import logging
import os
import sys
import time

from app.backtest import experiments as E
from app.backtest import jev_backtest as JB
from app.backtest import jev_eval as JE
from app.config import load_env
from app.db import engine
from app.dss.monitoring.jev_client import ENV_BUDGET, ENV_KEY, JevClient

log = logging.getLogger("jev_backtest")


def preflight(conn, settings, cap, n_est):
    """Dừng nếu thiếu khoá/ngân sách (nếu không mọi mốc sẽ lặng lẽ rơi về hệ luật); in ước tính request. Không in khoá."""
    if not os.environ.get(ENV_KEY):
        sys.exit(f"thiếu {ENV_KEY} (không chạy Jev thật)")
    try:
        budget = float(os.environ[ENV_BUDGET])
    except (KeyError, ValueError):
        sys.exit(f"thiếu/sai {ENV_BUDGET}: client sẽ chặn mọi lời gọi")
    spent = conn.execute("SELECT COALESCE(SUM(usd), 0) FROM dss.jev_calls WHERE NOT cache_hit").fetchone()[0]
    done = conn.execute("SELECT COUNT(*) FROM dss.jev_calls WHERE NOT cache_hit AND status = 'OK'").fetchone()[0]
    cap.real = done
    log.info("ước tính %d request (chưa kể hỏi lại + cache); đã dùng %d request / $%.4f; ngân sách $%.4f; trần %d request tổng",
             n_est, done, spent, budget, cap.max)


def run_pairs(conn, kind, names, settings, client, stamp, views, end):
    """Chạy các cặp (mô hình, chiến lược) cho kiểu `kind` và trả run_id theo cặp."""
    out = {}
    for model, shadow, enforce in names:
        strat = shadow if kind == "S" else enforce
        run_id = f"jev{kind}_{stamp}_{strat}"
        t0 = time.time()
        res = JB.run_strategy(conn, strat, model, views[model], settings, client, run_id, end=end)
        recs = JB.build_records(conn, run_id, strat, model, res, views, settings)
        JB.save_records(conn, run_id, recs)
        ops = JB.call_stats(conn, run_id, len(recs))
        JB.store_jev_metrics(conn, run_id, strat, JB.split_metrics(recs, cal=settings["jev"]["thresholds"].get("prob_calibration"),
                                                                   v4=settings["jev"]["questions_version"] == "v4"), ops)
        out[strat] = (run_id, res, recs)
        log.info("%s xong %.0fs: %d mốc, request thật %d, cache hit %d, thất bại %d, $%.5f, vi phạm luật cứng %d", run_id, time.time() - t0,
                 len(recs), ops["requests_real"], ops["requests_cache_hit"], ops["requests_failed"], ops["usd_total"],
                 res.metrics[strat]["operations"]["hard_violations"])
    return out


def main():
    """Điểm vào dòng lệnh của backtest Jev."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("shadow", "calibrate", "enforce", "report", "compare"))
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--end", help="ngày cuối (thử ngắn)")
    ap.add_argument("--max-requests", type=int, default=600, help="trần số request Jev thật tổng (kể cả đã chạy trước)")
    ap.add_argument("--questions", help="phiên bản bộ câu hỏi (mặc định theo settings; v2 = few-shot mốc tương tự)")
    ap.add_argument("--models", nargs="+", choices=("B3", "B4"), default=["B3", "B4"], help="chỉ chạy các mô hình này (tiết kiệm request)")
    ap.add_argument("--base-stamp", default="p8", help="stage compare: stamp của run v1 để so sánh")
    ap.add_argument("--db")
    ap.add_argument("--baseline-run", help="run_id baseline_* nguồn view B3 (mặc định: mới nhất có B3)")
    ap.add_argument("--proposed-run", help="run_id proposed_* nguồn view B4 (mặc định: mới nhất có B4)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    load_env()
    conn = engine.get_conn(a.db)
    sources = E.resolve_sources(conn, a.baseline_run, a.proposed_run)
    views = {m: E.load_views(conn, rid, m) for m, rid in sources.items()}
    pairs = tuple(p for p in JB.PAIRS if p[0] in a.models)
    n_est = len(pairs) * len(views["B3"])
    if a.stage == "compare":
        from app.backtest import jev_report as JR
        log.info("so sánh few-shot → %s", JR.build_fewshot(conn, a.stamp, a.base_stamp, a.models[0]))
        return
    if a.stage == "shadow":
        s = JB.jev_settings(questions_version=a.questions)
        cap = JB.CappedClient(JevClient(conn, s), a.max_requests)
        preflight(conn, s, cap, n_est)
        res = run_pairs(conn, "S", pairs, s, cap, a.stamp, views, a.end)
        for strat, (rid, r, _) in res.items():
            src = sources["B3" if strat == "R_shadow" else "B4"]
            base = "R" if strat == "R_shadow" else "R_B4"
            nav, _, _ = E.load_nav(conn, [src])
            extra = len(r.nav[strat].index.difference(nav[base].index))
            log.info("%s: sai số tương đối NAV so với %s của run gốc %s = %.2e (trên ngày chung; %d phiên chỉ có ở run SHADOW)",
                     strat, base, src, E.max_rel_diff(r.nav[strat], nav[base]), extra)
    elif a.stage == "calibrate" and a.questions == "v4":
        ids = [f"jevS_{a.stamp}_{shadow}" for _, shadow, _ in JB.PAIRS]
        recs = [r for rid in ids for r in JB.load_records(conn, rid)]
        cal = JE.calibrate_trade(recs)
        path = JB.write_thresholds_v4(cal, {"stamp": a.stamp, "run_ids": ids, "source_runs": sources, "to": JB.CAL_END})
        log.info("v4: θ %s, bin %s, năng lực %s, ràng buộc độ phủ ≥ 30%% %s → %s", cal["thresholds"], cal["v4_bins"], cal["competence"],
                 cal["constraint_met"], path)
    elif a.stage == "calibrate":
        recs, ids = [], []
        for _, shadow, _ in JB.PAIRS:
            rid = f"jevS_{a.stamp}_{shadow}"
            ids.append(rid)
            recs += [r for r in JB.load_records(conn, rid) if r["in_sample"]]
        if not recs:
            sys.exit("không có bản ghi SHADOW trong mẫu: chạy --stage shadow trước")
        th0 = JB.jev_settings()["jev"]["thresholds"]
        pc = JB.fit_prob_calibration(recs)
        cal = JE.calibrate(recs, {**th0, "prob_calibration": pc} if pc else th0)
        path = JB.write_thresholds(cal, {"stamp": a.stamp, "run_ids": ids, "source_runs": sources, "from": min(r["date"] for r in recs),
                                         "to": JB.CAL_END})
        log.info("θ đã hiệu chỉnh %s, hiệu chỉnh xác suất %s → %s (ràng buộc INCONCLUSIVE ≤ 25%% %s)", cal["thresholds"], pc, path,
                 cal["constraint_met"])
    elif a.stage == "enforce":
        th, _ = JB.load_thresholds_v4() if a.questions == "v4" else JB.load_thresholds()
        s = JB.jev_settings(th, a.questions)
        cap = JB.CappedClient(JevClient(conn, s), a.max_requests)
        preflight(conn, s, cap, n_est)
        run_pairs(conn, "E", pairs, s, cap, a.stamp, views, a.end)
    elif a.questions == "v4":
        from app.backtest import jev_v4_report as JV4
        th, cal = JB.load_thresholds_v4()
        log.info("báo cáo v4 → %s", JV4.build(conn, a.stamp, th, cal))
    else:
        from app.backtest import jev_report as JR
        res = JR.build(conn, a.stamp)
        log.info("báo cáo %s; sheet cập nhật %s", res["report"], JR.update_workbook(conn))
        JR.update_markdown(conn)


if __name__ == "__main__":
    main()
