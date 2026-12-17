"""So sánh kết quả khi bật ràng buộc khớp lệnh thực tế → reports/execution_report.md, reports/tables/execution_compare.csv.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_execution_compare.py [--workers 16] [--db PATH]

Chạy lại baseline (B0–B3, B5, R) và proposed (B4, R_B4) với `backtest.execution.enabled = true`, CÙNG ngày kết thúc với run gốc mới nhất,
trên BẢN SAO DB tạm (run thử không lẫn vào báo cáo chính); có huấn luyện lại mô hình như run gốc (dùng --workers để song song).
"""
import argparse
import copy
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import stats as S
from app.backtest.backtest import run_backtest
from app.config import ROOT, load_settings
from app.db import engine

GROUPS = {"baseline": ("app.models.views", "LSTMViews", "B3", ["B0", "B1", "B2", "B3", "B5", "R"]),
          "proposed": ("app.models.hypernet_lstm", "HypernetLSTMViews", "B4", ["B4", "R_B4"])}
SEED, M = 20261125, 4999


def _model(mod, cls):
    import importlib
    return getattr(importlib.import_module(mod), cls)


def perf(nav):
    """(lợi suất năm, Sharpe, MDD) từ NAV ngày, r_f = 0."""
    r = nav.pct_change().dropna()
    ann = float((nav.iloc[-1] / nav.iloc[0]) ** (252 / max(len(r), 1)) - 1)
    sh = float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if r.std(ddof=1) > 0 else float("nan")
    return ann, sh, float((1 - nav / nav.cummax()).max())


def main():
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", help="DuckDB nguồn (mặc định DB dự án; chỉ đọc qua bản sao)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    t0 = time.perf_counter()
    src_db = Path(a.db or engine.db_path())
    tmp = Path(tempfile.mkdtemp(prefix="exec_cmp_"))
    db = tmp / "exec.duckdb"
    shutil.copy2(src_db, db)
    conn = engine.get_conn(db)
    try:
        src = E.resolve_sources(conn)
        base = load_settings()
        s = copy.deepcopy(base)
        s["backtest"]["execution"] = {**(s["backtest"].get("execution") or {}), "enabled": True}
        rows, stats = [], {}
        for group, (mod, cls, m, strategies) in GROUPS.items():
            rid0 = src[m]
            end = conn.execute("SELECT max(date) FROM dss.backtest_results WHERE run_id = ?", [rid0]).fetchone()[0]
            rid1 = f"exec_{group}"
            run_backtest({m: _model(mod, cls)}, strategies=strategies, settings=s, run_id=rid1, conn=conn, end=str(end),
                              prefit_workers=a.workers)
            n0, n1 = E.load_nav(conn, [rid0])[0], E.load_nav(conn, [rid1])[0]
            c0 = conn.execute("SELECT strategy, SUM(cost) FROM dss.backtest_results WHERE run_id = ? GROUP BY 1", [rid0]).df().set_index("strategy").iloc[:, 0]
            c1 = conn.execute("SELECT strategy, SUM(cost) FROM dss.backtest_results WHERE run_id = ? GROUP BY 1", [rid1]).df().set_index("strategy").iloc[:, 0]
            for st in strategies:
                x = pd.concat([n0[st], n1[st]], axis=1, keys=["a", "b"]).dropna()
                a0, s0, d0 = perf(x["a"])
                a1, s1, d1 = perf(x["b"])
                r = x.pct_change().dropna()
                t = S.sharpe_diff_boot(r["b"].to_numpy(), r["a"].to_numpy(), M=M, seed=SEED)
                rows.append({"chiến lược": st, "run_gốc": rid0, "sharpe_gốc": s0, "sharpe_thực_tế": s1, "Δ_sharpe": s1 - s0, "p_boot": t["p"],
                             "lợi_suất_năm_gốc": a0, "lợi_suất_năm_thực_tế": a1, "mdd_gốc": d0, "mdd_thực_tế": d1,
                             "chi_phí_gốc_vnd": float(c0.get(st, np.nan)), "chi_phí_thực_tế_vnd": float(c1.get(st, np.nan)),
                             "ngày_cuối": str(x.index[-1].date())})
            stats[group] = json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = ?", [rid1]).fetchone()[0]).get("execution", {})
        df = pd.DataFrame(rows)
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
    out = ROOT / "reports"
    df.to_csv(out / "tables" / "execution_compare.csv", index=False, encoding="utf-8")
    (out / "execution_report.md").write_text(markdown(df, stats, src, time.perf_counter() - t0), encoding="utf-8")
    print(df[["chiến lược", "sharpe_gốc", "sharpe_thực_tế", "p_boot"]].to_string())


def markdown(df, stats, src, seconds):
    """Báo cáo markdown."""
    f = lambda v, nd=3: "–" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")
    pc = lambda v: "–" if pd.isna(v) else f"{100 * v:.2f}%".replace(".", ",")
    vnd = lambda v: "–" if pd.isna(v) else f"{v:,.0f}".replace(",", ".")
    cfg = next(iter(stats.values()), {})
    L = ["# Ràng buộc khớp lệnh thực tế (p10, A77)", "",
         (f"Sinh bởi `scripts/run_execution_compare.py` ngày {time.strftime('%Y-%m-%d')} ({seconds / 60:.1f} phút). Chạy lại baseline/proposed "
          f"(huấn luyện lại như run gốc `{src['B3']}`, `{src['B4']}`, cùng ngày kết thúc) trên bản sao DB tạm với: biên độ ±7% (|lợi suất phiên| ≥ "
          f"{pc(cfg.get('limit_trigger', 0.067))} → không mua mã trần / không bán mã sàn), mỗi lệnh ≤ {pc(cfg.get('adv_cap', 0.1))} khối lượng TB "
          f"20 phiên trước, trượt giá {f(cfg.get('base_bps', 5.0), 1)} bps + σ20·√(cổ phiếu/ADV20). Kiểm định LW bootstrap M = {M}, seed {SEED}."), "",
         "| Chiến lược | Sharpe gốc | Sharpe thực tế | Δ | p | Lợi suất năm gốc → thực tế | MDD gốc → thực tế | Chi phí gốc → thực tế (đồng) |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r['chiến lược']} | {f(r.sharpe_gốc)} | {f(r.sharpe_thực_tế)} | {f(r.Δ_sharpe)} | {f(r.p_boot, 4)} | "
                 f"{pc(r.lợi_suất_năm_gốc)} → {pc(r.lợi_suất_năm_thực_tế)} | {pc(r.mdd_gốc)} → {pc(r.mdd_thực_tế)} | "
                 f"{vnd(r.chi_phí_gốc_vnd)} → {vnd(r.chi_phí_thực_tế_vnd)} |")
    L += ["", "Số lệnh bị ảnh hưởng (cộng mọi chiến lược của run):", ""]
    for g, st in stats.items():
        L.append(f"- {g}: chặn mua chạm trần {st.get('blocked_ceiling', '–')}, chặn bán chạm sàn {st.get('blocked_floor', '–')}, "
                 f"cắt theo ADV {st.get('capped_adv', '–')}.")
    worst = df.loc[df["Δ_sharpe"].idxmin()]
    L += ["", f"Ảnh hưởng lớn nhất ở {worst['chiến lược']} (Δ Sharpe {f(worst.Δ_sharpe)}). Thứ hạng giữa các chiến lược "
          + ("không đổi" if list(df.sort_values("sharpe_gốc")["chiến lược"]) == list(df.sort_values("sharpe_thực_tế")["chiến lược"]) else "có thay đổi")
          + " so với bản gốc. Tham số trượt giá là giả định (A77), chưa hiệu chỉnh trên dữ liệu khớp lệnh thật."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
