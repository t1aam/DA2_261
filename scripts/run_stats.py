"""Kiểm định thống kê trên NAV ngày của run thật (không gọi Jev, chỉ tính toán) → reports/stats_report.md + sheet `stats`.

    PYTHONPATH=. python scripts/run_stats.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import stats as S
from app.config import load_settings
from app.db import engine

PAIRS = [("R_B4", "R"), ("R", "B3"), ("B4", "B3"), ("R_B4", "B0"), ("R_B4", "B5"),
         ("B3", "B2"), ("R_B4", "B4")]
JEV_PAIRS = [("J", "R"), ("J_B4", "R_B4")]
MV_PAIRS = [("J", "MV_ALWAYS"), ("J_B4", "MV_ALWAYS_B4"), ("J", "R_HOLD2MV"), ("J_B4", "R_HOLD2MV_B4"),
            ("MV_ALWAYS", "R"), ("MV_ALWAYS_B4", "R_B4")]
ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "R", "R_B4", "J", "J_B4"]
BASE_ORDER = ORDER[:9]
OOS_START = "2022-01-01"
ANN, SEED, M, B = 252, 20261114, 4999, 5000
OUT = Path(__file__).resolve().parents[1] / "reports"


def main():
    """Điểm vào: chạy kiểm định thống kê và ghi báo cáo."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline-run", help="mặc định: run baseline_* mới nhất có B3")
    ap.add_argument("--proposed-run", help="mặc định: run proposed_* mới nhất có B4")
    ap.add_argument("--exp-run", help="mặc định: run exp_* mới nhất trong dss.experiment_results")
    ap.add_argument("--jev-run", help="run_id jevE_*_J (mặc định mới nhất)")
    ap.add_argument("--jev-b4-run", help="run_id jevE_*_J_B4 (mặc định mới nhất)")
    ap.add_argument("--override", nargs="*", default=[], metavar="STRAT=RUN",
                    help="lấy NAV của chiến lược STRAT từ run RUN (vd. R=r2_20261210_b sau khi đổi hệ luật bằng replay)")
    a = ap.parse_args()
    conn = engine.get_conn(read_only=True)
    src = E.resolve_sources(conn, a.baseline_run, a.proposed_run)
    exp_run = a.exp_run or E.latest_run(conn, "exp_", table="experiment_results")
    jev = [a.jev_run or E.latest_run(conn, "jevE_", "J"), a.jev_b4_run or E.latest_run(conn, "jevE_", "J_B4")]
    over = dict(o.split("=", 1) for o in a.override)
    RUNS = (src["B3"], src["B4"], *jev)
    nav = E.load_nav(conn, RUNS)[0]
    nav = nav.loc[:, ~nav.columns.duplicated()]
    for s, rid in over.items():
        nav[s] = E.load_nav(conn, [rid])[0][s]
    nav = nav[ORDER]
    RUNS = (*RUNS, *(f"{rid} ({s})" for s, rid in over.items()))
    mv_run = conn.execute("SELECT max(run_id) FROM dss.experiment_results WHERE kind = 'minvar_nav'").fetchone()[0]
    mv_nav = {k: json.loads(m) for k, m in conn.execute("SELECT strategy, metrics FROM dss.experiment_results WHERE run_id = ? AND "
                                                        "kind = 'minvar_nav'", [mv_run]).fetchall()}
    nav = nav.join(pd.DataFrame({k: pd.Series(v["nav"], index=pd.to_datetime(v["date"])) for k, v in mv_nav.items()}))
    ret = nav.pct_change().dropna()
    n_days = len(ret)
    cell_srs = [json.loads(m)["sharpe"] / np.sqrt(ANN) for (m,) in conn.execute(
        "SELECT metrics FROM dss.experiment_results WHERE run_id = ? AND kind = 'cell' AND cell <> 'base'", [exp_run]).fetchall()]
    trial_srs = np.array([S._sr(ret[s].to_numpy()) for s in ORDER] + cell_srs)
    n_cell = len(cell_srs)
    base_srs = trial_srs[:len(BASE_ORDER)]
    ci_rows, lw_rows = [], []
    for s in ORDER:
        r = ret[s].to_numpy()
        lo, hi, b = S.sharpe_ci_bootstrap(r, B=B, seed=SEED)
        d, d8 = S.dsr(r, trial_srs), S.dsr(r, base_srs)
        ci_rows.append({"strategy": s, "sharpe": S._sr(r) * np.sqrt(ANN), "ci_lo": lo * np.sqrt(ANN), "ci_hi": hi * np.sqrt(ANN),
                        "block": b, "psr0": S.psr(r), "dsr": d["dsr"], "sr0_annual": d["sr0"] * np.sqrt(ANN), "n_trials": d["n_trials"],
                        "dsr_n8": d8["dsr"], "sr0_n8_annual": d8["sr0"] * np.sqrt(ANN)})
    oos = ret.index >= OOS_START
    jobs = [("toàn kỳ", ret, p) for p in PAIRS + JEV_PAIRS + MV_PAIRS] + [("ngoài mẫu", ret[oos], p) for p in JEV_PAIRS + MV_PAIRS]
    for per, rr, (a_, b_) in jobs:
        x, y = rr[a_].to_numpy(), rr[b_].to_numpy()
        res = S.sharpe_diff_boot(x, y, M=M, seed=SEED)
        lw_rows.append({"period": per, "n_days": len(x), "pair": f"{a_} vs {b_}", "sharpe_a": res["sr1"] * np.sqrt(ANN), "sharpe_b": res["sr2"] * np.sqrt(ANN),
                        "delta_annual": res["delta"] * np.sqrt(ANN), "se_annual": res["se"] * np.sqrt(ANN), "block": res["b"],
                        "p_boot": res["p"], "p_hac": res["p_hac"]})
    ci, lw = pd.DataFrame(ci_rows), pd.DataFrame(lw_rows)
    sheet = pd.concat([ci.assign(table="sharpe_ci_dsr"), lw.assign(table="lw_pairs")], ignore_index=True)
    xl = OUT / "tables" / "metrics.xlsx"
    with pd.ExcelWriter(xl, engine="openpyxl", mode="a", if_sheet_exists="replace") as xw:
        sheet.to_excel(xw, sheet_name="stats", index=False)
    (OUT / "stats_report.md").write_text(report(ci, lw, n_days, n_cell, nav.index[0], nav.index[-1], RUNS, exp_run, int(oos.sum())), encoding="utf-8")
    print(ci.round(3).to_string(), lw.round(4).to_string(), sep="\n")


def report(ci, lw, n_days, n_cell, d0, d1, runs, exp_run, n_oos):
    """Dựng báo cáo markdown kiểm định thống kê."""
    f = lambda v: f"{v:.3f}".replace(".", ",")
    p = lambda v: f"{v:.4f}".replace(".", ",")
    L = ["# Kiểm định thống kê (Ledoit–Wolf, CI Sharpe, Deflated Sharpe)", "",
         (f"Nguồn: NAV ngày của `{'`, `'.join(runs)}` (`dss.backtest_results`), {n_days} lợi suất ngày "
          f"({d0.date()} → {d1.date()}), r_f = 0, Sharpe năm hoá × √{ANN}. Seed {SEED}; bootstrap LW M = {M}, CI B = {B}. "
          "Công thức: `research/stats-tests.md`; mã: `app/backtest/stats.py`; script: `scripts/run_stats.py`; giả định A45–A48."), "",
         "## 1. Khoảng tin cậy 95% của Sharpe (stationary bootstrap) và Deflated Sharpe", "",
         f"| Chiến lược | Sharpe | CI 95% | b khối | PSR(0) | DSR (N = {int(ci.n_trials.iloc[0])}) | SR₀ (N = {int(ci.n_trials.iloc[0])}) | DSR (N = {len(BASE_ORDER)}) | SR₀ (N = {len(BASE_ORDER)}) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ci.iterrows():
        L.append(f"| {r.strategy} | {f(r.sharpe)} | [{f(r.ci_lo)}; {f(r.ci_hi)}] | {r.block:.1f} | {p(r.psr0)} | {p(r.dsr)} | {f(r.sr0_annual)} | "
                 f"{p(r.dsr_n8)} | {f(r.sr0_n8_annual)} |")
    n = int(ci.n_trials.iloc[0])
    L += ["", (f"N = {n} cấu hình đã thử = {len(BASE_ORDER)} chiến lược gốc + {n_cell} ô thực nghiệm của `{exp_run}` (15 ô không phải ô 'base' × 4 chiến lược "
               "B3/R/B4/R_B4; ô 'base' trùng chiến lược gốc nên không đếm hai lần) + 2 chiến lược DSS-Jev (J, J_B4; trước khi thêm J/J_B4 là N = "
               f"{n - 2}). V[SR] = phương sai (ddof=1) của N Sharpe theo ngày. "
               f"Ngưỡng thường dùng DSR ≥ 0,95. Cột N = {len(BASE_ORDER)} chỉ tính {len(BASE_ORDER)} chiến lược gốc; N lớn coi mọi ô là độc lập. Các ô tương quan mạnh (cùng view, cùng dữ liệu) "
               f"nên N hiệu dụng nằm giữa {len(BASE_ORDER)} và {n}, chưa ước lượng; hai cách đếm cho DSR gần nhau vì V[SR] giữa các ô nhỏ (xem SR₀ hai cột). "
               "Định nghĩa Sharpe: mọi bảng dùng lợi suất ngày pct_change của NAV, r_f = 0, trung bình/độ lệch chuẩn ddof = 1, × √252 — "
               "trùng `metrics.performance`; 60 Sharpe của các ô lấy từ `dss.experiment_results` (không lưu chuỗi ngày) cùng định nghĩa "
               "ấy (cùng `metrics.performance`), chia √252 để về theo ngày. Riêng Sharpe trong bảng LW dùng moment chia T (ddof = 0), "
               f"lệch ≈ 0,02% so với ddof = 1 ở T = {n_days}. Cột N = {len(BASE_ORDER)} không gồm J và J_B4."), "",
          "## 2. Kiểm định Ledoit–Wolf: Sharpe hai chiến lược có khác nhau?", "",
          (f"p chính = bootstrap khối vòng studentized; p HAC để đối chiếu. Δ = Sharpe(A) − Sharpe(B), năm hoá. 'ngoài mẫu' = từ {OOS_START} "
           f"({n_oos} ngày), đoạn θ của Jev chưa nhìn (θ hiệu chỉnh trên ≤ 2021-12-31); đoạn trong mẫu không dùng để kết luận về Jev."), "",
          "| Đoạn | Cặp | Sharpe A | Sharpe B | Δ | se(Δ) | b | p bootstrap | p HAC |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in lw.iterrows():
        L.append(f"| {r.period} | {r.pair} | {f(r.sharpe_a)} | {f(r.sharpe_b)} | {f(r.delta_annual)} | {f(r.se_annual)} | {int(r.block)} | "
                 f"{p(r.p_boot)} | {p(r.p_hac)} |")
    L += ["", "## 3. Đọc kết quả", ""]
    lw = lw.assign(pair=lw.period + ": " + lw.pair)
    sig = lw[lw.p_boot < 0.05]
    if sig.empty:
        L.append("- **Không cặp nào có khác biệt Sharpe có ý nghĩa ở mức 5% (p bootstrap ≥ 0,05).** Chênh lệch Sharpe quan sát giữa các "
                 "chiến lược nằm trong phạm vi nhiễu mẫu; không thể khẳng định chiến lược nào hơn.")
    else:
        L.append("- Có ý nghĩa ở 5% (p bootstrap < 0,05): " + "; ".join(f"{r.pair} (Δ = {f(r.delta_annual)}, p = {p(r.p_boot)})"
                                                                     for _, r in sig.iterrows()) + ". Các cặp còn lại không có ý nghĩa.")
    ok = ci[ci.dsr >= 0.95]
    L.append("- Deflated Sharpe ≥ 0,95: " + (", ".join(ok.strategy) if len(ok) else "**không chiến lược nào**")
             + f" (với N = {n}; DSR phạt việc chọn lựa nhiều cấu hình, và N thô coi các ô là độc lập nên có thể phạt quá tay).")
    capped = lw[lw.block >= 10]
    if len(capped):
        L.append("- Độ dài khối LW chạm trần 10 ở: " + ", ".join(capped.pair) + " — b theo Politis–White có thể lớn hơn; cả p bootstrap và p HAC đều không có ý nghĩa.")
    L.append("- CI của Sharpe rộng (xem bảng 1) nên thứ hạng Sharpe giữa các chiến lược không đủ chắc để kết luận. "
             "MV_ALWAYS / R_HOLD2MV (p8-minvar): NAV từ `experiments.run_minvar` (run exp_* mới nhất có `minvar_nav`, replay view đã lưu, `MockJev` luôn chọn MIN_VAR qua Judge/luật cứng/lệnh lô/phí; không gọi Jev thật), không tính vào N thử của DSR. "
             "Mọi kiểm định chung một giả định lợi suất dừng; không hiệu chỉnh đa kiểm định giữa các cặp (7 cặp toàn kỳ + 2 cặp Jev + 6 cặp MIN_VAR của p8, mỗi cặp ở 1–2 đoạn, do orchestrator chọn trước khi chạy kiểm định). "
             + ("Rổ VN30 theo từng thời kỳ (A63/A65) nên đã giảm thiên lệch sống sót; so sánh với rổ hiện hành ở `reports/midterm_report.md` (f)."
                if load_settings()["backtest"].get("universe") == "historical"
                else "Rổ VN30 hiện hành → thiên lệch sống sót (A32) ảnh hưởng mọi chiến lược như nhau."))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
