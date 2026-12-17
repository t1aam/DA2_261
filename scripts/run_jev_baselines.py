"""Sinh reports/jev_baselines.md: mốc so sánh top-1 của Jev và trần độ tin cậy sau hiệu chỉnh.

    PYTHONPATH=. python scripts/run_jev_baselines.py [--stamp p11] [--db data/dss_vn30.duckdb]

Chỉ đọc DuckDB (read_only) và config/jev_thresholds_calibrated.yaml; không gọi Jev.
"""
import argparse
import time

import duckdb

from app.backtest import jev_baselines as JBL
from app.backtest.jev_backtest import PAIRS, load_thresholds
from app.config import ROOT
from app.db import engine

NAMES = {"R_shadow": "DSS-Jev (B3)", "R_B4_shadow": "DSS-Jev (B4)", "gộp": "Gộp hai chiến lược"}


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def num(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def render(out, stamp, db):
    cols = [s for s in out]
    p = {s: out[s]["portfolio"] for s in cols}
    a = {s: out[s]["action"] for s in cols}
    c = out["gộp"]["ceiling"]
    head = "| Chỉ số | " + " | ".join(NAMES.get(s, s) for s in cols) + " |\n|---|" + "---|" * len(cols)
    row = lambda name, f: f"| {name} | " + " | ".join(f(s) for s in cols) + " |"
    md = ["# Mốc so sánh chất lượng câu trả lời Jev (p13)\n",
          (f"Sinh bởi `scripts/run_jev_baselines.py --stamp {stamp}` ngày {time.strftime('%Y-%m-%d %H:%M')} từ `{db}` (read_only): "
          f"`dss.jev_eval` của run SHADOW `jevS_{stamp}_R_shadow`, `jevS_{stamp}_R_B4_shadow` (nhãn ex-post A50) và tham số hiệu chỉnh "
          "trong `config/jev_thresholds_calibrated.yaml` (A62). Không gọi Jev. Chỉ số tính trên các mốc **ngoài mẫu** (≥ 2022-01-01).\n"),
          "## 1. Q_PORTFOLIO: chọn phương án tốt nhất ex-post\n", head,
          row("Số mốc", lambda s: str(p[s]["n"])),
          row("Top-1 của Jev", lambda s: pct(p[s]["top1_jev"])),
          row("Ngẫu nhiên đều trên phương án khả thi (TB 1/K)", lambda s: pct(p[s]["random"])),
          row("p-value Jev > ngẫu nhiên (nhị thức một phía)", lambda s: num(p[s]["p_vs_random"])),
          row("Quy tắc hằng: luôn chọn nhãn thắng nhiều nhất trong mẫu", lambda s: f"{pct(p[s]['top1_majority'])} ({p[s]['majority_label']})"),
          row("Phương án của hệ luật", lambda s: pct(p[s]["top1_rules"])),
          row("Phân bố nhãn ngoài mẫu", lambda s: ", ".join(f"{k} {v}" for k, v in sorted(p[s]["label_counts"].items()))),
          ("\np-value cột gộp coi 120 mốc là độc lập, nhưng hai chiến lược cùng giai đoạn thị trường nên giá trị này lạc quan; "
           "dùng p-value từng chiến lược.\n"),
          "\n## 2. Q_ACTION: chọn hành động tốt nhất ex-post\n", head,
          row("Số mốc", lambda s: str(a[s]["n"])),
          row("Top-1 của Jev", lambda s: pct(a[s]["top1_jev"])),
          row("Ngẫu nhiên đều trên 3 nhãn có thể có", lambda s: pct(a[s]["random"])),
          row("p-value Jev > ngẫu nhiên (nhị thức một phía)", lambda s: num(a[s]["p_vs_random"])),
          row("Quy tắc hằng: luôn chọn nhãn thắng nhiều nhất trong mẫu", lambda s: f"{pct(a[s]['top1_majority'])} ({a[s]['majority_label']})"),
          row("Phân bố nhãn ngoài mẫu", lambda s: ", ".join(f"{k} {v}" for k, v in sorted(a[s]["label_counts"].items()))),
          row("Phân bố đáp án của Jev ngoài mẫu", lambda s: ", ".join(f"{k} {v}" for k, v in sorted(a[s]["choice_counts"].items()))),
          ("\nJev chọn trong 4 đáp án (gồm REVIEW); REVIEW không bao giờ là nhãn (A50) nên đoán đều trên 3 nhãn có thể có cho kỳ vọng "
           "1/3 (đoán đều trên cả 4 đáp án: 1/4). Nhãn ex-post: HOLD nếu HOLD có độ hữu dụng thực hiện lớn nhất, "
          "REDUCE_RISK nếu tốt nhất là MIN_VAR/CONSERVATIVE, còn lại REBALANCE.\n"),
          "## 3. Trần độ tin cậy sau hiệu chỉnh và Judge\n",
          (f"Hiệu chỉnh p'ₖ ∝ (pₖ + ε)^(1/T): Q_ACTION ε = {c['eps_T']['action'][0]:g}, T = {c['eps_T']['action'][1]:.4g}; "
          f"Q_PORTFOLIO ε = {c['eps_T']['portfolio'][0]:g}, T = {c['eps_T']['portfolio'][1]:.4g}. θ_hi = {c['theta_hi']:g}.\n"),
          "| Câu hỏi | Số lớp | Độ tin cậy lớn nhất có thể (đáp án dồn hết xác suất vào một lớp) |\n|---|---|---|",
          f"| Q_ACTION | 4 | {num(c['action_cap'], 4)} |",
          *[f"| Q_PORTFOLIO | {k} | {num(v, 4)} |" for k, v in c["portfolio_cap"].items()],
          (f"\nTrên toàn bộ {c['n_action']} câu trả lời Q_ACTION (hai chiến lược, cả kỳ), độ tin cậy hiệu chỉnh lớn nhất thực tế là "
          f"{num(c['action_obs_max'], 4)}, số câu ≥ θ_hi: {c['n_action_ge_hi']}; Q_PORTFOLIO: lớn nhất {num(c['portfolio_obs_max'], 4)}, "
          f"số câu ≥ θ_hi: {c['n_portfolio_ge_hi']}.\n"),
          ("**Kết luận:** trần của Q_ACTION nhỏ hơn θ_hi, mà Judge chỉ PASS khi độ tin cậy Q_ACTION ≥ θ_hi, nên với tham số đã hiệu chỉnh "
           "Judge **không thể** PASS ở bất kỳ mốc nào, bất kể Jev trả lời gì. Tỷ lệ PASS 0% của ENFORCE là hệ quả tất định của hiệu chỉnh "
           "(xác suất Q_ACTION của Jev trong mẫu gần như không mang thông tin nên bị làm phẳng về gần phân phối đều), không phải ngẫu nhiên."
           if not c["pass_possible"] else "Trần của Q_ACTION không nhỏ hơn θ_hi: PASS có thể xảy ra."),
          ("\nLưu ý: ECE thấp sau hiệu chỉnh không có nghĩa là có ích — một dự báo luôn báo đúng tỷ lệ nền cũng có ECE ≈ 0; "
          "khả năng phân biệt xem ở top-1 so với các mốc trên.")]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python scripts/run_jev_baselines.py")
    ap.add_argument("--stamp", default="p11")
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    db = a.db or str(engine.db_path())
    conn = duckdb.connect(db, read_only=True)
    th, _ = load_thresholds()
    recs = {s: JBL.load_records(conn, f"jevS_{a.stamp}_{s}") for _, s, _ in PAIRS}
    if not all(recs.values()):
        raise SystemExit(f"thiếu bản ghi SHADOW cho stamp {a.stamp}")
    out = JBL.summarize(recs, th)
    path = ROOT / "reports" / "jev_baselines.md"
    path.write_text(render(out, a.stamp, db), encoding="utf-8")
    print(f"-> {path}")
