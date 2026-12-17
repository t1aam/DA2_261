"""Kiểm định ý nghĩa IC của nhận định B3, B4, B4F và hiệu B4F − B4 → reports/ic_test_report.md.

    PYTHONPATH=. python scripts/run_ic_test.py

Chỉ đọc DuckDB (read_only): view đã lưu và giá; không huấn luyện lại, không gọi Jev.
"""
import json
import math
import time

import duckdb

from app.backtest import experiments as E
from app.backtest import ic_test as IT
from app.config import ROOT
from app.db import engine

ALPHA = 0.05


def f(x, d=3):
    return "–" if x is None or math.isnan(x) else f"{x:.{d}f}"


if __name__ == "__main__":
    db = str(engine.db_path())
    conn = duckdb.connect(db, read_only=True)
    src = E.resolve_sources(conn)
    b4f = E.latest_run(conn, "propfut_", "B4")
    sources = {"B3": (src["B3"], "B3"), "B4": (src["B4"], "B4"), "B4F": (b4f, "B4")}
    end = str(E.load_nav(conn, [src["B4"]])[0].index.max().date())
    res = IT.run(conn, sources, end)
    stored = {k: json.loads(conn.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = ? AND strategy = ?",
                                         [rid, m]).fetchone()[0])["forecast"]["ic_spearman"] for k, (rid, m) in sources.items()}
    conn.close()
    k = len(res["single"])
    rows = [f"| {n} (`{sources[n][0]}`) | {r['n']} | {f(r['mean'])} | {f(stored[n])} | {f(r['se'])} | {f(r['t'], 2)} | {f(r['p'])} |"
            for n, r in res["single"].items()]
    p = res["paired"]
    md = ["# Kiểm định ý nghĩa của tín hiệu dự báo (IC) — p13, A89\n",
          (f"Sinh bởi `scripts/run_ic_test.py` ngày {time.strftime('%Y-%m-%d %H:%M')} từ `{db}` (read_only). IC_t = tương quan hạng "
           "Spearman giữa q_{i,t} và lợi suất log thực hiện ln(P_{t+H}/P_t), H = 20, trên các mã có view **được giữ** tại mốc t (≥ 3 mã), "
           f"đúng định nghĩa IC đang báo cáo; kỳ 2018-01-02 → {end}. H0: E[IC] = 0; sai số chuẩn Newey–West trọng số Bartlett "
           f"{IT.LAGS} độ trễ trên chuỗi IC theo mốc; p hai phía theo phân phối t (n − 1 bậc tự do).\n"),
          "| Nguồn | Số mốc | IC trung bình | IC đã lưu (đối chiếu) | Sai số chuẩn | t | p |\n|---|---|---|---|---|---|---|", *rows,
          (f"\n**Đa kiểm định:** {k} kiểm định riêng lẻ ⇒ ngưỡng Bonferroni {ALPHA}/{k} = {ALPHA / k:.4f}. "
           + "; ".join(f"{n}: {'có' if r['p'] < ALPHA else 'không'} ý nghĩa ở mức {ALPHA}, "
                       f"{'có' if r['p'] < ALPHA / k else 'không'} sau Bonferroni" for n, r in res["single"].items()) + ".\n"),
          "## Đặc trưng phái sinh: hiệu B4F − B4 trên các mốc chung\n",
          ("| Số mốc chung | Hiệu IC trung bình | Sai số chuẩn | t | p |\n|---|---|---|---|---|\n"
           f"| {p['n']} | {f(p['mean'])} | {f(p['se'])} | {f(p['t'], 2)} | {f(p['p'])} |\n") if p else "Không đủ nguồn.\n",
          ("**Giới hạn.** model.views lưu q = 0 cho mã không được giữ (dự báo thô không lưu), nên chỉ kiểm định được IC trên view được giữ; "
           "số mã mỗi mốc nhỏ (khoảng 12–14% rổ) và số mốc có ≥ 3 view khác nhau giữa các nguồn. IC trên mọi mã cần huấn luyện lại để lưu "
           "dự báo thô. Bộ lọc giữ view dùng dữ liệu kiểm định trước mốc, còn IC đo trên lợi suất sau mốc, nên không vòng lặp nhìn trước.\n")]
    (ROOT / "reports" / "ic_test_report.md").write_text("\n".join(md), encoding="utf-8")
    print("-> reports/ic_test_report.md")
