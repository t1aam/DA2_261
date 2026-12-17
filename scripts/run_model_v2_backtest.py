"""Backtest đầy đủ biến thể mô hình v2 được chọn lồng nhau (`ab_rank_feat`) — ablation cho luận văn.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_model_v2_backtest.py [--db PATH]

Thay LSTM B3 mặc định bằng `LSTMViewsV2(target="rank", 5 đặc trưng, L 20, epochs 20, patience 3)` ở đúng vị trí B3 của run_backtest
(chiến lược B3 = BL + view, R = hệ luật trên view đó), cùng ngày kết thúc với run baseline mới nhất, trên BẢN SAO DB tạm. Khối lượng
nạp một lần trong tiến trình chính rồi truyền vào mô hình (mô hình tự cắt ≤ ngày quyết định), chạy tuần tự (không prefit: tiến trình con
không được mở DB). So với B3/R của baseline: Sharpe toàn kỳ, trong mẫu < 2022, ngoài mẫu ≥ 2022, LW bootstrap. Không gọi Jev.
→ reports/model_v2_backtest.md, reports/tables/model_v2_backtest.csv.
"""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import stats as S
from app.backtest.backtest import run_backtest
from app.config import ROOT
from app.db import engine, repository
from app.models import probe_v2 as P
from app.models import views_v2 as V

SPLIT, SEED, M = "2022-01-01", 20261125, 4999
VOLUME = None


class ABRankFeat(V.LSTMViewsV2):
    """Biến thể `ab_rank_feat` của probe v2 (nhãn hạng chéo + 5 đặc trưng), gọi không đối số như run_backtest yêu cầu."""
    def __init__(self):
        super().__init__(target="rank", volume=VOLUME, **P.V2_NN)


def sharpe(r):
    """Sharpe năm hoá (r_f = 0)."""
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 2 and r.std(ddof=1) > 0 else float("nan")


def main():
    """Điểm vào dòng lệnh."""
    global VOLUME
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db")
    a = ap.parse_args()
    t0 = time.perf_counter()
    src = Path(a.db or engine.db_path())
    tmp = Path(tempfile.mkdtemp(prefix="v2bt_"))
    db = tmp / "v2.duckdb"
    shutil.copy2(src, db)
    wal = src.with_name(src.name + ".wal")
    if wal.exists():
        shutil.copy2(wal, db.with_name(db.name + ".wal"))
    conn = engine.get_conn(db)
    try:
        base = E.resolve_sources(conn)["B3"]
        end = conn.execute("SELECT max(date) FROM dss.backtest_results WHERE run_id = ?", [base]).fetchone()[0]
        VOLUME = repository.load_panel(end, "volume", conn=conn)
        VOLUME.index = pd.DatetimeIndex(VOLUME.index)
        rid = f"modelv2_ab_{time.strftime('%Y%m%d_%H%M')}"
        run_backtest({"B3": ABRankFeat}, strategies=["B3", "R"], run_id=rid, conn=conn, end=str(end))
        n0, n1 = E.load_nav(conn, [base])[0], E.load_nav(conn, [rid])[0]
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
    rows, tests = [], []
    for st in ("B3", "R"):
        x = pd.concat([n0[st], n1[st]], axis=1, keys=["gốc", "v2"]).dropna()
        r = x.pct_change().dropna()
        rows.append({"chiến lược": st, **{f"sharpe_{k}_{per}": sharpe(rr[k]) for per, rr in (("toàn_kỳ", r), ("trong_mẫu", r[r.index < SPLIT]),
                                                                                            ("ngoài_mẫu", r[r.index >= SPLIT])) for k in ("gốc", "v2")},
                     "mdd_gốc": float((1 - x["gốc"] / x["gốc"].cummax()).max()), "mdd_v2": float((1 - x["v2"] / x["v2"].cummax()).max())})
        for per, rr in (("toàn kỳ", r), ("ngoài mẫu", r[r.index >= SPLIT])):
            t = S.sharpe_diff_boot(rr["v2"].to_numpy(), rr["gốc"].to_numpy(), M=M, seed=SEED)
            tests.append({"chiến lược": st, "đoạn": per, "sharpe_v2": t["sr1"] * np.sqrt(252), "sharpe_gốc": t["sr2"] * np.sqrt(252),
                          "p_boot": t["p"]})
    df, tt = pd.DataFrame(rows), pd.DataFrame(tests)
    out = ROOT / "reports"
    df.to_csv(out / "tables" / "model_v2_backtest.csv", index=False, encoding="utf-8")
    f = lambda v, nd=3: "–" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")
    L = ["# Backtest đầy đủ mô hình v2 (`ab_rank_feat`) — ablation (p11)", "",
         (f"Sinh bởi `scripts/run_model_v2_backtest.py` ngày {time.strftime('%Y-%m-%d')} ({(time.perf_counter() - t0) / 60:.1f} phút), run `{rid}` "
          f"trên bản sao DB, so với `{base}` (cùng ngày kết thúc {end}). B3 = BL + view của mô hình; R = hệ 14 luật trên view đó. Biến thể "
          f"được chọn lồng nhau trong `reports/model_v2_report.md` (IC trong mẫu cao nhất), không tinh chỉnh thêm. LW bootstrap M = {M}, "
          f"seed {SEED}. Giả định A76."), "",
         "| Chiến lược | Sharpe toàn kỳ (gốc → v2) | Trong mẫu < 2022 | Ngoài mẫu ≥ 2022 | MDD (gốc → v2) |", "|---|---|---|---|---|"]
    for r in df.itertuples():
        L.append(f"| {r[1]} | {f(r.sharpe_gốc_toàn_kỳ)} → {f(r.sharpe_v2_toàn_kỳ)} | {f(r.sharpe_gốc_trong_mẫu)} → {f(r.sharpe_v2_trong_mẫu)} | "
                 f"{f(r.sharpe_gốc_ngoài_mẫu)} → {f(r.sharpe_v2_ngoài_mẫu)} | {f(100 * r.mdd_gốc, 2)}% → {f(100 * r.mdd_v2, 2)}% |")
    L += ["", "| Chiến lược | Đoạn | Sharpe v2 | Sharpe gốc | p (v2 vs gốc) |", "|---|---|---|---|---|"]
    for r in tt.itertuples():
        L.append(f"| {r[1]} | {r[2]} | {f(r.sharpe_v2)} | {f(r.sharpe_gốc)} | {f(r.p_boot, 4)} |")
    (out / "model_v2_backtest.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(df.round(3).to_string())
    print(tt.round(4).to_string())


if __name__ == "__main__":
    main()
