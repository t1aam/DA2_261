"""Bộ chọn học có giám sát (mốc đối chiếu cho Jev) → reports/learned_selector_report.md, reports/tables/learned_selector*.csv.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_learned_selector.py [--db PATH]

Biến thể ∈ {logistic C = 0,1; logistic C = 1; cây tăng cường nông} chọn theo Sharpe TRONG MẪU (< 2022-01-01) riêng từng nhánh, báo cáo
ngoài mẫu; so với R/R_B4 (hệ luật), MV_ALWAYS (luôn MIN_VAR) và bộ chọn k mốc tương tự (k chọn trong mẫu như báo cáo mục 6).
Biến thể bổ sung MLP (`L.EXTRA_VARIANTS`, thêm sau khi đã có kết quả) chạy cùng, báo cáo riêng, không vào phép chọn.
Replay view đã lưu của run mới nhất trên BẢN SAO DB tạm; không gọi Jev.
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import learned_selector as L
from app.backtest import selector as SEL
from app.backtest import stats as S
from app.config import ROOT
from app.db import engine

SPLIT, SEED, M = "2022-01-01", 20261125, 4999
KNN_KS = (3, 5, 9)


def sharpe(r):
    """Sharpe năm hoá (r_f = 0, ddof = 1)."""
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 2 and r.std(ddof=1) > 0 else float("nan")


def row(name, branch, nav, counts, **extra):
    """Một dòng bảng kết quả."""
    r = nav.pct_change().dropna()
    return {"tên": name, "nhánh": branch, **extra, "sharpe": sharpe(r), "sharpe_trong_mau": sharpe(r[r.index < SPLIT]),
            "sharpe_ngoai_mau": sharpe(r[r.index >= SPLIT]), "mdd": float((1 - nav / nav.cummax()).max()),
            "theo_bo_chon": counts[0].get("JEV", 0), "theo_he_luat": counts[0].get("RULES", 0)}


def main():
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db")
    a = ap.parse_args()
    t0 = time.perf_counter()
    src_db = Path(a.db or engine.db_path())
    tmp = Path(tempfile.mkdtemp(prefix="lrn_"))
    db = tmp / "lrn.duckdb"
    shutil.copy2(src_db, db)
    wal = src_db.with_name(src_db.name + ".wal")
    if wal.exists():
        shutil.copy2(wal, db.with_name(db.name + ".wal"))
    conn = engine.get_conn(db)
    try:
        src = E.resolve_sources(conn)
        views = {"B3": E.load_views(conn, src["B3"], "B3"), "B4": E.load_views(conn, src["B4"], "B4")}
        nav_ref = E.load_nav(conn, [src["B3"], src["B4"]])[0][["R", "R_B4"]]
        mv = {}
        mv_run = conn.execute("SELECT run_id FROM dss.experiment_results e JOIN dss.runs r USING (run_id) WHERE kind = 'minvar_nav' "
                              "ORDER BY r.created_at DESC LIMIT 1").fetchone()
        if mv_run:
            for k_, m_ in conn.execute("SELECT strategy, metrics FROM dss.experiment_results WHERE run_id = ? AND kind = 'minvar_nav'",
                                       [mv_run[0]]).fetchall():
                d = json.loads(m_)
                mv[k_] = pd.Series(d["nav"], index=pd.to_datetime(d["date"]))
        rows, navs, counts = [], {}, {}
        for v in (*L.VARIANTS, *L.EXTRA_VARIANTS):
            pre = v in L.VARIANTS
            for name, (bt, j) in L.run_learned(conn, views, v).items():
                navs[name], counts[name] = bt.nav[j], SEL.decision_counts(bt)
                rows.append(row(name, "B4" if name.endswith("_B4") else "B3", bt.nav[j], counts[name],
                                biến_thể=v if pre else f"{v} (bổ sung)", đặt_trước=pre))
        knn = []
        for k in KNN_KS:
            for name, (bt, j) in SEL.run_selector(conn, views, k).items():
                navs[name], counts[name] = bt.nav[j], SEL.decision_counts(bt)
                knn.append(row(name, "B4" if name.endswith("_B4") else "B3", bt.nav[j], counts[name], biến_thể=f"kNN k={k}"))
        df, dk = pd.DataFrame(rows), pd.DataFrame(knn)
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
    pre = df[df["đặt_trước"]]
    chosen = pre.loc[pre.groupby("nhánh")["sharpe_trong_mau"].idxmax()]
    extra = df[~df["đặt_trước"]]
    knn_chosen = dk.loc[dk.groupby("nhánh")["sharpe_trong_mau"].idxmax()].set_index("nhánh")
    tests = []
    for _, c in pd.concat([chosen, extra]).iterrows():
        br = c["nhánh"]
        refs = [("R" if br == "B3" else "R_B4", nav_ref["R" if br == "B3" else "R_B4"]),
                ("MV_ALWAYS" if br == "B3" else "MV_ALWAYS_B4", mv.get("MV_ALWAYS" if br == "B3" else "MV_ALWAYS_B4")),
                (knn_chosen.loc[br, "tên"], navs[knn_chosen.loc[br, "tên"]])]
        if not c["đặt_trước"]:
            ch = chosen.set_index("nhánh").loc[br, "tên"]
            refs.append((ch, navs[ch]))
        for ref_name, ref in refs:
            if ref is None:
                continue
            x = pd.concat([navs[c["tên"]], ref], axis=1).dropna().pct_change().dropna()
            for per, xx in (("toàn kỳ", x), ("ngoài mẫu", x[x.index >= SPLIT])):
                t = S.sharpe_diff_boot(xx.iloc[:, 0].to_numpy(), xx.iloc[:, 1].to_numpy(), M=M, seed=SEED)
                tests.append({"bộ chọn": c["tên"], "so với": ref_name, "đoạn": per, "sharpe_bộ_chọn": t["sr1"] * np.sqrt(252),
                              "sharpe_so_với": t["sr2"] * np.sqrt(252), "p_boot": t["p"]})
    tt = pd.DataFrame(tests)
    out = ROOT / "reports"
    pd.concat([df, dk]).to_csv(out / "tables" / "learned_selector.csv", index=False, encoding="utf-8")
    tt.to_csv(out / "tables" / "learned_selector_tests.csv", index=False, encoding="utf-8")
    (out / "learned_selector_report.md").write_text(markdown(df, dk, chosen, tt, counts, src, time.perf_counter() - t0, extra),
                                                    encoding="utf-8")
    print(pd.concat([df, dk]).round(3).to_string())
    print(tt.round(3).to_string())


def markdown(df, dk, chosen, tt, counts, src, seconds, extra=None):
    """Báo cáo markdown; `extra` = biến thể bổ sung (MLP) báo cáo riêng, không vào phép chọn trong mẫu."""
    f = lambda v, nd=3: "–" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")
    L_ = ["# Bộ chọn học có giám sát — mốc đối chiếu cho Jev (p11)", "",
          (f"Sinh bởi `scripts/run_learned_selector.py` ngày {time.strftime('%Y-%m-%d')} ({seconds / 60:.1f} phút). View replay từ "
           f"`{src['B3']}`, `{src['B4']}`; bản sao DB tạm; client MockJev (không gọi mạng). Đặc trưng: {', '.join(L.FEATURES)}. Nhãn: phương "
           f"án khả thi (gồm HOLD) có độ hữu dụng thực hiện lớn nhất H phiên sau mốc, chỉ dùng khi đã đáo hạn ≤ t. Huấn luyện lại mỗi mốc "
           f"trên mọi mốc đã có nhãn (tối thiểu {L.MIN_TRAIN}). Biến thể chọn theo Sharpe trong mẫu < {SPLIT} (lồng nhau), kiểm định LW "
           f"bootstrap M = {M}, seed {SEED}. Giả định A80."), "",
          "## 1. Mọi cấu hình", "",
          "| Tên | Biến thể | Nhánh | Sharpe | Trong mẫu | Ngoài mẫu | MDD | Mốc theo bộ chọn | Mốc theo hệ luật | Phương án (số mốc) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in pd.concat([df, dk]).iterrows():
        port = ", ".join(f"{p} {n}" for p, n in sorted(counts[r["tên"]][1].items(), key=lambda x: -x[1]))
        L_.append(f"| {r['tên']} | {r['biến_thể']} | {r['nhánh']} | {f(r.sharpe)} | {f(r.sharpe_trong_mau)} | {f(r.sharpe_ngoai_mau)} | "
                  f"{f(100 * r.mdd, 2)}% | {r.theo_bo_chon} | {r.theo_he_luat} | {port} |")
    L_ += ["", "## 2. Biến thể chọn trong mẫu và kiểm định", "", "| Bộ chọn | So với | Đoạn | Sharpe bộ chọn | Sharpe so với | p |",
           "|---|---|---|---|---|---|"]
    for _, r in tt.iterrows():
        L_.append(f"| {r['bộ chọn']} | {r['so với']} | {r['đoạn']} | {f(r.sharpe_bộ_chọn)} | {f(r.sharpe_so_với)} | {f(r.p_boot, 4)} |")
    L_ += ["", "## 3. Đọc kết quả", ""]
    for _, c in chosen.iterrows():
        sub = tt[(tt["bộ chọn"] == c["tên"]) & (tt["đoạn"] == "ngoài mẫu")]
        comp = "; ".join(f"so với {r['so với']}: {f(r.sharpe_bộ_chọn)} vs {f(r.sharpe_so_với)} (p {f(r.p_boot, 3)})" for _, r in sub.iterrows())
        L_.append(f"- Nhánh {c['nhánh']}: chọn {c['biến_thể']} (trong mẫu {f(c.sharpe_trong_mau)}); ngoài mẫu {comp}.")
    for _, c in (extra if extra is not None else pd.DataFrame()).iterrows():
        sub = tt[(tt["bộ chọn"] == c["tên"]) & (tt["đoạn"] == "ngoài mẫu")]
        comp = "; ".join(f"so với {r['so với']}: {f(r.sharpe_bộ_chọn)} vs {f(r.sharpe_so_với)} (p {f(r.p_boot, 3)})" for _, r in sub.iterrows())
        L_.append(f"- Biến thể bổ sung {c['biến_thể']} nhánh {c['nhánh']} (thêm sau khi đã có kết quả A80 nên KHÔNG đưa vào phép chọn): "
                  f"trong mẫu {f(c.sharpe_trong_mau)}; ngoài mẫu {comp}.")
    L_.append("- Bộ chọn học dùng đúng thông tin Jev nhận (chế độ thị trường, chất lượng dự báo, tập phương án đã qua luật cứng) và đi qua "
              "cùng Judge/luật, nên là mốc \"mô hình nhanh, rẻ, tái lập được\" để đối chiếu khi Jev chạy lại (A79).")
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    main()
