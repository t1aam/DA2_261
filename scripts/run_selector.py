"""Bộ chọn không LLM (k mốc tương tự) thay Jev → reports/selector_report.md, reports/tables/selector.csv.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_selector.py [--db PATH]

Chọn k ∈ {3, 5, 9} theo Sharpe TRONG MẪU (< 2022-01-01), báo cáo ngoài mẫu; so với R/R_B4 (hệ luật) và MV_ALWAYS (luôn MIN_VAR).
Replay view đã lưu của run mới nhất trên BẢN SAO DB tạm (run thử không lẫn vào báo cáo chính); không gọi Jev.
"""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import selector as SEL
from app.backtest import stats as S
from app.config import ROOT
from app.db import engine

KS, SPLIT, SEED, M = (3, 5, 9), "2022-01-01", 20261125, 4999


def sharpe(r):
    """Sharpe năm hoá (r_f = 0, ddof = 1)."""
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 2 and r.std(ddof=1) > 0 else float("nan")


def main():
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db")
    a = ap.parse_args()
    t0 = time.perf_counter()
    src_db = Path(a.db or engine.db_path())
    tmp = Path(tempfile.mkdtemp(prefix="sel_"))
    db = tmp / "sel.duckdb"
    shutil.copy2(src_db, db)
    conn = engine.get_conn(db)
    try:
        src = E.resolve_sources(conn)
        views = {"B3": E.load_views(conn, src["B3"], "B3"), "B4": E.load_views(conn, src["B4"], "B4")}
        nav_ref = E.load_nav(conn, [src["B3"], src["B4"]])[0][["R", "R_B4"]]
        mv_run = conn.execute("SELECT run_id FROM dss.experiment_results e JOIN dss.runs r USING (run_id) WHERE kind = 'minvar_nav' "
                              "ORDER BY r.created_at DESC LIMIT 1").fetchone()
        mv = {}
        if mv_run:
            import json
            for k_, m_ in conn.execute("SELECT strategy, metrics FROM dss.experiment_results WHERE run_id = ? AND kind = 'minvar_nav'",
                                       [mv_run[0]]).fetchall():
                d = json.loads(m_)
                mv[k_] = pd.Series(d["nav"], index=pd.to_datetime(d["date"]))
        rows, navs, counts = [], {}, {}
        for k in KS:
            for name, (bt, j) in SEL.run_selector(conn, views, k).items():
                nav = bt.nav[j]
                navs[name] = nav
                counts[name] = SEL.decision_counts(bt)
                r = nav.pct_change().dropna()
                rows.append({"tên": name, "k": k, "nhánh": "B4" if name.endswith("_B4") else "B3",
                             "sharpe": sharpe(r), "sharpe_trong_mau": sharpe(r[r.index < SPLIT]), "sharpe_ngoai_mau": sharpe(r[r.index >= SPLIT]),
                             "mdd": float((1 - nav / nav.cummax()).max()), "theo_bo_chon": counts[name][0].get("JEV", 0),
                             "theo_he_luat": counts[name][0].get("RULES", 0)})
        df = pd.DataFrame(rows)
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
    chosen = df.loc[df.groupby("nhánh")["sharpe_trong_mau"].idxmax()]
    tests = []
    for _, c in chosen.iterrows():
        rule = "R" if c["nhánh"] == "B3" else "R_B4"
        mvk = "MV_ALWAYS" if c["nhánh"] == "B3" else "MV_ALWAYS_B4"
        for ref_name, ref in ((rule, nav_ref[rule]), (mvk, mv.get(mvk))):
            if ref is None:
                continue
            x = pd.concat([navs[c["tên"]], ref], axis=1).dropna().pct_change().dropna()
            for per, xx in (("toàn kỳ", x), ("ngoài mẫu", x[x.index >= SPLIT])):
                t = S.sharpe_diff_boot(xx.iloc[:, 0].to_numpy(), xx.iloc[:, 1].to_numpy(), M=M, seed=SEED)
                tests.append({"bộ chọn": c["tên"], "so với": ref_name, "đoạn": per, "sharpe_bộ_chọn": t["sr1"] * np.sqrt(252),
                              "sharpe_so_với": t["sr2"] * np.sqrt(252), "p_boot": t["p"]})
    tt = pd.DataFrame(tests)
    out = ROOT / "reports"
    df.to_csv(out / "tables" / "selector.csv", index=False, encoding="utf-8")
    tt.to_csv(out / "tables" / "selector_tests.csv", index=False, encoding="utf-8")
    (out / "selector_report.md").write_text(markdown(df, chosen, tt, counts, src, time.perf_counter() - t0), encoding="utf-8")
    print(df.round(3).to_string())


def markdown(df, chosen, tt, counts, src, seconds):
    """Báo cáo markdown."""
    f = lambda v, nd=3: "–" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")
    L = ["# Bộ chọn phương án không dùng LLM (k mốc tương tự) thay Jev (p10)", "",
         (f"Sinh bởi `scripts/run_selector.py` ngày {time.strftime('%Y-%m-%d')} ({seconds / 60:.1f} phút). View replay từ `{src['B3']}`, "
          f"`{src['B4']}`; bản sao DB tạm; client MockJev (không gọi mạng). k ∈ {list(KS)} chọn theo Sharpe trong mẫu < {SPLIT} (lồng nhau), "
          f"kiểm định LW bootstrap M = {M}, seed {SEED}. Giả định A78."), "",
         "## 1. Mọi cấu hình", "", "| Tên | k | Nhánh | Sharpe | Trong mẫu | Ngoài mẫu | MDD | Mốc theo bộ chọn | Mốc theo hệ luật | Phương án (số mốc) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        port = ", ".join(f"{p} {n}" for p, n in sorted(counts[r["tên"]][1].items(), key=lambda x: -x[1]))
        L.append(f"| {r['tên']} | {r.k} | {r['nhánh']} | {f(r.sharpe)} | {f(r.sharpe_trong_mau)} | {f(r.sharpe_ngoai_mau)} | "
                 f"{f(100 * r.mdd, 2)}% | {r.theo_bo_chon} | {r.theo_he_luat} | {port} |")
    L += ["", "## 2. Cấu hình chọn trong mẫu và kiểm định", "", "| Bộ chọn | So với | Đoạn | Sharpe bộ chọn | Sharpe so với | p |", "|---|---|---|---|---|---|"]
    for _, r in tt.iterrows():
        L.append(f"| {r['bộ chọn']} | {r['so với']} | {r['đoạn']} | {f(r.sharpe_bộ_chọn)} | {f(r.sharpe_so_với)} | {f(r.p_boot, 4)} |")
    L += ["", "## 3. Đọc kết quả", ""]
    for _, c in chosen.iterrows():
        sub = tt[(tt["bộ chọn"] == c["tên"]) & (tt["đoạn"] == "ngoài mẫu")]
        comp = "; ".join(f"so với {r['so với']}: {f(r.sharpe_bộ_chọn)} vs {f(r.sharpe_so_với)} (p {f(r.p_boot, 3)})" for _, r in sub.iterrows())
        L.append(f"- Nhánh {c['nhánh']}: chọn k = {c.k} (trong mẫu {f(c.sharpe_trong_mau)}); ngoài mẫu {comp}.")
    L.append("- Bộ chọn chỉ dùng nhãn ex-post của các mốc đã kết thúc (≤ t) nên không rò rỉ; số mốc theo bộ chọn cho biết bao nhiêu lần đa số "
             "mốc tương tự đủ rõ (≥ θ_hi) để Judge chấp nhận.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
