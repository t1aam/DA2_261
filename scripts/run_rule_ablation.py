"""Ablation chính sách hệ luật → reports/rule_ablation.md, reports/tables/rule_ablation.csv.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_rule_ablation.py [--db PATH]

Replay view đã lưu của run baseline_*/proposed_* mới nhất trên BẢN SAO DB (tự tạo trong thư mục tạm, xoá khi xong): DB chính không đổi.
"""
import argparse
import time

import pandas as pd

from app.backtest import rule_ablation as RA
from app.backtest import stats as S
from app.config import ROOT, load_settings

SEED, M = 20261125, 4999


def tests(navs):
    """Kiểm định LW bootstrap: mỗi biến thể vs 'đầy đủ' (cùng nhánh) và vs mô hình gốc (B3/B4)."""
    rows = []
    for (name, r), nav in navs.items():
        if name in ("đầy đủ", "mô hình"):
            continue
        model = "B3" if r == "R" else "B4"
        for ref_key, ref_name in (((("đầy đủ", r)), f"{r} đầy đủ"), ((("mô hình", model)), model)):
            ref = navs[ref_key]
            x = pd.concat([nav, ref], axis=1).dropna().pct_change().dropna()
            res = S.sharpe_diff_boot(x.iloc[:, 0].to_numpy(), x.iloc[:, 1].to_numpy(), M=M, seed=SEED)
            rows.append({"biến thể": name, "chiến lược": r, "so với": ref_name, "Δ Sharpe": res["delta"] * 252 ** 0.5, "p_boot": res["p"]})
    return pd.DataFrame(rows)


def pct(v):
    return "–" if pd.isna(v) else f"{100 * v:.2f}%".replace(".", ",")


def num(v, nd=3):
    return "–" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")


def markdown(df, tt, navs, src, seconds):
    """Báo cáo markdown."""
    uni = load_settings()["backtest"].get("universe")
    L = ["# Ablation chính sách hệ luật (p10)", "",
         (f"Sinh bởi `scripts/run_rule_ablation.py` ngày {time.strftime('%Y-%m-%d')}, {seconds:.0f} s. View replay từ `{src['B3']}` (B3) và "
          f"`{src['B4']}` (B4), rổ `{uni}`; chạy trên bản sao DB tạm (đã xoá) — không huấn luyện lại, không gọi Jev. Mỗi biến thể bỏ "
          "cảnh báo của các luật mềm ghi ở cột 'bỏ luật' khỏi đầu vào `rule_decision` (luật cứng R01–R09, lô 100, T+2, phí giữ nguyên). "
          f"Trong/ngoài mẫu tách tại {RA.SPLIT}. Kiểm định Ledoit–Wolf bootstrap (M = {M}, seed {SEED}); không hiệu chỉnh đa kiểm định. "
          "Giả định A75."), "",
         "## 1. Chỉ số theo biến thể", "",
         "| Biến thể | Chiến lược | Bỏ luật | Sharpe | Lợi suất năm | MDD | Turnover/năm | Sharpe trong mẫu | Sharpe ngoài mẫu | Hành động (số mốc) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    act_cols = [c for c in df.columns if c.startswith("mốc ")]
    for _, r in df.iterrows():
        acts = ", ".join(f"{c[4:]} {int(r[c])}" for c in act_cols if pd.notna(r[c]) and r[c])
        L.append(f"| {r['biến thể']} | {r['chiến lược']} | {r['bỏ luật']} | {num(r.sharpe)} | {pct(r.ann_return)} | {pct(r.mdd)} | "
                 f"{pct(r.turnover_annual)} | {num(r.sharpe_trong_mau)} | {num(r.sharpe_ngoai_mau)} | {acts} |")
    for m in ("B3", "B4"):
        ins, oos = RA.split_sharpe(navs[("mô hình", m)])
        nav = navs[("mô hình", m)]
        r = nav.pct_change().dropna()
        L.append(f"| (mô hình gốc) | {m} | – | {num(float(r.mean() / r.std(ddof=1) * 252 ** 0.5))} | – | – | – | {num(ins)} | {num(oos)} | – |")
    L += ["", "## 2. Kiểm định", "", "| Biến thể | Chiến lược | So với | Δ Sharpe (năm) | p bootstrap |", "|---|---|---|---|---|"]
    for _, r in tt.iterrows():
        L.append(f"| {r['biến thể']} | {r['chiến lược']} | {r['so với']} | {num(r['Δ Sharpe'])} | {num(r.p_boot, 4)} |")
    best = df.loc[df.groupby("chiến lược")["sharpe"].idxmax()]
    L += ["", "## 3. Đọc kết quả (tính từ bảng trên)", ""]
    for _, b in best.iterrows():
        full = df[(df["biến thể"] == "đầy đủ") & (df["chiến lược"] == b["chiến lược"])].iloc[0]
        L.append(f"- {b['chiến lược']}: biến thể Sharpe cao nhất là **{b['biến thể']}** ({num(b.sharpe)}) so với đầy đủ {num(full.sharpe)}; "
                 f"ngoài mẫu {num(b.sharpe_ngoai_mau)} so với {num(full.sharpe_ngoai_mau)}.")
    L.append("- Biến thể chọn theo Sharpe toàn kỳ là chọn trên chính dữ liệu đánh giá (lạc quan); chỉ dùng để giải thích nguồn gốc chênh "
             "lệch R so với B3, không để chọn cấu hình.")
    nested = df.loc[df.groupby("chiến lược")["sharpe_trong_mau"].idxmax()]
    for _, b in nested.iterrows():
        full = df[(df["biến thể"] == "đầy đủ") & (df["chiến lược"] == b["chiến lược"])].iloc[0]
        L.append(f"- **Chọn lồng nhau** (chỉ nhìn Sharpe trong mẫu < {RA.SPLIT}) cho {b['chiến lược']}: **{b['biến thể']}** "
                 f"(trong mẫu {num(b.sharpe_trong_mau)}) → ngoài mẫu {num(b.sharpe_ngoai_mau)} so với đầy đủ {num(full.sharpe_ngoai_mau)}: "
                 + ("tốt hơn" if b.sharpe_ngoai_mau > full.sharpe_ngoai_mau else "KHÔNG tốt hơn") + " khi đánh giá đúng cách.")
    return "\n".join(L) + "\n"


def main():
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", help="DuckDB nguồn (mặc định DB dự án; chỉ đọc qua bản sao)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    df, navs, src = RA.run(a.db)
    tt = tests(navs)
    out = ROOT / "reports"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tables" / "rule_ablation.csv", index=False, encoding="utf-8")
    tt.to_csv(out / "tables" / "rule_ablation_tests.csv", index=False, encoding="utf-8")
    (out / "rule_ablation.md").write_text(markdown(df, tt, navs, src, time.perf_counter() - t0), encoding="utf-8")
    print(df[["biến thể", "chiến lược", "sharpe", "sharpe_ngoai_mau"]].to_string())


if __name__ == "__main__":
    main()
