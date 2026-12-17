"""Chạy chọn cuốn chiếu (CC) trên DB dự án → reports/rolling_select_report.md + runs/cc_candidates_<stamp>.parquet.

    PYTHONPATH=. python scripts/run_rolling_select.py [--b4f-run propfut_...]

Ứng viên và cửa sổ độ nhạy chạy trên bản sao DB tạm; chiến lược CC (cửa sổ 252) ghi vào DB chính dưới run_id `cc_p13_<stamp>`.
Không huấn luyện lại (replay view đã lưu), không gọi Jev.
"""
import argparse
import json
import math
import time

import pandas as pd

from app.backtest import rolling_select as RS
from app.config import ROOT
from app.db import engine

LABEL = {"B4": "B4", "B3": "B3", "B4F": "B4F (B4 + VN30F1M)"}


def cagr_mdd(nav):
    nav = nav.dropna()
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (252 / (len(nav) - 1)) - 1
    return float(cagr), float((1 - nav / nav.cummax()).max())


def f3(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def pct(x):
    return f"{100 * x:.2f}%"


def row(name, nav):
    full, ins, oos = RS.split_sharpe_full(nav)
    c, m = cagr_mdd(nav)
    return f"| {name} | {f3(full)} | {f3(ins)} | {f3(oos)} | {pct(c)} | {pct(m)} |"


def render(res, stamp, secs, forecast):
    w0 = res["windows"][0]
    cc = res["cc"][w0]
    ev = res["eval"]
    src = res["sources"]
    ch = pd.DataFrame([(d, s, v, sc) for d, (s, v, sc) in sorted(res["chosen"].items())], columns=["mốc", "nguồn", "biến thể", "điểm"])
    navs = res["navs"]
    cand = sorted(navs, key=lambda c: -RS.split_sharpe_full(navs[c])[0])
    head = "| Chiến lược | Sharpe toàn kỳ | Trong mẫu (< 2022) | Ngoài mẫu (≥ 2022) | LS năm | MDD |\n|---|---|---|---|---|---|"
    md = ["# Chọn cuốn chiếu giữa các biến thể DSS (p13, A88)\n",
          (f"Sinh bởi `scripts/run_rolling_select.py` ngày {time.strftime('%Y-%m-%d %H:%M')} ({secs / 60:.1f} phút). Nguồn nhận định: B3 "
          f"`{src['B3']}`, B4 `{src['B4']}`, B4F `{src['B4F']}` (B4 + đặc trưng VN30F1M basis0, basis5_0, fut_live; A87). "
          f"Kỳ 2018-01-02 → {res['end']}, rổ VN30 theo thời kỳ, replay view đã lưu (không huấn luyện lại, không gọi Jev). "
          f"CC (cửa sổ {w0} phiên) ghi DB chính: run `{res['run_id']}` (tên chiến lược trong DB là R_B4 do engine). Ứng viên và cửa sổ độ "
          "nhạy chạy trên bản sao DB tạm (đã xoá); NAV ứng viên lưu ở " f"`runs/cc_candidates_{stamp}.parquet`.\n"),
          ("**Quy tắc đăng ký trước** (PROGRESS.md, task p13-improve, ghi trước khi chạy): ứng viên = {B4, B3, B4F} × 7 biến thể luật "
          f"mềm A75 = {len(navs)} chiến lược hệ luật; tại mỗi mốc chọn ứng viên có Sharpe cao nhất trên {w0} phiên kết thúc tại mốc "
          "(chỉ NAV ≤ mốc); chưa đủ phiên → R_B4; hoà → thứ tự nguồn B4, B3, B4F rồi thứ tự biến thể. Một danh mục liên tục, phí/thuế/T+2/"
          "lô 100 tính đủ khi đổi ứng viên. Cửa sổ khác chỉ là độ nhạy.\n"),
          "**Kiểm tra tái lập:** NAV ứng viên 'đầy đủ' so với chiến lược hệ luật của run nguồn, sai lệch tương đối lớn nhất: "
          + ", ".join(f"{k} {v:.1e}" for k, v in res["repro"].items()) + ".\n",
          "## 1. Kết quả chính\n", head, row(f"**CC ({w0} phiên)**", cc),
          row("R_B4 (mặc định, B4 + 14 luật)", res["ref_nav"]["B4"]), row("R (B3 + 14 luật)", res["ref_nav"]["B3"]),
          row("R_B4F (B4F + 14 luật)", res["ref_nav"]["B4F"]), row("B5 (vốn hoá)", res["b5"]),
          *[row(f"CC độ nhạy ({w} phiên)", res["cc"][w]) for w in res["windows"][1:]],
          "\n**Kiểm định Ledoit–Wolf** (bootstrap khối vòng studentize, M = 4.999, lợi suất ngày):\n",
          "| So sánh | ΔSharpe (theo ngày) | p |\n|---|---|---|",
          *[f"| CC − {k} | {v['delta']:+.4f} | {v['p']:.3f} |" for k, v in ev["lw"].items()],
          (f"\n**Deflated Sharpe** của CC: DSR = {ev['dsr']['dsr']:.3f} với N = {ev['n_trials']} cấu hình (70 của stats_report + 12 biến thể "
          f"A75 của B3, B4 + 7 ứng viên B4F + CC + {len(res['windows']) - 1} cửa sổ độ nhạy), SR₀ = {ev['dsr']['sr0'] * math.sqrt(252):.3f} năm hoá. Ngưỡng thường dùng 0,95.\n"),
          "## 2. CC đã chọn gì\n",
          "| Nguồn | Số mốc |\n|---|---|", *[f"| {k} | {v} |" for k, v in ch["nguồn"].value_counts().items()],
          "\n| Biến thể | Số mốc |\n|---|---|", *[f"| {k} | {v} |" for k, v in ch["biến thể"].value_counts().items()],
          (f"\nSố lần đổi ứng viên giữa hai mốc liên tiếp: {int((ch[['nguồn', 'biến thể']].ne(ch[['nguồn', 'biến thể']].shift())).any(axis=1).iloc[1:].sum())}"
          f" / {len(ch) - 1}. Số mốc dùng mặc định do chưa đủ {w0} phiên: {int(ch['điểm'].isna().sum())}.\n"),
          "## 3. Nguồn nhận định B4F (dữ liệu phái sinh VN30F1M)\n",
          "| Mô hình | IC Spearman | Tỷ lệ đúng chiều | Tỷ lệ view được giữ | Sharpe chiến lược mô hình (không luật) |\n|---|---|---|---|---|",
          *[f"| {k} | {f3(v['ic_spearman'])} | {pct(v['hit_rate'])} | {pct(v['kept_rate'])} | {f3(v['sharpe'])} |" for k, v in forecast.items()],
          ("\nDòng tiền khối ngoại: NOT RUN — nguồn lịch sử duy nhất (CafeF, không chính thức) phủ 8–41% phiên 2019–2021 sau làm sạch "
          "(p12, `research/vn30f-foreign-flow.md`); chỉ thu thập từ 01/12/2026 cho kiểm thử tiến.\n"),
          "## 4. Toàn bộ ứng viên (xếp theo Sharpe toàn kỳ)\n", head,
          *[row(f"{LABEL[s]} / {v}", navs[(s, v)]) for s, v in cand],
          ("\nLưu ý: bảng 4 là hiệu quả **sau** khi biết toàn kỳ; chọn ứng viên tốt nhất từ bảng này là chọn sau khi nhìn kết quả. Chỉ CC "
          "(bảng 1) là chiến lược hợp lệ vì mỗi mốc chỉ dùng NAV quá khứ.")]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python scripts/run_rolling_select.py")
    ap.add_argument("--b4f-run", default=None)
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M")
    t0 = time.time()
    res = RS.run(b4f_run=a.b4f_run, run_id=f"cc_p13_{stamp}", log=lambda m: print(m.encode("ascii", "replace").decode()))
    secs = time.time() - t0
    pd.DataFrame({f"{s}|{v}": n for (s, v), n in res["navs"].items()}).to_parquet(ROOT / "runs" / f"cc_candidates_{stamp}.parquet")
    conn = engine.get_conn(read_only=True)
    forecast = {}
    for k in ("B4", "B4F"):
        m = json.loads(conn.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = ? AND strategy = 'B4'",
                                    [res["sources"][k]]).fetchone()[0])
        forecast[k] = {**m["forecast"], "sharpe": m["performance"]["sharpe"]}
    engine.close()
    (ROOT / "reports" / "rolling_select_report.md").write_text(render(res, stamp, secs, forecast), encoding="utf-8")
    print(f"-> reports/rolling_select_report.md, run {res['run_id']}, {secs / 60:.1f} min")
