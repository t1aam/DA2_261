"""Hình NAV chuẩn hoá và mức sụt giảm của các chiến lược chính → reports/figures/p18_nav_drawdown.png và BaoCao_DA2/hinh/nav_drawdown.png.

    PYTHONPATH=. python scripts/plot_nav_drawdown.py [--baseline RUN] [--proposed RUN] [--jev RUN_B4]

Chỉ đọc `dss.backtest_results` (DuckDB read_only); không tính lại chỉ số. Bảng màu: 6 ô đầu của bảng phân loại mặc định (dataviz),
đã kiểm bằng validate_palette.js (light): đạt; tương phản < 3:1 với nền trắng ở 4 màu ⇒ có nhãn trực tiếp cuối mỗi đường.
"""
import argparse

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from app.config import ROOT
from app.db import engine

SERIES = [("B3", "B3 (LSTM → BL)", "#257de0"), ("B4", "B4 (Hypernetwork-LSTM → BL)", "#f47230"), ("B5", "B5 (BL cân bằng)", "#00b894"),
          ("R_B4", "R_B4 (hệ luật)", "#f2a600"), ("J_B4", "J_B4 (cổng Jev v4)", "#ee7fac"), ("B6", "B6 (BL chuyên gia giả lập)", "#008a17")]
TEXT, GRID = "#191919", "#e6e6e6"


def load(conn, runs):
    navs = {}
    for strat, run in runs.items():
        df = conn.execute("SELECT date, nav FROM dss.backtest_results WHERE run_id = ? AND strategy = ? ORDER BY date", [run, strat]).df()
        if not df.empty:
            navs[strat] = df.set_index(pd.to_datetime(df["date"]))["nav"]
    return pd.DataFrame(navs).dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="baseline_20261208_1243")
    ap.add_argument("--proposed", default="proposed_20261208_1311")
    ap.add_argument("--jev", default="jevE_p18v4_J_B4")
    a = ap.parse_args()
    conn = duckdb.connect(str(engine.db_path()), read_only=True)
    runs = {"B3": a.baseline, "B5": a.baseline, "B6": a.baseline, "B4": a.proposed, "R_B4": a.proposed, "J_B4": a.jev}
    nav = load(conn, runs)
    idx = 100 * nav / nav.iloc[0]
    dd = 100 * (nav / nav.cummax() - 1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for key, label, color in SERIES:
        if key not in idx:
            continue
        ax1.plot(idx.index, idx[key], color=color, lw=1.6, label=label)
        ax2.plot(dd.index, dd[key], color=color, lw=1.2)
    ends = sorted(((idx[k].iloc[-1], k) for k, _, _ in SERIES if k in idx), reverse=True)
    gap, ypos = (idx.max().max() - idx.min().min()) * 0.035, []
    for v, _ in ends:
        ypos.append(min(v, ypos[-1] - gap) if ypos else v)
    for (v, k), y in zip(ends, ypos):
        ax1.annotate(f"{k} {v:.0f}", (idx.index[-1], v), xytext=(idx.index[-1] + pd.Timedelta(days=25), y), fontsize=8, color=TEXT,
                     va="center", annotation_clip=False)
    ax1.set_ylabel("NAV (ngày đầu = 100)")
    ax2.set_ylabel("Sụt giảm so với đỉnh (%)")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    ax1.set_title(f"NAV và mức sụt giảm, {idx.index[0]:%d/%m/%Y}–{idx.index[-1]:%d/%m/%Y} (run {a.baseline}, {a.proposed}, {a.jev})",
                  fontsize=9, color=TEXT, loc="left")
    fig.tight_layout()
    fig.subplots_adjust(right=0.9)
    for out in (ROOT / "reports" / "figures" / "p18_nav_drawdown.png", ROOT / "BaoCao_DA2" / "hinh" / "nav_drawdown.png"):
        fig.savefig(out, dpi=200)
        print("->", out)


if __name__ == "__main__":
    main()
