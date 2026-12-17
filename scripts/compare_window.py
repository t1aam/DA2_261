"""So sánh chiến lược trên cửa sổ con (mặc định 2020-01-01 → hết dữ liệu) từ DuckDB, mở read_only.

Lấy run mới nhất mỗi chiến lược (`app.backtest.report.latest_runs`), NAV/turnover ngày từ dss.backtest_results, cắt cửa sổ,
chuẩn hoá NAV về 1 tại ngày đầu cửa sổ rồi tính lại bằng đúng `app.backtest.metrics.performance` (Sharpe ddof=1, r_f=0, MDD,
turnover năm hoá = tổng turnover / số phiên × 252, loại ngày dựng danh mục ban đầu nếu nằm trong cửa sổ).
Ghi reports/tables/window_<năm đầu>_<năm cuối>.{csv,md} và reports/figures/{compare_bars,equity_<năm đầu>_<năm cuối>}.png.
Dùng: python scripts/compare_window.py [--db PATH] [--start 2020-01-01] [--end YYYY-MM-DD] [--out DIR]
"""
import argparse
import sys
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.backtest import metrics as M
from app.backtest.report import latest_runs
from app.config import ROOT

ORDER = ("B0", "B1", "B2", "B3", "B4", "B5", "R", "R_B4", "J", "J_B4")
COLORS = dict(zip(ORDER, plt.get_cmap("tab10").colors, strict=True))
NOTE = ("NAV chuẩn hoá lại về 1 tại ngày đầu cửa sổ. Mô hình huấn luyện walk-forward từ 2018 nên không có nhìn trước; "
        "chỉ số tính lại bằng `app.backtest.metrics.performance` (r_f = 0, 252 phiên/năm).")


def load_series(conn, runs):
    out = {}
    for r in runs:
        if r["strategy"] not in ORDER:
            continue
        df = conn.execute("SELECT date, nav, turnover FROM dss.backtest_results WHERE run_id = ? AND strategy = ? ORDER BY date",
                          [r["run_id"], r["strategy"]]).df()
        if len(df):
            df["date"] = pd.to_datetime(df["date"])
            out[r["strategy"]] = (r["run_id"], df.set_index("date"))
    return out


def window_metrics(df, start=None, end=None):
    """df: cột nav, turnover theo ngày (toàn kỳ). Trả (dict chỉ số, NAV cửa sổ chuẩn hoá về 1)."""
    full_first = df.index[df["turnover"].fillna(0) > 0]
    init_day = full_first[0] if len(full_first) else None
    w = df.loc[(df.index >= pd.Timestamp(start)) if start else slice(None)]
    if end:
        w = w[w.index <= pd.Timestamp(end)]
    nav = w["nav"] / w["nav"].iloc[0]
    to = w["turnover"].fillna(0.0).copy()
    to.iloc[0] = 0.0
    p = M.performance(nav, to, initial_day=init_day if init_day in to.index else None)
    p.update(first=nav.index[0].date(), last=nav.index[-1].date())
    return p, nav


def build(conn, start, end):
    series = load_series(conn, latest_runs(conn))
    rows, navs = [], {}
    for s in ORDER:
        if s not in series:
            continue
        run_id, df = series[s]
        pw, nav = window_metrics(df, start, end)
        pf, _ = window_metrics(df)
        navs[s] = nav
        rows.append({"strategy": s, "run_id": run_id, "first": pw["first"], "last": pw["last"], "n_days": pw["n_days"],
                     "ann_return": pw["ann_return"], "ann_vol": pw["ann_vol"], "sharpe": pw["sharpe"],
                     "sortino": pw["sortino"], "mdd": pw["mdd"], "calmar": pw["calmar"],
                     "turnover_annual": pw["turnover_annual"], "full_first": pf["first"], "full_last": pf["last"],
                     "full_sharpe": pf["sharpe"], "full_mdd": pf["mdd"], "full_turnover_annual": pf["turnover_annual"]})
    return pd.DataFrame(rows), navs


def _fmt(x, pct=False, nd=2):
    if x is None or pd.isna(x):
        return "—"
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


def to_md(tab, start, end):
    cols = [("strategy", "Chiến lược", str), ("ann_return", "Lợi suất năm", "p"), ("ann_vol", "Biến động", "p"),
            ("sharpe", "Sharpe", "n"), ("sortino", "Sortino", "n"), ("mdd", "MaxDD", "p"), ("calmar", "Calmar", "n"),
            ("turnover_annual", "Turnover/năm", "p"), ("run_id", "run_id", str), ("first", "Đầu", str),
            ("last", "Cuối", str), ("n_days", "Số phiên", str)]
    lines = [f"# So sánh chiến lược, cửa sổ {start} → {end or 'hết dữ liệu'}", "",
             "| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in tab.to_dict("records"):
        lines.append("| " + " | ".join(str(r[k]) if f is str else _fmt(r[k], f == "p") for k, _, f in cols) + " |")
    return "\n".join(lines) + f"\n\n{NOTE}\n"


def figures(tab, navs, figdir, tag):
    names = list(tab["strategy"])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (win, full, title, pct) in zip(axs, [("sharpe", "full_sharpe", "Sharpe", False), ("mdd", "full_mdd", "MaxDD (%)", True),
                                                 ("turnover_annual", "full_turnover_annual", "Turnover/năm (%)", True)],
                                           strict=True):
        k = 100 if pct else 1
        for j, (col, hatch, lab) in enumerate([(full, "//", "Cả kỳ"), (win, "", f"Cửa sổ {tag}")]):
            vals = [(tab.loc[tab.strategy == s, col].iloc[0] or 0) * k for s in names]
            ax.bar([i + (j - 0.5) * 0.4 for i in range(len(names))], vals, 0.4, label=lab, hatch=hatch,
                   color=[COLORS[s] for s in names], edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(names)), names, rotation=45)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    handles = [Patch(facecolor="white", edgecolor="black", hatch="//", label="Cả kỳ"),
               Patch(facecolor="white", edgecolor="black", label=f"Cửa sổ {tag}")]
    fig.legend(handles=handles, loc="lower center", ncol=2)
    fig.suptitle("So sánh chiến lược: cả kỳ (vân chéo) và cửa sổ " + tag + " (đặc); màu theo chiến lược")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(figdir / "compare_bars.png", dpi=150)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for s, nav in navs.items():
        a1.plot(nav.index, nav, label=s, color=COLORS[s], lw=1.4)
        a2.plot(nav.index, nav / nav.cummax() - 1, color=COLORS[s], lw=1.0)
    a1.set_ylabel("NAV (chuẩn hoá = 1 tại ngày đầu)")
    a2.set_ylabel("Sụt giảm từ đỉnh")
    a2.set_xlabel("Ngày")
    a1.set_title(f"Đường vốn và sụt giảm, cửa sổ {tag}")
    a1.legend(ncol=5, fontsize=8)
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / f"equity_{tag}.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data/dss_vn30.duckdb"))
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=str(ROOT / "reports"))
    a = ap.parse_args(argv)
    conn = duckdb.connect(a.db, read_only=True)
    tab, navs = build(conn, a.start, a.end)
    conn.close()
    if tab.empty:
        sys.exit("Không có run backtest nào trong DB.")
    out = Path(a.out)
    tag = f"{tab['first'].min().year}_{tab['last'].max().year}"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "tables" / f"window_{tag}.csv", index=False)
    (out / "tables" / f"window_{tag}.md").write_text(to_md(tab, a.start, a.end), encoding="utf-8")
    figures(tab, navs, out / "figures", tag)
    print(tab[["strategy", "run_id", "first", "last", "n_days", "sharpe", "mdd", "turnover_annual"]].to_string(index=False))


if __name__ == "__main__":
    main()
