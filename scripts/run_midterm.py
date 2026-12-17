"""Thực nghiệm so sánh mở rộng cho báo cáo giữa kỳ (app/backtest/midterm.py), chỉ đọc NAV đã lưu, mở DuckDB read_only.

    PYTHONPATH=. DUCKDB_PATH=<bản sao> python scripts/run_midterm.py [--out reports]

Ghi reports/midterm_report.md, reports/tables/midterm_*.csv, reports/figures/midterm_*.png. Không huấn luyện, không gọi Jev.
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.backtest import experiments as E
from app.backtest import midterm as MT
from app.config import ROOT, load_settings
from app.db import engine

OKABE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
FIG_STRATS = ("B0", "B3", "B4", "B5", "R", "R_B4", "MV_ALWAYS")
COLOR = dict(zip(FIG_STRATS, OKABE, strict=True))
PCT = {"ann_return", "ann_vol", "mdd", "cvar95", "turnover_annual", "cost_pct_initial", "hit_vs_ref", "top1_share", "p_gt_ref"}
N_DIRICHLET, BOOT_B, BOOT_BLOCK = 10_000, 2000, 20


def fmt(v, col):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "∞" if isinstance(v, float) and v == np.inf else "—"
    if isinstance(v, (bool, np.bool_)):
        return "✓" if v else ""
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return f"{v:.2%}" if col in PCT else f"{v:.3f}"
    return str(v)


def md_table(df, index_names=None):
    df = df.reset_index()
    cols = list(df.columns)
    head = [str(c) if not isinstance(c, tuple) else " ".join(map(str, c)) for c in cols]
    if index_names:
        head[:len(index_names)] = index_names
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, c[-1] if isinstance(c, tuple) else c) for v, c in zip(row, cols, strict=True)) + " |")
    return "\n".join(lines)


def fig_rolling(roll, path):
    fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for ax, (key, lab, k) in zip(axs, [("sharpe", "Sharpe trượt 252 phiên", 1), ("mdd", "MDD trượt 252 phiên (%)", 100),
                                       ("excess", "Lợi suất 252 phiên vượt B5 (điểm %)", 100)], strict=True):
        for s in FIG_STRATS:
            if s == "B5" and key == "excess":
                continue
            ax.plot(roll[key].index, roll[key][s] * k, color=COLOR[s], lw=1.2, label=s)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.25)
    axs[0].legend(ncol=7, fontsize=8, loc="upper left")
    axs[0].set_title("Chỉ số trượt 252 phiên (cấu hình chính, rổ VN30 lịch sử)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cost(cs, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in FIG_STRATS:
        if s in cs.index.get_level_values("strategy"):
            x = cs.xs(s, level="strategy")["sharpe"]
            ax.plot(x.index, x.values, marker="o", ms=5, lw=1.5, color=COLOR[s], label=s)
    ax.axvline(1.0, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("Hệ số nhân phí k (k = 1: phí thật của run)")
    ax.set_ylabel("Sharpe toàn kỳ")
    ax.set_title("Độ nhạy phí hậu kiểm (xấp xỉ, bỏ qua phụ thuộc đường đi)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_mcda(dr, crit, front, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    d = dr.sort_values("mean_rank")
    a1.barh(d.index[::-1], d["mean_rank"][::-1], xerr=d["rank_std"][::-1], color=OKABE[0], ecolor="#555555", capsize=3)
    a1.set_xlabel("Hạng TOPSIS trung bình ± độ lệch chuẩn (1 = tốt nhất)")
    a1.set_title("TOPSIS qua 10.000 vectơ trọng số Dirichlet")
    a1.grid(axis="x", alpha=0.25)
    cluster = [s for s in crit.index if crit.loc[s, "sharpe"] < 0.2]
    for s in crit.index:
        on = bool(front[s])
        a2.scatter(crit.loc[s, "mdd"] * 100, crit.loc[s, "sharpe"], s=40 + 400 * crit.loc[s, "turnover_annual"] / crit["turnover_annual"].max(),
                   color=OKABE[1] if on else "#999999", edgecolor="black", linewidth=0.5, zorder=3)
        if s not in cluster:
            a2.annotate(s, (crit.loc[s, "mdd"] * 100, crit.loc[s, "sharpe"]), xytext=(6, 6), textcoords="offset points", fontsize=8)
    if cluster:
        a2.annotate(", ".join(cluster), (crit.loc[cluster, "mdd"].mean() * 100, crit.loc[cluster, "sharpe"].max()), xytext=(-60, 25),
                    textcoords="offset points", fontsize=7, arrowprops={"arrowstyle": "-", "color": "#777777"})
    a2.set_xlabel("MDD (%) — thấp hơn tốt hơn")
    a2.set_ylabel("Sharpe — cao hơn tốt hơn")
    a2.set_title("Pareto (Sharpe↑, MDD↓, turnover↓)\ncam = không bị trội; cỡ điểm ∝ turnover/năm")
    a2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "reports"))
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    rf, seed = settings["backtest"]["rf_annual"], settings["models"]["seed"]
    db = engine.db_path()
    conn = duckdb.connect(str(db), read_only=True)
    runs = MT.runs_by_universe(conn)
    main_runs = runs["historical"]
    nav, to, cost, full = MT.load_panel(conn, main_runs)
    close = MT.load_index(conn, "VN30")
    cur = runs.get("current")
    nav_cur = MT.load_panel(conn, cur)[0] if cur else None
    conn.close()

    pm = MT.split_metrics(nav, to, cost, rf)
    split = pm[["sharpe", "ann_return", "ann_vol", "mdd", "calmar", "sortino", "cvar95", "turnover_annual"]]
    split.to_csv(tdir / "midterm_split.csv")
    labels = MT.regime_labels(close)
    reg = MT.regime_table(nav, labels, "B5")
    reg.to_csv(tdir / "midterm_regime.csv")
    lab_ret = MT.return_regimes(labels, nav.index[1:])
    counts = pd.crosstab(lab_ret["trend"], lab_ret["vol"])
    roll = MT.rolling_stats(nav, MT.ROLL, "B5")
    pd.concat(roll, axis=1).to_csv(tdir / "midterm_rolling.csv")
    roll_sum = pd.DataFrame({"sharpe_min": roll["sharpe"].min(), "sharpe_median": roll["sharpe"].median(),
                             "sharpe_max": roll["sharpe"].max(), "mdd_max": roll["mdd"].max(),
                             "share_excess_pos": (roll["excess"] > 0).sum() / roll["excess"].notna().sum()})
    roll_sum.loc["B5", "share_excess_pos"] = np.nan
    roll_sum.to_csv(tdir / "midterm_rolling_summary.csv")
    cs = MT.cost_sensitivity(nav, cost)
    cs.to_csv(tdir / "midterm_cost_sensitivity.csv")
    fid = {s: float(np.max(np.abs(MT.cost_adjusted_nav(nav[s], cost[s], 1.0) / nav[s] - 1))) for s in cs.index.unique("strategy")}
    be = {}
    for s in cs.index.unique("strategy"):
        kb5, nb5 = MT.break_even(nav, cost, s, "B5")
        kb0, nb0 = MT.break_even(nav, cost, s, "B0")
        be[s] = {"k*_vs_B5": kb5, "ghi chú vs B5": nb5, "k*_vs_B0": kb0, "ghi chú vs B0": nb0}
    be = pd.DataFrame(be).T
    be.to_csv(tdir / "midterm_breakeven.csv")
    be = be.reindex([s for s in MT.ORDER if s in be.index])
    cs_wide = cs["sharpe"].unstack("k")
    cs_wide = cs_wide.reindex([s for s in MT.ORDER if s in cs_wide.index])
    cs_wide.columns = [f"k={k:g}" for k in cs_wide.columns]
    crit = full[list(E.CRITERIA)].astype(float)
    C = E.topsis(crit, E.CRITERIA).rename("topsis_C")
    _, dr = MT.dirichlet_ranks(crit, E.CRITERIA, N_DIRICHLET, seed)
    front = MT.pareto_front(crit, ("sharpe",), ("mdd", "turnover_annual")).rename("pareto")
    mcda = pd.concat([C, C.rank(ascending=False, method="average").rename("rank_equal_w"), dr, front,
                      crit[["sharpe", "mdd", "turnover_annual"]]], axis=1).sort_values("mean_rank")
    mcda.to_csv(tdir / "midterm_mcda.csv")
    if nav_cur is not None:
        surv = MT.survivorship_table(nav, nav_cur)
        surv.to_csv(tdir / "midterm_survivorship.csv")
    boot = MT.bootstrap_sharpe(nav, "B5", BOOT_BLOCK, BOOT_B, seed=seed)
    boot.to_csv(tdir / "midterm_bootstrap.csv")
    fig_rolling(roll, fdir / "midterm_rolling.png")
    fig_cost(cs, fdir / "midterm_cost_sensitivity.png")
    fig_mcda(dr, crit, front, fdir / "midterm_mcda.png")
    elapsed = time.time() - t0

    crit_txt = ", ".join(k + ("↑" if v else "↓") for k, v in E.CRITERIA.items())
    j_eq = {j: float((nav[j] - nav[r]).abs().max()) for j, r in (("J", "R"), ("J_B4", "R_B4")) if j in nav and r in nav}
    md = ["# Thực nghiệm so sánh mở rộng — báo cáo giữa kỳ\n",
          (f"Sinh tự động bởi `scripts/run_midterm.py` từ DuckDB `{db}` (mở read_only) lúc {time.strftime('%Y-%m-%d %H:%M')}; "
          f"chạy {elapsed:.0f}s. Mọi số tính lại từ NAV/turnover/cost đã lưu, không huấn luyện lại, không gọi Jev. r_f = {rf} (A25), "
          f"252 phiên/năm, seed = {seed}.\n"),
          "## Nguồn dữ liệu (cấu hình chính: rổ VN30 lịch sử, A63/A65)\n",
          md_table(pd.Series(main_runs, name="run_id").reindex([s for s in MT.ORDER if s in main_runs])
                   .rename_axis("chiến lược").to_frame()),
          ("\nMV_ALWAYS* chỉ có NAV trong `dss.experiment_results` (kind `minvar_nav`); turnover/chi phí theo giai đoạn của chúng là "
          "\"—\" và chúng không có trong phần độ nhạy phí. Chỉ số toàn kỳ của MV (TOPSIS) lấy từ kind `minvar` cùng run.\n"),
          (f"Lưu ý: NAV của J trùng hoàn toàn R và J_B4 trùng R_B4 (sai lệch tuyệt đối lớn nhất {j_eq}), nên mọi bảng dưới đây cho "
          "cùng số với cặp tương ứng; hình chỉ vẽ R/R_B4.\n"),
          f"## (a) Trong mẫu (≤ {MT.IS_END}) và ngoài mẫu (≥ {MT.OOS_START})\n",
          "Tính bằng `experiments.period_metrics` (NAV ngày liền trước đầu giai đoạn làm gốc; ngày dựng danh mục tách khỏi turnover).\n",
          md_table(split.swaplevel().sort_index(level=0, key=lambda i: i.map(lambda s: MT.ORDER.index(s) if s in MT.ORDER else 99)),
                   ["Chiến lược", "Giai đoạn"]),
          "\n## (b) Chế độ thị trường (A71)\n",
          (f"Nhãn ngày t của chỉ số VN30: lợi suất {MT.MOM_WIN} phiên > +{MT.MOM_THR:.0%} = Tăng, < −{MT.MOM_THR:.0%} = Giảm, còn lại "
          f"Đi ngang; biến động {MT.VOL_WIN} phiên (năm hoá) so với trung vị mở rộng của chính nó đến t → Cao/Thấp. Lợi suất ngày t "
          "của chiến lược nhận nhãn của phiên chỉ số liền TRƯỚC t (không dùng thông tin ngày t). hit_vs_ref = tỷ lệ ngày lợi suất "
          "chiến lược > B5. Số ngày theo nhãn (xu hướng × biến động):\n"),
          md_table(counts, ["Xu hướng"]),
          "\nChỉ số theo nhãn đơn (bảng tổ hợp đầy đủ: `reports/tables/midterm_regime.csv`):\n"]
    single = reg[reg.index.get_level_values("regime").str.contains(":")]
    piv = single[["ann_return", "sharpe", "hit_vs_ref"]].unstack("regime")
    piv = piv.reindex([s for s in MT.ORDER if s in piv.index])
    for key, title in (("ann_return", "Lợi suất năm hoá"), ("sharpe", "Sharpe"), ("hit_vs_ref", "Tỷ lệ ngày thắng B5")):
        t = piv[key].copy()
        t.columns = [c.split(": ")[1] if ": " in c else c for c in t.columns]
        t = t[[c for c in ("Tăng", "Đi ngang", "Giảm", "Cao", "Thấp") if c in t.columns]]
        if key != "sharpe":
            t = t.map(lambda v: f"{v:.2%}" if np.isfinite(v) else "—")
        md += [f"\n**{title}** (cột: xu hướng Tăng / Đi ngang / Giảm; biến động Cao / Thấp)\n",
               md_table(t.rename_axis("Chiến lược"), ["Chiến lược"])]
    md += ["\n## (c) Chỉ số trượt 252 phiên\n",
           "![rolling](figures/midterm_rolling.png)\n",
           "Tóm tắt (share_excess_pos = tỷ lệ cửa sổ có lợi suất 252 phiên vượt B5):\n",
           md_table(roll_sum.reindex([s for s in MT.ORDER if s in roll_sum.index]).rename(
               columns={"mdd_max": "mdd", "share_excess_pos": "hit_vs_ref"}).rename_axis("Chiến lược"), ["Chiến lược"]),
           "\n(cột mdd = MDD trượt lớn nhất; hit_vs_ref = tỷ lệ cửa sổ có lợi suất 252 phiên vượt B5)\n",
           "\n## (d) Độ nhạy phí giao dịch hậu kiểm\n",
           ("**Xấp xỉ**: r'_t = r_t + (1 − k)·cost_t / NAV_{t−1} với cost_t là chi phí VND ghi trong run (phí + thuế bán). Bỏ qua phụ thuộc "
           "đường đi: khối lượng lệnh, số lô, tiền mặt và quyết định của hệ luật được giữ như ở phí thật, nên đây không phải backtest "
           "lại với phí mới. Kiểm tra k = 1 tái tạo NAV gốc: sai lệch tương đối lớn nhất "
           f"{max(fid.values()):.2e}.\n"),
           "Sharpe toàn kỳ theo k:\n", md_table(cs_wide.rename_axis("Chiến lược"), ["Chiến lược"]),
           "\nĐiểm hoà vốn k* (Sharpe chiến lược = Sharpe đối chứng, cả hai cùng nhân phí k; tìm nghiệm trên [0, 10]):\n",
           md_table(be.rename_axis("Chiến lược"), ["Chiến lược"]),
           "\n![cost](figures/midterm_cost_sensitivity.png)\n",
           "## (e) Đa tiêu chí: TOPSIS, độ nhạy trọng số, Pareto\n",
           (f"8 tiêu chí như `experiments.CRITERIA` ({crit_txt}), chỉ số "
           f"toàn kỳ đã lưu. topsis_C: trọng số bằng nhau. Dirichlet(1,…,1): {N_DIRICHLET:,} vectơ trọng số, seed {seed}; hạng trung "
           "bình khi hoà (J ≡ R nên hai phương án luôn hoà, tỷ lệ hạng 1 chia đôi). Pareto trên (Sharpe↑, MDD↓, turnover/năm↓).\n"),
           md_table(mcda.rename_axis("Chiến lược"), ["Chiến lược"]),
           "\n![mcda](figures/midterm_mcda.png)\n",
           "## (f) Thiên lệch sống sót: rổ hiện hành vs rổ lịch sử\n"]
    if nav_cur is not None:
        md += [md_table(pd.Series(cur, name="run_id (rổ hiện hành)").reindex([s for s in MT.ORDER if s in cur])
                        .rename_axis("chiến lược").to_frame()),
               ("\nChỉ số toàn kỳ tính lại từ NAV bằng `metrics.performance` cho cả hai rổ; Δ = hiện hành − lịch sử (Δ Sharpe > 0, "
               "Δ MDD < 0: rổ hiện hành lạc quan hơn). Hai bộ kết thúc lệch nhau một phiên (xem run_id) và bộ hiện hành còn dùng bộ lọc "
               "view S_i > 0 thay vì A64 (A69a), nên Δ của B3/B4/R/R_B4/J/MV gộp cả hiệu ứng bộ lọc; B0/B1/B2/B5 chỉ khác rổ.\n"),
               md_table(surv.reindex([s for s in MT.ORDER if s in surv.index]).rename_axis("Chiến lược"), ["Chiến lược"])]
    else:
        md.append("NOT RUN — DB không có run rổ hiện hành (universe = current).")
    md += ["\n## (g) Bootstrap khối dừng của Sharpe (\"tập dữ liệu thứ hai\" tổng hợp)\n",
           (f"Stationary bootstrap (Politis–Romano, `stats.stationary_bootstrap_indices`), khối trung bình {BOOT_BLOCK} phiên, "
           f"{BOOT_B:,} lần lặp, seed {seed}, CÙNG chỉ số ngày cho mọi chiến lược (giữ tương quan chéo) trên lợi suất ngày toàn kỳ. "
           "lo/hi = CI 95% percentile của Sharpe năm hoá; p_gt_ref = tỷ lệ mẫu bootstrap có Sharpe chiến lược > Sharpe B5 (không phải "
           "p-value kiểm định; kiểm định chính thức xem `reports/stats_report.md`).\n"),
           md_table(boot.reindex([s for s in MT.ORDER if s in boot.index]).rename_axis("Chiến lược"), ["Chiến lược"]),
           "\n## (h) Thực nghiệm bổ sung p10–p11 (tóm tắt từ bảng đã sinh)\n",
           ("Mỗi dòng đọc nguyên số từ bảng CSV/XLSX của lần chạy thật tương ứng (không chạy lại ở đây); cách làm, giả định và kiểm định "
            "đầy đủ ở báo cáo riêng. p là LW bootstrap so với đối chứng ghi trong dòng (nhiều p cách nhau bởi '/', theo thứ tự các so "
            "sánh). Dòng 'NOT RUN' nghĩa là chưa có bảng kết quả.\n"),
           md_table(MT.extra_experiments(out / "tables").set_index("Thực nghiệm"), ["Thực nghiệm"]),
           "\n## Ghi chú\n",
           ("- A71 (ngưỡng chế độ thị trường) là giả định, xem `docs/ASSUMPTIONS.md`.\n"
           "- Nhiều so sánh cùng lúc trên cùng dữ liệu: các khác biệt nhỏ về Sharpe không nên đọc là có ý nghĩa thống kê.\n"
           "- CSV: `reports/tables/midterm_{split,regime,rolling,rolling_summary,cost_sensitivity,breakeven,mcda,survivorship,bootstrap}.csv`.\n")]
    (out / "midterm_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"xong sau {elapsed:.0f}s → {out / 'midterm_report.md'}")


if __name__ == "__main__":
    main()
