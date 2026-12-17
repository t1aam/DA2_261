"""Tinh chỉnh siêu tham số sơ bộ với giao thức lồng: chọn trên dữ liệu ≤ 2021-12-31, chấm trên ≥ 2022-01-01.

    env PYTHONPATH=. DSS_UNIVERSE=historical DUCKDB_PATH=<bản sao> python scripts/run_hparam_probe.py [--part A B] [--epochs 15]

A. Mức dự báo: lưới B3 (hidden × lr × L) và B4 (hidden × emb_dim × lr), huấn luyện lại tại các mốc thưa (`app/models/hparam.py`),
   chấm IC/hit/MAE/log loss hướng; chọn theo IC trung bình trên mốc trong mẫu. Song song nhiều tiến trình (BLAS 1 luồng; B4 tự đặt
   4 luồng torch trong fit), kết quả không phụ thuộc thứ tự chạy.
B. Mức danh mục: replay view B3 đã lưu của run baseline mới nhất (không huấn luyện lại), lưới τ × hồ sơ λ cho B3 và R; chọn ô có
   Sharpe trong mẫu lớn nhất, chấm ngoài mẫu, LW bootstrap so với ô mặc định (τ 0,025, Cân bằng).
Không đổi config/settings.yaml. Ghi reports/hparam_report.md, reports/tables/hparam_*.csv, reports/figures/hparam_ic.png.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import stats as S
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine
from app.db import repository as R
from app.models import hparam as HP
from app.models.hypernet_lstm import HypernetLSTMViews
from app.models.views import LSTMViews

OUT = Path(__file__).resolve().parents[1] / "reports"
SEL_START, SEL_END, TEST_START = "2019-01-01", "2021-12-31", "2022-01-01"
DEFAULTS = {"B3": {"hidden": 16, "lr": 0.01, "lookback": 60}, "B4": {"hidden": 16, "emb_dim": 4, "lr": 0.003}}
TAUS = [0.01, 0.025, 0.05, 0.1]
PROFILES = ["Thận trọng", "Cân bằng", "Tăng trưởng"]
BL_BASE = (0.025, "Cân bằng")
ANN, BOOT_SEED, BOOT_M = 252, 20261125, 4999
_W = {}


def make_b3(cfg, epochs, patience=None):
    """B3 với cấu hình lưới (L = lookback), các tham số khác theo settings."""
    return LSTMViews(hidden=cfg["hidden"], lr=cfg["lr"], lookback=cfg["lookback"], epochs=epochs, patience=patience)


def make_b4(cfg, epochs, patience=None):
    """B4 với cấu hình lưới; hyper_hidden, L, ... theo settings."""
    return HypernetLSTMViews(hidden=cfg["hidden"], emb_dim=cfg["emb_dim"], lr=cfg["lr"], epochs=epochs, patience=patience)


def _init(data):
    _W.update(data)


def _task(job):
    model, cfg, k, epochs = job
    a = _W["anchors"].iloc[k]
    day, pos = a["date"], int(a["pos"])
    uni, mem = _W["universe"][k], _W["members"][k]
    mk = partial(make_b3 if model == "B3" else make_b4, epochs=epochs, patience=_W["patience"])
    t0 = time.time()
    rec = HP.anchor_record(mk, cfg, _W["returns"], _W["market"], (day, pos), _W["H"], uni, mem, _W["window"])
    return model, HP.config_id(cfg), a["split"], day, rec, time.time() - t0


def load_probe_data(conn, settings, n_sel, n_test):
    """Lợi suất (rổ backtest), chỉ số, mốc, rổ huấn luyện (giá ≠ NaN tại t, như run_backtest) và rổ chấm (thành viên tại t)."""
    uni_kind = settings["backtest"]["universe"]
    ret = R.load_returns("2100-01-01", conn=conn)
    px = R.load_panel("2100-01-01", conn=conn)
    if R.has_members(conn, uni_kind):
        keep = set(R.load_member_tickers(uni_kind, conn=conn))
        px = px[[c for c in px.columns if c in keep]]
    ret = ret[[c for c in px.columns if c in ret.columns]]
    H = settings["portfolio"]["rebalance_every_h"]
    anchors = HP.make_anchors(ret.index, H, n_sel, n_test, SEL_START, SEL_END, TEST_START)
    universe, members = [], []
    for d in anchors["date"]:
        row = px.loc[d] if d in px.index else px.loc[:d].iloc[-1]
        universe.append([c for c in ret.columns if np.isfinite(row.get(c, np.nan))])
        members.append(R.load_members(d, conn=conn, universe=uni_kind))
    return {"returns": ret, "market": R.load_index("2100-01-01", conn=conn).astype(float), "anchors": anchors, "H": H,
            "universe": universe, "members": members}


def run_probe(data, epochs, workers_b3, workers_b4, log=print):
    """-> (records list, timing s). B3 chạy trước (cấu hình nặng trước), rồi B4."""
    out, t_all = [], {}
    n = len(data["anchors"])
    for model, spec, workers in (("B3", HP.B3_GRID, workers_b3), ("B4", HP.B4_GRID, workers_b4)):
        cfgs = HP.grid(spec)
        cost = (lambda c: c["lookback"] * c["hidden"]) if model == "B3" else (lambda c: c["hidden"])
        jobs = [(model, c, k, epochs) for c in sorted(cfgs, key=cost, reverse=True) for k in range(n)]
        t0 = time.time()
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(data,)) as ex:
            for i, f in enumerate(as_completed([ex.submit(_task, j) for j in jobs]), 1):
                out.append(f.result())
                if i % 10 == 0 or i == len(jobs):
                    log(f"{model}: {i}/{len(jobs)} fit, {time.time() - t0:.0f}s")
        t_all[model] = time.time() - t0
    return out, t_all


def probe_tables(records):
    """(bảng điểm config × split, bảng IC theo mốc)."""
    rows, ic_rows = [], []
    df = pd.DataFrame(records, columns=["model", "config_id", "split", "date", "rec", "secs"])
    for (m, cid, sp), g in df.groupby(["model", "config_id", "split"], sort=False):
        rows.append({"model": m, "config_id": cid, "split": sp, "n_anchors": len(g), **HP.score(list(g["rec"])),
                     "fit_secs_mean": g["secs"].mean()})
    for _, r in df.iterrows():
        ic_rows.append({"model": r.model, "config_id": r.config_id, "split": r.split, "date": r.date.date(),
                        "ic": HP.anchor_ic(r.rec), "epochs_run": r.rec["epochs_run"], "best_epoch": r.rec["best_epoch"],
                        "fit_secs": r.secs})
    return pd.DataFrame(rows), pd.DataFrame(ic_rows)


def paired_ic(ic, model, a, b, split="test"):
    """Hiệu IC theo mốc (a − b) trên `split`: (trung bình, t, số mốc)."""
    x = ic[(ic.model == model) & (ic.split == split)].pivot(index="date", columns="config_id", values="ic")
    d = (x[a] - x[b]).dropna()
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float(d.mean()) if len(d) else None, None, len(d)
    return float(d.mean()), float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d)


def run_bl_grid(conn, settings, run_prefix, log=print):
    """Replay view B3 của run baseline mới nhất trên lưới τ × hồ sơ; -> (src, {(τ, hồ sơ): (nav, turnover, cost)}, timing)."""
    src = E.resolve_sources(conn)["B3"]
    views = E.load_views(conn, src, "B3")
    nav0 = E.load_nav(conn, [src])[0]
    out, timing = {}, {}
    for tau in TAUS:
        for prof in PROFILES:
            cell = {**E.BASE, "tau": tau, "profile": prof}
            s = E.cell_settings(cell, settings)
            cls = E.replay_class("B3", views, tau=tau, h=s["portfolio"]["rebalance_every_h"], train_start=s["backtest"]["train_start"])
            t0 = time.time()
            bt = run_backtest({"B3": cls}, strategies=["B3", "R"], settings=s, profile=prof,
                              run_id=f"{run_prefix}_tau{tau}_{prof}", conn=conn)
            timing[(tau, prof)] = time.time() - t0
            out[(tau, prof)] = tuple(getattr(bt, a)[["B3", "R"]] for a in ("nav", "turnover", "cost"))
            log(f"τ={tau} {prof}: {timing[(tau, prof)]:.0f}s")
    fid = {k: E.max_rel_diff(out[BL_BASE][0][k], nav0[k]) for k in ("B3", "R")}
    if max(fid.values()) > E.TOL:
        raise RuntimeError(f"ô mặc định không tái tạo NAV run gốc {src}: {fid}")
    return src, out, timing, fid


def bl_tables(cells, rf):
    """(bảng chỉ số ô × chiến lược × giai đoạn, ô chọn {chiến lược: (τ, hồ sơ)}, bảng kiểm định)."""
    rows = []
    for (tau, prof), v in cells.items():
        pm = E.period_metrics(*v, periods=E.BAND_PERIODS, rf_annual=rf)
        for (period, strat), r in pm.to_dict("index").items():
            rows.append({"tau": tau, "profile": prof, "strategy": strat, "period": period, **r})
    tab = pd.DataFrame(rows)
    ins = tab[tab.period == "trong mẫu"]
    chosen, tests = {}, []
    for strat in ("B3", "R"):
        g = ins[ins.strategy == strat].reset_index(drop=True)
        best = g.loc[int(g["sharpe"].astype(float).idxmax())]
        chosen[strat] = (float(best.tau), best.profile)
        ra = cells[chosen[strat]][0][strat].pct_change().loc[TEST_START:].dropna()
        rb = cells[BL_BASE][0][strat].pct_change().loc[TEST_START:].dropna()
        t = {"strategy": strat, "chosen_tau": chosen[strat][0], "chosen_profile": chosen[strat][1], "n_days": len(ra)}
        if chosen[strat] != BL_BASE:
            res = S.sharpe_diff_boot(ra.to_numpy(), rb.to_numpy(), M=BOOT_M, seed=BOOT_SEED)
            t.update(sharpe_chosen=res["sr1"] * np.sqrt(ANN), sharpe_default=res["sr2"] * np.sqrt(ANN),
                     delta_annual=res["delta"] * np.sqrt(ANN), p_boot=res["p"], p_hac=res["p_hac"], block=res["b"])
        tests.append(t)
    return tab, chosen, pd.DataFrame(tests)


def fmt(v, d=3):
    """Số -> chuỗi (n/a nếu thiếu)."""
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def figure(scores, path):
    """IC trong mẫu (trục x) vs IC ngoài mẫu (trục y) của từng cấu hình, B3 và B4; đánh dấu mặc định và cấu hình chọn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, m in zip(axes, ("B3", "B4"), strict=True):
        s = scores[scores.model == m].pivot(index="config_id", columns="split", values="ic_spearman")
        if s.empty:
            continue
        sel = HP.select(scores[scores.model == m])
        dflt = HP.config_id(DEFAULTS[m])
        ax.scatter(s["sel"], s["test"], color="#8a8f98", s=28, label="cấu hình lưới")
        ax.scatter(s.loc[dflt, "sel"], s.loc[dflt, "test"], color="#1f6feb", s=70, marker="s", label="mặc định")
        ax.scatter(s.loc[sel, "sel"], s.loc[sel, "test"], color="#d1242f", s=90, marker="*", label="chọn (IC trong mẫu max)")
        ax.axhline(0, color="#444", lw=0.6)
        ax.axvline(0, color="#444", lw=0.6)
        ax.set_xlabel("IC Spearman TB — mốc trong mẫu (2019–2021)")
        ax.set_ylabel("IC Spearman TB — mốc ngoài mẫu (≥ 2022)")
        ax.set_title(f"{m}: {len(s)} cấu hình")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(meta, scores, ic, bl, chosen, tests):
    """Markdown báo cáo (mọi số kèm run_id/seed/cấu hình trong phần đầu)."""
    L = ["# Tinh chỉnh siêu tham số sơ bộ (A72)", "",
         (f"Sinh bởi `scripts/run_hparam_probe.py`, run_id `{meta['run_id']}`, seed mô hình {meta['seed']}, rổ `{meta['universe']}`, "
         f"DB bản sao (`DUCKDB_PATH`). Không đổi `config/settings.yaml`. Giao thức lồng: chọn trên dữ liệu ≤ {SEL_END}, chấm trên ≥ {TEST_START}."), ""]
    if scores is not None:
        a = meta["anchors"]
        L += ["## A. Mức dự báo (huấn luyện lại tại mốc thưa)", "",
              f"- Mốc trong mẫu ({(a.split == 'sel').sum()}): " + ", ".join(str(d.date()) for d in a[a.split == "sel"].date),
              f"- Mốc ngoài mẫu ({(a.split == 'test').sum()}): " + ", ".join(str(d.date()) for d in a[a.split == "test"].date),
              f"- Mốc cách nhau ≥ H = {meta['H']} phiên; nhãn mốc trong mẫu kết thúc ≤ {SEL_END}; fit tại t dùng embargo/3 khúc của `views.py`.",
              (f"- Rút gọn vì ngân sách CPU (A72): epochs tối đa {meta['epochs']} (chính: 30), patience {meta['patience']} (chính: 5), huấn luyện trên "
              f"{meta['window']} phiên cuối ≤ t (chính: cửa sổ mở rộng từ 2015); "
              f"số epoch chạy TB: B3 {fmt(meta['epochs_run'].get('B3'), 1)}, B4 {fmt(meta['epochs_run'].get('B4'), 1)}."),
              "- Chấm trên μ thô của mọi mã hợp lệ thuộc rổ tại t (không qua bộ lọc S_i); log loss hướng p = Φ(q/√ω), mốc ngẫu nhiên ln 2 = 0,693.",
              (f"- Thời gian: B3 {meta['timing'].get('B3', 0) / 60:.1f} phút, B4 {meta['timing'].get('B4', 0) / 60:.1f} phút "
              f"({meta['workers']} tiến trình)."), ""]
        for m in ("B3", "B4"):
            s = scores[scores.model == m]
            if s.empty:
                continue
            sel, dflt = HP.select(s), HP.config_id(DEFAULTS[m])
            L += [f"### {m}", "", "| cấu hình | IC trong mẫu | t | IC ngoài mẫu | t | hit ngoài | MAE ngoài | log loss ngoài | tỷ lệ mã có S_i>0 |",
                  "|---|---|---|---|---|---|---|---|---|"]
            w = s.pivot(index="config_id", columns="split")
            for cid in w.sort_values(("ic_spearman", "sel"), ascending=False).index:
                tag = " **(chọn)**" if cid == sel else (" *(mặc định)*" if cid == dflt else "")
                r = w.loc[cid]
                L.append(f"| `{cid}`{tag} | {fmt(r[('ic_spearman', 'sel')])} | {fmt(r[('ic_t', 'sel')], 2)} | {fmt(r[('ic_spearman', 'test')])} | "
                         f"{fmt(r[('ic_t', 'test')], 2)} | {fmt(r[('hit_rate', 'test')])} | {fmt(r[('mae', 'test')], 4)} | "
                         f"{fmt(r[('log_loss_dir', 'test')])} | {fmt(r[('kept_frac', 'test')], 2)} |")
            d, t, n = paired_ic(ic, m, sel, dflt)
            L += ["", f"Chọn `{sel}` (IC trong mẫu lớn nhất). Ngoài mẫu, IC(chọn) − IC(mặc định) theo mốc: trung bình {fmt(d)}, "
                  f"t = {fmt(t, 2)} trên {n} mốc." if sel != dflt else "Cấu hình chọn trùng mặc định.", ""]
    if bl is not None:
        L += ["## B. Mức danh mục: τ × hồ sơ λ (replay view B3, không huấn luyện lại)", "",
              (f"Nguồn view: `{meta['bl_source']}`; run_id các ô: `{meta['run_id']}_tau<τ>_<hồ sơ>` trong DB bản sao. g_max = 0,40 cho mọi ô "
              f"(như lưới `experiments.GRID`), chỉ λ (và hạn mức CVaR/MDD của hồ sơ) đổi. Ô mặc định tái tạo NAV run gốc: sai số tương đối "
              f"lớn nhất {max(meta['bl_fid'].values()):.1e}. Thời gian {meta['bl_secs'] / 60:.1f} phút ({len(TAUS) * len(PROFILES)} ô)."), "",
              "| chiến lược | τ | hồ sơ | Sharpe trong | Sharpe ngoài | MDD ngoài | turnover/năm ngoài |", "|---|---|---|---|---|---|---|"]
        w = bl.pivot_table(index=["strategy", "tau", "profile"], columns="period", values=["sharpe", "mdd", "turnover_annual"], aggfunc="first")
        for (st, tau, prof), r in w.iterrows():
            tag = " **(chọn)**" if chosen[st] == (tau, prof) else (" *(mặc định)*" if (tau, prof) == BL_BASE else "")
            L.append(f"| {st} | {tau} | {prof}{tag} | {fmt(r[('sharpe', 'trong mẫu')])} | {fmt(r[('sharpe', 'ngoài mẫu')])} | "
                     f"{fmt(r[('mdd', 'ngoài mẫu')])} | {fmt(r[('turnover_annual', 'ngoài mẫu')])} |")
        L += ["", f"Kiểm định Ledoit–Wolf (bootstrap khối tròn, M = {BOOT_M}, seed {BOOT_SEED}) trên lợi suất ngày ngoài mẫu, ô chọn vs mặc định:", "",
              "| chiến lược | ô chọn | ngày | Sharpe chọn | Sharpe mặc định | Δ | p bootstrap | p HAC |", "|---|---|---|---|---|---|---|---|"]
        for _, t in tests.iterrows():
            if "p_boot" in t and pd.notna(t.get("p_boot")):
                L.append(f"| {t.strategy} | τ {t.chosen_tau}, {t.chosen_profile} | {t.n_days} | {fmt(t.sharpe_chosen)} | {fmt(t.sharpe_default)} | "
                         f"{fmt(t.delta_annual)} | {fmt(t.p_boot)} | {fmt(t.p_hac)} |")
            else:
                L.append(f"| {t.strategy} | trùng mặc định | {t.n_days} | – | – | 0 | – | – |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    """Điểm vào."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--n-sel", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--window", type=int, default=750, help="số phiên cuối ≤ t dùng huấn luyện (0 = mở rộng)")
    ap.add_argument("--workers-b3", type=int, default=8)
    ap.add_argument("--workers-b4", type=int, default=6)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    settings = load_settings()
    stamp = time.strftime("%Y%m%d_%H%M")
    out = Path(a.out)
    for d in ("tables", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    meta = {"run_id": f"hparam_{stamp}", "seed": settings["models"]["seed"], "universe": settings["backtest"]["universe"],
            "epochs": a.epochs, "patience": a.patience, "window": a.window or None, "workers": f"B3 {a.workers_b3}, B4 {a.workers_b4}"}
    conn = engine.get_conn()
    scores = ic = bl = chosen = tests = None
    if "A" in a.part:
        data = load_probe_data(conn, settings, a.n_sel, a.n_test)
        data.update(patience=a.patience, window=a.window or None)
        meta.update(anchors=data["anchors"], H=data["H"])
        print(data["anchors"].to_string())
        recs, meta["timing"] = run_probe(data, a.epochs, a.workers_b3, a.workers_b4)
        scores, ic = probe_tables(recs)
        meta["epochs_run"] = ic.groupby("model")["epochs_run"].mean().to_dict()
        scores.insert(0, "run_id", meta["run_id"])
        scores.to_csv(out / "tables" / "hparam_probe_scores.csv", index=False)
        ic.to_csv(out / "tables" / "hparam_probe_anchor_ic.csv", index=False)
        figure(scores, out / "figures" / "hparam_ic.png")
    if "B" in a.part:
        t0 = time.time()
        meta["bl_source"], cells, _, meta["bl_fid"] = run_bl_grid(conn, settings, meta["run_id"])
        meta["bl_secs"] = time.time() - t0
        bl, chosen, tests = bl_tables(cells, settings["backtest"]["rf_annual"])
        bl.insert(0, "run_id", meta["run_id"])
        bl.to_csv(out / "tables" / "hparam_bl_grid.csv", index=False)
        tests.to_csv(out / "tables" / "hparam_bl_tests.csv", index=False)
    (out / "hparam_report.md").write_text(report(meta, scores, ic, bl, chosen, tests), encoding="utf-8")
    cfg = {k: v for k, v in meta.items() if k != "anchors"}
    (out / "tables" / "hparam_run_config.json").write_text(json.dumps(cfg, default=str, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in cfg.items()}, default=str, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
