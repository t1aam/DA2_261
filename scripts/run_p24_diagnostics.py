"""Chẩn đoán D1–D3. Chỉ báo cáo, không đổi hệ thống chính.

    PYTHONPATH=. python scripts/run_p24_diagnostics.py --db <BẢN SAO CSDL> [--parts d1 d2 d3]

D1 hệ luật chấm theo mục tiêu (NAV đã lưu của r2_*); D2 baseline dự báo tuyến tính (IC, cùng nhãn và cách chấm của
`run_p18_forecast_eval`); D3 đối chứng dương: replay view oracle có nhiễu qua BL → MV và hệ luật (ghi run `p24pc_*` vào CSDL
được chỉ định — luôn dùng BẢN SAO). Kết quả: `reports/p24_diagnostics.md`, `runs/p24/diagnostics.json`.
"""
import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import ic_test as IT
from app.backtest.backtest import run_backtest
from app.config import ROOT, load_settings
from app.db import repository

_spec = importlib.util.spec_from_file_location("fe", ROOT / "scripts" / "run_p18_forecast_eval.py")
FE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FE)

RUN_B, RUN_P = "p22b_20261210_0055", "p22p_20261210_0126"
R2_B, R2_P = "r2_20261210_b", "r2_20261210_p"
END = "2026-11-23"
SPLIT = pd.Timestamp("2022-01-01")
L, SHIFT, Z = 60, 1, 1.96
RHOS, SEEDS = (0.0, 0.05, 0.10, 0.20), (0, 1, 2)
STRIDE = 5


def members_fn(conn):
    cache = {}

    def members(day):
        if day not in cache:
            cache[day] = set(repository.load_members(day, conn=conn, universe="historical"))
        return cache[day]
    return members


def excess_label(px, day, H, tickers):
    """Nhãn vượt trội lát cắt H phiên, dịch SHIFT, trên `tickers`; None nếu chưa đủ phiên."""
    y = IT.realized(px, day, H, SHIFT)
    if y is None:
        return None
    y = y.reindex(sorted(tickers)).astype(float).dropna()
    return y - y.mean()


def d1(conn):
    nav, _, _ = E.load_nav(conn, [R2_B, R2_P])
    full = E.load_full(conn, [R2_B, R2_P])
    H = 20
    rows = {}
    for s in ("B3", "R", "B4", "R_B4"):
        v = nav[s].dropna()
        r = np.log(v).diff().dropna()
        dd = 1 - v / v.rolling(252, min_periods=1).max()
        sig = (r.rolling(252, min_periods=60).std() * math.sqrt(252)).shift(1)
        lim = 1 - np.exp(-Z * sig)
        ok = lim.dropna().index
        rh = np.log(v.iloc[::H]).diff().dropna()
        k = max(1, math.ceil(0.05 * len(rh)))
        rows[s] = {"sharpe": float(full.loc[s, "sharpe"]), "mdd": float(full.loc[s, "mdd"]),
                   "dd_breach_share": float((dd[ok] > lim[ok]).mean()),
                   "dd_breach_share_oos": float((dd[ok][ok >= SPLIT] > lim[ok][ok >= SPLIT]).mean()),
                   "cvar95_H": float(-np.sort(rh.to_numpy())[:k].mean()),
                   "cost_pct_initial": float(full.loc[s, "cost_pct_initial"]),
                   "turnover_annual": float(full.loc[s, "turnover_annual"])}
    return rows


def ridge_q(px, lr, day, H, members, anchors_cache):
    """Ridge gộp mọi mã: đặc trưng = 60 lợi suất ngày gần nhất, nhãn vượt trội H phiên; mẫu s ≤ t − (H+1) (embargo), từ 2015."""
    idx = px.index
    i_t = idx.get_loc(day)
    X, Y = [], []
    for i_s in range(L, i_t - (H + 1) - SHIFT + 1, STRIDE):
        s = idx[i_s]
        if s not in anchors_cache:
            mem = members(s)
            y = excess_label(px.iloc[: i_s + SHIFT + H + 1], s, H, [c for c in mem if c in px.columns])
            f = lr.iloc[i_s - L + 1: i_s + 1].T
            anchors_cache[s] = (f, y)
        f, y = anchors_cache[s]
        if y is None or y.empty:
            continue
        ff = f.reindex(y.index).dropna()
        X.append(ff.to_numpy())
        Y.append(y.reindex(ff.index).to_numpy())
    X, Y = np.vstack(X), np.concatenate(Y)
    sx, sy = X.std(), Y.std()
    Xs, Ys = X / sx, (Y - Y.mean()) / sy
    mu = Xs.mean(0)
    Xc = Xs - mu
    w = np.linalg.solve(Xc.T @ Xc + 1.0 * np.eye(L), Xc.T @ Ys)
    mem = [c for c in members(day) if c in px.columns]
    ft = lr.iloc[i_t - L + 1: i_t + 1][mem].T.dropna()
    return pd.Series((ft.to_numpy() / sx - mu) @ w, index=ft.index)


def d2(conn, px, members):
    lr = np.log(px).diff()
    H = 20
    views = {m: E.load_views(conn, rid, m) for m, rid in (("B3", RUN_B), ("B4", RUN_P))}
    anchors = sorted(views["B3"])
    qs = {"mom60": {}, "rev20": {}, "ridge60": {}}
    cache = {}
    for d in anchors:
        i = px.index.get_loc(d)
        mem = [c for c in members(d) if c in px.columns]
        p = px.iloc[i][mem]
        qs["mom60"][d] = np.log(p / px.iloc[i - 60][mem]).dropna()
        qs["rev20"][d] = -np.log(p / px.iloc[i - 20][mem]).dropna()
        qs["ridge60"][d] = ridge_q(px, lr, d, H, members, cache)
    for m, v in views.items():
        qs[m] = {d: x["q_raw"].dropna() for d, x in v.items()}
    out = {}
    for name, q in qs.items():
        ic = FE.ic_by_date(q, px, H, SHIFT, members)
        ix = pd.DatetimeIndex(ic.index)
        ins, oos = ic[ix < SPLIT], ic[ix >= SPLIT]
        est, lo, hi, p = FE.boot_mean(oos)
        out[name] = {"n_is": len(ins), "n_oos": len(oos), "ic_is": float(ins.mean()), "ic_oos": est, "ci_lo": lo, "ci_hi": hi,
                     "p_oos": p, "power_003": FE.power(oos)}
    return out


def label_sd(px, members, H, cache):
    """sd(t): độ lệch chuẩn gộp của nhãn vượt trội H phiên tại các ngày s trong 252 phiên trước t với nhãn đã biết tại t."""
    idx = px.index

    def sd(day):
        i_t = idx.get_loc(day)
        ys = []
        for i_s in range(max(0, i_t - 252), i_t - H - SHIFT + 1, STRIDE):
            s = idx[i_s]
            if s not in cache:
                cache[s] = excess_label(px.iloc[: i_s + SHIFT + H + 1], s, H, [c for c in members(s) if c in px.columns])
            if cache[s] is not None:
                ys.append(cache[s].to_numpy())
        return float(np.concatenate(ys).std(ddof=1))
    return sd


def oracle_views(base_views, px, members, H, rho, seed, sd_of):
    rng = np.random.default_rng(seed)
    out = {}
    for d in sorted(base_views):
        tick = list(base_views[d].index)
        y = excess_label(px, d, H, [c for c in members(d) if c in px.columns])
        sd = sd_of(d)
        q = pd.Series(0.0, index=tick)
        if y is not None:
            eps = rng.standard_normal(len(y))
            s = rho * y.to_numpy() / sd + math.sqrt(1 - rho ** 2) * eps
            q.loc[y.index.intersection(tick)] = pd.Series(rho * sd * s, index=y.index).reindex(y.index.intersection(tick))
        df = pd.DataFrame({"q": q, "omega": (1 - rho ** 2) * sd ** 2, "skill": 1.0, "kept": True, "skill_raw": np.nan, "q_raw": q})
        out[d] = df
    return out


def d3(conn, px, members, log):
    s = load_settings()
    H = int(s["portfolio"]["rebalance_every_h"])
    base = E.load_views(conn, RUN_B, "B3")
    sd_of = label_sd(px, members, H, {})

    def run(views, rid):
        cls = E.replay_class("B3", views, tau="auto", s_min=0.0, omega="model", h=H, train_start=s["backtest"]["train_start"])
        bt = run_backtest({"B3": cls}, strategies=["B3", "R"], settings=s, profile="Cân bằng", run_id=rid, conn=conn, end=END)
        return {k: {m: float(bt.metrics[k]["performance"][m]) for m in ("sharpe", "ann_return", "mdd")} for k in ("B3", "R")}

    t0 = time.time()
    res = {"control": run(base, "p24pc_control")}
    log(f"control {res['control']} ({time.time() - t0:.0f}s)")
    ref = E.load_full(conn, [R2_B])["sharpe"].astype(float)
    for k in ("B3", "R"):
        if abs(res["control"][k]["sharpe"] - ref[k]) > 1e-5:
            raise SystemExit(f"control {k} Sharpe {res['control'][k]['sharpe']:.6f} ≠ {R2_B} {ref[k]:.6f}: sai cấu hình, dừng")
    for rho in RHOS:
        for seed in SEEDS:
            t0 = time.time()
            res[f"rho{rho}_s{seed}"] = run(oracle_views(base, px, members, H, rho, seed, sd_of), f"p24pc_r{rho}_s{seed}")
            log(f"rho {rho} seed {seed}: {res[f'rho{rho}_s{seed}']} ({time.time() - t0:.0f}s)")
    return res


def f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%".replace(".", ",")


def render(res, db, cmd):
    L_ = ["# P24 — Chẩn đoán bổ sung D1–D3 (2026-12-14)", "",
          "Đăng ký trước ở `PROGRESS.md` (Task: p24-hoan-thien), ghi trước khi chạy. Đây là chẩn đoán, không đổi hệ thống chính, "
          "không chọn lại tham số. Chạy trên bản sao CSDL (`" + str(db) + "`), lệnh `" + cmd + "`.", ""]
    if "d1" in res:
        L_ += ["## D1. Hệ luật chấm theo mục tiêu của nó", "",
               (f"NAV của `{R2_B}`, `{R2_P}` (hệ thống cuối). Hạn mức sụt giảm xấp xỉ R14: 1 − exp(−1,96·σ_năm), σ_năm = độ lệch chuẩn "
               "lợi suất ngày của CHÍNH chiến lược trong 252 phiên trước (nhân quả); sụt giảm so với đỉnh 252 phiên. CVaR95 trên lợi suất "
               "H = 20 phiên không chồng."), "",
               "| Chiến lược | Sharpe | MDD | Tỷ lệ phiên vượt hạn mức sụt giảm | từ 2022 | CVaR95 (H phiên) | Chi phí / vốn đầu | Turnover/năm |",
               "|---|---|---|---|---|---|---|---|"]
        for s, r in res["d1"].items():
            L_.append(f"| {s} | {f(r['sharpe'])} | {pct(r['mdd'])} | {pct(r['dd_breach_share'])} | {pct(r['dd_breach_share_oos'])} | "
                      f"{pct(r['cvar95_H'])} | {pct(r['cost_pct_initial'], 2)} | {pct(r['turnover_annual'])} |")
        L_.append("")
    if "d2" in res:
        L_ += ["## D2. Baseline dự báo tuyến tính", "",
               ("Cùng 111 mốc, nhãn vượt trội lát cắt H = 20 dịch 1 phiên, rổ historical, IC Spearman theo mốc (`run_p18_forecast_eval."
               "ic_by_date`), CI và p một phía bootstrap theo cụm mốc. B3/B4 chấm trên μ thô `q_raw` của run cuối. Ridge: 60 lợi suất ngày, "
               f"mẫu mỗi {STRIDE} phiên từ 2015, embargo H + 1, α = 1 trên đặc trưng chuẩn hoá. Lực: xác suất phát hiện IC thật = 0,03."), "",
               "| Dự báo | IC trong mẫu | IC ngoài mẫu | CI 95% | p một phía | Lực (IC 0,03) | Số mốc (trong/ngoài) |",
               "|---|---|---|---|---|---|---|"]
        for n, r in res["d2"].items():
            L_.append(f"| {n} | {f(r['ic_is'])} | {f(r['ic_oos'])} | [{f(r['ci_lo'])}; {f(r['ci_hi'])}] | {f(r['p_oos'])} | "
                      f"{f(r['power_003'], 2)} | {r['n_is']}/{r['n_oos']} |")
        L_.append("")
    if "d3" in res:
        d = res["d3"]
        L_ += ["## D3. Đối chứng dương: view oracle có nhiễu qua BL → MV và hệ luật", "",
               ("View Q = ρ·sd·s, s = ρ·y/sd + √(1−ρ²)·ε (y = nhãn vượt trội thực hiện, dữ liệu TƯƠNG LAI có chủ đích), ω = (1−ρ²)·sd², "
               "mọi view được giữ. Kiểm tra hệ thống, không phải chiến lược. Dòng `control` = replay view thật của run cuối "
               "(phải khớp Sharpe B3 0,656 / R 0,584)."), "",
               "| Cấu hình | Sharpe BL→MV | Sharpe hệ luật | Lợi suất năm BL→MV | Lợi suất năm hệ luật |", "|---|---|---|---|---|",
               (f"| control | {f(d['control']['B3']['sharpe'])} | {f(d['control']['R']['sharpe'])} | {pct(d['control']['B3']['ann_return'])} | "
               f"{pct(d['control']['R']['ann_return'])} |")]
        for rho in RHOS:
            for seed in SEEDS:
                k = f"rho{rho}_s{seed}"
                if k in d:
                    L_.append(f"| ρ = {f(rho, 2)}, seed {seed} | {f(d[k]['B3']['sharpe'])} | {f(d[k]['R']['sharpe'])} | "
                              f"{pct(d[k]['B3']['ann_return'])} | {pct(d[k]['R']['ann_return'])} |")
        ok = {lay: all(d[f"rho0.1_s{sd}"][lay]["sharpe"] > d[f"rho0.0_s{sd}"][lay]["sharpe"] for sd in SEEDS) for lay in ("B3", "R")}
        L_ += ["", (f"Tiêu chí đăng ký trước (Sharpe ρ = 0,10 > ρ = 0 ở cả 3 seed): BL→MV **{'ĐẠT' if ok['B3'] else 'KHÔNG ĐẠT'}**, "
               f"hệ luật **{'ĐẠT' if ok['R'] else 'KHÔNG ĐẠT'}**."), ""]
    return "\n".join(L_)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True, help="BẢN SAO CSDL (D3 ghi run p24pc_*)")
    ap.add_argument("--parts", nargs="+", default=["d1", "d2", "d3"])
    a = ap.parse_args()
    if "d3" in a.parts and load_settings()["backtest"]["universe"] != "historical":
        raise SystemExit("D3 cần rổ VN30 theo thời kỳ: đặt DSS_UNIVERSE=historical")
    out_json = ROOT / "runs" / "p24" / "diagnostics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    conn = duckdb.connect(a.db)

    def log(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)
    try:
        members = members_fn(conn)
        px = None
        if {"d2", "d3"} & set(a.parts):
            px = repository.load_panel(conn.execute("SELECT max(date) FROM market.prices_daily").fetchone()[0], conn=conn)
        if "d1" in a.parts:
            res["d1"] = d1(conn)
            log(f"D1 {res['d1']}")
        if "d2" in a.parts:
            res["d2"] = d2(conn, px, members)
            log(f"D2 {res['d2']}")
        if "d3" in a.parts:
            res["d3"] = d3(conn, px, members, log)
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        cmd = "PYTHONPATH=. python scripts/run_p24_diagnostics.py --db <bản sao> --parts " + " ".join(a.parts)
        (ROOT / "reports" / "p24_diagnostics.md").write_text(render(res, Path(a.db).name, cmd), encoding="utf-8")
        log("xong -> reports/p24_diagnostics.md")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
