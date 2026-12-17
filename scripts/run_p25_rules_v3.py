"""Luật v3 (bản thử riêng): argmax U_k trên các đoạn HOLD → T thay cho tập rời rạc {HOLD, 5 phương án}.

Không sửa app/, config/: trong tiến trình này thay `rule_decision` của `jev_gate` và bọc `generate_candidates` của `session` (lấy
μ_BL, Σ_BL, ctx của mốc đang quyết). Chạy trên BẢN SAO CSDL:

    DSS_UNIVERSE=historical PYTHONPATH=. python scripts/run_p25_rules_v3.py --db runs/p25/p25.duckdb

Kết quả: `reports/p25_rules_v3.md`, `runs/p25/results.json`. Không gọi Jev (mode OFF).
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import stats as ST
from app.backtest.backtest import run_backtest
from app.config import ROOT, load_settings
from app.db import repository
from app.dss import session as SS
from app.dss.decision import jev_gate as JG
from app.dss.decision import rule_decision as RD
from app.dss.decision.judge import Decision
from app.dss.decision.utility import utility
from app.dss.rules.engine import check_weights

_spec = importlib.util.spec_from_file_location("p24", ROOT / "scripts" / "run_p24_diagnostics.py")
P24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P24)

RUN_B, RUN_P, R2_B, R2_P, END, SPLIT = P24.RUN_B, P24.RUN_P, P24.R2_B, P24.R2_P, P24.END, P24.SPLIT
RHOS, SEEDS = P24.RHOS, P24.SEEDS
KS = (4, 16)
GRID = np.linspace(0.0, 1.0, 1001)[1:]
LAYERS = {"b": ("B3", RUN_B, "R", R2_B), "p": ("B4", RUN_P, "R_B4", R2_P)}
OUT = ROOT / "runs" / "p25"

_gen, _rule = SS.generate_candidates, JG.rule_decision
CUR, LOG, MODE = {}, [], {"v": "v3", "k": None}


def gen_hook(ctx, mu_bl, sigma_bl, pi, hist_returns=None, settings=None):
    """Như `generate_candidates`, giữ lại ctx, μ_BL, Σ_BL (kỳ hạn H) và tham số phí của mốc cho `rule_v3`."""
    CUR.update(ctx=ctx, mu=np.asarray(mu_bl, dtype=float), S=np.asarray(sigma_bl, dtype=float), p=settings["portfolio"])
    return _gen(ctx, mu_bl, sigma_bl, pi, hist_returns, settings=settings)


def u_rows(W, w_h, lam, k, hold=False):
    """U_k từng hàng của W, cùng công thức `utility` + `_metrics` (chi phí = phí·‖Δ‖₁ + thuế·bán; HOLD không tốn phí)."""
    mu, S, p = CUR["mu"], CUR["S"], CUR["p"]
    D = W - w_h
    cost = 0.0 if hold else p["fee_rate"] * np.abs(D).sum(1) + p["sell_tax"] * np.maximum(-D, 0).sum(1)
    var = np.maximum(np.einsum("ij,jk,ik->i", W, S, W), 0.0)
    return W @ mu - cost / k - lam / 2 * var


def rule_v3(feas, soft, hold_cand=None, *, risk_lambda=None, cost_k=1.0, cvar_reduce=True, dd_reduce=True):
    """Luật v3 (đăng ký trước). Các nhánh khác nhánh argmax U_k của v2 (HOLD không khả thi, R12/R14 giảm rủi ro, thiếu λ)
    giữ nguyên quyết định v2. MODE v = 'v2': chỉ xét α = 1 (phải tái tạo đúng v2)."""
    k = MODE["k"] or cost_k
    base = _rule(feas, soft, hold_cand, risk_lambda=risk_lambda, cost_k=k, cvar_reduce=cvar_reduce, dd_reduce=dd_reduce)
    soft2 = soft if dd_reduce else [e for e in soft if e.rule_id != "R14"]
    if (risk_lambda is None or "HOLD" not in feas or RD._has(soft2, "R14", None)
            or (cvar_reduce and RD._has(soft2, "R12", "HOLD"))):
        return base
    lam, ctx = risk_lambda, CUR["ctx"]
    w_h = np.asarray(feas["HOLD"].weights, dtype=float)
    u_hold = float(u_rows(w_h[None], w_h, lam, k, hold=True)[0])
    if abs(u_hold - utility(feas["HOLD"], lam, k)) > 1e-12:
        raise SystemExit(f"U_k(HOLD) tính lại {u_hold} ≠ utility {utility(feas['HOLD'], lam, k)}")
    best = ("HOLD", 0.0, u_hold, w_h, 0)
    cash = 1.0 - float(w_h.sum())
    for n in RD.ORDER:
        if n not in feas or RD._has(soft2, "R14", n):
            continue
        T = np.asarray(feas[n].weights, dtype=float)
        u_T = float(u_rows(T[None], w_h, lam, k)[0])
        if abs(u_T - utility(feas[n], lam, k)) > 1e-12:
            raise SystemExit(f"U_k({n}) tính lại {u_T} ≠ utility {utility(feas[n], lam, k)}")
        if MODE["v"] == "v2":
            a, W, u = np.array([1.0]), T[None], np.array([u_T])
        else:
            a = GRID
            W = (1 - a)[:, None] * (w_h + cash * T)[None] + a[:, None] * T[None]
            W[-1] = T
            u = u_rows(W, w_h, lam, k)
        j, back = int(np.argmax(u)), 0
        while j < len(a) - 1 and check_weights(W[j], ctx, None, n):
            j, back = j + 1, back + 1
        if u[j] > best[2] or (u[j] == best[2] and best[0] == "HOLD"):
            best = (n, float(a[j]), float(u[j]), W[j].copy(), back)
    n, a, u, w, back = best
    LOG.append({"date": str(ctx.as_of), "target": n, "alpha": a, "gain": u - u_hold, "back": back, "v2": base.portfolio})
    if n == "HOLD":
        return RD._out(feas, "HOLD", "HOLD", "hệ luật v3: giữ nguyên")
    if a == 1.0:
        return RD._out(feas, "REBALANCE", n, f"hệ luật v3: chuyển hẳn sang {n}")
    return Decision("RULES", "REBALANCE", n, "RULES", w, blend={"HOLD": 1 - a, n: a},
                    reasons=[f"hệ luật v3: đi {a:.3f} quãng đường HOLD → {n} (U_k +{u - u_hold:.4%} so với HOLD)"])


def sharpe(x):
    return float(x.mean() / x.std() * np.sqrt(252))


def summarize(conn, bt, rid, model, strat, log):
    full = E.load_full(conn, [rid])
    out = {}
    for s in (model, strat):
        nav = bt.nav[s].dropna()
        x = nav.pct_change().dropna()
        rh = np.log(nav.iloc[::20]).diff().dropna().to_numpy()
        kk = max(1, int(np.ceil(0.05 * len(rh))))
        out[s] = {"sharpe": float(full.loc[s, "sharpe"]), "is": sharpe(x[x.index < SPLIT]), "oos": sharpe(x[x.index >= SPLIT]),
                  "ann_return": float(full.loc[s, "ann_return"]), "mdd": float(full.loc[s, "mdd"]),
                  "cvar95_H": float(-np.sort(rh)[:kk].mean()), "cost_pct_initial": float(full.loc[s, "cost_pct_initial"]),
                  "turnover_annual": float(full.loc[s, "turnover_annual"]),
                  "viol": int(bt.metrics[s]["operations"]["hard_violations"])}
    a = np.array([e["alpha"] for e in log]) if log else np.array([])
    out["decisions"] = {"n": len(log), "hold": int((a == 0).sum()), "partial": int(((a > 0) & (a < 1)).sum()),
                        "full": int((a == 1).sum()), "alpha_median_partial": float(np.median(a[(a > 0) & (a < 1)])) if ((a > 0) & (a < 1)).any() else None,
                        "backoff": int(sum(e["back"] > 0 for e in log)), "v2_mismatch": int(sum((e["target"] if e["alpha"] > 0 else "HOLD") != e["v2"] for e in log))}
    return out, bt.nav[strat].pct_change().dropna(), bt.nav[model].pct_change().dropna()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True, help="BẢN SAO CSDL (ghi run p25_*)")
    a = ap.parse_args()
    s = load_settings()
    if s["backtest"]["universe"] != "historical":
        raise SystemExit("cần rổ VN30 theo thời kỳ: đặt DSS_UNIVERSE=historical")
    if Path(a.db).resolve() == (ROOT / "data" / "dss_vn30.duckdb").resolve():
        raise SystemExit("không chạy trên CSDL chính: dùng bản sao")
    H = int(s["portfolio"]["rebalance_every_h"])
    SS.generate_candidates, JG.rule_decision = gen_hook, rule_v3
    OUT.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(a.db)
    res, rets = {"real": {}, "pc": {}, "sens": {}}, {}

    def log(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)

    def run(model, views, strat, rid, mode="v3", k=None):
        MODE.update(v=mode, k=k)
        LOG.clear()
        cls = E.replay_class(model, views, tau="auto", s_min=0.0, omega="model", h=H, train_start=s["backtest"]["train_start"])
        t0 = time.time()
        bt = run_backtest({model: cls}, strategies=[model, strat], settings=s, profile="Cân bằng", run_id=rid, conn=conn, end=END)
        o, r_rule, r_bl = summarize(conn, bt, rid, model, strat, list(LOG))
        log(f"{rid}: {model} {o[model]['sharpe']:.4f} / {strat} {o[strat]['sharpe']:.4f}, quyết định {o['decisions']} ({time.time() - t0:.0f}s)")
        return o, r_rule, r_bl

    try:
        views = {lay: E.load_views(conn, run, model) for lay, (model, run, _, _) in LAYERS.items()}
        for lay, (model, _, strat, r2) in LAYERS.items():
            ref = E.load_full(conn, [r2])["sharpe"].astype(float)
            ctl, r_v2, r_bl = run(model, views[lay], strat, f"p25_ctl_v2_{lay}", mode="v2")
            for st in (model, strat):
                if abs(ctl[st]["sharpe"] - ref[st]) > 1e-5:
                    raise SystemExit(f"{st} {ctl[st]['sharpe']:.6f} ≠ {r2} {ref[st]:.6f}: wrapper sai, dừng")
            if ctl["decisions"]["v2_mismatch"]:
                raise SystemExit(f"chế độ v2 chọn khác rule_decision ở {ctl['decisions']['v2_mismatch']} mốc: dừng")
            v3, r_v3, _ = run(model, views[lay], strat, f"p25_v3_{lay}")
            res["real"][lay] = {"v2": ctl, "v3": v3,
                                "p_v3_vs_v2": ST.sharpe_diff_boot(r_v3.to_numpy(), r_v2.to_numpy(), M=4999, seed=20261114)["p"],
                                "p_v3_vs_bl": ST.sharpe_diff_boot(r_v3.to_numpy(), r_bl.to_numpy(), M=4999, seed=20261114)["p"],
                                "p_bl_vs_v3": ST.sharpe_diff_boot(r_bl.to_numpy(), r_v3.to_numpy(), M=4999, seed=20261114)["p"]}
            rets[lay] = {"v2": r_v2, "v3": r_v3, "bl": r_bl}
        members = P24.members_fn(conn)
        px = repository.load_panel(conn.execute("SELECT max(date) FROM market.prices_daily").fetchone()[0], conn=conn)
        sd_of = P24.label_sd(px, members, H, {})
        d3 = json.loads((ROOT / "runs" / "p24" / "diagnostics.json").read_text(encoding="utf-8"))["d3"]
        for rho in RHOS:
            for seed in SEEDS:
                key = f"rho{rho}_s{seed}"
                o, _, _ = run("B3", P24.oracle_views(views["b"], px, members, H, rho, seed, sd_of), "R", f"p25pc_r{rho}_s{seed}")
                if abs(o["B3"]["sharpe"] - d3[key]["B3"]["sharpe"]) > 1e-5:
                    raise SystemExit(f"{key}: B3 {o['B3']['sharpe']:.6f} ≠ p24 {d3[key]['B3']['sharpe']:.6f}: dừng")
                res["pc"][key] = {"B3": o["B3"]["sharpe"], "R_v2": d3[key]["R"]["sharpe"], "R_v3": o["R"]["sharpe"],
                                  "decisions": o["decisions"]}
        for k in KS:
            for lay, (model, _, strat, _) in LAYERS.items():
                o, _, _ = run(model, views[lay], strat, f"p25_k{k}_{lay}", k=k)
                res["sens"][f"k{k}_{lay}"] = {"sharpe": o[strat]["sharpe"], "oos": o[strat]["oos"], "mdd": o[strat]["mdd"],
                                              "cost_pct_initial": o[strat]["cost_pct_initial"], "decisions": o["decisions"]}
    finally:
        conn.close()
        SS.generate_candidates, JG.rule_decision = _gen, _rule
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.concat({f"{lay}|{n}": x for lay, d in rets.items() for n, x in d.items()}, axis=1).to_csv(OUT / "returns.csv")
    (ROOT / "reports" / "p25_rules_v3.md").write_text(render(res, Path(a.db).name), encoding="utf-8")
    log("xong -> reports/p25_rules_v3.md")


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%".replace(".", ",")


def verdict(res):
    pc = res["pc"]
    a = all(pc[f"rho0.1_s{sd}"]["R_v3"] > pc[f"rho0.0_s{sd}"]["R_v3"] for sd in SEEDS)
    b = c = d = True
    for lay, (model, _, strat, _) in LAYERS.items():
        v2, v3 = res["real"][lay]["v2"], res["real"][lay]["v3"]
        b &= v3[strat]["sharpe"] >= v2[strat]["sharpe"] and v3[strat]["oos"] >= v2[strat]["oos"]
        c &= v3[strat]["cost_pct_initial"] < v3[model]["cost_pct_initial"] and v3[strat]["mdd"] <= v2[strat]["mdd"] + 0.02
        d &= v3[strat]["viol"] == 0
    return {"a": a, "b": b, "c": c, "d": d}


def yn(x):
    return "ĐẠT" if x else "KHÔNG ĐẠT"


def render(res, db):
    ok = verdict(res)
    L_ = ["# P25 — Luật v3: chuyển một phần theo U_k (bản thử riêng, 2026-12-14)", "",
          ("Đăng ký trước ở `PROGRESS.md` (Task: p25-rules-v3), ghi trước khi chạy. Hệ thống chính, luận văn và tag `nop-da2-20261214` "
           f"không đổi; chạy trên bản sao CSDL `{db}`, Jev OFF, view thật replay của `{RUN_B}` / `{RUN_P}`. "
           "Lệnh: `DSS_UNIVERSE=historical PYTHONPATH=. python scripts/run_p25_rules_v3.py --db <bản sao>`."), "",
          ("Luật v3 thay bước chọn argmax U_k trên {HOLD, 5 phương án} bằng argmax U_k trên các đoạn nối HOLD với từng phương án khả thi "
           "(α = 0 là HOLD, α = 1 là phương án). Cùng U_k, λ, k = 8, phí, thuế; quyết định là tổ hợp lồi của hai phương án đã qua luật cứng. "
           "Thiết kế sau khi đã thấy D3 của p24, nên không phải bằng chứng ngoài mẫu."), "",
          (f"Kiểm cài đặt: wrapper ở chế độ α ∈ {{0; 1}} tái tạo đúng Sharpe của `{R2_B}` / `{R2_P}` (sai số ≤ 1e-5, 0 mốc chọn khác v2); "
           "U_k tính lại khớp `utility` ≤ 1e-12; B3 trong 12 run đối chứng dương trùng D3 của p24."), "",
          "## View thật", "",
          "| Lớp | Chiến lược | Sharpe | Trong mẫu | Từ 2022 | Lợi suất năm | MDD | CVaR95 (20 phiên) | Chi phí / vốn đầu | Turnover/năm | HOLD / một phần / hẳn |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lay, (model, _, strat, _) in LAYERS.items():
        r = res["real"][lay]
        for name, o, st in ((model, r["v3"], model), (f"{strat} v2", r["v2"], strat), (f"{strat} v3", r["v3"], strat)):
            m = o[st]
            dec = o["decisions"]
            mix = f"{dec['hold']} / {dec['partial']} / {dec['full']}" if st == strat else "–"
            L_.append(f"| {model} | {name} | {f(m['sharpe'])} | {f(m['is'])} | {f(m['oos'])} | {pct(m['ann_return'])} | {pct(m['mdd'])} | "
                      f"{pct(m['cvar95_H'])} | {pct(m['cost_pct_initial'], 2)} | {pct(m['turnover_annual'])} | {mix} |")
    L_ += ["", "p hai phía Ledoit–Wolf bootstrap cho hiệu Sharpe (M = 4999, chỉ báo cáo): " + "; ".join(
        f"{LAYERS[lay][2]} v3 so với v2 p = {f(r['p_v3_vs_v2'])}, so với {LAYERS[lay][0]} p = {f(r['p_v3_vs_bl'])}"
        for lay, r in res["real"].items()) + ".", "",
           "Số mốc HOLD / một phần / hẳn đếm trên các mốc HOLD khả thi; các mốc còn lại tái cân bằng bắt buộc (A12) như v2.", ""]
    L_ += ["## Đối chứng dương (view oracle có nhiễu, lặp D3 của p24)", "",
           "| ρ, seed | Sharpe BL→MV | Hệ luật v2 | Hệ luật v3 | HOLD / một phần / hẳn (v3) |", "|---|---|---|---|---|"]
    for k, r in res["pc"].items():
        rho, sd = k[3:].split("_s")
        dd = r["decisions"]
        L_.append(f"| ρ = {f(float(rho), 2)}, seed {sd} | {f(r['B3'])} | {f(r['R_v2'])} | {f(r['R_v3'])} | {dd['hold']} / {dd['partial']} / {dd['full']} |")
    L_ += ["", "## Tiêu chí đăng ký trước", "",
           f"- (a) Đối chứng dương, Sharpe ρ = 0,10 > ρ = 0 ở cả 3 seed: **{yn(ok['a'])}**",
           f"- (b) View thật, cả hai lớp, Sharpe toàn kỳ và từ 2022 không thấp hơn v2: **{yn(ok['b'])}**",
           f"- (c) Chi phí thấp hơn lớp BL tương ứng và MDD không quá v2 + 2 điểm %: **{yn(ok['c'])}**",
           f"- (d) 0 vi phạm luật cứng: **{yn(ok['d'])}**",
           f"- Kết luận: **{'v3 ĐẠT cả bốn tiêu chí' if all(ok.values()) else 'v3 KHÔNG đạt đủ tiêu chí → giữ v2'}**.", "",
           "## Độ nhạy k (chỉ báo cáo, không dùng để chọn)", "",
           "| Cấu hình | Sharpe | Từ 2022 | MDD | Chi phí / vốn đầu | HOLD / một phần / hẳn |", "|---|---|---|---|---|---|"]
    for k, r in res["sens"].items():
        dd = r["decisions"]
        L_.append(f"| {k} | {f(r['sharpe'])} | {f(r['oos'])} | {pct(r['mdd'])} | {pct(r['cost_pct_initial'], 2)} | {dd['hold']} / {dd['partial']} / {dd['full']} |")
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    main()
