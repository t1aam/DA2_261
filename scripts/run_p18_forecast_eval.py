"""Chấm tiêu chí ĐĂNG KÝ TRƯỚC cho B3/B4 sau 5 thay đổi tầng dự báo → reports/p18-forecast-eval.md.

    PYTHONPATH=. python scripts/run_p18_forecast_eval.py [--b3 RUN] [--b4 RUN] [--db PATH] [--out PATH]

Chỉ đọc DuckDB (read_only). IC = Spearman theo mốc của μ thô q_raw (mọi mã thuộc rổ VN30 lịch sử tại mốc, không qua bộ lọc S_i) với
lợi suất thực hiện Σ r_{t+1+shift..t+H+shift} trừ trung bình lát cắt. p một phía: bootstrap theo cụm mốc (như run_p17_forecast_eval.py,
seed 18, dịch về H0) và t Newey–West 1 trễ. Trong mẫu < 2022-01-01, ngoài mẫu ≥ 2022-01-01.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from app.backtest import experiments as E
from app.backtest import ic_test as IT
from app.config import ROOT, load_settings
from app.db import repository

SPLIT = pd.Timestamp("2022-01-01")
B, SEED = 5000, 18
H4_BAND = (0.67, 1.5)
P17_RUNS = [("baseline_20261208_0221", "B3"), ("proposed_20261208_0230", "B4")]
STOP = "DỪNG theo đăng ký trước"


def cluster_boot(num, den, null, b=B, seed=SEED):
    """Như run_p17_forecast_eval.cluster_boot: (ước lượng, lo, hi, p một phía của H1: > null), bootstrap theo cụm mốc."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan
    obs = num.sum() / den.sum()
    idx = np.random.default_rng(seed).integers(0, n, size=(b, n))
    bs = num[idx].sum(1) / den[idx].sum(1)
    p = (1 + np.sum(bs - obs + null >= obs)) / (b + 1)
    return float(obs), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p)


def boot_mean(x, null=0.0):
    x = np.asarray(pd.Series(x).dropna(), float)
    return cluster_boot(x, np.ones(len(x)), null)


def nw_one_sided(x, lags=1):
    r = IT.nw_tstat(np.asarray(pd.Series(x).dropna(), float), lags)
    p = r["p"] / 2 if r["t"] > 0 else 1 - r["p"] / 2 if np.isfinite(r["t"]) else np.nan
    return r["t"], p


def power(ic_series, ic_true=0.03):
    """Lực của kiểm định một phía 5% tại IC thật = ic_true, từ SD theo mốc quan sát (research §3.2)."""
    x = pd.Series(ic_series).dropna()
    if len(x) < 3:
        return np.nan
    se = x.std(ddof=1) / math.sqrt(len(x))
    return float(1 - norm.cdf(1.645 - ic_true / se)) if se > 0 else np.nan


def ic_by_date(qs, px, H, shift, members=None):
    """qs: {mốc: Series q theo mã}. IC Spearman theo mốc với y thực hiện trừ trung bình lát cắt; chỉ mã thuộc `members(mốc)` nếu cho."""
    out = {}
    for day, q in sorted(qs.items()):
        try:
            y = IT.realized(px, day, H, shift)
        except KeyError:
            continue
        if y is None:
            continue
        df = pd.DataFrame({"q": q.astype(float), "y": y.reindex(q.index).astype(float)}).dropna()
        if members is not None:
            df = df[df.index.isin(members(day))]
        df["y"] = df["y"] - df["y"].mean()
        if len(df) >= 3 and np.ptp(df["q"]) > 0 and np.ptp(df["y"]) > 0:
            out[day] = float(spearmanr(df["q"], df["y"])[0])
    return pd.Series(out, dtype=float)


def kept_table(views, px, H, shift, target):
    """Theo mốc, trên view được giữ: hits, n (q ≠ 0), tổng e²/ω và số view hợp lệ, số view giữ / tổng. e = y − q (y vượt trội lát cắt nếu target=excess)."""
    rows = {}
    for day, v in sorted(views.items()):
        try:
            y = IT.realized(px, day, H, shift)
        except KeyError:
            continue
        if y is None:
            continue
        y = y.reindex(v.index).astype(float)
        if target == "excess":
            y = y - y.mean()
        kept = v["kept"].fillna(False).astype(bool)
        d = pd.DataFrame({"q": v["q"].astype(float), "y": y, "w": v["omega"].astype(float)})[kept].dropna(subset=["q", "y"])
        h = d[d["q"] != 0]
        ok = d[np.isfinite(d["w"]) & (d["w"] > 0)]
        rows[day] = {"hits": float((np.sign(h["q"]) == np.sign(h["y"])).sum()), "n": float(len(h)),
                     "r_sum": float(((ok["y"] - ok["q"]) ** 2 / ok["w"]).sum()), "r_n": float(len(ok)),
                     "kept_n": float(kept.sum()), "all_n": float(len(v))}
    return pd.DataFrame.from_dict(rows, orient="index")


def part(s, oos):
    ix = pd.DatetimeIndex(s.index)
    return s[ix >= SPLIT] if oos else s[ix < SPLIT]


def kept_summary(views, px, H, shift, target):
    """Chỉ số trên view được giữ, ngoài mẫu: hit rate (+p), IC (+p), tỷ lệ giữ, TB e²/ω."""
    kt = part(kept_table(views, px, H, shift, target), True)
    hit = cluster_boot(kt[kt["n"] > 0]["hits"], kt[kt["n"] > 0]["n"], 0.5) if len(kt) else (np.nan,) * 4
    q = {d: v["q"].where(v["kept"].fillna(False).astype(bool)).dropna() for d, v in views.items()}
    ic = part(ic_by_date(q, px, H, shift), True)
    return {"hit": hit, "ic": boot_mean(ic), "n_ic": len(ic), "n_views": int(kt["n"].sum()) if len(kt) else 0,
            "kept_frac": kt["kept_n"].sum() / kt["all_n"].sum() if len(kt) and kt["all_n"].sum() else np.nan,
            "e2w": kt["r_sum"].sum() / kt["r_n"].sum() if len(kt) and kt["r_n"].sum() else np.nan}


def load_seed_q(conn, run_id, model):
    df = conn.cursor().execute("SELECT rebalance_date, ticker, seed, q_raw FROM model.views_members WHERE run_id = ? AND model = ?",
                               [run_id, model]).df()
    out = {}
    for (s, d), g in df.groupby(["seed", "rebalance_date"]):
        out.setdefault(int(s), {})[pd.Timestamp(d)] = g.set_index("ticker")["q_raw"]
    return out


def run_cfg(conn, run_id, settings):
    """(shift, target) từ dss.runs.config nếu có khoá views, ngược lại từ settings."""
    r = conn.cursor().execute("SELECT config FROM dss.runs WHERE run_id = ?", [run_id]).fetchone()
    cfg = json.loads(r[0]) if r and r[0] else {}
    v = cfg.get("views") or cfg.get("settings", {}).get("views") or settings.get("views", {})
    return int(v.get("label_shift", 0)), v.get("target", "raw"), "cấu hình run" if cfg.get("views") or cfg.get("settings") else "settings"


def latest_run(conn, prefix, model):
    r = conn.cursor().execute("SELECT run_id FROM model.views WHERE q_raw IS NOT NULL AND model = ? AND run_id LIKE ? "
                              "GROUP BY run_id ORDER BY run_id DESC LIMIT 1", [model, prefix + "%"]).fetchone()
    if r is None:
        raise SystemExit(f"không có run {prefix}* nào có q_raw trong model.views cho {model}")
    return r[0]


def evaluate_model(conn, rid, model, px, H, shift, target, members):
    views = E.load_views(conn, rid, model)
    ic = ic_by_date({d: v["q_raw"].dropna() for d, v in views.items()}, px, H, shift, members)
    seeds = {s: ic_by_date(q, px, H, shift, members) for s, q in load_seed_q(conn, rid, model).items()}
    seed_oos = {s: float(part(x, True).mean()) if len(part(x, True)) else np.nan for s, x in seeds.items()}
    ks = kept_summary(views, px, H, shift, target)
    ic_is, ic_oos = part(ic, False), part(ic, True)
    nw_t, nw_p = nw_one_sided(ic_oos)
    sv = pd.Series(seed_oos).dropna()
    res = {"run_id": rid, "model": model, "shift": shift, "target": target, "ic": ic, "n_is": len(ic_is), "n_oos": len(ic_oos),
           "is_mean": float(ic_is.mean()) if len(ic_is) else np.nan, "h1": boot_mean(ic_oos), "nw_t": nw_t, "nw_p": nw_p,
           "power": power(ic_oos), "sd_oos": float(ic_oos.std(ddof=1)) if len(ic_oos) > 1 else np.nan,
           "seed_oos": seed_oos, "seed_pos": int((sv > 0).sum()), "seed_n": len(sv),
           "seed_sd": float(sv.std(ddof=1)) if len(sv) > 1 else np.nan, "kept": ks, "e2w": ks["e2w"]}
    res["stop"] = not res["is_mean"] > 0
    res["h1_pass"] = bool(res["h1"][3] < 0.05 and res["h1"][0] > 0)
    res["h3_pass"] = res["seed_pos"] >= 4
    res["h4_pass"] = bool(H4_BAND[0] <= res["e2w"] <= H4_BAND[1])
    return res


def evaluate(db, b3=None, b4=None):
    conn = duckdb.connect(str(db), read_only=True)
    try:
        settings = load_settings()
        H = int(settings["portfolio"]["rebalance_every_h"])
        b3, b4 = b3 or latest_run(conn, "baseline_", "B3"), b4 or latest_run(conn, "proposed_", "B4")
        end = conn.execute("SELECT max(date) FROM market.prices_daily").fetchone()[0]
        px = repository.load_panel(end, conn=conn)
        cache = {}

        def members(day):
            if day not in cache:
                cache[day] = set(repository.load_members(day, conn=conn, universe="historical"))
            return cache[day]

        models = {}
        for rid, m in ((b3, "B3"), (b4, "B4")):
            sh, tg, src = run_cfg(conn, rid, settings)
            models[m] = evaluate_model(conn, rid, m, px, H, sh, tg, members)
            models[m]["cfg_src"] = src
        ctx = {}
        for rid, m in P17_RUNS:
            try:
                ctx[m] = {"run_id": rid, **kept_summary(E.load_views(conn, rid, m), px, H, 0, "raw")}
            except ValueError:
                ctx[m] = {"run_id": rid, "missing": True}
        a, b = models["B4"]["ic"], models["B3"]["ic"]
        common = a.index.intersection(b.index)
        d = part(a[common] - b[common], True)
        h2 = {"mean": float(d.mean()) if len(d) else np.nan, "p": boot_mean(d)[3], "n": len(d)}
        return {"models": models, "ctx": ctx, "h2": h2, "H": H, "end": str(end), "b3": b3, "b4": b4}
    finally:
        conn.close()


def f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def ci(t):
    return f"{f(t[0])} [{f(t[1])}; {f(t[2])}] p={f(t[3], 4)}"


def verdict(ok):
    return "ĐẠT" if ok else "KHÔNG ĐẠT"


def render(res, cmd, db):
    try:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip().splitlines()
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
        gnote = f"HEAD `{head}`, cây làm việc {'DIRTY (' + str(len(dirty)) + ' file đổi/chưa theo dõi)' if dirty else 'sạch'}"
    except OSError:
        gnote = "không đọc được git"
    M, H2 = res["models"], res["h2"]
    md = ["# p18 — chấm tiêu chí dự báo đăng ký trước (research §3.4)\n",
          (f"Sinh bởi `scripts/run_p18_forecast_eval.py` ngày {time.strftime('%Y-%m-%d %H:%M')} từ `{db}` (read_only). "
           f"B3 = `{res['b3']}`, B4 = `{res['b4']}`. Git: {gnote} (code có thể chưa commit; lệnh chạy ghi bên dưới). "
           f"Seed bootstrap {SEED}, {B} lần, theo cụm mốc, dịch về H0. H = {res['H']}; giá đến {res['end']}. "
           f"Shift/target: " + "; ".join(f"{m} = ({r['shift']}, {r['target']}) từ {r['cfg_src']}" for m, r in M.items()) + ". "
           "Trong mẫu < 2022-01-01, ngoài mẫu ≥ 2022-01-01 (đã từng được xem khi thiết kế P17; kiểm định sạch duy nhất là SHADOW tiến).\n"),
          f"Lệnh: `{cmd}`\n", "## Tiêu chí 0 (sơ bộ, trong mẫu)\n"]
    for m, r in M.items():
        md.append(f"- {m}: IC trung bình trong mẫu của ensemble q_raw = {f(r['is_mean'])} ({r['n_is']} mốc) → "
                  f"{'**' + STOP + '**: các số bên dưới của ' + m + ' chỉ để tham khảo, không dùng' if r['stop'] else 'ĐẠT (> 0), được xem ngoài mẫu'}")
    md.append("")
    for m, r in M.items():
        tag = " (chỉ để tham khảo, không dùng)" if r["stop"] else ""
        k = r["kept"]
        md += [f"## {m}{tag}\n", "| Chỉ số (ngoài mẫu) | Giá trị |", "|---|---|",
               f"| H1: IC q_raw mọi mã thuộc rổ, {r['n_oos']} mốc | {ci(r['h1'])} |",
               f"| H1: t Newey–West 1 trễ / p một phía | {f(r['nw_t'], 2)} / {f(r['nw_p'], 4)} |",
               f"| SD IC theo mốc / lực tại IC 0,03 | {f(r['sd_oos'])} / {f(r['power'], 2)} (lực ≈ 0,4 tại IC 0,03 theo §3.2) |",
               "| H3: IC theo seed | " + ", ".join(f"{s}: {f(v)}" for s, v in sorted(r["seed_oos"].items())) +
               f" → {r['seed_pos']}/{r['seed_n']} > 0; SD giữa seed {f(r['seed_sd'])} |",
               f"| H4: TB e²/ω trên view được giữ | {f(r['e2w'], 3)} (băng {H4_BAND[0]}–{H4_BAND[1]}) |",
               f"| View được giữ: hit rate ({k['n_views']} view) | {ci(k['hit'])} |",
               f"| View được giữ: IC ({k['n_ic']} mốc) | {ci(k['ic'])} |",
               f"| Tỷ lệ view được giữ (qua bộ lọc S_i) | {f(k['kept_frac'], 4)} |", ""]
    md += ["## Bối cảnh: run P17 (chỉ view được giữ; không có q_raw; shift 0, target raw)\n",
           "| Mô hình | run_id | Hit rate | IC (kept) | Tỷ lệ giữ | TB e²/ω |", "|---|---|---|---|---|---|"]
    for m, c in res["ctx"].items():
        md.append(f"| {m} | `{c['run_id']}` | NOT RUN (không có view trong DB) | | | |" if c.get("missing") else
                  f"| {m} | `{c['run_id']}` | {ci(c['hit'])} | {ci(c['ic'])} ({c['n_ic']} mốc) | {f(c['kept_frac'], 4)} | {f(c['e2w'], 3)} |")
    md += ["", "## Tóm tắt\n"]
    for m, r in M.items():
        ref = " [tham khảo, không dùng]" if r["stop"] else ""
        md += [f"- {m} tiêu chí 0 (IC trong mẫu > 0): **{verdict(not r['stop'])}**" + (f" — {STOP}" if r["stop"] else ""),
               f"- {m} H1 (p một phía < 0,05, IC > 0): **{verdict(r['h1_pass'])}**{ref}",
               f"- {m} H3 (≥ 4/5 seed IC > 0): **{verdict(r['h3_pass'])}**{ref} ({r['seed_pos']}/{r['seed_n']})",
               f"- {m} H4 (TB e²/ω ∈ [{H4_BAND[0]}; {H4_BAND[1]}]): **{verdict(r['h4_pass'])}**{ref} ({f(r['e2w'], 3)})"]
    md.append(f"- H2 (phụ, không là điều kiện đạt): IC(B4) − IC(B3) = {f(H2['mean'])} trên {H2['n']} mốc, p một phía = {f(H2['p'], 4)}"
              + (f" [tham khảo, không dùng: {STOP}]" if any(r["stop"] for r in M.values()) else ""))
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b3")
    ap.add_argument("--b4")
    ap.add_argument("--db")
    ap.add_argument("--out", default=str(ROOT / "reports" / "p18-forecast-eval.md"))
    a = ap.parse_args(argv)
    from app.db import engine
    db = a.db or str(engine.db_path())
    res = evaluate(db, a.b3, a.b4)
    cmd = "PYTHONPATH=. python scripts/run_p18_forecast_eval.py " + " ".join(sys.argv[1:] if argv is None else argv)
    text = render(res, cmd.strip(), db)
    Path(a.out).write_text(text, encoding="utf-8")
    print("->", a.out)
    return res


if __name__ == "__main__":
    main()
