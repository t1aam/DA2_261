"""Thực nghiệm so sánh mở rộng cho báo cáo giữa kỳ, CHỈ tính lại từ NAV đã lưu trong DuckDB (không huấn luyện, không gọi Jev).

Gồm: trong/ngoài mẫu, chế độ thị trường, cửa sổ trượt 252 phiên, độ nhạy phí hậu kiểm, TOPSIS + Dirichlet Monte Carlo,
tập Pareto, thiên lệch sống sót (rổ hiện hành vs lịch sử) và bootstrap khối dừng của Sharpe. Hàm thuần nhận DataFrame
ngày × chiến lược; hàm `load_*` đọc DB (kết nối truyền vào, nên mở read_only).
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from app.backtest import experiments as E
from app.backtest import metrics as M
from app.backtest import stats

ANN = M.ANN
ORDER = ("B0", "B1", "B2", "B3", "B4", "B5", "R", "R_B4", "J", "J_B4", "MV_ALWAYS", "MV_ALWAYS_B4")
MV = ("MV_ALWAYS", "MV_ALWAYS_B4")
RUN_PREFIX = ("baseline_", "proposed_", "jevE_")
IS_END, OOS_START = "2021-12-31", "2022-01-01"
SPLIT = {"trong mẫu": ("1900-01-01", IS_END), "ngoài mẫu": (OOS_START, "2100-01-01")}
MOM_WIN, MOM_THR, VOL_WIN = 60, 0.05, 20
TREND = ("Tăng", "Đi ngang", "Giảm")
COST_K = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
ROLL = 252


def _universe(cfg):
    return ((cfg or {}).get("backtest") or {}).get("universe", "current")


def runs_by_universe(conn):
    """{universe: {chiến lược: run_id}}: run mới nhất (created_at) mỗi chiến lược trong ORDER, chỉ run tiền tố RUN_PREFIX;
    MV_ALWAYS* lấy từ run exp_* mới nhất có kind minvar_nav, universe theo run nguồn B3 của nó."""
    df = conn.execute("SELECT DISTINCT b.run_id, b.strategy, r.created_at, r.config FROM dss.backtest_results b "
                      "JOIN dss.runs r USING (run_id) ORDER BY r.created_at, b.run_id").df()
    out = {}
    for row in df.to_dict("records"):
        if row["strategy"] in ORDER and row["run_id"].startswith(RUN_PREFIX):
            out.setdefault(_universe(json.loads(row["config"] or "{}")), {})[row["strategy"]] = row["run_id"]
    exp = conn.execute("SELECT DISTINCT e.run_id, r.created_at, r.config FROM dss.experiment_results e JOIN dss.runs r USING (run_id) "
                       "WHERE e.kind = 'minvar_nav' ORDER BY r.created_at").fetchall()
    for rid, _, cfg in exp:
        src = json.loads(cfg)["source_runs"]["B3"]
        u = _universe(json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = ?", [src]).fetchone()[0]))
        for s in MV:
            out.setdefault(u, {})[s] = rid
    return out


def load_panel(conn, runmap):
    """(nav, turnover, cost, full): DataFrame ngày × chiến lược; MV_ALWAYS* chỉ có NAV (turnover/cost = NaN);
    full = chiến lược × chỉ số toàn kỳ đã lưu (dss.backtest_metrics; MV từ dss.experiment_results kind minvar)."""
    navs, tos, costs, full = {}, {}, {}, {}
    for s, rid in runmap.items():
        if s in MV:
            m = json.loads(conn.execute("SELECT metrics FROM dss.experiment_results WHERE run_id = ? AND kind = 'minvar_nav' "
                                        "AND strategy = ?", [rid, s]).fetchone()[0])
            nav = pd.Series(m["nav"], index=pd.to_datetime(m["date"]), dtype=float)
            navs[s], tos[s], costs[s] = nav, nav * np.nan, nav * np.nan
            full[s] = json.loads(conn.execute("SELECT metrics FROM dss.experiment_results WHERE run_id = ? AND kind = 'minvar' "
                                              "AND strategy = ?", [rid, s]).fetchone()[0])
            continue
        df = conn.execute("SELECT date, nav, turnover, cost FROM dss.backtest_results WHERE run_id = ? AND strategy = ? ORDER BY date",
                          [rid, s]).df()
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        navs[s], tos[s], costs[s] = df["nav"], df["turnover"], df["cost"]
        m = json.loads(conn.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = ? AND strategy = ?", [rid, s]).fetchone()[0])
        full[s] = {**m["performance"], **m["extended"]}
    cols = [s for s in ORDER if s in navs]
    frame = (lambda d: pd.DataFrame(d)[cols])
    return frame(navs), frame(tos), frame(costs), pd.DataFrame(full).T.loc[cols]


def load_index(conn, code="VN30"):
    """Series giá đóng cửa chỉ số theo ngày."""
    df = conn.execute("SELECT date, close FROM market.index_daily WHERE index_code = ? ORDER BY date", [code]).df()
    return pd.Series(df["close"].to_numpy(dtype=float), index=pd.to_datetime(df["date"]))


def split_metrics(nav, turnover, cost, rf_annual=0.0, periods=None):
    """experiments.period_metrics trên SPLIT; chiến lược không có turnover/cost (MV) → turnover_annual, cost_pct_initial = NaN."""
    no_tc = [s for s in nav.columns if turnover[s].isna().all()]
    pm = E.period_metrics(nav, turnover.fillna(0.0), cost.fillna(0.0), periods or SPLIT, rf_annual)
    for s in no_tc:
        pm.loc[pm.index.get_level_values("strategy") == s, ["turnover_annual", "cost_pct_initial"]] = np.nan
    return pm


def regime_labels(close, mom_win=MOM_WIN, thr=MOM_THR, vol_win=VOL_WIN):
    """DataFrame theo ngày t: trend (Tăng/Giảm/Đi ngang theo lợi suất mom_win phiên đến t), vol (Cao/Thấp: biến động vol_win
    phiên đến t so với trung vị MỞ RỘNG của chính nó đến t). Chỉ dùng dữ liệu ≤ t; thiếu lịch sử → NaN."""
    mom = close / close.shift(mom_win) - 1.0
    vol = close.pct_change().rolling(vol_win).std(ddof=1) * np.sqrt(ANN)
    med = vol.expanding().median()
    trend = pd.Series(np.where(mom > thr, "Tăng", np.where(mom < -thr, "Giảm", "Đi ngang")), index=close.index).where(mom.notna())
    v = pd.Series(np.where(vol > med, "Cao", "Thấp"), index=close.index).where(vol.notna())
    return pd.DataFrame({"mom": mom, "vol20": vol, "vol_median": med, "trend": trend, "vol": v})


def return_regimes(labels, index):
    """Nhãn cho lợi suất ngày t (NAV_{t-1} → NAV_t) = nhãn của phiên chỉ số gần nhất TRƯỚC t (không dùng chính ngày t)."""
    lab = labels[["trend", "vol"]]
    return pd.merge_asof(pd.DataFrame(index=pd.DatetimeIndex(index, name="date")), lab, left_index=True, right_index=True,
                         allow_exact_matches=False)


def regime_table(nav, labels, ref="B5"):
    """(chế độ, chiến lược) × [n_days, ann_return, sharpe, hit_vs_ref]; chế độ = từng nhãn trend, từng nhãn vol, và tổ hợp."""
    r = nav.pct_change().iloc[1:]
    lab = return_regimes(labels, r.index)
    groups = {f"Xu hướng: {t}": lab["trend"] == t for t in TREND}
    groups |= {f"Biến động: {v}": lab["vol"] == v for v in ("Cao", "Thấp")}
    groups |= {f"{t} × vol {v}": (lab["trend"] == t) & (lab["vol"] == v) for t in TREND for v in ("Cao", "Thấp")}
    rows = {}
    for g, mask in groups.items():
        x = r[mask.to_numpy()]
        for s in r.columns:
            v = x[s].dropna()
            n = len(v)
            sd = v.std(ddof=1) if n > 1 else np.nan
            rows[(g, s)] = {"n_days": n,
                            "ann_return": float(np.prod(1 + v) ** (ANN / n) - 1) if n else np.nan,
                            "sharpe": float(v.mean() / sd * np.sqrt(ANN)) if n > 1 and sd > 0 else np.nan,
                            "hit_vs_ref": float((x[s] > x[ref]).loc[v.index].mean()) if n and s != ref else np.nan}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["regime", "strategy"])


def rolling_stats(nav, win=ROLL, ref="B5"):
    """{sharpe, mdd, excess}: DataFrame ngày × chiến lược trên cửa sổ win phiên lợi suất (MDD dương; excess = lợi suất tích luỹ
    win phiên của chiến lược − của ref)."""
    r = nav.pct_change()
    sharpe = r.rolling(win).mean() / r.rolling(win).std(ddof=1) * np.sqrt(ANN)
    mdd = nav.rolling(win + 1).apply(lambda a: -(a / np.maximum.accumulate(a) - 1).min(), raw=True)
    cum = nav / nav.shift(win) - 1
    return {"sharpe": sharpe, "mdd": mdd, "excess": cum.sub(cum[ref], axis=0)}


def cost_adjusted_nav(nav, cost, k):
    """NAV với phí nhân k (xấp xỉ, bỏ qua phụ thuộc đường đi của khối lượng lệnh): r'_t = r_t + (1 − k)·cost_t / NAV_{t−1}."""
    r = nav.pct_change() + (1.0 - k) * cost / nav.shift(1)
    out = nav.iloc[0] * (1.0 + r.iloc[1:]).cumprod()
    return pd.concat([nav.iloc[:1], out])


def _sharpe(nav):
    r = nav.pct_change().dropna()
    return float(r.mean() / r.std(ddof=1) * np.sqrt(ANN))


def cost_sensitivity(nav, cost, ks=COST_K):
    """(k, chiến lược) × [sharpe, ann_return, mdd] với phí nhân k (chỉ chiến lược có cột cost)."""
    rows = {}
    for s in nav.columns:
        if cost[s].isna().all():
            continue
        for k in ks:
            p = M.performance(cost_adjusted_nav(nav[s], cost[s], k))
            rows[(k, s)] = {"sharpe": p["sharpe"], "ann_return": p["ann_return"], "mdd": p["mdd"]}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["k", "strategy"])


def break_even(nav, cost, s, ref, kmax=10.0):
    """k* ≥ 0 để Sharpe(s, k*) = Sharpe(ref, k*) (cả hai phí nhân k). Trả (k*, ghi chú): s kém hơn ref ngay ở k = 0 → (0, 'kém
    ngay cả khi miễn phí'); vẫn hơn ở kmax → (inf, '> kmax'); s là ref → (nan, '—')."""
    if s == ref:
        return np.nan, "—"
    f = (lambda k: _sharpe(cost_adjusted_nav(nav[s], cost[s], k)) - _sharpe(cost_adjusted_nav(nav[ref], cost[ref], k)))
    f0, f1 = f(0.0), f(kmax)
    if f0 <= 0 and f1 <= 0:
        return 0.0, "kém ngay cả khi miễn phí"
    if f0 > 0 and f1 > 0:
        return np.inf, f"> {kmax:g}"
    k = brentq(f, 0.0, kmax, xtol=1e-6)
    return float(k), ("hơn khi k < k*" if f0 > 0 else "hơn khi k > k*")


def dirichlet_ranks(df, benefit, n=10_000, seed=0):
    """Monte Carlo trọng số Dirichlet(1,…,1) cho TOPSIS (experiments.topsis): trả (ranks (n × m) hạng trung bình khi hoà,
    1 = tốt nhất; bảng chiến lược × [top1_share, mean_rank, rank_std]). top1_share chia đều cho các phương án hoà hạng 1."""
    W = np.random.default_rng(seed).dirichlet(np.ones(len(benefit)), size=n)
    ranks = np.empty((n, len(df)))
    top = np.zeros(len(df))
    for i, w in enumerate(W):
        c = E.topsis(df, benefit, dict(zip(benefit, w, strict=True)))
        rk = c.rank(ascending=False, method="average").to_numpy()
        ranks[i] = rk
        best = c.to_numpy() >= c.max() - 1e-12
        top[best] += 1.0 / best.sum()
    tab = pd.DataFrame({"top1_share": top / n, "mean_rank": ranks.mean(0), "rank_std": ranks.std(0, ddof=1)}, index=df.index)
    return ranks, tab


def pareto_front(df, maximize=(), minimize=()):
    """Series bool: phương án không bị trội (≥ ở mọi tiêu chí theo hướng tốt và > ở ít nhất một)."""
    X = pd.concat([df[list(maximize)], -df[list(minimize)]], axis=1).to_numpy(dtype=float)
    eff = [not any(np.all(X[j] >= X[i]) and np.any(X[j] > X[i]) for j in range(len(X)) if j != i) for i in range(len(X))]
    return pd.Series(eff, index=df.index)


def bootstrap_sharpe(nav, ref="B5", b=20, B=2000, alpha=0.05, seed=0):
    """Stationary bootstrap (khối TB b) CHUNG chỉ số cho mọi chiến lược (giữ tương quan chéo) trên lợi suất ngày.
    Trả chiến lược × [sharpe, lo, hi, p_gt_ref] (Sharpe năm hoá, r_f = 0)."""
    r = nav.pct_change().iloc[1:].dropna()
    idx = stats.stationary_bootstrap_indices(len(r), b, np.random.default_rng(seed), B)
    srs = {}
    for s in r.columns:
        x = r[s].to_numpy()[idx]
        srs[s] = x.mean(1) / x.std(1, ddof=1) * np.sqrt(ANN)
    out = {}
    for s in r.columns:
        v = r[s]
        out[s] = {"sharpe": float(v.mean() / v.std(ddof=1) * np.sqrt(ANN)), "lo": float(np.quantile(srs[s], alpha / 2)),
                  "hi": float(np.quantile(srs[s], 1 - alpha / 2)),
                  "p_gt_ref": float(np.mean(srs[s] > srs[ref])) if s != ref else np.nan}
    return pd.DataFrame(out).T


def full_metrics(nav):
    """chiến lược × [sharpe, mdd, ann_return] tính lại từ NAV (cùng công thức cho mọi rổ)."""
    return pd.DataFrame({s: {k: M.performance(nav[s].dropna())[k] for k in ("sharpe", "mdd", "ann_return")} for s in nav}).T


def survivorship_table(nav_hist, nav_cur):
    """Chiến lược chung × [Sharpe/MDD/lợi suất năm rổ lịch sử, rổ hiện hành, Δ = hiện hành − lịch sử]."""
    common = [s for s in nav_hist.columns if s in nav_cur.columns]
    h, c = full_metrics(nav_hist[common]), full_metrics(nav_cur[common])
    out = pd.concat({"lịch sử": h, "hiện hành": c}, axis=1)
    for k in ("sharpe", "mdd", "ann_return"):
        out[("Δ", k)] = c[k] - h[k]
    return out


def _f(v, nd=3):
    return "–" if v is None or pd.isna(v) else f"{float(v):.{nd}f}".replace(".", ",")


def extra_experiments(tables):
    """Bảng tóm tắt các thực nghiệm bổ sung từ CSV/XLSX đã sinh trong `tables` (Path). Thiếu tệp → dòng 'NOT RUN'.

    Trả DataFrame (Thực nghiệm, Kết quả chính, p, Báo cáo); mọi số lấy nguyên từ bảng của lần chạy thật tương ứng."""
    rows = []

    def add(name, fn, report):
        try:
            res, p = fn()
        except (FileNotFoundError, KeyError, IndexError, ValueError):
            res, p = "NOT RUN (chưa có bảng kết quả)", "–"
        rows.append({"Thực nghiệm": name, "Kết quả chính": res, "p": p, "Báo cáo": f"`reports/{report}`"})

    def ablation():
        a, t = pd.read_csv(tables / "rule_ablation.csv"), pd.read_csv(tables / "rule_ablation_tests.csv")
        full = a[(a["biến thể"] == "đầy đủ") & (a["chiến lược"] == "R")].iloc[0]
        cut = a[(a["biến thể"] == "bỏ R12+R14") & (a["chiến lược"] == "R")].iloc[0]
        p = t[(t["biến thể"] == "bỏ R12+R14") & (t["chiến lược"] == "R") & (t["so với"] == "R đầy đủ")]["p_boot"].iloc[0]
        return (f"Bỏ R12+R14: Sharpe R {_f(full.sharpe)} → {_f(cut.sharpe)} (ngoài mẫu {_f(full.sharpe_ngoai_mau)} → "
                f"{_f(cut.sharpe_ngoai_mau)}); chọn lồng nhau không chọn biến thể này nên giữ luật mặc định"), _f(p, 3)

    def execution():
        e = pd.read_csv(tables / "execution_compare.csv")
        w = e.loc[e["Δ_sharpe"].idxmin()]
        cost = (e["chi_phí_thực_tế_vnd"] / e["chi_phí_gốc_vnd"] - 1) * 100
        return (f"Biên độ ±7%, trần ADV, trượt giá: chi phí +{_f(cost.min(), 0)}–{_f(cost.max(), 0)}%; giảm nhiều nhất {w['chiến lược']} "
                f"{_f(w.sharpe_gốc)} → {_f(w.sharpe_thực_tế)}"), _f(w.p_boot, 3)

    def tests(file, label):
        t = pd.read_csv(tables / file)
        oos = t[(t["đoạn"] == "ngoài mẫu") & t["so với"].isin(["R", "R_B4"])]
        if oos.empty:
            raise ValueError
        res = "; ".join(f"{r['bộ chọn']}{' (bổ sung, không vào phép chọn)' if 'mlp' in str(r['bộ chọn']).lower() else ''} "
                        f"{_f(r.sharpe_bộ_chọn)} vs {r['so với']} {_f(r.sharpe_so_với)}" for _, r in oos.iterrows())
        return f"{label} ngoài mẫu: {res}", " / ".join(_f(v, 3) for v in oos["p_boot"])

    def model_v2():
        m = pd.read_csv(tables / "model_v2_backtest.csv").set_index("chiến lược")
        return (f"B3 dùng mô hình v2: Sharpe {_f(m.loc['B3', 'sharpe_gốc_toàn_kỳ'])} → {_f(m.loc['B3', 'sharpe_v2_toàn_kỳ'])}, ngoài mẫu "
                f"{_f(m.loc['B3', 'sharpe_gốc_ngoài_mẫu'])} → {_f(m.loc['B3', 'sharpe_v2_ngoài_mẫu'])}"), "xem báo cáo"

    def horizon():
        h = pd.read_excel(tables / "metrics.xlsx", sheet_name="horizon")
        s = h[h["table"] == "horizon"].set_index(["H", "strategy"])["sharpe"]
        pr = h[h["table"] != "horizon"].set_index("pair")["p_boot"]
        return (f"Sharpe B4 H5/H10/H20 = {_f(s[(5, 'B4')])} / {_f(s[(10, 'B4')])} / {_f(s[(20, 'B4')])}; R_B4 = {_f(s[(5, 'R_B4')])} / "
                f"{_f(s[(10, 'R_B4')])} / {_f(s[(20, 'R_B4')])}"), f"R_B4 H5 vs H20: {_f(pr['R_B4(H=5) vs R_B4(H=20)'], 3)}"

    def latency():
        lt = pd.read_csv(tables / "latency.csv").set_index("bước")["p50_ms"]
        pick = lambda key: next(v for k, v in lt.items() if key in k)
        return (f"p50: hypernetwork {_f(pick('Hypernetwork'), 2)} ms, predict B4 {_f(pick('predict B4 cả rổ (cách cũ)'), 1)} → "
                f"{_f(pick('predict B4 cả rổ (cách mới)'), 1)} ms, dự báo trong phiên {_f(pick('Dự báo trong phiên'), 1)} ms"), "–"

    add("Ablation chính sách hệ luật (A75)", ablation, "rule_ablation.md")
    add("Khớp lệnh thực tế (A77)", execution, "execution_report.md")
    add("Bộ chọn k mốc tương tự thay Jev (A78)", lambda: tests("selector_tests.csv", "kNN"), "selector_report.md")
    add("Bộ chọn học có giám sát (A80)", lambda: tests("learned_selector_tests.csv", "Bộ phân loại"), "learned_selector_report.md")
    add("Mô hình dự báo v2, backtest đầy đủ (A76)", model_v2, "model_v2_backtest.md")
    add("Độ nhạy chu kỳ tái cân bằng H", horizon, "horizon_report.md")
    add("Độ trễ B4 và dự báo trong phiên (A81)", latency, "latency_report.md")
    return pd.DataFrame(rows)
