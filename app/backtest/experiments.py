"""Thực nghiệm KHÔNG huấn luyện lại mạng: replay view đã lưu của hai run thật (B3, B4) trong `model.views`.

Mỗi ô lưới/ablation chạy lại `run_backtest` với lớp mô hình giả `Replay` (fit không làm gì, predict trả view đã lưu của mốc đó
từ DuckDB) trên BẢN SAO DB (không đụng bảng của run gốc). Chỉ số theo giai đoạn và TOPSIS tính từ NAV đã lưu của hai run gốc.
Cuối cùng ghi `dss.runs` (run_id `exp_<yyyymmdd_hhmm>`, cấu hình + seed) và `dss.experiment_results` (tạo khi chưa có:
một migration mới làm hỏng `tests/test_db.py`, và ghi vào `dss.backtest_metrics` sẽ lẫn vào danh sách run của báo cáo/UI).
(docs/ASSUMPTIONS.md).
"""
import copy
import json
import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.backtest import metrics as M
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine
from app.dss.monitoring.jev_client import MockJev
from app.dss.session import decide_session, git_commit
from app.dss.types import ViewSet
from app.models.views import view_options

SOURCES = {"B3": "baseline_* mới nhất", "B4": "proposed_* mới nhất"}
PAIRS = (("B3", "R"), ("B4", "R_B4"))
STRATS = tuple(s for p in PAIRS for s in p)
PERIODS = {"2018": ("2018-01-01", "2018-12-31"), "2020": ("2020-01-01", "2020-12-31"), "2021": ("2021-01-01", "2021-12-31"),
           "2022": ("2022-01-01", "2022-12-31"), "2023–nay": ("2023-01-01", "2100-01-01")}
BASE = {"tau": "auto", "profile": "Cân bằng", "w_max": 0.20, "g_max": 0.40, "fee": 0.0025, "s_min": 0.0, "omega": "model"}
GRID = {"tau": [0.01, 0.025, 0.05, 0.1], "profile": ["Thận trọng", "Cân bằng", "Tăng trưởng"], "w_max": [0.10, 0.15, 0.20],
        "g_max": [0.30, 0.40, 0.50], "fee": [0.0015, 0.0025, 0.0035]}
ABLATION = [("s_min", 0.02), ("s_min", 0.05), ("omega", "tauPSigmaP"), ("g_max", 1.0)]
MINVAR = ("MV_ALWAYS", "R_HOLD2MV")
ENFORCE = {"B3": "J", "B4": "J_B4"}
CRITERIA = {"ann_return": True, "sharpe": True, "sortino": True, "calmar": True, "mdd": False, "cvar95": False,
            "turnover_annual": False, "cost_pct_initial": False}
PERIOD_KEYS = ("ann_return", "ann_vol", "sharpe", "sortino", "calmar", "mdd", "cvar95", "turnover_annual", "cost_pct_initial")
TOL = 1e-6


def cell_id(factor, value):
    """Mã định danh ô thực nghiệm từ (nhân tố, giá trị)."""
    return "base" if BASE[factor] == value else f"{factor}={value}"


def grid_cells():
    """Một-yếu-tố-một-lúc quanh BASE: {id: cấu hình}; id 'base' chỉ xuất hiện một lần."""
    cells = {"base": dict(BASE)}
    for f, vals in GRID.items():
        for v in vals:
            cells.setdefault(cell_id(f, v), {**BASE, f: v})
    return cells


def ablation_cells():
    """Các ô ablation {id: cấu hình}: BASE đổi theo từng cặp (nhân tố, giá trị) trong ABLATION."""
    return {cell_id(f, v): {**BASE, f: v} for f, v in ABLATION}


def latest_run(conn, prefix, strategy=None, table="backtest_results"):
    """run_id mới nhất bắt đầu bằng `prefix` [và có `strategy`] theo `dss.runs.created_at` (hoà/không có trong dss.runs → theo tên);
    không có → ValueError. Không lấy max(run_id) theo thứ tự chuỗi (chuỗi '9' đứng sau '10')."""
    inner = f"SELECT DISTINCT run_id FROM dss.{table} WHERE starts_with(run_id, ?)"
    args = [prefix]
    if strategy:
        inner += " AND strategy = ?"
        args.append(strategy)
    sql = (f"SELECT t.run_id FROM ({inner}) t LEFT JOIN dss.runs r USING (run_id) "
           "ORDER BY r.created_at DESC NULLS LAST, t.run_id DESC LIMIT 1")
    row = conn.cursor().execute(sql, args).fetchone()
    rid = row[0] if row else None
    if rid is None:
        raise ValueError(f"không có run `{prefix}*`" + (f" chứa chiến lược {strategy}" if strategy else "") + f" trong dss.{table}")
    return rid


def resolve_sources(conn, baseline=None, proposed=None):
    """{"B3": run baseline, "B4": run proposed}: mặc định run mới nhất có B3 / B4; tham số ghi đè."""
    return {"B3": baseline or latest_run(conn, "baseline_", "B3"), "B4": proposed or latest_run(conn, "proposed_", "B4")}


def load_nav(conn, run_ids):
    """(nav, turnover, cost): DataFrame ngày × chiến lược của các run, index Timestamp."""
    keys = ("nav", "turnover", "cost")
    parts = {k: [] for k in keys}
    for rid in run_ids:
        df = conn.cursor().execute("SELECT strategy, date, nav, turnover, cost FROM dss.backtest_results WHERE run_id = ? "
                                   "ORDER BY date", [rid]).df()
        if df.empty:
            raise ValueError(f"run {rid} không có NAV trong dss.backtest_results")
        df["date"] = pd.to_datetime(df["date"])
        for k in keys:
            parts[k].append(df.pivot(index="date", columns="strategy", values=k))
    return tuple(pd.concat(parts[k], axis=1) for k in keys)


def load_full(conn, run_ids):
    """DataFrame chiến lược × chỉ số toàn kỳ (nhóm performance + extended) từ dss.backtest_metrics của các run."""
    rows = {}
    for rid in run_ids:
        for s, m in conn.cursor().execute("SELECT strategy, metrics FROM dss.backtest_metrics WHERE run_id = ?", [rid]).fetchall():
            m = json.loads(m)
            rows[s] = {**m["performance"], **m["extended"]}
    return pd.DataFrame(rows).T


def load_views(conn, run_id, model):
    """{ngày mốc: DataFrame(index ticker; q, omega, skill, kept, skill_raw, q_raw)} của model.views; lỗi nếu run không có view."""
    df = conn.cursor().execute("SELECT rebalance_date, ticker, q, omega, skill, kept, skill_raw, q_raw FROM model.views WHERE run_id = ? AND model = ?",
                               [run_id, model]).df()
    if df.empty:
        raise ValueError(f"run {run_id} không lưu view của {model} trong model.views: không replay được, KHÔNG tự huấn luyện lại")
    return {pd.Timestamp(d): g.set_index("ticker")[["q", "omega", "skill", "kept", "skill_raw", "q_raw"]] for d, g in df.groupby("rebalance_date")}


def replay_class(model, views, *, tau, s_min=0.0, omega="model", h=20, train_start="2015-01-01"):
    """Lớp mô hình giả giao diện fit/predict của run_backtest: trả view đã lưu; s_min: chỉ giữ view có S_i > s_min;
    omega 'tauPSigmaP': Ω_i = τ·H·Var_i (He–Litterman, P = I, Var_i = phương sai mẫu lợi suất log ngày từ train_start)."""
    class Replay:
        def fit(self, returns, as_of, market=None):
            return self

        def predict(self, returns, as_of, market=None):
            day = pd.Timestamp(as_of)
            if day not in views:
                raise ValueError(f"không có view đã lưu của {model} tại {day.date()}")
            v = views[day].reindex(list(returns.columns))
            skill = v["skill"].fillna(0.0).to_numpy(dtype=float)
            kept = v["kept"].fillna(False).to_numpy(dtype=bool) & (skill > s_min)
            q, om = v["q"].fillna(0.0).to_numpy(dtype=float), v["omega"].astype(float).to_numpy()
            if omega == "tauPSigmaP":
                R = returns[returns.index >= pd.Timestamp(train_start)]
                t = h / len(R) if tau == "auto" else tau
                om = t * h * R.var(ddof=1).to_numpy(dtype=float)
            elif omega != "model":
                raise ValueError(f"omega không biết: {omega}")
            sr = v["skill_raw"].to_numpy(dtype=float)
            rel = view_options()[0] == "excess" and v["q_raw"].notna().any()
            return ViewSet(model, day.date(), list(returns.columns), np.where(kept, q, 0.0), np.where(kept, om, np.inf), skill, kept,
                           skill_raw=None if np.isnan(sr).all() else sr, relative=bool(rel))
    Replay.__name__ = f"Replay{model}"
    return Replay


def cell_settings(cell, base=None):
    """Cấu hình `settings` của một ô: bản sao `base` với nhân tố của ô được ghi đè."""
    s = copy.deepcopy(base or load_settings())
    s["portfolio"].update(tau_bl=cell["tau"], w_max=cell["w_max"], fee_rate=cell["fee"])
    s["profiles"][cell["profile"]]["g_max"] = cell["g_max"]
    return s


def run_cell(conn, cell, views, run_id, base=None):
    """Chạy hai backtest (B3+R, B4+R_B4) cho một ô trên `conn`; trả (chỉ số {chiến lược: {chỉ số}}, {chiến lược: BacktestResult})."""
    s = cell_settings(cell, base)
    out, res = {}, {}
    for m, r in PAIRS:
        cls = replay_class(m, views[m], tau=cell["tau"], s_min=cell["s_min"], omega=cell["omega"],
                           h=s["portfolio"]["rebalance_every_h"], train_start=s["backtest"]["train_start"])
        bt = run_backtest({m: cls}, strategies=[m, r], settings=s, profile=cell["profile"], run_id=run_id, conn=conn)
        for k in (m, r):
            out[k] = {**bt.metrics[k]["performance"], **bt.metrics[k]["extended"]}
            res[k] = bt
    return out, res


def max_rel_diff(nav_a, nav_b):
    """Sai lệch tương đối lớn nhất giữa hai chuỗi NAV trên các ngày CHUNG (run chạy sau có thể dài hơn run gốc vài phiên vì CSDL đã
    có thêm dữ liệu). Không có ngày chung hoặc còn NaN → inf, để phép kiểm `> TOL` không
    bao giờ lọt qua (`nan > TOL` là False)."""
    common = nav_a.index.intersection(nav_b.index)
    if not len(common):
        return float("inf")
    a, b = nav_a.reindex(common).to_numpy(dtype=float), nav_b.reindex(common).to_numpy(dtype=float)
    d = np.abs(a - b) / np.abs(b)
    return float(np.max(d)) if np.isfinite(d).all() else float("inf")


def kept_per_rebalance(views, s_min):
    """Số view giữ trung bình mỗi mốc với bộ lọc S_i > s_min."""
    return float(np.mean([((g["kept"].astype(bool)) & (g["skill"] > s_min)).sum() for g in views.values()]))


def minvar_answers(state, questions):
    """Câu trả lời giả hợp lệ theo lược đồ Judge: tin cậy view cao, không cảnh báo, REBALANCE (conf 1) → MIN_VAR (conf 1)."""
    return {"Q_VIEW_TRUST": {"type": "noul", "noul": 1.0}, "Q_ALERT": {"type": "noul", "noul": 0.0},
            "Q_ACTION": {"type": "choice", "choice": "REBALANCE", "confidence": 1.0},
            "Q_PORTFOLIO": {"type": "choice", "choice": "MIN_VAR", "confidence": 1.0, "probabilities": {"MIN_VAR": 1.0}}}


def _hold2mv(real):
    """Bọc decide_session: hỏi trước với client lỗi (→ đúng quyết định hệ luật cùng state); chỉ khi hệ luật chọn HOLD mới hỏi
    lại với client MIN_VAR. MIN_VAR không qua luật cứng → Judge trả JEV_UNAVAILABLE → giữ HOLD của hệ luật."""
    def f(ctx, mu, sig, pi, client, *a, **kw):
        first = real(ctx, mu, sig, pi, MockJev(fail="rules_only"), *a, **kw)
        return real(ctx, mu, sig, pi, client, *a, **kw) if first.decision.rule_portfolio == "HOLD" else first
    return f


def run_minvar(conn, views, settings=None, run_id="mv"):
    """Chạy ablation MIN_VAR cho B3 và B4 trên `conn`, qua ĐÚNG đường Judge/luật cứng/lệnh lô/phí của chiến lược Jev ENFORCE
    (client MockJev, không gọi mạng, không tốn tiền): mỗi mốc Judge nhận câu trả lời hợp lệ chọn MIN_VAR; thiếu phương án khả thi
    → Judge JEV_UNAVAILABLE → hệ luật. Trả (chỉ số {tên: {chỉ số}}, NAV, turnover, cost, đếm {tên: {...}}); tên = MINVAR + hậu tố."""
    s = settings or load_settings()
    met, parts, cnt = {}, {"nav": [], "turnover": [], "cost": []}, {}
    for m, _ in PAIRS:
        suf, j = ("" if m == "B3" else "_B4"), ENFORCE[m]
        for name in MINVAR:
            cls = replay_class(m, views[m], tau=BASE["tau"], h=s["portfolio"]["rebalance_every_h"],
                               train_start=s["backtest"]["train_start"])
            with mock.patch("app.backtest.backtest.decide_session", _hold2mv(decide_session) if name == "R_HOLD2MV" else decide_session):
                bt = run_backtest({m: cls}, strategies=[j], settings=s, run_id=f"{run_id}_{name}{suf}", conn=conn,
                                  client=MockJev(minvar_answers), jev_extras=lambda env: {})
            k = name + suf
            met[k] = {**bt.metrics[j]["performance"], **bt.metrics[j]["extended"]}
            for key, df in (("nav", bt.nav), ("turnover", bt.turnover), ("cost", bt.cost)):
                parts[key].append(df[[j]].rename(columns={j: k}))
            d = bt.decisions
            cnt[k] = {"n": len(d), "min_var": sum(x["portfolio"] == "MIN_VAR" for x in d),
                      "rules_fallback": sum(x["source"] != "JEV" for x in d),
                      "rule_hold": sum(x["rule_portfolio"] == "HOLD" for x in d),
                      "switched": sum(x["source"] == "JEV" and x["rule_portfolio"] == "HOLD" for x in d)}
    return met, *(pd.concat(parts[key], axis=1) for key in ("nav", "turnover", "cost")), cnt


BANDS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15)
BAND_PERIODS = {"toàn kỳ": ("1900-01-01", "2100-01-01"), "trong mẫu": ("1900-01-01", "2021-12-31"), "ngoài mẫu": ("2022-01-01", "2100-01-01")}


def run_band(conn, views, settings, bands=BANDS, log=print):
    """Replay view đã lưu cho từng band: {band: (nav, turnover, cost)} DataFrame ngày × STRATS (cấu hình BASE, chỉ đổi no_trade_band)."""
    out = {}
    for b in bands:
        s = copy.deepcopy(settings)
        s["portfolio"]["no_trade_band"] = b
        _, res = run_cell(conn, BASE, views, f"band_{b}", base=s)
        out[b] = tuple(pd.concat([getattr(res[k], a)[[k]] for k in STRATS], axis=1) for a in ("nav", "turnover", "cost"))
        log(f"band {b}: xong")
    return out


def select_band(pm, strategies=STRATS):
    """Band chọn cho mỗi chiến lược = Sharpe TRONG MẪU lớn nhất (hoà → band nhỏ hơn). `pm`: {band: period_metrics}."""
    bands = sorted(pm)
    return {s: max(bands, key=lambda b: (round(pm[b].loc[("trong mẫu", s), "sharpe"], 12), -b)) for s in strategies}


def band_tests(bands_nav, chosen, start="2022-01-01", seed=0):
    """Kiểm định LW bootstrap (stats.sharpe_diff_boot) trên lợi suất ngày NGOÀI MẪU: band đã chọn vs band 0, mỗi chiến lược."""
    from app.backtest import stats
    out = {}
    for s, b in chosen.items():
        r = {k: bands_nav[k][0][s].pct_change().loc[start:].dropna() for k in (b, 0.0)}
        out[s] = stats.sharpe_diff_boot(r[b].to_numpy(), r[0.0].to_numpy(), seed=seed) if b != 0.0 else None
    return out


def run_band_experiment(db_path=None, bands=BANDS, sources=None, log=print):
    """Chạy trên BẢN SAO DB (không ghi DB thật); trả dict {sources, nav, pm, chosen, tests, fidelity}. Band 0 phải tái tạo NAV run gốc."""
    real = Path(db_path) if db_path else engine.db_path()
    engine.close()
    work_dir = Path(tempfile.mkdtemp(prefix="dss_band_"))
    try:
        for suffix in ("", ".wal"):
            if Path(str(real) + suffix).exists():
                shutil.copy(str(real) + suffix, work_dir / ("w.duckdb" + suffix))
        conn = engine.get_conn(work_dir / "w.duckdb")
        src = resolve_sources(conn, **{k: (sources or {}).get(m) for k, m in (("baseline", "B3"), ("proposed", "B4"))})
        nav0 = load_nav(conn, [src["B3"], src["B4"]])[0]
        views = {m: load_views(conn, src[m], m) for m in src}
        settings = load_settings()
        by_band = run_band(conn, views, settings, bands, log)
        engine.close()
    finally:
        engine.close()
        shutil.rmtree(work_dir, ignore_errors=True)
    fid = {s: max_rel_diff(by_band[0.0][0][s], nav0[s]) for s in STRATS} if 0.0 in by_band else None
    if fid and max(fid.values()) > TOL:
        raise RuntimeError(f"replay band 0 không tái tạo NAV run gốc (> {TOL}): {fid}")
    pm = {b: period_metrics(*v, periods=BAND_PERIODS, rf_annual=settings["backtest"]["rf_annual"]) for b, v in by_band.items()}
    chosen = select_band(pm)
    return {"sources": src, "bands": list(bands), "nav": by_band, "pm": pm, "chosen": chosen, "tests": band_tests(by_band, chosen),
            "fidelity": fid}


def period_metrics(nav, turnover, cost, periods=None, rf_annual=0.0):
    """DataFrame (period, strategy) × PERIOD_KEYS. Mỗi giai đoạn lấy các ngày trong khoảng cộng NAV ngày liền trước (để lợi suất
    ngày đầu tính đủ); turnover/chi phí của ngày liền trước đặt 0; ngày dựng danh mục đầu (turnover > 0 đầu tiên) tách khỏi
    turnover_annual; cost_pct_initial = chi phí / NAV đầu kỳ."""
    rows = {}
    for p, (a, b) in (periods or PERIODS).items():
        pos = np.flatnonzero((nav.index >= pd.Timestamp(a)) & (nav.index <= pd.Timestamp(b)))
        if not len(pos):
            continue
        sl = slice(max(pos[0] - 1, 0), pos[-1] + 1)
        for s in nav.columns:
            n_, t_, c_ = nav[s].iloc[sl], turnover[s].iloc[sl].copy(), cost[s].iloc[sl].copy()
            if pos[0] > 0:
                t_.iloc[0] = c_.iloc[0] = 0.0
            first = turnover[s][turnover[s] > 0]
            init = first.index[0] if len(first) and first.index[0] in n_.index[1 if pos[0] > 0 else 0:] else None
            perf = M.performance(n_, t_, c_, None, rf_annual, None, init)
            rows[(p, s)] = {k: perf.get(k) for k in PERIOD_KEYS}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["period", "strategy"]) if rows else pd.DataFrame()


def topsis(df, benefit, weights=None):
    """Độ gần lý tưởng C ∈ [0, 1] (Hwang–Yoon): chuẩn hoá vectơ cột, nhân trọng số (mặc định bằng nhau), C = d⁻/(d⁺ + d⁻).
    df: phương án × tiêu chí; benefit: {tiêu chí: True nếu càng lớn càng tốt}. Giá trị thiếu → lỗi (không thay bằng 0)."""
    X = df[list(benefit)].astype(float)
    if X.isna().any().any():
        raise ValueError("TOPSIS: có giá trị thiếu ở " + ", ".join(X.columns[X.isna().any()]))
    norm = np.sqrt((X ** 2).sum())
    V = X / norm.where(norm > 0, 1.0)
    w = pd.Series(1.0, index=X.columns) if weights is None else pd.Series(weights, dtype=float)[X.columns]
    V = V * (w / w.sum())
    up = pd.Series(benefit)[X.columns].to_numpy(dtype=bool)
    ideal, anti = np.where(up, V.max(), V.min()), np.where(up, V.min(), V.max())
    dp, dm = np.sqrt(((V - ideal) ** 2).sum(axis=1)), np.sqrt(((V - anti) ** 2).sum(axis=1))
    return (dm / (dp + dm).where(dp + dm > 0, 1.0)).where(dp + dm > 0, 0.5)


def topsis_by_period(pm, full):
    """Bảng chiến lược × (toàn kỳ + từng giai đoạn): C của TOPSIS trên CRITERIA; full: DataFrame chiến lược × chỉ số toàn kỳ."""
    cols = {"toàn kỳ": topsis(full, CRITERIA)}
    for p in pm.index.get_level_values("period").unique():
        cols[p] = topsis(pm.loc[p], CRITERIA)
    return pd.DataFrame(cols)


def _run_cells(conn, cells, views, nav, res, log):
    """Chạy từng ô cấu hình; ô `base` kiểm replay khớp NAV run gốc."""
    for cid, cell in cells.items():
        t0 = time.time()
        met, bt = run_cell(conn, cell, views, f"cell_{cid}")
        res["cell_metrics"][cid] = met
        res["timing"][cid] = time.time() - t0
        log(f"ô {cid}: {res['timing'][cid]:.0f}s")
        if cid == "base":
            res["fidelity"] = {s: max_rel_diff(bt[s].nav[s], nav[s]) for s in STRATS}
            res["weights_R_B4"] = bt["R_B4"].targets["R_B4"]
            log(f"replay gốc vs run gốc, sai số tương đối NAV lớn nhất: {res['fidelity']}")
            if max(res["fidelity"].values()) > TOL:
                raise RuntimeError(f"replay cấu hình gốc không tái tạo NAV run gốc (> {TOL}): {res['fidelity']}")


def run_experiments(db_path=None, out_dir=None, *, parts=("periods", "ablation", "sensitivity", "minvar"), sources=None, log=print,
                    persist=True, stamp=None):
    """Chạy các phần đã chọn; trả dict kết quả (xem `app.backtest.experiments_report`). Replay cấu hình gốc phải khớp NAV run gốc
    (sai số tương đối ≤ TOL) — không khớp thì dừng."""
    real = Path(db_path) if db_path else engine.db_path()
    engine.close()
    work_dir = Path(tempfile.mkdtemp(prefix="dss_exp_"))
    try:
        for suffix in ("", ".wal"):
            if Path(str(real) + suffix).exists():
                shutil.copy(str(real) + suffix, work_dir / ("w.duckdb" + suffix))
        conn = engine.get_conn(work_dir / "w.duckdb")
        src = resolve_sources(conn, **{k: (sources or {}).get(m) for k, m in (("baseline", "B3"), ("proposed", "B4"))})
        nav, turnover, cost = load_nav(conn, [src["B3"], src["B4"]])
        views = {m: load_views(conn, src[m], m) for m in src}
        settings = load_settings()
        res = {"sources": src, "seed": settings["models"]["seed"], "nav": nav, "turnover": turnover, "cost": cost,
               "full": load_full(conn, src.values()),
               "kept": {str(sm): {m: kept_per_rebalance(views[m], sm) for m in views} for sm in (0.0, 0.02, 0.05)},
               "timing": {}}
        if "periods" in parts:
            res["periods"] = period_metrics(nav, turnover, cost, rf_annual=settings["backtest"]["rf_annual"])
            res["topsis"] = topsis_by_period(res["periods"], res["full"][list(CRITERIA)])
        cells = {"base": dict(BASE)}
        if "sensitivity" in parts:
            cells.update(grid_cells())
        if "ablation" in parts:
            cells.update(ablation_cells())
        res["cells"], res["cell_metrics"] = cells, {}
        _run_cells(conn, cells, views, nav, res, log)
        if "minvar" in parts:
            res["minvar"] = dict(zip(("metrics", "nav", "turnover", "cost", "counts"), run_minvar(conn, views, settings, "mv")))
            log(f"MIN_VAR: {res['minvar']['counts']}")
        engine.close()
    finally:
        engine.close()
        shutil.rmtree(work_dir, ignore_errors=True)
    stamp = stamp or time.strftime("%Y%m%d_%H%M")
    res["run_id"] = f"exp_{stamp}"
    if persist:
        persist_results(res, real)
    return res


def persist_results(res, db_path=None):
    """Ghi dss.runs (cấu hình + seed) và dss.experiment_results (kind, cell, strategy, period, metrics JSON) vào DB thật."""
    conn = engine.get_conn(db_path)
    rows = []
    for cid, met in res.get("cell_metrics", {}).items():
        rows += [(res["run_id"], "cell", cid, s, "toàn kỳ", json.dumps(m)) for s, m in met.items()]
    if "periods" in res:
        rows += [(res["run_id"], "period", "base", s, p, json.dumps(r)) for (p, s), r in
                 res["periods"].to_dict("index").items()]
        rows += [(res["run_id"], "topsis", "base", s, p, json.dumps({"closeness": float(v)})) for p, col in
                 res["topsis"].items() for s, v in col.items()]
    mv = res.get("minvar")
    if mv:
        rows += [(res["run_id"], "minvar", "base", k, "toàn kỳ", json.dumps({**m, **mv["counts"][k]})) for k, m in mv["metrics"].items()]
        rows += [(res["run_id"], "minvar_nav", "base", k, "nav", json.dumps({"date": [d.strftime("%Y-%m-%d") for d in mv["nav"].index],
                                                                         "nav": mv["nav"][k].tolist()})) for k in mv["nav"]]
    cfg = {"experiment": True, "source_runs": res["sources"], "seed": res["seed"], "views_replayed": True, "base": BASE,
           "cells": res.get("cells"), "periods": PERIODS, "topsis_criteria": CRITERIA, "fidelity_max_rel_nav_diff": res.get("fidelity"),
           "timing_s": res.get("timing")}
    with engine.write(conn):
        conn.execute("CREATE TABLE IF NOT EXISTS dss.experiment_results (run_id VARCHAR NOT NULL, kind VARCHAR NOT NULL, "
                     "cell VARCHAR NOT NULL, strategy VARCHAR NOT NULL, period VARCHAR NOT NULL, metrics JSON, "
                     "PRIMARY KEY (run_id, kind, cell, strategy, period))")
        conn.execute("INSERT INTO dss.runs (run_id, mode, config, git_commit) VALUES (?, 'backtest', ?, ?) "
                     "ON CONFLICT (run_id) DO UPDATE SET config = excluded.config, git_commit = excluded.git_commit",
                     [res["run_id"], json.dumps(cfg, default=str, ensure_ascii=False), git_commit()])
        conn.execute("DELETE FROM dss.experiment_results WHERE run_id = ?", [res["run_id"]])
        conn.executemany("INSERT INTO dss.experiment_results VALUES (?, ?, ?, ?, ?, ?)", rows)
    return len(rows)

