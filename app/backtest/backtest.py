"""Backtest walk-forward.

Mốc t_k mỗi H phiên giao dịch từ `backtest.test_start`; tại t_k chỉ đọc dữ liệu ≤ t_k qua `repository.load_*`.
Mô hình truyền qua `models={"B3": lớp, "B4": lớp}` (giao diện fit/predict), huấn luyện lại mỗi `retrain_every` mốc.
Mô phỏng mỗi chiến lược một danh mục riêng với vốn `initial_capital`, lệnh lô 100 qua `orders.make_orders`.
Giả định: quyết định dùng dữ liệu ≤ t_k, lệnh (lô tính theo giá t_k) khớp ở giá đóng cửa điều chỉnh (`adj_close`)
của phiên t_k+1, không trượt giá; mốc cuối không có t_k+1 thì không giao dịch; mua không đủ tiền theo giá t_k+1 thì giảm lô.
NAV dòng đầu = vốn ban đầu. Giá điều chỉnh dùng cho cả
định giá lẫn số cổ phiếu (loại nhảy giá do chia tách, cổ tức coi như tái đầu tư); T+2: mã khớp mua trong `settlement_days` phiên
gần nhất (tính đến ngày khớp tiếp theo) không bán được; tiền bán dùng ngay cho lệnh mua cùng phiên (orders.py); mọi chiến lược tái cân bằng mọi mốc, riêng R theo quyết định
của hệ luật (`decide_session`, jev.mode = OFF, không gọi Jev); chiến lược Jev (JEV_MODE: R_shadow / R_B4_shadow = SHADOW,
J / J_B4 = ENFORCE, cần `client` + `jev_extras`) chạy cùng đường đó với state ẩn danh. Không có bảng thành viên VN30 → coi mọi mã có giá là thành viên.
"""
import copy
import json
import logging
import time
import uuid
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from app.backtest import execution as XC
from app.backtest import metrics as M
from app.config import load_rules, load_settings
from app.db import engine, repository
from app.dss.monitoring.state_builder import clean
from app.dss.orders import make_orders, max_drift
from app.dss.rules.engine import check_weights, make_cfg
from app.dss.session import decide_session, git_commit
from app.dss.types import Context
from app.models import strategies as S

log = logging.getLogger(__name__)
BASE = ("B0", "B1", "B2", "B5", "B6")
RULES = {"R": "B3", "R_B4": "B4", "R_shadow": "B3", "R_B4_shadow": "B4", "J": "B3", "J_B4": "B4"}
JEV_MODE = {"R": "OFF", "R_B4": "OFF", "R_shadow": "SHADOW", "R_B4_shadow": "SHADOW", "J": "ENFORCE", "J_B4": "ENFORCE"}
BASIC = ("ann_return", "ann_vol", "sharpe", "mdd", "turnover_per_rebalance", "turnover_annual", "turnover_initial", "final_nav",
         "n_days")
RUN_TABLES = ("dss.backtest_results", "dss.backtest_metrics", "model.views", "model.views_members", "model.candidates",
              "dss.rule_events", "dss.decisions", "dss.orders")


@dataclass
class BacktestResult:
    """Kết quả một lần backtest walk-forward (NAV, trọng số, nhật ký lệnh/quyết định)."""
    run_id: str
    rebalance_dates: list
    nav: pd.DataFrame
    turnover: pd.DataFrame
    cost: pd.DataFrame
    metrics: dict
    fills: list = field(default_factory=list)
    targets: dict = field(default_factory=dict)
    decisions: list = field(default_factory=list)


class _State:
    def __init__(self, n_cols, capital):
        self.cash, self.sh, self.ledger = float(capital), np.zeros(n_cols), []


def _reset_run(conn, run_id):
    if conn.execute("SELECT 1 FROM dss.approvals WHERE run_id = ?", [run_id]).fetchone():
        raise ValueError(f"run_id {run_id} đã có bản duyệt: không chạy lại, dùng run_id mới")
    with engine.write(conn):
        for t in RUN_TABLES:
            conn.execute(f"DELETE FROM {t} WHERE run_id = ?", [run_id])


def _execute(st, orders, i, col_of, prices, fee, tax, lot, strategy, day, fills, slip=None):
    """Khớp lệnh tại giá đóng cửa ngày i (bán trước mua; mua vượt tiền theo giá khớp thì giảm lô): trả chi phí VND.
    `slip(cột, số cổ phiếu, i) -> s` (mặc định None = không trượt giá): giá khớp mua p·(1+s), bán p·(1−s); phần trượt tính vào chi phí."""
    cost = 0.0
    for o in orders:
        c, p0 = col_of[o.ticker], prices[col_of[o.ticker]]
        p = p0
        if slip is not None:
            p = p0 * (1 + slip(c, o.shares, i)) if o.side == "BUY" else p0 * (1 - slip(c, o.shares, i))
        if o.side == "BUY":
            o = replace(o, shares=min(o.shares, int(max(st.cash, 0.0) / (p * (1 + fee)) // lot) * lot))
            if o.shares <= 0:
                continue
            if slip is not None:
                p = p0 * (1 + slip(c, o.shares, i))
        cost += abs(p - p0) * o.shares
        v = o.shares * p
        if o.side == "SELL":
            st.sh[c] -= o.shares
            st.cash += v * (1 - fee - tax)
            f, x = v * fee, v * tax
        else:
            st.sh[c] += o.shares
            st.cash -= v * (1 + fee)
            st.ledger.append((i, c, o.shares))
            f, x = v * fee, 0.0
        cost += f + x
        fills.append({"strategy": strategy, "date": day, "ticker": o.ticker, "side": o.side, "shares": o.shares,
                      "price": float(p), "fee": float(f), "tax": float(x)})
    return cost


def _write(conn, run_id, config, nav, turnover, cost, metrics, views, members=()):
    with engine.write(conn):
        conn.execute("INSERT INTO dss.runs (run_id, mode, config, git_commit) VALUES (?, 'backtest', ?, ?) "
                     "ON CONFLICT (run_id) DO UPDATE SET mode = excluded.mode, config = excluded.config, "
                     "git_commit = excluded.git_commit", [run_id, json.dumps(clean(config)), git_commit()])
        rows = [(run_id, s, d.date(), float(nav[s][d]), float(turnover[s][d]), float(cost[s][d]))
                for s in nav.columns for d in nav.index]
        repository.upsert("dss.backtest_results", pd.DataFrame(
            rows, columns=["run_id", "strategy", "date", "nav", "turnover", "cost"]), ["run_id", "strategy", "date"], conn)
        repository.upsert("dss.backtest_metrics", pd.DataFrame(
            [(run_id, s, json.dumps(clean(m))) for s, m in metrics.items()], columns=["run_id", "strategy", "metrics"]),
            ["run_id", "strategy"], conn)
        if views:
            repository.upsert("model.views", pd.DataFrame(views).astype(object).where(lambda d: d.notna(), None),
                              ["run_id", "rebalance_date", "ticker", "model"], conn)
        if members:
            repository.upsert("model.views_members", pd.DataFrame(members), ["run_id", "rebalance_date", "ticker", "model", "seed"], conn)


def _valid_ratio(view, universe, ok):
    """R13: tỷ lệ mã ok có nhận định được giữ (omega hữu hạn sau kiểm định kỹ năng)."""
    return float(np.isfinite(S.align_view(view, universe, ok)[1]).sum() / max(ok.sum(), 1))


def run_backtest(models=None, *, strategies=None, db_path=None, run_id=None, settings=None, profile="Cân bằng",
                 end=None, seed=None, conn=None, client=None, jev_extras=None, prefit_workers=None):
    """Chạy walk-forward trên DuckDB (`db_path` hoặc DB mặc định của dự án) và ghi dss.runs / backtest_results /
    backtest_metrics (R còn ghi chuỗi quyết định của decide_session; B3/B4 ghi model.views) dưới `run_id`.

    models: {"B3": lớp, "B4": lớp}, mỗi lớp gọi không đối số. strategies mặc định: B0, B1, B2, B5, B6, các khoá của models và
    R (khi có "B3"). end: ngày cuối (mặc định hết dữ liệu). Chạy lại cùng run_id thay kết quả cũ, không nhân bản.
    Chiến lược Jev (xem JEV_MODE) cần `client` (JevClient/MockJev) và `jev_extras(env) → dict` (kwargs cho build_state; env có
    i, dates, raw, cols, ret, idx, view, view_log, H, nav, pnl — người gọi chỉ được đọc dữ liệu ≤ dates[i]); ngưỡng θ lấy từ
    `settings["jev"]["thresholds"]`.
    prefit_workers > 1: huấn luyện trước song song các lần fit (app/backtest/prefit.py), chỉ dùng khi khoá (mô hình, ngày, tập cột)
    khớp chính xác, nếu không fit tại chỗ ⇒ kết quả trùng bản tuần tự; số lần dùng/không dùng ghi vào `dss.runs.config["prefit"]`.
    """
    models = dict(models or {})
    settings = copy.deepcopy(settings or load_settings())
    names0 = list(strategies or [])
    jev_mode = next((JEV_MODE[s] for s in names0 if s in RULES), "OFF")
    if jev_mode != "OFF" and client is None:
        raise ValueError(f"chiến lược Jev ({jev_mode}) cần `client`")
    settings["jev"]["mode"] = jev_mode
    cfg = make_cfg(settings, load_rules())
    bt, p = settings["backtest"], settings["portfolio"]
    prof = settings["profiles"][profile]
    names = list(strategies or [*BASE, *models, *(["R"] if "B3" in models else [])])
    for s in names:
        if s not in (*BASE, *RULES, *models):
            raise ValueError(f"chiến lược {s} cần mô hình truyền qua `models` (hoặc không tồn tại)")
        if s in RULES and RULES[s] not in models:
            raise ValueError(f"{s} = {RULES[s]} + hệ luật: cần models['{RULES[s]}']")
    if sum(s in RULES for s in names) > 1:
        raise ValueError("mỗi run chỉ một chiến lược hệ luật (dss.decisions khoá theo run_id, date)")
    seed = settings["models"]["seed"] if seed is None else seed
    run_id = run_id or f"bt_{uuid.uuid4().hex[:10]}"
    conn = conn or engine.get_conn(db_path)
    _reset_run(conn, run_id)

    px = repository.load_panel(end or "2100-01-01", conn=conn)
    if px.empty:
        raise ValueError("DB không có giá để backtest")
    uni = bt.get("universe", "current")
    has_members = repository.has_members(conn, uni)
    if uni == "historical" and not has_members:
        raise ValueError("backtest.universe=historical cần market.vn30_membership_hist (chạy scripts/load_vn30_history.py)")
    if has_members:
        keep = set(repository.load_member_tickers(uni, conn=conn))
        px = px[[c for c in px.columns if c in keep]]
    dates, cols = px.index, list(px.columns)
    raw = px.to_numpy(dtype=float)
    pxf = px.ffill().fillna(0.0).to_numpy(dtype=float)
    i0 = int(dates.searchsorted(pd.Timestamp(bt["test_start"])))
    if i0 >= len(dates):
        raise ValueError(f"không có dữ liệu từ test_start {bt['test_start']}")
    H, fee, tax = p["rebalance_every_h"], p["fee_rate"], p["sell_tax"]
    moc = list(range(i0, len(dates), H))
    moc_set = set(moc)
    col_of = {c: j for j, c in enumerate(cols)}
    sectors = repository.load_sectors(conn).to_dict()
    states = {s: _State(len(cols), bt["initial_capital"]) for s in names}
    insts = {m: f() for m, f in models.items()}
    views, nav_hist = {}, {s: [] for s in names}
    nav_rows, to_rows, cost_rows = {s: [] for s in names}, {s: [] for s in names}, {s: [] for s in names}
    fills, targets, decisions = [], {s: {} for s in names}, []
    lat = {s: [] for s in names}
    viol = dict.fromkeys(names, 0)
    view_log = {m: [] for m in models}
    bases, k = set(), -1
    pending, rb_days, init_day = {}, {s: [] for s in names}, {}
    lot = p["lot_size"]
    drift = float(p.get("drift_rebalance", 0.0))
    last, n_drift = {}, dict.fromkeys(names, 0)
    ex_cfg = XC.config(settings)
    exm = None
    if ex_cfg["enabled"]:
        vol = repository.load_panel(end or "2100-01-01", field="volume", conn=conn).reindex(index=dates, columns=cols)
        exm = XC.ExecModel.build(raw, vol.to_numpy(dtype=float), ex_cfg)
    since = repository.load_member_since(uni, conn=conn) if has_members else None
    prefitted, pre_stats = {}, None
    if prefit_workers and prefit_workers > 1 and models:
        from app.backtest import prefit as PF
        prefitted = PF.prefit(conn, models, dates, raw, cols, i0, H, bt["retrain_every"], prefit_workers, log=log.info,
                               since=since, train_universe=bt.get("train_universe", "members_or_held"))
        pre_stats = {"workers": int(prefit_workers), "hits": 0, "misses": 0}

    for i in range(i0, len(dates)):
        day = dates[i]
        turn, cst = dict.fromkeys(names, 0.0), dict.fromkeys(names, 0.0)
        for s, (orders, kk) in pending.items():
            st = states[s]
            pre = st.cash + float((st.sh * pxf[i]).sum())
            w_pre = st.sh * pxf[i] / pre
            if exm is not None:
                orders = exm.constrain(orders, i, col_of, lot)
            cst[s] = _execute(st, orders, i, col_of, pxf[i], fee, tax, lot, s, day, fills, slip=exm.slip if exm else None)
            post = st.cash + float((st.sh * pxf[i]).sum())
            turn[s] = 0.5 * float(np.abs(st.sh * pxf[i] / post - w_pre).sum())
            if kk == 0:
                init_day[s] = day
            else:
                rb_days[s].append(day)
        pending = {}
        if i in moc_set:
            k += 1
            returns = repository.load_returns(day, conn=conn)
            idx = repository.load_model_market(day, conn=conn, settings=settings)
            if "VN30" not in idx.columns:
                raise ValueError(f"thiếu VN30-Index ≤ {day.date()}")
            members = set(repository.load_members(day, conn=conn, universe=uni)) if has_members else set(cols)
            fl = repository.load_quality_flags(day, conn=conn)
            bad = set(fl.loc[fl["date"] == day, "ticker"])
            held = np.any([st.sh > 0 for st in states.values()], axis=0)
            universe = [c for j, c in enumerate(cols) if not np.isnan(raw[i, j]) or held[j]]
            allowed = {c for c in universe if c in members and c not in bad}
            est_start = pd.Timestamp(bt["train_start"])
            if bt["window"] == "rolling":
                est_start = max(est_start, day - pd.DateOffset(years=bt["rolling_years"]))
            inp = S.build_inputs(returns, idx["VN30"], repository.load_market_cap(day, conn=conn), universe, allowed,
                                 settings, est_start)
            bases.add(inp.cap_basis)
            if bt.get("train_universe", "members_or_held") == "members":
                train = [c for c in cols if not np.isnan(raw[i, col_of[c]]) and (since is None or (c in since and since[c] <= day))]
            else:
                train = [c for c in universe if since is None or held[col_of[c]] or (c in since and since[c] <= day)]
            ret_u = returns[[c for c in train if c in returns.columns]]
            mkt = idx.astype(float)
            t_pred = {}
            for m, inst in insts.items():
                if k % bt["retrain_every"] == 0:
                    got = prefitted.pop((m, pd.Timestamp(day), tuple(ret_u.columns)), None) if pre_stats else None
                    if got is not None:
                        insts[m] = inst = got
                        pre_stats["hits"] += 1
                    else:
                        if pre_stats:
                            pre_stats["misses"] += 1
                        inst.fit(ret_u, day, mkt)
                t0 = time.perf_counter()
                views[m] = inst.predict(ret_u, day, mkt)
                t_pred[m] = (time.perf_counter() - t0) * 1000
                view_log[m].append((i, views[m]))
            non_members = {c for c, o in zip(universe, inp.ok, strict=True) if not o and c not in bad}
            for s in names:
                st = states[s]
                prices = pxf[i, [col_of[c] for c in universe]]
                shares = st.sh[[col_of[c] for c in universe]]
                st.ledger = [e for e in st.ledger if i + 1 - e[0] < p["settlement_days"]]
                unsettled = np.zeros(len(universe))
                for _, c, q in st.ledger:
                    if cols[c] in universe:
                        unsettled[universe.index(cols[c])] += q
                nav = st.cash + float((shares * prices).sum())
                dd = max(0.0, 1 - nav / max([*nav_hist[s][-252:], nav]))
                view = views.get(RULES.get(s, s))
                ratio = 1.0
                if view is not None:
                    ratio = _valid_ratio(view, universe, inp.ok)
                ctx = Context(day.date(), universe, {c: sectors.get(c, c) for c in universe}, profile, prof["lambda"],
                              p["w_max"], prof["g_max"], nav, prices, shares, st.cash, unsettled, bad & set(universe),
                              non_members, 0, ratio, dd)
                t0 = time.perf_counter()
                hold = False
                if s in RULES:
                    mu, sig = S.bl_posterior(inp, views[RULES[s]], S.tau_of(inp, settings))
                    extras = None
                    if jev_mode != "OFF":
                        nav_prev = nav_hist[s][max(len(nav_hist[s]) - H, 0)] if nav_hist[s] else nav
                        extras = {**jev_extras({"i": i, "dates": dates, "raw": raw, "cols": cols, "ret": ret_u, "idx": idx,
                                                "view": views[RULES[s]], "view_log": view_log[RULES[s]], "H": H,
                                                "nav": nav, "pnl": nav / nav_prev - 1, "ctx": ctx}), "anonymous": True}
                    res = decide_session(ctx, mu, sig, inp.pi, client, inp.hist, run_id=run_id, mode="backtest", cfg=cfg,
                                         extras=extras, conn=conn)
                    d = res.decision
                    w, orders, hold = d.weights, res.orders, d.portfolio == "HOLD"
                    decisions.append({"date": day, "source": d.source, "status": d.status, "action": d.action,
                                      "portfolio": d.portfolio, "rule_portfolio": d.rule_portfolio, "tickers": list(universe)})
                else:
                    w = S.target_weights(s, inp, settings, sectors, view, profile)
                    orders = make_orders(w, ctx, cfg)[0] if w is not None else []
                lat[s].append((time.perf_counter() - t0) * 1000 + t_pred.get(RULES.get(s, s), 0.0))
                targets[s][day] = None if w is None else dict(zip(universe, (float(x) for x in w), strict=True))
                if w is not None:
                    viol[s] += len(check_weights(w, ctx, cfg, s, hold=hold))
                last[s] = None if w is None or hold else (targets[s][day], non_members)
                if i + 1 < len(dates):
                    pending[s] = (orders, k)
        elif drift > 0 and i + 1 < len(dates):
            bad_i = None
            for s in names:
                if s in pending or last.get(s) is None:
                    continue
                tgt, nm = last[s]
                if bad_i is None:
                    fl = repository.load_quality_flags(day, conn=conn)
                    bad_i = set(fl.loc[fl["date"] == day, "ticker"])
                st = states[s]
                universe = list(tgt)
                jj = [col_of[c] for c in universe]
                prices, shares = pxf[i, jj], st.sh[jj]
                st.ledger = [e for e in st.ledger if i + 1 - e[0] < p["settlement_days"]]
                unsettled = np.zeros(len(universe))
                for _, c, q in st.ledger:
                    if cols[c] in tgt:
                        unsettled[universe.index(cols[c])] += q
                nav = st.cash + float((shares * prices).sum())
                dd = max(0.0, 1 - nav / max([*nav_hist[s][-252:], nav]))
                ctx = Context(day.date(), universe, {c: sectors.get(c, c) for c in universe}, profile, prof["lambda"],
                              p["w_max"], prof["g_max"], nav, prices, shares, st.cash, unsettled, bad_i & set(universe),
                              nm, 0, 1.0, dd)
                w_t = np.array([tgt[c] for c in universe])
                if max_drift(w_t, ctx) > drift:
                    pending[s] = (make_orders(w_t, ctx, cfg)[0], -1)
                    n_drift[s] += 1
        for s in names:
            v = states[s].cash + float((states[s].sh * pxf[i]).sum())
            nav_hist[s].append(v)
            nav_rows[s].append(v)
            to_rows[s].append(turn[s])
            cost_rows[s].append(cst[s])

    idx_days = dates[i0:]
    nav = pd.DataFrame(nav_rows, index=idx_days)
    turnover, cost = pd.DataFrame(to_rows, index=idx_days), pd.DataFrame(cost_rows, index=idx_days)
    bench = repository.load_index(dates[-1], conn=conn).get("VN30")
    bench = bench.reindex(idx_days).ffill() if bench is not None else None

    forecast, vrows, mrows = {}, [], []
    sh = int(settings.get("views", {}).get("label_shift", 0))
    for m, lg in view_log.items():
        recs = []
        for i, v in lg:
            if i + sh + H < len(dates):
                y = [np.log(raw[i + sh + H, col_of[t]] / raw[i + sh, col_of[t]]) if t in col_of else np.nan for t in v.tickers]
                if getattr(v, "relative", False):
                    y = np.array(y) - np.nanmean(y)
            else:
                continue
            recs.append({"q": v.q, "y": np.array(y), "skill": v.skill, "sigma": v.sigma_hat, "kept": v.kept})
        forecast[m] = M.forecast_quality(recs)
        if m in ("B3", "B4"):
            for i, v in lg:
                sr, qr = getattr(v, "skill_raw", None), getattr(v, "q_raw", None)
                vrows += [{"run_id": run_id, "rebalance_date": dates[i].date(), "ticker": t, "q": float(v.q[j]),
                           "omega": float(v.omega[j]) if np.isfinite(v.omega[j]) else None,
                           "skill": float(v.skill[j]), "kept": bool(v.kept[j]), "model": m,
                           "skill_raw": None if sr is None or not np.isfinite(sr[j]) else float(sr[j]),
                           "q_raw": None if qr is None or not np.isfinite(qr[j]) else float(qr[j])}
                          for j, t in enumerate(v.tickers)]
                mrows += [{"run_id": run_id, "rebalance_date": dates[i].date(), "ticker": t, "model": m, "seed": int(sd),
                           "q_raw": float(qm[j])}
                          for sd, qm in (getattr(v, "q_members", None) or {}).items() for j, t in enumerate(v.tickers)
                          if np.isfinite(qm[j])]
    metrics = {}
    for s in names:
        perf = M.performance(nav[s], turnover[s], cost[s], bench, bt["rf_annual"], rb_days[s], init_day.get(s))
        src = [d["source"] for d in decisions] if s in RULES else None
        metrics[s] = {"performance": {k_: v for k_, v in perf.items() if k_ in BASIC},
                      "extended": {k_: v for k_, v in perf.items() if k_ not in BASIC},
                      "operations": M.operations(lat[s], src, viol[s]),
                      "jev": M.jev_not_run()}
        if drift > 0:
            metrics[s]["operations"]["n_drift_rebalances"] = n_drift[s]
        fc = forecast.get(RULES.get(s, s))
        if fc is not None:
            metrics[s]["forecast"] = fc
    config = {"backtest": bt, "portfolio": p, "profile": profile, "profile_params": prof, "strategies": names,
              "models": {m: getattr(f, "__name__", str(f)) for m, f in models.items()}, "seed": seed,
              "end": str(dates[-1].date()), "rebalance_dates": [str(dates[i].date()) for i in moc],
              "cap_basis": sorted(bases), "jev_mode": jev_mode, "tickers": cols,
              "views": dict(settings.get("views", {}))}
    if drift > 0:
        config["drift_rebalance"] = drift
    if pre_stats:
        config["prefit"] = pre_stats
    if exm is not None:
        config["execution"] = {**ex_cfg, **exm.stats}
    if jev_mode != "OFF":
        config["jev"] = {k: settings["jev"][k] for k in ("model", "questions_version", "thresholds", "blend")}
    _write(conn, run_id, config, nav, turnover, cost, metrics, vrows, mrows)
    log.info("backtest %s: %d mốc, %d chiến lược", run_id, len(moc), len(names))
    return BacktestResult(run_id, [dates[i] for i in moc], nav, turnover, cost, metrics, fills, targets, decisions)
