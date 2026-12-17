"""Trang 4 (Kịch bản và what-if): sốc tham số, stress lịch sử, Monte Carlo, what-if theo thông số, xuất Excel/PDF/CSV.

Logic chép từ `app/ui/pages/4_Kich_ban.py` (phần không dùng `st`); mọi phép tính gọi hàm của `app/ui/data.py`, `scenario.py`, `export.py`.
Kịch bản chỉ mô phỏng: không ghi DB, không gọi Jev.
"""
import dataclasses
import time
from datetime import timedelta
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter

from app.analysis import REGIMES
from app.api import deps
from app.api.errors import ApiError
from app.api.files import attachment
from app.api.jsonutil import clean, frame
from app.api.schemas import ScenarioIn, WhatIfIn
from app.db import repository
from app.ui import basic, export
from app.ui import data as D
from app.ui import scenario as SC

router = APIRouter(prefix="/scenarios")
SEED = 20261125
WI_BASIC_ROWS = ["Hồ sơ", "Phương án", "Lợi suất kỳ vọng", "VaR 95% (đồng)", "Số lệnh"]


def _context(conn, setup, simulate):
    """(bundle, ngày dữ liệu, sim_today, độ trễ): `simulate` và dữ liệu cũ → mô phỏng tại ngày sau ngày dữ liệu để R01 không chặn."""
    latest = deps.require_data(conn)
    sim_today = deps.today(conn)
    lag = D.stale_sessions(latest, sim_today)
    if lag > 0 and simulate:
        sim_today = pd.Timestamp(latest).date() + timedelta(days=1)
    return deps.get_bundle(conn, setup, sim_today), latest, sim_today, lag


def _history(conn, as_of):
    def build():
        r = repository.load_returns(as_of, conn=conn)
        ix = repository.load_index(as_of, codes=("VN30",), conn=conn)["VN30"].dropna()
        r.index, ix.index = pd.to_datetime(r.index), pd.to_datetime(ix.index)
        return r, ix
    return deps.MISC.get_or_build(("hist", deps.db_key(conn), str(as_of)), build)


def _compute(conn, body: ScenarioIn):
    """Dựng kịch bản như các tab Sốc tham số, Stress lịch sử, rồi bảng quyết định/rủi ro và Monte Carlo; trả dict các thành phần."""
    setup = deps.resolve_setup(conn, body.setup)
    b, latest, sim_today, lag = _context(conn, setup, body.simulate_at_data_date)
    tickers = [t for t, o in zip(b.ctx.tickers, b.inp.ok, strict=True) if o]
    sectors = sorted(set(b.ctx.sectors.values()))
    H = int(b.cfg["settings"]["portfolio"]["rebalance_every_h"])
    nav = float(b.ctx.nav)
    w_hold = b.ctx.shares * b.ctx.prices / nav
    errors, notes = [], {}
    scen = {"Gốc": (b.mu, b.sigma)}
    sector = body.sector if body.sector is not None else ("Ngân hàng" if "Ngân hàng" in sectors else sectors[0])
    for name, kind, shock, sec in (("Sốc VN30", "index", body.shock_ix_pct, None),
                                   (f"Sốc ngành {sector}", "sector", body.shock_sec_pct, sector)):
        try:
            scen[name] = (D.shock_mu(b, kind, shock / 100.0, sec), b.sigma)
        except ValueError as e:
            errors.append(f"Không tính được kịch bản sốc ({name}): {e}")
    shocks, merr = [], []
    for r in body.combined:
        kk = {"Mã": "ticker", "Ngành": "sector", "VN30": "index"}[r.kind]
        if (kk == "ticker" and r.target not in tickers) or (kk == "sector" and r.target not in sectors):
            merr.append(f"Dòng ({r.kind}, {r.target}): loại và đối tượng không khớp.")
            continue
        shocks.append((kk, r.target, r.shock_pct / 100.0))
    errors += merr
    if (shocks or body.vol_mult != 1.0 or body.corr_pull > 0) and not merr:
        try:
            mu_c = SC.multi_shock_mu(b.mu, b.beta, list(b.ctx.tickers), b.ctx.sectors, shocks)
            scen["Sốc kết hợp"] = (mu_c, SC.shock_sigma(b.sigma, body.vol_mult, body.corr_pull))
        except ValueError as e:
            errors.append(f"Không tính được sốc kết hợp: {e}")
    ov, merrs = {}, []
    for m in body.manual:
        if m.ticker not in tickers:
            merrs.append(f"{m.ticker}: mã ngoài tập tài sản.")
        elif m.ticker in ov:
            merrs.append(f"{m.ticker}: xuất hiện nhiều lần.")
        else:
            ov[m.ticker] = m.q_pct / 100.0
    errors += merrs
    if ov and not merrs:
        try:
            scen["Nhận định tay"] = D.manual_posterior(b, ov)
        except ValueError as e:
            errors.append(f"Không tính được kịch bản nhận định tay: {e}")
    rets, ix = _history(conn, b.ctx.as_of)
    periods = [p for p in REGIMES if SC.stress_window(ix, *REGIMES[p]) is not None]
    chosen = [p for p in (body.hist_periods if body.hist_periods is not None else ("2020", "2022")) if p in periods]
    hist_rows, warnings = [], []
    for p in chosen:
        peak, trough = SC.stress_window(ix, *REGIMES[p])
        try:
            mu_h, sig_h, note = SC.historical_scenario(rets, ix, list(b.ctx.tickers), b.beta, b.sigma, peak, trough, H)
        except ValueError as e:
            warnings.append(f"Giai đoạn {p}: {e}.")
            continue
        name = f"Lịch sử {p}"
        scen[name], notes[name] = (mu_h, sig_h), note
        hist_rows.append({"Giai đoạn": p, "Đỉnh": D.fmt_date(peak), "Đáy": D.fmt_date(trough),
                          "VN30 đỉnh → đáy": D.fmt_pct(ix.loc[trough] / ix.loc[peak] - 1), "Ghi chú": note})
    tab, w = deps.solve(D.scenario_table, b, scen)
    num = SC.scenario_numeric(w, scen, nav, w_hold)
    mc_res = {}
    mc = body.mc
    dfree = mc.df if mc.dist != "Chuẩn" else None
    for name in (mc.names if mc.names is not None else list(scen)[:3]):
        if name in scen and not pd.isna(w[name].to_numpy(float)).all():
            mc_res[name] = SC.monte_carlo(w[name].to_numpy(float), *scen[name], nav, n=mc.n, seed=SEED, df=dfree)
    return {"setup": setup, "b": b, "latest": latest, "sim_today": sim_today, "lag": lag, "tickers": tickers, "sectors": sectors, "H": H,
            "nav": nav, "w_hold": w_hold, "scen": scen, "errors": errors, "warnings": warnings, "notes": notes, "tab": tab, "w": w,
            "num": num, "hist_rows": hist_rows, "periods": periods, "mc_res": mc_res, "dfree": dfree, "sector": sector}


def _histograms(mc_res, bins=60):
    """Histogram lãi/lỗ cho từng kịch bản trên cùng các mép khoảng (thay cho gửi cả 20000 điểm)."""
    if not mc_res:
        return {}
    allv = np.concatenate([r["pnl"] for r in mc_res.values()])
    edges = np.histogram_bin_edges(allv, bins=bins)
    return {n: {"edges": edges, "counts": np.histogram(r["pnl"], bins=edges)[0]} for n, r in mc_res.items()}


def _mc_num(mc_res):
    return pd.DataFrame({n: {"p_loss": r["p_loss"], "median": r["median"], "var95": r["var95"], "cvar95": r["cvar95"]}
                         for n, r in mc_res.items()}).T if mc_res else None


@router.post("/analyze")
def analyze(body: ScenarioIn, *, conn: deps.Db):
    """Mọi tab trang 4 (sốc, lịch sử, Monte Carlo) và các bảng tổng hợp theo kịch bản; số thực kèm bản đã định dạng."""
    c = _compute(conn, body)
    b, nav, scen, tab, w, num = c["b"], c["nav"], c["scen"], c["tab"], c["w"], c["num"]
    shock_ix = body.shock_ix_pct
    loss = basic.shock_loss_vnd(w["Gốc"], b.beta, nav, shock_ix / 100.0)
    pnl_base = pd.Series({n: float(SC.stress_test(w[["Gốc"]], s, nav)["Gốc"]) for n, s in scen.items() if n != "Gốc"}, dtype=float)
    show_tab = tab.drop(columns=["Trạng thái Judge", "Số cảnh báo mềm"]).rename(columns={"Turnover so với hiện tại": "Phần danh mục thay đổi"})
    show_tab["Phương án"] = show_tab["Phương án"].map(lambda x: D.PORTFOLIO_VI.get(x, x))
    show_tab["Hành động"] = show_tab["Hành động"].map(lambda x: x[:1].upper() + x[1:] if isinstance(x, str) else x)
    risk_view = pd.DataFrame({
        "Lợi suất kỳ vọng": num["ret"].map(D.fmt_pct), "Độ lệch chuẩn": num["vol"].map(D.fmt_pct),
        "VaR 95% (đồng)": num["var95_vnd"].map(D.fmt_num), "CVaR 95% (đồng)": num["cvar95_vnd"].map(D.fmt_num),
        "Số mã": num["n_names"].map(lambda v: "–" if pd.isna(v) else str(int(v)))})
    diff = w.sub(w["Gốc"], axis=0).drop(columns="Gốc")
    diff = diff[(diff.abs() >= 0.005).any(axis=1)]
    mc_res = c["mc_res"]
    mc_tab = pd.DataFrame({n: {"Xác suất lỗ": D.fmt_pct(r["p_loss"], 1), "Trung vị (đồng)": D.fmt_num(r["median"]),
                               "VaR 95% (đồng)": D.fmt_num(r["var95"]), "CVaR 95% (đồng)": D.fmt_num(r["cvar95"])}
                           for n, r in mc_res.items()}).T if mc_res else None
    return clean({
        "as_of": b.ctx.as_of, "as_of_fmt": D.fmt_date(b.ctx.as_of), "latest": c["latest"], "lag": c["lag"],
        "simulated": c["sim_today"] != deps.today(conn), "horizon": c["H"], "nav": nav, "profile": c["setup"].profile, "view_note": b.view_note,
        "tickers": c["tickers"], "sectors": c["sectors"], "sector": c["sector"], "periods_available": c["periods"],
        "errors": c["errors"], "warnings": c["warnings"], "notes": c["notes"], "scenarios": list(scen),
        "shock_loss": {"value": loss, "shock_pct": shock_ix, "nav_fmt": D.fmt_num(nav), "loss_fmt": D.fmt_num(abs(loss)),
                       "direction": "giảm" if loss < 0 else "tăng", "index_direction": "giảm" if shock_ix < 0 else "tăng",
                       "shock_abs_fmt": D.fmt_num(abs(shock_ix), 1)},
        "pnl_base": [{"name": n, "value": v, "pct": v / nav, "value_fmt": D.fmt_num(v), "pct_fmt": D.fmt_pct(v / nav)}
                     for n, v in pnl_base.items()],
        "decision_table": tab, "decision_table_basic": show_tab, "risk": num, "risk_fmt": risk_view,
        "weights": w, "weights_diff": diff, "weights_diff_fmt": diff.map(D.fmt_pct), "history_rows": frame(pd.DataFrame(c["hist_rows"]), index=False)
        if c["hist_rows"] else None,
        "monte_carlo": None if not mc_res else {
            "names": list(mc_res), "n": body.mc.n, "dist": body.mc.dist, "df": c["dfree"], "stats": _mc_num(mc_res), "stats_fmt": mc_tab,
            "histograms": _histograms(mc_res)}})


def _scenario_files(c, body):
    b, nav = c["b"], c["nav"]
    s = c["setup"]
    meta = {"Ngày dữ liệu": D.fmt_date(b.ctx.as_of), "Vốn (đồng)": nav, "Hồ sơ": s.profile, "λ": s.risk_lambda,
            "Tỷ trọng tối đa một mã": s.w_max, "Tỷ trọng tối đa một ngành": s.g_max, "Mô hình nhận định": s.view_model,
            "Kỳ H (phiên)": c["H"], **{f"Ghi chú {n}": v for n, v in c["notes"].items()}}
    return meta, _mc_num(c["mc_res"])


@router.post("/export/{kind}")
def export_scenarios(kind: Literal["xlsx", "pdf", "csv"], body: ScenarioIn, *, conn: deps.Db):
    """Xuất kịch bản: Excel, PDF hoặc CSV tỷ trọng (cùng hàm `export.*` với nút tải ở trang 4)."""
    c = _compute(conn, body)
    meta, mc_num = _scenario_files(c, body)
    day = c["b"].ctx.as_of
    if kind == "xlsx":
        return attachment(export.scenarios_to_excel(c["tab"], c["num"], c["w"], meta, mc_num), f"kich_ban_{day}.xlsx", "xlsx")
    if kind == "pdf":
        return attachment(export.scenarios_to_pdf(c["tab"], c["num"], c["w"], meta, mc_num), f"kich_ban_{day}.pdf", "pdf")
    return attachment(export.weights_csv(c["w"]), f"ty_trong_kich_ban_{day}.csv", "csv")


def _signed(v, f):
    """Chênh lệch có dấu (+/-); ~0 → None (như trang 4)."""
    return None if pd.isna(v) or abs(v) < 1e-12 else ("+" if v > 0 else "") + f(v)


def _pv(d):
    p = D.PORTFOLIO_VI.get(d.portfolio, d.portfolio or "–")
    return p[:1].upper() + p[1:]


def _short(d):
    return "Giữ nguyên" if d.portfolio == "HOLD" else _pv(d)


def _fmt_row(r):
    return (r.map(D.fmt_pct) if r.name in export.WI_PCT else r.map(D.fmt_num) if r.name in export.WI_MONEY
            else r.map(lambda v: D.fmt_num(v, 1) if isinstance(v, float) else str(v)))


def _whatif(conn, body: WhatIfIn):
    """Tính what-if như `whatif_panel` của trang 4; trả dict, `same`/`errors` khi chưa tính được."""
    setup = deps.resolve_setup(conn, body.setup)
    b, _, _, _ = _context(conn, setup, body.simulate_at_data_date)
    nav, H = float(b.ctx.nav), int(b.cfg["settings"]["portfolio"]["rebalance_every_h"])
    w_hold = b.ctx.shares * b.ctx.prices / nav
    a = body.alt
    known = a.profile in b.cfg["settings"]["profiles"]
    dflt = D.lever_defaults(a.profile) if known else {}
    alt = dataclasses.replace(setup, profile=a.profile, risk_lambda=a.risk_lambda, w_max=a.w_max, g_max=a.g_max,
                              **{k: D.lever_override(getattr(a, k), dflt.get(k, -1))
                                 for k in D.LEVERS if k in a.model_fields_set})
    eff, eff_alt = D.effective_levers(setup), D.effective_levers(alt) if known else D.effective_levers(setup)
    changed = [(lbl, f(x), f(y)) for lbl, x, y, f in (
        ("Hồ sơ", setup.profile, alt.profile, str), ("λ", setup.risk_lambda, alt.risk_lambda, lambda v: D.fmt_num(v, 2)),
        ("Trần mã", setup.w_max, alt.w_max, lambda v: D.fmt_pct(v, 0)),
        ("Trần ngành", setup.g_max, alt.g_max, lambda v: D.fmt_pct(v, 0))) if f(x) != f(y)]
    changed += [(D.LEVERS[k][0], D.lever_fmt(k, eff[k]), D.lever_fmt(k, eff_alt[k])) for k in D.LEVERS
                if D.lever_fmt(k, eff[k]) != D.lever_fmt(k, eff_alt[k])]
    base = {"as_of": b.ctx.as_of, "horizon": H, "changed": [{"label": k, "old": o, "new": n} for k, o, n in changed],
            "same": alt == setup, "errors": {}}
    if alt == setup:
        return base, None
    _, wi_err = D.check_setup(alt.capital, alt.profile, alt.risk_lambda, alt.w_max, alt.g_max,
                              pd.DataFrame(list(setup.holdings), columns=["ticker", "shares"]), D.market_info(conn), alt.view_model,
                              b.cfg["settings"], levers=D.lever_dict(alt))
    if wi_err:
        return {**base, "errors": wi_err}, None
    t0 = time.perf_counter()

    def work():
        _, d0, o0 = D.evaluate(b)
        t1 = time.perf_counter()
        b2 = D.rebind(b, setup, alt)
        t2 = time.perf_counter()
        c1, d1, o1 = D.evaluate(b2)
        return d0, o0, b2, c1, d1, o1, (t2 - t1) * 1000, (time.perf_counter() - t2) * 1000
    d0, o0, b2, c1, d1, o1, ms_ctx, ms_eval = deps.solve(work)
    cmp = SC.whatif_compare(
        {"Hiện tại": {"setup": setup, "decision": d0, "orders": o0, "w": d0.weights, "mu": b.mu, "sigma": b.sigma, "nav": nav}},
        {"Thử": {"setup": alt, "decision": d1, "orders": o1, "w": d1.weights, "mu": b2.mu, "sigma": b2.sigma, "nav": alt.capital}})
    cmp["Chênh lệch"] = SC.whatif_delta(cmp)
    ms = (time.perf_counter() - t0) * 1000
    show = cmp[["Hiện tại", "Thử"]].apply(_fmt_row, axis=1)
    show["Chênh lệch"] = [_signed(v, D.fmt_pct if n in export.WI_PCT else D.fmt_num if n in export.WI_MONEY else lambda x: D.fmt_num(x, 1)) or ""
                          for n, v in cmp["Chênh lệch"].items()]
    view_basic = show.loc[WI_BASIC_ROWS].copy()
    view_basic.loc["Phương án", ["Hiện tại", "Thử"]] = [_pv(d0), _pv(d1)]
    wt = D.weight_table(b.ctx.tickers, {"Hiện tại": d0.weights if d0.weights is not None else w_hold,
                                        "Thử": d1.weights if d1.weights is not None else w_hold})
    cost = next((c.metrics["est_cost"] for c in c1 if c.name == d1.portfolio), None)
    r1 = cmp["Thử"]
    return {**base, "alt": deps.setup_dict(alt), "ms": ms, "ms_ctx": ms_ctx, "ms_eval": ms_eval,
            "cards": {"portfolio": _short(d1), "portfolio_now": _short(d0), "portfolio_try_long": _pv(d1), "portfolio_now_long": _pv(d0),
                      "ret": D.fmt_pct(r1["Lợi suất kỳ vọng"]), "ret_delta": _signed(cmp.loc["Lợi suất kỳ vọng", "Chênh lệch"], D.fmt_pct),
                      "var": D.fmt_num(r1["VaR 95% (đồng)"]) + " đ",
                      "var_delta": _signed(cmp.loc["VaR 95% (đồng)", "Chênh lệch"], lambda v: D.fmt_num(v) + " đ"),
                      "n_orders": str(int(r1["Số lệnh"])), "n_orders_delta": _signed(cmp.loc["Số lệnh", "Chênh lệch"], lambda v: D.fmt_num(v))},
            "blocked": [D.PORTFOLIO_VI.get(c.name, c.name) for c in c1 if c.passed_hard_rules is False],
            "why": [D.fmt_msg(r) for r in d1.reasons if r != "mode=OFF"],
            "compare": cmp, "table": show, "table_basic": view_basic, "weights": wt, "orders": export.orders_frame(o1),
            "orders_fmt": export.orders_frame(o1).assign(**{"Số cổ phiếu": lambda d: d["Số cổ phiếu"].map(D.fmt_num),
                                                           "Giá trị ước tính (đồng)": lambda d: d["Giá trị ước tính (đồng)"].map(D.fmt_num)}),
            "lot": b.cfg["settings"]["portfolio"]["lot_size"], "cost_note": None if not cost else D.fmt_num(cost * alt.capital)}, \
        {"cmp": cmp, "show": show, "wt": wt, "o1": o1, "b": b, "alt": alt, "changed": changed, "d0": d0, "d1": d1, "ms": ms, "H": H}


@router.post("/whatif")
def whatif(body: WhatIfIn, *, conn: deps.Db):
    """What-if theo thông số (hồ sơ, λ, trần mã, trần ngành): so quyết định của hệ luật với thiết lập hiện tại."""
    out, _ = _whatif(conn, body)
    return clean(out)


@router.post("/whatif/export/{kind}")
def export_whatif(kind: Literal["xlsx", "pdf", "csv"], body: WhatIfIn, *, conn: deps.Db):
    """Xuất what-if: Excel, PDF hoặc CSV bảng so sánh."""
    _, internals = _whatif(conn, body)
    if internals is None:
        raise ApiError(409, "Thông số thử trùng thiết lập hiện tại hoặc chưa hợp lệ nên chưa có kết quả để xuất.")
    i = internals
    wmeta = {"Ngày dữ liệu": D.fmt_date(i["b"].ctx.as_of), "Vốn (đồng)": i["alt"].capital, "Kỳ H (phiên)": i["H"],
             **{f"{lbl} (hiện tại → thử)": f"{old} → {new}" for lbl, old, new in i["changed"]},
             "Phương án (hiện tại → thử)": f"{_pv(i['d0'])} → {_pv(i['d1'])}", "Thời gian tính lại (ms)": round(i["ms"], 1)}
    day = i["b"].ctx.as_of
    if kind == "xlsx":
        return attachment(export.whatif_to_excel(i["cmp"], i["wt"], i["o1"], wmeta), f"what_if_{day}.xlsx", "xlsx")
    if kind == "pdf":
        return attachment(export.whatif_to_pdf(i["show"], i["wt"], i["o1"], wmeta), f"what_if_{day}.pdf", "pdf")
    return attachment(export.whatif_csv(i["cmp"]), f"what_if_{day}.csv", "csv")

