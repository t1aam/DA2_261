"""Logic cho giao diện Streamlit: hàm thuần nhận kết nối DuckDB, trả DataFrame/số/dataclass. Trang chỉ hiển thị.

Giả định riêng của UI:
- Ngày quyết định = ngày giá mới nhất trong DB; mọi đại lượng chỉ dùng dữ liệu <= ngày đó (repository.load_*).
- "Vốn" = tổng tài sản (NAV) = tiền mặt + giá trị cổ phiếu đang giữ; tiền mặt = vốn - giá trị cổ phiếu (phải >= 0).
- Cổ phiếu đang giữ coi như đã về tài khoản (unsettled = 0), drawdown hiện tại = 0 (R14 không kích hoạt): UI không theo dõi sổ lệnh.
- Dữ liệu trễ = số ngày làm việc (thứ Hai-thứ Sáu, không trừ ngày lễ) sau ngày giá mới nhất tới hôm qua.
- Kịch bản sốc VN30: mu_BL += beta_i * ln(1 + sốc), beta hồi quy 252 phiên lợi suất log trên VN30-Index; sốc ngành: mu_BL_i += ln(1 + sốc)
  cho mã trong ngành; Sigma giữ nguyên. Nhận định tay: q_i nhập theo % lợi suất log kỳ H, Omega_i = tau * Sigma_ii (He-Litterman).
- Biên hiệu quả (CLA) chỉ có ràng buộc w_max, không có trần ngành; các phương án (đã có trần ngành) có thể nằm trong biên.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import uuid
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from app import analysis
from app.backtest import report
from app.config import load_rules, load_settings
from app.db import engine, repository
from app.dss.decision.jev_gate import run_gate
from app.dss.optimization.candidates import generate_candidates
from app.dss.optimization.cla import cla, weights_at
from app.dss.orders import make_orders
from app.dss.rules.engine import make_cfg
from app.dss.session import decide_session
from app.dss.types import Context, ViewSet, is_num, validate_bounds
from app.models import strategies as S
from app.models.views import view_options

PERIODS = {"W": "Tuần", "M": "Tháng", "Q": "Quý"}
CHART_DAYS = {"W": 120, "M": 400, "Q": 1100}
ACTION_VI = {"REBALANCE": "tái cân bằng", "HOLD": "giữ nguyên danh mục", "REDUCE_RISK": "giảm rủi ro",
             "BLOCKED": "không đề xuất giao dịch"}
MAX_CAPITAL = 1e13
LAMBDA_MAX = 50.0
BETA_WINDOW = 252


def fmt_num(x, nd=0):
    """Định dạng số với `nd` chữ số thập phân."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_pct(x, nd=2):
    """Định dạng phần trăm với `nd` chữ số thập phân."""
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else fmt_num(100 * x, nd) + "%"


def fmt_msg(text):
    """Đổi số kiểu en-US trong thông điệp của lõi (500,678,076; 0.999) sang vi-VN (500.678.076; 0,999)."""
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+",
                  lambda m: m.group().translate(str.maketrans(",.", ".,")), str(text))


def fmt_date(d):
    """Định dạng ngày."""
    return pd.Timestamp(d).strftime("%d/%m/%Y")


def latest_date(conn):
    """Ngày giá mới nhất trong DB."""
    return conn.cursor().execute("SELECT max(date) FROM market.prices_daily").fetchone()[0]


def stale_sessions(latest, today=None):
    """Số ngày làm việc từ hôm sau `latest` tới hôm qua."""
    return int(np.busday_count(pd.Timestamp(latest).date() + timedelta(days=1), today or date.today()))


DEMO_ENV = "DSS_DEMO"


def demo_mode():
    """Chế độ demo: biến môi trường DSS_DEMO=1, do `scripts/launch.py` đặt khi không cập nhật được dữ liệu tới
    phiên gần nhất (không mạng, nguồn VCI lỗi, hoặc người dùng chọn chạy offline)."""
    return os.environ.get(DEMO_ENV) == "1"


def today(conn):
    """Ngày "hôm nay" của ứng dụng: ngày máy; chế độ demo → ngày sau phiên dữ liệu mới nhất (cùng cơ chế nút "Mô phỏng tại ngày dữ
    liệu" của trang Kịch bản), để luật R01 không chặn khuyến nghị trên dữ liệu cũ. DB chưa có giá → ngày máy."""
    latest = latest_date(conn) if demo_mode() else None
    return pd.Timestamp(latest).date() + timedelta(days=1) if latest is not None else date.today()


def market_overview(conn, period):
    """Tổng quan thị trường kỳ `period` ∈ W/M/Q tới ngày dữ liệu mới nhất (analysis.market_trend + đường chỉ số, biến động)."""
    as_of = latest_date(conn)
    px = repository.load_panel(as_of, field="close", conn=conn)
    ix = repository.load_index(as_of, conn=conn)
    if ix.empty:
        raise ValueError("chưa có chuỗi VN30-Index / VNINDEX trong market.index_daily; chạy `python -m app.data.jobs full` để tải")
    if len(ix) < 2 or len(px) < 2:
        raise ValueError("mới có 1 phiên dữ liệu, chưa đủ để so sánh theo kỳ; tải thêm lịch sử rồi tải lại trang")
    px.index, ix.index = pd.to_datetime(px.index), pd.to_datetime(ix.index)
    prices = px.rename_axis(columns="ticker").stack().rename("close").reset_index()
    index = ix.rename_axis(columns="index_code").stack().rename("close").reset_index()
    tr = analysis.market_trend(prices, index, period, repository.load_sectors(conn))
    lr = np.log(ix).diff()
    tail = ix[ix.index >= ix.index.max() - pd.Timedelta(days=CHART_DAYS[period])]
    return {**tr, "as_of": pd.Timestamp(as_of).date(), "index_chart": tail / tail.iloc[0] * 100,
            "vol20": lr.tail(20).std() * math.sqrt(analysis.ANN), "vol_period": _period_vol(lr, tr["period_start"])}


def _period_vol(lr, start):
    r = lr[lr.index >= pd.Timestamp(start)]
    return r.std() * math.sqrt(analysis.ANN) if len(r) >= 5 else pd.Series(np.nan, index=lr.columns)


def data_status(conn, today=None):
    """Trạng thái dữ liệu: ngày mới nhất và số ngày làm việc bị trễ."""
    latest = latest_date(conn)
    c = conn.cursor()
    return {"latest": pd.Timestamp(latest).date(),
            "lag": max(0, stale_sessions(latest, today)),
            "n_latest": c.execute("SELECT COUNT(DISTINCT ticker) FROM market.prices_daily WHERE date = ?", [latest]).fetchone()[0],
            "flag_counts": c.execute("SELECT quality_flag AS cờ, COUNT(*) AS số_dòng FROM market.prices_daily "
                                     "WHERE quality_flag IS NOT NULL AND quality_flag <> 'OK' GROUP BY 1 ORDER BY 1").df(),
            "flag_rows": repository.load_quality_flags(latest, conn=conn)}


@dataclass(frozen=True)
class Setup:
    """Thiết lập của người dùng (vốn, hồ sơ, cổ phiếu đang giữ)."""
    capital: float
    profile: str
    risk_lambda: float
    w_max: float
    g_max: float
    holdings: tuple = ()
    view_model: str = "B4"
    tau: float | None = None
    reject_cost: float | None = None
    cvar_limit: float | None = None
    dd_limit: float | None = None
    turnover_warn: float | None = None
    fee_rate: float | None = None
    user_views: tuple = ()
    bounds: tuple = ()

    @property
    def held(self):
        """Cổ phiếu đang giữ dạng dict."""
        return dict(self.holdings)


LEVERS = {"tau": ("τ (mức tin vào dự báo)", 0.005, 0.2), "reject_cost": ("d (chi phí từ chối)", 0.05, 0.5),
          "cvar_limit": ("Giới hạn CVaR95", 0.01, 0.5), "dd_limit": ("Giới hạn drawdown", 0.02, 0.6),
          "turnover_warn": ("Ngưỡng cảnh báo turnover", 0.05, 1.0), "fee_rate": ("Phí giao dịch một chiều", 0.0, 0.01)}


def _num_or_auto(v):
    """"auto" (τ = H/T, CVaR = của phương án hồ sơ) giữ nguyên dạng chuỗi; còn lại ép về số."""
    return v if v == "auto" else float(v)


def lever_override(v, dflt):
    """Giá trị đặt tay từ ô nhập → None (dùng mặc định) nếu để trống hoặc trùng mặc định số; mặc định "auto" thì mọi số là đặt tay."""
    return None if v is None or (dflt != "auto" and abs(v - dflt) < 1e-9) else v


def lever_differs(v, dflt):
    """Giá trị đang dùng khác mặc định (so được cả "auto")."""
    return v != dflt if "auto" in (v, dflt) else abs(v - dflt) > 1e-12


def lever_defaults(profile, settings=None):
    """Giá trị mặc định của các tham số điều chỉnh: τ, phí từ settings; CVaR/drawdown theo hồ sơ; turnover từ rules.yaml R10 ("auto": theo U_k);
    d = 1 − θ_hi (θ_hi đã hiệu chỉnh trong config/jev_thresholds_calibrated.yaml nếu có, không thì settings)."""
    s, rules = (settings, _config_cached()[1]) if settings else _config_cached()
    try:
        from app.backtest.jev_backtest import load_thresholds
        theta_hi = float(load_thresholds()[0]["theta_hi"])
    except (OSError, KeyError):
        theta_hi = float(s["jev"]["thresholds"]["theta_hi"])
    r10 = next(r for r in rules["rules"] if r["id"] == "R10")["params"]["turnover_warn"]
    p = s["profiles"][profile]
    return {"tau": _num_or_auto(s["portfolio"]["tau_bl"]), "reject_cost": 1.0 - theta_hi, "cvar_limit": _num_or_auto(p["cvar95_limit"]),
            "dd_limit": _num_or_auto(p["drawdown_limit"]), "turnover_warn": _num_or_auto(r10), "fee_rate": float(s["portfolio"]["fee_rate"])}


def effective_levers(setup, settings=None):
    """Giá trị đang dùng của từng tham số điều chỉnh (đặt tay, hoặc mặc định nếu None)."""
    d = lever_defaults(setup.profile, settings)
    return {k: d[k] if getattr(setup, k) is None else float(getattr(setup, k)) for k in LEVERS}


def lever_fmt(k, v):
    """Giá trị tham số điều chỉnh dạng vi-VN."""
    if v == "auto":
        return "tự động"
    return fmt_num(v, 3) if k == "tau" else fmt_pct(v, 2 if k == "fee_rate" else 1 if k != "reject_cost" else 0)


def lever_dict(setup):
    """{tên: giá trị đặt tay | None} của thiết lập (đầu vào `check_setup(levers=...)`)."""
    return {k: getattr(setup, k) for k in LEVERS}


def lever_rows(setup, settings=None):
    """[{key, label, value, value_fmt, custom}] các tham số điều chỉnh đang dùng (custom: khác mặc định cấu hình)."""
    eff, dflt = effective_levers(setup, settings), lever_defaults(setup.profile, settings)
    return [{"key": k, "label": LEVERS[k][0], "value": v, "value_fmt": lever_fmt(k, v), "custom": lever_differs(v, dflt[k])}
            for k, v in eff.items()]


def default_setup(profile="Cân bằng", settings=None):
    """Thiết lập mặc định theo hồ sơ."""
    s = settings or load_settings()
    p = s["profiles"][profile]
    return Setup(float(s["backtest"]["initial_capital"]), profile, float(p["lambda"]), float(s["portfolio"]["w_max"]),
                 float(p["g_max"]))


def market_info(conn):
    """(ngày, thành viên VN30, giá cuối ffill theo mã, ngành dict, mã giao dịch được) cho kiểm tra đầu vào.
    Mã giao dịch được = thành viên có giá đúng ngày quyết định, không bị gắn cờ và đủ lịch sử để ước lượng Σ: tập lõi thật sự dùng (build_bundle)."""
    as_of = latest_date(conn)
    panel = repository.load_panel(as_of, conn=conn)
    members = set(repository.load_members(as_of, conn=conn)) or set(panel.columns)
    fl = repository.load_quality_flags(as_of, conn=conn)
    bad = set(fl.loc[pd.to_datetime(fl["date"]) == pd.Timestamp(as_of), "ticker"])
    last = panel.iloc[-1]
    tradable = {c for c in panel.columns if not np.isnan(last[c]) and c in members and c not in bad}
    returns, idx = repository.load_returns(as_of, conn=conn), repository.load_index(as_of, conn=conn)
    if "VN30" in idx.columns:
        for d in (returns, idx):
            d.index = pd.to_datetime(d.index)
        s = load_settings()
        universe = [c for c in panel.columns if not np.isnan(last[c])]
        inp = S.build_inputs(returns, idx["VN30"], repository.load_market_cap(as_of, conn=conn), universe, tradable, s,
                             pd.Timestamp(s["backtest"]["train_start"]))
        if inp.ok.any():
            tradable = {c for c, o in zip(universe, inp.ok, strict=True) if o}
    return pd.Timestamp(as_of).date(), members, panel.ffill().iloc[-1], repository.load_sectors(conn).to_dict(), tradable


def _blank(v):
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def parse_holdings(df):
    """DataFrame (ticker, shares) → (dict mã → số cổ phiếu nguyên >= 0, danh sách lỗi). Dòng trống bị bỏ qua."""
    out, errs = {}, []
    for k, (t, q) in enumerate(zip(df["ticker"], df["shares"], strict=True), 1):
        if _blank(t) and _blank(q):
            continue
        if _blank(t):
            errs.append(f"Dòng {k}: thiếu mã cổ phiếu.")
            continue
        t = str(t).strip().upper()
        if _blank(q) or not is_num(q):
            errs.append(f"{t}: số cổ phiếu phải là một số.")
        elif q < 0:
            errs.append(f"{t}: số cổ phiếu âm ({fmt_num(q)}); nhập số không âm.")
        elif q != int(q):
            errs.append(f"{t}: số cổ phiếu phải là số nguyên, nhận {fmt_num(q, 2)}.")
        elif t in out:
            errs.append(f"{t}: xuất hiện nhiều lần; gộp thành một dòng.")
        elif q > 0:
            out[t] = int(q)
    return out, errs


def _check_holdings(held, herr, members, last_px, bad):
    """Lỗi danh mục hiện có: dòng sai, mã ngoài rổ, mã chưa có giá."""
    for m in herr:
        bad("holdings", m)
    for t in sorted(held):
        if t not in members:
            bad("holdings", f"{t}: không thuộc rổ VN30 hiện hành; xoá dòng này hoặc sửa mã.")
        elif not is_num(last_px.get(t)):
            bad("holdings", f"{t}: chưa có giá trong dữ liệu; xoá dòng này.")


def _check_alloc(tradable, sectors, w_max, g_max, info, bad):
    """w_max/g_max phải đủ rộng để phân bổ 100% vốn."""
    sizes = {}
    for t in tradable:
        sizes.setdefault(sectors.get(t, t), 0)
        sizes[sectors.get(t, t)] += 1
    if sum(min(g_max, n * w_max) for n in sizes.values()) < 1 - 1e-9:
        bad("g_max", f"w_max {fmt_pct(w_max, 0)} và g_max {fmt_pct(g_max, 0)} quá chặt: không thể phân bổ đủ 100% vốn cho {len(tradable)} mã có giá ngày {fmt_date(info[0])}; "
                     "tăng w_max hoặc g_max.")


def _check_value(held, last_px, capital, bad):
    """Giá trị cổ phiếu đang giữ không vượt vốn."""
    value = sum(q * float(last_px[t]) for t, q in held.items())
    if value > capital:
        bad("holdings", f"Giá trị cổ phiếu {fmt_num(value)} đồng vượt vốn {fmt_num(capital)} đồng; tăng vốn hoặc giảm số cổ phiếu.")


def _check_params(capital, profile, lam, w_max, g_max, view_model, s, bad):
    """Lỗi từng tham số đầu vào (hồ sơ, vốn, λ, w_max, g_max, nguồn nhận định)."""
    if profile not in s["profiles"]:
        bad("profile", f"Hồ sơ phải là một trong: {', '.join(s['profiles'])}.")
    if not is_num(capital) or capital <= 0:
        bad("capital", "Vốn phải là số dương.")
    elif capital > MAX_CAPITAL:
        bad("capital", f"Vốn vượt {fmt_num(MAX_CAPITAL)} đồng; nhập giá trị nhỏ hơn.")
    if not is_num(lam) or not 0 < lam <= LAMBDA_MAX:
        bad("lam", f"λ phải nằm trong khoảng (0; {fmt_num(LAMBDA_MAX)}].")
    if not is_num(w_max) or not 0 < w_max <= 1:
        bad("w_max", "w_max phải nằm trong khoảng (0; 1], ví dụ 0,20 là 20% mỗi mã.")
    if not is_num(g_max) or not 0 < g_max <= 1:
        bad("g_max", "g_max phải nằm trong khoảng (0; 1], ví dụ 0,40 là 40% mỗi ngành.")
    if view_model not in ("B4", "B3", "none"):
        bad("view_model", "Nguồn nhận định phải là B4, B3 hoặc không dùng.")


def _check_levers(levers, bad):
    """Mỗi tham số điều chỉnh (nếu đặt) phải là số trong khoảng của `LEVERS`."""
    for k, v in levers.items():
        if k not in LEVERS:
            bad(k, f"Tham số {k} không tồn tại.")
        elif v is None:
            continue
        else:
            label, lo, hi = LEVERS[k]
            if not is_num(v) or not lo <= v <= hi:
                bad(k, f"{label} phải nằm trong khoảng [{fmt_num(lo, 3)}; {fmt_num(hi, 3)}].")


def parse_bounds(df):
    """DataFrame (ticker, lo, hi) theo % → (list (mã, sàn | None, trần | None) dạng phân số, danh sách lỗi). Dòng trống bị bỏ qua."""
    out, errs, seen = [], [], set()
    for k, (t, lo, hi) in enumerate(zip(df["ticker"], df["lo"], df["hi"], strict=True), 1):
        if _blank(t) and _blank(lo) and _blank(hi):
            continue
        if _blank(t):
            errs.append(f"Cận tỷ trọng, dòng {k}: thiếu mã cổ phiếu.")
            continue
        t = str(t).strip().upper()
        if t in seen:
            errs.append(f"{t}: có nhiều dòng cận tỷ trọng; gộp thành một dòng.")
            continue
        seen.add(t)
        bad = [n for n, v in (("tối thiểu", lo), ("tối đa", hi)) if not _blank(v) and (not is_num(v) or not 0 <= v <= 100)]
        if bad:
            errs.append(f"{t}: {' và '.join(bad)} phải là số từ 0% đến 100%.")
        elif _blank(lo) and _blank(hi):
            continue
        elif not _blank(lo) and not _blank(hi) and lo > hi + 1e-9:
            errs.append(f"{t}: tối thiểu {fmt_num(lo, 2)}% lớn hơn tối đa {fmt_num(hi, 2)}%; đổi lại cho đúng.")
        else:
            out.append((t, None if _blank(lo) else float(lo) / 100.0, None if _blank(hi) else float(hi) / 100.0))
    return out, errs


def parse_user_views(df):
    """DataFrame (ticker, q, c) theo % → (list (mã, q log kỳ H, c ∈ (0; 1)), danh sách lỗi). q là lợi suất vượt kỳ vọng kỳ H (%), cách đổi
    giống ô Nhận định tay ở trang Kịch bản (q/100); c trống = 50%."""
    out, errs, seen = [], [], set()
    for k, (t, q, c) in enumerate(zip(df["ticker"], df["q"], df["c"], strict=True), 1):
        if _blank(t) and _blank(q) and _blank(c):
            continue
        if _blank(t):
            errs.append(f"Nhận định, dòng {k}: thiếu mã cổ phiếu.")
            continue
        t = str(t).strip().upper()
        if t in seen:
            errs.append(f"{t}: có nhiều dòng nhận định; gộp thành một dòng.")
        elif _blank(q) or not is_num(q) or abs(q) > 100:
            errs.append(f"{t}: lợi suất kỳ vọng phải là số từ −100% đến 100% (ví dụ 3 là +3% trong kỳ).")
        elif not _blank(c) and (not is_num(c) or not 0 < c < 100):
            errs.append(f"{t}: mức tin phải nằm giữa 0% và 100% (không gồm hai đầu), ví dụ 50.")
        else:
            out.append((t, float(q) / 100.0, 0.5 if _blank(c) else float(c) / 100.0))
        seen.add(t)
    return out, errs


def bound_arrays(bounds, tickers, w_max):
    """(sàn, trần) theo thứ tự `tickers` từ Setup.bounds; ô trống = 0 và w_max; mã không có trong `tickers` bị bỏ qua."""
    lo, hi = np.zeros(len(tickers)), np.full(len(tickers), float(w_max))
    for t, a, b in bounds:
        if t in tickers:
            i = tickers.index(t)
            lo[i] = 0.0 if a is None else a
            hi[i] = float(w_max) if b is None else b
    return lo, hi


def with_bounds(ctx, setup):
    """ctx với cận người dùng của `setup`; không đặt cận → ctx không đổi. ValueError (tiếng Việt) nếu cận không khả thi."""
    if not setup.bounds:
        return replace(ctx, w_lo=None, w_hi=None)
    unknown = [t for t, *_ in setup.bounds if t not in ctx.tickers]
    if unknown:
        raise ValueError(f"cận tỷ trọng cho mã ngoài tập tài sản hôm nay: {unknown}")
    lo, hi = bound_arrays(setup.bounds, ctx.tickers, ctx.w_max)
    validate_bounds(ctx, lo, hi)
    return replace(ctx, w_lo=lo, w_hi=hi)


def _check_prefs(bounds, user_views, members, tradable, sectors, w_max, g_max, err, bad):
    """Cận và nhận định của người dùng: mã thuộc rổ, trần không vượt w_max, đủ chỗ phân bổ đủ 100% (dùng `validate_bounds`)."""
    from types import SimpleNamespace

    for t, *_ in bounds:
        if t not in members:
            bad("bounds", f"{t}: không thuộc rổ VN30 hiện hành; xoá dòng này hoặc sửa mã.")
    for t, *_ in user_views:
        if t not in members:
            bad("user_views", f"{t}: không thuộc rổ VN30 hiện hành; xoá dòng này hoặc sửa mã.")
        elif t not in tradable:
            bad("user_views", f"{t}: hôm nay chưa giao dịch được (thiếu giá, bị gắn cờ hoặc thiếu lịch sử giá để ước lượng rủi ro) nên chưa đưa nhận định cho mã này được.")
    for t, lo, hi in bounds:
        if hi is not None and hi > w_max + 1e-12:
            bad("bounds", f"{t}: tối đa {fmt_pct(hi, 2)} vượt tỷ trọng tối đa mỗi mã {fmt_pct(w_max, 2)}; bạn chỉ được siết chặt hơn, "
                          "muốn nới thì tăng w_max ở phần giới hạn.")
        if lo is not None and lo > 0 and t in members and t not in tradable:
            bad("bounds", f"{t}: hôm nay chưa giao dịch được (thiếu giá, bị gắn cờ hoặc thiếu lịch sử giá để ước lượng rủi ro) nên không thể đặt tối thiểu lớn hơn 0.")
    if err.get("bounds"):
        return
    tick = sorted(tradable)
    lo, hi = bound_arrays(bounds, tick, w_max)
    ctx = SimpleNamespace(tickers=tick, sectors={t: sectors.get(t, t) for t in tick}, w_max=w_max, g_max=g_max, bad_quality=set(),
                          non_members=set(), w_lo=lo, w_hi=hi)
    try:
        validate_bounds(ctx)
    except ValueError as e:
        bad("bounds", f"Các cận đặt ra không khả thi: {fmt_msg(e)}. Nới bớt cận hoặc tăng w_max, g_max.")


def check_setup(capital, profile, lam, w_max, g_max, holdings, info, view_model="B4", settings=None, levers=None,
                bounds=None, user_views=None):
    """Kiểm tra thiết lập. `holdings`: DataFrame (ticker, shares); `info` = market_info(conn); `levers`: {tên: số | None} (xem `LEVERS`);
    `bounds`: DataFrame (ticker, lo, hi) %; `user_views`: DataFrame (ticker, q, c) % (cả hai tuỳ chọn, xem `parse_bounds`/`parse_user_views`).
    Trả (Setup | None, {trường: [lỗi]}); có lỗi thì Setup là None (không cho chạy)."""
    s = settings or load_settings()
    _, members, last_px, sectors, *rest = info
    tradable = rest[0] if rest else members
    err = {}

    def bad(field, msg):
        err.setdefault(field, []).append(msg)

    _check_params(capital, profile, lam, w_max, g_max, view_model, s, bad)
    levers = levers or {}
    _check_levers(levers, bad)
    held, herr = parse_holdings(holdings)
    _check_holdings(held, herr, members, last_px, bad)
    if not err.get("w_max") and not err.get("g_max"):
        _check_alloc(tradable, sectors, w_max, g_max, info, bad)
    if "holdings" not in err and "capital" not in err:
        _check_value(held, last_px, capital, bad)
    pb, pb_err = parse_bounds(bounds) if bounds is not None else ([], [])
    pv, pv_err = parse_user_views(user_views) if user_views is not None else ([], [])
    for m in pb_err:
        bad("bounds", m)
    for m in pv_err:
        bad("user_views", m)
    if not err.get("w_max") and not err.get("g_max") and (pb or pv):
        _check_prefs(pb, pv, members, tradable, sectors, w_max, g_max, err, bad)
    if err:
        return None, err
    return Setup(float(capital), profile, float(lam), float(w_max), float(g_max), tuple(sorted(held.items())), view_model,
                 **{k: None if v is None else float(v) for k, v in levers.items()},
                 user_views=tuple(sorted(pv)), bounds=tuple(sorted(pb))), {}


def load_live_views(conn):
    """(run_id, {model: ViewSet}) của bộ view `live_*` mới nhất trong model.views; (None, {}) nếu chưa có."""
    c = conn.cursor()
    row = c.execute("SELECT run_id FROM model.views WHERE run_id LIKE 'live\\_%' ESCAPE '\\' ORDER BY run_id DESC LIMIT 1").fetchone()
    if not row:
        return None, {}
    df = c.execute("SELECT * FROM model.views WHERE run_id = ? ORDER BY rebalance_date, model, ticker", [row[0]]).df()
    out = {}
    for m, g in df[df["rebalance_date"] == df["rebalance_date"].max()].groupby("model"):
        g = g.reset_index(drop=True)
        out[m] = ViewSet(m, pd.Timestamp(g["rebalance_date"].iloc[0]).date(), g["ticker"].tolist(), g["q"].to_numpy(float),
                         g["omega"].fillna(np.inf).to_numpy(float), g["skill"].to_numpy(float), g["kept"].to_numpy(bool),
                         relative=bool(view_options()[0] == "excess" and "q_raw" in g and g["q_raw"].notna().any()))
    return row[0], out


@dataclass
class Bundle:
    """Gói kết quả của một phiên DSS dùng cho các trang."""
    ctx: Context
    inp: S.Inputs
    view: ViewSet | None
    view_note: str
    mu: np.ndarray
    sigma: np.ndarray
    cfg: dict
    beta: np.ndarray
    tau: float
    prefs: bool = False


def make_settings(setup, settings=None):
    """Bản sao settings với w_max, λ, g_max của hồ sơ được chọn theo thiết lập (cùng τ, phí, giới hạn CVaR/drawdown nếu người dùng đặt);
    θ của phương án gắn hồ sơ tính lại; Jev OFF."""
    s = copy.deepcopy(settings or load_settings())
    s["portfolio"]["w_max"] = setup.w_max
    s["profiles"][setup.profile].update({"lambda": setup.risk_lambda, "g_max": setup.g_max})
    p, prof = s["portfolio"], s["profiles"][setup.profile]
    for k, (sec, name) in {"tau": (p, "tau_bl"), "fee_rate": (p, "fee_rate"), "cvar_limit": (prof, "cvar95_limit"),
                           "dd_limit": (prof, "drawdown_limit")}.items():
        if getattr(setup, k) is not None:
            sec[name] = float(getattr(setup, k))
    for c in s["candidates"].values():
        if "profile" in c:
            c["theta"] = 1.0 / s["profiles"][c["profile"]]["lambda"]
    s["jev"]["mode"] = "OFF"
    return s


def setup_cfg(setup, settings, rules):
    """cfg của engine từ settings đã ghi đè; ngưỡng cảnh báo turnover (R10) theo thiết lập nếu đặt (không sửa `rules`)."""
    cfg = make_cfg(settings, rules)
    if setup.turnover_warn is not None:
        cfg["params"]["R10"] = {**cfg["params"]["R10"], "turnover_warn": float(setup.turnover_warn)}
    return cfg


def _betas(returns, index_close, tickers):
    r_m = np.log(pd.Series(index_close).astype(float)).diff()
    R = returns.reindex(columns=tickers).tail(BETA_WINDOW)
    m = r_m.reindex(R.index)
    var = m.var()
    b = R.apply(lambda col: col.cov(m) / var) if var > 0 else pd.Series(np.nan, index=R.columns)
    return b.fillna(1.0).to_numpy(float)


def build_bundle(conn, setup, views=None, today=None):
    """Ctx + đầu vào BL tại ngày mới nhất, cùng quy trình với backtest (không khớp lệnh)."""
    settings = make_settings(setup)
    cfg = setup_cfg(setup, settings, load_rules())
    as_of = latest_date(conn)
    panel = repository.load_panel(as_of, conn=conn)
    panel.index = pd.to_datetime(panel.index)
    returns = repository.load_returns(as_of, conn=conn)
    idx = repository.load_index(as_of, conn=conn)
    if "VN30" not in idx.columns:
        raise ValueError("thiếu VN30-Index trong dữ liệu")
    for d in (returns, idx):
        d.index = pd.to_datetime(d.index)
    members = set(repository.load_members(as_of, conn=conn)) or set(panel.columns)
    fl = repository.load_quality_flags(as_of, conn=conn)
    bad = set(fl.loc[pd.to_datetime(fl["date"]) == pd.Timestamp(as_of), "ticker"])
    held = setup.held
    last, pxf = panel.iloc[-1], panel.ffill().iloc[-1]
    universe = [c for c in panel.columns if not np.isnan(last[c]) or held.get(c, 0) > 0]
    allowed = {c for c in universe if c in members and c not in bad}
    inp = S.build_inputs(returns, idx["VN30"], repository.load_market_cap(as_of, conn=conn), universe, allowed, settings,
                         pd.Timestamp(settings["backtest"]["train_start"]))
    if not inp.ok.any():
        raise ValueError(f"không đủ lịch sử giá để ước lượng Σ (cần ≥ {settings['portfolio']['lookback_l']} phiên lợi suất) — hãy tải thêm dữ liệu ở trang Dữ liệu & mô hình")
    view = (views or {}).get(setup.view_model)
    if setup.view_model == "none":
        note = "Không dùng nhận định: μ = π (cân bằng thị trường)."
    elif view is None:
        note = ("Chưa có bộ nhận định live_* cho " + setup.view_model + ": dùng π (không view). "
                "Chạy `PYTHONPATH=. python scripts/prepare_demo.py` để tạo.")
    else:
        note = f"Nhận định {view.model} ngày {fmt_date(view.as_of)}."
        if view.as_of != pd.Timestamp(as_of).date():
            note += f" Cũ hơn dữ liệu ({fmt_date(as_of)}); chạy lại scripts/prepare_demo.py."
    sectors = repository.load_sectors(conn).to_dict()
    ratio = 1.0
    if view is not None:
        ratio = float(np.isfinite(S.align_view(view, universe, inp.ok)[1]).sum() / max(inp.ok.sum(), 1))
    n = len(universe)
    shares = np.array([held.get(c, 0) for c in universe], dtype=float)
    prices = pxf[universe].to_numpy(float)
    cash = setup.capital - float((shares * prices).sum())
    ctx = Context(pd.Timestamp(as_of).date(), universe, {c: sectors.get(c, c) for c in universe}, setup.profile,
                  setup.risk_lambda, setup.w_max, setup.g_max, setup.capital, prices, shares, cash, np.zeros(n), bad & set(universe),
                  {c for c, o in zip(universe, inp.ok, strict=True) if not o and c not in bad}, stale_sessions(as_of, today), ratio, 0.0)
    tau = S.tau_of(inp, settings)
    mu, sig = _posterior(inp, view, tau, universe, ctx.as_of, setup.user_views)
    ctx = with_bounds(ctx, setup)
    return Bundle(ctx, inp, view, note, mu, sig, cfg, _betas(returns, idx["VN30"], universe), tau, bool(setup.user_views or setup.bounds))


def _posterior(inp, view, tau, tickers, as_of, user_views):
    """μ_BL, Σ_BL; có nhận định người dùng thì ghép vào, không thì đúng `bl_posterior`."""
    if not user_views:
        return S.bl_posterior(inp, view, tau)
    return S.posterior_with_user_views(inp, view, tau, tickers, as_of, list(user_views))


_CONFIG_CACHE = {}


def _config_cached():
    """(settings, rules) gốc từ YAML, đọc lại khi file đổi (mtime); bản trả về dùng chung, không được sửa tại chỗ."""
    from app.config import CONFIG
    key = tuple(os.stat(CONFIG / f).st_mtime_ns for f in ("settings.yaml", "rules.yaml"))
    if _CONFIG_CACHE.get("key") != key:
        _CONFIG_CACHE.update(key=key, value=(load_settings(), load_rules()))
    return _CONFIG_CACHE["value"]


def rebind(b, base, setup):
    """Bundle cho `setup` dựng từ bundle `b` (của thiết lập `base`) mà KHÔNG đọc lại DB: dùng cho what-if thời gian thực.

    μ_BL, Σ, π, lịch sử, β không phụ thuộc hồ sơ, λ, trần mã, trần ngành, vốn (π dùng λ thị trường — `S.build_inputs`), nên chỉ dựng
    lại ctx (hồ sơ, λ, w_max, g_max, NAV, tiền mặt, cận người dùng) và cfg (θ phương án theo hồ sơ). Đổi danh mục đang giữ hoặc nguồn
    nhận định làm đổi tập mã/view → ValueError (phải dùng build_bundle). Đổi cận (chỉ ctx) hoặc nhận định người dùng (BL dạng đóng từ
    b.inp/b.view trong bộ nhớ) vẫn không đọc DB. Kết quả trùng build_bundle(conn, setup, ...) — xem tests/test_realtime_whatif.py."""
    if (setup.holdings, setup.view_model) != (base.holdings, base.view_model):
        raise ValueError("rebind chỉ cho đổi hồ sơ, λ, trần mã, trần ngành, vốn, cận tỷ trọng, nhận định người dùng; "
                         "đổi danh mục hoặc nguồn nhận định cần build_bundle")
    settings, rules = _config_cached()
    c = b.ctx
    ctx = with_bounds(replace(c, profile=setup.profile, risk_lambda=setup.risk_lambda, w_max=setup.w_max, g_max=setup.g_max,
                              nav=setup.capital, cash=setup.capital - float((c.shares * c.prices).sum())), setup)
    new_settings = make_settings(setup, settings)
    tau, mu, sigma = new_settings["portfolio"]["tau_bl"], b.mu, b.sigma
    if tau == "auto":
        tau = b.tau
    if tau != b.tau or setup.user_views != base.user_views:
        mu, sigma = _posterior(b.inp, b.view, tau, ctx.tickers, ctx.as_of, setup.user_views)
    return replace(b, ctx=ctx, cfg=setup_cfg(setup, new_settings, rules), mu=mu, sigma=sigma, tau=tau,
                   prefs=bool(setup.user_views or setup.bounds))


def evaluate(b, mu=None, sigma=None):
    """(phương án, Decision, lệnh) của hệ luật (Jev OFF) trên (mu, sigma); không ghi DB."""
    mu = b.mu if mu is None else mu
    sigma = b.sigma if sigma is None else sigma
    cands = generate_candidates(b.ctx, mu, sigma, b.inp.pi, b.inp.hist, settings=b.cfg["settings"])
    d = run_gate(b.ctx, cands, None, b.cfg)
    orders = make_orders(d.weights, b.ctx, b.cfg)[0] if d.source != "BLOCKED" and d.weights is not None else []
    return cands, d, orders


def parse_user_weights(df):
    """DataFrame (ticker, w) theo % vốn → (dict mã → tỷ trọng phân số, danh sách lỗi). Dòng trống bị bỏ qua; mã lạ, trùng, âm đều báo lỗi."""
    out, errs = {}, []
    for k, (t, w) in enumerate(zip(df["ticker"], df["w"], strict=True), 1):
        if _blank(t) and _blank(w):
            continue
        if _blank(t):
            errs.append(f"Dòng {k}: thiếu mã cổ phiếu.")
            continue
        t = str(t).strip().upper()
        if _blank(w) or not is_num(w):
            errs.append(f"{t}: tỷ trọng phải là một số (%).")
        elif w < 0:
            errs.append(f"{t}: tỷ trọng âm ({fmt_num(w, 2)}%); hệ thống chỉ hỗ trợ mua, nhập số không âm.")
        elif t in out:
            errs.append(f"{t}: xuất hiện nhiều lần; gộp thành một dòng.")
        else:
            out[t] = float(w) / 100.0
    return out, errs


def evaluate_user(b, weights, system=None):
    """Đánh giá phương án người dùng `weights` {mã: tỷ trọng} trên gói `b`; `system`: Candidate hệ thống chọn để so U ròng."""
    from app.dss.user_portfolio import evaluate_user_portfolio
    return evaluate_user_portfolio(b.ctx, b.mu, b.sigma, b.inp.pi, b.inp.hist, b.cfg["settings"], b.cfg, weights, system)


def net_utility(b, cand):
    """U ròng của một phương án theo công thức của hệ luật (λ của hồ sơ, chi phí khấu hao k)."""
    from app.dss.decision.rule_decision import _utility
    return _utility(cand, b.ctx.risk_lambda, b.cfg["settings"]["portfolio"].get("cost_amortization_k", 1))


def run_recommendation(conn, b):
    """decide_session (Jev OFF) và ghi DB dưới run_id mới `rec_<ngày>_<mã>`; trả SessionResult."""
    run_id = f"rec_{b.ctx.as_of}_{uuid.uuid4().hex[:6]}"
    return decide_session(b.ctx, b.mu, b.sigma, b.inp.pi, None, b.inp.hist, run_id=run_id, mode="live", cfg=b.cfg, conn=conn)


def candidate_table(cands, events):
    """Bảng chỉ số các phương án (chuỗi định dạng vi-VN) kèm kết quả luật cứng."""
    hard = {}
    for e in events:
        if e.severity == "hard" and e.candidate:
            hard.setdefault(e.candidate, []).append(e.rule_id)
    rows = []
    for c in cands:
        m = c.metrics
        rows.append({"Phương án": c.name,
                     "Luật cứng": "Đạt" if c.passed_hard_rules else "Vi phạm " + ", ".join(sorted(set(hard.get(c.name, ["?"])))),
                     "Lợi suất kỳ vọng": fmt_pct(m["exp_ret_h"]), "Độ lệch chuẩn": fmt_pct(m["vol_h"]),
                     "CVaR tham số": fmt_pct(m["cvar95_param"]), "Turnover": fmt_pct(m["turnover"]),
                     "Chi phí ước tính": fmt_pct(m["est_cost"], 3), "Số mã": str(m["n_names"]), "HHI": fmt_num(m["hhi"], 3)})
    return pd.DataFrame(rows).set_index("Phương án")


def weight_table(tickers, named_weights, min_w=0.005):
    """Tỷ trọng theo mã (dòng) × phương án (cột), chỉ giữ mã có tỷ trọng >= min_w ở ít nhất một cột; số thực (chưa định dạng)."""
    df = pd.DataFrame({k: np.asarray(w, dtype=float) for k, w in named_weights.items()}, index=tickers)
    return df[(df.abs() >= min_w).any(axis=1)].sort_values(df.columns[-1] if len(df.columns) else None, ascending=False)


def frontier(b, mu=None, sigma=None, dense=15):
    """Biên hiệu quả CLA trên tập mã được phép: ({'curve','corners'}: DataFrame (vol, ret[, theta])). Có thể ném ValueError."""
    mu = b.mu if mu is None else mu
    sigma = b.sigma if sigma is None else sigma
    ok = np.flatnonzero(b.inp.ok)
    m, S_ = mu[ok], sigma[np.ix_(ok, ok)]
    thetas, W = cla(m, S_, b.ctx.w_max)

    def pt(w):
        return float(math.sqrt(max(w @ S_ @ w, 0.0))), float(w @ m)

    corners = pd.DataFrame([(*pt(w), t) for w, t in zip(W, thetas, strict=True)], columns=["vol", "ret", "theta"])
    grid = np.concatenate([np.linspace(thetas[k + 1], thetas[k], dense) for k in range(1, len(thetas) - 1)] or [[0.0]])
    curve = pd.DataFrame([pt(weights_at(thetas, W, t)) for t in np.unique(grid)], columns=["vol", "ret"])
    return {"curve": curve.sort_values("vol"), "corners": corners.drop_duplicates(["vol", "ret"])}


def shock_mu(b, kind, shock, sector=None):
    """μ_BL sau sốc `shock` (phân số, ví dụ −0,10); kind: 'index' (beta · ln(1+sốc)) hoặc 'sector' (ln(1+sốc) cho mã trong ngành)."""
    if not is_num(shock) or shock <= -1:
        raise ValueError("sốc phải là số > −100%")
    mu, lg = b.mu.copy(), math.log1p(shock)
    if kind == "index":
        return mu + b.beta * lg
    if kind == "sector":
        sel = np.array([b.ctx.sectors[t] == sector for t in b.ctx.tickers])
        if not sel.any():
            raise ValueError(f"không có mã nào thuộc ngành {sector!r}")
        mu[sel] += lg
        return mu
    raise ValueError(f"kind không biết: {kind}")


def manual_posterior(b, overrides):
    """(μ_BL, Σ_BL) khi ghi đè nhận định của các mã trong `overrides` {mã: q (lợi suất log kỳ H)}; Ω_i = τ·Σ_ii."""
    return S.posterior_with_user_views(b.inp, b.view, b.tau, b.ctx.tickers, b.ctx.as_of, [(t, q, 0.5) for t, q in overrides.items()])


def scenario_table(b, scenarios):
    """`scenarios`: {tên: (mu, sigma)} → (bảng so sánh định dạng, DataFrame tỷ trọng quyết định mã × kịch bản).
    Cột đầu tiên là kịch bản gốc; 'Chênh' tính theo tỷ trọng so với gốc."""
    w_hold = b.ctx.shares * b.ctx.prices / b.ctx.nav
    rows, weights = [], {}
    for name, (mu, sig) in scenarios.items():
        _, d, orders = evaluate(b, mu, sig)
        w = None if d.weights is None else np.asarray(d.weights, dtype=float)
        weights[name] = np.full(len(w_hold), np.nan) if w is None else w
        rows.append({"Kịch bản": name, "Trạng thái Judge": d.status, "Hành động": ACTION_VI.get(d.action, d.action or "–"),
                     "Phương án": d.portfolio or "–", "Số lệnh": str(len(orders)),
                     "Turnover so với hiện tại": "–" if w is None else fmt_pct(0.5 * float(np.abs(w - w_hold).sum())),
                     "Lợi suất kỳ vọng": "–" if w is None else fmt_pct(float(w @ mu)),
                     "Số cảnh báo mềm": str(sum(e.severity == "soft" for e in d.events))})
    return pd.DataFrame(rows).set_index("Kịch bản"), pd.DataFrame(weights, index=b.ctx.tickers)


def portfolio_stats(w, mu, sigma):
    """Kỳ vọng, độ biến động của danh mục trọng số `w`."""
    w = np.asarray(w, dtype=float)
    return float(w @ mu), float(math.sqrt(max(w @ sigma @ w, 0.0)))


def facts_of(b, res):
    """Số liệu của một SessionResult dùng cho diễn giải; mọi số trong lời diễn giải lấy từ đây."""
    d, p = res.decision, b.cfg["settings"]["portfolio"]
    f = {"as_of": b.ctx.as_of, "profile": b.ctx.profile, "status": d.status, "source": d.source, "action": d.action,
         "portfolio": d.portfolio, "horizon": p["rebalance_every_h"], "lot": p["lot_size"], "n_orders": len(res.orders),
         "hard_ids": sorted({e.rule_id for e in res.events if e.severity == "hard" and e.candidate in (None, "FINAL")}),
         "warn_ids": sorted({e.rule_id for e in res.warnings}), "n_warn": len(res.warnings)}
    buy = sum(o.est_value for o in res.orders if o.side == "BUY")
    sell = sum(o.est_value for o in res.orders if o.side == "SELL")
    f.update(buy=buy, sell=sell, cost=p["fee_rate"] * (buy + sell) + p["sell_tax"] * sell)
    if d.weights is not None:
        w = np.asarray(d.weights if res.orders else b.ctx.shares * b.ctx.prices / b.ctx.nav, dtype=float)
        f["n_names"] = int((w > 1e-6).sum())
        if f["n_names"]:
            f["exp_ret"], f["vol"] = portfolio_stats(w, b.mu, b.sigma)
            f["top"] = [(b.ctx.tickers[i], float(w[i])) for i in np.argsort(-w)[:3] if w[i] > 1e-6]
        else:
            f["all_cash"] = True
    return f


PORTFOLIO_VI = {"HOLD": "giữ danh mục hiện tại", "MIN_VAR": "rủi ro thấp nhất", "CONSERVATIVE": "thận trọng", "BALANCED": "cân bằng",
                "MAX_RET": "lợi suất cao", "GROWTH": "tăng trưởng", "MAX_SHARPE": "Sharpe cao nhất"}


def explain_plain(f):
    """Lời diễn giải cho chế độ Cơ bản: cùng số liệu `facts_of`, không thuật ngữ nội bộ (Judge, mã phương án, mã luật)."""
    action = ACTION_VI.get(f["action"], f["action"])
    s = [f"Với hồ sơ {f['profile']} và dữ liệu đến ngày {fmt_date(f['as_of'])}, hệ thống khuyên {action}"
         + (f" (phương án {PORTFOLIO_VI.get(f['portfolio'], f['portfolio'])})" if f.get("portfolio") else "") + "."]
    if "exp_ret" in f:
        top = ", ".join(f"{t} {fmt_pct(w)}" for t, w in f["top"])
        s.append(f"Danh mục gồm {f['n_names']} mã, lớn nhất là {top}. Trong {f['horizon']} phiên tới, lợi suất kỳ vọng khoảng "
                 f"{fmt_pct(f['exp_ret'])}, mức dao động thường gặp khoảng {fmt_pct(f['vol'])}.")
    elif f.get("all_cash"):
        s.append(f"Chưa đặt được lệnh nào (vốn có thể chưa đủ mua một lô {f['lot']} cổ phiếu) nên danh mục vẫn là tiền mặt.")
    elif f["hard_ids"]:
        s.append("Hệ thống tạm không đề xuất giao dịch vì một điều kiện an toàn chưa đạt; xem chi tiết ở chế độ Chuyên gia.")
    if f["n_orders"]:
        s.append(f"Cần đặt {f['n_orders']} lệnh: mua {fmt_num(f['buy'])} đồng, bán {fmt_num(f['sell'])} đồng, phí và thuế ước tính "
                 f"{fmt_num(f['cost'])} đồng.")
    return " ".join(s)


def explain(f):
    """Lời diễn giải sinh từ mẫu và `facts_of`; không có số nào ngoài `f`."""
    s = [f"Tại ngày dữ liệu {fmt_date(f['as_of'])}, hồ sơ {f['profile']}: hệ luật (Jev tắt, không gọi Jev) kết luận "
         f"{ACTION_VI.get(f['action'], f['action'])}"
         + (f", chọn phương án {f['portfolio']}" if f.get("portfolio") else "") + f"; trạng thái Judge là {f['status']}."]
    if "exp_ret" in f:
        top = ", ".join(f"{t} {fmt_pct(w)}" for t, w in f["top"])
        s.append(f"Danh mục sau quyết định có lợi suất kỳ vọng {fmt_pct(f['exp_ret'])} và độ lệch chuẩn {fmt_pct(f['vol'])} "
                 f"trong {f['horizon']} phiên, gồm {f['n_names']} mã; mã lớn nhất: {top}.")
    elif f.get("all_cash"):
        s.append(f"Không đặt được lệnh nào (vốn có thể chưa đủ mua một lô {f['lot']} cổ phiếu): danh mục sau quyết định vẫn là tiền mặt.")
    elif f["hard_ids"]:
        s.append("Quyết định bị chặn bởi luật cứng " + ", ".join(f["hard_ids"]) + "; không có lệnh nào.")
    if f["n_orders"]:
        s.append(f"Cần {f['n_orders']} lệnh lô {f['lot']}: mua {fmt_num(f['buy'])} đồng, bán {fmt_num(f['sell'])} đồng, "
                 f"chi phí ước tính {fmt_num(f['cost'])} đồng.")
    else:
        s.append("Không có lệnh nào cần đặt.")
    s.append(f"Có {f['n_warn']} cảnh báo mềm ({', '.join(f['warn_ids'])})." if f["n_warn"] else "Không có cảnh báo mềm.")
    return " ".join(s)


def prefs_lines(setup):
    """Các dòng mô tả sở thích người dùng đang áp dụng (cận tỷ trọng, nhận định); rỗng nếu không có."""
    out = []
    for t, lo, hi in setup.bounds:
        if hi == 0:
            out.append(f"{t}: loại khỏi danh mục (tối đa 0%).")
        else:
            parts = ([f"tối thiểu {fmt_pct(lo, 1)}"] if lo else []) + ([f"tối đa {fmt_pct(hi, 1)}"] if hi is not None else [])
            if parts:
                out.append(f"{t}: {', '.join(parts)}.")
    out += [f"{t}: bạn kỳ vọng lợi suất {fmt_pct(q, 1)} trong kỳ, mức tin {fmt_pct(c, 0)}." for t, q, c in setup.user_views]
    return out


def save_approval(conn, run_id, decision, note="", user_id="demo"):
    """Ghi dss.approvals; decision ∈ {'APPROVE', 'SKIP', 'USER'}; ghi lại cùng (run_id, user_id) thì ghi đè bản ghi trước.
    'USER': người dùng chọn phương án của mình; `note` chứa tỷ trọng (JSON). Hệ luật/Jev không bao giờ tự ghi 'USER'."""
    if decision not in ("APPROVE", "SKIP", "USER"):
        raise ValueError("decision phải là APPROVE, SKIP hoặc USER")
    with engine.write(conn):
        conn.execute("INSERT INTO dss.approvals (run_id, user_id, decision, note) VALUES (?, ?, ?, ?) "
                     "ON CONFLICT (run_id, user_id) DO UPDATE SET decision = excluded.decision, note = excluded.note, "
                     "approved_at = now()", [run_id, user_id, decision, note])


def approval_of(conn, run_id, user_id="demo"):
    """Trạng thái duyệt của `run_id` bởi `user_id`."""
    r = conn.cursor().execute("SELECT decision, approved_at FROM dss.approvals WHERE run_id = ? AND user_id = ?",
                              [run_id, user_id]).fetchone()
    return None if r is None else {"decision": r[0], "approved_at": r[1]}


STRATEGY_VI = {"B0": "Chia đều (1/N)", "B1": "Phương sai nhỏ nhất", "B2": "Markowitz (lịch sử)", "B3": "BL + LSTM",
               "B4": "BL + Hypernetwork-LSTM", "B5": "Theo vốn hoá", "B6": "BL + chuyên gia giả lập", "R": "Hệ luật (LSTM)", "R_B4": "Hệ luật (Hypernetwork)",
               "J": "Jev (LSTM)", "J_B4": "Jev (Hypernetwork)", "MV_ALWAYS": "Luôn MIN_VAR (LSTM)",
               "MV_ALWAYS_B4": "Luôn MIN_VAR (Hypernetwork)"}
METRIC_VI = {"ann_return": "Lợi suất năm", "ann_vol": "Biến động năm", "sharpe": "Sharpe", "mdd": "Sụt giảm tối đa",
             "final_nav": "NAV cuối (đồng)", "n_days": "Số phiên", "turnover_per_rebalance": "Vòng quay mỗi kỳ",
             "turnover_annual": "Vòng quay năm", "turnover_initial": "Vòng quay lần đầu", "sortino": "Sortino", "calmar": "Calmar",
             "cvar95": "CVaR 95%", "cost_total_vnd": "Tổng phí (đồng)", "cost_pct_initial": "Phí / vốn đầu",
             "tracking_error": "Sai lệch bám chỉ số", "information_ratio": "Information ratio", "rmse": "RMSE", "mae": "MAE",
             "hit_rate": "Tỷ lệ đúng hướng", "skill_mean": "Kỹ năng TB (S)", "ic_spearman": "IC Spearman", "coverage90": "Phủ khoảng 90%",
             "n_obs": "Số quan sát", "kept_rate": "Tỷ lệ view được giữ", "latency_p50_ms": "Độ trễ p50 (ms)",
             "latency_p95_ms": "Độ trễ p95 (ms)", "n_decisions": "Số quyết định", "hard_violations": "Vi phạm luật cứng",
             "rate_BLOCKED": "Tỷ lệ bị chặn", "rate_RULES": "Tỷ lệ theo hệ luật", "rate_JEV": "Tỷ lệ theo Jev",
             "regret": "Regret", "brier": "Brier", "ece": "ECE"}
BASIC_METRICS = ("ann_return", "ann_vol", "sharpe", "mdd", "final_nav", "cost_total_vnd")


def strategy_label(s):
    """Tên dễ hiểu của chiến lược kèm mã: 'Theo vốn hoá (B5)'."""
    return f"{STRATEGY_VI[s]} ({s})" if s in STRATEGY_VI else str(s)


def basic_metric_table(rows):
    """Bảng gọn cho chế độ Cơ bản: chiến lược (tên dễ hiểu) × 6 chỉ số chính, đã định dạng vi-VN."""
    out = []
    for r in rows:
        m = {**(r["metrics"].get("performance") or {}), **(r["metrics"].get("extended") or {})}
        out.append({"Chiến lược": strategy_label(r["strategy"]),
                    **{METRIC_VI[k]: _fmt_metric(k, m.get(k)) for k in BASIC_METRICS}})
    return pd.DataFrame(out).set_index("Chiến lược")


def readable_tables(tables):
    """Đổi tên cột chỉ số sang tiếng Việt (giữ mã trong ngoặc cho cột không có tên), bỏ cột/bảng toàn '–'."""
    out = {}
    for title, df in tables.items():
        keep = [c for c in df.columns if not df[c].astype(str).eq("–").all()]
        if not keep:
            continue
        out[title] = df[keep].rename(columns={c: METRIC_VI.get(c, c) for c in keep}).rename_axis("Chiến lược")
    return out


def index_series(conn, start, end, code="VN30"):
    """Chuỗi chỉ số `code` (VN30) trong [start, end]; rỗng nếu chưa có."""
    ix = repository.load_index(pd.Timestamp(end).date(), conn=conn)
    if ix.empty or code not in ix.columns:
        return pd.Series(dtype=float)
    s = ix[code].dropna()
    s.index = pd.to_datetime(s.index)
    return s[s.index >= pd.Timestamp(start)]

def backtest_runs(conn):
    """Các run backtest có chỉ số: DataFrame (run_id, created_at, strategies), mới nhất trước."""
    return conn.cursor().execute(
        "SELECT m.run_id, r.created_at, string_agg(m.strategy, ', ' ORDER BY m.strategy) AS strategies "
        "FROM dss.backtest_metrics m JOIN dss.runs r USING (run_id) WHERE r.mode = 'backtest' "
        "GROUP BY m.run_id, r.created_at ORDER BY r.created_at DESC").df()


def run_rows(conn, run_id):
    """Các dòng quyết định của `run_id`."""
    df = conn.cursor().execute(
        "SELECT m.run_id, m.strategy, m.metrics, r.created_at, r.git_commit, r.config FROM dss.backtest_metrics m "
        "JOIN dss.runs r USING (run_id) WHERE m.run_id = ?", [run_id]).df()
    order = {s: i for i, s in enumerate(report.BASELINE)}
    rows = [{**r, "metrics": json.loads(r["metrics"]), "config": json.loads(r["config"]) if r["config"] else {}}
            for r in df.to_dict("records")]
    return sorted(rows, key=lambda r: (order.get(r["strategy"], 99), r["strategy"]))


def run_nav(conn, run_id):
    """NAV ngày × chiến lược của một run, quy về 100 tại ngày đầu; rỗng nếu không có."""
    df = conn.cursor().execute("SELECT date, strategy, nav FROM dss.backtest_results WHERE run_id = ? ORDER BY date", [run_id]).df()
    if df.empty:
        return pd.DataFrame()
    nav = df.pivot(index="date", columns="strategy", values="nav").sort_index()
    return nav / nav.iloc[0] * 100


def _fmt_metric(name, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, str):
        return v
    if name in report.PCT:
        return fmt_pct(v)
    if name in ("final_nav", "cost_total_vnd"):
        return fmt_num(v, 0)
    return fmt_num(v, 3) if isinstance(v, float) else str(v)


def metric_tables(rows):
    """{tiêu đề nhóm: DataFrame chuỗi (chiến lược × chỉ số)} từ các dòng của `run_rows`."""
    out = {}
    for g, df in report.sheets(rows).items():
        if g == "runs":
            continue
        df = df.drop(columns="run_id")
        out[report.SHEETS[g]] = df.apply(lambda col: col.map(lambda v, n=col.name: _fmt_metric(n, v)))
    return out


def ingestion_summary(conn, n=20):
    """Tóm tắt `n` lần nạp dữ liệu gần nhất."""
    return conn.cursor().execute(
        "SELECT run_id, mode, rows, status, error, started_at, finished_at FROM market.ingestion_log WHERE ticker = '*' "
        "ORDER BY started_at DESC LIMIT ?", [n]).df()


def skill_table(conn):
    """S_i từng mã từ model.views mới nhất (ưu tiên bộ live_*; không có thì run/ngày mới nhất); (nhãn nguồn, DataFrame)."""
    c = conn.cursor()
    run_id, _ = load_live_views(conn)
    if run_id is None:
        row = c.execute("SELECT run_id FROM model.views ORDER BY rebalance_date DESC, run_id DESC LIMIT 1").fetchone()
        if row is None:
            return None, pd.DataFrame()
        run_id = row[0]
    df = c.execute("SELECT model, ticker, q, omega, skill, kept, rebalance_date FROM model.views WHERE run_id = ? "
                   "AND rebalance_date = (SELECT max(rebalance_date) FROM model.views WHERE run_id = ?) "
                   "ORDER BY model, ticker", [run_id, run_id]).df()
    return run_id, df


def jev_calls(conn, n=200):
    """`n` lần gọi Jev gần nhất."""
    return conn.cursor().execute(
        "SELECT date, run_id, model_version, questions_version, status, latency_ms, input_tokens, output_tokens, usd, cache_hit "
        "FROM dss.jev_calls ORDER BY date DESC LIMIT ?", [n]).df()
