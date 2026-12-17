"""Tỷ trọng đích → lệnh lô 100 (R07–R09). Bán trước mua; mua không vượt tiền mặt + tiền bán (đã trừ phí/thuế).

Giả định: `ctx.shares` là tổng cổ phiếu đang giữ, gồm cả phần chưa về `ctx.unsettled` → bán tối đa
`shares − unsettled` (làm tròn xuống lô). Tiền bán được dùng ngay cho lệnh mua cùng phiên ("bán trước mua").
"""
from dataclasses import dataclass

import numpy as np

from app.dss.rules.engine import RuleEvent, check_weights, current_weights, get_cfg


@dataclass(frozen=True)
class Order:
    """Một lệnh mua/bán đề xuất."""
    ticker: str
    side: str
    shares: int
    est_value: float


def make_orders(target_w, ctx, cfg=None):
    """Trả (danh sách lệnh — bán trước mua, sự kiện R07/R08/R09).

    Dải không giao dịch `portfolio.no_trade_band` (0 = tắt): chỉ đặt lệnh cho mã có |w_đích − w_hiện| > band, trừ mã
    phải bán (ngoài VN30/cờ chất lượng xấu đang giữ); ½Σ|Δw| ≤ band → không giao dịch. Danh mục sau lệnh vi phạm luật cứng
    (trần mã/ngành…) hoặc tiền mặt âm → giao dịch đầy đủ, bỏ dải (sự kiện BAND).
    """
    p = get_cfg(cfg)["settings"]["portfolio"]
    band = p.get("no_trade_band", 0.0)
    w = np.asarray(target_w, dtype=float)
    if band <= 0 or ctx.nav <= 0 or not np.all(np.isfinite(w)):
        return _make_orders(target_w, ctx, cfg)
    dw = w - current_weights(ctx)
    forced = np.array([t in ctx.non_members or t in ctx.bad_quality for t in ctx.tickers]) & (ctx.shares > 0)
    skip = (np.abs(dw) <= band) & ~forced
    if 0.5 * np.abs(dw).sum() <= band and not forced.any():
        skip[:] = True
    orders, ev = _make_orders(target_w, ctx, cfg, skip)
    pos = {t: i for i, t in enumerate(ctx.tickers)}
    sh = ctx.shares.astype(float).copy()
    cash = ctx.cash
    for o in orders:
        buy = o.side == "BUY"
        sh[pos[o.ticker]] += o.shares if buy else -o.shares
        cash += -o.est_value * (1 + p["fee_rate"]) if buy else o.est_value * (1 - p["fee_rate"] - p["sell_tax"])
    bad = check_weights(sh * ctx.prices / ctx.nav, ctx, cfg, hold=True)
    if cash < -1e-6 or bad:
        full, ev_full = _make_orders(target_w, ctx, cfg)
        return full, ev_full + [RuleEvent("BAND", "hard", None, f"danh mục sau bỏ lệnh nhỏ vi phạm luật cứng/tiền mặt âm ({len(bad)} sự kiện) → giao dịch đầy đủ")]
    return orders, ev


def max_drift(target_w, ctx):
    """max_i |w_đích_i − w_hiện_i| trên các mã của ctx (ngưỡng tái cân bằng lệch)."""
    return float(np.max(np.abs(np.asarray(target_w, dtype=float) - current_weights(ctx)), initial=0.0))


def _cap_sells(sell, ctx, lot, p, ev):
    """R09: cắt lệnh bán về lượng đã về tài khoản (sửa tại chỗ `sell`)."""
    for i in list(sell):
        cap = int(max(ctx.shares[i] - ctx.unsettled[i], 0) // lot) * lot
        if sell[i] > cap:
            ev("R09", f"{ctx.tickers[i]}: bán {sell[i]} > đã về {cap} (T+{p['settlement_days']})")
            sell[i] = cap


def _make_orders(target_w, ctx, cfg=None, skip=None):
    """Thân `make_orders`; `skip`: mặt nạ mã bị bỏ lệnh (dải không giao dịch)."""
    p = get_cfg(cfg)["settings"]["portfolio"]
    lot, fee, tax = p["lot_size"], p["fee_rate"], p["sell_tax"]
    events = []
    if ctx.nav <= 0:
        return [], events
    if not np.all(np.isfinite(np.asarray(target_w, dtype=float))):
        events.append(RuleEvent("R04", "hard", None, "target_w chứa NaN/inf → không sinh lệnh"))
        return [], events

    def ev(rid, msg):
        events.append(RuleEvent(rid, "hard", None, msg))

    prices, tickers = ctx.prices, ctx.tickers
    lots = np.rint((np.asarray(target_w) * ctx.nav - ctx.shares * prices) / prices / lot).astype(int)
    if skip is not None:
        lots[skip] = 0
    sell = {i: -int(k) * lot for i, k in enumerate(lots) if k < 0}
    buy = {i: int(k) * lot for i, k in enumerate(lots) if k > 0}

    _cap_sells(sell, ctx, lot, p, ev)

    floor = p["min_order_nav"] * ctx.nav

    def drop_small(orders):
        for i in list(orders):
            if orders[i] * prices[i] < floor:
                ev("R07", f"{tickers[i]}: lệnh {orders[i] * prices[i]:,.0f} < {p['min_order_nav']:.1%} NAV")
                del orders[i]

    sell = {i: q for i, q in sell.items() if q > 0}
    drop_small(sell)
    drop_small(buy)
    budget = ctx.cash + sum(q * prices[i] * (1 - fee - tax) for i, q in sell.items())
    cost = sum(q * prices[i] * (1 + fee) for i, q in buy.items())
    if cost > budget:
        s = max(budget, 0.0) / cost
        ev("R08", f"tiền mua {cost:,.0f} > khả dụng {budget:,.0f}; co lệnh mua theo {s:.3f}")
        buy = {i: int(q * s // lot) * lot for i, q in buy.items()}
        buy = {i: q for i, q in buy.items() if q > 0}
        drop_small(buy)
    orders = [Order(tickers[i], "SELL", q, q * prices[i]) for i, q in sorted(sell.items())]
    orders += [Order(tickers[i], "BUY", q, q * prices[i]) for i, q in sorted(buy.items())]
    return orders, events
