"""Hàm thuần cho trang Theo dõi danh mục: lãi/lỗ, tỷ trọng hiện tại, độ lệch so với mục tiêu, cảnh báo. Không đọc DB, không gọi mạng."""
import pandas as pd

DRIFT_THRESHOLD = 0.05
CASH = "Tiền mặt"


def positions(held, price, ref_price, cost=None):
    """Bảng theo mã: số cổ phiếu, giá, giá trị, giá so sánh (giá vốn nếu có, nếu không `ref_price`), lãi/lỗ (đồng và %)."""
    cost = cost or {}
    rows = []
    for t, n in sorted(held.items()):
        base = cost.get(t) if cost.get(t) and cost[t] > 0 else ref_price[t]
        rows.append({"ticker": t, "shares": n, "price": price[t], "value": n * price[t], "base": base,
                     "from_cost": bool(cost.get(t) and cost[t] > 0), "pnl": n * (price[t] - base), "pnl_pct": price[t] / base - 1})
    return pd.DataFrame(rows, columns=["ticker", "shares", "price", "value", "base", "from_cost", "pnl", "pnl_pct"])


def nav_and_cash(capital, held, price, ref_price):
    """(NAV hiện tại, tiền mặt): tiền mặt = vốn trừ giá trị cổ phiếu theo giá so sánh lúc thiết lập; NAV = tiền mặt + cổ phiếu theo giá mới."""
    cash = capital - sum(n * ref_price[t] for t, n in held.items())
    return cash + sum(n * price[t] for t, n in held.items()), cash


def drift_table(cur, target):
    """Bảng (hiện tại, mục tiêu, lệch = hiện tại - mục tiêu) theo mã; mã thiếu một bên coi là 0; tiền mặt là dòng riêng."""
    names = sorted(set(cur.index) | set(target.index), key=lambda t: (t == CASH, t))
    df = pd.DataFrame({"current": cur.reindex(names).fillna(0.0), "target": target.reindex(names).fillna(0.0)})
    df["drift"] = df["current"] - df["target"]
    return df


def alerts(drift, sectors, w_max, g_max, thr=DRIFT_THRESHOLD):
    """Danh sách cảnh báo (mức, nội dung), mức "lech" hoặc "tran": lệch > thr, mã vượt w_max, ngành vượt g_max (ngành lấy theo `sectors`: mã -> ngành)."""
    out = []
    for t, r in drift.iterrows():
        if t == CASH:
            continue
        if abs(r["drift"]) > thr + 1e-12:
            out.append(("lech", f"{t} lệch {r['drift']:+.1%} so với mục tiêu (ngưỡng {thr:.0%})."))
        if r["current"] > w_max + 1e-9:
            out.append(("tran", f"{t} chiếm {r['current']:.1%}, vượt trần mỗi mã {w_max:.1%}."))
    sec = drift["current"].drop(CASH, errors="ignore").groupby(lambda t: sectors.get(t, t)).sum()
    out += [("tran", f"Ngành {s} chiếm {w:.1%}, vượt trần mỗi ngành {g_max:.1%}.") for s, w in sec.items() if w > g_max + 1e-9]
    return out


MAX_POINTS = 500


def append_history(rows, when, nav, pnl, max_points=MAX_POINTS):
    """Thêm một điểm (thời điểm, NAV, lãi/lỗ) vào lịch sử trong phiên; trùng thời điểm thì ghi đè (giá chưa đổi); giữ tối đa
    `max_points` điểm mới nhất. Trả list mới (không sửa list cũ)."""
    when = pd.Timestamp(when)
    out = [r for r in rows if r[0] != when] + [(when, float(nav), float(pnl))]
    out.sort(key=lambda r: r[0])
    return out[-max_points:]


def history_frame(rows):
    """DataFrame (index thời điểm) cột nav, pnl từ list lịch sử; rỗng thì DataFrame rỗng cùng cột."""
    df = pd.DataFrame(rows, columns=["time", "nav", "pnl"])
    return df.set_index("time")


def pnl_alerts(pos, loss_thr=None, gain_thr=None):
    """Cảnh báo lãi/lỗ theo mã (mức "pnl"): lãi/lỗ % ≤ −loss_thr (cắt lỗ) hoặc ≥ gain_thr (chốt lời); ngưỡng None hoặc ≤ 0 thì bỏ qua."""
    out = []
    for _, r in pos.iterrows():
        if loss_thr and loss_thr > 0 and r["pnl_pct"] <= -loss_thr + 1e-12:
            out.append(("pnl", f"{r['ticker']} lỗ {r['pnl_pct']:.1%}, chạm ngưỡng cắt lỗ {loss_thr:.0%}."))
        if gain_thr and gain_thr > 0 and r["pnl_pct"] >= gain_thr - 1e-12:
            out.append(("pnl", f"{r['ticker']} lãi {r['pnl_pct']:+.1%}, chạm ngưỡng chốt lời {gain_thr:.0%}."))
    return out


def holdings_value_series(close, held, cash):
    """Giá trị danh mục đang giữ theo giá đóng cửa từng phiên: tiền mặt + Σ số cổ phiếu × giá (giá thiếu điền tiến; bỏ các phiên đầu
    khi còn mã chưa có giá để không cộng thiếu)."""
    px = close.reindex(columns=sorted(held)).ffill().dropna()
    return cash + px.mul(pd.Series(held)).sum(axis=1)
