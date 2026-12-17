"""Phân tích lỗi: hàm thuần trên DataFrame / bản ghi, không đọc DB (script `scripts/run_error_analysis.py` đọc DuckDB
rồi gọi các hàm này). Cùng định nghĩa với `metrics.forecast_quality`: chỉ chấm view được giữ (kept), hit = sign(q) == sign(y)
trên các cặp (q, y) hữu hạn, IC = Spearman theo mặt cắt từng mốc (≥ 3 mã, q và y không hằng) rồi lấy trung bình, độ phủ 90% =
|y − q| ≤ Z90·√ω (ω = phương sai sai số ngoài mẫu lưu ở `model.views`; KHÁC σ̂ của B4 dùng trong `forecast_quality`, σ̂ không
được lưu nên không tái tạo được số 86,4% của B4; B3 không có σ̂ nên DB để trống), kept_rate = số view giữ / số cặp hữu hạn.

Chế độ thị trường (GIẢ ĐỊNH của báo cáo này, không phải cấu hình dự án): từ VN30-Index tại t (chỉ ≤ t) — xu hướng theo lợi suất
60 phiên (> +5% Tăng, < −5% Giảm, còn lại Đi ngang) và biến động theo độ lệch chuẩn lợi suất log 60 phiên × √252 (> 20% Cao).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.backtest import jev_eval as JE
from app.backtest.metrics import Z90

TREND_THR, VOL_THR, WINDOW = 0.05, 0.20, 60
TREND_ORDER = ["Giảm", "Đi ngang", "Tăng"]


def view_frame(views, prices, h, shift=0, excess=False):
    """views: DataFrame (rebalance_date, ticker, q, omega, skill, kept); prices: DataFrame ngày × mã. Thêm cột y = ln(P[t+shift+h]/P[t+shift])
    (theo phiên giao dịch, như backtest); excess (view tương đối): y trừ TB lát cắt mọi mã của mốc có y hữu hạn (như backtest).
    Bỏ dòng không có y hữu hạn hoặc q không hữu hạn, thêm `year`. Mặc định shift=0, excess=False = nhãn."""
    fut = np.log(prices.shift(-h - shift) / prices.shift(-shift))
    df = views.copy()
    df["rebalance_date"] = pd.to_datetime(df["rebalance_date"])
    pos = fut.index.get_indexer(df["rebalance_date"])
    col = fut.columns.get_indexer(df["ticker"])
    ok = (pos >= 0) & (col >= 0)
    df["y"] = np.nan
    df.loc[ok, "y"] = fut.to_numpy()[pos[ok], col[ok]]
    if excess:
        df["y"] -= df.groupby("rebalance_date")["y"].transform("mean")
    df = df[np.isfinite(df["q"]) & np.isfinite(df["y"])].copy()
    df["kept"] = df["kept"].astype(bool)
    df["year"] = df["rebalance_date"].dt.year
    return df.reset_index(drop=True)


def regime_labels(index_level, dates):
    """DataFrame (index = dates): ret60, vol60, trend, vol — dùng VN30-Index ≤ t (xem docstring mô-đun)."""
    lv = index_level.dropna().sort_index()
    lr = np.log(lv).diff()
    ret = lv / lv.shift(WINDOW) - 1
    vol = lr.rolling(WINDOW).std() * np.sqrt(252)
    out = pd.DataFrame({"ret60": ret.reindex(dates, method="ffill"), "vol60": vol.reindex(dates, method="ffill")})
    out["trend"] = np.where(out.ret60 > TREND_THR, "Tăng", np.where(out.ret60 < -TREND_THR, "Giảm", "Đi ngang"))
    out["vol"] = np.where(out.vol60 > VOL_THR, "Cao", "Thấp")
    out.loc[out.ret60.isna(), ["trend", "vol"]] = None
    return out


def _ic_by_date(kept):
    ic = []
    for _, g in kept.groupby("rebalance_date"):
        if len(g) >= 3 and np.ptp(g.q) > 0 and np.ptp(g.y) > 0:
            ic.append(spearmanr(g.q, g.y)[0])
    return float(np.mean(ic)) if ic else np.nan


def score(df):
    """Chỉ số dự báo của một tập dòng `view_frame` (cùng định nghĩa metrics.forecast_quality)."""
    k = df[df["kept"]]
    n = len(k)
    out = {"n_all": len(df), "n_kept": n, "kept_rate": n / len(df) if len(df) else np.nan}
    out["hit_rate"] = float(np.mean(np.sign(k.q) == np.sign(k.y))) if n else np.nan
    out["ic"] = _ic_by_date(k)
    sig = np.sqrt(k.omega.astype(float))
    cov = np.abs(k.y - k.q) <= Z90 * sig
    out["coverage90"] = float(cov[np.isfinite(sig)].mean()) if np.isfinite(sig).any() else np.nan
    out["rmse"] = float(np.sqrt(np.mean((k.q - k.y) ** 2))) if n else np.nan
    return out


def forecast_by(df, key):
    """DataFrame chỉ số theo nhóm `key` (cột của `df`)."""
    rows = {g: score(d) for g, d in df.groupby(key, observed=True)}
    return pd.DataFrame(rows).T if rows else pd.DataFrame()


def ticker_errors(df, min_n=10):
    """Theo mã: hit, rmse, kept_rate, n_kept, IC gộp theo thời gian (Spearman q–y của view giữ). Sắp tăng dần theo hit (mã sai
    nhiều nhất trước); mã có < min_n view giữ xếp cuối vì mẫu quá nhỏ."""
    rows = {}
    for t, d in df.groupby("ticker"):
        s = score(d)
        k = d[d["kept"]]
        s["ic_pooled"] = float(spearmanr(k.q, k.y)[0]) if len(k) >= 5 and np.ptp(k.q) > 0 and np.ptp(k.y) > 0 else np.nan
        rows[t] = s
    out = pd.DataFrame(rows).T
    out.index.name = "mã"
    out["enough"] = out["n_kept"] >= min_n
    return out.sort_values(["enough", "hit_rate"], ascending=[False, True])


def drawdown_episodes(nav, k=3):
    """k đợt sụt giảm sâu nhất, không chồng lấn: list dict(peak, trough, end, depth, recovered). Một đợt bắt đầu ở đỉnh trước,
    kết thúc khi NAV lấy lại đỉnh (end = None nếu chưa hồi phục)."""
    nav = pd.Series(nav, dtype=float).dropna()
    peak_val, peak_day, eps, cur = -np.inf, None, [], None
    for d, v in nav.items():
        if v >= peak_val:
            if cur:
                cur["end"] = d
                eps.append(cur)
                cur = None
            peak_val, peak_day = v, d
        else:
            dd = v / peak_val - 1
            if cur is None:
                cur = {"peak": peak_day, "trough": d, "end": None, "depth": dd}
            elif dd < cur["depth"]:
                cur["trough"], cur["depth"] = d, dd
    if cur:
        eps.append(cur)
    for e in eps:
        e["recovered"] = e["end"] is not None
    return sorted(eps, key=lambda e: e["depth"])[:k]


def weights_by_day(dec_dates, dec_weights, dec_tickers, index, delay=1):
    """DataFrame ngày × mã: tỷ trọng ĐÍCH của quyết định gần nhất, áp dụng từ phiên (ngày quyết định + delay + 1) trở đi (lệnh khớp
    ở giá đóng cửa phiên sau). Xấp xỉ: không tính trôi tỷ trọng giữa các mốc, tiền mặt không có cột."""
    cols = sorted({t for ts in dec_tickers for t in ts})
    w = pd.DataFrame(0.0, index=index, columns=cols)
    for d, ws, ts in zip(dec_dates, dec_weights, dec_tickers, strict=True):
        i = index.get_loc(pd.Timestamp(d))
        if i + delay + 1 < len(index):
            w.iloc[i + delay + 1:] = 0.0
            w.iloc[i + delay + 1:, [cols.index(t) for t in ts]] = np.asarray(ws, dtype=float)
    return w


def contributions(weights, prices, start, end):
    """Đóng góp từng mã trong (start, end] = Σ_t w[t−1]·r[t] (r đơn giản theo ngày). Trả (Series theo mã, tổng quy ra NAV)."""
    r = prices.pct_change().reindex(columns=weights.columns)
    w_prev = weights.shift(1)
    c = (w_prev * r.fillna(0.0)).loc[(r.index > pd.Timestamp(start)) & (r.index <= pd.Timestamp(end))].sum()
    return c.sort_values(), float(c.sum())


def by_sector(contrib, sectors):
    return contrib.groupby(contrib.index.map(lambda t: sectors.get(t, "Khác"))).sum().sort_values()


def rule_stats(events, cands, n_moc):
    """events: dss.rule_events của một run (date, rule_id, severity, candidate); cands: model.candidates (date, name, passed).
    Trả (bảng luật: số sự kiện, số mốc kích hoạt, tỷ lệ mốc; bảng phương án: số mốc bị luật cứng chặn)."""
    g = events.groupby(["rule_id", "severity"]).agg(su_kien=("date", "size"), moc=("date", "nunique")).reset_index()
    g["ty_le_moc"] = g["moc"] / n_moc
    block = (cands[~cands["passed"]].groupby("name").size().rename("moc_bi_chan").to_frame()
             .reindex(sorted(cands["name"].unique()), fill_value=0))
    block["ty_le_moc"] = block["moc_bi_chan"] / n_moc
    return g.sort_values("su_kien", ascending=False).reset_index(drop=True), block


def hard_block_by_rule(events):
    """Số mốc mỗi luật cứng kích hoạt (phương án HOLD hoặc cấp phiên/lệnh khi candidate rỗng)."""
    h = events[events["severity"] == "hard"]
    return h.groupby(["rule_id", h["candidate"].fillna("(cấp phiên/lệnh)")])["date"].nunique().rename("moc").reset_index()


def status_table(decisions):
    """decisions: DataFrame (run_id, judge_status, source) → bảng đếm run × (trạng thái, nguồn)."""
    t = decisions.groupby(["run_id", "judge_status", "source"]).size().rename("so_moc").reset_index()
    return t


def choice_by_regime(recs, regimes, key="Q_PORTFOLIO"):
    """Ma trận số mốc: phương án Jev chọn (hàng) × xu hướng thị trường (cột); recs có `answers` (SHADOW hỏi mọi mốc)."""
    rows = [{"choice": r["answers"][key]["choice"], "trend": regimes.loc[pd.Timestamp(r["date"]), "trend"]}
            for r in recs if r["answers"] and key in r["answers"] and pd.Timestamp(r["date"]) in regimes.index]
    if not rows:
        return pd.DataFrame()
    m = pd.crosstab(pd.DataFrame(rows).choice, pd.DataFrame(rows).trend)
    return m.reindex(columns=[c for c in TREND_ORDER if c in m.columns])


def divergences(recs, actual=False):
    """Các mốc Jev lệch hệ luật và kết quả ex-post. actual=False: lựa chọn thô của Jev (`raw_portfolio`) vs phương án hệ luật
    (mọi mốc có câu trả lời, kể cả khi Judge không cho qua); actual=True: phương án quyết định thật (`portfolio`) vs hệ luật.
    ΔU = U[Jev] − U[luật] (U ex-post); chỉ mốc có nhãn U. Trả (DataFrame từng mốc, tóm tắt)."""
    rows = []
    for r in recs:
        if not r["U"] or r["status"] == "BLOCKED":
            continue
        if actual:
            jev = r["portfolio"]
        elif r["answers"]:
            jev = JE.raw_portfolio(r["answers"], r["rule_portfolio"])
        else:
            continue
        rule = r["rule_portfolio"]
        if jev != rule and jev in r["U"] and rule in r["U"]:
            rows.append({"date": r["date"], "in_sample": r["in_sample"], "jev": jev, "rules": rule, "status": r["status"],
                         "dU": r["U"][jev] - r["U"][rule]})
    df = pd.DataFrame(rows, columns=["date", "in_sample", "jev", "rules", "status", "dU"])
    n = len(df)
    s = {"n_lech": n, "thang": int((df.dU > 0).sum()), "thua": int((df.dU < 0).sum()), "hoa": int((df.dU == 0).sum()),
         "dU_tb": float(df.dU.mean()) if n else np.nan, "dU_tong": float(df.dU.sum()) if n else np.nan}
    return df, s


def calibration(recs):
    """ECE, bin độ tin cậy (conf, acc, n), Brier, Spearman Q_RISK vs biến động thực hiện — dùng lại `jev_eval.jev_metrics`."""
    m = JE.jev_metrics(recs)
    return {"ece": m["ece"], "bins": m["bins_portfolio"], "bins_action": m["bins_action"], "brier": m["brier"],
            "q_risk_spearman": m["q_risk_spearman"], "n_q_risk": m["n_q_risk"], "top1_portfolio": m["top1_portfolio"],
            "n_moc": m["n_moc"], "n_answered": m["n_answered"]}


def qrisk_by_vol(recs, q=3):
    """Q_RISK trung bình theo nhóm biến động thực hiện (q phân vị): kiểm Jev có xếp hạng rủi ro đúng chiều không."""
    rows = [(r["answers"]["Q_RISK"]["score"], r["realized_vol"]) for r in recs
            if r["answers"] and r.get("realized_vol") is not None and "Q_RISK" in r["answers"]]
    if len(rows) < q * 2:
        return pd.DataFrame()
    d = pd.DataFrame(rows, columns=["q_risk", "realized_vol"])
    d["nhom"] = pd.qcut(d.realized_vol, q, labels=False, duplicates="drop") + 1
    return d.groupby("nhom").agg(q_risk_tb=("q_risk", "mean"), vol_tb=("realized_vol", "mean"), n=("q_risk", "size"))


def call_status(calls):
    """calls: dss.jev_calls (run_id, status, cache_hit) → bảng đếm lời gọi theo run × (status, cache_hit)."""
    return calls.groupby(["run_id", "status", "cache_hit"]).size().rename("so_loi_goi").reset_index()
