"""Chỉ số đánh giá tính được không cần Jev. Mọi hàm thuần, đầu vào là chuỗi/mảng đã dựng.

Quy ước: lợi suất ngày = NAV_t/NAV_{t−1} − 1; năm = 252 phiên; r_f theo (`rf_annual`, mặc định 0).
MDD và CVaR₉₅ trả số DƯƠNG (độ lớn của lỗ). Chỉ số không tính được trả None (không thay bằng 0).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ANN = 252
Z90 = 1.645
JEV_REASON = ("không chạy: mọi backtest dùng jev.mode = OFF (A21 + uỷ quyền chỉ smoke 2026-11-13), "
              "chưa có lời gọi Jev thật nào để đo")
JEV_KEYS = ("brier", "ece", "top1_portfolio", "top1_action", "regret", "value_added_vs_rules")


def _num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def max_drawdown(nav):
    """Sụt giảm tối đa (số âm) của chuỗi NAV."""
    nav = pd.Series(nav, dtype=float)
    return float(-(nav / nav.cummax() - 1.0).min())


def performance(nav, turnover=None, cost=None, benchmark=None, rf_annual=0.0, rebalance_days=None, initial_day=None):
    """Nhóm hiệu quả (cơ bản + mở rộng). nav: Series theo ngày; turnover/cost: Series cùng chỉ số (cost tính bằng VND,
    turnover ghi tại ngày tái cân bằng, 0 các ngày khác); benchmark: Series mức chỉ số (VN30-Index) cùng lịch.
    rebalance_days: các ngày khớp của mọi mốc tái cân bằng SAU mốc dựng danh mục (kể cả mốc không giao dịch) — mẫu số của
    turnover_per_rebalance; initial_day: ngày khớp dựng danh mục ban đầu, báo riêng ở turnover_initial và loại khỏi turnover_annual.
    NAV dòng đầu phải là vốn ban đầu (trước mọi giao dịch)."""
    nav = pd.Series(nav, dtype=float)
    r = nav.pct_change().dropna()
    n = len(r)
    rf = rf_annual / ANN
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (ANN / n) - 1 if n else np.nan
    vol = r.std(ddof=1) * np.sqrt(ANN) if n > 1 else np.nan
    mdd = max_drawdown(nav)
    down = np.sqrt(np.mean(np.minimum(r - rf, 0.0) ** 2)) * np.sqrt(ANN) if n else np.nan
    q = r.quantile(0.05)
    out = {
        "ann_return": _num(ann_ret),
        "ann_vol": _num(vol),
        "sharpe": _num((r.mean() - rf) * ANN / vol) if vol and vol > 0 else None,
        "mdd": _num(mdd),
        "sortino": _num((r.mean() - rf) * ANN / down) if down and down > 0 else None,
        "calmar": _num(ann_ret / mdd) if mdd > 0 else None,
        "cvar95": _num(-r[r <= q].mean()) if n else None,
        "final_nav": _num(nav.iloc[-1]),
        "n_days": int(n),
    }
    if turnover is not None:
        rb = pd.Series(turnover, dtype=float)
        init = float(rb.get(initial_day, 0.0)) if initial_day is not None else 0.0
        reb = rb[rb.index.isin(list(rebalance_days))] if rebalance_days is not None else rb[rb > 0]
        out["turnover_per_rebalance"] = _num(reb.mean()) if len(reb) else None
        out["turnover_annual"] = _num((rb.sum() - init) * ANN / n) if n else None
        out["turnover_initial"] = _num(init) if initial_day is not None else None
    if cost is not None:
        c = pd.Series(cost, dtype=float)
        out["cost_total_vnd"] = _num(c.sum())
        out["cost_pct_initial"] = _num(c.sum() / nav.iloc[0])
    out["tracking_error"], out["information_ratio"] = None, None
    if benchmark is not None and len(benchmark):
        b = pd.Series(benchmark, dtype=float).reindex(nav.index).ffill().pct_change().dropna()
        act = (r - b).dropna()
        if len(act) > 1:
            te = act.std(ddof=1) * np.sqrt(ANN)
            out["tracking_error"] = _num(te)
            out["information_ratio"] = _num(act.mean() * ANN / te) if te > 0 else None
    return out


def direction_prob(q, omega):
    """P(y > 0) = Φ(q/√ω) khi y ~ N(q, ω)."""
    return norm.cdf(np.asarray(q, dtype=float) / np.sqrt(np.asarray(omega, dtype=float)))


def log_loss_binary(p, y01, eps=1e-15):
    """Log loss nhị phân trung bình −[y·ln p + (1−y)·ln(1−p)]; p được clip về [eps, 1−eps]."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y01, dtype=float)
    return float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))


def gaussian_nll(q, y, omega):
    """NLL Gauss trung bình của y ~ N(q, ω): 0,5·ln(2πω) + (y−q)²/(2ω)."""
    q, y, w = (np.asarray(a, dtype=float) for a in (q, y, omega))
    return float(np.mean(0.5 * np.log(2 * np.pi * w) + (y - q) ** 2 / (2 * w)))


def forecast_quality(records):
    """records: list dict(q, y, skill, sigma) mỗi mốc; q dự báo, y thực hiện (lợi suất log tích luỹ H phiên, N,),
    skill = S_i, sigma = σ̂ hoặc None. Trả RMSE, tỷ lệ đúng chiều, S_i trung bình, IC Spearman trung bình theo mặt cắt,
    tỷ lệ phủ khoảng 90% (chỉ khi có σ̂), MAE; nếu record có "omega" (cùng hàng q) thêm log loss hướng, NLL Gauss (chỉ các view giữ
    có ω hữu hạn > 0) và mốc ngẫu nhiên ln 2."""
    qs, ys, ss, ic, hit_cov, probs = [], [], [], [], [], []
    has_om = False
    n_all = 0
    for r in records:
        q, y = np.asarray(r["q"], dtype=float), np.asarray(r["y"], dtype=float)
        m = np.isfinite(q) & np.isfinite(y)
        n_all += int(m.sum())
        if r.get("kept") is not None:
            m &= np.asarray(r["kept"], dtype=bool)
        if r.get("skill") is not None:
            sk = np.asarray(r["skill"], dtype=float)
            ss.append(sk[np.isfinite(sk)])
        if m.sum() >= 3 and np.ptp(q[m]) > 0 and np.ptp(y[m]) > 0:
            ic.append(spearmanr(q[m], y[m])[0])
        qs.append(q[m])
        ys.append(y[m])
        if r.get("sigma") is not None:
            s = np.asarray(r["sigma"], dtype=float)[m]
            hit_cov.append(np.abs(y[m] - q[m]) <= Z90 * s)
        if r.get("omega") is not None:
            has_om = True
            w = np.asarray(r["omega"], dtype=float)[m]
            ok = np.isfinite(w) & (w > 0)
            probs.append((q[m][ok], y[m][ok], w[ok]))
    if not qs:
        return {"rmse": None, "hit_rate": None, "skill_mean": None, "ic_spearman": None, "coverage90": None, "n_obs": 0, "kept_rate": None, "mae": None}
    q, y = np.concatenate(qs), np.concatenate(ys)
    out = {
        "rmse": _num(np.sqrt(np.mean((q - y) ** 2))) if len(q) else None,
        "hit_rate": _num(np.mean(np.sign(q) == np.sign(y))) if len(q) else None,
        "skill_mean": _num(np.concatenate(ss).mean()) if ss and sum(map(len, ss)) else None,
        "ic_spearman": _num(np.mean(ic)) if ic else None,
        "coverage90": _num(np.concatenate(hit_cov).mean()) if hit_cov else None,
        "n_obs": len(q),
        "kept_rate": _num(len(q) / n_all) if n_all else None,
        "mae": _num(np.mean(np.abs(q - y))) if len(q) else None,
    }
    if has_om:
        pq, py, pw = (np.concatenate(a) for a in zip(*probs, strict=True))
        out["log_loss_dir"] = _num(log_loss_binary(direction_prob(pq, pw), py > 0)) if len(pq) else None
        out["nll_gauss"] = _num(gaussian_nll(pq, py, pw)) if len(pq) else None
        out["log_loss_dir_chance"] = float(np.log(2))
        out["n_obs_prob"] = len(pq)
    return out


def operations(latencies_ms, sources=None, hard_violations=0):
    """Vận hành: độ trễ p50/p95 (ms) một quyết định, tỷ lệ BLOCKED/RULES/JEV (R), số vi phạm luật cứng (phải = 0)."""
    lat = np.asarray(latencies_ms, dtype=float)
    out = {"latency_p50_ms": _num(np.percentile(lat, 50)) if len(lat) else None,
           "latency_p95_ms": _num(np.percentile(lat, 95)) if len(lat) else None,
           "n_decisions": len(lat),
           "hard_violations": int(hard_violations)}
    if sources:
        n = len(sources)
        for s in ("BLOCKED", "RULES", "JEV"):
            out[f"rate_{s}"] = sum(x == s for x in sources) / n
    return out


def jev_not_run():
    """Chỉ số Jev (Brier, ECE, top-1, regret, giá trị gia tăng): NOT RUN kèm lý do."""
    return {**{k: "NOT RUN" for k in JEV_KEYS}, "reason": JEV_REASON}
