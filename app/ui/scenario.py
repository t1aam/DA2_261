"""Hàm thuần cho trang Kịch bản: stress lịch sử, sốc Σ, sốc nhiều mục, chỉ số rủi ro, Monte Carlo, so sánh what-if.

Không đọc DB, không gọi mạng; nhận Bundle/ndarray, trả số hoặc DataFrame. Mọi giả định ghi ở docs/ASSUMPTIONS.md.
Quy ước: μ, Σ là lợi suất log kỳ H phiên (như `Bundle.mu`, `Bundle.sigma`); tỷ trọng `w` không gồm tiền mặt (phần còn lại là tiền mặt, lợi suất 0).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

Z95 = stats.norm.ppf(0.95)
TAIL = 0.05


def _is_num(x):
    return isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def multi_shock_mu(mu, beta, tickers, sectors, shocks):
    """μ sau nhiều cú sốc cùng lúc. `shocks`: list (loại, đối tượng, sốc) với loại 'index' (μ += β·ln(1+sốc)),
    'sector' (mọi mã trong ngành += ln(1+sốc)) hoặc 'ticker' (một mã += ln(1+sốc)); sốc là phân số > −1. Cộng dồn theo log."""
    out = np.asarray(mu, dtype=float).copy()
    beta = np.asarray(beta, dtype=float)
    for kind, target, shock in shocks:
        if not _is_num(shock) or shock <= -1:
            raise ValueError(f"sốc của {target or kind} phải là số > −100%")
        lg = math.log1p(float(shock))
        if kind == "index":
            out = out + beta * lg
        elif kind == "sector":
            sel = np.array([sectors.get(t) == target for t in tickers])
            if not sel.any():
                raise ValueError(f"không có mã nào thuộc ngành {target!r}")
            out[sel] += lg
        elif kind == "ticker":
            if target not in tickers:
                raise ValueError(f"mã ngoài tập tài sản: {target!r}")
            out[list(tickers).index(target)] += lg
        else:
            raise ValueError(f"loại sốc không biết: {kind}")
    return out


def shock_sigma(sigma, vol_mult=1.0, corr_pull=0.0):
    """Σ khi biến động nhân `vol_mult` (> 0) và tương quan kéo về 1 theo tỷ lệ `corr_pull` ∈ [0, 1]:
    C' = (1−ρ)·C + ρ·J (tổ hợp lồi của hai ma trận nửa xác định dương nên Σ' vẫn nửa xác định dương), Σ' = D'·C'·D', D' = vol_mult·D."""
    if not _is_num(vol_mult) or vol_mult <= 0:
        raise ValueError("hệ số biến động phải > 0")
    if not _is_num(corr_pull) or not 0 <= corr_pull <= 1:
        raise ValueError("mức kéo tương quan phải trong [0, 1]")
    s = np.asarray(sigma, dtype=float)
    sd = np.sqrt(np.clip(np.diag(s), 0.0, None))
    safe = np.where(sd > 0, sd, 1.0)
    c = s / np.outer(safe, safe)
    c = (1 - corr_pull) * c + corr_pull * np.ones_like(c)
    np.fill_diagonal(c, 1.0)
    d = vol_mult * sd
    return np.outer(d, d) * c


def stress_window(index_close, start, end):
    """(đỉnh, đáy) của đợt sụt giảm lớn nhất của chỉ số trong [start, end] (tự tìm từ dữ liệu, không ghi cứng ngày).
    Trả None nếu đoạn có ít hơn 2 phiên hoặc không có phiên giảm."""
    s = pd.Series(index_close, dtype=float).dropna()
    s.index = pd.to_datetime(s.index)
    s = s.loc[pd.Timestamp(start):pd.Timestamp(end)]
    if len(s) < 2:
        return None
    dd = s / s.cummax() - 1
    trough = dd.idxmin()
    if dd.loc[trough] >= 0:
        return None
    peak = s.loc[:trough].idxmax()
    return peak, trough


def historical_scenario(returns, index_close, tickers, beta, sigma_base, start, end, horizon):
    """(μ, Σ, ghi chú) kỳ H tái hiện giai đoạn [start, end]: μ_i = trung bình lợi suất log ngày × H, Σ = hiệp phương sai ngày × H
    (co Ledoit–Wolf). Mã chưa có giá trong giai đoạn: lợi suất ngày = β_i × lợi suất VN30 (ước theo β), phương sai riêng lấy từ Σ gốc."""
    from sklearn.covariance import LedoitWolf

    r = pd.DataFrame(returns).copy()
    r.index = pd.to_datetime(r.index)
    r = r.loc[pd.Timestamp(start):pd.Timestamp(end)].reindex(columns=list(tickers))
    m = np.log(pd.Series(index_close, dtype=float)).diff()
    m.index = pd.to_datetime(m.index)
    m = m.reindex(r.index)
    if len(r) < 5 or m.notna().sum() < 5:
        raise ValueError("giai đoạn quá ngắn (< 5 phiên có dữ liệu)")
    beta = np.asarray(beta, dtype=float)
    proxied = [t for t in tickers if r[t].notna().sum() < 0.8 * len(r)]
    for t in proxied:
        r[t] = beta[list(tickers).index(t)] * m
    r = r.apply(lambda col: col.fillna(col.mean()))
    r = r.loc[m.notna()]
    mu = r.mean().to_numpy(float) * horizon
    cov = LedoitWolf().fit(r.to_numpy(float)).covariance_ * horizon
    base = np.asarray(sigma_base, dtype=float)
    for t in proxied:
        i = list(tickers).index(t)
        cov[i, i] = max(cov[i, i], base[i, i])
    note = f"{len(r)} phiên từ {r.index[0]:%d/%m/%Y} đến {r.index[-1]:%d/%m/%Y}"
    if proxied:
        note += f"; {len(proxied)} mã chưa đủ giá trong giai đoạn, ước theo β: {', '.join(proxied)}"
    return mu, cov, note


def risk_metrics(w, mu, sigma, nav):
    """Chỉ số kỳ H theo phân phối chuẩn của lợi suất danh mục: kỳ vọng, độ lệch chuẩn, VaR 95% và CVaR 95% (đồng, số dương = lỗ)."""
    w = np.nan_to_num(np.asarray(w, dtype=float))
    ret = float(w @ mu)
    vol = float(math.sqrt(max(w @ sigma @ w, 0.0)))
    var = nav * (Z95 * vol - ret)
    cvar = nav * (vol * stats.norm.pdf(Z95) / TAIL - ret)
    return {"ret": ret, "vol": vol, "var95_vnd": var, "cvar95_vnd": cvar, "n_names": int((w > 0.005).sum())}


def scenario_numeric(weights, scenarios, nav, w_hold):
    """Bảng số thực theo kịch bản: dùng tỷ trọng quyết định `weights` (DataFrame mã × kịch bản, NaN = bị chặn) và (μ, Σ) của
    từng kịch bản. Cột: ret, vol, var95_vnd, cvar95_vnd, n_names, turnover (so với danh mục hiện tại)."""
    rows = {}
    for name, (mu, sig) in scenarios.items():
        w = weights[name].to_numpy(float)
        if np.isnan(w).all():
            rows[name] = dict.fromkeys(("ret", "vol", "var95_vnd", "cvar95_vnd", "n_names", "turnover"), np.nan)
            continue
        m = risk_metrics(w, mu, sig, nav)
        m["turnover"] = 0.5 * float(np.abs(w - np.asarray(w_hold, dtype=float)).sum())
        rows[name] = m
    return pd.DataFrame(rows).T[["ret", "vol", "var95_vnd", "cvar95_vnd", "n_names", "turnover"]]


def stress_test(weights, scenario, nav):
    """Lãi/lỗ (đồng) của mỗi cột tỷ trọng trong `weights` (mã × danh mục) nếu kịch bản (μ, Σ) xảy ra; lợi suất từng mã exp(μ)−1."""
    mu = np.asarray(scenario[0], dtype=float)
    simple = np.expm1(mu)
    return pd.Series({c: float(nav * np.nan_to_num(weights[c].to_numpy(float)) @ simple) for c in weights.columns})


def monte_carlo(w, mu, sigma, nav, n=10000, seed=0, df=None):
    """Mô phỏng lãi/lỗ kỳ H (đồng): lợi suất log các mã ~ chuẩn đa biến (μ, Σ) hoặc Student-t đa biến bậc `df` (cùng Σ) nếu df > 2;
    lãi/lỗ = NAV·Σ w_i (e^{r_i} − 1), tiền mặt lợi suất 0. Trả dict pnl (ndarray), p_loss, var95, cvar95 (số dương = lỗ), median."""
    if n < 100:
        raise ValueError("cần ít nhất 100 lần mô phỏng")
    if df is not None and (not _is_num(df) or df <= 2):
        raise ValueError("bậc tự do phải > 2")
    w = np.nan_to_num(np.asarray(w, dtype=float))
    mu = np.asarray(mu, dtype=float)
    s = np.asarray(sigma, dtype=float)
    rng = np.random.default_rng(seed)
    vals, vecs = np.linalg.eigh((s + s.T) / 2)
    L = vecs * np.sqrt(np.clip(vals, 0.0, None))
    z = rng.standard_normal((n, len(mu))) @ L.T
    if df is not None:
        z *= np.sqrt((df - 2) / rng.chisquare(df, size=(n, 1)))
    pnl = nav * np.expm1(mu + z) @ w
    q = np.quantile(pnl, TAIL)
    return {"pnl": pnl, "p_loss": float((pnl < 0).mean()), "var95": float(-q), "cvar95": float(-pnl[pnl <= q].mean()),
            "median": float(np.median(pnl))}


def whatif_compare(base, alt):
    """So sánh hai kết quả {nhãn: dict} với khoá setup (Setup), decision (Decision), orders (list), w (ndarray), mu, sigma, nav.
    Trả DataFrame chỉ số (dòng) × nhãn (cột), số thực hoặc chuỗi."""
    out = {}
    for label, r in {**base, **alt}.items():
        s, d = r["setup"], r["decision"]
        w = np.zeros(len(r["mu"])) if r["w"] is None else np.asarray(r["w"], dtype=float)
        m = risk_metrics(w, r["mu"], r["sigma"], r["nav"])
        out[label] = {"Hồ sơ": s.profile, "λ": s.risk_lambda, "Tỷ trọng tối đa một mã": s.w_max, "Tỷ trọng tối đa một ngành": s.g_max,
                      "Phương án": d.portfolio or "–", "Số lệnh": len(r["orders"]), "Lợi suất kỳ vọng": m["ret"],
                      "Độ lệch chuẩn": m["vol"], "VaR 95% (đồng)": m["var95_vnd"], "CVaR 95% (đồng)": m["cvar95_vnd"],
                      "Số mã > 0,5%": m["n_names"], "Tỷ trọng tiền mặt": max(1.0 - float(w.sum()), 0.0)}
    return pd.DataFrame(out)


def whatif_delta(cmp):
    """Cột 'Chênh lệch' = cột thứ hai − cột thứ nhất của bảng `whatif_compare` cho dòng số; dòng chuỗi/không hữu hạn → NaN."""
    def num(v):
        return isinstance(v, (int, float, np.number)) and not isinstance(v, bool) and np.isfinite(v)
    return pd.Series([float(y) - float(x) if num(x) and num(y) else np.nan for x, y in zip(cmp.iloc[:, 0], cmp.iloc[:, 1], strict=True)],
                     index=cmp.index, name="Chênh lệch")
