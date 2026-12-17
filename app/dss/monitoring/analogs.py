"""Truy hồi mốc tương tự (few-shot cho Jev, bộ câu hỏi v2). Hàm thuần, không đọc DB/mạng.

Mỗi mốc quá khứ = đặc trưng số của chế độ thị trường (ẩn danh) + nhãn ex-post (phương án Q_PORTFOLIO tốt nhất theo `jev_eval.make_labels`).
Chỉ mốc đã có nhãn tại t (t_mốc + H ≤ t) được đưa vào `pool`; người gọi chịu trách nhiệm lọc đó, `nearest_analogs` còn kiểm lại bằng `i_label`.
Ví dụ gửi Jev chỉ gồm đặc trưng làm tròn + nhãn + khoảng cách: không ngày, mã, giá tuyệt đối.
"""
import numpy as np

FEATURES = ("vn30_vol20", "mom60", "drawdown", "breadth_vn30", "avg_corr", "dispersion20")


def features(regime, ret):
    """Vectơ đặc trưng (dict) từ `regime` (jev_backtest.regime) + độ phân tán lợi suất 20 phiên giữa các mã (DataFrame `ret` ≤ t)."""
    s = ret.tail(20).sum().dropna()
    return {**{k: regime.get(k) for k in FEATURES if k != "dispersion20"}, "dispersion20": float(s.std()) if len(s) > 1 else None}


def nearest_analogs(query, pool, i_now, k=3):
    """k mốc gần nhất (khoảng cách Euclid trên đặc trưng chuẩn hoá theo `pool`) trong các mốc có `i_label` ≤ `i_now`.

    pool: [{"i_label": chỉ số phiên có nhãn, "feat": dict, "label": str}]. Đặc trưng thiếu → trung bình của pool (z = 0).
    Trả [{"features": {...}, "best_option": label, "distance": d}] gần nhất trước; hoà → mốc xa hơn về trước (ổn định theo thứ tự pool).
    """
    ok = [p for p in pool if p["i_label"] <= i_now and p.get("label")]
    if not ok:
        return []
    X = np.array([[np.nan if p["feat"].get(f) is None else p["feat"][f] for f in FEATURES] for p in ok], dtype=float)
    mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    mu, sd = np.where(np.isnan(mu), 0.0, mu), np.where(~np.isfinite(sd) | (sd < 1e-12), 1.0, sd)
    z = lambda v: np.where(np.isnan(v), 0.0, (v - mu) / sd)
    q = z(np.array([np.nan if query.get(f) is None else query[f] for f in FEATURES], dtype=float))
    d = np.linalg.norm(z(X) - q, axis=1)
    order = np.argsort(d, kind="stable")[:k]
    return [{"features": {f: (None if np.isnan(X[j, c]) else round(float(X[j, c]), 3)) for c, f in enumerate(FEATURES)},
             "best_option": ok[j]["label"], "distance": round(float(d[j]), 3)} for j in order]
