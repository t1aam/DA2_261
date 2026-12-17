"""Hiệu chỉnh xác suất. Hàm thuần NumPy/SciPy, không I/O (trừ `reliability_figure`).

(a) Hướng view: p = Φ(q/√ω) → nhiệt độ p' = Φ(q/(T√ω)) hoặc co về 0,5: p' = 0,5 + α(p − 0,5); chọn phương án log loss thấp hơn.
(b) Jev đa lớp: p' ∝ (p + ε)^(1/T) trên các lớp hợp lệ (làm trơn ε khắc phục p = 0, nhiệt độ T chống quá tự tin).
Tham số fit trên dữ liệu ≤ CAL_END (do người gọi cắt); hiệu chỉnh chỉ đổi xác suất dùng so ngưỡng, không tạo tỷ trọng.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

ACTION_CLASSES = ("HOLD", "REDUCE_RISK", "REBALANCE", "REVIEW")
EPS_GRID = (1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
T_BOUNDS = (0.01, 20.0)
MIN_FIT = 10
CLIP = 1e-15


def calibrate_probs(p, eps=0.0, T=1.0):
    """p' ∝ (p̃ + ε)^(1/T), p̃ = p chuẩn hoá về tổng 1 (tổng 0 → đều). eps = 0, T = 1 → p̃."""
    p = np.asarray(p, dtype=float)
    s = p.sum()
    p = p / s if s > 0 else np.full(len(p), 1.0 / max(len(p), 1))
    q = np.power(p + eps, 1.0 / T)
    return q / q.sum()


def _cal_items(items, eps, T):
    return [(calibrate_probs(p, eps, T), y) for p, y in items]


def log_loss_items(items, eps=0.0, T=1.0):
    """items: list (vectơ p, chỉ số lớp đúng). Log loss đa lớp trung bình sau hiệu chỉnh (p' clip 1e-15)."""
    v = [-np.log(max(float(p[y]), CLIP)) for p, y in _cal_items(items, eps, T)]
    return float(np.mean(v)) if v else None


def brier_items(items, eps=0.0, T=1.0):
    """Brier đa lớp trung bình Σ_k (p'_k − y_k)²."""
    v = [float(np.sum((p - np.eye(len(p))[y]) ** 2)) for p, y in _cal_items(items, eps, T)]
    return float(np.mean(v)) if v else None


def top1_conf(items, eps=0.0, T=1.0):
    """(độ tin cậy = p' lớn nhất, đúng = argmax p' là nhãn) cho từng mốc, dùng cho ECE/biểu đồ tin cậy."""
    ps = _cal_items(items, eps, T)
    return [float(p.max()) for p, _ in ps], [bool(p.argmax() == y) for p, y in ps]


def reliability(conf, correct, bins=10):
    """(ECE, [(độ tin cậy TB, độ chính xác, n)]) với bin đều trên [0, 1]."""
    c, y = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    if not len(c):
        return None, []
    b = np.minimum((c * bins).astype(int), bins - 1)
    out, ece = [], 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            out.append((float(c[m].mean()), float(y[m].mean()), int(m.sum())))
            ece += m.sum() / len(c) * abs(y[m].mean() - c[m].mean())
    return float(ece), out


def fit_multiclass(items):
    """Fit (ε, T) cực tiểu log loss: lưới ε, T tối ưu bằng minimize_scalar trên ln T. Ít hơn MIN_FIT mốc → None.
    Trả {'eps', 'T', 'n', 'log_loss_before', 'log_loss_after'}."""
    if len(items) < MIN_FIT:
        return None
    best = None
    for eps in EPS_GRID:
        r = minimize_scalar(lambda t, e=eps: log_loss_items(items, e, float(np.exp(t))), bounds=tuple(np.log(T_BOUNDS)), method="bounded")
        if best is None or r.fun < best[0]:
            best = (float(r.fun), eps, float(np.exp(r.x)))
    return {"eps": best[1], "T": round(best[2], 6), "n": len(items), "log_loss_before": log_loss_items(items),
            "log_loss_after": log_loss_items(items, best[1], best[2])}


def evaluate(items, params=None):
    """Log loss, Brier, ECE trước/sau hiệu chỉnh (`params` None → chỉ trước). Khoá `*_before`, `*_after`, `bins_*`."""
    out = {"n": len(items)}
    for tag, (eps, T) in (("before", (0.0, 1.0)), ("after", (params["eps"], params["T"]) if params else (None, None))):
        if eps is None:
            continue
        c, y = top1_conf(items, eps, T)
        out[f"log_loss_{tag}"], out[f"brier_{tag}"] = log_loss_items(items, eps, T), brier_items(items, eps, T)
        out[f"ece_{tag}"], out[f"bins_{tag}"] = reliability(c, y)
    return out


def calibrated_conf(choice, probs, classes, params):
    """Độ tin cậy hiệu chỉnh của `choice` = p'[choice] chuẩn hoá CHỈ trên `classes` hợp lệ (review #1: lớp không khả thi không
    được chiếm khối lượng); `choice` ngoài `classes` → 0; không có probs/params → None (giữ confidence gốc)."""
    if not params or not isinstance(probs, dict) or not probs:
        return None
    cl = list(dict.fromkeys(classes)) or list(probs)
    if choice not in cl:
        return 0.0
    p = calibrate_probs([float(probs.get(c, 0.0)) for c in cl], params["eps"], params["T"])
    return float(p[cl.index(choice)])


BIN_EDGES = (0.3, 0.7)
MIN_BIN = 10


def _bin(p):
    return int(p >= BIN_EDGES[0]) + int(p >= BIN_EDGES[1])


def fit_bins(p, y):
    """Histogram binning (Guo 2017 §4.1): p hiệu chỉnh của bin = tần suất y = 1 trong mẫu fit; bin < MIN_BIN mốc → tỷ lệ nền.
    Không có mốc → None. Trả {'edges', 'p' (3 giá trị), 'n' (số mốc mỗi bin), 'base_rate'}."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if not len(p):
        return None
    b, base = np.array([_bin(x) for x in p]), float(y.mean())
    n = [int((b == k).sum()) for k in range(3)]
    return {"edges": list(BIN_EDGES), "p": [float(y[b == k].mean()) if n[k] >= MIN_BIN else base for k in range(3)], "n": n,
            "base_rate": base}


def apply_bins(p, fit):
    """p đã hiệu chỉnh theo `fit` (từ `fit_bins`); `fit` None → p nguyên văn."""
    return float(fit["p"][_bin(p)]) if fit else float(p)


def view_dir_prob(q, omega, T=1.0, alpha=1.0):
    """p' = 0,5 + α(Φ(q/(T√ω)) − 0,5); T = 1, α = 1 → Φ(q/√ω)."""
    p = norm.cdf(np.asarray(q, dtype=float) / (T * np.sqrt(np.asarray(omega, dtype=float))))
    return 0.5 + alpha * (p - 0.5)


def _ll_bin(p, y):
    p = np.clip(p, CLIP, 1 - CLIP)
    y = np.asarray(y, dtype=float)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def fit_view_dir(q, omega, up):
    """Chọn giữa nhiệt độ T và co α theo log loss trên tập fit; `up` = y > 0. Trả {'method', 'T', 'alpha', 'log_loss_before', 'log_loss_after',
    'n'} (method 'temperature' hoặc 'shrink'); ít hơn MIN_FIT → None."""
    q, omega, up = (np.asarray(x) for x in (q, omega, up))
    ok = np.isfinite(q) & np.isfinite(omega) & (omega > 0)
    q, omega, up = q[ok], omega[ok], up[ok]
    if len(q) < MIN_FIT:
        return None
    t = minimize_scalar(lambda x: _ll_bin(view_dir_prob(q, omega, float(np.exp(x))), up), bounds=tuple(np.log(T_BOUNDS)), method="bounded")
    p0 = view_dir_prob(q, omega)
    a = minimize_scalar(lambda x: _ll_bin(view_dir_prob(q, omega, 1.0, x), up), bounds=(0.0, 1.0), method="bounded")
    method, T, alpha, ll = (("temperature", float(np.exp(t.x)), 1.0, float(t.fun)) if t.fun <= a.fun
                            else ("shrink", 1.0, float(a.x), float(a.fun)))
    return {"method": method, "T": round(T, 6), "alpha": round(alpha, 6), "n": len(q), "log_loss_before": _ll_bin(p0, up),
            "log_loss_after": ll}


def evaluate_view_dir(q, omega, up, params=None):
    """Log loss, Brier, ECE (độ tin cậy = max(p, 1−p), đúng = hướng dự đoán khớp) trước/sau; `params` từ `fit_view_dir`."""
    q, omega, up = (np.asarray(x) for x in (q, omega, up))
    ok = np.isfinite(q) & np.isfinite(omega) & (omega > 0)
    q, omega, up = q[ok], omega[ok], up[ok].astype(bool)
    out = {"n": len(q)}
    for tag, pr in (("before", view_dir_prob(q, omega)),
                    ("after", view_dir_prob(q, omega, params["T"], params["alpha"]) if params else None)):
        if pr is None or not len(q):
            continue
        out[f"log_loss_{tag}"], out[f"brier_{tag}"] = _ll_bin(pr, up), float(np.mean((pr - up) ** 2))
        out[f"ece_{tag}"], out[f"bins_{tag}"] = reliability(np.maximum(pr, 1 - pr), (pr >= 0.5) == up)
    return out


def reliability_figure(panels, path):
    """panels: {tiêu đề: {'before': bins, 'after': bins, 'ece_before', 'ece_after'}} (bins từ `reliability`) → PNG biểu đồ tin cậy trước/sau."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4), sharey=True, squeeze=False)
    for ax, (title, d) in zip(axes[0], panels.items(), strict=True):
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        for tag, col, lab in (("before", "tab:red", "trước"), ("after", "tab:green", "sau")):
            b = d.get(tag)
            if b:
                ax.plot([x[0] for x in b], [x[1] for x in b], "o-", color=col,
                        label=f"{lab} (ECE {d.get(f'ece_{tag}', float('nan')):.3f}, n={sum(x[2] for x in b)})")
        ax.set(title=title, xlabel="độ tin cậy", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("độ chính xác")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
