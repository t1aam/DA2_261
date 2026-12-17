"""B3 — LSTM thuần NumPy (forward + BPTT + Adam tự cài) sinh nhận định (q, ω, S_i); kèm các hàm dùng chung với B4.

Quy ước:
- Mẫu tại vị trí s: đầu vào L lợi suất log ngày kết thúc ở s, nhãn = tổng lợi suất log của H phiên s+1..s+H.
- Nhân quả: `fit(as_of=t)` chỉ dùng dòng có ngày ≤ t và chỉ giữ mẫu có (vị trí cuối của nhãn) + H < vị trí của t
  (embargo) — xem `label_cutoff`.
- Ba khúc theo thời gian: huấn luyện -> early stopping (nửa đầu của phần val_frac cuối) -> ước lượng ω, S_i (nửa sau);
  purge H phiên giữa các khúc. Early stopping theo skill gộp mọi mã (1 − MSE/MSE_base, đơn vị chuẩn hoá) trên khúc giữa, có patience,
  giữ trọng số tốt nhất. Khúc cuối chỉ dùng để tính ω, S_i, không ảnh hưởng lựa chọn nào.
- ω_i = MSE ngoài mẫu mean(err²) gồm bias²; S_i = 1 − MSE_mô_hình / MSE_base, base = trung bình nhãn tập huấn luyện.
- Thiếu khoá thì tắt: `views.label_shift` = k dịch nhãn thành Σ r_{s+1+k..s+H+k}; `views.target` = excess dùng nhãn và đầu vào
  vượt trội lát cắt (trừ trung bình các mã có mẫu tại cùng ngày), base = 0; `models.ensemble_seeds` = trung bình M seed.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from app.config import load_settings
from app.dss.types import ViewSet

BATCH = 256
CLIP_NORM = 1.0
X_CLIP = 10.0
MIN_TRAIN = 100
MIN_VAL = 20


def view_options():
    """(target, label_shift, seeds) từ cấu hình; thiếu khoá → ('raw', 0, []): nhãn thô, không dịch, một seed."""
    cfg = load_settings()
    v = cfg.get("views", {})
    return v.get("target", "raw"), int(v.get("label_shift", 0)), list(cfg.get("models", {}).get("ensemble_seeds") or [])


def label_cutoff(dates, as_of, H, shift=0):
    """Vị trí (chỉ số trong `dates`) lớn nhất e của ngày cuối nhãn được phép: e + H < p + shift, p = vị trí ngày cuối ≤ as_of.

    Cửa sổ nhãn dịch `shift` phiên nên khoảng cách (embargo H) giữa ngày cuối nhãn và cửa sổ dự báo giữ nguyên; ngày cuối nhãn
    vẫn ≤ p − H − 1 + shift ≤ p (không nhìn trước) khi shift ≤ H + 1. Trả -1 nếu không có mẫu nào hợp lệ. `dates` tăng dần.
    """
    dates = pd.DatetimeIndex(dates)
    p = int(dates.searchsorted(pd.Timestamp(as_of), side="right")) - 1
    return max(p - int(H) - 1 + int(shift), -1)


def position_of(dates, as_of):
    """Vị trí ngày cuối ≤ as_of."""
    p = int(pd.DatetimeIndex(dates).searchsorted(pd.Timestamp(as_of), side="right")) - 1
    if p < 0:
        raise ValueError("as_of trước toàn bộ dữ liệu")
    return p


def make_samples(R, L, H, e_max, shift=0, Rw=None):
    """R (T,N) -> (s, i, X, y): vị trí s, chỉ số mã, cửa sổ (n,L), nhãn (n,). Bỏ mẫu có NaN; nhãn = Σ R[s+1+shift..s+H+shift]
    kết thúc ở s+H+shift ≤ e_max. `Rw` (nếu có): ma trận cho cửa sổ đầu vào (vượt trội lát cắt); nhãn luôn từ R."""
    n_s = e_max - H - shift - (L - 1) + 1
    if n_s <= 0:
        z = np.zeros(0, dtype=int)
        return z, z, np.zeros((0, L)), np.zeros(0)
    Rw = R if Rw is None else Rw
    win = np.lib.stride_tricks.sliding_window_view(Rw[:e_max - H - shift + 1], L, axis=0)
    lab = np.lib.stride_tricks.sliding_window_view(R[L + shift:e_max + 1], H, axis=0).sum(-1)
    ok = np.isfinite(win).all(-1) & np.isfinite(lab)
    k, i = np.nonzero(ok)
    return k + (L - 1), i, win[k, i], lab[k, i]


@dataclass
class Prepared:
    """Dữ liệu đã chuẩn bị (cửa sổ, nhãn, chuẩn hoá) để huấn luyện LSTM."""
    tickers: list
    p: int
    R: np.ndarray
    scale: np.ndarray
    s: np.ndarray
    i: np.ndarray
    X: np.ndarray
    y: np.ndarray
    tr: np.ndarray
    es: np.ndarray
    va: np.ndarray
    base: np.ndarray


def ensemble_mean(mus):
    """Trung bình μ của các thành viên {seed: mảng}; một thành viên → chính nó (giữ nguyên từng bit)."""
    return next(iter(mus.values())) if len(mus) == 1 else np.mean(list(mus.values()), axis=0)


def standardize(x, scale):
    """Chuẩn hoá `x / scale` rồi cắt về ±X_CLIP."""
    return np.clip(x / scale, -X_CLIP, X_CLIP)


def _split(s, H, val_frac):
    s_sorted = np.sort(s)
    s_v0 = s_sorted[int(len(s) * (1 - val_frac))]
    s_mid = s_sorted[int(len(s) * (1 - val_frac / 2))]
    return s <= s_v0 - H, (s >= s_v0) & (s <= s_mid - H), s >= s_mid


def excess_returns(R, known=None):
    """R (T,N) trừ trung bình lát cắt theo ngày (bỏ NaN; chỉ trên cột `known` nếu có). Ngày không có mã nào → NaN giữ nguyên."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return R - np.nanmean(R if known is None else R[:, known], axis=1, keepdims=True)


def prepare(returns, as_of, L, H, val_frac, state=None, target="raw", shift=0):
    """Cắt ≤ as_of, dựng mẫu theo embargo, lọc mẫu (NaN, s_t thiếu nếu có `state` (p+1,k)) MỘT lần, rồi chia 3 khúc theo
    thời gian; chuẩn hoá và base chỉ trên khúc huấn luyện của đúng tập mẫu còn lại.

    target='excess': đầu vào = r_i − TB_j r_j theo ngày, nhãn y_{i,s} − TB_j y_{j,s} trên các mã có mẫu tại s, base = 0.
    `shift`: nhãn Σ r_{s+1+shift..s+H+shift}; purge/embargo dịch theo (xem `label_cutoff`)."""
    if target not in ("raw", "excess"):
        raise ValueError("target ∈ {'raw','excess'}")
    dates = pd.DatetimeIndex(returns.index)
    p = position_of(dates, as_of)
    R = returns.to_numpy(float)[:p + 1]
    e_max = label_cutoff(dates, as_of, H, shift)
    Rx = excess_returns(R) if target == "excess" else R
    s, i, X, y = make_samples(R, L, H, e_max, shift, Rx)
    if target == "excess" and len(s):
        y = y - (np.bincount(s, y) / np.maximum(np.bincount(s), 1))[s]
    if state is not None:
        ok = np.isfinite(state[s]).all(1)
        s, i, X, y = s[ok], i[ok], X[ok], y[ok]
    if len(s) < MIN_TRAIN:
        raise ValueError(f"quá ít mẫu hợp lệ ({len(s)} < {MIN_TRAIN})")
    scale = np.ones(R.shape[1])
    while True:
        tr, es, va = _split(s, H, val_frac)
        if tr.sum() < MIN_TRAIN or es.sum() < MIN_VAL or va.sum() < MIN_VAL:
            raise ValueError("quá ít mẫu huấn luyện/early stopping/ước lượng sau khi tách khúc")
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            scale = np.nanstd(Rx[:s[tr].max() + H + shift + 1], axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, np.nan)
        good = np.isfinite(scale[i])
        if good.all():
            break
        s, i, X, y = s[good], i[good], X[good], y[good]
        if len(s) < MIN_TRAIN:
            raise ValueError(f"quá ít mẫu hợp lệ ({len(s)} < {MIN_TRAIN}) sau khi bỏ mã có độ lệch chuẩn suy biến")
    base = np.full(R.shape[1], np.nan)
    for j in np.unique(i[tr]):
        base[j] = 0.0 if target == "excess" else y[tr & (i == j)].mean()
    return Prepared(list(returns.columns), p, R, scale, s, i, standardize(X, scale[i][:, None]),
                    y / (scale[i] * np.sqrt(H)), tr, es, va, base)


def es_skill(P, mu_std, H):
    """Skill gộp mọi mã trên khúc early stopping (đơn vị chuẩn hoá); càng cao càng tốt. -inf nếu không xác định."""
    m = P.es & np.isfinite(P.base[P.i])
    if not m.any():
        return -np.inf
    base = P.base[P.i[m]] / (P.scale[P.i[m]] * np.sqrt(H))
    mse_b = np.mean((P.y[m] - base) ** 2)
    return float(1.0 - np.mean((mu_std[m] - P.y[m]) ** 2) / mse_b) if mse_b > 0 else -np.inf


def _nw_var(d, lags):
    """Phương sai dài hạn Newey–West (trọng số Bartlett) của chuỗi d."""
    d = d - d.mean()
    v = float(d @ d) / len(d)
    for k in range(1, min(lags, len(d) - 1) + 1):
        v += 2.0 * (1.0 - k / (lags + 1)) * float(d[k:] @ d[:-k]) / len(d)
    return max(v, 1e-30)


def oos_stats(P, mu_std, H, skill_filter=None, alpha=None, model_gate=None):
    """mu_std: dự báo chuẩn hoá cho mọi mẫu của P (chỉ phần val được dùng). -> (omega_oos, skill, skill_raw) theo mã (đơn vị gốc).

    ω_i = mean(err²) (MSE ngoài mẫu, gồm bias²), không phải Var(err): chương 2 mô hình nhận định BL Q = Pμ + ε với ε trung bình 0
    và Mệnh đề NLL σ̂² = E[(y−q)²]. skill_raw = S_i thô trước bộ lọc (NaN nếu mã không đủ dữ liệu).

    Bộ lọc view (mặc định theo `views.*` trong cấu hình): 'positive' giữ S_i thô (view giữ khi S_i > 0);
    'significant' đặt S_i = 0 (không giữ view) nếu S_i ≤ z_(1-α)·se(S_i). S_i = mean(d)/MSE_base với d_t = (y−base)² − err²
    nên se(S_i) = √(Var_NW(d)/n)/MSE_base, Var_NW = phương sai dài hạn Newey–West (Bartlett, H−1 độ trễ) vì nhãn H phiên chồng lấn
    (n_eff = n·Var(d)/Var_NW).

    `model_gate` (None → `views.model_gate`, thiếu khoá = False): thêm một kiểm định gộp mọi mã (`model_skill`)
    với cùng z; không qua thì S_i = 0 cho mọi mã (skill_raw, ω giữ nguyên) ⇒ không view ⇒ μ_BL = Π (Mệnh đề).
    """
    cfg = load_settings().get("views", {})
    skill_filter = skill_filter or cfg.get("skill_filter", "significant")
    alpha = cfg.get("skill_alpha", 0.10) if alpha is None else alpha
    if skill_filter not in ("significant", "positive"):
        raise ValueError("skill_filter ∈ {'significant','positive'}")
    z = float(norm.ppf(1.0 - alpha)) if skill_filter == "significant" else 0.0
    N = len(P.tickers)
    omega, skill, skill_raw = np.full(N, np.inf), np.zeros(N), np.full(N, np.nan)
    f = P.scale * np.sqrt(H)
    for j in range(N):
        m = P.va & (P.i == j)
        if m.sum() < MIN_VAL or not np.isfinite(P.base[j]):
            continue
        y = P.y[m] * f[j]
        err = mu_std[m] * f[j] - y
        mse_b = np.mean((y - P.base[j]) ** 2)
        if mse_b <= 0:
            continue
        d = (y - P.base[j]) ** 2 - err ** 2
        skill[j] = skill_raw[j] = d.mean() / mse_b
        if skill_filter == "significant":
            se = np.sqrt(_nw_var(d, H - 1) / len(d)) / mse_b
            if not skill[j] > z * se:
                skill[j] = 0.0
        omega[j] = max(float(np.mean(err ** 2)), 1e-12)
    if (cfg.get("model_gate", False) if model_gate is None else model_gate):
        s_m, se_m = model_skill(P, mu_std, H, np.isfinite(skill_raw))
        if not s_m > z * se_m:
            skill[:] = 0.0
    return omega, skill, skill_raw


def model_skill(P, mu_std, H, ok):
    """Cổng kỹ năng mức mô hình: (S_gộp, se) trên khúc va của các mã `ok` (bool theo mã).

    S_gộp = 1 − Σe²/Σ(y − base)² (áp cho mẫu gộp mọi mã, đơn vị chuẩn hoá như `es_skill`). Với D_s = Σ_i d_{i,s} gộp theo
    ngày (tương quan chéo giữa các mã cùng ngày), S_gộp = n·mean(D)/B nên se = √(n·Var_NW(D))/B, Newey–West H−1 độ trễ như bộ lọc
    từng mã. (nan, nan) nếu không có mẫu."""
    m = P.va & np.asarray(ok)[P.i]
    if not m.any():
        return np.nan, np.nan
    y = P.y[m]
    b = P.base[P.i[m]] / (P.scale[P.i[m]] * np.sqrt(H))
    B = float(np.sum((y - b) ** 2))
    if B <= 0:
        return np.nan, np.nan
    _, day = np.unique(P.s[m], return_inverse=True)
    D = np.bincount(day, (y - b) ** 2 - (mu_std[m] - y) ** 2)
    return float(D.sum() / B), float(np.sqrt(len(D) * _nw_var(D, H - 1)) / B)


def predict_inputs(returns, as_of, tickers, L, scale, excess=False):
    """-> (X (M,L) đã chuẩn hoá, valid (M,) bool, R ≤ as_of, p, idx (M,)) theo đúng cột của `returns`.

    idx = chỉ số mã trong danh sách lúc fit, -1 nếu mã chưa học (=> valid False). Mã lúc fit mà vắng trong `returns` bị bỏ qua.
    Cửa sổ có NaN hoặc mã bị loại => valid False. excess: cửa sổ trừ trung bình lát cắt trên các mã đã học.
    """
    pos = {t: k for k, t in enumerate(tickers)}
    idx = np.array([pos.get(t, -1) for t in returns.columns], dtype=int)
    p = position_of(returns.index, as_of)
    R = returns.to_numpy(float)[:p + 1]
    M = len(idx)
    sc = np.where(idx >= 0, np.asarray(scale)[np.maximum(idx, 0)], np.nan)
    if p + 1 < L:
        return np.zeros((M, L)), np.zeros(M, bool), R, p, idx
    W = R[p - L + 1:].T
    if excess:
        W = excess_returns(W.T, idx >= 0).T
    valid = np.isfinite(W).all(1) & np.isfinite(sc)
    Xs = standardize(np.where(valid[:, None], W, 0.0), np.where(valid, sc, 1.0)[:, None])
    return Xs, valid, R, p, idx


def align(idx, arr, fill):
    """arr (theo mã lúc fit) -> theo cột lúc predict; mã chưa học nhận `fill`."""
    return np.where(idx >= 0, np.asarray(arr)[np.maximum(idx, 0)], fill)


def as_date(as_of):
    """Chuyển `as_of` sang `date`."""
    return pd.Timestamp(as_of).date()


def sigmoid(z):
    """Hàm sigmoid."""
    return 1.0 / (1.0 + np.exp(-z))


def init_params(hidden, rng):
    """Khởi tạo tham số LSTM (bias cổng quên = 1)."""
    s = 1.0 / np.sqrt(hidden)
    P = {"Wx": rng.uniform(-s, s, 4 * hidden), "Wh": rng.uniform(-s, s, (hidden, 4 * hidden)),
         "b": np.zeros(4 * hidden), "Wo": rng.uniform(-s, s, hidden), "bo": np.zeros(1)}
    P["b"][hidden:2 * hidden] = 1.0
    return P


def lstm_forward(P, X):
    """X (B,L) -> (yhat (B,), cache). Cổng theo thứ tự i, f, g, o."""
    B, L = X.shape
    H = P["Wh"].shape[0]
    xz = X[:, :, None] * P["Wx"] + P["b"]
    h, c = np.zeros((B, H)), np.zeros((B, H))
    cache = []
    for t in range(L):
        z = xz[:, t] + h @ P["Wh"]
        i, f = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H])
        g, o = np.tanh(z[:, 2 * H:3 * H]), sigmoid(z[:, 3 * H:])
        c_new = f * c + i * g
        tc = np.tanh(c_new)
        cache.append((h, c, i, f, g, o, tc))
        h, c = o * tc, c_new
    return h @ P["Wo"] + P["bo"][0], (cache, h, X)


def lstm_backward(P, cache_all, dy):
    """Lan truyền ngược qua LSTM; trả gradient của các tham số."""
    cache, hT, X = cache_all
    G = {"Wo": hT.T @ dy, "bo": np.array([dy.sum()]), "Wh": np.zeros_like(P["Wh"]),
         "Wx": np.zeros_like(P["Wx"]), "b": np.zeros_like(P["b"])}
    dh, dc = dy[:, None] * P["Wo"], np.zeros_like(hT)
    for t in range(X.shape[1] - 1, -1, -1):
        h_prev, c_prev, i, f, g, o, tc = cache[t]
        dc = dc + dh * o * (1 - tc ** 2)
        dz = np.concatenate([dc * g * i * (1 - i), dc * c_prev * f * (1 - f),
                             dc * i * (1 - g ** 2), dh * tc * o * (1 - o)], axis=1)
        G["Wh"] += h_prev.T @ dz
        G["Wx"] += (X[:, t, None] * dz).sum(0)
        G["b"] += dz.sum(0)
        dh, dc = dz @ P["Wh"].T, dc * f
    return G


def mse_loss_grads(P, X, y):
    """Mất mát MSE và gradient theo tham số."""
    yh, cache = lstm_forward(P, X)
    d = yh - y
    return float(np.mean(d ** 2)), lstm_backward(P, cache, 2.0 * d / len(y))


def adam_train(P, X, y, epochs, lr, rng, batch=BATCH, score=None, patience=None):
    """Adam; nếu có `score(P)` (càng cao càng tốt) thì early stopping với `patience` và khôi phục trọng số tốt nhất.
    -> (loss mỗi epoch, score mỗi epoch, epoch tốt nhất)."""
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v = {k: np.zeros_like(x) for k, x in P.items()}
    step, losses, hist, best, best_ep, best_P, wait = 0, [], [], -np.inf, 0, None, 0
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        tot = 0.0
        for a in range(0, len(y), batch):
            idx = perm[a:a + batch]
            loss, G = mse_loss_grads(P, X[idx], y[idx])
            tot += loss * len(idx)
            gn = np.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
            sc = min(1.0, CLIP_NORM / (gn + 1e-12))
            step += 1
            for k in P:
                g = G[k] * sc
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                P[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        losses.append(tot / len(y))
        if score is not None:
            hist.append(score(P))
            if best_P is None or hist[-1] > best:
                best, best_ep, best_P, wait = hist[-1], len(hist) - 1, {k: x.copy() for k, x in P.items()}, 0
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_P is not None:
        P.update(best_P)
    return losses, hist, best_ep


def lstm_predict(P, X, chunk=4096):
    """Dự báo LSTM theo từng khối `chunk` mẫu."""
    return np.concatenate([lstm_forward(P, X[a:a + chunk])[0] for a in range(0, len(X), chunk)]) if len(X) else np.zeros(0)


class LSTMViews:
    """B3: một LSTM NumPy dùng chung mọi mã (giả định), đầu vào = L lợi suất chuẩn hoá theo mã."""

    name = "B3"

    def __init__(self, hidden=None, epochs=None, lr=None, val_frac=None, lookback=None, horizon=None, seed=None,
                 patience=None):
        """Nhận siêu tham số (None → lấy từ cấu hình)."""
        cfg = load_settings()
        b = cfg["models"]["b3"]
        self.hidden = b["hidden"] if hidden is None else hidden
        self.epochs = b["epochs"] if epochs is None else epochs
        self.lr = b["lr"] if lr is None else lr
        self.val_frac = b["val_frac"] if val_frac is None else val_frac
        self.patience = b["patience"] if patience is None else patience
        self.L = cfg["portfolio"]["lookback_l"] if lookback is None else lookback
        self.H = cfg["portfolio"]["rebalance_every_h"] if horizon is None else horizon
        self.seed = cfg["models"]["seed"] if seed is None else seed
        self.target, self.shift, seeds = view_options()
        self.seeds = [seed] if seed is not None else (seeds or [self.seed])

    def _fit_member(self, P, seed):
        """Một thành viên: (tham số, lịch sử mất mát, lịch sử es, epoch tốt nhất, μ chuẩn hoá cho mọi mẫu của P)."""
        rng = np.random.default_rng(seed)
        params = init_params(self.hidden, rng)
        tr = P.tr
        loss, es, best = adam_train(params, P.X[tr], P.y[tr], self.epochs, self.lr, rng,
                                    score=lambda p: es_skill(P, lstm_predict(p, P.X), self.H), patience=self.patience)
        return params, loss, es, best, lstm_predict(params, P.X)

    def fit(self, returns, as_of, market=None):
        """Huấn luyện chỉ với dữ liệu <= `as_of`. Nhiều seed: ω, S_i tính trên μ trung bình các thành viên."""
        P = prepare(returns, as_of, self.L, self.H, self.val_frac, target=self.target, shift=self.shift)
        fits = [self._fit_member(P, sd) for sd in self.seeds]
        self.members_, self.member_seeds_ = [f[0] for f in fits], list(self.seeds)
        self.params_ = self.members_[0]
        self.loss_history_, self.es_history_, self.best_epoch_ = fits[0][1:4]
        mu_all = fits[0][4] if len(fits) == 1 else np.mean([f[4] for f in fits], axis=0)
        self.omega_, self.skill_, self.skill_raw_ = oos_stats(P, mu_all, self.H)
        self.tickers_, self.scale_ = P.tickers, P.scale
        return self

    def predict(self, returns, as_of, market=None):
        """Dự báo views tại `as_of` (chỉ dùng dữ liệu <= `as_of`)."""
        excess = getattr(self, "target", "raw") == "excess"
        Xs, valid, _, _, idx = predict_inputs(returns, as_of, self.tickers_, self.L, self.scale_, excess)
        mus = {}
        for sd, params in zip(getattr(self, "member_seeds_", [self.seed]), getattr(self, "members_", [self.params_]), strict=True):
            mus[sd] = np.zeros(len(Xs))
            if valid.any():
                mus[sd][valid] = lstm_predict(params, Xs[valid]) * self.scale_[idx[valid]] * np.sqrt(self.H)
        mu = ensemble_mean(mus)
        skill = align(idx, self.skill_, 0.0)
        kept = valid & (skill > 0)
        return ViewSet(self.name, as_date(as_of), list(returns.columns), np.where(kept, mu, 0.0),
                       np.where(kept, align(idx, self.omega_, np.inf), np.inf), skill, kept,
                       skill_raw=align(idx, self.skill_raw_, np.nan), q_raw=np.where(valid, mu, np.nan),
                       q_members={sd: np.where(valid, m, np.nan) for sd, m in mus.items()}, relative=excess)
