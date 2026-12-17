"""B4 — Hypernetwork-LSTM (PyTorch): một LSTM dùng chung mọi mã + embedding mã; hypernet H_φ(s_t) sinh trọng số lớp đầu ra.

Kiến trúc (giả định): f = [h_T ; e_mã]; W(s_t) = W0 + ΔW(s_t), b(s_t) = b0 + Δb(s_t) với
(ΔW, Δb) = Linear(tanh(Linear(s_t))); đầu ra (μ, σ) = W(s_t) f + b(s_t), σ = softplus(·) + 1e-3; loss Gaussian NLL
trên nhãn chuẩn hoá. Phần mẫu/embargo/chuẩn hoá/S_i dùng chung với B3 (app/models/views.py).
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from app.config import load_settings
from app.dss.types import ViewSet
from app.models.views import (
    BATCH,
    CLIP_NORM,
    align,
    as_date,
    ensemble_mean,
    es_skill,
    oos_stats,
    position_of,
    predict_inputs,
    prepare,
    view_options,
)

STATE_COLS = ["vol20", "breadth20", "mom60", "drawdown", "avg_corr60"]
EXTRA_NEEDS = {"basis": ("VN30F1M",), "basis5": ("VN30F1M",), "fut_vol": ("VN30F1M_VOL",),
               "foreign5": ("FOREIGN_BUY", "FOREIGN_SELL"),
               "basis0": ("VN30F1M",), "basis5_0": ("VN30F1M",), "fut_live": ("VN30F1M",)}


def _extra_state(extra, market, P, index):
    """Đặc trưng thêm của s_t, dòng t chỉ dùng dữ liệu ≤ t; ngày thiếu dữ liệu nguồn → NaN (không lấp từ ngày trước).
    basis = F/VN30 − 1 (F = đóng cửa VN30F1M); basis5 = TB 5 phiên; fut_vol = ln(KL HĐ / TB 20 phiên);
    foreign5 = Σ5 phiên (mua − bán) / Σ5 phiên (mua + bán) giá trị khối ngoại của rổ VN30 (trong [−1, 1]).
    Bản "điền 0 kèm cờ" (giữ được mẫu trước khi có phái sinh): fut_live = 1 từ phiên đầu tiên ≤ t có giá HĐ, 0 trước đó; basis0 =
    basis nhưng = 0 khi fut_live = 0 (sau đó ngày thiếu vẫn NaN); basis5_0 = TB 5 phiên của basis0."""
    bad = [f for f in extra if f not in EXTRA_NEEDS]
    if bad:
        raise ValueError(f"state_extra không hỗ trợ {bad}; chọn trong {list(EXTRA_NEEDS)}")
    miss = sorted({c for f in extra for c in EXTRA_NEEDS[f] if c not in market})
    if miss:
        raise ValueError(f"B4 state_extra cần cột {miss} trong market (dùng repository.load_model_market)")
    idx = pd.DatetimeIndex(index)
    M = market.copy()
    M.index = pd.DatetimeIndex(M.index)
    M = M.sort_index()
    M = M[~M.index.duplicated(keep="last")].reindex(idx)
    out = {}
    if {"basis", "basis5", "basis0", "basis5_0", "fut_live"} & set(extra):
        F = M["VN30F1M"].to_numpy(float)
        basis = pd.Series(F / np.asarray(P, dtype=float) - 1.0, index=idx)
        out["basis"], out["basis5"] = basis, basis.rolling(5, min_periods=5).mean()
        live = np.maximum.accumulate(np.isfinite(F))
        out["fut_live"] = pd.Series(live.astype(float), index=idx)
        out["basis0"] = basis.where(live, 0.0)
        out["basis5_0"] = out["basis0"].rolling(5, min_periods=5).mean()
    if "fut_vol" in extra:
        v = M["VN30F1M_VOL"].astype(float).where(lambda x: x > 0)
        out["fut_vol"] = np.log(v / v.rolling(20, min_periods=20).mean())
    if "foreign5" in extra:
        b, s = M["FOREIGN_BUY"].astype(float), M["FOREIGN_SELL"].astype(float)
        den = (b + s).rolling(5, min_periods=5).sum()
        out["foreign5"] = (b - s).rolling(5, min_periods=5).sum() / den.where(den > 0)
    return pd.DataFrame({f: out[f].to_numpy(float) for f in extra}, index=index)


def market_state(returns, market, rows=None, extra=()):
    """s_t (T×(5 + len(extra))) từ `returns` + cột `VN30` của `market`; dòng t chỉ dùng dữ liệu ≤ t. Dòng khởi động = NaN.

    `rows`: chỉ tính tương quan trung bình 60 phiên tại các vị trí này (các dòng khác của cột avg_corr60 = NaN). Mỗi dòng
    chỉ phụ thuộc cửa sổ của chính nó nên giá trị tại `rows` trùng từng bit bản đầy đủ; dùng khi dự báo (chỉ cần dòng cuối) để bỏ
    vòng lặp Python trên toàn lịch sử (≈ 90 ms → vài ms với 3.000 phiên). `extra` ⊆ EXTRA_NEEDS, mặc định không có."""
    if market is None or "VN30" not in market:
        raise ValueError("B4 cần `market` có cột VN30")
    P = market["VN30"].sort_index().reindex(pd.DatetimeIndex(returns.index), method="ffill")
    lp = np.log(P)
    roll = returns.rolling(20, min_periods=20).sum()
    n_ok = roll.notna().sum(axis=1)
    out = pd.DataFrame({
        "vol20": lp.diff().rolling(20, min_periods=20).std(),
        "breadth20": (roll > 0).sum(axis=1) / n_ok.where(n_ok > 0),
        "mom60": lp - lp.shift(60),
        "drawdown": P / P.cummax() - 1.0,
    }, index=returns.index)
    R = returns.to_numpy(float)
    ac = np.full(len(R), np.nan)
    for t in (range(59, len(R)) if rows is None else (r for r in sorted(set(rows)) if 59 <= r < len(R))):
        w = R[t - 59:t + 1]
        w = w[:, np.isfinite(w).all(0)]
        k = w.shape[1]
        if k >= 3:
            with np.errstate(all="ignore"):
                C = np.corrcoef(w.T)
            v = (C.sum() - k) / (k * (k - 1))
            ac[t] = v if np.isfinite(v) else np.nan
    out["avg_corr60"] = ac
    if extra:
        return pd.concat([out[STATE_COLS], _extra_state(tuple(extra), market, P, out.index)], axis=1)
    return out[STATE_COLS]


class HyperNet(nn.Module):
    """Mạng LSTM có trọng số sinh bởi hypernetwork theo mã và trạng thái thị trường."""
    def __init__(self, n_tickers, hidden, emb_dim, hyper_hidden, n_state=5, dropout=0.0):
        """Dựng LSTM, embedding mã và hypernetwork theo kích thước đã cho. `dropout` > 0: dropout trên f = [h_T; e_mã]."""
        super().__init__()
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.emb = nn.Embedding(n_tickers, emb_dim)
        self.nf = hidden + emb_dim
        self.W0 = nn.Parameter(torch.randn(2, self.nf) / np.sqrt(self.nf))
        self.b0 = nn.Parameter(torch.zeros(2))
        self.hyper = nn.Sequential(nn.Linear(n_state, hyper_hidden), nn.Tanh(), nn.Linear(hyper_hidden, 2 * self.nf + 2))
        with torch.no_grad():
            self.hyper[2].weight.mul_(0.1)
            self.hyper[2].bias.zero_()

    def head(self, s):
        """Trọng số lớp đầu ra sinh theo s_t: (W (B,2,nf), b (B,2))."""
        th = self.hyper(s)
        return self.W0 + th[:, :2 * self.nf].view(-1, 2, self.nf), self.b0 + th[:, 2 * self.nf:]

    def forward(self, x, tid, s):
        """Dự báo (mu, sigma) từ chuỗi `x`, mã `tid` và trạng thái `s`."""
        _, (h, _) = self.lstm(x.unsqueeze(-1))
        f = torch.cat([h[-1], self.emb(tid)], 1)
        if getattr(self, "drop", None) is not None:
            f = self.drop(f)
        W, b = self.head(s)
        out = torch.einsum("bof,bf->bo", W, f) + b
        return out[:, 0], nn.functional.softplus(out[:, 1]) + 1e-3


def gaussian_nll(mu, sigma, y):
    """Hàm mất mát Gaussian NLL."""
    return (0.5 * (2 * torch.log(sigma) + ((y - mu) / sigma) ** 2)).mean()


class HypernetLSTMViews:
    """Bộ sinh views Hypernetwork-LSTM (huấn luyện walk-forward, dự báo tại `as_of`)."""
    name = "B4"

    def __init__(self, hidden=None, emb_dim=None, hyper_hidden=None, epochs=None, lr=None, max_params=None,
                 val_frac=None, lookback=None, horizon=None, seed=None, omega_source="oos", patience=None, state_extra=None,
                 weight_decay=None, dropout=None):
        """Nhận siêu tham số (None → lấy từ cấu hình). `state_extra`: đặc trưng thêm của s_t, None → models.b4.state_extra."""
        if omega_source not in ("oos", "sigma", "mean"):
            raise ValueError("omega_source ∈ {'oos','sigma','mean'}")
        cfg = load_settings()
        b = cfg["models"]["b4"]
        self.hidden = b["hidden"] if hidden is None else hidden
        self.emb_dim = b["emb_dim"] if emb_dim is None else emb_dim
        self.hyper_hidden = b["hyper_hidden"] if hyper_hidden is None else hyper_hidden
        self.epochs = b["epochs"] if epochs is None else epochs
        self.lr = b["lr"] if lr is None else lr
        self.max_params = b["max_params"] if max_params is None else max_params
        self.val_frac = b["val_frac"] if val_frac is None else val_frac
        self.patience = b["patience"] if patience is None else patience
        self.weight_decay = b.get("weight_decay", 0.0) if weight_decay is None else weight_decay
        self.dropout = b.get("dropout", 0.0) if dropout is None else dropout
        self.L = cfg["portfolio"]["lookback_l"] if lookback is None else lookback
        self.H = cfg["portfolio"]["rebalance_every_h"] if horizon is None else horizon
        self.seed = cfg["models"]["seed"] if seed is None else seed
        self.target, self.shift, seeds = view_options()
        self.seeds = [seed] if seed is not None else (seeds or [self.seed])
        self.omega_source = omega_source
        self.state_extra = tuple(b.get("state_extra") or ()) if state_extra is None else tuple(state_extra)
        bad = [f for f in self.state_extra if f not in EXTRA_NEEDS]
        if bad:
            raise ValueError(f"state_extra không hỗ trợ {bad}; chọn trong {list(EXTRA_NEEDS)}")

    @property
    def n_params(self):
        """Số tham số của mạng đã huấn luyện."""
        return sum(p.numel() for p in self.net_.parameters())

    def _infer(self, X, tid, S, net=None):
        net = self.net_ if net is None else net
        net.eval()
        mu, sg = [], []
        with torch.no_grad():
            for a in range(0, len(X), 4096):
                m, s = net(torch.as_tensor(X[a:a + 4096], dtype=torch.float32), torch.as_tensor(tid[a:a + 4096]),
                           torch.as_tensor(S[a:a + 4096], dtype=torch.float32))
                mu.append(m.numpy().astype(float))
                sg.append(s.numpy().astype(float))
        return (np.concatenate(mu), np.concatenate(sg)) if mu else (np.zeros(0), np.zeros(0))

    def fit(self, returns, as_of, market=None):
        """Huấn luyện chỉ với dữ liệu <= `as_of`."""
        state = market_state(returns.iloc[:position_of(returns.index, as_of) + 1], market,
                             **({"extra": self.state_extra} if self.state_extra else {})).to_numpy(float)
        P = prepare(returns, as_of, self.L, self.H, self.val_frac, state, target=self.target, shift=self.shift)
        base_rows = np.unique(P.s[P.tr])
        self.s_mean_ = state[base_rows].mean(0)
        self.s_std_ = np.maximum(state[base_rows].std(0), 1e-8)
        S = ((state[P.s] - self.s_mean_) / self.s_std_).astype(np.float32)
        was = torch.are_deterministic_algorithms_enabled()
        threads = torch.get_num_threads()
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(4)
        try:
            fits = [self._fit_member(P, S, state.shape[1], sd) for sd in self.seeds]
        finally:
            torch.use_deterministic_algorithms(was)
            torch.set_num_threads(threads)
        self.members_, self.member_seeds_ = [f[0] for f in fits], list(self.seeds)
        self.net_ = self.members_[0]
        self.nll_history_, self.es_history_, self.best_epoch_ = fits[0][1:4]
        mu_all = fits[0][4] if len(fits) == 1 else np.mean([f[4] for f in fits], axis=0)
        self.omega_, self.skill_, self.skill_raw_ = oos_stats(P, mu_all, self.H)
        self.tickers_, self.scale_ = P.tickers, P.scale
        return self

    def _fit_member(self, P, S, n_state, seed):
        """Một thành viên (đã bật chế độ tất định ở `fit`): (mạng, nll mỗi epoch, es mỗi epoch, epoch tốt nhất, μ chuẩn hoá mọi mẫu)."""
        N, tr = len(P.tickers), P.tr
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            net = HyperNet(N, self.hidden, self.emb_dim, self.hyper_hidden, n_state=n_state, dropout=self.dropout)
            n_par = sum(p.numel() for p in net.parameters())
            if n_par > self.max_params:
                raise ValueError(f"B4 có {n_par} tham số > max_params={self.max_params}")
            X = torch.as_tensor(P.X[tr], dtype=torch.float32)
            y = torch.as_tensor(P.y[tr], dtype=torch.float32)
            tid = torch.as_tensor(P.i[tr])
            St = torch.as_tensor(S[tr])
            opt = (torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay) if self.weight_decay > 0
                   else torch.optim.Adam(net.parameters(), lr=self.lr))
            gen = torch.Generator().manual_seed(seed)
            nll_hist, es_hist = [], []
            best, best_ep, best_sd, wait = -np.inf, 0, None, 0
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(len(y), generator=gen)
                tot = 0.0
                for a in range(0, len(y), BATCH):
                    idx = perm[a:a + BATCH]
                    mu, sg = net(X[idx], tid[idx], St[idx])
                    loss = gaussian_nll(mu, sg, y[idx])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), CLIP_NORM)
                    opt.step()
                    tot += loss.item() * len(idx)
                nll_hist.append(tot / len(y))
                mu_es = np.zeros(len(P.y))
                mu_es[P.es] = self._infer(P.X[P.es], P.i[P.es], S[P.es], net)[0]
                es_hist.append(es_skill(P, mu_es, self.H))
                if best_sd is None or es_hist[-1] > best:
                    best, best_ep, wait = es_hist[-1], len(es_hist) - 1, 0
                    best_sd = {k: x.clone() for k, x in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            net.load_state_dict(best_sd)
            return net, nll_hist, es_hist, best_ep, self._infer(P.X, P.i, S, net)[0]

    def predict(self, returns, as_of, market=None):
        """Dự báo views tại `as_of` (chỉ dùng dữ liệu <= `as_of`)."""
        excess = getattr(self, "target", "raw") == "excess"
        Xs, valid, _, p, tid = predict_inputs(returns, as_of, self.tickers_, self.L, self.scale_, excess)
        n = len(Xs)
        mus, sgs = {}, []
        mu, sg = np.zeros(n), np.full(n, np.inf)
        if valid.any():
            known = [t for t in self.tickers_ if t in returns.columns]
            ex = getattr(self, "state_extra", ())
            s = market_state(returns[known].iloc[:p + 1], market, rows=[p], **({"extra": ex} if ex else {})).to_numpy(float)[p]
            s = np.where(np.isfinite(s), (s - self.s_mean_) / self.s_std_, 0.0)
            idx = np.nonzero(valid)[0]
            f = self.scale_[tid[idx]] * np.sqrt(self.H)
            for sd, net in zip(getattr(self, "member_seeds_", [self.seed]), getattr(self, "members_", [self.net_]), strict=True):
                m, g = self._infer(Xs[idx], tid[idx], np.tile(s, (len(idx), 1)), net)
                mus[sd] = np.zeros(n)
                mus[sd][idx] = m * f
                sgs.append(g * f)
            mu[idx], sg[idx] = ensemble_mean(mus)[idx], (sgs[0] if len(sgs) == 1 else np.mean(sgs, axis=0))
        omega_oos = align(tid, self.omega_, np.inf)
        omega = {"oos": omega_oos, "sigma": sg ** 2, "mean": 0.5 * (omega_oos + sg ** 2)}[self.omega_source]
        skill = align(tid, self.skill_, 0.0)
        kept = valid & (skill > 0)
        return ViewSet(self.name, as_date(as_of), list(returns.columns), np.where(kept, mu, 0.0),
                       np.where(kept, np.maximum(omega, 1e-12), np.inf), skill, kept,
                       np.where(kept, sg, np.inf), skill_raw=align(tid, self.skill_raw_, np.nan), q_raw=np.where(valid, mu, np.nan),
                       q_members={sd: np.where(valid, m, np.nan) for sd, m in mus.items()}, relative=excess)
