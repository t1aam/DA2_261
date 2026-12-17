"""Biến thể view thử nghiệm: nhãn xếp hạng chéo, thêm đặc trưng, điều chuẩn, và hai mốc so sánh rẻ.

Cùng giao diện với `LSTMViews`: `fit(returns, as_of, market)` / `predict(returns, as_of, market) -> ViewSet`, nên có thể cắm vào
`run_backtest` sau này. Không đổi hành vi `views.py` (chỉ import hàm dùng chung).

Quy ước (giống `views.py` trừ chỗ ghi rõ):
- Chỉ dùng dòng có ngày ≤ as_of; mẫu tại vị trí s có nhãn = tổng lợi suất log H phiên s+1..s+H, giữ khi s + H ≤ `label_cutoff`
  (embargo H); ba khúc huấn luyện / early stopping / ước lượng ω, S_i có purge H (`views._split`).
- Đặc trưng tại (t, mã) chỉ dùng dòng ≤ t (cửa sổ cuộn kết thúc ở t): ret = r_t; rv20 = độ lệch chuẩn 20 phiên; vol = log(1+V_t) −
  log(1+TB 20 phiên của V); rel = r_t − lợi suất log VN30-Index; mom20/mom5 = tổng lợi suất 20/5 phiên. Chuẩn hoá theo đặc trưng
  (trung bình, độ lệch chuẩn gộp mọi mã) chỉ trên khúc huấn luyện, cắt ±X_CLIP.
- target='raw': học nhãn chuẩn hoá (y − ȳ_tr)/sd_tr, q = ȳ_tr + sd_tr·ẑ. target='rank': học hạng chéo của nhãn tại cùng ngày (đều trên
  (−√3, √3), phương sai ≈ 1); điểm ŝ là view TƯƠNG ĐỐI, đổi sang lợi suất H phiên bằng q = ȳ_tr + κ·ŝ với
  κ = sd(nhãn trừ TB chéo, khúc ES) · max(IC_ES, IC_FLOOR) / sd(ŝ, khúc ES) (quy tắc "α = IC × σ × điểm"): sàn IC dương để hiệu
  chỉnh không bao giờ đảo dấu tín hiệu. IC Spearman, chênh lệch tercile và hit tương đối không phụ thuộc κ.
- Early stopping (mô hình nơ-ron) và chọn α (ridge) theo IC Spearman trung bình theo ngày trên khúc ES.
- ω_i, S_i: `views.oos_stats` trên khúc cuối (va) với q ở đơn vị gốc; mã chưa học khi fit có S_i = 0 (không giữ view).
"""
import numpy as np
import pandas as pd

from app.config import load_settings
from app.dss.types import ViewSet
from app.models.views import (
    MIN_TRAIN,
    MIN_VAL,
    X_CLIP,
    Prepared,
    _split,
    align,
    as_date,
    label_cutoff,
    oos_stats,
    position_of,
)

FEATURES = ("ret", "rv20", "vol", "rel", "mom20")
WIN = 20
MIN_CS = 5
IC_FLOOR = 0.02
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def build_features(returns, market, volume, names):
    """returns (T,N) đã cắt ≤ as_of -> mảng (T,N,K) đặc trưng thô theo `names`; giá trị tại dòng t chỉ dùng dòng ≤ t."""
    R = returns.astype(float)
    out = []
    for f in names:
        if f == "ret":
            x = R
        elif f == "rv20":
            x = R.rolling(WIN, min_periods=WIN).std()
        elif f == "mom20":
            x = R.rolling(WIN, min_periods=WIN).sum()
        elif f == "mom5":
            x = R.rolling(5, min_periods=5).sum()
        elif f == "rel":
            if market is None or "VN30" not in market:
                raise ValueError("đặc trưng 'rel' cần market['VN30'] (mức đóng cửa chỉ số)")
            m = np.log(market["VN30"].astype(float)).diff().reindex(R.index)
            x = R.sub(m, axis=0)
        elif f == "vol":
            if volume is None:
                raise ValueError("đặc trưng 'vol' cần bảng khối lượng")
            V = volume.reindex(index=R.index, columns=R.columns).astype(float)
            x = np.log1p(V) - np.log1p(V.rolling(WIN, min_periods=WIN).mean())
        else:
            raise ValueError(f"đặc trưng lạ: {f}")
        out.append(x.to_numpy(float))
    return np.stack(out, axis=-1)


def make_samples_v2(F, R, L, H, e_max):
    """F (T,N,K), R (T,N) -> (s, i, X (n,L,K) float32, y (n,)): cửa sổ đặc trưng kết thúc ở s, nhãn = tổng R[s+1..s+H] với
    s + H ≤ e_max. Bỏ mẫu có NaN."""
    K = F.shape[2]
    n_s = e_max - H - (L - 1) + 1
    if n_s <= 0:
        z = np.zeros(0, dtype=int)
        return z, z, np.zeros((0, L, K), np.float32), np.zeros(0)
    win = np.lib.stride_tricks.sliding_window_view(F[:e_max - H + 1], L, axis=0)
    lab = np.lib.stride_tricks.sliding_window_view(R[L:e_max + 1], H, axis=0).sum(-1)
    ok = np.isfinite(win).all((-1, -2)) & np.isfinite(lab)
    k, i = np.nonzero(ok)
    return k + (L - 1), i, win[k, i].transpose(0, 2, 1).astype(np.float32), lab[k, i]


def cs_rank(s, y, min_n=MIN_CS):
    """Hạng chéo của y trong từng ngày s (hoà -> hạng trung bình), đổi sang ((hạng − 0,5)/n − 0,5)·√12; NaN nếu ngày có < min_n mẫu."""
    df = pd.DataFrame({"s": s, "y": y})
    g = df.groupby("s")["y"]
    n = g.transform("size").to_numpy(float)
    u = ((g.rank(method="average").to_numpy(float) - 0.5) / n - 0.5) * np.sqrt(12.0)
    return np.where(n >= min_n, u, np.nan)


def date_ic(s, a, b, min_n=3):
    """IC Spearman theo từng ngày s giữa a và b -> Series (index = ngày); bỏ ngày < min_n mẫu hoặc hằng."""
    df = pd.DataFrame({"s": s, "a": a, "b": b})
    g = df.groupby("s")
    ra, rb = g["a"].rank().to_numpy(float), g["b"].rank().to_numpy(float)
    d = pd.DataFrame({"s": s, "ra": ra, "rb": rb})
    gd = d.groupby("s")
    d["ra"] -= gd["ra"].transform("mean")
    d["rb"] -= gd["rb"].transform("mean")
    agg = d.assign(ab=d.ra * d.rb, aa=d.ra ** 2, bb=d.rb ** 2).groupby("s")[["ab", "aa", "bb"]].sum()
    n = gd.size()
    ok = (n >= min_n) & (agg.aa > 1e-12) & (agg.bb > 1e-12)
    return (agg.ab / np.sqrt(agg.aa * agg.bb))[ok]


def mean_date_ic(s, a, b):
    """Trung bình IC theo ngày (−inf nếu không xác định)."""
    ic = date_ic(s, a, b)
    return float(ic.mean()) if len(ic) else -np.inf


def _upto(df, as_of):
    return None if df is None else df.loc[:pd.Timestamp(as_of)]


class _V2Base:
    """Phần chung: chuẩn bị dữ liệu, hiệu chỉnh điểm -> q, ω/S_i, predict. Lớp con cài `_train(D)` và `_score(X)`."""

    name = "V2"

    def __init__(self, target, features, lookback, horizon, val_frac, seed, volume):
        cfg = load_settings()
        if target not in ("raw", "rank"):
            raise ValueError("target ∈ {'raw','rank'}")
        self.target, self.features = target, tuple(features)
        self.L = lookback
        self.H = cfg["portfolio"]["rebalance_every_h"] if horizon is None else horizon
        self.val_frac = cfg["models"]["b3"]["val_frac"] if val_frac is None else val_frac
        self.seed = cfg["models"]["seed"] if seed is None else seed
        self.volume = volume
        self.es_history_, self.best_epoch_ = [], 0

    def _vol(self, ret, as_of):
        if "vol" not in self.features:
            return None
        if self.volume is None:
            from app.db import repository
            return repository.load_panel(as_of, "volume", tickers=list(ret.columns))
        return _upto(self.volume, as_of)

    def _feats(self, returns, as_of, market):
        p = position_of(returns.index, as_of)
        ret = returns.iloc[:p + 1]
        return p, ret, build_features(ret, _upto(market, as_of), self._vol(ret, as_of), self.features)

    def _standardize(self, X):
        return np.clip((X - self.f_mu_) / self.f_sd_, -X_CLIP, X_CLIP).astype(np.float32)

    def fit(self, returns, as_of, market=None):
        """Huấn luyện chỉ với dữ liệu ≤ `as_of`."""
        p, ret, F = self._feats(returns, as_of, market)
        s, i, X, y = make_samples_v2(F, ret.to_numpy(float), self.L, self.H, label_cutoff(ret.index, as_of, self.H))
        if self.target == "rank":
            z = cs_rank(s, y)
            ok = np.isfinite(z)
            s, i, X, y, z = s[ok], i[ok], X[ok], y[ok], z[ok]
        if len(s) < MIN_TRAIN:
            raise ValueError(f"quá ít mẫu hợp lệ ({len(s)} < {MIN_TRAIN})")
        tr, es, va = _split(s, self.H, self.val_frac)
        if tr.sum() < MIN_TRAIN or es.sum() < MIN_VAL or va.sum() < MIN_VAL:
            raise ValueError("quá ít mẫu huấn luyện/early stopping/ước lượng sau khi tách khúc")
        self.f_mu_ = X[tr].mean((0, 1))
        sd = X[tr].std((0, 1))
        self.f_sd_ = np.where(sd > 1e-12, sd, 1.0)
        Xs = self._standardize(X)
        self.y_mu_, self.y_sd_ = float(y[tr].mean()), float(y[tr].std())
        if self.target == "raw":
            z = (y - self.y_mu_) / self.y_sd_
        self._train({"s": s, "X": Xs, "z": z, "tr": tr, "es": es})
        sc = self._score(Xs)
        if self.target == "raw":
            self.a_, self.b_ = self.y_mu_, self.y_sd_
        else:
            y_dm = y - pd.Series(y).groupby(s).transform("mean").to_numpy()
            sd_sc = float(np.std(sc[es]))
            ic_es = mean_date_ic(s[es], sc[es], y[es])
            self.ic_es_ = ic_es
            self.a_ = self.y_mu_
            self.b_ = float(np.std(y_dm[es])) * max(ic_es, IC_FLOOR) / sd_sc if sd_sc > 0 else 0.0
        N = ret.shape[1]
        base = np.full(N, np.nan)
        for j in np.unique(i[tr]):
            base[j] = y[tr & (i == j)].mean()
        P = Prepared(list(ret.columns), p, None, np.full(N, 1.0 / np.sqrt(self.H)), s, i, None, y, tr, es, va, base)
        self.omega_, self.skill_, _ = oos_stats(P, self.a_ + self.b_ * sc, self.H)
        self.tickers_ = list(ret.columns)
        return self

    def predict(self, returns, as_of, market=None):
        """Dự báo views tại `as_of` (chỉ dùng dữ liệu ≤ `as_of`)."""
        p, ret, F = self._feats(returns, as_of, market)
        M = ret.shape[1]
        mu, valid = np.zeros(M), np.zeros(M, bool)
        if p + 1 >= self.L:
            W = F[p - self.L + 1:p + 1].transpose(1, 0, 2)
            valid = np.isfinite(W).all((1, 2))
            if valid.any():
                mu[valid] = self.a_ + self.b_ * self._score(self._standardize(W[valid]))
        pos = {t: k for k, t in enumerate(self.tickers_)}
        idx = np.array([pos.get(t, -1) for t in ret.columns], dtype=int)
        valid &= idx >= 0
        skill = align(idx, self.skill_, 0.0)
        kept = valid & (skill > 0)
        return ViewSet(self.name, as_date(as_of), list(ret.columns), np.where(kept, mu, 0.0),
                       np.where(kept, align(idx, self.omega_, np.inf), np.inf), skill, kept)


def _make_net(K, hidden, dropout):
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(K, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):
            h = self.lstm(x)[0][:, -1]
            return self.out(self.drop(h)).squeeze(-1)

    return Net()


class LSTMViewsV2(_V2Base):
    """LSTM (torch) dùng chung mọi mã, đầu vào K đặc trưng × L phiên; AdamW (weight decay), dropout, early stopping theo IC khúc ES,
    trung bình dự báo của `n_seeds` mạng (seed, seed+1, ...)."""

    name = "V2_LSTM"

    def __init__(self, target="rank", features=FEATURES, hidden=16, lr=0.003, epochs=20, patience=4, weight_decay=0.0,
                 dropout=0.0, n_seeds=1, lookback=20, horizon=None, val_frac=None, seed=None, volume=None, batch=256):
        super().__init__(target, features, lookback, horizon, val_frac, seed, volume)
        self.hidden, self.lr, self.epochs, self.patience = hidden, lr, epochs, patience
        self.weight_decay, self.dropout, self.n_seeds, self.batch = weight_decay, dropout, n_seeds, batch

    def _train(self, D):
        import torch
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            X = torch.from_numpy(D["X"])
            z = torch.from_numpy(D["z"].astype(np.float32))
            tr = np.nonzero(D["tr"])[0]
            es = D["es"]
            self.nets_, self.es_history_, self.best_epochs_ = [], [], []
            for k in range(self.n_seeds):
                with torch.random.fork_rng():
                    torch.manual_seed(self.seed + k)
                    net = _make_net(X.shape[2], self.hidden, self.dropout)
                    opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
                    gen = torch.Generator().manual_seed(self.seed + k)
                    hist, best, best_ep, best_sd, wait = [], -np.inf, 0, None, 0
                    for _ in range(self.epochs):
                        net.train()
                        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
                        for a in range(0, len(perm), self.batch):
                            b = torch.from_numpy(perm[a:a + self.batch])
                            loss = torch.mean((net(X[b]) - z[b]) ** 2)
                            opt.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                            opt.step()
                        hist.append(mean_date_ic(D["s"][es], self._net_score(net, X[es]), D["z"][es]))
                        if best_sd is None or hist[-1] > best:
                            best, best_ep, wait = hist[-1], len(hist) - 1, 0
                            best_sd = {n: v.detach().clone() for n, v in net.state_dict().items()}
                        else:
                            wait += 1
                            if wait >= self.patience:
                                break
                    net.load_state_dict(best_sd)
                    net.eval()
                self.nets_.append(net)
                self.es_history_.append(hist)
                self.best_epochs_.append(best_ep)
            self.best_epoch_ = float(np.mean(self.best_epochs_))
        finally:
            torch.set_num_threads(threads)

    @staticmethod
    def _net_score(net, X, chunk=8192):
        import torch
        was = net.training
        net.eval()
        with torch.no_grad():
            out = np.concatenate([net(X[a:a + chunk]).numpy() for a in range(0, len(X), chunk)]) if len(X) else np.zeros(0)
        net.train(was)
        return out.astype(float)

    def _score(self, X):
        import torch
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return np.mean([self._net_score(n, Xt) for n in self.nets_], axis=0)


class RidgeViews(_V2Base):
    """Ridge đóng (không gradient) trên K đặc trưng × L phiên (mặc định L = 1: đặc trưng tại t); α chọn theo IC khúc ES trong
    RIDGE_ALPHAS·n_tr, huấn luyện chỉ trên khúc huấn luyện."""

    name = "V2_RIDGE"

    def __init__(self, target="rank", features=FEATURES, lookback=1, horizon=None, val_frac=None, seed=None, volume=None,
                 alphas=RIDGE_ALPHAS):
        super().__init__(target, features, lookback, horizon, val_frac, seed, volume)
        self.alphas = tuple(alphas)

    def _train(self, D):
        X = D["X"].reshape(len(D["X"]), -1).astype(float)
        Xt, zt = X[D["tr"]], D["z"][D["tr"]]
        mx, mz = Xt.mean(0), zt.mean()
        A, c = (Xt - mx).T @ (Xt - mx), (Xt - mx).T @ (zt - mz)
        best = None
        self.es_history_ = []
        for al in self.alphas:
            w = np.linalg.solve(A + al * len(zt) * np.eye(len(A)), c)
            ic = mean_date_ic(D["s"][D["es"]], X[D["es"]] @ w, D["z"][D["es"]])
            self.es_history_.append(ic)
            if best is None or ic > best[0]:
                best = (ic, al, w)
        _, self.alpha_, self.w_ = best
        self.mx_, self.mz_ = mx, mz

    def _score(self, X):
        return (X.reshape(len(X), -1).astype(float) - self.mx_) @ self.w_ + self.mz_


SIGNALS = {"mom20": ("mom20", 1.0), "rev20": ("mom20", -1.0), "rev5": ("mom5", -1.0)}


class SignalViews(_V2Base):
    """Tín hiệu trơn không học: mom20 = tổng lợi suất 20 phiên; rev20 = −mom20; rev5 = −tổng 5 phiên. View tương đối (target rank);
    `fit` chỉ ước lượng κ (khúc ES) và ω, S_i (khúc va)."""

    name = "V2_SIGNAL"

    def __init__(self, kind="mom20", horizon=None, val_frac=None, seed=None):
        feat, self.sign = SIGNALS[kind]
        self.kind = kind
        super().__init__("rank", (feat,), 1, horizon, val_frac, seed, None)

    def _train(self, D):
        pass

    def _score(self, X):
        return self.sign * X[:, -1, 0].astype(float)
