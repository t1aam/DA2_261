"""Thử w_mkt suy ngược từ VN30 (W1) và "rủi ro riêng thấp" (V1 nhận định, V2 sàng lọc). Không sửa app/: thay `build_inputs` trong
tiến trình này. Chạy trên BẢN SAO CSDL:

    DSS_UNIVERSE=historical DUCKDB_PATH=runs/p23/p23.duckdb PYTHONPATH=. python scripts/run_p23_weights_lowidio.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from app.backtest import backtest as BT
from app.backtest import stats as ST
from app.backtest.experiments import load_views, replay_class
from app.config import load_settings
from app.db import engine
from app.dss.types import ViewSet
from app.models import strategies as S
from app.models import views as VW

END, B3_RUN, B4_RUN = "2026-11-23", "p22b_20261210_0055", "p22p_20261210_0126"
OOS = pd.Timestamp("2022-01-01")
OUT = Path("runs/p23")
VG = {"VIC", "VHM", "VRE", "VPL"}
WIN, N_LOW, N_BUF, BETA_WIN, IDIO_WIN = 60, 15, 20, 120, 60
_build = S.build_inputs


def implied_weights(returns, index_close, members_on, tickers, win=WIN):
    """Tỷ trọng VN30 (Series theo `tickers`) suy ngược từ chỉ số: NNLS r_VN30,s ≈ Σ_i a_i·(P_i,s−1/P_i,t)·(I_t/I_s−1)·r_i,s trên `win`
    phiên cuối (số cổ phiếu tính chỉ số không đổi); mã chỉ có mặt ở những ngày thuộc rổ. Chỉ dùng dữ liệu đã cắt ≤ t."""
    R = returns.tail(win)
    cum = R.fillna(0.0)[::-1].cumsum()[::-1]
    x = pd.Series(index_close, dtype=float).reindex(returns.index).ffill()
    y = (x / x.shift(1) - 1).loc[R.index].fillna(0.0).to_numpy()
    lead = (x.iloc[-1] / x.shift(1)).loc[R.index].to_numpy()
    A = np.expm1(R.fillna(0.0)).to_numpy() * np.exp(-cum.to_numpy()) * lead[:, None]
    act = np.array([[c in members_on(d) for c in R.columns] for d in R.index]) & R.notna().to_numpy()
    A = np.where(act, A, 0.0)
    use = np.array([c in set(tickers) for c in R.columns]) | act.any(0)
    a, _ = nnls(A[:, use], y)
    return pd.Series(a, index=R.columns[use]).reindex(tickers).fillna(0.0)


def idio_vol(returns, index_close):
    """Ma trận rủi ro riêng: độ lệch chuẩn IDIO_WIN phiên của phần dư sau beta cuốn chiếu BETA_WIN phiên với VN30."""
    m = np.log(pd.Series(index_close, dtype=float)).diff().reindex(returns.index)
    b = returns.rolling(BETA_WIN).cov(m).div(m.rolling(BETA_WIN).var(), axis=0)
    return returns.sub(b.mul(m, axis=0)).rolling(IDIO_WIN).std()


def make_build(weights, screen, drop, members_on):
    """Hàm thay `build_inputs` của một nhánh (có trạng thái cho vùng đệm của sàng lọc)."""
    held = []

    def build(returns, index_close, caps, tickers, allowed, settings, est_start=None):
        allowed = set(allowed) - set(drop)
        if screen:
            iv = idio_vol(returns.tail(BETA_WIN + IDIO_WIN + 5), index_close).iloc[-1]
            rk = iv.reindex(sorted(allowed)).dropna().rank().sort_values()
            keep = [c for c in held if c in rk.index and rk[c] <= N_BUF][:N_LOW]
            keep += [c for c in rk.index if c not in keep][:N_LOW - len(keep)]
            held[:] = keep
            allowed = set(keep)
        inp = _build(returns, index_close, caps, tickers, allowed, settings, est_start)
        if weights == "implied" and inp.ok.any():
            w = np.where(inp.ok, implied_weights(returns, index_close, members_on, list(tickers)).to_numpy(), 0.0)
            if w.sum() > 0:
                inp.w_mkt, inp.cap_basis = w / w.sum(), "implied"
                inp.pi = inp.lam_mkt * inp.Sigma @ inp.w_mkt
        return inp
    return build


class LowIdioViews:
    """Nhận định tương đối từ hạng rủi ro riêng: ŷ_chuẩn hoá = β·z, β OLS trên khúc tr+es; ω, S_i, cổng như B3 (`views.oos_stats`)."""
    gate = None

    def __init__(self):
        c = load_settings()
        self.L, self.H, self.vf = c["portfolio"]["lookback_l"], c["portfolio"]["rebalance_every_h"], c["models"]["b3"]["val_frac"]
        self.target, self.shift, _ = VW.view_options()

    @staticmethod
    def _z(returns, market):
        rk = (-idio_vol(returns, market["VN30"])).rank(axis=1)
        return rk.sub(rk.mean(axis=1), axis=0).div(rk.std(axis=1), axis=0)

    def fit(self, returns, as_of, market=None):
        P = VW.prepare(returns, as_of, self.L, self.H, self.vf, target=self.target, shift=self.shift)
        z = np.nan_to_num(self._z(returns.iloc[:P.p + 1], market).to_numpy()[P.s, P.i])
        m = P.tr | P.es
        self.beta_ = float(z[m] @ P.y[m] / (z[m] @ z[m]))
        self.omega_, self.skill_, self.skill_raw_ = VW.oos_stats(P, self.beta_ * z, self.H, model_gate=self.gate)
        self.tickers_, self.scale_ = P.tickers, P.scale
        return self

    def predict(self, returns, as_of, market=None):
        p = VW.position_of(returns.index, as_of)
        z = self._z(returns.iloc[max(0, p - BETA_WIN - IDIO_WIN - 5):p + 1], market).iloc[-1]
        ix = pd.Series(range(len(self.tickers_)), index=self.tickers_).reindex(returns.columns).fillna(-1).to_numpy(int)
        g = lambda a, d: np.where(ix >= 0, np.asarray(a)[np.maximum(ix, 0)], d)
        mu = self.beta_ * z.to_numpy() * g(self.scale_, np.nan) * np.sqrt(self.H)
        skill = g(self.skill_, 0.0)
        kept = np.isfinite(mu) & (skill > 0)
        return ViewSet("B3", pd.Timestamp(as_of).date(), list(returns.columns), np.where(kept, mu, 0.0),
                       np.where(kept, g(self.omega_, np.inf), np.inf), skill, kept, skill_raw=g(self.skill_raw_, np.nan),
                       q_raw=mu, relative=True)


class LowIdioViewsNoGate(LowIdioViews):
    gate = False


def sharpe(r):
    return float(r.mean() / r.std() * np.sqrt(252))


def main():
    s = load_settings()
    assert s["backtest"]["universe"] == "historical", "cần DSS_UNIVERSE=historical"
    assert "p23" in str(engine.db_path()), "cần DUCKDB_PATH trỏ tới bản sao runs/p23"
    conn = engine.get_conn()
    mh = conn.execute("SELECT ticker, valid_from, valid_to FROM market.vn30_membership_hist").df()
    seg = [(pd.Timestamp(a), pd.Timestamp(b) if pd.notna(b) else pd.Timestamp.max, set(g["ticker"]))
           for (a, b), g in mh.groupby(["valid_from", "valid_to"], dropna=False)]
    members_on = lambda d: next((t for a, b, t in seg if a <= d <= b), set())
    tau = s["portfolio"]["tau_bl"]
    rep = {m: replay_class(m, load_views(conn, run, m), tau=tau) for m, run in (("B3", B3_RUN), ("B4", B4_RUN))}
    b4, v1 = ({"B4": rep["B4"]}, ["B4", "R_B4"]), ({"B3": LowIdioViews}, ["B3", "R"])
    arms = {"CTL_B3": (({"B3": rep["B3"]}, ["B3", "R"]), "cap", False), "CTL_B4": (b4, "cap", False),
            "A1": (b4, "implied", False), "A2": (v1, "implied", False), "A3": (b4, "implied", True),
            "A4": (v1, "cap", False), "A5": (b4, "cap", True),
            "A2n": (({"B3": LowIdioViewsNoGate}, ["B3", "R"]), "implied", False)}
    rows, navs = [], {}
    for drop in ((), VG):
        for name, ((models, strat), weights, screen) in arms.items():
            if drop and name == "A2n":
                continue
            key = name + ("_noVG" if drop else "")
            S.build_inputs = make_build(weights, screen, drop, members_on)
            t0 = time.time()
            r = BT.run_backtest(models, strategies=strat, settings=s, run_id=f"p23_{key}", conn=conn, end=END)
            S.build_inputs = _build
            kept = conn.execute("SELECT COUNT(DISTINCT rebalance_date) FROM model.views WHERE run_id = ? AND kept", [r.run_id]).fetchone()[0]
            for st, layer in zip(strat, ("BL", "LUAT"), strict=True):
                x = r.nav[st].pct_change().dropna()
                navs[key, layer] = x
                rows.append({"arm": key, "layer": layer, "full": sharpe(x), "IS": sharpe(x[x.index < OOS]), "OOS": sharpe(x[x.index >= OOS]),
                             "mdd": r.metrics[st]["performance"]["mdd"], "ret": r.metrics[st]["performance"]["ann_return"],
                             "turnover": (r.metrics[st]["performance"] | r.metrics[st]["extended"])["turnover_annual"], "viol": r.metrics[st]["operations"]["hard_violations"],
                             "moc_co_view": kept})
            print(key, f"{time.time() - t0:.0f}s", [(q["layer"], round(q["full"], 3), round(q["OOS"], 3), round(q["mdd"], 3)) for q in rows[-2:]], flush=True)
    df = pd.DataFrame(rows)
    for lay in ("BL", "LUAT"):
        for a in ("A1", "A2", "A3", "A4", "A5", "A2n"):
            p = ST.sharpe_diff_boot(navs[a, lay].to_numpy(), navs["CTL_B3", lay].to_numpy(), M=4999, seed=20261114)
            df.loc[(df.arm == a) & (df.layer == lay), ["delta", "p"]] = p["delta"] * np.sqrt(252), p["p"]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "p23_results.csv", index=False)
    pd.concat({f"{a}|{b}": x for (a, b), x in navs.items()}, axis=1).to_csv(OUT / "p23_returns.csv")
    print(df.round(3).to_string())
    print(json.dumps({"end": END, "rows": len(df)}))


if __name__ == "__main__":
    main()
