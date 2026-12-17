"""Chạy: PYTHONPATH=. DUCKDB_PATH=<bản sao DB> python scripts/run_fit_diagnostic.py (fit thật B3, B4 tại 3 mốc, seed models.seed).
Chẩn đoán over/underfitting B3, B4: skill/IC/hit trên 3 khúc thời gian (train / early-stopping / ước lượng ngoài mẫu)."""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.db import engine, repository
from app.models.hypernet_lstm import HypernetLSTMViews, market_state
from app.models.views import LSTMViews, lstm_predict, position_of, prepare

conn = engine.get_conn()
latest = conn.execute("SELECT max(date) FROM market.prices_daily").fetchone()[0]
def seg_metrics(P, mu, seg, H):
    m = seg & np.isfinite(P.base[P.i])
    y, f = P.y[m], mu[m]
    b = P.base[P.i[m]] / (P.scale[P.i[m]] * np.sqrt(H))
    return {"n": int(m.sum()), "skill": float(1 - np.mean((f - y) ** 2) / np.mean((y - b) ** 2)),
            "ic": float(spearmanr(f, y).correlation), "hit": float(np.mean(np.sign(f) == np.sign(y))),
            "pred_sd": float(np.std(f)), "y_sd": float(np.std(y))}
out = []
for as_of in [pd.Timestamp("2021-12-31"), pd.Timestamp("2023-12-29"), pd.Timestamp(latest)]:
    px = repository.load_panel(as_of, conn=conn); ret = repository.load_returns(as_of, conn=conn)
    idx = repository.load_index(as_of, conn=conn).astype(float)
    mem = set(repository.load_members(as_of, conn=conn)) or set(px.columns)
    uni = [c for c in px.columns if c in mem and pd.notna(px[c].iloc[-1]) and c in ret.columns]
    r = ret[uni]
    for cls in (LSTMViews, HypernetLSTMViews):
        t0 = time.perf_counter(); m = cls(); m.fit(r, as_of, idx)
        if cls is LSTMViews:
            P = prepare(r, as_of, m.L, m.H, m.val_frac); mu = lstm_predict(m.params_, P.X); loss = m.loss_history_
        else:
            st = market_state(r.iloc[:position_of(r.index, as_of) + 1], idx).to_numpy(float)
            P = prepare(r, as_of, m.L, m.H, m.val_frac, st)
            S = ((st[P.s] - m.s_mean_) / m.s_std_).astype(np.float32)
            mu = m._infer(P.X, P.i, S)[0]; loss = m.nll_history_
        rec = {"as_of": str(as_of.date()), "model": m.__class__.__name__, "sec": round(time.perf_counter() - t0, 1),
               "epochs_run": len(m.es_history_), "best_epoch": int(m.best_epoch_),
               "train_loss_first_last": [round(float(loss[0]), 4), round(float(loss[-1]), 4)],
               "es_skill_curve": [round(float(x), 4) for x in m.es_history_],
               "kept": int((m.skill_ > 0).sum()), "n_tickers": len(uni)}
        for name, seg in (("train", P.tr), ("es", P.es), ("oos", P.va)):
            rec[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in seg_metrics(P, mu, seg, m.H).items()}
        print(json.dumps(rec, ensure_ascii=False), flush=True); out.append(rec)
with open("reports/tables/fit_diagnostic.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
