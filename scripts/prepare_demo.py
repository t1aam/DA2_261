"""Chuẩn bị nhận định cho giao diện demo: fit B3 và B4 trên toàn bộ dữ liệu tới ngày mới nhất, ghi `model.views`
với run_id = live_<ngày> (UI đọc bộ live_* mới nhất). Job dài (vài phút; B3 NumPy ~40 s, B4 ~15 s trên dữ liệu thật).

    PYTHONPATH=. DUCKDB_PATH=data/ui_dev_copy.duckdb python scripts/prepare_demo.py
    PYTHONPATH=. caffeinate -is python scripts/prepare_demo.py     # DB thật, sau khi backtest xong (khoá ghi)
"""
import json
import time

import numpy as np
import pandas as pd

from app.config import load_settings
from app.db import engine, repository
from app.dss.session import git_commit
from app.models.hypernet_lstm import HypernetLSTMViews
from app.models.views import LSTMViews


def prepare(conn=None, models=(LSTMViews, HypernetLSTMViews)):
    """Fit từng mô hình ở ngày giá mới nhất, ghi model.views dưới live_<ngày>; trả run_id."""
    conn = conn or engine.get_conn()
    as_of = conn.execute("SELECT max(date) FROM market.prices_daily").fetchone()[0]
    if as_of is None:
        raise ValueError("DB chưa có giá")
    day = pd.Timestamp(as_of)
    px = repository.load_panel(day, conn=conn)
    returns = repository.load_returns(day, conn=conn)
    idx = repository.load_model_market(day, conn=conn)
    members = set(repository.load_members(day, conn=conn)) or set(px.columns)
    universe = [c for c in px.columns if c in members and pd.notna(px[c].iloc[-1]) and c in returns.columns]
    ret_u, mkt = returns[universe], idx.astype(float)
    seed = load_settings()["models"]["seed"]
    run_id, rows, info = f"live_{day.date()}", [], {}
    for cls in models:
        t0 = time.perf_counter()
        m = cls()
        m.fit(ret_u, day, mkt)
        v = m.predict(ret_u, day, mkt)
        info[v.model] = {"seconds": round(time.perf_counter() - t0, 1), "kept": int(v.kept.sum()), "n": len(v.tickers)}
        rows += [{"run_id": run_id, "rebalance_date": day.date(), "ticker": t, "q": float(v.q[j]),
                  "omega": float(v.omega[j]) if pd.notna(v.omega[j]) and v.omega[j] != float("inf") else None,
                  "skill": float(v.skill[j]), "kept": bool(v.kept[j]), "model": v.model,
                   "q_raw": None if v.q_raw is None or not np.isfinite(v.q_raw[j]) else float(v.q_raw[j])}
                  for j, t in enumerate(v.tickers)]
    with engine.write(conn):
        conn.execute("DELETE FROM model.views WHERE run_id = ?", [run_id])
        conn.execute("INSERT INTO dss.runs (run_id, mode, config, git_commit) VALUES (?, 'live', ?, ?) "
                     "ON CONFLICT (run_id) DO UPDATE SET config = excluded.config, git_commit = excluded.git_commit",
                     [run_id, json.dumps({"seed": seed, "as_of": str(day.date()), "models": info, "tickers": universe}), git_commit()])
    repository.upsert("model.views", pd.DataFrame(rows).astype(object).where(lambda d: d.notna(), None),
                      ["run_id", "rebalance_date", "ticker", "model"], conn)
    return run_id, info


if __name__ == "__main__":
    t0 = time.perf_counter()
    rid, info = prepare()
    print(f"{rid} ghi vào {engine.db_path()} sau {time.perf_counter() - t0:.1f} s: {info}")
