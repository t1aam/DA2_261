"""scripts/run_p18_forecast_eval.py trên DuckDB tạm tổng hợp: dấu IC, cửa sổ shift, đếm seed H3, băng H4, quy tắc dừng."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_p18_forecast_eval as P

from app.db import engine, migrate, repository

TICK = ["A", "B", "C", "D", "E", "F"]
H, SHIFT = 20, 1


def make_db(path, sign=(1, 1), seed_signs=(1, 1, 1, 1, 1), omega_mult=1.0, view_shift=SHIFT, cfg_shift=SHIFT):
    """sign = (trong mẫu, ngoài mẫu): q_raw = sign·y (y thực hiện đúng cửa sổ view_shift, vượt trội lát cắt)."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2021-01-01", periods=600)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (600, 6)), axis=0)), index=idx, columns=TICK)
    c = engine.get_conn(path)
    migrate.migrate(c)
    c.execute(repository.HIST_DDL)
    for t in TICK:
        c.execute("INSERT INTO market.vn30_membership_hist (ticker, valid_from) VALUES (?, '2000-01-01')", [t])
    c.execute("INSERT INTO market.vn30_membership_hist (ticker, valid_from) VALUES ('Z', '2099-01-01')")
    pr = px.rename_axis("date").reset_index().melt(id_vars="date", var_name="ticker", value_name="adj_close")
    c.register("pr", pr)
    c.execute("INSERT INTO market.prices_daily (ticker, date, adj_close) SELECT ticker, CAST(date AS DATE), adj_close FROM pr")
    views, members = [], []
    for run, model in (("baseline_T", "B3"), ("proposed_T", "B4")):
        c.execute("INSERT INTO dss.runs (run_id, mode, config) VALUES (?, 'backtest', ?)",
                  [run, json.dumps({"views": {"label_shift": cfg_shift, "target": "excess"}})])
        for i in range(5, 570, 10):
            day = idx[i]
            y = np.log(px.iloc[i + view_shift + H] / px.iloc[i + view_shift])
            y = (y - y.mean()).to_numpy()
            sg = sign[0] if day < P.SPLIT else sign[1]
            for j, t in enumerate(TICK):
                views.append((run, day.date(), t, 0.0, max(float(y[j] ** 2), 1e-12) * omega_mult, 0.1, True, model, None, sg * y[j]))
                for s, ss in enumerate(seed_signs):
                    members.append((run, day.date(), t, model, 42 + s, ss * y[j]))
            views.append((run, day.date(), "Z", 0.0, 1.0, 0.0, False, model, None, 5.0 * rng.normal()))
    vw = pd.DataFrame(views, columns=["run_id", "rebalance_date", "ticker", "q", "omega", "skill", "kept", "model", "skill_raw", "q_raw"])
    mb = pd.DataFrame(members, columns=["run_id", "rebalance_date", "ticker", "model", "seed", "q_raw"])
    c.register("vw", vw)
    c.register("mb", mb)
    c.execute("INSERT INTO model.views SELECT run_id, rebalance_date, ticker, q, omega, skill, kept, model, skill_raw, q_raw FROM vw")
    c.execute("INSERT INTO model.views_members SELECT * FROM mb")
    engine.close()
    return str(path)


def ev(tmp_path, **kw):
    return P.evaluate(make_db(tmp_path / "t.duckdb", **kw))


def test_ic_sign_positive_and_negative(tmp_path):
    r = ev(tmp_path)["models"]["B3"]
    assert r["is_mean"] == pytest.approx(1.0) and r["h1"][0] == pytest.approx(1.0) and r["h1_pass"] and not r["stop"]
    r = P.evaluate(make_db(tmp_path / "n.duckdb", sign=(1, -1)))["models"]["B3"]
    assert r["h1"][0] == pytest.approx(-1.0) and not r["h1_pass"]


def test_shift_window_is_used(tmp_path):
    ok = ev(tmp_path)["models"]["B3"]
    assert ok["shift"] == 1 and ok["h1"][0] == pytest.approx(1.0)
    bad = P.evaluate(make_db(tmp_path / "s.duckdb", cfg_shift=0))["models"]["B3"]
    assert bad["shift"] == 0 and bad["h1"][0] < 0.99


def test_h3_seed_counting(tmp_path):
    r = ev(tmp_path, seed_signs=(1, 1, 1, 1, -1))["models"]["B4"]
    assert r["seed_pos"] == 4 and r["seed_n"] == 5 and r["h3_pass"] and r["seed_sd"] > 0
    r = P.evaluate(make_db(tmp_path / "h.duckdb", seed_signs=(1, 1, 1, -1, -1)))["models"]["B4"]
    assert r["seed_pos"] == 3 and not r["h3_pass"]


def test_h4_band(tmp_path):
    r = ev(tmp_path)["models"]["B3"]
    assert r["e2w"] == pytest.approx(1.0) and r["h4_pass"]
    r = P.evaluate(make_db(tmp_path / "w.duckdb", omega_mult=10.0))["models"]["B3"]
    assert r["e2w"] == pytest.approx(0.1) and not r["h4_pass"]


def test_stop_rule_in_report(tmp_path):
    db = make_db(tmp_path / "t.duckdb", sign=(-1, 1))
    res = P.evaluate(db)
    assert res["models"]["B3"]["stop"]
    md = P.render(res, "cmd", db)
    assert P.STOP in md and "chỉ để tham khảo, không dùng" in md and "baseline_T" in md
    ok = P.render(P.evaluate(make_db(tmp_path / "ok.duckdb")), "cmd", "x")
    assert P.STOP not in ok and "KHÔNG ĐẠT" in ok.split("## Tóm tắt")[1] or "ĐẠT" in ok
