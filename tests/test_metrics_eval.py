"""Log loss hướng, NLL Gauss, MAE, log loss đa lớp của Jev, hậu kiểm dự báo từ model.views, thang cải tiến/bảng chỉ số."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.backtest import jev_eval as JE
from app.backtest import metrics as M
from app.backtest import report
from app.backtest.backtest import run_backtest
from app.db import engine, migrate
from tests.test_backtest import bt_settings, fake_model_factory, seed_db

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import final_results as FR

LN2 = np.log(2)


def test_direction_prob_and_log_loss_hand_values():
    assert M.direction_prob([0.0], [1.0])[0] == pytest.approx(0.5)
    assert M.log_loss_binary([0.5, 0.5], [1, 0]) == pytest.approx(LN2)
    assert M.log_loss_binary([0.8, 0.8], [1, 0]) == pytest.approx(-(np.log(0.8) + np.log(0.2)) / 2)


def test_log_loss_clips_extreme_probabilities():
    v = M.log_loss_binary([0.0, 1.0], [1, 0])
    assert np.isfinite(v) and v == pytest.approx(-np.log(1e-15), rel=1e-4)


def test_gaussian_nll_hand_value():
    assert M.gaussian_nll([0.3, -0.2], [0.3, -0.2], [1.0, 1.0]) == pytest.approx(0.5 * np.log(2 * np.pi))
    assert M.gaussian_nll([0.0], [2.0], [4.0]) == pytest.approx(0.5 * np.log(8 * np.pi) + 0.5)


def test_forecast_quality_new_keys_and_old_keys_unchanged():
    rec = {"q": [0.1, -0.1, 0.2, 0.0], "y": [0.2, -0.3, -0.1, 0.1], "skill": None, "sigma": None}
    old = M.forecast_quality([rec])
    assert "log_loss_dir" not in old and old["mae"] == pytest.approx(np.mean([0.1, 0.2, 0.3, 0.1]))
    new = M.forecast_quality([{**rec, "omega": [1.0] * 4}])
    assert {k: new[k] for k in old} == old
    p = M.direction_prob(rec["q"], [1.0] * 4)
    assert new["log_loss_dir"] == pytest.approx(M.log_loss_binary(p, np.array(rec["y"]) > 0))
    assert new["nll_gauss"] == pytest.approx(M.gaussian_nll(rec["q"], rec["y"], [1.0] * 4))
    assert new["log_loss_dir_chance"] == pytest.approx(LN2)


def test_forecast_quality_prob_scores_use_kept_mask_and_valid_omega():
    rec = {"q": [0.1, 0.5, 0.2, -0.3], "y": [0.3, -0.5, 0.1, -0.2], "skill": None, "sigma": None,
           "kept": [True, False, True, True], "omega": [0.04, 0.01, np.inf, 0.09]}
    r = M.forecast_quality([rec])
    assert r["n_obs"] == 3 and r["n_obs_prob"] == 2
    q, y, w = np.array([0.1, -0.3]), np.array([0.3, -0.2]), np.array([0.04, 0.09])
    assert r["nll_gauss"] == pytest.approx(M.gaussian_nll(q, y, w))
    assert r["log_loss_dir"] == pytest.approx(M.log_loss_binary(M.direction_prob(q, w), y > 0))
    assert M.forecast_quality([])["mae"] is None


def _rec(pp, lab_pf, pa, lab_act):
    return {"status": "PASS", "portfolio": "A", "rule_portfolio": "A", "in_sample": False, "realized_vol": None,
            "U": {"A": 0.1, "B": 0.0, "C": -0.1, "HOLD": 0.0},
            "cands": {n: {"passed": True, "vol_h": 0.1} for n in ("A", "B", "C", "HOLD")},
            "answers": {"Q_PORTFOLIO": {"choice": "A", "probabilities": pp}, "Q_ACTION": {"choice": "REBALANCE", "probabilities": pa}},
            "label_portfolio": lab_pf, "label_action": lab_act}


def test_log_loss_three_classes_hand_value_with_normalisation():
    a = {"probabilities": {"A": 2.0, "B": 1.0, "C": 1.0}}
    ll, n, clipped = JE.log_loss([(a, "B", ["A", "B", "C"])])
    assert ll == pytest.approx(-np.log(0.25)) and n == 1 and clipped == 0


def test_log_loss_missing_class_is_clipped_and_reported():
    recs = [_rec({"A": 0.5, "B": 0.3, "C": 0.2}, "A", {"REBALANCE": 0.7, "HOLD": 0.3}, "REBALANCE"),
            _rec({"A": 1.0}, "B", {"REBALANCE": 0.7, "HOLD": 0.3}, "REBALANCE")]
    m = JE.jev_metrics(recs)
    assert m["log_loss_portfolio"] == pytest.approx((-np.log(0.5) - np.log(1e-15)) / 2)
    assert m["log_loss_action"] == pytest.approx(-np.log(0.7))
    assert m["log_loss_clipped_share"] == pytest.approx(1 / 4)
    assert m["log_loss_portfolio_uniform"] == pytest.approx(np.log(3))
    assert m["brier"] is not None


def test_log_loss_none_when_no_probabilities():
    r = _rec({}, "A", {}, "REBALANCE")
    m = JE.jev_metrics([r])
    assert m["log_loss_portfolio"] is None and m["log_loss_clipped_share"] is None and m["log_loss_portfolio_uniform"] is None


@pytest.fixture
def run(tmp_path):
    c = engine.get_conn(tmp_path / "m.duckdb")
    migrate.migrate(c)
    seed_db(c)
    run_backtest({"B3": fake_model_factory([])}, settings=bt_settings(), run_id="full", conn=c)
    yield c
    engine.close()


def test_forecast_scores_from_views_match_runtime(run):
    live = json.loads(run.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = 'full' AND strategy = 'B3'").fetchone()[0])["forecast"]
    post = report.forecast_scores_from_views(run, "full", "B3")
    for k in ("hit_rate", "ic_spearman", "rmse", "kept_rate"):
        assert post[k] == pytest.approx(live[k], abs=1e-5), k
    assert post["n_obs"] == live["n_obs"] > 0
    assert post["mae"] > 0 and post["nll_gauss"] is not None and post["log_loss_dir_chance"] == pytest.approx(LN2)
    assert 0 < post["log_loss_dir"] < 5


def test_forecast_scores_from_views_match_runtime_excess_shift(tmp_path):
    """View tương đối (target=excess) và nhãn dịch 1 phiên — hậu kiểm từ model.views phải chấm cùng nhãn với
    runtime (trước đây `view_frame` chấm lợi suất thô không dịch nên MAE/log loss/NLL của bảng kết quả sai)."""
    from dataclasses import replace

    base = fake_model_factory([])

    class Rel(base):
        def predict(self, returns, as_of, market=None):
            return replace(super().predict(returns, as_of, market), relative=True)

    c = engine.get_conn(tmp_path / "x.duckdb")
    migrate.migrate(c)
    seed_db(c)
    s = bt_settings()
    s["views"].update(target="excess", label_shift=1)
    try:
        run_backtest({"B3": Rel}, settings=s, run_id="ex", conn=c)
        live = json.loads(c.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = 'ex' AND strategy = 'B3'").fetchone()[0])["forecast"]
        post = report.forecast_scores_from_views(c, "ex", "B3")
        assert live["n_obs"] > 0 and post["n_obs"] == live["n_obs"]
        for k in ("hit_rate", "ic_spearman", "rmse", "mae"):
            assert post[k] == pytest.approx(live[k], abs=1e-5), k
        assert report.view_label(c, "ex") == (1, True)
        assert report.view_label(c, "khong_co") == (0, False)
    finally:
        engine.close()


def put(conn, run_id, strategy, sharpe, created, extra=None):
    m = {"performance": {"ann_return": 0.1, "ann_vol": 0.2, "sharpe": sharpe, "mdd": 0.3},
         "extended": {"sortino": 1.1, "calmar": 0.5, "cvar95": 0.03},
         "operations": {"hard_violations": 0, "latency_p95_ms": 12.5}, **(extra or {})}
    conn.execute("INSERT OR IGNORE INTO dss.runs (run_id, created_at, mode, config) VALUES (?, ?, 'backtest', '{}')", [run_id, created])
    conn.execute("INSERT INTO dss.backtest_metrics VALUES (?, ?, ?)", [run_id, strategy, json.dumps(m)])


@pytest.fixture
def fconn(tmp_path):
    c = engine.get_conn(tmp_path / "f.duckdb")
    migrate.migrate(c)
    shp = {"B0": 0.8, "B1": 0.3, "B2": 0.4, "B3": 0.6, "B4": 0.65, "B5": 0.9, "R": 0.7, "R_B4": 0.73}
    for s, v in shp.items():
        put(c, "baseline_x", s, v, "2026-02-01", {"forecast": {"rmse": 0.1, "hit_rate": 0.5, "ic_spearman": 0.04, "coverage90": 0.8}}
            if s in ("B3", "B4", "R", "R_B4") else None)
    put(c, "jevE_1_J", "J", 0.75, "2026-03-01", {"jev": {"brier": 0.7, "log_loss_portfolio": 1.2, "log_loss_portfolio_uniform": 1.5,
                                                          "ece": 0.3, "top1_portfolio": 0.4, "regret": 0.01, "usd_total": 0.02}})
    put(c, "jevE_1_J_B4", "J_B4", 0.8, "2026-03-01")
    yield c
    engine.close()


@pytest.fixture
def lw():
    pair = lambda p, a, b, pv: {"table": "lw_pairs", "period": p, "pair": f"{a} vs {b}", "p_boot": pv}
    return pd.DataFrame([pair("toàn kỳ", "B3", "B2", 0.2), pair("toàn kỳ", "B4", "B3", 0.3), pair("toàn kỳ", "R_B4", "B4", 0.4),
                         pair("toàn kỳ", "J_B4", "R_B4", 0.5), pair("ngoài mẫu", "J_B4", "R_B4", 0.6), pair("toàn kỳ", "R", "B3", 0.7),
                         pair("toàn kỳ", "J", "R", 0.8), pair("ngoài mẫu", "J", "R", 0.9)])


def test_ladder_rows_delta_and_pvalues(fconn, lw):
    lad = FR.ladder(FR.build(fconn, Path("none.xlsx")), lw).set_index("strategy")
    assert list(lad.loc[["B2", "B3", "B4", "R_B4", "J_B4"], "bac"]) == ["M0", "M1", "M2", "M3", "M4"]
    assert lad.at["B3", "delta_sharpe"] == pytest.approx(0.2) and lad.at["B3", "p_boot_toan_ky"] == 0.2
    assert lad.at["R_B4", "delta_sharpe"] == pytest.approx(0.08) and pd.isna(lad.at["R_B4", "p_boot_ngoai_mau"])
    assert lad.at["J_B4", "p_boot_toan_ky"] == 0.5 and lad.at["J_B4", "p_boot_ngoai_mau"] == 0.6
    assert lad.at["J", "so_voi"] == "R" and lad.at["J", "p_boot_ngoai_mau"] == 0.9 and lad.at["R", "so_voi"] == "B3"
    assert pd.isna(lad.at["B2", "delta_sharpe"]) and lad.at["B5", "bac"] == "tham chiếu"


def test_ladder_missing_stats_and_not_run(fconn):
    df = FR.build(fconn, Path("none.xlsx"))
    df = df[df.strategy != "J"]
    df = pd.concat([df, pd.DataFrame([{"strategy": "J", "sharpe": FR.NOT_RUN, "run_id": FR.NOT_RUN}])], ignore_index=True)
    lad = FR.ladder(df, pd.DataFrame()).set_index("strategy")
    assert pd.isna(lad.at["J", "sharpe"]) and pd.isna(lad.at["J", "delta_sharpe"]) and pd.isna(lad.at["B3", "p_boot_toan_ky"])


def test_indicators_groups_and_dash(fconn):
    fc = {"B3": {"mae": 0.07, "log_loss_dir": 0.69, "nll_gauss": -1.2}}
    ind = FR.indicators(fconn, fc)
    assert list(ind) == [t for t, _, _ in FR.GROUPS]
    fq = {r["strategy"]: r for r in ind["Dự báo view (chỉ B3/B4; R/J dùng cùng view)"]}
    assert fq["B3"]["mae"] == 0.07 and fq["B3"]["hit_rate"] == 0.5 and fq["B4"]["mae"] is None
    assert fq["R"]["rmse"] == "như B3" and fq["J_B4"]["hit_rate"] == "như B4"
    jv = {r["strategy"]: r for r in ind["Jev (ngoài mẫu 2022–nay)"]}
    assert jv["J"]["log_loss_portfolio"] == 1.2 and jv["J"]["run_id"] == "jevE_1_J"
    port = {r["strategy"]: r for r in ind["Danh mục"]}
    assert port["B3"]["sortino"] == 1.1 and port["B3"]["run_id"] == "baseline_x"
    ops = {r["strategy"]: r for r in ind["Vận hành"]}
    assert ops["J"]["usd_total"] == 0.02 and ops["B3"]["usd_total"] is None and ops["B3"]["hard_violations"] == 0


def test_markdown_has_ladder_and_indicator_sections(fconn, lw, tmp_path):
    df = FR.build(fconn, Path("none.xlsx"))
    md = FR.markdown(df, "db", "m.xlsx", "2026-11-19", FR.ladder(df, lw), FR.indicators(fconn, {"B3": {"log_loss_dir": 0.69}}))
    assert "## Thang cải tiến" in md and "## Bảng chỉ số đánh giá" in md and "M4" in md and "0,693" in md
    assert "như B3" in md and "—" in md and "baseline_x" in md


def test_main_writes_ladder_csv_without_views(fconn, tmp_path):
    db = fconn.cursor().execute("PRAGMA database_list").fetchall()[0][2]
    engine.close()
    out = tmp_path / "o"
    FR.main(["--db", db, "--xlsx", str(tmp_path / "none.xlsx"), "--out", str(out)])
    assert (out / "ladder.csv").exists() and "Bảng chỉ số đánh giá" in (out / "final_results.md").read_text(encoding="utf-8")
