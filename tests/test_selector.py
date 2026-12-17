"""Bộ chọn không LLM theo mốc tương tự — câu trả lời hợp lệ với Judge, bầu đúng, không mốc → hệ luật, chạy qua ENFORCE."""
import numpy as np

from app.backtest import selector as SEL
from app.dss.decision.judge import judge
from tests.test_backtest import bt_settings, conn, seed_db  # noqa: F401
from tests.test_prefit import DetModel


def _state(cands, labels):
    return {"candidates": {c: {} for c in cands}, "analogs": [{"best_option": x, "distance": 0.1, "features": {}} for x in labels]}


def test_majority_vote_and_confidence():
    a = SEL.knn_answers(_state(["HOLD", "MIN_VAR", "BALANCED"], ["MIN_VAR", "MIN_VAR", "BALANCED"]), None)
    assert a["Q_ACTION"] == {"type": "choice", "choice": "REBALANCE", "confidence": 2 / 3}
    assert a["Q_PORTFOLIO"]["choice"] == "MIN_VAR" and np.isclose(a["Q_PORTFOLIO"]["confidence"], 2 / 3)
    assert np.isclose(sum(a["Q_PORTFOLIO"]["probabilities"].values()), 1.0)


def test_hold_majority_and_infeasible_labels_ignored():
    a = SEL.knn_answers(_state(["HOLD", "MIN_VAR"], ["HOLD", "HOLD", "GROWTH", "MIN_VAR"]), None)
    assert a["Q_ACTION"]["choice"] == "HOLD" and np.isclose(a["Q_ACTION"]["confidence"], 2 / 3)
    assert a["Q_PORTFOLIO"]["choice"] == "MIN_VAR"


def test_no_analogs_gives_zero_confidence():
    a = SEL.knn_answers(_state(["HOLD", "MIN_VAR"], []), None)
    assert a["Q_ACTION"]["confidence"] == 0.0 and a["Q_PORTFOLIO"]["confidence"] == 0.0


def test_answers_pass_judge_schema_validation():
    import yaml

    from app.config import ROOT
    from app.dss.monitoring.jev_client import validate_answers
    with open(ROOT / "config" / "jev_questions" / "v1.yaml", encoding="utf-8") as fh:
        qs = yaml.safe_load(fh)
    qs = qs.get("questions", qs)
    for st in (_state(["HOLD", "MIN_VAR", "BALANCED"], ["MIN_VAR", "BALANCED", "MIN_VAR"]), _state(["HOLD", "MIN_VAR"], ["HOLD"]),
               _state(["HOLD", "MIN_VAR"], [])):
        validate_answers(SEL.knn_answers(st, qs), qs)
    assert callable(judge)


def test_run_selector_end_to_end(conn):  # noqa: F811
    from app.backtest import experiments as E
    from app.backtest.backtest import run_backtest
    seed_db(conn)
    s = bt_settings()
    run_backtest({"B3": DetModel}, strategies=["B3", "R"], settings=s, run_id="baseline_s", conn=conn)

    class DetB4(DetModel):
        def predict(self, returns, as_of, market=None):
            v = super().predict(returns, as_of, market)
            v.model = "B4"
            return v
    run_backtest({"B4": DetB4}, strategies=["B4", "R_B4"], settings=s, run_id="proposed_s", conn=conn)
    views = {"B3": E.load_views(conn, "baseline_s", "B3"), "B4": E.load_views(conn, "proposed_s", "B4")}
    out = SEL.run_selector(conn, views, 3, settings=s)
    assert set(out) == {"SEL_k3", "SEL_k3_B4"}
    bt, j = out["SEL_k3"]
    src, _ = SEL.decision_counts(bt)
    assert sum(src.values()) == len(bt.decisions) and bt.metrics[j]["operations"]["hard_violations"] == 0
