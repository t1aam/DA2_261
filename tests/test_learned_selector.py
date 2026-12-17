"""Bộ chọn học có giám sát — xác suất → câu trả lời hợp lệ với Judge, chưa đủ mốc → hệ luật, không rò rỉ, chạy qua ENFORCE."""
import itertools

import numpy as np
import pytest

from app.backtest import learned_selector as L
from app.backtest import selector as SEL
from tests.test_backtest import bt_settings, conn, seed_db  # noqa: F401
from tests.test_prefit import DetModel


def _state(cands):
    return {"candidates": {c: {} for c in cands}}


def test_probs_restricted_to_feasible_and_normalised():
    a = L.answers_from_probs(_state(["HOLD", "MIN_VAR", "BALANCED"]), {"GROWTH": 0.5, "MIN_VAR": 0.3, "BALANCED": 0.2})
    assert a["Q_ACTION"]["choice"] == "REBALANCE" and np.isclose(a["Q_ACTION"]["confidence"], 0.6)
    assert a["Q_PORTFOLIO"]["choice"] == "MIN_VAR" and np.isclose(sum(a["Q_PORTFOLIO"]["probabilities"].values()), 1.0)


def test_hold_top_gives_hold_action():
    a = L.answers_from_probs(_state(["HOLD", "MIN_VAR"]), {"HOLD": 0.7, "MIN_VAR": 0.3})
    assert a["Q_ACTION"] == {"type": "choice", "choice": "HOLD", "confidence": 0.7} and a["Q_PORTFOLIO"]["choice"] == "MIN_VAR"


@pytest.mark.parametrize("probs", [None, {}, {"GROWTH": 1.0}])
def test_no_usable_probs_zero_confidence(probs):
    a = L.answers_from_probs(_state(["HOLD", "MIN_VAR"]), probs)
    assert a["Q_ACTION"]["confidence"] == 0.0 and a["Q_PORTFOLIO"]["confidence"] == 0.0


def test_answers_pass_judge_schema():
    import yaml

    from app.config import ROOT
    from app.dss.monitoring.jev_client import validate_answers
    with open(ROOT / "config" / "jev_questions" / "v1.yaml", encoding="utf-8") as fh:
        qs = yaml.safe_load(fh)["questions"]
    for p in ({"HOLD": 0.6, "MIN_VAR": 0.4}, {"BALANCED": 0.9, "MIN_VAR": 0.1}, None):
        validate_answers(L.answers_from_probs(_state(["HOLD", "MIN_VAR", "BALANCED"]), p), qs)


def test_predict_probs_min_train_and_single_class():
    X = np.random.default_rng(0).normal(size=(20, len(L.FEATURES)))
    assert L.predict_probs(X[:5], ["A"] * 3 + ["B"] * 2, X[0], "logit_C1") is None
    assert L.predict_probs(X, ["A"] * 20, X[0], "logit_C1") is None
    y = ["A" if v > 0 else "B" for v in X[:, 0]]
    for v in (*L.VARIANTS, *L.EXTRA_VARIANTS):
        p = L.predict_probs(X, y, X[0], v)
        assert set(p) == {"A", "B"} and np.isclose(sum(p.values()), 1.0)


def test_mlp_is_extra_deterministic_and_learns_signal_with_nan():
    """MLP bổ sung: không nằm trong tập chọn đặt trước; cùng seed → cùng xác suất; học được tín hiệu tách được, chịu NaN."""
    assert "mlp" in L.EXTRA_VARIANTS and "mlp" not in L.VARIANTS
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, len(L.FEATURES)))
    X[::5, 3] = np.nan
    y = ["UP" if v > 0 else "DOWN" for v in X[:, 0]]
    q = np.zeros(len(L.FEATURES))
    q[0] = 2.0
    p1, p2 = L.predict_probs(X, y, q, "mlp"), L.predict_probs(X, y, q, "mlp")
    assert p1 == p2 and p1["UP"] > 0.8


def test_logit_learns_separable_signal_and_handles_nan():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, len(L.FEATURES)))
    X[::7, 2] = np.nan
    y = ["UP" if v > 0 else "DOWN" for v in X[:, 0]]
    q = np.zeros(len(L.FEATURES))
    q[0] = 2.0
    assert L.predict_probs(X, y, q, "logit_C1")["UP"] > 0.8


def test_run_learned_end_to_end_no_lookahead(conn, monkeypatch):  # noqa: F811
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
    seen = []
    orig = L.predict_probs

    def spy(X, y, x, variant, min_train=L.MIN_TRAIN):
        seen.append(len(y))
        return orig(X, y, x, variant, min_train=2)
    monkeypatch.setattr(L, "predict_probs", spy)
    out = L.run_learned(conn, views, "logit_C1", settings=s)
    assert set(out) == {"LRN_logit_C1", "LRN_logit_C1_B4"}
    bt, j = out["LRN_logit_C1"]
    src, _ = SEL.decision_counts(bt)
    assert sum(src.values()) == len(bt.decisions) and bt.metrics[j]["operations"]["hard_violations"] == 0
    drops = [b for a, b in itertools.pairwise(seen) if b < a]
    assert seen[0] == 0 and drops == [0] and max(seen) > 0
