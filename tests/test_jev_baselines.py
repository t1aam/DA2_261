"""Mốc so sánh chất lượng Jev và trần độ tin cậy sau hiệu chỉnh (app/backtest/jev_baselines.py) — dữ liệu tổng hợp."""
import numpy as np
import pytest

from app.backtest import jev_baselines as JBL

CANDS = ("HOLD", "MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH", "MAX_RET")


def rec(label_p, label_a, choice_p, choice_a, in_sample, infeasible=(), rule="HOLD", probs_a=None):
    cands = {n: {"passed": n not in infeasible, "vol_h": 0.05} for n in CANDS}
    return {"in_sample": in_sample, "cands": cands, "U": {n: 0.0 for n in CANDS}, "label_portfolio": label_p,
            "label_action": label_a, "rule_portfolio": rule,
            "answers": {"Q_PORTFOLIO": {"choice": choice_p, "probabilities": {choice_p: 1.0}},
                        "Q_ACTION": {"choice": choice_a, "probabilities": probs_a or {choice_a: 1.0}}}}


def test_portfolio_random_uses_feasible_count_and_majority_from_in_sample_only():
    """Ngẫu nhiên = TB 1/K_t trên mốc ngoài mẫu (K_t = số phương án khả thi khác HOLD); nhãn đa số lấy từ mốc trong mẫu, không từ ngoài
    mẫu; đa số không khả thi ở mốc ngoài mẫu thì tính là sai."""
    ins = [rec("GROWTH", "REBALANCE", "MIN_VAR", "HOLD", True) for _ in range(3)]
    oos = [rec("MIN_VAR", "HOLD", "MIN_VAR", "HOLD", False),
           rec("MIN_VAR", "HOLD", "BALANCED", "HOLD", False, infeasible=("GROWTH", "MAX_RET")),
           rec("GROWTH", "HOLD", "GROWTH", "HOLD", False, infeasible=())]
    out = JBL.portfolio_baselines(ins + oos)
    assert out["n"] == 3
    assert out["top1_jev"] == pytest.approx(2 / 3)
    assert out["random"] == pytest.approx(np.mean([1 / 5, 1 / 3, 1 / 5]))
    assert out["majority_label"] == "GROWTH"
    assert out["top1_majority"] == pytest.approx(1 / 3)
    oos[2]["cands"]["GROWTH"]["passed"] = False
    assert JBL.portfolio_baselines(ins + oos)["top1_majority"] == 0.0


def test_action_random_is_one_third_and_counts():
    ins = [rec("MIN_VAR", "REBALANCE", "MIN_VAR", "HOLD", True)]
    oos = [rec("MIN_VAR", "REBALANCE", "MIN_VAR", "HOLD", False), rec("MIN_VAR", "HOLD", "MIN_VAR", "HOLD", False)]
    out = JBL.action_baselines(ins + oos)
    assert out["random"] == pytest.approx(1 / 3)
    assert out["top1_jev"] == pytest.approx(0.5)
    assert out["top1_majority"] == pytest.approx(0.5)
    assert out["choice_counts"] == {"HOLD": 2}
    assert 0.0 <= out["p_vs_random"] <= 1.0


def test_conf_ceiling_matches_one_hot_and_identity_calibration():
    """Không hiệu chỉnh (ε = 0, T = 1): trần one-hot = 1. Tham số đã lưu (ε = 100, T ≈ 20) làm phẳng về ≈ 1/4 trên 4 lớp."""
    assert JBL.conf_ceiling({"eps": 0.0, "T": 1.0}, 4) == pytest.approx(1.0)
    cap = JBL.conf_ceiling({"eps": 100.0, "T": 19.999868}, 4)
    assert 0.25 <= cap < 0.2502


def test_ceiling_is_an_upper_bound_of_observed_confidences():
    """Mọi độ tin cậy hiệu chỉnh thực tế ≤ trần one-hot; trần Q_ACTION < θ_hi ⇒ pass_possible False và 0 câu ≥ θ_hi."""
    th = {"theta_hi": 0.5, "prob_calibration": {"action": {"eps": 100.0, "T": 20.0}, "portfolio": {"eps": 30.0, "T": 0.031}}}
    rng = np.random.default_rng(0)
    recs = []
    for _ in range(30):
        p = rng.dirichlet(np.ones(4))
        recs.append(rec("MIN_VAR", "HOLD", "MIN_VAR", "HOLD", False,
                        probs_a=dict(zip(JBL.ACTION_CLASSES, map(float, p), strict=True))))
        recs[-1]["answers"]["Q_ACTION"]["choice"] = JBL.ACTION_CLASSES[int(np.argmax(p))]
    out = JBL.ceiling_report(recs, th)
    assert out["action_obs_max"] <= out["action_cap"] + 1e-12
    assert out["portfolio_obs_max"] <= out["portfolio_cap"][5] + 1e-12
    assert out["pass_possible"] is False and out["n_action_ge_hi"] == 0
    th_id = {"theta_hi": 0.5, "prob_calibration": {"action": {"eps": 0.0, "T": 1.0}, "portfolio": {"eps": 0.0, "T": 1.0}}}
    assert JBL.ceiling_report(recs, th_id)["pass_possible"] is True
