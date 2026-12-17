"""Hiệu chỉnh xác suất (app/dss/decision/calibration.py): hàm thuần, fit chỉ trong mẫu, Judge không đổi khi không có `prob_calibration`.
Dữ liệu tổng hợp; KHÔNG gọi Jev."""
import numpy as np
import pytest
from test_jev_backtest import U1, U2, ans, rec
from test_judge import WEIGHTS, cands, cfg_for, ctx_

from app.backtest import jev_backtest as JB
from app.backtest import jev_eval as JE
from app.dss.decision import calibration as C
from app.dss.decision.jev_gate import run_gate
from app.dss.decision.judge import judge
from app.dss.monitoring.jev_client import JevResult, MockJev

RNG = np.random.default_rng(0)


def overconfident(n=200, conf=0.9, acc=0.5, k=3):
    """Mô hình đoán lớp 0 với xác suất `conf` nhưng chỉ đúng `acc` số mốc."""
    items = []
    for _ in range(n):
        p = np.full(k, (1 - conf) / (k - 1))
        p[0] = conf
        items.append((p, 0 if RNG.random() < acc else int(RNG.integers(1, k))))
    return items


def test_identity_when_eps0_T1():
    p = np.array([0.7, 0.2, 0.1])
    assert np.allclose(C.calibrate_probs(p, 0.0, 1.0), p)
    assert np.allclose(C.calibrate_probs([7, 2, 1], 0.0, 1.0), p)
    assert C.log_loss_items([(p, 0)]) == pytest.approx(-np.log(0.7))


def test_overconfident_fit_gives_T_gt_1_and_lower_logloss():
    items = overconfident()
    fit = C.fit_multiclass(items)
    assert fit["T"] > 1 and fit["log_loss_after"] < fit["log_loss_before"]
    ev = C.evaluate(items, fit)
    assert ev["ece_after"] < ev["ece_before"] and ev["brier_after"] < ev["brier_before"]


def test_zero_probability_on_true_class_is_smoothed():
    items = [(np.array([1.0, 0.0, 0.0]), 1)] * 5 + [(np.array([1.0, 0.0, 0.0]), 0)] * 5
    assert C.log_loss_items(items) > 15
    fit = C.fit_multiclass(items)
    assert fit["log_loss_after"] < 2.0 and np.isfinite(fit["T"])
    assert np.all(C.calibrate_probs([1.0, 0.0, 0.0], fit["eps"], fit["T"]) > 0)


def test_too_few_points_returns_none():
    assert C.fit_multiclass(overconfident(n=C.MIN_FIT - 1)) is None
    assert C.fit_view_dir([0.1] * 3, [0.01] * 3, [True] * 3) is None


def test_view_dir_identity_and_fit():
    q, om = np.array([0.02, -0.03]), np.array([0.01, 0.02])
    from scipy.stats import norm
    assert np.allclose(C.view_dir_prob(q, om), norm.cdf(q / np.sqrt(om)))
    n = 400
    q = RNG.normal(0, 0.05, n)
    om = np.full(n, 0.0004)
    up = RNG.random(n) < 0.5
    fit = C.fit_view_dir(q, om, up)
    assert fit["log_loss_after"] < fit["log_loss_before"] and (fit["T"] > 1 or fit["alpha"] < 1)
    ev = C.evaluate_view_dir(q, om, up, fit)
    assert ev["log_loss_after"] == pytest.approx(fit["log_loss_after"]) and ev["ece_after"] < ev["ece_before"]


def jrec(date, ins, hit):
    """Mốc SHADOW: Jev chắc 0,9 vào MIN_VAR/REDUCE_RISK; `hit` → nhãn đúng (U1) ngược lại sai (U2)."""
    return rec(date, ins, ans("REDUCE_RISK", "MIN_VAR", conf=0.9), U1 if hit else U2)


def test_fit_uses_only_in_sample_records():
    ins = [jrec(f"2018-01-{k:02d}", True, k % 2 == 0) for k in range(1, 21)]
    poison = [jrec(f"2023-01-{k:02d}", False, True) for k in range(1, 21)]
    a, b = JB.fit_prob_calibration(ins), JB.fit_prob_calibration(ins + poison)
    assert a == b and set(a) == {"portfolio", "action"}
    assert JB.fit_prob_calibration(poison) == {}


def test_jev_metrics_cal_keys_and_improvement():
    ins = [jrec(f"2018-01-{k:02d}", True, k % 2 == 0) for k in range(1, 21)]
    pc = JB.fit_prob_calibration(ins)
    m = JE.jev_metrics(ins, cal=pc)
    assert m["log_loss_portfolio_cal"] < m["log_loss_portfolio"] and m["ece_cal"] is not None
    assert "log_loss_portfolio_cal" not in JE.jev_metrics(ins)


def test_write_and_load_prob_calibration(tmp_path):
    ins = [jrec(f"2018-01-{k:02d}", True, k % 2 == 0) for k in range(1, 21)]
    pc = JB.fit_prob_calibration(ins)
    th0 = {"theta_hi": 0.5, "theta_lo": 0.3, "theta_alert": 0.5}
    cal = JE.calibrate(ins, {**th0, "prob_calibration": pc})
    assert cal["prob_calibration"] == pc
    path = JB.write_thresholds(cal, {"run_ids": ["x"]}, tmp_path / "t.yaml")
    th, _ = JB.load_thresholds(path)
    assert th["prob_calibration"]["portfolio"]["T"] == pytest.approx(pc["portfolio"]["T"])
    assert "prob_calibration" not in JB.load_thresholds(_plain(tmp_path, th0))[0]


def _plain(tmp_path, th0):
    cal = {"thresholds": th0, "constraint_met": True, "n_moc": 0}
    return JB.write_thresholds(cal, {}, tmp_path / "plain.yaml")


def _judge(th, probs_conf):
    """Q_ACTION REBALANCE conf 0,9 nhưng xác suất `probs_conf`; Q_PORTFOLIO BALANCED conf 0,9."""
    a = ans_judge(probs_conf)
    return judge(False, JevResult("OK", a), cands_flagged(), th)


def ans_judge(p_reb):
    return {"Q_ACTION": {"type": "choice", "choice": "REBALANCE", "confidence": 0.9,
                         "probabilities": {"REBALANCE": p_reb, "HOLD": 1 - p_reb}},
            "Q_PORTFOLIO": {"type": "choice", "choice": "BALANCED", "confidence": 0.9,
                "probabilities": {"BALANCED": 0.9}},
            "Q_RISK": {"type": "score", "score": 2.0}, "Q_ALERT": {"type": "noul", "noul": 0.1},
            "Q_VIEW_TRUST": {"type": "noul", "noul": 0.8}}


def cands_flagged():
    cs = cands()
    for c in cs:
        c.passed_hard_rules = True
    return cs


def test_judge_without_prob_calibration_unchanged_and_with_it_applied():
    th = {**cfg_for()["settings"]["jev"]["thresholds"], "theta_hi": 0.6}
    assert _judge(th, 0.5).status == "INCONCLUSIVE"
    assert _judge(th, 0.7).status == "PASS"
    th2 = {**th, "prob_calibration": {"action": {"eps": 0.0, "T": 1.0}}}
    assert _judge(th2, 0.5).status == "INCONCLUSIVE"
    assert _judge(th2, 0.95).status == "PASS"
    th3 = {**th, "prob_calibration": {"action": {"eps": 0.0, "T": 1.0}}}
    a = ans_judge(0.95)
    a["Q_ACTION"].pop("probabilities")
    assert judge(False, JevResult("OK", a), cands_flagged(), th3).status == "INCONCLUSIVE"


def test_gate_applies_calibration_but_never_creates_weights():
    cfg = cfg_for()
    cfg["settings"]["jev"]["thresholds"] = {**cfg["settings"]["jev"]["thresholds"], "theta_hi": 0.6, "prob_calibration": {"action": {"eps": 0.0, "T": 1.0}}}
    cl = MockJev(ans_judge(0.4))
    d = run_gate(ctx_(), cands(), cl, cfg)
    assert d.status == "INCONCLUSIVE"
    assert any(np.allclose(d.weights, w) for w in WEIGHTS.values())
    d2 = run_gate(ctx_(), cands(), MockJev(None, fail="timeout"), cfg)
    assert d2.status == "JEV_UNAVAILABLE"


def test_calibrated_conf_normalizes_only_over_valid_classes():
    """Xác suất của lớp không khả thi không được chiếm khối lượng khi chuẩn hoá p'; choice ngoài classes → 0."""
    from app.dss.decision.calibration import calibrated_conf
    params = {"eps": 0.0, "T": 1.0}
    a = calibrated_conf("MIN_VAR", {"MIN_VAR": 0.4, "BALANCED": 0.2, "HOLD": 0.4}, ["MIN_VAR", "BALANCED"], params)
    assert abs(a - 0.4 / 0.6) < 1e-12
    assert calibrated_conf("HOLD", {"MIN_VAR": 0.5, "HOLD": 0.5}, ["MIN_VAR"], params) == 0.0
