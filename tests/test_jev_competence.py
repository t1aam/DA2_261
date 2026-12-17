"""Kiểm định năng lực Jev: assess, Judge có/không `competence`, load_thresholds. Dữ liệu Jev giả (MOCK) chỉ dùng trong test."""
import numpy as np
import pytest
import yaml

from app.backtest import jev_backtest as JB
from app.backtest import jev_competence as JC
from app.dss.decision.judge import judge
from app.dss.monitoring.jev_client import JevResult
from app.dss.types import Candidate

PF = ("MIN_VAR", "BALANCED")


def recs_(n=60, mode="good", seed=0):
    """MOCK: mỗi mốc U(MIN_VAR) = 0 / U(BALANCED) ngẫu nhiên; luật chọn MIN_VAR; Jev 'good' chọn phương án tốt nhất và có nhãn đúng."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ub = float(rng.normal(0, 0.02))
        y_t, y_a = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        best = "BALANCED" if ub > 0 else "MIN_VAR"
        pick = {"good": best, "bad": "MIN_VAR" if best == "BALANCED" else "BALANCED", "rand": PF[int(rng.integers(0, 2))]}[mode]
        sig = lambda y: {"good": 0.8 * y + 0.1 + 0.05 * rng.random(), "bad": 0.8 * (1 - y) + 0.1 + 0.05 * rng.random(),
                         "rand": float(rng.random())}[mode]
        out.append({"U": {"MIN_VAR": 0.0, "BALANCED": ub}, "rule_portfolio": "MIN_VAR", "label_untrusted": y_t, "label_alert": y_a,
                    "answers": {"Q_ACTION": {"choice": "REBALANCE"}, "Q_PORTFOLIO": {"choice": pick},
                                "Q_VIEW_TRUST": {"noul": 1 - sig(y_t)}, "Q_ALERT": {"noul": sig(y_a)}}})
    return out


def test_informative_jev_admitted_all_roles():
    res = JC.assess(recs_(mode="good"))
    assert all(r["admitted"] and r["n"] == 60 for r in res.values())
    assert res["decision"]["stat"] > 0 and res["view_trust"]["stat"] > 0.9 and res["alert"]["stat"] > 0.9


@pytest.mark.parametrize("mode", ["bad", "rand"])
def test_flipped_or_random_jev_rejected(mode):
    assert not any(r["admitted"] for r in JC.assess(recs_(mode=mode, seed=1)).values())


def test_too_few_records_rejected():
    res = JC.assess(recs_(n=9, mode="good"))
    assert not any(r["admitted"] for r in res.values()) and res["decision"]["n"] == 9
    assert all(r["admitted"] for r in JC.assess(recs_(n=9, mode="good"), min_n=5).values())


def test_single_label_class_rejected():
    rs = recs_(mode="good")
    for r in rs:
        r["label_untrusted"], r["label_alert"] = 1, 0
    res = JC.assess(rs)
    assert not res["view_trust"]["admitted"] and not res["alert"]["admitted"] and res["decision"]["admitted"]


def test_missing_answers_skipped():
    rs = recs_(mode="good", n=30)
    rs[0]["answers"] = None
    assert JC.assess(rs)["decision"]["n"] == 29


TH = {"theta_hi": 0.6, "theta_lo": 0.3, "theta_alert": 0.5}


def cs():
    return [Candidate(n, np.zeros(1), {"vol_h": v}, True) for n, v in (("HOLD", 0.05), ("MIN_VAR", 0.02), ("BALANCED", 0.04))]


def ans(trust=0.8, alert=0.1, ac=0.9):
    return {"Q_ACTION": {"type": "choice", "choice": "REBALANCE", "confidence": ac, "probabilities": {"REBALANCE": ac}},
            "Q_PORTFOLIO": {"type": "choice", "choice": "BALANCED", "confidence": 0.9, "probabilities": {"BALANCED": 0.9}},
            "Q_ALERT": {"type": "noul", "noul": alert}, "Q_VIEW_TRUST": {"type": "noul", "noul": trust}}


def run(a, th, reask=None):
    return judge(False, JevResult("OK", a), cs(), th, reask)


@pytest.mark.parametrize("a", [ans(), ans(trust=0.1, alert=0.9), ans(ac=0.2)])
def test_judge_without_competence_unchanged(a):
    def reask(_):
        return JevResult("OK", {"Q_PORTFOLIO": {"type": "choice", "choice": "MIN_VAR", "confidence": 0.9, "probabilities": {"MIN_VAR": 0.9}}})
    base, allok = run(a, TH, reask), run(a, {**TH, "competence": {k: True for k in ("decision", "view_trust", "alert")}}, reask)
    assert base == allok


def test_judge_decision_not_admitted():
    th = {**TH, "competence": {"decision": {"admitted": False}, "view_trust": True, "alert": True}}
    v = run(ans(trust=0.1, alert=0.9), th, reask=lambda _: pytest.fail("không được hỏi lại"))
    assert v.status == "INCONCLUSIVE" and v.alert and v.needs_review
    assert any("chưa đạt kiểm định năng lực: quyết định" in r for r in v.reasons)


def test_judge_view_trust_not_admitted():
    th = {**TH, "competence": {"decision": True, "view_trust": False, "alert": True}}
    v = run(ans(trust=0.1), th, reask=lambda _: pytest.fail("không được hỏi lại"))
    assert not v.narrowed and v.status == "PASS" and v.portfolio == "BALANCED"


def test_judge_alert_not_admitted():
    th = {**TH, "competence": {"decision": True, "view_trust": True, "alert": False}}
    assert not run(ans(alert=0.9), th).alert
    assert run(ans(alert=0.9), {**th, "competence": {"decision": True, "view_trust": True, "alert": True}}).alert


def test_judge_missing_role_not_admitted():
    """Có `competence` nhưng thiếu khoá vai trò → coi là chưa đạt."""
    v = run(ans(trust=0.1, alert=0.9), {**TH, "competence": {"view_trust": True}}, reask=lambda _: pytest.fail("không được hỏi lại"))
    assert v.status == "INCONCLUSIVE" and not v.alert
    assert any("chưa đạt kiểm định năng lực: quyết định" in r for r in v.reasons)


def test_load_thresholds_merges_competence(tmp_path):
    th0 = yaml.safe_load(JB.THRESH_FILE.read_text(encoding="utf-8"))
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(th0, allow_unicode=True), encoding="utf-8")
    assert "competence" not in JB.load_thresholds(p)[0]
    cp = tmp_path / "c.yaml"
    assert "competence" not in JB.load_thresholds(p, competence_path=cp)[0]
    JC.write_competence(JC.assess(recs_(mode="good")), {"alpha": 0.05}, cp)
    assert cp.read_text(encoding="utf-8").startswith("# Sinh bởi scripts/run_jev_competence.py")
    c = JB.load_thresholds(p, competence_path=cp)[0]["competence"]
    assert c["decision"]["admitted"] is True and set(c) == {"decision", "view_trust", "alert"}
