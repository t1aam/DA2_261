import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("p17dss", Path(__file__).resolve().parents[1] / "scripts" / "run_p17_dss_eval.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def rec(choice, label, pc_=1.0, u=(0.02, 0.01)):
    return {"date": "2023-01-02", "rule_portfolio": "BALANCED", "label_action": label, "label_portfolio": None,
            "U": {"HOLD": u[0], "BALANCED": u[1]}, "cands": {"HOLD": {"passed": True}, "BALANCED": {"passed": True}},
            "answers": {"Q_ACTION": {"choice": choice, "probabilities": {"HOLD": pc_, "REBALANCE": 1 - pc_}}}}


def test_risk_coverage_fake():
    recs = [rec("HOLD", "HOLD", 0.9), rec("HOLD", "REBALANCE", 0.6), rec("HOLD", "HOLD", 0.3)]
    items = M.rc_items(recs, "action")
    assert [round(x[0], 1) for x in items] == [0.9, 0.6, 0.3]
    out = {p[0]: p for p in M.risk_coverage(items, (0.0, 0.5, 0.95))}
    assert out[0.0][1] == 1.0 and abs(out[0.0][2] - 1 / 3) < 1e-12
    assert abs(out[0.5][1] - 2 / 3) < 1e-12 and out[0.5][2] == 0.5
    assert abs(out[0.0][3] - 0.01) < 1e-12
    assert out[0.95][1] == 0.0 and out[0.95][2] is None and out[0.95][4] == 0


def test_risk_coverage_empty():
    assert M.risk_coverage([], (0.5,))[0][1] is None
