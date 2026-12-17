"""Jev định tuyến câu hỏi Trợ lý: câu hỏi Jev, bộ câu hỏi có nhãn, định tuyến, chấm theo đăng ký trước. Chỉ MockJev, không gọi mạng."""
import math

import pytest

from app.backtest import jev_router_eval as E
from app.dss.monitoring.jev_client import MockJev
from app.ui import assistant as A
from app.ui import jev_router as JR

SPEC = JR.load_spec("v1")
ROWS = E.load_dataset("v1")
KEY = {v: k for k, v in SPEC["kind"].items()}


def answer(kind, p):
    """Câu trả lời Jev giả cho lớp `kind` với xác suất p."""
    return {"Q_ROUTE": {"type": "choice", "choice": KEY[kind], "probabilities": {KEY[kind]: p}}}


def test_spec_classes_match_quick_and_other_first():
    crit = list(SPEC["questions"]["Q_ROUTE"]["criteria"])
    assert crit == list(SPEC["kind"])
    assert SPEC["kind"][crit[0]] == JR.OTHER
    assert set(SPEC["kind"].values()) == set(A.QUICK) | {JR.OTHER}


def test_dataset_ids_questions_labels():
    assert len({r["id"] for r in ROWS}) == len(ROWS) == 200
    assert len({r["question"].strip().lower() for r in ROWS}) == len(ROWS)
    labels = [r["label"] for r in ROWS]
    assert set(labels) == set(SPEC["kind"].values())
    assert min(labels.count(k) for k in set(labels)) >= 20


def test_split_is_stratified_half_and_deterministic():
    sp = E.split(ROWS)
    assert sp == E.split(ROWS) and set(sp) == {r["id"] for r in ROWS}
    for lab in {r["label"] for r in ROWS}:
        ids = [r["id"] for r in ROWS if r["label"] == lab]
        assert sum(sp[i] == "dev" for i in ids) == len(ids) // 2
    assert E.split(ROWS, seed=1) != sp


def test_parse_choice_probability_and_missing():
    assert JR.parse(answer("rui_ro", 0.83), SPEC) == ("rui_ro", 0.83)
    assert JR.parse({"Q_ROUTE": {"type": "choice", "choice": KEY["jev"]}}, SPEC) == ("jev", 0.0)
    assert JR.parse({"Q_ROUTE": {"type": "choice", "choice": "la"}}, SPEC) == (None, 0.0)
    assert JR.parse(None, SPEC) == (None, 0.0)


def test_route_threshold_other_and_unavailable():
    jev = MockJev(answer("du_lieu", 0.9))
    assert JR.route("Dữ liệu đã cập nhật chưa?", jev, SPEC, 0.7) == ("du_lieu", 0.9, None)
    assert jev.calls[0][0] == {"cau_hoi": "Dữ liệu đã cập nhật chưa?"}
    assert JR.route("x", MockJev(answer("du_lieu", 0.6)), SPEC, 0.7) == (None, 0.6, "below")
    assert JR.route("x", MockJev(answer("khac", 0.99)), SPEC, 0.5) == (None, 0.99, "khac")
    assert JR.route("x", MockJev(fail="timeout"), SPEC, 0.5) == (None, None, "timeout")


def test_metrics_counts_wrong_template_answers():
    y = ["rui_ro", "jev", "khac", "khac"]
    pred = ["rui_ro", "khac", "jev", "khac"]
    m = E.metrics(y, pred, [0.9, 0.9, 0.9, 0.9], 0.5)
    assert m == {"acc": 0.5, "coverage": 0.5, "answered": 2, "wrong": 1, "wrong_rate": 0.5}
    assert E.metrics(y, pred, [0.9, 0.9, 0.4, 0.9], 0.5)["wrong_rate"] == 0.0
    assert math.isnan(E.metrics(y, pred, [0.1] * 4, 0.5)["wrong_rate"])


def test_pick_theta_smallest_meeting_cap():
    y = ["rui_ro"] * 10 + ["khac"]
    pred = ["rui_ro"] * 10 + ["jev"]
    assert E.pick_theta(y, pred, [0.9] * 10 + [0.65]) == 0.7
    assert E.pick_theta(y, pred, [0.9] * 10 + [0.95]) is None


def test_wilson_and_mcnemar():
    lo, hi = E.wilson(0, 50)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.06 < hi < 0.08
    assert all(math.isnan(x) for x in E.wilson(0, 0))
    b, c, p = E.mcnemar_greater([True] * 8 + [False] * 2, [False] * 8 + [True] * 2)
    assert (b, c) == (8, 2) and p == pytest.approx(0.0546875)
    assert E.mcnemar_greater([True], [True])[2] == 1.0


def test_evaluate_perfect_router_enables_and_missing_counts_as_other():
    perfect = {r["id"]: (r["label"], 0.99) for r in ROWS}
    res = E.evaluate(ROWS, perfect)
    assert res["n_dev"] + res["n_test"] == 200 and res["theta_jev"] == 0.5
    assert res["jev"]["acc"] == 1.0 and res["jev"]["k1"] and res["enable"]
    none = E.evaluate(ROWS, {})
    assert none["jev"]["answered"] == 0 and not none["jev"]["k1"] and not none["enable"]


ON = {"assistant": {"jev_router": {"enabled": True, "version": "v1", "theta": 0.5}}}


def test_try_route_disabled_no_key_error_and_hit(monkeypatch):
    jev = MockJev(answer("backtest", 0.97))
    assert JR.try_route("x", None, {"assistant": {"jev_router": {"enabled": False, "version": "v1", "theta": 0.5}}}, jev) == (None, None)
    assert JR.try_route("x", None, {"assistant": {}}, jev) == (None, None) and not jev.calls
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    assert JR.try_route("x", None, ON) == (None, None)

    class Broken:
        def ask(self, *a, **k):
            raise OSError("db")
    assert JR.try_route("x", None, ON, Broken()) == (None, None)
    assert JR.try_route("Chiến lược nào tốt nhất?", None, ON, jev) == ("backtest", 0.97)
    assert JR.try_route("x", None, ON, MockJev(answer("khac", 0.99))) == (None, None)
    assert JR.try_route("x", None, ON, MockJev(fail="budget")) == (None, None)
