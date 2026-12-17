"""Few-shot mốc tương tự cho Jev (bộ câu hỏi v2): truy hồi không rò rỉ tương lai, payload ẩn danh, v1 giữ nguyên, dạng ví dụ.
MockJev, không mạng."""
import json
import re

import pandas as pd
import test_jev_backtest as TJ
from test_backtest import TICK

from app.backtest import jev_backtest as JB
from app.backtest import jev_report as JR
from app.config import load_questions
from app.dss.monitoring import analogs as AN
from app.dss.monitoring.jev_client import MockJev

env = TJ.env
mock_answers = TJ.mock_answers


def run_v(env, version, run_id):
    c, s, views, _ = env
    st = JB.jev_settings(questions_version=version)
    st["portfolio"].update(s["portfolio"])
    st["profiles"]["Cân bằng"]["g_max"] = s["profiles"]["Cân bằng"]["g_max"]
    st["backtest"] = s["backtest"]
    m = MockJev(mock_answers())
    res = JB.run_strategy(c, "R_shadow", "B3", views["B3"], st, m, run_id)
    return m, res


def feat(x):
    return {f: x for f in AN.FEATURES}


def test_nearest_analogs_only_labelled_by_now_and_k_shape():
    """Mốc có i_label > i_now (nhãn chưa thực hiện) hoặc không nhãn bị loại; trả ≤ k ví dụ gần nhất, đúng dạng."""
    pool = [{"i_label": 10, "feat": feat(0.0), "label": "MIN_VAR"}, {"i_label": 20, "feat": feat(1.0), "label": "GROWTH"},
            {"i_label": 99, "feat": feat(1.01), "label": "MAX_RET"}, {"i_label": 5, "feat": feat(1.02), "label": None},
            {"i_label": 30, "feat": feat(5.0), "label": "BALANCED"}, {"i_label": 40, "feat": feat(9.0), "label": "MIN_VAR"}]
    out = AN.nearest_analogs(feat(1.0), pool, i_now=50, k=3)
    assert [o["best_option"] for o in out] == ["GROWTH", "MIN_VAR", "BALANCED"]
    assert all(set(o) == {"features", "best_option", "distance"} and set(o["features"]) == set(AN.FEATURES) for o in out)
    assert AN.nearest_analogs(feat(1.0), pool, i_now=0) == []


def test_v2_adds_analogs_without_future_leak(env):
    """Đầu độc giá sau mốc 90: state các mốc 70 và 90 (nhãn dùng giá ≤ t) không đổi; mốc 90 có đúng 1 ví dụ, mốc 110 có 2."""
    c = env[0]
    m1, _ = run_v(env, "v2", "fs1")
    c.execute("UPDATE market.prices_daily SET adj_close = adj_close * 3, close = close * 3 WHERE date > ?",
              [str(pd.bdate_range("2023-01-02", periods=130)[95].date())])
    m2, _ = run_v(env, "v2", "fs2")
    s1, s2 = [x[0] for x in m1.calls], [x[0] for x in m2.calls]
    assert [len(s.get("analogs", [])) for s in s1] == [0, 1, 2]
    assert s1[:2] == s2[:2] and s1[2] != s2[2]


def test_v2_payload_anonymous_and_example_shape(env):
    """Payload v2 không có ngày, mã, giá tuyệt đối; ví dụ chỉ gồm đặc trưng + phương án + khoảng cách."""
    c = env[0]
    m, _ = run_v(env, "v2", "fs3")
    prices = {round(p[0]) for p in c.execute("SELECT DISTINCT adj_close FROM market.prices_daily").fetchall()}
    for state, q in m.calls:
        text = json.dumps({"state": state, "questions": q}, ensure_ascii=False)
        assert not re.search(r"\d{4}-\d{2}-\d{2}", text) and not any(re.search(rf"\b{t}\b", text) for t in TICK)
        assert not prices & {round(float(x)) for x in re.findall(r"\d+\.?\d*", text) if float(x) >= 1000}
        for a in state.get("analogs", []):
            assert set(a) == {"features", "best_option", "distance"} and a["best_option"] in {"HOLD", "MIN_VAR", "CONSERVATIVE", "BALANCED", "GROWTH", "MAX_RET"}


def test_v1_unchanged_no_analogs_and_same_questions(env):
    """v1: state không có khoá analogs, bộ câu hỏi không nhắc analogs; v2 khác v1 chỉ ở hướng dẫn (cùng tập lựa chọn)."""
    m, _ = run_v(env, "v1", "fs4")
    assert all("analogs" not in s for s, _ in m.calls) and "analogs" not in json.dumps(load_questions("v1"))
    v1, v2 = load_questions("v1")["questions"], load_questions("v2")["questions"]
    assert {k: q["criteria"] for k, q in v1.items()} == {k: q["criteria"] for k, q in v2.items()}
    assert "analogs" in v2["Q_PORTFOLIO"]["instructions"]


def test_fewshot_report_uses_common_dates(env, tmp_path):
    """Báo cáo so sánh chạy trên các mốc chung của hai run đã lưu và có đủ phần."""
    c = env[0]
    for rid, ver in (("jevS_a_R_shadow", "v1"), ("jevS_b_R_shadow", "v2")):
        _, res = run_v(env, ver, rid)
        JB.save_records(c, rid, JB.build_records(c, rid, "R_shadow", "B3", res, env[2], env[1]))
    p = JR.build_fewshot(c, "b", "a", out=tmp_path / "r.md")
    t = p.read_text(encoding="utf-8")
    assert "3 mốc chung" in t and "Phân bố lựa chọn" in t and "Số request" in t
