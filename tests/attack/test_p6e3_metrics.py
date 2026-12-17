"""Red-team: chỉ số/hiệu chỉnh/báo cáo Jev (`app/backtest/jev_eval.py`, `jev_report.py`). Hàm thuần, không mạng, không DB.

Mỗi test một lỗi; docstring: kịch bản → kết quả đúng mong đợi."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_jev_backtest import ans, rec

from app.backtest import jev_eval as JE
from app.dss.decision.judge import judge
from app.dss.monitoring.jev_client import JevResult
from app.dss.types import Candidate

TH_CAL = {"theta_hi": 0.3, "theta_lo": 0.3, "theta_alert": 0.5}


def test_jev_metrics_crashes_on_labeled_moc_without_feasible_candidate():
    """Kịch bản: một mốc BLOCKED (mọi phương án, kể cả HOLD, trượt luật cứng) nhưng vẫn đủ H phiên sau nên build_records gắn U
    (U được tính khi có dòng model.candidates, không xét passed). jev_metrics tính `best = max(U của phương án passed)` trên mọi
    mốc có U → max() của dãy rỗng.
    Mong đợi: jev_metrics không ném lỗi (mốc không có phương án khả thi bị bỏ khỏi regret), rate_BLOCKED = 1. Thực tế: ValueError,
    làm hỏng `split_metrics` → `store_jev_metrics` ở run_pairs (sau khi đã tiêu tiền gọi Jev) và cả `--stage report`/`calibrate`."""
    r = rec("2018-01-02", True, None, {"HOLD": 0.0, "MIN_VAR": 0.02, "BALANCED": 0.01}, rule=None, status="BLOCKED",
            portfolio="BLOCKED")
    for c in r["cands"].values():
        c["passed"] = False
    r["label_portfolio"] = r["label_action"] = None
    m = JE.jev_metrics([r])
    assert m["rate_BLOCKED"] == 1.0


def test_brier_ignores_wrong_predictions_when_probabilities_only_cover_choice():
    """Kịch bản: Jev trả Q_PORTFOLIO.probabilities chỉ gồm phương án nó chọn ({choice: 1.0}) — hợp lệ với validate_answers.
    jev_metrics lấy tập lớp = khoá của probabilities, nên mốc Jev chọn SAI (nhãn không nằm trong khoá) bị loại khỏi Brier
    (`if y in cl`), chỉ còn mốc đúng → Brier = 0 (hoàn hảo) dù top-1 = 50%.
    Mong đợi: lớp vắng mặt có p = 0; mốc đúng Brier 0, mốc sai Brier (1−0)² + (0−1)² = 2 → trung bình 1,0."""
    def a(pick):
        x = ans("REBALANCE", pick, conf=0.9)
        x["Q_PORTFOLIO"]["probabilities"] = {pick: 1.0}
        return x
    u_minvar = {"HOLD": 0.00, "MIN_VAR": 0.04, "BALANCED": 0.01}
    u_bal = {"HOLD": 0.00, "MIN_VAR": 0.01, "BALANCED": 0.04}
    recs = [rec("2018-01-02", True, a("MIN_VAR"), u_minvar), rec("2018-02-01", True, a("MIN_VAR"), u_bal)]
    m = JE.jev_metrics(recs)
    assert m["top1_portfolio"] == 0.5
    assert m["brier_portfolio"] == pytest.approx(1.0)


def test_ece_reports_perfect_calibration_for_out_of_range_probabilities():
    """Kịch bản: Jev bỏ `confidence`, trả probabilities âm (validate_answers/judge chỉ kiểm là số hữu hạn) và chọn sai ở mọi mốc.
    confidence() lấy max(probabilities) = −0,2 → bin = int(−2) không thuộc bin nào nhưng vẫn tính vào mẫu số → ECE = 0,0
    ("hiệu chỉnh hoàn hảo") cho dữ liệu rác.
    Mong đợi: độ tin cậy ngoài [0, 1] bị loại (ECE None khi không còn mẫu hợp lệ) hoặc được kẹp vào [0, 1] (ECE > 0) — không bao
    giờ 0,0 khi mọi dự đoán sai."""
    def a():
        x = ans("REBALANCE", "BALANCED", conf=0.9)
        del x["Q_PORTFOLIO"]["confidence"]
        x["Q_PORTFOLIO"]["probabilities"] = {"BALANCED": -0.2, "MIN_VAR": -0.5}
        return x
    U = {"HOLD": 0.00, "MIN_VAR": 0.04, "BALANCED": 0.01}
    m = JE.jev_metrics([rec("2018-01-02", True, a(), U), rec("2018-02-01", True, a(), U)])
    assert m["top1_portfolio"] == 0.0
    assert m["ece_portfolio"] is None or m["ece_portfolio"] > 0


def _cands():
    return [Candidate(n, np.zeros(1), {"vol_h": v}, True)
            for n, v in (("HOLD", 0.10), ("MIN_VAR", 0.05), ("CONSERVATIVE", 0.06), ("BALANCED", 0.08))]


def test_simulate_decision_diverges_from_live_judge_when_reask_probabilities_partial():
    """Kịch bản: lúc SHADOW Q_VIEW_TRUST = 0,2 ≤ θ_lo → hỏi lại Q_PORTFOLIO với tập {MIN_VAR, CONSERVATIVE}; Jev trả lời hợp lệ
    (choice MIN_VAR, confidence 0,9) nhưng probabilities chỉ có {MIN_VAR} (bỏ lớp xác suất 0). build_records đặt
    reask_set = sorted(khoá probabilities) = ['MIN_VAR'] ≠ tập đã hỏi → simulate_decision coi như không có câu trả lời hỏi lại
    → JEV_UNAVAILABLE, trong khi Judge thật (cùng câu trả lời, cùng θ) cho PASS → MIN_VAR.
    Mong đợi: chạy lại offline với đúng θ của lần chạy phải tái lập quyết định thật (dùng tập đã hỏi, không suy từ probabilities);
    nếu không, regret/tỷ lệ INCONCLUSIVE dùng để chọn θ_hi bị lệch."""
    main = ans("REBALANCE", "BALANCED", conf=0.9, trust=0.2)
    reask = {"Q_PORTFOLIO": {"type": "choice", "choice": "MIN_VAR", "confidence": 0.9, "probabilities": {"MIN_VAR": 0.9}}}
    live = judge(False, JevResult("OK", main), _cands(), TH_CAL, lambda allowed: JevResult("OK", reask))
    assert live.status == "PASS" and live.portfolio == "MIN_VAR"
    r = rec("2018-01-02", True, main, {"HOLD": 0.0, "MIN_VAR": 0.01, "CONSERVATIVE": 0.0, "BALANCED": 0.0})
    r["cands"] = {c.name: {"passed": True, "vol_h": c.metrics["vol_h"]} for c in _cands()}
    r["reask"], r["reask_set"] = reask, sorted(reask["Q_PORTFOLIO"]["probabilities"])
    assert JE.simulate_decision(r, TH_CAL) == ("PASS", "MIN_VAR")


def test_simulate_decision_reports_blocked_moc_as_jev_unavailable():
    """Kịch bản: mốc BLOCKED thật (không còn phương án khả thi → run_gate không gọi Jev, answers = None). simulate_decision trả
    JEV_UNAVAILABLE cho mọi mốc không có answers.
    Mong đợi: trạng thái mô phỏng = BLOCKED (như quyết định thật); nếu không, rate_JEV_UNAVAILABLE bị thổi phồng và rate_BLOCKED
    luôn 0 ở các bảng 'Judge chạy lại' (calibration_report mục 4) và trong lưới chọn θ_hi."""
    r = rec("2018-01-02", True, None, {}, rule=None, status="BLOCKED", portfolio="BLOCKED")
    for c in r["cands"].values():
        c["passed"] = False
    assert JE.simulate_decision(r, TH_CAL)[0] == "BLOCKED"


def test_verdict_lines_concludes_superiority_on_periods_where_theta_saw_the_data():
    """Kịch bản: θ được hiệu chỉnh trên nhãn ex-post 2018–2021 (dùng giá sau t), rồi ENFORCE quyết định ở chính các mốc 2018–2021
    với θ đó → quyết định tại t dùng dữ liệu > t (bất biến mục 0). verdict_lines vẫn tự sinh câu kết luận
    'DSS-Jev hơn hệ luật theo Sharpe' cho giai đoạn 'trong mẫu 2018–2021' và 'toàn kỳ' (gồm phần trong mẫu). Tương tự,
    store_jev_metrics ghi chỉ số Jev tiêu đề (bảng proposed_vs_baseline.md) từ `all` thay vì ngoài mẫu.
    Mong đợi: chỉ kết luận hơn/kém trên ngoài mẫu (2022–nay); giai đoạn có nhìn trước không được sinh câu kết luận."""
    from app.backtest import jev_report as JR
    pin, pout = list(JR.PER)
    perf = {}
    for p, (sr, sj) in ((pin, (0.4, 1.2)), (pout, (0.5, 0.3)), ("toàn kỳ", (0.45, 0.8))):
        perf[(p, "R")] = {"sharpe": sr, "ann_return": 0.1, "mdd": 0.2}
        perf[(p, "J")] = {"sharpe": sj, "ann_return": 0.1, "mdd": 0.2}
    lines = JR.verdict_lines(perf, {})
    leaky = [x for x in lines if x.startswith((f"- {pin}", "- toàn kỳ")) and "→ DSS-Jev hơn hệ luật" in x]
    assert not leaky, leaky
