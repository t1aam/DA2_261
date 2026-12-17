"""Red-team: Judge/chính sách/luật cứng với câu trả lời Jev độc hại và số xấu. Không dùng mạng thật."""
import json

import httpx
import numpy as np
import pytest

from app.config import load_settings
from app.db import engine, migrate
from app.dss.decision.jev_gate import run_gate
from app.dss.monitoring.jev_client import JevClient
from app.dss.optimization.fast_path import candidates_batch
from app.dss.orders import make_orders
from app.dss.rules.engine import check_data, check_weights
from tests.test_judge import WEIGHTS, ans, cands, cfg_for
from tests.test_rules import ctx_

KEY = "sk-or-v1-ATTACKKEY-0000000000"


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "attack.duckdb")
    migrate.migrate(c)
    yield c
    engine.close()


def jev(conn, answers):
    """JevClient thật (có validate_answers) sau MockTransport trả `answers` dạng JSON (cho phép NaN/Infinity)."""
    def handler(request):
        body = {"answers": answers, "model": "typesafe/jev-1.14", "usage": {"input_tokens": 1, "output_tokens": 1}}
        return httpx.Response(200, content=json.dumps(body).encode())
    return JevClient(conn, load_settings(), api_key=KEY, transport=httpx.MockTransport(handler), sleep=lambda s: None)


def test_soft_blend_infinite_probability_yields_finite_feasible_weights(conn):
    """Kịch bản: blend=soft, Jev trả Q_PORTFOLIO.probabilities = {BALANCED: Infinity, GROWTH: 1} (JSON `Infinity`
    qua được validate_answers). apply_policy: mass = inf → p = inf/inf = NaN → w toàn NaN; check_weights không bắt NaN
    nên quyết định cuối source=JEV với w NaN. Đúng: w hữu hạn, là phương án qua luật cứng hoặc tổ hợp lồi của chúng."""
    a = ans(port="BALANCED", probs={"BALANCED": float("inf"), "GROWTH": 1.0})
    d = run_gate(ctx_(), cands(), jev(conn, a), cfg_for("ENFORCE", "soft"))
    assert d.weights is not None and np.all(np.isfinite(d.weights)), f"source={d.source}, w={d.weights}"


def test_nan_view_trust_is_not_accepted(conn):
    """Kịch bản: Jev trả Q_VIEW_TRUST.noul = NaN (validate_answers chấp nhận NaN là số). `NaN <= θ_lo` là False nên
    Judge không thu hẹp tập và PASS REBALANCE → BALANCED như thể tin cậy cao. Đúng: câu trả lời không hợp lệ →
    JEV_UNAVAILABLE → hệ luật."""
    a = ans(action="REBALANCE", port="BALANCED", trust=float("nan"))
    d = run_gate(ctx_(), cands(), jev(conn, a), cfg_for("ENFORCE"))
    assert d.status == "JEV_UNAVAILABLE" and d.source == "RULES", f"status={d.status}, source={d.source}"


def test_confidence_out_of_unit_interval_is_not_trusted(conn):
    """Kịch bản: Jev trả Q_ACTION.confidence = 7 và Q_PORTFOLIO.confidence = 1e9 (ngoài [0, 1]). Judge so thẳng với
    θ_hi = 0.5 nên PASS. Đúng: confidence ngoài [0, 1] là trả lời hỏng → không PASS (JEV_UNAVAILABLE hoặc INCONCLUSIVE)."""
    a = ans(action="REBALANCE", ac=7, port="GROWTH", pc=1e9)
    d = run_gate(ctx_(), cands(), jev(conn, a), cfg_for("ENFORCE"))
    assert d.status != "PASS" and d.source == "RULES", f"status={d.status}, source={d.source}"


def test_nan_weight_vector_fails_hard_rules():
    """Kịch bản: w = [NaN, 0.2, 0.2, 0.2, 0.2]. Mọi so sánh với NaN là False và w.sum()/w.min() = NaN nên R02–R06
    đều im lặng → phương án NaN qua luật cứng. Đúng: có ít nhất một sự kiện luật cứng (R04)."""
    w = np.array([np.nan, 0.2, 0.2, 0.2, 0.2])
    assert check_weights(w, ctx_(), cfg_for(), "X") != []


def test_nan_stale_sessions_is_blocked():
    """Kịch bản: số phiên trễ không tính được (NaN, ví dụ thiếu dữ liệu ngày cuối). `NaN > 1` là False → R01 không
    chặn. Đúng: không xác định được độ tươi dữ liệu → BLOCKED (R01)."""
    assert [e.rule_id for e in check_data(ctx_(stale_sessions=float("nan")), cfg_for())] == ["R01"]


def test_nan_target_does_not_liquidate_portfolio():
    """Kịch bản: tỷ trọng đích có một phần tử NaN (lọt qua check_weights). np.rint(NaN).astype(int) = INT64_MIN →
    lệnh bán khổng lồ, R09 cắt về toàn bộ số đã về → bán sạch mã đó. Đúng: không sinh lệnh bán từ tỷ trọng NaN."""
    target = WEIGHTS["BALANCED"].copy()
    target[0] = np.nan
    orders, _ = make_orders(target, ctx_(), cfg_for())
    assert not any(o.side == "SELL" and o.ticker == ctx_().tickers[0] for o in orders), orders


def test_fast_path_rejects_nan_mu():
    """Kịch bản: μ_BL có NaN (view hỏng). candidates_batch trả W chứa NaN mà không báo lỗi. Đúng: ném ValueError hoặc
    trả W hữu hạn — không âm thầm sinh phương án NaN."""
    mu = np.array([0.01, np.nan, 0.02, 0.015, 0.005])
    S = np.diag([0.04, 0.05, 0.03, 0.06, 0.02])
    try:
        W = candidates_batch(mu, S, [0.0, 1.0, np.inf], 0.3)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return
    assert np.all(np.isfinite(W)), W
