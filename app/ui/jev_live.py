"""Hỏi Jev tham khảo trên giao diện: MỘT lượt gọi Jev thật cho tình huống hiện tại của người dùng, chỉ để xem Jev nghĩ gì.

- Đúng chuỗi bước của DSS-Jev ENFORCE trong backtest (`jev_gate.run_gate`): phương án → 9 luật cứng → state ẩn danh (cùng dạng
  với lúc hiệu chỉnh nên θ và hiệu chỉnh xác suất đã fit vẫn áp dụng được) → Jev → Judge (θ đã hiệu chỉnh) → chính sách → luật
  cứng lần cuối. Jev chỉ CHỌN trong phương án đã qua luật cứng, không tạo tỷ trọng.
- KHÔNG ghi `dss.decisions`/`dss.orders`/`model.candidates`; khuyến nghị chính thức vẫn là của hệ luật (trang Khuyến nghị, Jev OFF).
  Chỉ `dss.jev_calls` được ghi (do JevClient, để tính ngân sách `JEV_BUDGET_USD` như mọi lời gọi khác).
- State live thiếu `forecast_quality` (tỷ lệ đúng chiều cuốn chiếu cần chuỗi view lịch sử theo mốc của backtest) và
  `pnl_since_rebalance` = 0: khác backtest ở hai trường này.
"""
from __future__ import annotations

import copy
import json
import os
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from app.backtest.jev_backtest import load_thresholds, regime, view_summary
from app.backtest.jev_competence import COMPETENCE_FILE
from app.config import load_env, load_settings
from app.db import repository
from app.dss.decision.calibration import ACTION_CLASSES, calibrated_conf  # noqa: F401
from app.dss.decision.jev_gate import run_gate
from app.dss.monitoring.jev_client import ENV_BUDGET, ENV_KEY, JevClient
from app.dss.optimization.candidates import generate_candidates


@dataclass
class JevLive:
    """Kết quả một lượt hỏi Jev tham khảo."""
    run_id: str
    decision: object
    rule_portfolio: str | None
    calls: list = field(default_factory=list)
    thresholds: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def usd(self):
        """Tổng chi phí thật của lượt hỏi (cache = 0)."""
        return float(sum(c["usd"] or 0.0 for c in self.calls if not c["cache_hit"]))

    @property
    def main(self):
        """Câu trả lời đủ câu hỏi (lời gọi OK đầu tiên có Q_ACTION) hoặc None."""
        return next((c["answers"] for c in self.calls if c["status"] == "OK" and "Q_ACTION" in (c["answers"] or {})), None)


def budget_status(conn, env=None):
    """(gọi được không, lý do, đã tiêu USD, ngân sách USD | None) — kiểm trước khi hiện nút, không gửi request.
    `env` None → nạp `.env` (không ghi đè biến đã đặt, nên bản demo công khai với JEV_BUDGET_USD=0 vẫn bị khoá) rồi đọc os.environ:
    trang Khuyến nghị không tự gọi load_env, thiếu bước này thì tiến trình Streamlit mới mở không thấy khoá."""
    if env is None:
        load_env()
        env = os.environ
    spent = float(conn.cursor().execute("SELECT COALESCE(SUM(usd), 0) FROM dss.jev_calls WHERE NOT cache_hit").fetchone()[0])
    try:
        budget = float(env[ENV_BUDGET]) if env.get(ENV_BUDGET) else None
    except ValueError:
        budget = 0.0
    if not env.get(ENV_KEY):
        return False, "no_key", spent, budget
    if budget is None:
        return False, "no_budget", spent, budget
    if not spent < budget:
        return False, "budget", spent, budget
    return True, None, spent, budget


def live_cfg(b, thresholds=None, mode="ENFORCE"):
    """cfg của bundle với Jev `mode` (mặc định ENFORCE) + θ/hiệu chỉnh xác suất từ `config/jev_thresholds_calibrated.yaml` (bản sao, không đổi b.cfg)."""
    cfg = copy.deepcopy(b.cfg)
    th = thresholds if thresholds is not None else load_thresholds(competence_path=COMPETENCE_FILE)[0]
    cfg["settings"]["jev"]["mode"] = mode
    cfg["settings"]["jev"]["thresholds"] = th
    return cfg


def intraday_jev(conn, b, mode=None, client=None):
    """(cfg, client, extras, mode) cho vòng quyết định trong phiên theo `jev.mode` của cấu hình (`mode` ghi đè để test): OFF → cfg của bundle,
    không client; SHADOW/ENFORCE → JevClient thật (chỉ Jev TypeSafe, chốt chặn trong `ask`; thiếu khoá/ngân sách → JEV_UNAVAILABLE → hệ luật)."""
    mode = mode or load_settings()["jev"]["mode"]
    if mode == "OFF":
        return b.cfg, None, None, "OFF"
    cfg = live_cfg(b, mode=mode)
    if client is None:
        load_env()
        client = JevClient(conn, cfg["settings"])
    return cfg, client, live_extras(conn, b), mode


def live_extras(conn, b):
    """kwargs cho build_state như backtest (chế độ thị trường, tóm tắt view; ẩn danh) từ dữ liệu ≤ ngày dữ liệu của bundle."""
    as_of = b.ctx.as_of
    idx = repository.load_index(as_of, conn=conn)["VN30"]
    ret = repository.load_returns(as_of, conn=conn)
    ret = ret[[t for t in b.ctx.tickers if t in ret.columns]]
    out = {"market_regime": regime(idx, ret), "anonymous": True, "pnl_since_rebalance": 0.0}
    if b.view is not None and len(b.view.q):
        out["views"] = view_summary(b.view)
    return out


def with_reject_cost(th, d):
    """Ngưỡng θ theo chi phí từ chối d (Chow nhị phân: chấp nhận khi xác suất ≥ 1−d): θ_hi = 1−d, θ_lo = min(θ_lo cũ, d). Bản sao."""
    return {**th, "theta_hi": 1.0 - d, "theta_lo": min(th["theta_lo"], d)}


def reject_kwargs(setup):
    """kwargs của `ask_jev` từ thiết lập: chỉ truyền d khi người dùng đặt (không đặt → dùng mặc định của `ask_jev`)."""
    return {} if setup.reject_cost is None else {"reject_cost": setup.reject_cost}


def ask_jev(conn, b, client=None, thresholds=None, reject_cost=None):
    """Một lượt hỏi Jev tham khảo cho bundle `b`; `client` thay được để test (mặc định JevClient thật theo settings).
    `reject_cost` (d của người dùng, theo phiên) ghi đè θ_hi/θ_lo của ngưỡng; không ghi file cấu hình."""
    if reject_cost is not None:
        thresholds = with_reject_cost(thresholds if thresholds is not None else load_thresholds(competence_path=COMPETENCE_FILE)[0],
                                      reject_cost)
    cfg = live_cfg(b, thresholds)
    if client is None:
        load_env()
        client = JevClient(conn, cfg["settings"])
    run_id = f"uijev_{b.ctx.as_of}_{uuid.uuid4().hex[:6]}"
    t0 = time.perf_counter()
    cands = generate_candidates(b.ctx, b.mu, b.sigma, b.inp.pi, b.inp.hist, settings=cfg["settings"])
    d = run_gate(b.ctx, cands, client, cfg, extras=live_extras(conn, b), run_id=run_id)
    rows = conn.cursor().execute("SELECT answers, model_version, usd, latency_ms, status, cache_hit FROM dss.jev_calls WHERE run_id = ? "
                                 "ORDER BY rowid", [run_id]).fetchall()
    calls = [{"answers": json.loads(a) if isinstance(a, str) else a, "model": m, "usd": u, "latency_ms": ms, "status": s,
              "cache_hit": bool(ch)} for a, m, u, ms, s, ch in rows]
    return JevLive(run_id, d, d.rule_portfolio, calls, cfg["settings"]["jev"]["thresholds"], time.perf_counter() - t0)


def probs_table(ans, key):
    """{lựa chọn: xác suất} của câu `key` sắp giảm dần (rỗng nếu không có)."""
    p = ((ans or {}).get(key) or {}).get("probabilities") or {}
    return dict(sorted(((k, float(v)) for k, v in p.items() if isinstance(v, (int, float)) and np.isfinite(v)), key=lambda x: -x[1]))
