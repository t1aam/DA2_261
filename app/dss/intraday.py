"""Vòng quyết định trong phiên (sinh phương án → loại vi phạm luật cứng → chọn → sinh lệnh khi theo dõi trong phiên).

Chỉ GHÉP hàm sẵn có, không đổi logic quyết định nào: giá khớp hiện tại + nhận định (nowcast B4 hoặc view lưu) → `strategies.bl_posterior` (BL dạng
đóng) → `generate_candidates` (đường nhanh `fast_path`) → `run_gate` (14 luật, Jev, luật cuối) → `make_orders` (lô 100). Không ghi DuckDB.

Chỉ gọi Jev khi trạng thái quyết định đổi: khoá = (tập phương án qua luật cứng, cảnh báo mềm theo phương án, quyết định hệ luật,
phương án E[U] lớn nhất). Khoá không đổi → dùng lại câu trả lời Jev trước (đúng bộ câu hỏi), không gọi. Khoá tính từ metrics phương án.
Khuyến nghị chỉ tham khảo; khuyến nghị chính thức chốt theo giá đóng cửa (`session.decide_session`).
"""
import copy
import time
from dataclasses import dataclass, field, replace

import numpy as np

from app.data import intraday_store as store
from app.dss.decision.jev_gate import run_gate
from app.dss.decision.rule_decision import rule_decision
from app.dss.optimization.candidates import generate_candidates
from app.dss.orders import make_orders
from app.dss.rules.engine import apply_hard_rules, current_weights, get_cfg, soft_warnings
from app.models import strategies as S

CSV = "intraday_decide.csv"


@dataclass
class IntradayState:
    """Trạng thái giữa các tick: khoá quyết định trước, câu trả lời Jev đã có và bộ đếm."""
    key: object = None
    cache: dict = field(default_factory=dict)
    ticks: int = 0
    jev_called: int = 0
    jev_reused: int = 0
    last_jev_ms: float | None = None


@dataclass
class IntradayResult:
    """Kết quả một tick: quyết định, lệnh, khoá, số lần gọi/dùng lại Jev và thời gian (ms)."""
    decision: object
    orders: list
    ctx: object
    key: tuple
    key_changed: bool
    jev_called: int
    jev_reused: int
    timing: dict
    jev_status: str = "OFF"
    jev_ms: float | None = None


class GatedClient:
    """Bọc client Jev: trả lại câu trả lời OK đã lưu (cùng bộ câu hỏi) khi khoá quyết định không đổi; lỗi không được lưu (lần sau thử lại)."""

    def __init__(self, client, st):
        self.client, self.st, self.called, self.reused, self.ms = client, st, 0, 0, 0.0

    def ask(self, state, questions, run_id=None, as_of=None):
        """Cùng giao diện `ask` với JevClient/MockJev."""
        ck = tuple(sorted(questions))
        if ck in self.st.cache:
            self.reused += 1
            return copy.deepcopy(self.st.cache[ck])
        t = time.perf_counter()
        r = self.client.ask(state, questions, run_id=run_id, as_of=as_of)
        self.ms += (time.perf_counter() - t) * 1000
        self.called += 1
        if getattr(r, "status", None) == "OK":
            self.st.cache[ck] = copy.deepcopy(r)
        return r


def decision_key(ctx, cands, soft, rule_dec):
    """Khoá thay đổi quyết định (hàm thuần của `passed_hard_rules`, cảnh báo mềm, quyết định hệ luật, E[U])."""
    feas = tuple(c.name for c in cands if c.passed_hard_rules)
    warn = tuple(sorted((e.candidate or "-", e.rule_id) for e in soft))
    eu = {c.name: c.metrics["exp_ret_h"] - (0.0 if c.name == "HOLD" else c.metrics.get("est_cost") or 0.0)
          - ctx.risk_lambda / 2 * c.metrics["vol_h"] ** 2
          for c in cands if c.passed_hard_rules and c.metrics.get("exp_ret_h") is not None and c.metrics.get("vol_h") is not None}
    best = min(eu, key=lambda n: (-eu[n], n)) if eu else None
    return feas, warn, (rule_dec.portfolio, rule_dec.action), best


def jev_status(mode, verdict, called, reused):
    """Trạng thái Jev của một tick: OFF (tắt), UNAVAILABLE (lỗi → hệ luật), CALLED (đã gọi), REUSED (dùng lại), IDLE (không gọi, không có gì để hỏi)."""
    if mode == "OFF":
        return "OFF"
    if getattr(verdict, "status", None) == "JEV_UNAVAILABLE":
        return "UNAVAILABLE"
    return "CALLED" if called else "REUSED" if reused else "IDLE"


def live_context(ctx, live_prices):
    """Bối cảnh với giá khớp hiện tại (mã thiếu giá giữ giá cũ); số cổ phiếu và tiền mặt giữ nguyên, NAV tính lại."""
    def one(t, p):
        v = live_prices.get(t)
        return float(v) if v is not None and np.isfinite(v) and v > 0 else float(p)
    px = np.array([one(t, p) for t, p in zip(ctx.tickers, ctx.prices, strict=True)], dtype=float)
    return replace(ctx, prices=px, nav=float(np.sum(ctx.shares * px) + ctx.cash))


def decide_intraday(bundle, live_prices, view, st, client=None, *, cfg=None, t_recv=None, ms_nowcast=0.0, deadline_ms=None, run_id=None,
                     extras=None):
    """Một tick. `bundle`: `ui.data.Bundle` dựng một lần từ DB; `live_prices`: {mã: giá khớp}; `view`: ViewSet (nowcast B4 hoặc view lưu; None → π);
    `st`: IntradayState (được cập nhật); `client`: JevClient/MockJev (None khi jev.mode = OFF); `extras`: kwargs build_state cho Jev; `t_recv`: perf_counter lúc nhận snapshot
    (không có → tính từ lúc vào hàm, cộng `ms_nowcast`). Trả IntradayResult; `timing` có ms_nowcast, ms_fast, ms_rules, ms_jev, ms_orders,
    ms_e2e và `deadline_met` (None nếu không đặt `deadline_ms`)."""
    t0 = time.perf_counter()
    cfg = get_cfg(cfg or bundle.cfg)
    ctx = live_context(bundle.ctx, live_prices)
    mu, sig = S.bl_posterior(bundle.inp, view, bundle.tau)
    cands = generate_candidates(ctx, mu, sig, bundle.inp.pi, bundle.inp.hist, settings=cfg["settings"])
    t1 = time.perf_counter()
    apply_hard_rules(cands, ctx, cfg)
    soft = soft_warnings(cands, ctx, cfg)
    rule_dec = rule_decision({c.name: c for c in cands if c.passed_hard_rules}, soft, next((c for c in cands if c.name == "HOLD"), None),
                             risk_lambda=ctx.risk_lambda, cost_k=cfg["settings"]["portfolio"].get("cost_amortization_k", 1),
                             cvar_reduce=cfg["settings"]["portfolio"].get("r12_reduce_risk", True),
                             dd_reduce=cfg["settings"]["portfolio"].get("r14_reduce_risk", True))
    key = decision_key(ctx, cands, soft, rule_dec)
    changed = key != st.key
    if changed:
        st.cache.clear()
    gated = GatedClient(client, st)
    t2 = time.perf_counter()
    d = run_gate(ctx, cands, gated, cfg, extras=extras, run_id=run_id)
    t3 = time.perf_counter()
    orders = make_orders(d.weights, ctx, cfg)[0] if d.source != "BLOCKED" and d.weights is not None else []
    t4 = time.perf_counter()
    st.key, st.ticks = key, st.ticks + 1
    st.jev_called, st.jev_reused = st.jev_called + gated.called, st.jev_reused + gated.reused
    if gated.called:
        st.last_jev_ms = gated.ms
    status = jev_status(cfg["settings"]["jev"]["mode"], d.verdict, gated.called, gated.reused)
    ms_rules = (t2 - t1) * 1000 + (t3 - t2) * 1000 - gated.ms
    e2e = (t4 - t_recv) * 1000 if t_recv is not None else (t4 - t0) * 1000 + ms_nowcast
    tm = {"ms_nowcast": ms_nowcast, "ms_fast": (t1 - t0) * 1000, "ms_rules": ms_rules, "ms_jev": gated.ms, "ms_orders": (t4 - t3) * 1000,
          "ms_e2e": e2e, "deadline_met": None if deadline_ms is None else e2e <= deadline_ms}
    return IntradayResult(d, orders, ctx, key, changed, gated.called, gated.reused, tm, status, st.last_jev_ms)


def log_tick(res, ts=None, jev_mode="OFF", label="MOCK"):
    """Ghi một dòng đo tick vào `runs/intraday_decide.csv` (hoặc `LATENCY_LOG_DIR`); `label` MOCK/REAL cho Jev."""
    d = res.decision
    store.append_csv(CSV, {"ts": ts, "portfolio": d.portfolio, "status": d.status, "source": d.source, "key_changed": res.key_changed,
                           "jev_mode": jev_mode, "jev_label": label, "jev_called": res.jev_called, "jev_reused": res.jev_reused,
                           "n_orders": len(res.orders), **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.timing.items()}})


def weights_table(res):
    """(mã → (hiện tại, mục tiêu)) cho mã đang giữ hoặc có tỷ trọng mục tiêu > 0; rỗng nếu BLOCKED."""
    d = res.decision
    if d.weights is None:
        return {}
    cur, tgt = current_weights(res.ctx), np.asarray(d.weights, dtype=float)
    return {t: (float(c), float(w)) for t, c, w in zip(res.ctx.tickers, cur, tgt, strict=True) if abs(c) > 1e-9 or abs(w) > 1e-9}
