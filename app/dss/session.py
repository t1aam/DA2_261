"""Một phiên quyết định end-to-end: phương án → luật → cổng Jev → luật lần cuối → lệnh → ghi DB.

Tính toán (kể cả gọi Jev) chạy TRƯỚC, ghi DB sau trong đúng một giao dịch `engine.write`. Nhờ vậy bản ghi `dss.jev_calls`
(do client tự commit riêng) vẫn còn khi giao dịch ghi quyết định rollback: ngân sách Jev dựa vào chúng.
Chạy lại cùng (`run_id`, ngày) thay thế chuỗi bản ghi cũ của đúng ngày đó (một run backtest có nhiều ngày), không nhân bản;
nếu quyết định cũ đã có bản duyệt trong `dss.approvals` thì từ chối (không xoá bản duyệt của người dùng).
Không được gọi trong `engine.write` đang mở: giao dịch ngoài rollback sẽ cuốn theo bản ghi chi phí Jev.
"""
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

from app.config import ROOT
from app.data import intraday_store as store
from app.db import engine
from app.dss.decision.jev_gate import run_gate
from app.dss.monitoring.state_builder import clean
from app.dss.optimization.candidates import generate_candidates
from app.dss.orders import make_orders
from app.dss.rules.engine import get_cfg


@dataclass
class SessionResult:
    """Kết quả một phiên quyết định."""
    run_id: str
    decision: object
    orders: list
    events: list
    warnings: list = field(default_factory=list)


@lru_cache(maxsize=1)
def git_commit():
    """Mã commit git hiện tại (None nếu không đọc được); đọc một lần mỗi tiến trình.

    Đọc thẳng `.git/HEAD` → ref (file lẻ hoặc `packed-refs`), KHÔNG gọi `git` qua subprocess: trên macOS, fork() từ tiến trình
    đã dùng mạng (Streamlit sau khi gọi bảng giá, client Jev) làm tiến trình con SIGSEGV trong Network.framework trước exec
    và hiện hộp thoại "Python quit unexpectedly".
    Bản gửi chạy thử không có `.git`: đọc file `GIT_COMMIT` do `scripts/package_release.py` ghi (mã commit nguồn, `-dirty` nếu
    lúc đóng gói còn thay đổi chưa commit)."""
    git = ROOT / ".git"
    try:
        if not git.exists() and (ROOT / "GIT_COMMIT").is_file():
            return (ROOT / "GIT_COMMIT").read_text(encoding="utf-8").strip() or None
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head or None
        ref = head[5:]
        if (git / ref).is_file():
            return (git / ref).read_text(encoding="utf-8").strip() or None
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            sha, _, name = line.partition(" ")
            if name == ref:
                return sha
    except OSError:
        pass
    return None


def _git_commit():
    return git_commit()


def _refuse_if_approved(conn, run_id, day):
    if conn.execute("SELECT 1 FROM dss.decisions d WHERE d.run_id = ? AND d.date = ? AND EXISTS "
                    "(SELECT 1 FROM dss.approvals a WHERE a.run_id = d.run_id)", [run_id, day]).fetchone():
        raise ValueError(f"run_id {run_id} ngày {day} đã có bản duyệt: không chạy lại, dùng run_id mới")


def decide_session(ctx, mu_bl, sigma_bl, pi, client, hist_returns=None, *, run_id=None, mode="live", cfg=None,
                   extras=None, conn=None):
    """`client`: JevClient hoặc MockJev; `extras`: kwargs thêm cho build_state; `mode`: 'live' | 'backtest'."""
    if mode not in ("live", "backtest"):
        raise ValueError(f"mode phải là 'live' hoặc 'backtest', nhận {mode!r}")
    if engine.in_write():
        raise RuntimeError("decide_session không được gọi trong engine.write đang mở (chi phí Jev có thể bị rollback)")
    t_start = time.perf_counter()
    cfg = get_cfg(cfg)
    run_id = run_id or uuid.uuid4().hex
    conn = conn or engine.get_conn()
    day = ctx.as_of
    _refuse_if_approved(conn, run_id, day)
    cands = generate_candidates(ctx, mu_bl, sigma_bl, pi, hist_returns, settings=cfg["settings"])
    d = run_gate(ctx, cands, client, cfg, extras=extras, run_id=run_id)
    events = list(d.events)
    orders = []
    if d.source != "BLOCKED" and d.weights is not None:
        orders, ev = make_orders(d.weights, ctx, cfg)
        events += ev

    jev = cfg["settings"]["jev"]
    t_write = time.perf_counter()
    with engine.write(conn):
        _refuse_if_approved(conn, run_id, day)
        conn.execute("INSERT INTO dss.runs (run_id, mode, config, git_commit) VALUES (?, ?, ?, ?) "
                     "ON CONFLICT (run_id) DO UPDATE SET mode = excluded.mode, config = excluded.config, "
                     "git_commit = excluded.git_commit",
                     [run_id, mode, json.dumps(clean({"jev": jev, "profile": ctx.profile})), _git_commit()])
        for t, col in (("model.candidates", "rebalance_date"), ("dss.rule_events", "date"), ("dss.decisions", "date"),
                       ("dss.orders", "date")):
            conn.execute(f"DELETE FROM {t} WHERE run_id = ? AND {col} = ?", [run_id, day])
        for c in cands:
            conn.execute("INSERT INTO model.candidates VALUES (?, ?, ?, ?, ?, ?)",
                         [run_id, day, c.name, [float(x) for x in c.weights], json.dumps(clean(c.metrics)),
                          c.passed_hard_rules])
        for i, e in enumerate(events):
            conn.execute("INSERT INTO dss.rule_events VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [run_id, day, i, e.rule_id, e.severity, e.candidate, e.message])
        w = None if d.weights is None else [float(x) for x in d.weights]
        conn.execute("INSERT INTO dss.decisions (run_id, date, judge_status, action, portfolio, source, final_weights, "
                     "needs_review, alert, reasons) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     [run_id, day, d.status, d.action, d.portfolio, d.source, w, d.needs_review, d.alert,
                      json.dumps(d.reasons)])
        for o in orders:
            conn.execute("INSERT INTO dss.orders VALUES (?, ?, ?, ?, ?, ?)",
                         [run_id, day, o.ticker, o.side, o.shares, o.est_value])
    if mode == "live":
        t_end = time.perf_counter()
        store.append_csv("decide_latency.csv", {
            "finished_at": datetime.now(store.ICT).replace(tzinfo=None).isoformat(timespec="milliseconds"), "run_id": run_id,
            "date": day, "jev_mode": jev["mode"], "elapsed_ms": round((t_end - t_start) * 1000, 3),
            "ms_compute": round((t_write - t_start) * 1000, 3), "ms_write": round((t_end - t_write) * 1000, 3), "status": d.status})
    return SessionResult(run_id, d, orders, events, [e for e in events if e.severity == "soft"])
