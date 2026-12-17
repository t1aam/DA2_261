"""Ablation chính sách hệ luật: vì sao R/R_B4 thua B3/B4 và B5.

R khác B3 ở chính sách chọn phương án (`app/dss/decision/rule_decision.py`): cảnh báo mềm R12 (CVaR vượt ngưỡng hồ sơ) hoặc R14
(drawdown vượt ngưỡng) → REDUCE_RISK sang MIN_VAR; R10 (turnover), R12, R13 (dự báo yếu), R14 trên BALANCED → HOLD thay vì tái cân
bằng. Mỗi biến thể bỏ cảnh báo của một nhóm luật mềm khỏi đầu vào của `rule_decision` (luật cứng và lệnh giữ nguyên), replay view đã
lưu của run hiện hành (không huấn luyện lại, không gọi Jev) trên một BẢN SAO DB để các run thử không lẫn vào báo cáo chính.
"""
from __future__ import annotations

import contextlib
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from app.backtest import experiments as E
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine

VARIANTS = {
    "đầy đủ": set(),
    "bỏ R10": {"R10"},
    "bỏ R12": {"R12"},
    "bỏ R13": {"R13"},
    "bỏ R14": {"R14"},
    "bỏ R12+R14": {"R12", "R14"},
    "bỏ mọi luật mềm": {"R10", "R11", "R12", "R13", "R14"},
}
PAIRS = (("B3", "R"), ("B4", "R_B4"))
SPLIT = "2022-01-01"


@contextlib.contextmanager
def ignore_soft(rule_ids):
    """Trong khối `with`, `jev_gate.rule_decision` không thấy cảnh báo mềm của `rule_ids` (luật cứng không đổi)."""
    from app.dss.decision import jev_gate
    orig = jev_gate.rule_decision
    jev_gate.rule_decision = lambda feas, soft, *a, **kw: orig(feas, [e for e in soft if e.rule_id not in rule_ids], *a, **kw)
    try:
        yield
    finally:
        jev_gate.rule_decision = orig


def split_sharpe(nav, split=SPLIT):
    """(Sharpe trong mẫu < split, ngoài mẫu ≥ split) từ NAV ngày, r_f = 0, ×√252, ddof = 1."""
    r = nav.pct_change().dropna()
    f = lambda x: float(x.mean() / x.std(ddof=1) * 252 ** 0.5) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")
    return f(r[r.index < split]), f(r[r.index >= split])


def action_counts(conn, run_id):
    """{hành động: số mốc} của chiến lược hệ luật trong run (dss.decisions)."""
    return dict(conn.execute("SELECT action, COUNT(*) FROM dss.decisions WHERE run_id = ? GROUP BY 1", [run_id]).fetchall())


def run(db_path=None, variants=VARIANTS, sources=None, log=print, workdir=None):
    """Chạy mọi biến thể × (B3→R, B4→R_B4) trên bản sao DB; trả (DataFrame kết quả, dict NAV {(biến thể, chiến lược): Series}, nguồn)."""
    src_db = Path(db_path or engine.db_path())
    tmp = Path(workdir or tempfile.mkdtemp(prefix="rule_abl_"))
    tmp.mkdir(parents=True, exist_ok=True)
    copy = tmp / "ablation.duckdb"
    shutil.copy2(src_db, copy)
    wal = src_db.with_name(src_db.name + ".wal")
    if wal.exists():
        shutil.copy2(wal, copy.with_name(copy.name + ".wal"))
    conn = engine.get_conn(copy)
    try:
        src = sources or E.resolve_sources(conn)
        views = {"B3": E.load_views(conn, src["B3"], "B3"), "B4": E.load_views(conn, src["B4"], "B4")}
        s = load_settings()
        rows, navs = [], {}
        for name, ign in variants.items():
            for m, r in PAIRS:
                cls = E.replay_class(m, views[m], tau=s["portfolio"]["tau_bl"], h=s["portfolio"]["rebalance_every_h"],
                                     train_start=s["backtest"]["train_start"])
                rid = f"abl_{m}_{len(rows)}"
                with ignore_soft(ign):
                    bt = run_backtest({m: cls}, strategies=[m, r], settings=s, run_id=rid, conn=conn)
                nav = E.load_nav(conn, [rid])[0][r]
                navs[(name, r)] = nav
                if name == "đầy đủ":
                    navs[("mô hình", m)] = E.load_nav(conn, [rid])[0][m]
                p = bt.metrics[r]["performance"]
                ins, oos = split_sharpe(nav)
                acts = action_counts(conn, rid)
                rows.append({"biến thể": name, "chiến lược": r, "bỏ luật": " ".join(sorted(ign)) or "–",
                             "sharpe": p["sharpe"], "ann_return": p["ann_return"], "mdd": p["mdd"],
                             "turnover_annual": p.get("turnover_annual"),
                             "sharpe_trong_mau": ins, "sharpe_ngoai_mau": oos, **{f"mốc {k}": v for k, v in sorted(acts.items())},
                             "run_id_tam": rid})
                log(f"{name} {r}: Sharpe {p['sharpe']:.3f}")
        return pd.DataFrame(rows), navs, src
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
