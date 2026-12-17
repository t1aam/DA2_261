"""Chọn cuốn chiếu (CC): tại mỗi mốc t_k, DSS dùng ứng viên (nguồn nhận định × biến thể luật mềm) có Sharpe cao nhất trên
`window` phiên kết thúc tại t_k, chỉ từ NAV ≤ t_k — cách hợp lệ để hỏi "có nên bỏ R12/R14, có nên dùng đặc trưng phái sinh" mà không
chọn cấu hình sau khi đã nhìn đoạn đánh giá.

Quy tắc cố định TRƯỚC khi chạy:
- Ứng viên: {B4, B3, B4F} × 7 biến thể luật mềm (rule_ablation.VARIANTS) = 21 chiến lược hệ luật, Jev OFF, replay view đã lưu.
- Điểm: Sharpe năm hoá của lợi suất ngày NAV (ddof 1) trên đúng `window` phiên cuối ≤ t_k; thiếu phiên → không xét.
- Không ứng viên nào có điểm → mặc định (B4, đầy đủ) = R_B4; hoà → giữ ứng viên đứng trước theo thứ tự (nguồn B4, B3, B4F; biến thể
  theo thứ tự VARIANTS).
- Một danh mục thật liên tục: tại t_k dùng view của nguồn được chọn và bỏ cảnh báo mềm theo biến thể được chọn; phí, thuế, T+2, lô 100
  tính đủ khi đổi ứng viên (cùng engine run_backtest).
Ứng viên chạy trên BẢN SAO DB (run tạm như rule_ablation); chiến lược CC ghi vào DB được chỉ định (run_id `cc_*`).
"""
from __future__ import annotations

import contextlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import experiments as E
from app.backtest import rule_ablation as RA
from app.backtest import stats as S
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine

SOURCES = ("B4", "B3", "B4F")
MODEL = {"B4": "B4", "B3": "B3", "B4F": "B4"}
RULE = {"B3": "R", "B4": "R_B4"}
WINDOW = 252
DEFAULT = ("B4", "đầy đủ")
SPLIT = RA.SPLIT
ANN = 252


def candidates(sources=SOURCES, variants=RA.VARIANTS):
    """Danh sách ứng viên theo thứ tự phá hoà."""
    return [(s, v) for s in sources for v in variants]


def trailing_sharpe(nav, day, window=WINDOW):
    """Sharpe năm hoá (r_f = 0, ddof 1) của lợi suất ngày trên đúng `window` phiên cuối có ngày ≤ `day`; thiếu phiên hoặc độ lệch
    chuẩn 0 → NaN. Chỉ đọc NAV ≤ day (NAV tại day là giá đóng cửa day, đã biết lúc ra quyết định ở cuối phiên day)."""
    r = nav[nav.index <= pd.Timestamp(day)].pct_change().dropna()
    if len(r) < window:
        return math.nan
    r = r.iloc[-window:]
    sd = float(r.std(ddof=1))
    return float(r.mean() / sd * math.sqrt(ANN)) if sd > 0 else math.nan


def choose(navs, day, window=WINDOW, order=None, default=DEFAULT):
    """(ứng viên, điểm) có điểm lớn nhất tại `day`; hoà giữ ứng viên đứng trước trong `order`; không ai có điểm → (default, NaN)."""
    best, best_s = default, -math.inf
    for c in order or list(navs):
        sc = trailing_sharpe(navs[c], day, window)
        if np.isfinite(sc) and sc > best_s:
            best, best_s = c, sc
    return best, (best_s if np.isfinite(best_s) else math.nan)


def composite_class(insts, navs, state, window=WINDOW, order=None):
    """Lớp mô hình cho run_backtest: tại mỗi mốc chọn ứng viên rồi trả view đã lưu của nguồn được chọn; ghi lựa chọn vào
    `state["chosen"]` = {ngày: (nguồn, biến thể, điểm)} để `dynamic_soft` áp biến thể cho quyết định của đúng ngày đó."""
    class Composite:
        def fit(self, returns, as_of, market=None):
            return self

        def predict(self, returns, as_of, market=None):
            day = pd.Timestamp(as_of)
            (src, var), sc = choose(navs, day, window, order)
            state["chosen"][day] = (src, var, sc)
            return insts[src].predict(returns, as_of, market)
    return Composite


@contextlib.contextmanager
def dynamic_soft(state, variants=RA.VARIANTS):
    """Trong khối `with`: mỗi `decide_session` của run_backtest đặt `state['cur']` = ứng viên đã chọn cho đúng ngày `ctx.as_of` của
    quyết định (chưa có lựa chọn cho ngày đó → lỗi, không lặng lẽ dùng biến thể khác), và `jev_gate.rule_decision` bỏ cảnh báo mềm theo
    biến thể của `state['cur']`; luật cứng không đổi; khôi phục cả hai hàm gốc khi ra khỏi khối."""
    from app.backtest import backtest as BT
    from app.dss.decision import jev_gate
    orig_rd, orig_ds = jev_gate.rule_decision, BT.decide_session

    def ds(ctx, *a, **kw):
        day = pd.Timestamp(ctx.as_of)
        if day not in state["chosen"]:
            raise RuntimeError(f"CC: chưa có ứng viên được chọn cho mốc {day.date()}")
        state["cur"] = state["chosen"][day][:2]
        return orig_ds(ctx, *a, **kw)

    def rd(feas, soft, *a, **kw):
        ign = variants[state["cur"][1]]
        return orig_rd(feas, [e for e in soft if e.rule_id not in ign], *a, **kw)
    jev_gate.rule_decision, BT.decide_session = rd, ds
    try:
        yield
    finally:
        jev_gate.rule_decision, BT.decide_session = orig_rd, orig_ds


def _replay(src, views, s):
    return E.replay_class(MODEL[src], views[src], tau=s["portfolio"]["tau_bl"], h=s["portfolio"]["rebalance_every_h"],
                          train_start=s["backtest"]["train_start"])


def run_candidates(conn, views, s, end, sources=SOURCES, variants=RA.VARIANTS, log=print):
    """NAV ngày của mọi ứng viên (replay, Jev OFF) trên `conn` (bản sao DB): {(nguồn, biến thể): Series}."""
    navs = {}
    for src in sources:
        m = MODEL[src]
        for j, (name, ign) in enumerate(variants.items()):
            rid = f"cc_cand_{src}_{j}"
            with RA.ignore_soft(ign):
                run_backtest({m: _replay(src, views, s)}, strategies=[RULE[m]], settings=s, run_id=rid, conn=conn, end=end)
            navs[(src, name)] = E.load_nav(conn, [rid])[0][RULE[m]]
            log(f"ứng viên {src} / {name}: Sharpe {split_sharpe_full(navs[(src, name)])[0]:.3f}")
    return navs


def run_cc(conn, views, navs, s, end, run_id, window=WINDOW, sources=SOURCES, variants=RA.VARIANTS):
    """Chạy chiến lược CC (ghi dưới `run_id`, tên chiến lược trong DB là R_B4 vì engine đặt tên theo khoá mô hình) → (NAV, lựa chọn)."""
    state = {"cur": None, "chosen": {}}
    insts = {src: _replay(src, views, s)() for src in sources}
    cls = composite_class(insts, navs, state, window, candidates(sources, variants))
    with dynamic_soft(state, variants):
        run_backtest({"B4": cls}, strategies=["R_B4"], settings=s, run_id=run_id, conn=conn, end=end)
    return E.load_nav(conn, [run_id])[0]["R_B4"], state["chosen"]


def split_sharpe_full(nav, split=SPLIT):
    """(toàn kỳ, trong mẫu < split, ngoài mẫu ≥ split) Sharpe năm hoá."""
    r = nav.pct_change().dropna()
    full = float(r.mean() / r.std(ddof=1) * math.sqrt(ANN))
    return (full, *RA.split_sharpe(nav, split))


def trial_sharpes_base(conn, src):
    """Sharpe theo ngày của N = 70 cấu hình đã đếm trong stats_report (8 chiến lược gốc + 60 ô thực nghiệm + J, J_B4), cùng cách tính
    với scripts/run_stats.py."""
    order = ["B0", "B1", "B2", "B3", "B4", "B5", "R", "R_B4", "J", "J_B4"]
    jev = [E.latest_run(conn, "jevE_", "J"), E.latest_run(conn, "jevE_", "J_B4")]
    nav = E.load_nav(conn, (src["B3"], src["B4"], *jev))[0][order]
    ret = nav.pct_change().dropna()
    exp_run = E.latest_run(conn, "exp_", table="experiment_results")
    cells = [json.loads(m)["sharpe"] / math.sqrt(ANN) for (m,) in conn.execute(
        "SELECT metrics FROM dss.experiment_results WHERE run_id = ? AND kind = 'cell' AND cell <> 'base'", [exp_run]).fetchall()]
    return [S._sr(ret[c].to_numpy()) for c in order] + cells


def evaluate(cc_nav, refs, navs, base_trials, extra=(), m_boot=4999, seed=20261203):
    """Chỉ số và kiểm định của CC: Sharpe (toàn kỳ / trong / ngoài mẫu), LW bootstrap so từng chiến lược tham chiếu trong `refs`
    ({tên: NAV}), DSR với N = các cấu hình cũ + biến thể không mặc định của B3, B4 + mọi ứng viên B4F + CC + `extra` (NAV CC ở các
    cửa sổ độ nhạy — cũng là lần thử nên được đếm)."""
    ret = cc_nav.pct_change().dropna()
    new = [S._sr(navs[c].pct_change().dropna().to_numpy()) for c in navs if not (c[0] in ("B3", "B4") and c[1] == "đầy đủ")]
    trials = [*base_trials, *new, S._sr(ret.to_numpy()), *[S._sr(n.pct_change().dropna().to_numpy()) for n in extra]]
    out = {"sharpe": split_sharpe_full(cc_nav), "dsr": S.dsr(ret.to_numpy(), trials), "n_trials": len(trials), "lw": {}}
    for name, nav in refs.items():
        a = pd.concat([cc_nav, nav], axis=1, join="inner").pct_change().dropna()
        out["lw"][name] = S.sharpe_diff_boot(a.iloc[:, 0].to_numpy(), a.iloc[:, 1].to_numpy(), M=m_boot, seed=seed)
    return out


def run(db_path=None, b4f_run=None, end=None, run_id=None, windows=(WINDOW, 126, 504), log=print, workdir=None,
        variants=RA.VARIANTS, universe="historical", base_trials=None):
    """Toàn bộ thực nghiệm: ứng viên trên bản sao DB, CC (cửa sổ chính `windows[0]`) ghi vào DB `db_path`, cửa sổ độ nhạy chạy trên bản sao.
    `universe` ghi đè backtest.universe (mặc định historical = trùng các run nguồn; None = theo cấu hình); `base_trials` = Sharpe
    theo ngày của các cấu hình đã thử trước (None → 70 cấu hình của stats_report).
    Trả dict kết quả (NAV ứng viên, CC theo cửa sổ, lựa chọn, kiểm tra tái lập ứng viên mặc định, nguồn, đánh giá)."""
    src_db = Path(db_path or engine.db_path())
    s = load_settings()
    if universe:
        s["backtest"]["universe"] = universe
    tmp = Path(workdir or tempfile.mkdtemp(prefix="cc_"))
    tmp.mkdir(parents=True, exist_ok=True)
    copy = tmp / "cc.duckdb"
    shutil.copy2(src_db, copy)
    wal = src_db.with_name(src_db.name + ".wal")
    if wal.exists():
        shutil.copy2(wal, copy.with_name(copy.name + ".wal"))
    try:
        conn = engine.get_conn(copy)
        src = E.resolve_sources(conn)
        src["B4F"] = b4f_run or E.latest_run(conn, "propfut_", "B4")
        end = end or str(E.load_nav(conn, [src["B4"]])[0].index.max().date())
        views = {k: E.load_views(conn, src[k], MODEL[k]) for k in SOURCES}
        navs = run_candidates(conn, views, s, end, variants=variants, log=log)
        ref_nav = {"B3": E.load_nav(conn, [src["B3"]])[0]["R"], "B4": E.load_nav(conn, [src["B4"]])[0]["R_B4"],
                   "B4F": E.load_nav(conn, [src["B4F"]])[0]["R_B4"]}
        repro = {k: E.max_rel_diff(navs[(k, "đầy đủ")], ref_nav[k]) for k in SOURCES}
        sens = {}
        for w in windows[1:]:
            sens[w] = run_cc(conn, views, navs, s, end, f"cc_sens_{w}", w, variants=variants)[0]
        base_trials = trial_sharpes_base(conn, src) if base_trials is None else base_trials
        b5 = E.load_nav(conn, [src["B3"]])[0]["B5"]
        engine.close()
        conn = engine.get_conn(src_db)
        rid = run_id or "cc_p13"
        cc_nav, chosen = run_cc(conn, views, navs, s, end, rid, windows[0], variants=variants)
        ev = evaluate(cc_nav, {"R_B4": ref_nav["B4"], "B5": b5}, navs, base_trials, extra=list(sens.values()))
        return {"navs": navs, "cc": {windows[0]: cc_nav, **sens}, "chosen": chosen, "repro": repro, "sources": src,
                "end": end, "run_id": rid, "eval": ev, "b5": b5, "ref_nav": ref_nav, "windows": windows}
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
