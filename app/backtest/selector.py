"""Bộ chọn phương án không dùng LLM thay Jev: bầu chọn theo k mốc quá khứ tương tự.

Tại mốc t, `jev_backtest.make_jev_extras` đưa vào state k mốc quá khứ gần nhất theo 6 đặc trưng chế độ thị trường, mỗi mốc kèm
phương án tốt nhất ex-post (nhãn chỉ dùng giá ≤ t). Bộ chọn trả lời theo đúng lược đồ câu hỏi của Jev: phương án được nhiều mốc bầu nhất
trong tập đã qua luật cứng, độ tin cậy = tỷ lệ phiếu. Judge (không đổi) chỉ theo khi tin cậy ≥ θ_hi (0,5 = đa số), còn lại → hệ luật.
Chạy qua đúng đường ENFORCE của run_backtest (Judge, luật cứng lần cuối, lệnh lô 100, phí) với client MockJev — không gọi mạng.
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

from app.backtest.backtest import run_backtest
from app.backtest.experiments import BASE, PAIRS, replay_class
from app.backtest.jev_backtest import make_jev_extras
from app.config import load_settings
from app.dss.monitoring.jev_client import MockJev

ENFORCE = {"B3": "J", "B4": "J_B4"}


def knn_answers(state, questions):
    """Câu trả lời hợp lệ theo lược đồ Judge từ phiếu của `state["analogs"]` trên tập `state["candidates"]` (đã qua luật cứng)."""
    feas = list(state.get("candidates") or {})
    votes = Counter(a["best_option"] for a in state.get("analogs") or [] if a.get("best_option") in feas)
    n = sum(votes.values())
    others = [c for c in feas if c != "HOLD"]
    base = {"Q_VIEW_TRUST": {"type": "noul", "noul": 0.5}, "Q_ALERT": {"type": "noul", "noul": 0.0},
            "Q_RISK": {"type": "score", "score": 0.5}}
    if not n or not others:
        pick = others[0] if others else "MIN_VAR"
        return {**base, "Q_ACTION": {"type": "choice", "choice": "REBALANCE", "confidence": 0.0},
                "Q_PORTFOLIO": {"type": "choice", "choice": pick, "confidence": 0.0, "probabilities": {pick: 1.0}}}
    top, cnt = votes.most_common(1)[0]
    share = cnt / n
    nv = Counter({k: v for k, v in votes.items() if k != "HOLD"})
    m = sum(nv.values())
    pick = nv.most_common(1)[0][0] if m else others[0]
    probs = {k: v / m for k, v in nv.items()} if m else {pick: 1.0}
    if top == "HOLD":
        return {**base, "Q_ACTION": {"type": "choice", "choice": "HOLD", "confidence": share},
                "Q_PORTFOLIO": {"type": "choice", "choice": pick, "confidence": probs[pick] if m else 0.0, "probabilities": probs}}
    return {**base, "Q_ACTION": {"type": "choice", "choice": "REBALANCE", "confidence": share},
            "Q_PORTFOLIO": {"type": "choice", "choice": pick, "confidence": share, "probabilities": probs}}


def run_selector(conn, views, k, settings=None, run_prefix="sel"):
    """Chạy bộ chọn k mốc cho B3 (vỏ J) và B4 (vỏ J_B4) trên `conn`; trả {tên: (BacktestResult, chiến lược vỏ)}; tên = SEL_k[_B4]."""
    s = settings or load_settings()
    lam = s["profiles"][BASE["profile"]]["lambda"]
    out = {}
    for m, _ in PAIRS:
        suf, j = ("" if m == "B3" else "_B4"), ENFORCE[m]
        rid = f"{run_prefix}_k{k}{suf}"
        cls = replay_class(m, views[m], tau=BASE["tau"], h=s["portfolio"]["rebalance_every_h"], train_start=s["backtest"]["train_start"])
        bt = run_backtest({m: cls}, strategies=[j], settings=s, run_id=rid, conn=conn, client=MockJev(knn_answers),
                          jev_extras=make_jev_extras(conn, rid, lam, k))
        out[f"SEL_k{k}{suf}"] = (bt, j)
    return out


def decision_counts(bt):
    """{nguồn quyết định: số mốc} và {phương án: số mốc} của một BacktestResult."""
    d = pd.DataFrame(bt.decisions)
    return d["source"].value_counts().to_dict(), d["portfolio"].fillna("–").value_counts().to_dict()
