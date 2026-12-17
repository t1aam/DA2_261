"""Bộ chọn phương án học có giám sát (mốc đối chiếu "mô hình nhanh tự huấn luyện" cho Jev).

Tại mốc t: đặc trưng = 6 đặc trưng chế độ thị trường + tỷ lệ view hợp lệ + tỷ lệ đúng chiều và S_i trung bình gần đây (đúng các khối
`market_regime` / `views` / `forecast_quality` mà Jev nhận trong state). Nhãn của mốc m = phương án khả thi có độ hữu dụng thực hiện
lớn nhất trong H phiên sau m (gồm cả HOLD; `jev_eval.realized_utilities`), chỉ có khi i_m + H ≤ i (giá ≤ t, không rò rỉ). Mỗi mốc huấn
luyện lại bộ phân loại trên mọi mốc đã có nhãn rồi dự đoán xác suất các phương án; câu trả lời theo lược đồ Judge: phương án xác suất
cao nhất trong tập đã qua luật cứng, độ tin cậy = xác suất (chuẩn hoá trên tập khả thi). Judge (không đổi) chỉ theo khi tin cậy ≥ θ_hi,
còn lại → hệ luật. Chạy qua đúng đường ENFORCE của run_backtest với client MockJev — không gọi mạng.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from app.backtest import jev_eval as JE
from app.backtest.backtest import run_backtest
from app.backtest.experiments import BASE, PAIRS, replay_class
from app.backtest.jev_backtest import jev_extras
from app.config import load_settings
from app.dss.monitoring import analogs as AN
from app.dss.monitoring.jev_client import MockJev

ENFORCE = {"B3": "J", "B4": "J_B4"}
FEATURES = (*AN.FEATURES, "valid_ratio", "rolling_hit_rate", "rolling_skill")
MIN_TRAIN = 15
VARIANTS = ("logit_C0.1", "logit_C1", "gbm")
EXTRA_VARIANTS = ("mlp",)


def make_model(variant, seed=42):
    """Bộ phân loại sklearn theo tên biến thể (điền thiếu bằng trung vị + chuẩn hoá cho logistic/MLP; cây tăng cường xử lý NaN sẵn).

    `mlp`: 1 lớp ẩn 16 nút ReLU, phạt L2 alpha = 1 (dữ liệu chỉ 15–111 mốc), lbfgs tối đa 2000 vòng, seed cố định (bổ sung)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if variant.startswith("logit_C"):
        c = float(variant.removeprefix("logit_C"))
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             LogisticRegression(C=c, max_iter=2000))
    if variant == "gbm":
        return HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.1, min_samples_leaf=5, random_state=seed)
    if variant == "mlp":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, solver="lbfgs", max_iter=2000, random_state=seed))
    raise ValueError(f"biến thể không biết: {variant}")


def feature_vector(out, ret):
    """Đặc trưng (theo FEATURES, None → NaN) từ kết quả `jev_extras(env)` và lợi suất ≤ t."""
    f = AN.features(out["market_regime"], ret)
    f["valid_ratio"] = (out.get("views") or {}).get("valid_ratio")
    fq = out.get("forecast_quality") or {}
    f["rolling_hit_rate"], f["rolling_skill"] = fq.get("rolling_hit_rate"), fq.get("rolling_skill")
    return np.array([np.nan if f.get(k) is None else float(f[k]) for k in FEATURES], dtype=float)


def predict_probs(X, y, x, variant, min_train=MIN_TRAIN):
    """{nhãn: xác suất} cho điểm `x` sau khi học (X, y); None nếu chưa đủ mốc hoặc chỉ có một lớp."""
    if len(y) < min_train or len(set(y)) < 2:
        return None
    m = make_model(variant)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(np.asarray(X, dtype=float), np.asarray(y))
        p = m.predict_proba(np.asarray(x, dtype=float).reshape(1, -1))[0]
    return {str(c): float(v) for c, v in zip(m.classes_, p, strict=True)}


def answers_from_probs(state, probs):
    """Câu trả lời hợp lệ theo lược đồ Judge từ xác suất các phương án, chỉ trên tập `state["candidates"]` (đã qua luật cứng)."""
    feas = list(state.get("candidates") or {})
    others = [c for c in feas if c != "HOLD"]
    base = {"Q_VIEW_TRUST": {"type": "noul", "noul": 0.5}, "Q_ALERT": {"type": "noul", "noul": 0.0},
            "Q_RISK": {"type": "score", "score": 0.5}}
    p = {c: float((probs or {}).get(c, 0.0)) for c in feas}
    s = sum(p.values())
    if not others or s <= 0:
        pick = others[0] if others else "MIN_VAR"
        return {**base, "Q_ACTION": {"type": "choice", "choice": "REBALANCE", "confidence": 0.0},
                "Q_PORTFOLIO": {"type": "choice", "choice": pick, "confidence": 0.0, "probabilities": {pick: 1.0}}}
    p = {c: v / s for c, v in p.items()}
    top = max(feas, key=lambda c: (p[c], c == "HOLD"))
    nh = {c: p[c] for c in others}
    m = sum(nh.values())
    pick = max(others, key=lambda c: nh[c])
    probs_nh = {c: v / m for c, v in nh.items()} if m > 0 else {pick: 1.0}
    if top == "HOLD":
        return {**base, "Q_ACTION": {"type": "choice", "choice": "HOLD", "confidence": p["HOLD"]},
                "Q_PORTFOLIO": {"type": "choice", "choice": pick, "confidence": probs_nh[pick], "probabilities": probs_nh}}
    return {**base, "Q_ACTION": {"type": "choice", "choice": "REBALANCE", "confidence": p[top]},
            "Q_PORTFOLIO": {"type": "choice", "choice": pick, "confidence": p[top], "probabilities": probs_nh}}


def make_learned_extras(conn, run_id, lam, variant, box, min_train=MIN_TRAIN):
    """`jev_extras` cho bộ chọn học: như `jev_backtest.jev_extras` (state v1 không đổi) và ghi xác suất dự đoán vào `box["probs"]`
    để client MockJev đọc ngay sau đó. Closure giữ trạng thái: dùng một bản cho đúng một lần chạy."""
    anchors = []

    def extras(env):
        i, h = env["i"], env["H"]
        out = jev_extras(env)
        x = feature_vector(out, env["ret"])
        pxf = pd.DataFrame(env["raw"][:i + 1]).ffill().fillna(0.0).to_numpy(dtype=float)
        for a in anchors:
            if not a["done"] and a["i"] + h <= i:
                a["done"] = True
                cr = conn.execute("SELECT name, weights, metrics, passed_hard_rules FROM model.candidates WHERE run_id = ? AND "
                                  "rebalance_date = ?", [run_id, env["dates"][a["i"]].date()]).fetchall()
                if cr:
                    sel = [env["cols"].index(t) for t in a["tickers"]]
                    W = {n: np.asarray(w, dtype=float) for n, w, _, _ in cr}
                    cost = {n: json.loads(m).get("est_cost") or 0.0 for n, _, m, _ in cr}
                    U, _, _ = JE.realized_utilities(W, pxf[a["i"]:a["i"] + h + 1][:, sel], lam, cost, h)
                    feas = [n for n, _, _, p in cr if p and np.isfinite(U.get(n, np.nan))]
                    a["label"] = max(feas, key=lambda n: U[n]) if feas else None
        done = [a for a in anchors if a["label"] is not None]
        box["probs"] = predict_probs([a["x"] for a in done], [a["label"] for a in done], x, variant, min_train)
        box["n_train"] = len(done)
        anchors.append({"i": i, "tickers": list(env["ctx"].tickers), "x": x, "label": None, "done": False})
        return out
    return extras


def run_learned(conn, views, variant, settings=None, run_prefix="lrn", min_train=MIN_TRAIN):
    """Chạy bộ chọn học `variant` cho B3 (vỏ J) và B4 (vỏ J_B4); trả {tên: (BacktestResult, chiến lược vỏ)}; tên = LRN_<biến thể>[_B4]."""
    s = settings or load_settings()
    lam = s["profiles"][BASE["profile"]]["lambda"]
    out = {}
    for m, _ in PAIRS:
        suf, j = ("" if m == "B3" else "_B4"), ENFORCE[m]
        rid = f"{run_prefix}_{variant.replace('.', '')}{suf}"
        box = {}
        cls = replay_class(m, views[m], tau=BASE["tau"], h=s["portfolio"]["rebalance_every_h"], train_start=s["backtest"]["train_start"])
        bt = run_backtest({m: cls}, strategies=[j], settings=s, run_id=rid, conn=conn,
                          client=MockJev(lambda state, qs, box=box: answers_from_probs(state, box.get("probs"))),
                          jev_extras=make_learned_extras(conn, rid, lam, variant, box, min_train))
        out[f"LRN_{variant}{suf}"] = (bt, j)
    return out
