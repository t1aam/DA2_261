"""Chấm Jev định tuyến câu hỏi Trợ lý theo tiêu chí đăng ký trước, ghi trước lần gọi Jev đầu tiên.

Bộ câu hỏi có nhãn `config/jev_router/questions_<v>.csv`; chia dev/test phân tầng theo lớp (mỗi lớp một nửa, làm tròn xuống, vào
dev). θ chọn trên dev; đối chứng bằng mã (TF-IDF n-gram ký tự + hồi quy logistic) huấn luyện trên dev, θ của nó chọn trên dự đoán kiểm
định chéo 5 lớp. Chỉ số trên test: độ chính xác 7 lớp, độ phủ, tỷ lệ trả lời sai mẫu (Wilson 95%), McNemar chính xác.
"""
import csv
import math

import numpy as np
from scipy.stats import binomtest

from app.ui.jev_router import CFG_DIR, OTHER

SEED = 20261217
GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
MAX_WRONG = 0.05
MIN_COVER = 0.5
ALPHA = 0.05


def load_dataset(version="v1"):
    """Các dòng {id, label, question} của bộ câu hỏi."""
    with open(CFG_DIR / f"questions_{version}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def split(rows, seed=SEED):
    """id → 'dev' | 'test': mỗi lớp xáo theo hạt giống, nửa đầu (làm tròn xuống) vào dev."""
    rng = np.random.RandomState(seed)
    out = {}
    for lab in sorted({r["label"] for r in rows}):
        ids = [r["id"] for r in rows if r["label"] == lab]
        for i, j in enumerate(rng.permutation(len(ids))):
            out[ids[j]] = "dev" if i < len(ids) // 2 else "test"
    return out


def metrics(y, pred, p, theta):
    """Độ chính xác, độ phủ, số câu trả lời bằng mẫu, số sai, tỷ lệ sai (NaN nếu không câu nào trả lời bằng mẫu)."""
    y, pred, p = np.asarray(y, dtype=object), np.asarray(pred, dtype=object), np.asarray(p, dtype=float)
    ans = (pred != OTHER) & (p >= theta)
    tmpl = y != OTHER
    n_ans, wrong = int(ans.sum()), int((ans & (pred != y)).sum())
    return {"acc": float(np.mean(pred == y)), "coverage": float((ans & (pred == y)).sum() / tmpl.sum()) if tmpl.any() else math.nan,
            "answered": n_ans, "wrong": wrong, "wrong_rate": wrong / n_ans if n_ans else math.nan}


def pick_theta(y, pred, p):
    """θ nhỏ nhất trong GRID có ít nhất một câu trả lời bằng mẫu và tỷ lệ sai ≤ MAX_WRONG; không có → None."""
    for t in GRID:
        m = metrics(y, pred, p, t)
        if m["answered"] and m["wrong_rate"] <= MAX_WRONG:
            return t
    return None


def wilson(k, n, z=1.959963984540054):
    """Khoảng tin cậy Wilson 95% cho tỷ lệ k/n."""
    if not n:
        return (math.nan, math.nan)
    ph, d = k / n, 1 + z * z / n
    c, h = (ph + z * z / (2 * n)) / d, z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_greater(a_ok, b_ok):
    """(số câu chỉ A đúng, số câu chỉ B đúng, p một phía H1: A đúng nhiều hơn B) — nhị thức chính xác trên các cặp bất đồng."""
    a_ok, b_ok = np.asarray(a_ok, dtype=bool), np.asarray(b_ok, dtype=bool)
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    return b, c, (binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0)


def _model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True), LogisticRegression(max_iter=1000))


def baseline(train_x, train_y, test_x):
    """Đối chứng bằng mã: (lớp dự đoán, xác suất lớp đó) trên `test_x`."""
    m = _model().fit(list(train_x), list(train_y))
    pr = m.predict_proba(list(test_x))
    return m.classes_[pr.argmax(1)].astype(object), pr.max(1)


def baseline_cv(x, y, seed=SEED, folds=5):
    """Dự đoán kiểm định chéo phân tầng của đối chứng trên (x, y) — dùng chọn θ trên dev."""
    from sklearn.model_selection import StratifiedKFold
    x, y = np.asarray(x, dtype=object), np.asarray(y, dtype=object)
    pred, p = np.empty(len(x), dtype=object), np.zeros(len(x))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        pred[te], p[te] = baseline(x[tr], y[tr], x[te])
    return pred, p


def evaluate(rows, jev):
    """Chấm theo đăng ký trước. `rows`: bộ câu hỏi; `jev`: id → (loại, p) của Jev (thiếu = Jev lỗi, tính là `khac`, p = 0)."""
    sp = split(rows)
    out = {}
    for part in ("dev", "test"):
        r = [x for x in rows if sp[x["id"]] == part]
        out[part] = {"ids": [x["id"] for x in r], "y": np.array([x["label"] for x in r], dtype=object),
                     "x": np.array([x["question"] for x in r], dtype=object)}
    dev, test = out["dev"], out["test"]
    jp = {k: (np.array([(jev.get(i) or (OTHER, 0.0))[0] or OTHER for i in d["ids"]], dtype=object),
              np.array([(jev.get(i) or (OTHER, 0.0))[1] or 0.0 for i in d["ids"]], dtype=float)) for k, d in out.items()}
    th_j = pick_theta(dev["y"], *jp["dev"])
    bcv = baseline_cv(dev["x"], dev["y"])
    th_b = pick_theta(dev["y"], *bcv)
    bt = baseline(dev["x"], dev["y"], test["x"])
    res = {"n_dev": len(dev["ids"]), "n_test": len(test["ids"]), "theta_jev": th_j, "theta_base": th_b,
           "dev_jev": metrics(dev["y"], *jp["dev"], th_j if th_j is not None else math.inf),
           "dev_base_cv": metrics(dev["y"], *bcv, th_b if th_b is not None else math.inf)}
    for name, (pred, p), th in (("jev", jp["test"], th_j), ("base", bt, th_b)):
        m = metrics(test["y"], pred, p, th if th is not None else math.inf)
        m["wrong_ci"] = wilson(m["wrong"], m["answered"])
        m["k1"] = th is not None and m["answered"] > 0 and m["wrong_rate"] <= MAX_WRONG and m["coverage"] >= MIN_COVER
        res[name] = m
    j_ok, b_ok = jp["test"][0] == test["y"], bt[0] == test["y"]
    res["mcnemar_jev_gt_base"] = mcnemar_greater(j_ok, b_ok)
    res["mcnemar_base_gt_jev"] = mcnemar_greater(b_ok, j_ok)
    res["k2"] = res["mcnemar_jev_gt_base"][2] < ALPHA
    res["enable"] = res["jev"]["k1"] and not res["mcnemar_base_gt_jev"][2] < ALPHA
    res["test_rows"] = [{"id": i, "split": "test", "label": y, "jev": jk, "jev_p": jpp, "base": bk, "base_p": bp}
                        for i, y, jk, jpp, bk, bp in zip(test["ids"], test["y"], *jp["test"], *bt, strict=True)]
    res["dev_rows"] = [{"id": i, "split": "dev", "label": y, "jev": jk, "jev_p": jpp, "base": bk, "base_p": bp}
                       for i, y, jk, jpp, bk, bp in zip(dev["ids"], dev["y"], *jp["dev"], *bcv, strict=True)]
    return res
