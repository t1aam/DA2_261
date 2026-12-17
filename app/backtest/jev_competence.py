"""Kiểm định năng lực Jev trước khi trao quyền (đăng ký trước). Hàm thuần trên `records` (như `jev_backtest.load_records`);
không gọi mạng. Người gọi tự lọc `in_sample`.

- decision: d = U(quyết định thô của Jev) − U(hệ luật) mỗi mốc có nhãn; cấp quyền khi TB d > 0, t-test cặp một phía p < alpha.
- view_trust: AUC của (1 − Q_VIEW_TRUST.noul) với `label_untrusted` > 0,5 (Mann–Whitney một phía p < alpha).
- alert: AUC của Q_ALERT.noul với `label_alert` > 0,5 (như trên). < min_n mốc hợp lệ hoặc một lớp nhãn duy nhất → không cấp quyền.
"""
import math

import numpy as np
import yaml
from scipy.stats import mannwhitneyu, ttest_1samp

from app.backtest.jev_eval import _u, raw_portfolio
from app.config import ROOT

COMPETENCE_FILE = ROOT / "config" / "jev_competence.yaml"
HEADER = "# Sinh bởi scripts/run_jev_competence.py — không sửa tay (A90)\n"


def _out(n, stat, p, alpha, ok=True):
    good = ok and stat is not None and p is not None and math.isfinite(p) and p < alpha
    return {"admitted": bool(good), "n": n, "stat": stat, "p": p}


def _decision(recs, alpha, min_n):
    d = []
    for r in recs:
        if r["U"] and r["answers"] is not None and "Q_ACTION" in r["answers"]:
            x, y = _u(r, raw_portfolio(r["answers"], r["rule_portfolio"])), _u(r, r["rule_portfolio"])
            if x is not None and y is not None:
                d.append(x - y)
    if len(d) < min_n or np.std(d) == 0:
        return _out(len(d), float(np.mean(d)) if d else None, None, alpha, False)
    m = float(np.mean(d))
    return _out(len(d), m, float(ttest_1samp(d, 0.0, alternative="greater").pvalue), alpha, m > 0)


def auc(score, label, alpha=0.05, min_n=10):
    """{admitted, n, stat = AUC, p} của `score` dự báo `label` (1 = dương)."""
    pos = [s for s, y in zip(score, label, strict=True) if y == 1]
    neg = [s for s, y in zip(score, label, strict=True) if y == 0]
    n = len(pos) + len(neg)
    if n < min_n or not pos or not neg:
        return _out(n, None, None, alpha, False)
    u, p = mannwhitneyu(pos, neg, alternative="greater")
    a = float(u) / (len(pos) * len(neg))
    return _out(n, a, float(p), alpha, a > 0.5)


def _binary(recs, key, label, flip, alpha, min_n):
    pts = [(r["answers"][key]["noul"], r[label]) for r in recs
           if r["answers"] is not None and key in r["answers"] and r.get(label) is not None]
    return auc([(1 - x) if flip else x for x, _ in pts], [y for _, y in pts], alpha, min_n)


def assess(recs, alpha=0.05, min_n=10):
    """{'decision', 'view_trust', 'alert'} → {admitted, n, stat, p}."""
    return {"decision": _decision(recs, alpha, min_n),
            "view_trust": _binary(recs, "Q_VIEW_TRUST", "label_untrusted", True, alpha, min_n),
            "alert": _binary(recs, "Q_ALERT", "label_alert", False, alpha, min_n)}


def write_competence(res, meta, path=COMPETENCE_FILE):
    """Ghi kết quả `assess` + `meta` (run_id nguồn, khoảng ngày, alpha) ra YAML."""
    doc = {"meta": meta, "competence": res}
    path.write_text(HEADER + yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def load_competence(path=COMPETENCE_FILE):
    """{role: {admitted, n, stat, p}} từ file; file vắng → None."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))["competence"] if path.exists() else None
