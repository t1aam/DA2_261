"""Hữu dụng ròng U_k(c) = E[r_H] − chi phí/k − λ/2·σ_H² (chi phí = 0 với HOLD), dùng chung cho R10 và quyết định hệ luật."""


def utility(c, lam, k=1.0):
    """U_k của phương án `c`; KeyError/TypeError nếu thiếu chỉ số."""
    m = c.metrics
    return m["exp_ret_h"] - (0.0 if c.name == "HOLD" else (m.get("est_cost") or 0.0) / k) - lam / 2 * m["vol_h"] ** 2
