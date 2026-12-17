"""Bộ nạp cấu hình và `.env` dùng chung."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"


def _yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_settings():
    """settings.yaml; mỗi phương án tham chiếu `profile` được gán `theta = 1/lambda` của hồ sơ đó."""
    s = _yaml(CONFIG / "settings.yaml")
    u = os.environ.get("DSS_UNIVERSE")
    if u:
        if u not in ("current", "historical"):
            raise ValueError(f"DSS_UNIVERSE={u!r} không hợp lệ (current | historical)")
        s["backtest"]["universe"] = u
    x = os.environ.get("DSS_B4_STATE_EXTRA")
    if x is not None:
        s["models"]["b4"]["state_extra"] = [f.strip() for f in x.split(",") if f.strip()]
    check_settings(s)
    for c in s["candidates"].values():
        if "profile" in c:
            c["theta"] = 1.0 / s["profiles"][c["profile"]]["lambda"]
    return s


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def check_settings(s):
    """Từ chối cấu hình mâu thuẫn lý thuyết chương 2; ValueError liệt kê mọi vi phạm.

    Chỉ kiểm điều suy ra được từ lý thuyết đã trình bày (ghi nguồn cạnh từng điều), không kiểm giá trị "đúng" của giả định."""
    bad = []
    p, prof, cand = s["portfolio"], s["profiles"], s["candidates"]

    def need(ok, msg):
        if not ok:
            bad.append(msg)

    for k in ("w_max", "g_max"):
        need(_num(p[k]) and 0 < p[k] <= 1, f"portfolio.{k} phải trong (0; 1]")
    for k in ("fee_rate", "sell_tax", "min_order_nav"):
        need(_num(p[k]) and 0 <= p[k] < 1, f"portfolio.{k} phải trong [0; 1)")
    for k in ("rebalance_every_h", "lookback_l", "lot_size"):
        need(_int(p[k]) and p[k] >= 1, f"portfolio.{k} phải là số nguyên ≥ 1")
    tau = p["tau_bl"]
    need(tau == "auto" or (_num(tau) and tau > 0), "portfolio.tau_bl phải > 0 hoặc 'auto'")
    need(_num(p["delta_mkt"]) and p["delta_mkt"] > 0, "portfolio.delta_mkt phải > 0 (hq:2-reverse: Π = δΣw_mkt, δ là mức ngại rủi ro)")
    need(_num(p["cost_amortization_k"]) and p["cost_amortization_k"] >= 1, "portfolio.cost_amortization_k phải ≥ 1")
    for name, v in prof.items():
        need(_num(v["lambda"]) and v["lambda"] > 0, f"hồ sơ {name}: λ phải > 0 (U = E − λ/2·V giảm theo V)")
        need(_num(v["g_max"]) and 0 < v["g_max"] <= 1, f"hồ sơ {name}: g_max phải trong (0; 1]")
        need(v["drawdown_limit"] == "auto" or (_num(v["drawdown_limit"]) and 0 < v["drawdown_limit"] < 1),
             f"hồ sơ {name}: drawdown_limit phải trong (0; 1) hoặc 'auto' (A109)")
        need(v["cvar95_limit"] == "auto" or (_num(v["cvar95_limit"]) and v["cvar95_limit"] > 0),
             f"hồ sơ {name}: cvar95_limit phải > 0 hoặc 'auto' (A108)")
    order = sorted((v for v in prof.values() if _num(v["lambda"]) and v["lambda"] > 0), key=lambda v: -v["lambda"])
    for k in ("drawdown_limit", "cvar95_limit"):
        xs = [v[k] for v in order if _num(v[k])]
        need(xs == sorted(xs), f"hạn mức {k} phải không giảm khi λ giảm (hồ sơ ngại rủi ro hơn không được lỏng hơn)")
    th = {k: c.get("theta") for k, c in cand.items()}
    need(th.get("MIN_VAR") == 0, "candidates.MIN_VAR.theta phải = 0 (danh mục phương sai nhỏ nhất)")
    need(th.get("MAX_RET") == float("inf"), "candidates.MAX_RET.theta phải = ∞ (danh mục lợi suất kỳ vọng lớn nhất)")
    for k, c in cand.items():
        need("profile" not in c or c["profile"] in prof, f"candidates.{k}: hồ sơ {c.get('profile')!r} không tồn tại")
    v = s.get("views", {})
    a = v.get("skill_alpha", 0.10)
    need(_num(a) and 0 < a < 0.5, "views.skill_alpha phải trong (0; 0,5) (kiểm định một phía H0: S ≤ 0)")
    sh, H = v.get("label_shift", 0), p["rebalance_every_h"]
    need(_int(sh) and 0 <= sh <= (H + 1 if _int(H) else 0),
         "views.label_shift phải trong [0; H + 1] (md:2-embargo: nhãn không vượt quá mốc)")
    t = s.get("jev", {}).get("thresholds", {})
    if t:
        need(all(_num(t.get(k)) and 0 <= t[k] <= 1 for k in ("theta_hi", "theta_lo")) and t["theta_lo"] <= t["theta_hi"],
             "jev.thresholds: cần 0 ≤ θ_lo ≤ θ_hi ≤ 1 (quy tắc từ chối hai ngưỡng)")
    if bad:
        raise ValueError("cấu hình mâu thuẫn lý thuyết:\n- " + "\n- ".join(bad))


def load_rules():
    """Đọc file luật (`config/rules.yaml`)."""
    return _yaml(CONFIG / "rules.yaml")


def load_questions(version):
    """Đọc bộ câu hỏi Jev phiên bản `version`."""
    return _yaml(CONFIG / "jev_questions" / f"{version}.yaml")


def load_env(path=None):
    """Đọc `KEY=VALUE` vào os.environ, không ghi đè biến đã có; không in/log giá trị. Thiếu file thì bỏ qua."""
    path = Path(path) if path else ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
