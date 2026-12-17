"""Smoke test Jev: gửi ĐÚNG 1 request thật (không retry), in answers + usage. TỐN TIỀN — chỉ chạy khi người dùng đồng ý.

Cần OPENROUTER_API_KEY (trong .env hoặc môi trường). Không in khoá. Ghi vào DuckDB trong bộ nhớ, không đụng DB thật.
Chạy: python -m scripts.jev_smoke
"""
import json
import sys

import duckdb

from app.config import load_env, load_settings
from app.db import migrate
from app.dss.monitoring.jev_client import JevClient
from app.dss.monitoring.state_builder import build_questions

STATE = {
    "session": "smoke", "data_freshness": "OK",
    "investor": {"profile": "Cân bằng", "lambda": 3.0, "w_max": 0.2},
    "market_regime": {"vn30_vol20": 0.18, "breadth_vn30": 0.43, "mom60": -0.04, "drawdown": -0.07},
    "views": {"valid_ratio": 0.53},
    "forecast_quality": {"rolling_hit_rate": 0.55, "rolling_skill": 0.04},
    "candidates": {"HOLD": {"vol_h": 0.05, "turnover": 0.0}, "MIN_VAR": {"vol_h": 0.03, "turnover": 0.2},
                   "BALANCED": {"vol_h": 0.045, "turnover": 0.25}},
    "rule_warnings": [], "policy": "Dữ liệu mẫu cho smoke test, không phải số liệu thật.",
}


def main():
    """Điểm vào: gọi Jev thật một lần để kiểm tra."""
    load_env()
    conn = duckdb.connect(":memory:")
    migrate.migrate(conn)
    client = JevClient(conn, load_settings(), max_retries=0)
    res = client.ask(STATE, build_questions(["HOLD", "MIN_VAR", "BALANCED"]))
    print("status:", res.status, "| reason:", res.reason, "| model:", res.model, "| latency_ms:", res.latency_ms)
    print("answers:", json.dumps(res.answers, ensure_ascii=False, indent=2))
    print("usage:", res.usage)
    return 0 if res.status == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
