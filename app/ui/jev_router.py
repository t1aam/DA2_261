"""Jev định tuyến câu hỏi tự do của trang Trợ lý (`config/jev_router/v1.yaml`).

Jev chỉ chọn loại câu hỏi (một câu `choice`, state = câu người dùng gõ). Loại có câu trả lời mẫu với xác suất ≥ θ → trang trả lời bằng
`assistant.offline_answer` (mọi số lấy từ công cụ đọc CSDL); còn lại (lớp `khac`, dưới ngưỡng, Jev lỗi) → đường cũ. Jev không chạm tỷ
trọng, quyết định hay luật. Đúng vai TypeSafe mô tả cho Jev: phán đoán nguyên tử như định tuyến; phần còn lại do mã làm.
"""
import copy
import logging
import os
from functools import cache
from pathlib import Path

import yaml

from app.config import load_settings
from app.dss.monitoring.jev_client import ENV_KEY, OK, JevClient
from app.dss.types import is_num

log = logging.getLogger(__name__)
CFG_DIR = Path(__file__).resolve().parents[2] / "config" / "jev_router"
OTHER = "khac"
QUESTION = "Q_ROUTE"
RUN_ID = "assistant_router"


@cache
def load_spec(version="v1"):
    """Câu hỏi Jev và ánh xạ lớp → loại câu hỏi nhanh của một phiên bản."""
    with open(CFG_DIR / f"{version}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def state_of(question):
    """State gửi Jev: chỉ câu người dùng gõ."""
    return {"cau_hoi": question}


def parse(answers, spec):
    """(loại, p) từ câu trả lời Jev: p = probabilities[lựa chọn], thiếu thì 0; lựa chọn lạ → (None, 0)."""
    a = (answers or {}).get(QUESTION) or {}
    kind = spec["kind"].get(a.get("choice"))
    probs = a.get("probabilities") if isinstance(a.get("probabilities"), dict) else {}
    p = probs.get(a.get("choice"))
    return kind, (float(p) if is_num(p) and kind else 0.0)


def route(question, client, spec, theta, run_id=None):
    """(loại, p, lý do). Loại là khoá của câu hỏi nhanh khi Jev chọn lớp mẫu với p ≥ θ; ngược lại loại = None và lý do là
    `khac`, `below` hoặc mã lỗi của Jev (JEV_UNAVAILABLE không bao giờ được coi là một lớp)."""
    res = client.ask(state_of(question), spec["questions"], run_id=run_id)
    if res.status != OK:
        return None, None, res.reason or "unavailable"
    kind, p = parse(res.answers, spec)
    if kind is None or kind == OTHER:
        return None, p, OTHER
    if not p >= theta:
        return None, p, "below"
    return kind, p, None


def try_route(question, conn, settings=None, client=None):
    """(loại, p) khi bộ định tuyến bật (`assistant.jev_router`) và Jev chọn một câu hỏi nhanh với p ≥ θ; ngược lại (None, None).
    Không có khoá thì không gọi. Mọi lỗi, kể cả CSDL không ghi được log, → (None, None): trang đi đường cũ, như JEV_UNAVAILABLE."""
    s = settings or load_settings()
    cfg = s["assistant"].get("jev_router") or {}
    if not cfg.get("enabled") or (client is None and not os.environ.get(ENV_KEY)):
        return None, None
    try:
        spec = load_spec(cfg["version"])
        if client is None:
            s = copy.deepcopy(s)
            s["jev"]["questions_version"] = spec["version"]
            client = JevClient(conn, s)
        kind, p, _ = route(question, client, spec, cfg["theta"], run_id=RUN_ID)
    except Exception as e:                  # noqa: BLE001
        log.warning("Jev định tuyến không khả dụng: %s", type(e).__name__)
        return None, None
    return (kind, p) if kind else (None, None)
