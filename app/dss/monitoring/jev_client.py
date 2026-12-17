"""Client Jev (OpenRouter Decisions API) + MockJev. Bất biến:

- mọi lỗi (thiếu khoá, timeout, HTTP lỗi, JSON/schema sai, vượt ngân sách) → `JevResult(status="JEV_UNAVAILABLE")`,
  không bao giờ ném ra ngoài và không coi là xác suất 0;
- cache theo sha256(model, state, questions) trên JSON chuẩn hoá, lưu trong `dss.jev_calls`; cache hit không gọi mạng;
- khoá API chỉ đọc từ tham số/`OPENROUTER_API_KEY`; thông báo lỗi/log/DB chỉ mang mã lý do, không bao giờ mang chuỗi
  ngoại lệ hay thân phản hồi.
Ngân sách: tổng `usd` các dòng không phải cache hit trong `dss.jev_calls`, kiểm trước mỗi lần gọi.
Không đặt ngân sách → chặn gọi; phản hồi thiếu `usage.cost` → JEV_UNAVAILABLE (dòng COST_UNKNOWN) và chặn mọi lần gọi sau.
"""
import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

import httpx

from app.config import load_settings
from app.db import engine
from app.dss.types import is_num as _num

log = logging.getLogger(__name__)
ENV_KEY = "OPENROUTER_API_KEY"
ENV_BUDGET = "JEV_BUDGET_USD"
OK, UNAVAILABLE = "OK", "JEV_UNAVAILABLE"
_budget_lock = threading.Lock()


@dataclass
class JevResult:
    """Kết quả một lần gọi Jev (trạng thái, câu trả lời, chi phí, lý do)."""
    status: str
    answers: dict | None = None
    reason: str | None = None
    cache_hit: bool = False
    usage: dict = field(default_factory=dict)
    latency_ms: float | None = None
    model: str | None = None


_JEV_MODEL = re.compile(r"typesafe/jev-\d[\w.\-]*")


def canonical(obj):
    """Chuỗi JSON chuẩn hoá (khoá sắp xếp) để băm ổn định."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def state_hash(model, state, questions):
    """Băm trạng thái + bộ câu hỏi + mô hình để làm khoá cache."""
    return hashlib.sha256(canonical({"model": model, "state": state, "questions": questions}).encode()).hexdigest()


def validate_answers(answers, questions):
    """Kiểm schema trả lời theo từng câu hỏi; `confidence`/`probabilities` là tuỳ chọn."""
    if not isinstance(answers, dict):
        raise TypeError("answers")
    for key, q in questions.items():
        a = answers.get(key)
        if not isinstance(a, dict) or a.get("type") != q["type"]:
            raise ValueError(key)
        if q["type"] == "noul" and not _num(a.get("noul")):
            raise ValueError(key)
        if q["type"] == "score" and not _num(a.get("score")):
            raise ValueError(key)
        if q["type"] == "choice" and a.get("choice") not in q["criteria"]:
            raise ValueError(key)
        if "confidence" in a and not (_num(a["confidence"]) and 0 <= a["confidence"] <= 1):
            raise ValueError(key)
        if "probabilities" in a and not (isinstance(a["probabilities"], dict)
                                         and all(_num(v) for v in a["probabilities"].values())):
            raise ValueError(key)


CHAT_SYSTEM = (
    "Bạn là Jev, module ra quyết định của một hệ hỗ trợ quyết định danh mục VN30. Đọc `state` (JSON) và trả lời TẤT CẢ câu hỏi "
    "trong `questions` đúng theo JSON schema được yêu cầu, không thêm chữ nào ngoài JSON. "
    "Câu `choice`: chọn đúng một khoá trong `criteria`; `confidence` ∈ [0, 1] là độ chắc chắn của lựa chọn; `probabilities` là xác "
    "suất cho từng khoá của `criteria`, tổng bằng 1. Câu `noul`: xác suất mệnh đề \"true\" đúng, trong [0, 1]. Câu `score`: số thực "
    "trong [0, 1], 0 = mức đầu tiên của `criteria`, 1 = mức cuối. Chỉ dựa vào thông tin trong `state`; không bịa số liệu.")


def answer_schema(questions):
    """JSON schema (strict) cho câu trả lời theo bộ câu hỏi: dùng làm `response_format` của API chat."""
    props = {}
    for key, q in questions.items():
        t = q["type"]
        if t == "choice":
            crit = [str(c) for c in q["criteria"]]
            props[key] = {"type": "object", "additionalProperties": False,
                          "required": ["type", "choice", "confidence", "probabilities"],
                          "properties": {"type": {"type": "string", "enum": ["choice"]}, "choice": {"type": "string", "enum": crit},
                                         "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                         "probabilities": {"type": "object", "additionalProperties": False, "required": crit,
                                                           "properties": {c: {"type": "number", "minimum": 0, "maximum": 1}
                                                                          for c in crit}}}}
        else:
            props[key] = {"type": "object", "additionalProperties": False, "required": ["type", t],
                          "properties": {"type": {"type": "string", "enum": [t]}, t: {"type": "number", "minimum": 0, "maximum": 1}}}
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def chat_payload(model, state, questions):
    """Thân request API chat (OpenRouter `/api/v1/chat/completions`) có structured output theo `answer_schema`."""
    return {"model": model,
            "messages": [{"role": "system", "content": CHAT_SYSTEM},
                         {"role": "user", "content": canonical({"state": state, "questions": questions})}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "jev_answers", "strict": True, "schema": answer_schema(questions)}},
            "usage": {"include": True}}


def from_chat(data):
    """Phản hồi API chat → dạng Decisions ({answers, model, usage{input_tokens, output_tokens, cost}}) để phần kiểm tra dùng chung.

    Phản hồi đã ở dạng Decisions (có `answers`) thì giữ nguyên. Nội dung không đọc được JSON → answers None nhưng vẫn giữ chi phí
    (tiền đã tiêu vẫn được tính vào ngân sách)."""
    if "answers" in data or "choices" not in data:
        return data
    u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}
    if "cost" in u:
        usage["cost"] = u["cost"]
    answers = None
    try:
        text = data["choices"][0]["message"]["content"].strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        answers = json.loads(text)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, RecursionError):
        pass
    return {"answers": answers, "model": data.get("model"), "usage": usage}


class JevClient:
    """Client Jev qua OpenRouter: cache theo băm trạng thái, giới hạn ngân sách, lỗi → UNAVAILABLE.

    `jev.api` = "chat" (mặc định): gọi `/api/v1/chat/completions` với structured output; "decisions": API
    Decisions cũ (đã ngừng phục vụ, HTTP 400). Cả hai đều quy về cùng dạng câu trả lời nên Judge/luật không đổi."""
    def __init__(self, conn, settings=None, api_key=None, budget_usd=None, transport=None,
                 sleep=time.sleep, max_retries=None):
        """Khởi tạo với kết nối DB, cấu hình, khoá API, ngân sách và transport (để test)."""
        j = (settings or load_settings())["jev"]
        self.conn, self.url, self.model = conn, j["base_url"], j["model"]
        self.api = os.environ.get("DSS_JEV_API") or j.get("api", "decisions")
        self.timeout, self.ua, self.qv = j["timeout_s"], j["user_agent"], j["questions_version"]
        self.retries = j["max_retries"] if max_retries is None else max_retries
        self._key = api_key if api_key is not None else os.environ.get(ENV_KEY)
        if budget_usd is None and os.environ.get(ENV_BUDGET):
            try:
                budget_usd = float(os.environ[ENV_BUDGET])
            except ValueError:
                budget_usd = 0.0
        self.budget = budget_usd
        self._transport, self._sleep = transport, sleep

    def ask(self, state, questions, run_id=None, as_of=None):
        """Hỏi Jev về `state` với `questions`; lỗi gọi/ngân sách → `JevResult` JEV_UNAVAILABLE.

        Chốt chặn: cổng quyết định chỉ nhận Jev thật của TypeSafe — `api == "decisions"` và model `typesafe/jev-<phiên bản>`
        (cấm `typesafe/jev-router`, deepseek và mọi model khác). Sai → `model_not_jev`, không gọi mạng. Đường `api: chat` còn trong
        mã (test định dạng cũ) nhưng không thể kích hoạt qua `ask`."""
        h = state_hash(self.model, state, questions)
        if self._not_jev():
            return self._fail(h, run_id, as_of, state, "model_not_jev")
        hit = self.conn.execute("SELECT answers, input_tokens, output_tokens, model_version FROM dss.jev_calls "
                                "WHERE state_hash = ? AND status = 'OK' LIMIT 1", [h]).fetchone()
        if hit:
            usage = {"input_tokens": hit[1], "output_tokens": hit[2]}
            self._log(h, run_id, as_of, state, hit[0], hit[3], 0.0, usage, None, OK, True)
            return JevResult(OK, json.loads(hit[0]), cache_hit=True, usage=usage, latency_ms=0.0, model=hit[3])
        if not self._key:
            return self._fail(h, run_id, as_of, state, "no_key")
        with _budget_lock:
            return self._call(h, run_id, as_of, state, questions)

    def _not_jev(self):
        """True nếu cấu hình không phải Jev thật của TypeSafe (api khác decisions hoặc model ngoài `typesafe/jev-<phiên bản>`)."""
        return self.api != "decisions" or not _JEV_MODEL.fullmatch(self.model or "")

    def _call(self, h, run_id, as_of, state, questions):
        if self.budget is None:
            return self._fail(h, run_id, as_of, state, "no_budget", "BUDGET_EXCEEDED")
        if self.conn.execute("SELECT 1 FROM dss.jev_calls WHERE status = 'COST_UNKNOWN' LIMIT 1").fetchone():
            return self._fail(h, run_id, as_of, state, "cost_unknown", "BUDGET_EXCEEDED")
        spent = self.conn.execute("SELECT COALESCE(SUM(usd), 0) FROM dss.jev_calls WHERE NOT cache_hit").fetchone()[0]
        if not spent < self.budget:
            return self._fail(h, run_id, as_of, state, "budget", "BUDGET_EXCEEDED")
        t0 = time.perf_counter()
        if self.api == "chat":
            reason, data = self._post(chat_payload(self.model, state, questions))
            data = from_chat(data) if reason is None else data
        else:
            reason, data = self._post({"model": self.model, "state": state, "questions": questions})
        ms = (time.perf_counter() - t0) * 1000
        usd = None
        if reason is None:
            reason, usd, usage = self._parse(data, questions)
            if reason is not None and usd is None:
                return self._fail(h, run_id, as_of, state, reason, "COST_UNKNOWN", latency_ms=ms)
        if reason is not None:
            return self._fail(h, run_id, as_of, state, reason, latency_ms=ms, usd=usd)
        if usd is None:
            return self._fail(h, run_id, as_of, state, "no_cost", "COST_UNKNOWN", latency_ms=ms)
        model = data.get("model") if isinstance(data.get("model"), str) else self.model
        if not model.startswith("typesafe/jev-") or model.startswith("typesafe/jev-router"):
            return self._fail(h, run_id, as_of, state, "model_not_jev", latency_ms=ms, usd=usd)
        self._log(h, run_id, as_of, state, canonical(data["answers"]), model, ms, usage, usd, OK, False)
        return JevResult(OK, data["answers"], usage=usage, latency_ms=ms, model=model)

    def _parse(self, data, questions):
        """(reason, usd, usage) từ phản hồi 200: reason None nếu hợp lệ."""
        reason = usage = None
        u = data.get("usage")
        c = u.get("cost") if isinstance(u, dict) else None
        usd = float(c) if _num(c) and c >= 0 else None
        try:
            validate_answers(data.get("answers"), questions)
            if c is not None and usd is None:
                raise ValueError("cost")
            if self._key and self._key in canonical(data):
                raise ValueError("key_echo")
            usage = data["usage"]
            if not (isinstance(usage.get("input_tokens"), int) and isinstance(usage.get("output_tokens"), int)):
                raise TypeError("usage")
        except (ValueError, KeyError, TypeError, AttributeError):
            reason = "bad_schema"
        return reason, usd, usage

    def _post(self, payload):
        """(reason, data): reason None nếu thành công. Retry với timeout/mạng/429/5xx; 4xx khác không retry."""
        headers = {"Authorization": f"Bearer {self._key}", "User-Agent": self.ua}
        reason = "error"
        with httpx.Client(timeout=self.timeout, transport=self._transport) as c:
            for attempt in range(self.retries + 1):
                if attempt:
                    self._sleep(0.5 * 2 ** (attempt - 1))
                try:
                    r = c.post(self.url, json=payload, headers=headers)
                except httpx.TimeoutException:
                    reason = "timeout"
                    continue
                except Exception as e:  # noqa: BLE001
                    reason = f"error_{type(e).__name__}"
                    continue
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except (ValueError, RecursionError):
                        return "bad_json", None
                    return (None, data) if isinstance(data, dict) else ("bad_schema", None)
                reason = f"http_{r.status_code}"
                if r.status_code != 429 and r.status_code < 500:
                    break
        return reason, None

    def _fail(self, h, run_id, as_of, state, reason, db_status=UNAVAILABLE, latency_ms=None, usd=None):
        log.warning("Jev không khả dụng: %s", reason)
        self._log(h, run_id, as_of, state, canonical({"error": reason}), self.model, latency_ms, {}, usd, db_status, False)
        return JevResult(UNAVAILABLE, reason=reason, latency_ms=latency_ms)

    def _log(self, h, run_id, as_of, state, answers, model, latency_ms, usage, usd, status, cache_hit):
        with engine.write(self.conn):
            self.conn.execute(
                "INSERT INTO dss.jev_calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [uuid.uuid4().hex, run_id, as_of, model, self.qv, h, canonical(state), answers, latency_ms,
                 usage.get("input_tokens"), usage.get("output_tokens"), usd, status, cache_hit])


class MockJev:
    """Cùng giao diện `ask` với JevClient, chỉ cho unit test. Kết quả luôn gắn model="MOCK" (không vào báo cáo).

    `answers`: dict hoặc callable(state, questions) → dict; `fail`: mã lý do → JEV_UNAVAILABLE.
    """

    def __init__(self, answers=None, fail=None):
        """Nhận câu trả lời cố định `answers` hoặc lỗi `fail` giả lập."""
        self.answers, self.fail, self.calls = answers, fail, []

    def ask(self, state, questions, run_id=None, as_of=None):
        """Ghi lại lời gọi và trả câu trả lời giả (nhãn MOCK)."""
        self.calls.append((state, questions))
        if self.fail or self.answers is None:
            return JevResult(UNAVAILABLE, reason=self.fail or "mock", model="MOCK")
        a = self.answers(state, questions) if callable(self.answers) else self.answers
        return JevResult(OK, copy.deepcopy(a), model="MOCK")
