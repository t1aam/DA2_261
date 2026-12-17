"""Lỗi API: mọi phản hồi lỗi là JSON {"detail": "<tiếng Việt>"}; không traceback, không đường dẫn tuyệt đối, không khoá API."""
import logging
import os
import re

import duckdb
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ui import data as D

log = logging.getLogger("dss.api")

CATALOG_MSG = "Cơ sở dữ liệu chưa có lược đồ. Kiểm tra DUCKDB_PATH hoặc chạy `make migrate` rồi tải dữ liệu."
LOCK_MSG = "Không mở được cơ sở dữ liệu. Nếu backtest đang chạy, đợi xong rồi thử lại."
HTTP_VI = {400: "Yêu cầu không hợp lệ.", 404: "Không tìm thấy.", 405: "Phương thức không được hỗ trợ.", 413: "Dữ liệu gửi lên quá lớn.",
           429: "Quá nhiều yêu cầu, thử lại sau."}
_PATH = re.compile(r"[A-Za-z]:[\\/][^'\";\n]*[\w.\-]|\\\\[^'\";\n]*[\w.\-]|(?<![\w.])/(?:[\w.\- ]+/)+[\w.\-]*")
_SECRET_ENV = ("OPENROUTER_API_KEY", "JEV_API_KEY", "VCI_TOKEN")


class ApiError(Exception):
    """Lỗi nghiệp vụ có mã HTTP và thông điệp tiếng Việt cho người dùng."""

    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


def safe_msg(text, core=False):
    """Thông điệp lỗi an toàn: bỏ đường dẫn tuyệt đối và mọi khoá API đang đặt trong môi trường; `core=True` (lỗi từ lõi, số kiểu
    en-US) thì đổi số sang vi-VN như `common.guard`."""
    s = _PATH.sub("<đường dẫn>", D.fmt_msg(text) if core else str(text))
    if core and ("positive definite" in s or "singular matrix" in s.lower()):
        s = "Không tính được vì ma trận hiệp phương sai suy biến (ví dụ độ kéo tương quan = 1). Giảm độ kéo tương quan hoặc đổi thiết lập rồi thử lại."
    for name in _SECRET_ENV:
        v = os.environ.get(name)
        if v and len(v) >= 6:
            s = s.replace(v, "***")
    return s


def _json(status, detail):
    return JSONResponse(status_code=status, content={"detail": detail})


_VI = {"missing": "thiếu trường bắt buộc", "string_too_long": "quá dài", "too_long": "có quá nhiều phần tử",
       "too_short": "có quá ít phần tử", "greater_than": "phải lớn hơn giới hạn cho phép", "greater_than_equal": "nhỏ hơn giới hạn cho phép",
       "less_than": "phải nhỏ hơn giới hạn cho phép", "less_than_equal": "vượt giới hạn cho phép",
       "finite_number": "phải là số hữu hạn", "string_pattern_mismatch": "sai định dạng", "literal_error": "không thuộc các lựa chọn cho phép",
       "json_invalid": "nội dung JSON không hợp lệ", "extra_forbidden": "trường không được hỗ trợ",
       "float_parsing": "phải là số", "int_parsing": "phải là số nguyên", "string_type": "phải là chuỗi"}


def _validation(_req: Request, exc: RequestValidationError):
    parts = []
    for e in exc.errors()[:3]:
        loc = ".".join(str(p) for p in e["loc"] if p not in ("body", "query", "path"))
        parts.append(f"{loc or 'yêu cầu'}: {_VI.get(e['type'], 'giá trị không hợp lệ')}")
    return _json(422, "Dữ liệu gửi lên không hợp lệ: " + "; ".join(parts) + ".")


def install(app):
    """Gắn bộ xử lý lỗi chung vào `app`."""
    @app.exception_handler(ApiError)
    def _api(_req, exc):
        return _json(exc.status, safe_msg(exc.detail))

    app.add_exception_handler(RequestValidationError, _validation)

    @app.exception_handler(StarletteHTTPException)
    def _http(_req, exc):
        return _json(exc.status_code, HTTP_VI.get(exc.status_code, "Yêu cầu không xử lý được."))

    @app.exception_handler(duckdb.CatalogException)
    def _catalog(_req, _exc):
        return _json(503, CATALOG_MSG)

    @app.exception_handler(duckdb.Error)
    def _duck(_req, _exc):
        return _json(503, LOCK_MSG)

    @app.exception_handler(ValueError)
    def _value(_req, exc):
        return _json(422, safe_msg(exc, core=True))

    @app.exception_handler(Exception)
    def _any(_req, exc):
        log.error("lỗi không lường trước: %s", type(exc).__name__)
        return _json(500, "Lỗi xử lý nội bộ; kiểm tra dữ liệu ở trang Dữ liệu và mô hình hoặc đổi thiết lập.")
