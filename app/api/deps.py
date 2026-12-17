"""Phần dùng chung của các route: kết nối DB, khoá/ bộ nhớ đệm, thiết lập không trạng thái, bundle, luồng giải QP.

Nguồn: `app/ui/common.py` (`get_conn`, `key`, `bundle`), `app/ui/pages/4_Kich_ban.py` (`_solver_thread`). Không import `streamlit`.
"""
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Annotated

import duckdb
from fastapi import Depends

from app.api.errors import CATALOG_MSG, LOCK_MSG, ApiError
from app.db import engine
from app.ui import data as D

BUNDLE_SIZE, TTL_S = 8, 600
REC_SIZE, REC_TTL_S = 16, 3600


class TTLCache:
    """LRU có hạn dùng (giây) và khoá luồng; `get_or_build` giữ khoá khi dựng để hai yêu cầu cùng khoá không dựng hai lần."""

    def __init__(self, size, ttl, clock=time.monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self._d, self._lock = OrderedDict(), threading.RLock()

    def get(self, key, default=None):
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                return default
            if self.clock() - hit[0] > self.ttl:
                del self._d[key]
                return default
            self._d.move_to_end(key)
            return hit[1]

    def put(self, key, value):
        with self._lock:
            self._d[key] = (self.clock(), value)
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)
        return value

    def get_or_build(self, key, build):
        with self._lock:
            hit = self.get(key)
            return hit if hit is not None else self.put(key, build())

    def clear(self):
        with self._lock:
            self._d.clear()


BUNDLES = TTLCache(BUNDLE_SIZE, TTL_S)
MISC = TTLCache(32, TTL_S)
RECS = TTLCache(REC_SIZE, REC_TTL_S)
SOLVER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dss-solver")


def solve(fn, *args):
    """Chạy bài tối ưu trên một luồng sống lâu: bài QP cvxpy được cache theo luồng nên không dựng lại mỗi yêu cầu."""
    return SOLVER.submit(fn, *args).result()


def today(conn=None):
    """Ngày "hôm nay" của ứng dụng (`ui.data.today`: chế độ demo → ngày sau phiên dữ liệu mới nhất); không có kết nối → ngày máy."""
    return D.today(conn) if conn is not None else date.today()


def get_db():
    """Kết nối DuckDB dùng chung như Streamlit; chưa có lược đồ hoặc bị khoá → 503 (thông điệp như `common.get_conn`, không lộ đường dẫn)."""
    try:
        conn = engine.get_conn()
        conn.cursor().execute("SELECT 1 FROM market.prices_daily LIMIT 1")
        return conn
    except duckdb.CatalogException:
        raise ApiError(503, CATALOG_MSG) from None
    except duckdb.Error:
        raise ApiError(503, LOCK_MSG) from None


Db = Annotated[duckdb.DuckDBPyConnection, Depends(get_db)]


def require_data(conn):
    """Ngày dữ liệu mới nhất; DB chưa có giá → 409."""
    latest = D.latest_date(conn)
    if latest is None:
        raise ApiError(409, "Cơ sở dữ liệu chưa có giá. Chạy `python -m app.data.jobs full` để tải dữ liệu rồi thử lại.")
    return latest


def db_key(conn):
    """Khoá cache theo DB (như `common.key`): đổi khi DB khác, có giá mới, nhận định mới hoặc kết quả backtest mới."""
    row = conn.cursor().execute("SELECT (SELECT max(date) FROM market.prices_daily), (SELECT count(*) FROM model.views), "
                                "(SELECT count(*) FROM dss.backtest_metrics)").fetchone()
    return (str(engine.db_path()), *row)


def resolve_setup(conn, body, info=None):
    """SetupIn → `data.Setup` đã qua `data.check_setup` (cùng kiểm tra với trang Thiết lập); có lỗi → 422 kèm mọi thông điệp."""
    info = info or D.market_info(conn)
    setup, errs = D.check_setup(body.capital, body.profile, body.risk_lambda, body.w_max, body.g_max, body.holdings_frame(), info,
                                body.view_model, levers=body.levers())
    if setup is None:
        raise ApiError(422, " ".join(m for msgs in errs.values() for m in msgs))
    return setup


def get_bundle(conn, setup, day=None):
    """Bundle DSS cho `setup` (cache LRU 8, TTL 600 s; khoá = DB, thiết lập, ngày) — cùng cách dựng với `common.bundle`."""
    day = day or today(conn)

    def build():
        _, views = D.load_live_views(conn)
        return D.build_bundle(conn, setup, views, day)
    return BUNDLES.get_or_build((db_key(conn), setup, day), build)


def setup_dict(s):
    """`data.Setup` → dict JSON."""
    return {"capital": s.capital, "profile": s.profile, "risk_lambda": s.risk_lambda, "w_max": s.w_max, "g_max": s.g_max,
            "holdings": [[t, n] for t, n in s.holdings], "view_model": s.view_model, **D.lever_dict(s)}
