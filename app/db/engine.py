"""Kết nối DuckDB dùng chung.

Một tiến trình ghi duy nhất: `get_conn()` giữ một kết nối cho cả tiến trình; ghi qua `write()` (khoá luồng, tái nhập),
đọc qua `get_conn().cursor()` riêng cho mỗi luồng.
"""
import os
import threading
from contextlib import contextmanager
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = "data/dss_vn30.duckdb"

_conn = None
_conn_path = None
_lock = threading.RLock()
_depth = 0
_failed = False
_owner = None


def in_write():
    """True nếu luồng hiện tại đang ở trong một `write()` chưa đóng."""
    return _depth > 0 and _owner == threading.get_ident()


def db_path():
    """Đường dẫn file DuckDB (`DUCKDB_PATH` hoặc mặc định)."""
    p = Path(os.environ.get("DUCKDB_PATH", DEFAULT_PATH))
    return p if p.is_absolute() else ROOT / p


def get_conn(path=None, read_only=False):
    """Kết nối dùng chung; đổi `path` thì đóng kết nối cũ (dùng trong test)."""
    global _conn, _conn_path
    path = Path(path) if path else db_path()
    if _conn is None or _conn_path != path:
        close()
        path.parent.mkdir(parents=True, exist_ok=True)
        _conn = duckdb.connect(str(path), read_only=read_only)
        _conn_path = path
    return _conn


def close():
    """Đóng kết nối DuckDB dùng chung."""
    global _conn, _conn_path
    if _conn is not None:
        _conn.close()
    _conn, _conn_path = None, None


@contextmanager
def write(conn=None):
    """Khoá luồng tái nhập; chỉ lớp ngoài cùng BEGIN/COMMIT, lỗi ở bất kỳ lớp nào (kể cả khi bị bắt) thì lớp ngoài
    cùng ROLLBACK."""
    global _depth, _failed, _owner
    conn = conn or get_conn()
    with _lock:
        outer = _depth == 0
        if outer:
            conn.execute("BEGIN")
            _failed = False
            _owner = threading.get_ident()
        _depth += 1
        try:
            yield conn
            if outer:
                conn.execute("ROLLBACK" if _failed else "COMMIT")
        except BaseException:
            _failed = True
            if outer:
                conn.execute("ROLLBACK")
            raise
        finally:
            _depth -= 1
            if outer:
                _owner = None
