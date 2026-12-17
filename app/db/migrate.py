"""Áp dụng tuần tự app/db/migrations/NNN_*.sql chưa chạy; phiên bản ghi trong meta.schema_version.

Chạy: python -m app.db.migrate [đường_dẫn_db]
"""
import sys
from pathlib import Path

from . import engine

MIGRATIONS = Path(__file__).parent / "migrations"


def applied(conn):
    """Tập phiên bản lược đồ đã áp dụng."""
    conn.execute("CREATE SCHEMA IF NOT EXISTS meta")
    conn.execute("CREATE TABLE IF NOT EXISTS meta.schema_version ("
                 "version INTEGER PRIMARY KEY, name VARCHAR, applied_at TIMESTAMP DEFAULT current_timestamp)")
    return {r[0] for r in conn.execute("SELECT version FROM meta.schema_version").fetchall()}


def migrate(conn=None):
    """Trả về danh sách file vừa áp dụng."""
    conn = conn or engine.get_conn()
    done = applied(conn)
    new = []
    for f in sorted(MIGRATIONS.glob("[0-9][0-9][0-9]_*.sql")):
        v = int(f.name[:3])
        if v in done:
            continue
        with engine.write(conn):
            conn.execute(f.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO meta.schema_version (version, name) VALUES (?, ?)", [v, f.name])
        new.append(f.name)
    return new


if __name__ == "__main__":
    c = engine.get_conn(sys.argv[1] if len(sys.argv) > 1 else None)
    files = migrate(c)
    print(f"{engine._conn_path}: áp dụng {len(files)} migration {files}")
