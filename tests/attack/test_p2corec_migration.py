"""Red-team: migration 002 trên DB đã có dữ liệu. DuckDB tạm trong tmp_path."""
import pytest

from app.db import engine, migrate


@pytest.fixture
def conn_001(tmp_path):
    """DB chỉ mới áp 001."""
    c = engine.get_conn(tmp_path / "m.duckdb")
    migrate.applied(c)
    f = migrate.MIGRATIONS / "001_init.sql"
    with engine.write(c):
        c.execute(f.read_text(encoding="utf-8"))
        c.execute("INSERT INTO meta.schema_version (version, name) VALUES (1, ?)", [f.name])
    yield c
    engine.close()


def test_002_on_nonempty_tables_does_not_silently_drop_data(conn_001):
    """Kịch bản: DB ở lược đồ 001 đã có dòng trong dss.approvals và market.ingestion_log (ghi tay hoặc công cụ khác
    trong lúc 002 chưa áp). 002 giả định "các bảng dựng lại đều rỗng" và DROP + CREATE không kiểm → `make migrate`
    xoá sạch dữ liệu, báo thành công, ghi schema_version = 2.
    Đúng: hoặc migrate dừng có lỗi (002 không được ghi vào schema_version, dữ liệu còn), hoặc dữ liệu được giữ."""
    c = conn_001
    c.execute("INSERT INTO dss.approvals (run_id, user_id, decision) VALUES ('r0', 'u1', 'APPROVE')")
    c.execute("INSERT INTO market.ingestion_log (run_id, mode, ticker, rows, status) "
              "VALUES ('i0', 'full', 'FPT', 1000, 'ok')")
    try:
        migrate.migrate(c)
    except Exception:  # noqa: BLE001
        versions = {r[0] for r in c.execute("SELECT version FROM meta.schema_version").fetchall()}
        assert 2 not in versions
    n_appr = c.execute("SELECT COUNT(*) FROM dss.approvals").fetchone()[0]
    n_log = c.execute("SELECT COUNT(*) FROM market.ingestion_log").fetchone()[0]
    assert (n_appr, n_log) == (1, 1), f"002 xoá âm thầm: approvals {n_appr}/1, ingestion_log {n_log}/1"
