"""Red-team: engine.write tái nhập."""
import pytest

from app.db import engine


@pytest.fixture
def conn(tmp_path):
    c = engine.get_conn(tmp_path / "attack.duckdb")
    c.execute("CREATE TABLE t (x INTEGER)")
    yield c
    engine.close()


def test_inner_write_error_rolls_back_even_if_caught(conn):
    """Kịch bản: lớp ngoài ghi x=1, lớp trong ghi x=2 rồi ném lỗi; lớp ngoài bắt lỗi và đi tiếp. Docstring hứa
    'lỗi ở bất kỳ lớp nào thì lớp ngoài cùng ROLLBACK', nhưng lớp trong không đánh dấu giao dịch hỏng nên lớp ngoài
    COMMIT cả x=2 (ghi dở của lớp trong). Đúng: x=2 không được commit."""
    with engine.write(conn):
        conn.execute("INSERT INTO t VALUES (1)")
        try:
            with engine.write(conn):
                conn.execute("INSERT INTO t VALUES (2)")
                raise RuntimeError("lỗi lớp trong")
        except RuntimeError:
            pass
    assert 2 not in [r[0] for r in conn.execute("SELECT x FROM t").fetchall()]
