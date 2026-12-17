"""Huấn luyện trước song song cho run_backtest — kết quả trùng tuyệt đối bản tuần tự, chỉ dùng mô hình khi khoá khớp."""
import json

import numpy as np
import pandas as pd

from app.backtest import prefit
from app.backtest.backtest import run_backtest
from app.dss.types import ViewSet
from tests.test_backtest import bt_settings, conn, seed_db  # noqa: F401


class DetModel:
    """Mô hình tất định, pickle được (cấp module): fit nhớ trung bình lợi suất theo cột, nên kết quả phụ thuộc đúng tập cột."""

    def fit(self, returns, as_of, market=None):
        assert returns.index.max() <= pd.Timestamp(as_of)
        self.mean_ = returns.tail(120).mean()
        return self

    def predict(self, returns, as_of, market=None):
        n = returns.shape[1]
        q = self.mean_.reindex(returns.columns).fillna(0.0).to_numpy() * 20
        om = returns.tail(60).var().to_numpy() * 20
        skill = np.linspace(-0.1, 0.3, n)
        kept = skill > 0
        return ViewSet("B3", pd.Timestamp(as_of).date(), list(returns.columns), q, np.where(kept, om, np.inf), skill, kept, np.sqrt(om))


def _nav(c, run_id):
    return c.execute("SELECT strategy, date, nav FROM dss.backtest_results WHERE run_id = ? ORDER BY 1, 2", [run_id]).df()


def test_plan_marks_every_kth_rebalance():
    dates = pd.bdate_range("2024-01-01", periods=100)
    raw = np.ones((100, 3))
    raw[40, 1] = np.nan
    p = prefit.plan(dates, raw, ["A", "B", "C"], i0=0, H=20, retrain_every=2)
    assert [i for i, _ in p] == [0, 40, 40, 80] and p[1][1] == ["A", "C"] and p[2][1] == ["A", "B", "C"]
    raw2 = np.ones((100, 3))
    raw2[:, 2] = np.nan
    assert [c for _, c in prefit.plan(dates, raw2, ["A", "B", "C"], 0, 20, 2)] == [["A", "B"]] * 3


def test_parallel_equals_sequential_and_uses_prefit(conn):  # noqa: F811
    seed_db(conn)
    s = bt_settings()
    run_backtest({"B3": DetModel}, settings=s, run_id="seq", conn=conn)
    run_backtest({"B3": DetModel}, settings=s, run_id="par", conn=conn, prefit_workers=2)
    a, b = _nav(conn, "seq"), _nav(conn, "par")
    assert len(a) and a[["strategy", "date"]].equals(b[["strategy", "date"]]) and np.array_equal(a["nav"].to_numpy(), b["nav"].to_numpy())
    va = conn.execute("SELECT * FROM model.views WHERE run_id = 'seq' ORDER BY ALL").df().drop(columns="run_id")
    vb = conn.execute("SELECT * FROM model.views WHERE run_id = 'par' ORDER BY ALL").df().drop(columns="run_id")
    assert va.equals(vb)
    cfg = json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = 'par'").fetchone()[0])
    assert cfg["prefit"]["workers"] == 2 and cfg["prefit"]["hits"] >= 1 and cfg["prefit"]["hits"] + cfg["prefit"]["misses"] >= 1
    assert "prefit" not in json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = 'seq'").fetchone()[0])


def test_key_mismatch_falls_back_to_inline_fit(conn, monkeypatch):  # noqa: F811
    seed_db(conn)
    real = prefit.prefit

    def wrong_cols(*a, **k):
        return {(n, d, cols[:-1]): m for (n, d, cols), m in real(*a, **k).items()}

    monkeypatch.setattr(prefit, "prefit", wrong_cols)
    s = bt_settings()
    run_backtest({"B3": DetModel}, settings=s, run_id="seq2", conn=conn)
    run_backtest({"B3": DetModel}, settings=s, run_id="par2", conn=conn, prefit_workers=2)
    assert np.array_equal(_nav(conn, "seq2")["nav"].to_numpy(), _nav(conn, "par2")["nav"].to_numpy())
    cfg = json.loads(conn.execute("SELECT config FROM dss.runs WHERE run_id = 'par2'").fetchone()[0])
    assert cfg["prefit"]["hits"] == 0 and cfg["prefit"]["misses"] >= 1


def test_children_do_not_rerun_main_script(conn, tmp_path, monkeypatch):  # noqa: F811
    """Tái hiện: Streamlit AppTest đặt __main__ là script trang; spawn chạy lại __main__ trong con → con chết (BrokenProcessPool)."""
    import sys
    import types
    boom = tmp_path / "boom_main.py"
    boom.write_text("raise RuntimeError('không được chạy lại script chính trong tiến trình con')\n", encoding="utf-8")
    fake = types.ModuleType("__main__")
    fake.__file__ = str(boom)
    monkeypatch.setitem(sys.modules, "__main__", fake)
    seed_db(conn)
    s = bt_settings()
    run_backtest({"B3": DetModel}, settings=s, run_id="seq3", conn=conn)
    run_backtest({"B3": DetModel}, settings=s, run_id="par3", conn=conn, prefit_workers=2)
    assert np.array_equal(_nav(conn, "seq3")["nav"].to_numpy(), _nav(conn, "par3")["nav"].to_numpy())
    assert sys.modules["__main__"] is fake
