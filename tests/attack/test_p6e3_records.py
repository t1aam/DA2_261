"""Red-team: backtest Jev (`jev_backtest.py`, `backtest.py`, `state_builder.build_state(anonymous=)`).

DuckDB tạm (tmp_path, fixture `env` của tests/test_jev_backtest.py), MockJev / httpx.MockTransport — KHÔNG gọi Jev thật,
không chạm data/dss_vn30.duckdb. Mỗi test một lỗi; docstring: kịch bản → kết quả đúng mong đợi."""
import json
import sys
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_backtest import DAYS, TICK, bt_settings, fake_model_factory, seed_db
from test_jev_backtest import env, mock_answers, run  # noqa: F401
from test_jev_client import KEY

from app.backtest import jev_backtest as JB
from app.backtest.backtest import run_backtest
from app.config import load_settings
from app.db import engine, migrate, repository
from app.dss.monitoring.jev_client import JevClient, JevResult, MockJev


def _body(answers):
    return {"answers": answers, "model": "typesafe/jev-1.14-20260917",
            "usage": {"input_tokens": 100, "output_tokens": 10, "cost": 0.00002}}


def test_reask_answer_with_extra_q_action_key_is_recorded_as_main(env):  # noqa: F811
    """Kịch bản: Q_VIEW_TRUST = 0,1 ≤ θ_lo nên mỗi mốc có lời hỏi lại chỉ gồm Q_PORTFOLIO. Phản hồi hỏi lại hợp lệ nhưng kèm khoá
    thừa `Q_ACTION` (validate_answers bỏ qua khoá thừa → lưu status OK). build_records phân loại bằng `"Q_ACTION" in answers`
    nên coi lời hỏi lại là câu trả lời chính: ghi đè/nhập nhằng `answers`, `reask` = None.
    Mong đợi: bản ghi mỗi mốc giữ câu trả lời chính (Q_ACTION = REBALANCE của lời gọi đủ 5 câu) và `reask` = câu trả lời hỏi lại
    (phân loại theo câu hỏi đã gửi, không theo khoá do phía ngoài trả về). Sai → top-1/Brier/ECE và lưới chọn θ tính trên
    dữ liệu sai."""
    c, s, views, _ = env
    main = mock_answers(action="REBALANCE", conf=0.9, trust=0.1)

    def handler(request):
        q = json.loads(request.content)["questions"]
        a = main(None, q)
        if "Q_ACTION" not in q:
            a = {"Q_PORTFOLIO": a["Q_PORTFOLIO"], "Q_ACTION": {"type": "choice", "choice": "HOLD", "confidence": 0.99}}
        return httpx.Response(200, json=_body(a))

    cl = JevClient(c, load_settings(), api_key=KEY, budget_usd=1.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    r = run(env, "R_shadow", cl, "xk")
    st = JB.jev_settings()
    recs = JB.build_records(c, "xk", "R_shadow", "B3", r, views, {**st, "profiles": s["profiles"], "portfolio": s["portfolio"]})
    n_reask = c.execute("SELECT COUNT(*) FROM dss.jev_calls WHERE run_id = 'xk' AND status = 'OK' AND "
                        "json_extract_string(answers, '$.Q_ACTION.choice') = 'HOLD'").fetchone()[0]
    assert n_reask > 0
    for x in recs:
        assert x["answers"]["Q_ACTION"]["choice"] == "REBALANCE", x["date"]
        assert x["reask"] is not None, x["date"]


def test_in_sample_labels_use_prices_after_cal_end(env, monkeypatch):  # noqa: F811
    """Kịch bản: mốc t ≤ CAL_END nhưng t + H phiên > CAL_END. build_records gắn in_sample = (t ≤ CAL_END) và nhãn U/label_* dùng giá
    tới t + H, tức giá thuộc giai đoạn ngoài mẫu; `--stage calibrate` lấy mọi bản ghi in_sample để chọn θ → tập hiệu chỉnh không
    tách khỏi ngoài mẫu (với CAL_END = 2021-12-31, H = 20: mốc cuối 2021 dùng giá tháng 1/2022).
    Mong đợi: bản ghi in_sample có nhãn chỉ khi cửa sổ nhãn kết thúc ≤ CAL_END (purge/embargo H phiên ở ranh giới)."""
    c, s, views, _ = env
    cut = DAYS[100]
    monkeypatch.setattr(JB, "CAL_END", str(cut.date()))
    r = run(env, "R_shadow", MockJev(mock_answers()), "cal")
    st = JB.jev_settings()
    recs = JB.build_records(c, "cal", "R_shadow", "B3", r, views, {**st, "profiles": s["profiles"], "portfolio": s["portfolio"]})
    dates = repository.load_panel("2100-01-01", conn=c).index
    h = s["portfolio"]["rebalance_every_h"]
    leaky = [x["date"] for x in recs if x["in_sample"] and x["U"]
             and dates[dates.get_loc(pd.Timestamp(x["date"])) + h] > cut]
    assert any(x["in_sample"] for x in recs)
    assert not leaky, f"nhãn trong mẫu dùng giá sau CAL_END: {leaky}"


def test_capped_client_lets_one_paid_request_past_the_cap():
    """Kịch bản: `--max-requests N` (trần request Jev thật, mỗi request tốn tiền). CappedClient gọi client trước rồi mới so trần,
    nên request thứ N+1 đã được gửi (và trả tiền, ghi dss.jev_calls) rồi mới ném RuntimeError.
    Mong đợi: số request thật gửi đi ≤ N; vượt trần thì ném lỗi TRƯỚC khi gọi client."""
    class Paid:
        n = 0

        def ask(self, state, questions, run_id=None, as_of=None):
            Paid.n += 1
            return JevResult("OK", {}, cache_hit=False)

    cap = JB.CappedClient(Paid(), 2)
    try:
        for _ in range(5):
            cap.ask({}, {})
    except RuntimeError:
        pass
    assert Paid.n <= 2, f"đã gửi {Paid.n} request thật với trần 2"


def test_anonymous_state_leaks_ticker_through_sector_fallback(tmp_path):
    """Kịch bản: một mã không có ngành ICB (market.tickers.icb_sector NULL → load_sectors bỏ qua). run_backtest dựng
    ctx.sectors = {c: sectors.get(c, c)} nên ngành của mã đó là CHÍNH MÃ CỔ PHIẾU; metrics `sector_weights` của mọi phương án mang
    khoá = mã, và build_state(anonymous=True) chỉ ẩn `top5`/holdings, không ẩn `sector_weights` → mã lọt vào payload gửi Jev.
    Mong đợi: payload ẩn danh không chứa mã cổ phiếu ở bất kỳ đâu (kể cả khoá của sector_weights)."""
    c = engine.get_conn(tmp_path / "sec.duckdb")
    try:
        migrate.migrate(c)
        seed_db(c)
        with engine.write(c):
            c.execute("UPDATE market.tickers SET icb_sector = NULL WHERE ticker = 'F'")
        s = bt_settings()
        m = MockJev(mock_answers())
        run_backtest({"B3": fake_model_factory([])}, strategies=["J"], settings=s, run_id="sec", conn=c, client=m,
                     jev_extras=JB.jev_extras)
        assert m.calls
        for state, _ in m.calls:
            for name, met in state["candidates"].items():
                leaked = set(met.get("sector_weights", {})) & set(TICK)
                assert not leaked, f"{name}: mã {leaked} trong sector_weights"
    finally:
        engine.close()
