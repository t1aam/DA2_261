"""Trợ lý hỏi đáp: công cụ chỉ đọc, vòng gọi công cụ qua API chat giả (httpx.MockTransport), ngân sách, lỗi → không ném,
kiểm số bịa, câu trả lời mẫu khi không có mô hình, trang 9 ở chế độ mẫu và chế độ có mô hình. DB tạm, không gọi mạng."""
import json

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.db import engine, migrate
from app.ui import assistant as A
from app.ui import data as D
from scripts import prepare_demo
from tests.test_ui import UI, FakeModel, seed

KEY = "sk-test-khong-that-123"
WRITE_TABLES = ("dss.runs", "dss.decisions", "dss.orders", "dss.rule_events", "dss.approvals", "model.candidates", "model.views")


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "bot.duckdb"))
    engine.close()
    st.cache_data.clear()
    st.cache_resource.clear()
    c = engine.get_conn()
    migrate.migrate(c)
    seed(c)
    prepare_demo.prepare(c, models=(FakeModel,))
    yield c
    engine.close()


def ctx_of(conn, holdings=(("AAA", 100.0),)):
    import dataclasses
    return A.ToolContext(conn, dataclasses.replace(D.default_setup(), holdings=holdings))


def counts(conn):
    return {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in WRITE_TABLES}


def chat_resp(content=None, calls=None, cost=0.001, pt=100, ct=20):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(calls)]
    usage = {"prompt_tokens": pt, "completion_tokens": ct}
    if cost is not None:
        usage["cost"] = cost
    return {"model": "anthropic/claude-haiku-5.5", "choices": [{"message": msg}], "usage": usage}


class Server:
    """Máy chủ giả: trả lần lượt các phản hồi trong `script` (hàm nhận thân request → (mã, json))."""
    def __init__(self, *script):
        self.script, self.requests = list(script), []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((request, body))
        step = self.script[min(len(self.requests), len(self.script)) - 1]
        code, data = step(body) if callable(step) else step
        return httpx.Response(code, json=data)

    def bot(self, conn, **kw):
        return A.Assistant(conn, api_key=KEY, transport=httpx.MockTransport(self), **kw)


def test_tool_list_matches_handlers_and_has_no_write_tool():
    names = [t["function"]["name"] for t in A.TOOLS]
    assert names == list(A.HANDLERS) and len(set(names)) == len(names)
    for n in names:
        assert n.startswith(("xem_", "giai_thich_")), n


def test_every_tool_runs_and_writes_nothing(conn):
    before = counts(conn)
    ctx = ctx_of(conn)
    for name in A.HANDLERS:
        args = {"ky": "M"} if name == "xem_thi_truong" else {"ma": "AAA"} if name == "xem_ma" else {}
        out = A.run_tool(ctx, name, args)
        assert isinstance(out, dict) and "loi" not in out, (name, out)
        json.dumps(out, ensure_ascii=False, default=str)
    assert counts(conn) == before


def test_recommendation_tool_matches_page_logic(conn):
    ctx = ctx_of(conn)
    out = A.t_recommendation(ctx)
    _, d, orders = D.evaluate(ctx.bundle)
    assert out["hanh_dong"] == D.ACTION_VI.get(d.action, d.action or "–")
    assert len(out["lenh"]) == len(orders)
    assert [o["ma"] for o in out["lenh"]] == [o.ticker for o in orders]


def test_split_warnings_names_other_candidates():
    """Mô hình không được nhận cảnh báo 'CVaR95 9,5% vượt ngưỡng' của phương án Thận trọng là của danh mục đang giữ.
    Cảnh báo của danh mục được chọn và của cả phiên tách khỏi cảnh báo của phương án khác (kèm tên tiếng Việt)."""
    from app.dss.rules.engine import RuleEvent
    ev = [RuleEvent("R11", "soft", "HOLD", "3 names, HHI 0.029"), RuleEvent("R12", "soft", "CONSERVATIVE", "CVaR95 9.5% > 8.0%"),
          RuleEvent("R13", "soft", None, "valid views 13% < 30%"), RuleEvent("R10", "soft", "MIN_VAR", "turnover 57% > 30%")]
    mine, other = A.split_warnings(ev, "HOLD", {"R12": "Cảnh báo rủi ro"})
    assert mine == ["R11: 3 names, HHI 0,029", "R13: valid views 13% < 30%"]
    assert other == ["phương án thận trọng: Cảnh báo rủi ro: CVaR95 9,5% > 8,0%", "phương án rủi ro thấp nhất: R10: turnover 57% > 30%"]
    assert A.split_warnings(ev, "CONSERVATIVE", {})[0][0].startswith("R12")


def test_recommendation_tool_separates_other_candidates_warnings(conn):
    ctx = ctx_of(conn)
    out = A.t_recommendation(ctx)
    _, res = ctx.preview
    chosen = res.decision.portfolio
    n_other = sum(e.candidate not in (None, "FINAL", chosen) for e in res.warnings)
    assert len(out["canh_bao_phuong_an_khac"]) == n_other and len(out["canh_bao_nhe"]) == len(res.warnings) - n_other
    assert all(w.startswith("phương án ") for w in out["canh_bao_phuong_an_khac"]) and "ghi_chu_canh_bao" in out


def test_setup_tool_gives_weights_and_cash_share(conn):
    """Thiếu tỷ trọng thì mô hình tự chia tiền mặt/vốn (số bị đánh dấu chưa kiểm). Công cụ trả tỷ trọng từng mã và
    tỷ trọng tiền mặt trên tổng giá trị danh mục (= vốn: tiền mặt = vốn − giá trị cổ phiếu)."""
    ctx = ctx_of(conn)
    out = A.t_setup(ctx)
    c = ctx.bundle.ctx
    value = 100.0 * c.prices[c.tickers.index("AAA")]
    assert out["co_phieu_dang_giu"][0]["ty_trong"] == D.fmt_pct(value / c.nav)
    assert out["ty_trong_tien_mat"] == D.fmt_pct(c.cash / c.nav) and out["tong_gia_tri_danh_muc_dong"] == D.fmt_num(c.nav)
    assert c.cash + value == pytest.approx(c.nav)


def test_data_status_tool_says_flag_counts_are_history_rows(conn):
    """'co_chat_luong' {BAD_JUMP: 4} (số dòng giá cả lịch sử) dễ bị đọc thành '4 mã đang có cờ'. Khoá nói rõ
    là số dòng lịch sử, kèm danh sách mã bị gắn cờ ở phiên mới nhất."""
    out = A.t_data_status(ctx_of(conn))
    assert "co_chat_luong" not in out and isinstance(out["so_dong_gia_lich_su_bi_gan_co"], dict)
    assert out["ma_bi_gan_co_o_phien_moi_nhat"] == [] and "không phải số mã" in out["ghi_chu"]
    latest = D.latest_date(conn)
    conn.execute("UPDATE market.prices_daily SET quality_flag = 'BAD_JUMP' WHERE ticker = 'AAA' AND date = ?", [latest])
    out = A.t_data_status(ctx_of(conn))
    assert out["ma_bi_gan_co_o_phien_moi_nhat"] == ["AAA"] and out["so_dong_gia_lich_su_bi_gan_co"]["BAD_JUMP"] >= 1


def test_bad_tool_name_or_args_return_error_not_raise(conn):
    ctx = ctx_of(conn)
    assert "loi" in A.run_tool(ctx, "dat_lenh", {})
    assert "loi" in A.run_tool(ctx, "xem_ma", {"khong_co": 1})
    assert "loi" in A.t_ticker(ctx, "ZZZ")


def test_tool_loop_answers_from_tool_and_logs(conn):
    def final(body):
        tool_msg = next(m for m in body["messages"] if m["role"] == "tool")
        action = json.loads(tool_msg["content"])["hanh_dong"]
        return 200, chat_resp(f"Hệ thống khuyên {action}.", cost=0.002)
    srv = Server((200, chat_resp(None, [("xem_khuyen_nghi", {})])), final)
    rep = srv.bot(conn).ask("Khuyến nghị là gì?", [], ctx_of(conn))
    assert rep.ok and rep.reason is None and rep.rounds == 2
    assert rep.tools == [("xem_khuyen_nghi", {})] and rep.unverified == []
    assert rep.usd == pytest.approx(0.003)
    first = srv.requests[0][1]
    assert first["tools"] == A.TOOLS and first["tool_choice"] == "auto" and first["messages"][0]["content"] == A.SYSTEM
    assert srv.requests[0][0].headers["authorization"] == f"Bearer {KEY}"
    row = conn.execute("SELECT status, usd, tools, rounds, question, answer FROM dss.assistant_calls").fetchall()
    assert len(row) == 1 and row[0][0] == "OK" and row[0][1] == pytest.approx(0.003) and json.loads(row[0][2]) == ["xem_khuyen_nghi"]
    assert KEY not in json.dumps([list(r) for r in conn.execute("SELECT * FROM dss.assistant_calls").fetchall()], default=str)


def test_history_is_sent_without_old_tool_results(conn):
    srv = Server((200, chat_resp("Chào bạn.")))
    srv.bot(conn).ask("Còn gì nữa?", [("user", "Xin chào"), ("assistant", "Chào bạn"), ("tool", "{}")], ctx_of(conn))
    roles = [m["role"] for m in srv.requests[0][1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_invented_number_is_flagged(conn):
    srv = Server((200, chat_resp(None, [("xem_trang_thai_du_lieu", {})])), (200, chat_resp("Lợi suất sẽ đạt 12,34% và 1.234.567 đồng.")))
    rep = srv.bot(conn).ask("?", [], ctx_of(conn))
    assert rep.ok and rep.unverified == ["1.234.567", "12,34%"]


def test_numbers_from_earlier_turns_are_not_flagged(conn):
    """Câu thứ hai nhắc lại tỷ trọng đã tra ở câu đầu không bị báo 'không có trong dữ liệu'. Kết quả công cụ của các lượt
    trước (`known`) được tính là nguồn; số thật sự bịa vẫn bị đánh dấu; câu trả lời mang theo kết quả công cụ của lượt mình."""
    srv = Server((200, chat_resp(None, [("xem_trang_thai_du_lieu", {})])), (200, chat_resp("Như đã nói, HPG chiếm 12,34%.")))
    bot = srv.bot(conn)
    rep = bot.ask("?", [], ctx_of(conn))
    assert rep.unverified == ["12,34%"] and len(rep.sources) == 1 and "ngay_du_lieu_moi_nhat" in rep.sources[0]
    rep = bot.ask("?", [], ctx_of(conn), known=['{"ma_lon_nhat": [{"ma": "HPG", "ty_trong": "12,34%"}]}'])
    assert rep.ok and rep.unverified == [] and rep.sources == []
    rep = bot.ask("?", [], ctx_of(conn), known=['{"ty_trong": "9,99%"}'])
    assert rep.unverified == ["12,34%"]


def test_unverified_numbers_ignores_small_counts_and_matches_formats():
    src = '{"a": "5,63%", "b": "500.000.000", "ngay": "25/11/2026"}'
    assert A.unverified_numbers("Lãi 5,63%, vốn 500.000.000 đồng, ngày 25/11/2026, 3 mã, 20 phiên.", src) == []
    assert A.unverified_numbers("Lãi −5,63%.", src) == []
    assert A.unverified_numbers("Lãi 7,1%.", src) == ["7,1%"]


def test_no_key_makes_no_request(conn):
    srv = Server((200, chat_resp("x")))
    rep = A.Assistant(conn, api_key="", transport=httpx.MockTransport(srv)).ask("?", [], ctx_of(conn))
    assert not rep.ok and rep.reason == "no_key" and srv.requests == []


def test_budget_blocks_before_request(conn):
    srv = Server((200, chat_resp("x", cost=0.3)))
    bot = srv.bot(conn, budget_usd=0.5)
    assert bot.ask("1", [], ctx_of(conn)).ok
    assert bot.ask("2", [], ctx_of(conn)).ok
    rep = bot.ask("3", [], ctx_of(conn))
    assert rep.reason == "budget" and len(srv.requests) == 2


def test_budget_env_bad_value_blocks(conn, monkeypatch):
    monkeypatch.setenv("ASSISTANT_BUDGET_USD", "abc")
    srv = Server((200, chat_resp("x")))
    rep = A.Assistant(conn, api_key=KEY, transport=httpx.MockTransport(srv)).ask("?", [], ctx_of(conn))
    assert rep.reason == "budget" and srv.requests == []


@pytest.mark.parametrize("step, reason", [((400, {"error": "x"}), "http_400"), ((200, ["not", "dict"]), "bad_schema"),
                                          ((200, {"choices": []}), "bad_schema"), ((200, chat_resp("   ")), "empty")])
def test_errors_return_reason_and_log_failed(conn, step, reason):
    rep = Server(step).bot(conn).ask("?", [], ctx_of(conn))
    assert not rep.ok and rep.reason == reason
    assert conn.execute("SELECT status, reason FROM dss.assistant_calls").fetchall() == [("FAILED", reason)]


def test_network_error_does_not_raise(conn):
    def boom(request):
        raise httpx.ConnectError("down")
    rep = A.Assistant(conn, api_key=KEY, transport=httpx.MockTransport(boom)).ask("?", [], ctx_of(conn))
    assert rep.reason == "error_ConnectError"


def test_max_rounds_stops_endless_tool_calls(conn):
    srv = Server((200, chat_resp(None, [("xem_luat", {})])))
    bot = srv.bot(conn)
    rep = bot.ask("?", [], ctx_of(conn))
    assert rep.reason == "max_rounds" and len(srv.requests) == bot.cfg["max_rounds"]


def test_missing_cost_is_estimated_from_tokens(conn):
    bot = Server((200, chat_resp("x", cost=None, pt=1_000_000, ct=1_000_000))).bot(conn)
    rep = bot.ask("?", [], ctx_of(conn))
    assert rep.usd == pytest.approx(bot.cfg["price_in_per_mtok"] + bot.cfg["price_out_per_mtok"])
    assert conn.execute("SELECT cost_estimated FROM dss.assistant_calls").fetchone()[0] is True


def test_key_echo_is_rejected(conn):
    rep = Server((200, chat_resp(f"khoá là {KEY}"))).bot(conn).ask("?", [], ctx_of(conn))
    assert rep.reason == "key_echo" and not rep.text


def test_bad_tool_arguments_reported_to_model(conn):
    bad = chat_resp(None, [("xem_ma", {})])
    bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{khong phai json"
    srv = Server((200, bad), (200, chat_resp("Không rõ mã.")))
    rep = srv.bot(conn).ask("?", [], ctx_of(conn))
    tool_msg = next(m for m in srv.requests[1][1]["messages"] if m["role"] == "tool")
    assert rep.ok and "loi" in json.loads(tool_msg["content"])


@pytest.mark.parametrize("kind", list(A.QUICK))
def test_offline_answers_use_only_tool_numbers(conn, kind):
    ctx = ctx_of(conn)
    text = A.offline_answer(kind, ctx)
    src = json.dumps([A.run_tool(ctx, n, {"ky": "M"} if n == "xem_thi_truong" else {}) for n in A.HANDLERS if n != "xem_ma"],
                     ensure_ascii=False, default=str)
    assert text and A.unverified_numbers(text, src) == []


def page():
    return AppTest.from_file(str(UI / "pages" / "9_Tro_ly.py"), default_timeout=60)


def test_page_offline_mode_quick_question(conn):
    at = page().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("trả lời mẫu" in i.value for i in at.info)
    at.button(key="q_du_lieu").click().run()
    assert not at.exception, [e.value for e in at.exception]
    msgs = [m for m in at.chat_message]
    assert len(msgs) == 2 and "Dữ liệu giá mới nhất" in msgs[1].markdown[0].value


def test_page_live_mode_uses_model(conn, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    calls = []

    def fake_post(self, msgs):
        calls.append(msgs)
        if len(calls) == 1:
            return None, chat_resp(None, [("xem_trang_thai_du_lieu", {})])
        return None, chat_resp("Dữ liệu đã cập nhật.")
    monkeypatch.setattr(A.Assistant, "_post", fake_post)
    at = page().run()
    assert not at.exception and not at.info
    at.chat_input[0].set_value("Dữ liệu mới chưa?").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(calls) == 2 and "Dữ liệu đã cập nhật." in at.chat_message[1].markdown[0].value
    assert any("trạng thái dữ liệu" in c.value for c in at.caption)


def test_page_second_question_reusing_tool_numbers_is_not_flagged(conn, monkeypatch):
    """Trang 9 giữ kết quả công cụ các lượt trước trong phiên: câu 2 (không gọi công cụ) nhắc lại số vốn đã tra ở câu 1 thì không hiện
    cảnh báo 'số không có trong dữ liệu'; Xoá hội thoại thì xoá luôn nguồn đã nhớ."""
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    calls, seen = [], {}

    def fake_post(self, msgs):
        calls.append(msgs)
        if len(calls) == 1:
            return None, chat_resp(None, [("xem_thiet_lap", {})])
        if len(calls) == 2:
            seen["von"] = json.loads(next(m for m in msgs if m["role"] == "tool")["content"])["von_dong"]
            return None, chat_resp(f"Vốn của bạn là {seen['von']} đồng.")
        return None, chat_resp(f"Như đã nói, vốn là {seen['von']} đồng.")
    monkeypatch.setattr(A.Assistant, "_post", fake_post)
    at = page().run()
    at.chat_input[0].set_value("Vốn của tôi?").run()
    assert not at.exception and not at.warning and at.session_state["assistant_sources"]
    at.chat_input[0].set_value("Nhắc lại vốn?").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(calls) == 3 and seen["von"] in at.chat_message[3].markdown[0].value
    assert not at.warning, [w.value for w in at.warning]
    next(b for b in at.button if b.label == "Xoá hội thoại").click().run()
    assert at.session_state["assistant_sources"] == [] and at.session_state["assistant_chat"] == []


def seed_jev(conn):
    """Run ENFORCE nhánh B3 hai mốc (30/09: Jev được hỏi và được chấp nhận; 28/10: giữ danh mục không qua luật cứng nên không hỏi Jev)
    + bản ghi SHADOW cùng nội dung. Trả stamp."""
    from app.backtest import jev_backtest as JB
    stamp = A._jev_v4()[0]
    conn.execute(JB.DDL)
    cands = {n: {"passed": n != "MAX_RET", "vol_h": 0.06} for n in ("HOLD", "BALANCED", "MAX_RET")}
    asked = {"in_sample": False, "source": "JEV", "status": "PASS", "portfolio": "BALANCED", "rule_portfolio": "HOLD", "cands": cands,
             "U": {"HOLD": -0.0077, "BALANCED": -0.0071, "MAX_RET": 0.001}, "label_portfolio": "BALANCED",
             "answers": {"Q_TRADE": {"noul": 0.11, "type": "noul"}}, "target": "BALANCED", "argmax_eu": "HOLD", "label_trade": 1}
    skipped = {**asked, "source": "RULES", "status": "INCONCLUSIVE", "rule_portfolio": "BALANCED", "U": {}, "answers": None,
               "target": None, "label_trade": None, "cands": {**cands, "HOLD": {"passed": False, "vol_h": 0.06}}}
    for day, rec, why in (("2026-09-30", asked, ["Q_TRADE p=0.110, p_cal=0.660 ≥ θ_hi=0.6: chuyển sang BALANCED"]),
                          ("2026-10-28", skipped, ["v4: HOLD hoặc T không khả thi, không hỏi Jev"])):
        conn.execute("INSERT INTO dss.decisions (run_id, date, judge_status, action, portfolio, source, reasons) VALUES (?, ?, ?, ?, ?, ?, ?)",
                     [f"jevE_{stamp}_J", day, rec["status"], "REBALANCE", rec["portfolio"], rec["source"], json.dumps(why)])
        for rid, s in ((f"jevE_{stamp}_J", "J"), (f"jevS_{stamp}_R_shadow", "R_shadow")):
            conn.execute("INSERT INTO dss.jev_eval VALUES (?, ?, ?, ?)", [rid, s, day, json.dumps({**rec, "strategy": s, "date": day})])
    return stamp


def add_run(conn, run_id, strategy, sharpe, created_at, qv):
    conn.execute("INSERT INTO dss.runs (run_id, created_at, mode, config) VALUES (?, ?, 'backtest', ?)",
                 [run_id, created_at, json.dumps({"jev": {"questions_version": qv}})])
    conn.execute("INSERT INTO dss.backtest_metrics VALUES (?, ?, ?)",
                 [run_id, strategy, json.dumps({"performance": {"sharpe": sharpe, "ann_return": 0.1, "ann_vol": 0.2, "mdd": 0.3},
                                                "operations": {"rate_JEV": 0.7, "hard_violations": 0}})])


def test_system_prompt_keeps_jev_as_decision_maker():
    assert "Jev là bước ra quyết định chính" in A.SYSTEM and "không tự đưa ra quyết định" in A.SYSTEM


def test_backtest_tool_uses_final_system_jev_run(conn):
    """Công cụ báo Sharpe của run Jev v4 của hệ thống cuối (0,656), không lấy run mới hơn theo bộ câu hỏi của ứng dụng
    (`latest_runs`, 0,036)."""
    from app.config import load_settings
    stamp = A._jev_v4()[0]
    add_run(conn, f"jevE_{stamp}_J", "J", 0.656182, "2026-12-01 00:00:00", "v4")
    add_run(conn, "jevE_cu_J", "J", 0.036, "2026-12-02 00:00:00", load_settings()["jev"]["questions_version"])
    rows = {r["chien_luoc"]: r for r in A.t_backtest(ctx_of(conn))["ket_qua"]}
    assert rows[D.strategy_label("J")]["sharpe"] == "0,66" and rows[D.strategy_label("J")]["ty_le_quyet_dinh_theo_jev"] == "70%"


def test_backtest_tool_without_final_run_keeps_latest_runs(conn):
    from app.config import load_settings
    add_run(conn, "jevE_cu_J", "J", 0.036, "2026-12-02 00:00:00", load_settings()["jev"]["questions_version"])
    rows = {r["chien_luoc"]: r for r in A.t_backtest(ctx_of(conn))["ket_qua"]}
    assert rows[D.strategy_label("J")]["sharpe"] == "0,04"


def test_jev_tools_without_runs_say_no_data(conn):
    ctx = ctx_of(conn)
    assert A.t_jev_review(ctx)["nhanh"] == [] and "Chưa có" in A.t_jev_review(ctx)["ghi_chu"]
    assert "Chưa có" in A.t_jev_decision(ctx)["ghi_chu"]
    assert "Chưa có" in A.offline_answer("jev", ctx)


def test_jev_decision_explains_accepted_and_skipped_anchor(conn):
    seed_jev(conn)
    before, ctx = counts(conn), ctx_of(conn)
    a = A.run_tool(ctx, "giai_thich_quyet_dinh", {"ngay": "15/10/2026"})
    assert a["ngay_moc"] == "30/09/2026" and a["nguon_quyet_dinh"] == "Jev" and a["trang_thai_cong"] == "Jev được chấp nhận"
    assert (a["xac_suat_jev_tra_loi"], a["xac_suat_sau_hieu_chinh"], a["nguong_chuyen"]) == ("0,11", "0,66", "0,6")
    assert a["he_luat_se_chon"] == "giữ danh mục hiện tại" and a["phuong_an"] == "cân bằng"
    assert a["sau_ky_giu"]["loi_ich_thuc_te_phuong_an_da_chon"] == "-0,71%" and a["sau_ky_giu"]["loi_ich_thuc_te_neu_giu"] == "-0,77%"
    assert A.run_tool(ctx, "giai_thich_quyet_dinh", {"ngay": "2026-09-30"})["ngay_moc"] == "30/09/2026"
    b = A.run_tool(ctx, "giai_thich_quyet_dinh", {})
    assert b["ngay_moc"] == "28/10/2026" and b["jev_duoc_hoi"] is False and b["nguon_quyet_dinh"] == "hệ luật an toàn"
    assert b["phuong_an_khong_qua_luat_cung"] == ["giữ danh mục hiện tại", "lợi suất cao"] and "chưa kết thúc" in b["sau_ky_giu"]
    assert "Mốc tái cân bằng đầu tiên là 30/09/2026" in A.run_tool(ctx, "giai_thich_quyet_dinh", {"ngay": "01/01/2018"})["ghi_chu"]
    assert counts(conn) == before


@pytest.mark.parametrize("args", [{"ngay": "30-09-2026"}, {"ngay": "31/02/2026"}, {"ngay": "'; DROP TABLE dss.decisions; --"},
                                  {"nhanh": "B9"}])
def test_jev_decision_rejects_bad_input(conn, args):
    seed_jev(conn)
    out = A.run_tool(ctx_of(conn), "giai_thich_quyet_dinh", args)
    assert "loi" in out and conn.execute("SELECT count(*) FROM dss.decisions").fetchone()[0] >= 2


def test_jev_review_counts_decisions_and_numbers_are_verifiable(conn):
    seed_jev(conn)
    ctx = ctx_of(conn)
    r = A.run_tool(ctx, "xem_danh_gia_jev", {})
    b = r["nhanh"][0]
    assert [x["nhanh"] for x in r["nhanh"]] == ["LSTM"] and b["so_moc"] == 2
    assert {(x["nguon"], x["so_moc"]) for x in b["quyet_dinh"]} == {("Jev", 1), ("hệ luật an toàn", 1)}
    assert b["so_lan_jev_tra_loi"] == 1 and b["xac_suat_jev_trung_vi"] == "0,11" and b["tu_2022"]["so_moc"] == 2
    assert "Cả 2 mốc đều tái cân bằng sang phương án cân bằng" in b["ket_luan"] and "Jev chỉ chọn" in b["ket_luan"]
    text = A.offline_answer("jev", ctx)
    assert text.startswith(r["vai_tro"]) and A.unverified_numbers(text, json.dumps(r, ensure_ascii=False)) == []


def test_tests_tool_reads_final_tables_and_drops_old_reference_rows(tmp_path, monkeypatch, conn):
    (tmp_path / "ladder.csv").write_text(
        "bac,strategy,them_gi,so_voi,sharpe,delta_sharpe,p_boot_toan_ky,p_boot_ngoai_mau,run_id\n"
        "M1,B3,Black–Litterman,B2,0.656182,0.446826,0.0418,,r\n"
        "tham chiếu,MV_ALWAYS,cũ (MockJev),,0.066,,,,exp\n", encoding="utf-8")
    (tmp_path / "final_results.csv").write_text(
        "strategy,sharpe,sharpe_ci_lo,sharpe_ci_hi,dsr\nB2,0.209,-0.558,1.030,0.328\nB3,0.656182,-0.0427,1.3513,0.8064\n", encoding="utf-8")
    monkeypatch.setattr(A, "TABLES", tmp_path)
    out = A.t_tests(ctx_of(conn))
    assert [x["chien_luoc"] for x in out["cac_tang"]] == [D.strategy_label("B3")]
    assert (out["cac_tang"][0]["chenh_lech_sharpe"], out["cac_tang"][0]["p_toan_ky"], out["cac_tang"][0]["p_tu_2022"]) == ("+0,447", "0,042", "–")
    assert out["do_tin_cay"][1] == {"chien_luoc": D.strategy_label("B3"), "sharpe": "0,656", "khoang_tin_cay_95": "[-0,043; 1,351]",
                                    "deflated_sharpe": "0,806"}
    monkeypatch.setattr(A, "TABLES", tmp_path / "khong_co")
    assert "Chưa có" in A.t_tests(ctx_of(conn))["ghi_chu"]
