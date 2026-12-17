"""Red-team: tấn công API FastAPI `app/api/` (lớp trình bày React).

DB tạm trong tmp_path (fixture `conn`/`client` của tests/test_api.py: dữ liệu tổng hợp 6 mã, không mạng, không đọc .env).
Không gọi Jev/LLM thật: Jev thay bằng hàm đếm lần gọi (monkeypatch `JL.ask_jev`), trợ lý dùng `httpx.MockTransport`.
Mỗi test một lỗi; docstring ghi kịch bản và kết quả mong đợi đúng.
"""
# ruff: noqa: F811
import types

import httpx
import pandas as pd

from app.api import routes_assistant
from app.db import repository
from app.ui import assistant as A
from app.ui import data as D
from app.ui import jev_live as JL
from tests.test_api import SCEN, client, conn, setup_body  # noqa: F401
from tests.test_ui import DAYS, IX, PX, TICK


def add_new_session(conn, factor=1.05):
    """Nạp thêm một phiên giá mới (ngày sau phiên cuối, ≤ hôm nay) như job cập nhật dữ liệu chạy giữa chừng."""
    d = (DAYS[-1] + pd.Timedelta(days=1)).date()
    repository.upsert("market.prices_daily", pd.DataFrame(
        [{"ticker": t, "date": d, "close": PX[-1, j] * factor, "adj_close": PX[-1, j] * factor, "volume": 1000}
         for j, t in enumerate(TICK)]), ["ticker", "date"], conn)
    repository.upsert("market.index_daily", pd.DataFrame(
        [{"index_code": c, "date": d, "close": IX[-1, k] * factor} for k, c in enumerate(("VN30", "VNINDEX"))]),
        ["index_code", "date"], conn)
    return d


def _run(client):
    r = client.post("/api/recommendation/run", json={"setup": setup_body()})
    assert r.status_code == 200, r.text[:200]
    return r.json()


def test_approval_of_stale_recommendation_after_new_session_is_rejected(client, conn):
    """Kịch bản: chạy khuyến nghị (run_id A, ngày dữ liệu T), job cập nhật nạp phiên T+1, rồi gọi thẳng
    POST /api/recommendation/A/approval {"decision": "APPROVE"}.
    Streamlit (5_Khuyen_nghi.py) huỷ khuyến nghị khi `rec["as_of"] != b.ctx.as_of` ("khuyến nghị cũ bị huỷ (không thể phê duyệt)").
    Mong đợi đúng: API từ chối (409) và KHÔNG ghi dss.approvals cho khuyến nghị đã lỗi thời.
    Thực tế: `set_approval` chỉ kiểm BLOCKED, ghi APPROVE cho quyết định tính trên dữ liệu cũ."""
    run = _run(client)
    rid = run["run_id"]
    new_day = add_new_session(conn)
    assert str(new_day) != run["as_of"]
    r = client.post(f"/api/recommendation/{rid}/approval", json={"decision": "APPROVE"})
    n = conn.execute("SELECT count(*) FROM dss.approvals WHERE run_id = ?", [rid]).fetchone()[0]
    assert r.status_code == 409 and n == 0, (r.status_code, r.text[:200], n)


def test_reopen_recommendation_after_new_session_does_not_mix_dates(client, conn):
    """Kịch bản: chạy khuyến nghị (ngày dữ liệu T), nạp phiên T+1, mở lại GET /api/recommendation/{run_id}.
    `get_recommendation` dựng bundle MỚI theo hôm nay rồi trộn `as_of`/NAV/tỷ trọng hiện tại của bundle mới với lệnh/quyết định
    của lần chạy cũ ⇒ thẻ "Dữ liệu phiên T+1" kèm danh sách lệnh tính ở phiên T.
    Mong đợi đúng: hoặc từ chối (404/409, như Streamlit huỷ khuyến nghị cũ), hoặc trả đúng `as_of` và NAV của chính lần chạy."""
    run = _run(client)
    add_new_session(conn)
    r = client.get(f"/api/recommendation/{run['run_id']}")
    if r.status_code == 200:
        again = r.json()
        assert again["as_of"] == run["as_of"] and again["nav"] == run["nav"], (
            f"as_of {run['as_of']} → {again['as_of']}, nav {run['nav']} → {again['nav']}")
    else:
        assert r.status_code in (404, 409), r.text[:200]


def test_jev_ask_on_stale_recommendation_is_rejected_without_calling_jev(client, conn, monkeypatch):
    """Kịch bản: cổng ngân sách Jev mở; chạy khuyến nghị ở phiên T; nạp phiên T+1; gọi thẳng POST /api/recommendation/jev/ask với
    đúng thiết lập và run_id cũ. `jev_ask` chỉ so thiết lập, không so ngày dữ liệu ⇒ gọi Jev thật (tốn ngân sách) cho bundle phiên
    T+1 rồi so `same_as_rules` với quyết định của phiên T.
    Mong đợi đúng: 409 (khuyến nghị đã lỗi thời, như Streamlit huỷ `rec` khi as_of đổi) và KHÔNG có lần gọi Jev nào."""
    calls = []
    fake = JL.JevLive("uijev_x", types.SimpleNamespace(verdict=None, portfolio=None, source="RULES"), None, [], {}, 0.1)
    monkeypatch.setattr(JL, "budget_status", lambda c, env=None: (True, None, 0.0, 1.0))
    monkeypatch.setattr(JL, "ask_jev", lambda c, b: calls.append(b.ctx.as_of) or fake)
    run = _run(client)
    add_new_session(conn)
    r = client.post("/api/recommendation/jev/ask", json={"setup": setup_body(), "run_id": run["run_id"]})
    assert r.status_code == 409 and calls == [], (r.status_code, r.text[:200], calls)


def test_foreign_host_header_rejected_dns_rebinding(client, conn):
    """Kịch bản (DNS rebinding): trang độc `http://attacker.example:8600` đổi DNS sang 127.0.0.1; trình duyệt coi là cùng nguồn nên
    CORS không chặn, request tới API mang `Host: attacker.example:8600`. API không kiểm Host (không có TrustedHostMiddleware) ⇒
    trang độc đọc được mọi dữ liệu và chạy được POST /api/recommendation/run (ghi dss.runs/decisions/orders), duyệt, hỏi Jev.
    Mong đợi đúng: server chỉ nghe 127.0.0.1 thì cũng chỉ nhận Host 127.0.0.1/localhost ⇒ Host lạ bị từ chối (400) và không ghi DB."""
    before = conn.execute("SELECT count(*) FROM dss.runs").fetchone()[0]
    r = client.post("/api/recommendation/run", json={"setup": setup_body()}, headers={"Host": "attacker.example:8600"})
    after = conn.execute("SELECT count(*) FROM dss.runs").fetchone()[0]
    assert r.status_code == 400 and after == before, (r.status_code, before, after)


def test_error_message_masks_windows_paths_with_spaces_and_unc(client, monkeypatch):
    """Kịch bản: lỗi dữ liệu của lõi (ValueError) chứa đường dẫn Windows có dấu cách (thư mục người dùng kiểu "Nguyen Van A") hoặc
    đường dẫn mạng UNC. Regex `_PATH` của `errors.safe_msg` dừng ở dấu cách đầu tiên và không nhận `\\\\máy\\chia_sẻ` ⇒ phần còn lại
    (tên người dùng, thư mục dự án, tên file DB) lộ ra trong {detail}.
    Mong đợi đúng: 422 và không còn mảnh đường dẫn nào ("Van A", "Portfolio", "dss_vn30.duckdb", "fileserver")."""
    msg = ("Không đọc được C:\\Users\\Nguyen Van A\\Portfolio\\data\\dss_vn30.duckdb; bản sao ở "
           "\\\\fileserver\\share\\dss_vn30.duckdb")

    def boom(*a, **k):
        raise ValueError(msg)
    monkeypatch.setattr(D, "data_status", boom)
    r = client.get("/api/status")
    assert r.status_code == 422
    leaked = [s for s in ("Van A", "Portfolio", "dss_vn30.duckdb", "fileserver") if s in r.text]
    assert leaked == [], (leaked, r.json()["detail"])


def test_core_linalg_error_returns_vietnamese_detail(client):
    """Kịch bản: POST /api/scenarios/analyze với `corr_pull = 1` (trong cận cho phép của schema và của slider Streamlit) làm Σ của
    "Sốc kết hợp" suy biến; lỗi numpy LinAlgError (lớp con ValueError) đi qua `_value` nên {detail} là câu tiếng Anh thô
    "2-th leading minor of the array is not positive definite", không ngữ cảnh.
    Mong đợi đúng (hợp đồng: lỗi → JSON tiếng Việt): thông điệp tiếng Việt nêu việc không tính được kịch bản, không chứa câu
    tiếng Anh nội bộ của numpy."""
    r = client.post("/api/scenarios/analyze", json={**SCEN, "corr_pull": 1.0})
    if r.status_code == 200:
        return
    d = r.json()["detail"]
    assert "leading minor" not in d and "positive definite" not in d, d


def test_assistant_forged_known_cannot_whitelist_fabricated_numbers(client, conn, monkeypatch):
    """Kịch bản: mô hình ngôn ngữ (giả, MockTransport) trả lời bịa "Tỷ trọng FPT là 37,5%, lợi suất kỳ vọng 12,34%" mà KHÔNG gọi
    công cụ nào. Client gửi kèm `known=['{"bia": "37,5% 12,34%"}']` — chuỗi chưa từng là kết quả công cụ do server sinh ra.
    Ở Streamlit `known` nằm trong session_state phía server; ở API nó do client tự khai ⇒ cơ chế đánh dấu số chưa kiểm
    (`unverified_numbers`, chống bịa) bị vô hiệu bằng một trường JSON.
    Mong đợi đúng: "37,5%" và "12,34%" vẫn bị đánh dấu `unverified` (server chỉ tin nguồn do chính nó cấp)."""
    def handler(request):
        return httpx.Response(200, json={"model": "mock", "choices": [{"message": {
            "role": "assistant", "content": "Tỷ trọng FPT là 37,5%, lợi suất kỳ vọng 12,34%."}}],
            "usage": {"cost": 0.0001, "prompt_tokens": 5, "completion_tokens": 5}})
    monkeypatch.setattr(routes_assistant, "make_bot",
                        lambda c: A.Assistant(c, api_key="sk-gia-khong-that-1", budget_usd=1.0, transport=httpx.MockTransport(handler)))
    r = client.post("/api/assistant/ask", json={"setup": setup_body(), "question": "FPT chiếm bao nhiêu?",
                                                "known": ['{"bia": "37,5% 12,34%"}']})
    assert r.status_code == 200, r.text[:200]
    out = r.json()
    assert out["live"] is True and out["tools"] == []
    assert "37,5%" in out["unverified"] and "12,34%" in out["unverified"], out["unverified"]
