"""Trang 9 (Trợ lý): đúng như `app/ui/pages/9_Tro_ly.py`. Câu hỏi tự do đi qua Jev định tuyến trước: Jev xếp được vào một câu
hỏi nhanh với p ≥ θ → câu trả lời mẫu. Còn lại: có khoá và còn ngân sách → `Assistant` (công cụ chỉ đọc); ngược lại → câu trả lời
mẫu `offline_answer` cho câu hỏi nhanh. Không đổi tỷ trọng, không đặt lệnh, không phê duyệt. Khoá API không bao giờ có trong phản hồi.
"""
import threading
import time
import uuid
from collections import OrderedDict

from fastapi import APIRouter

from app.api import deps
from app.api.errors import ApiError
from app.api.jsonutil import clean
from app.api.schemas import AssistantIn
from app.config import load_env
from app.ui import assistant as A
from app.ui import data as D
from app.ui import jev_router as JR

router = APIRouter(prefix="/assistant")
TOOL_VI = {"xem_trang_thai_du_lieu": "trạng thái dữ liệu", "xem_thiet_lap": "thiết lập", "xem_khuyen_nghi": "khuyến nghị",
           "xem_phuong_an": "phương án danh mục", "xem_thi_truong": "tổng quan thị trường", "xem_ma": "thông tin mã",
           "xem_ket_qua_backtest": "kết quả backtest", "xem_luat": "luật an toàn", "giai_thich_thuat_ngu": "thuật ngữ",
           "xem_danh_gia_jev": "đánh giá Jev", "giai_thich_quyet_dinh": "quyết định của Jev", "xem_kiem_dinh": "kiểm định"}
REASON_VI = {"no_key": "chưa cấu hình khoá OpenRouter", "budget": "đã dùng hết ngân sách trợ lý", "timeout": "mô hình phản hồi quá lâu",
             "max_rounds": "câu hỏi cần quá nhiều bước tra cứu", "empty": "mô hình không trả lời", "bad_schema": "phản hồi không đọc được",
             "bad_json": "phản hồi không đọc được"}
MAX_SOURCES = 30
MAX_CONVERSATIONS, CONVERSATION_TTL = 32, 3600.0
_CONV: "OrderedDict[str, tuple[float, list[str]]]" = OrderedDict()
_LOCK = threading.Lock()


def _recall(cid):
    """Nguồn đã kiểm của hội thoại `cid`; id lạ hoặc quá hạn thì cấp hội thoại mới. Trả (id, nguồn)."""
    now = time.monotonic()
    with _LOCK:
        for k in [k for k, (t, _) in _CONV.items() if now - t > CONVERSATION_TTL]:
            del _CONV[k]
        if cid in _CONV:
            return cid, list(_CONV[cid][1])
    return uuid.uuid4().hex, []


def _remember(cid, sources):
    with _LOCK:
        _CONV[cid] = (time.monotonic(), sources)
        _CONV.move_to_end(cid)
        while len(_CONV) > MAX_CONVERSATIONS:
            _CONV.popitem(last=False)


def make_bot(conn):
    """Trợ lý theo cấu hình môi trường (test thay hàm này bằng khách giả; không bao giờ gọi mạng trong test)."""
    load_env()
    return A.Assistant(conn)


def route_question(conn, question):
    """(loại câu hỏi nhanh, p) do Jev chọn, hoặc (None, None) (test thay hàm này; không bao giờ gọi mạng trong test)."""
    load_env()
    return JR.try_route(question, conn)


def _live(bot):
    return bot.available and bot.spent() < bot.budget


@router.get("/status")
def status(conn: deps.Db):
    """Trợ lý đang ở chế độ mô hình ngôn ngữ hay trả lời mẫu (chỉ trả cờ/ngân sách, không trả khoá), cùng các câu hỏi nhanh."""
    bot = make_bot(conn)
    spent = bot.spent()
    live = _live(bot)
    why = None if live else REASON_VI["no_key"] if not bot.available else REASON_VI["budget"]
    return clean({"live": live, "reason": why, "spent_usd": spent, "budget_usd": bot.budget, "model": bot.cfg["model"] if live else None,
                  "spent_fmt": D.fmt_num(spent, 4), "budget_fmt": D.fmt_num(bot.budget, 2), "quick": A.QUICK, "tool_vi": TOOL_VI})


@router.post("/ask")
def ask(body: AssistantIn, *, conn: deps.Db):
    """Một lượt hỏi đáp. `quick` chọn câu hỏi nhanh (có câu trả lời mẫu khi không gọi được mô hình); `question` tự do cần mô hình ngôn ngữ."""
    deps.require_data(conn)
    setup = deps.resolve_setup(conn, body.setup)
    today = deps.today(conn)
    question = A.QUICK[body.quick] if body.quick else (body.question or "").strip()
    if not question:
        raise ApiError(422, "Nhập câu hỏi hoặc chọn một câu hỏi nhanh.")
    bot = make_bot(conn)
    live = _live(bot)
    kind, p = (None, None) if body.quick else route_question(conn, question)
    if not live and not body.quick and not kind:
        raise ApiError(409, "Trợ lý đang ở chế độ trả lời mẫu (" + (REASON_VI["no_key"] if not bot.available else REASON_VI["budget"])
                       + "): chọn một câu hỏi nhanh.")

    def make_ctx():
        return A.ToolContext(conn, setup, today, bundle_fn=lambda: deps.get_bundle(conn, setup, today))
    history = [(m.role, m.content) for m in body.history]
    cid, known = _recall(body.conversation_id)
    rep = (A.Reply(False, reason="jev_route") if kind else bot.ask(question, history, make_ctx(), known) if live
           else A.Reply(False, reason="no_key" if not bot.available else "budget"))
    sources = (known + rep.sources)[-MAX_SOURCES:] if rep.sources else known
    _remember(cid, sources)
    if rep.ok:
        ans = {"role": "assistant", "content": rep.text, "tools": [TOOL_VI.get(n, n) for n in dict.fromkeys(n for n, _ in rep.tools)],
               "unverified": rep.unverified, "usd": rep.usd, "rounds": rep.rounds, "offline": False}
    elif kind:
        ans = {"role": "assistant", "content": A.offline_answer(kind, make_ctx()), "offline": True, "tools": [], "unverified": [],
               "jev_kind": A.QUICK[kind], "jev_p": p}
    elif body.quick:
        text = A.offline_answer(body.quick, make_ctx())
        note = "" if not live else f" (trợ lý không phản hồi: {REASON_VI.get(rep.reason, rep.reason)})"
        ans = {"role": "assistant", "content": text + note, "offline": True, "tools": [], "unverified": []}
    else:
        ans = {"role": "assistant", "offline": False, "tools": [], "unverified": [],
               "content": f"Chưa trả lời được câu này: {REASON_VI.get(rep.reason, rep.reason)}. "
                          "Hãy thử lại hoặc chọn một câu hỏi nhanh (có câu trả lời mẫu)."}
    return clean({**ans, "live": live, "sources": sources, "conversation_id": cid})
