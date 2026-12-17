"""Trang 9: Trợ lý hỏi đáp. Mô hình ngôn ngữ qua OpenRouter chỉ được gọi công cụ ĐỌC trạng thái hệ thống (khuyến nghị, rủi ro,
thị trường, mã, backtest, luật); không đổi tỷ trọng, không đặt lệnh, không phê duyệt. Không có khoá / hết ngân sách / lỗi mạng → câu trả
lời mẫu sinh từ chính các công cụ đó cho các câu hỏi nhanh. Câu hỏi tự do đi qua Jev định tuyến trước: Jev xếp được vào một
câu hỏi nhanh với p ≥ θ → câu trả lời mẫu của câu hỏi nhanh đó.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st

from app.config import load_env
from app.ui import assistant as A
from app.ui import common
from app.ui import data as D
from app.ui import jev_router as JR

TOOL_VI = {"xem_trang_thai_du_lieu": "trạng thái dữ liệu", "xem_thiet_lap": "thiết lập", "xem_khuyen_nghi": "khuyến nghị",
           "xem_phuong_an": "phương án danh mục", "xem_thi_truong": "tổng quan thị trường", "xem_ma": "thông tin mã",
           "xem_ket_qua_backtest": "kết quả backtest", "xem_luat": "luật an toàn", "giai_thich_thuat_ngu": "thuật ngữ",
           "xem_danh_gia_jev": "đánh giá Jev", "giai_thich_quyet_dinh": "quyết định của Jev", "xem_kiem_dinh": "kiểm định"}
REASON_VI = {"no_key": "chưa cấu hình khoá OpenRouter", "budget": "đã dùng hết ngân sách trợ lý", "timeout": "mô hình phản hồi quá lâu",
             "max_rounds": "câu hỏi cần quá nhiều bước tra cứu", "empty": "mô hình không trả lời", "bad_schema": "phản hồi không đọc được",
             "bad_json": "phản hồi không đọc được"}

load_env()
conn = common.get_conn()
expert = common.mode_switch()
common.require_data(conn)
setup, saved = common.current_setup(conn)
k = common.key(conn)
today = D.today(conn)
bot = A.Assistant(conn)


def make_ctx():
    """Ngữ cảnh công cụ dùng bundle đã cache của trang."""
    return A.ToolContext(conn, setup, today, bundle_fn=lambda: common.bundle(k, setup, today, conn))


st.title("Trợ lý")
common.lead("Hỏi về khuyến nghị, rủi ro, thị trường hay một mã cổ phiếu. Trợ lý chỉ đọc dữ liệu của hệ thống, "
            "không thay đổi danh mục và không đặt lệnh.")
common.show_setup_note(saved)
spent = bot.spent()
live = bot.available and spent < bot.budget
if live:
    msg = "Trợ lý dùng mô hình ngôn ngữ và tra cứu dữ liệu hệ thống trước khi trả lời; số liệu lấy từ hệ thống, không do mô hình tự đặt."
    if expert:
        msg += f" Mô hình {bot.cfg['model']}; đã dùng {D.fmt_num(spent, 4)} / {D.fmt_num(bot.budget, 2)} USD."
    st.caption(msg)
else:
    why = REASON_VI["no_key"] if not bot.available else REASON_VI["budget"]
    st.info(f"Đang ở chế độ trả lời mẫu ({why}): chọn một câu hỏi nhanh bên dưới, câu trả lời sinh trực tiếp từ dữ liệu hệ thống.")

chat = st.session_state.setdefault("assistant_chat", [])
known = st.session_state.setdefault("assistant_sources", [])
MAX_SOURCES = 30


def show(m):
    """Hiện một tin nhắn kèm nguồn tra cứu và cảnh báo số chưa kiểm được."""
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("tools"):
            names = list(dict.fromkeys(TOOL_VI.get(n, n) for n, _ in m["tools"]))
            st.caption("Đã tra cứu: " + ", ".join(names) + ("" if not expert else f" · {m.get('rounds', 0)} lượt gọi mô hình, "
                                                           f"{D.fmt_num(m.get('usd', 0.0), 5)} USD"))
        elif m.get("jev_kind"):
            st.caption(f"Jev xếp câu hỏi vào loại “{m['jev_kind']}” (xác suất {D.fmt_num(m['jev_p'], 2)}); câu trả lời mẫu sinh "
                       "từ dữ liệu hệ thống.")
        elif m.get("offline"):
            st.caption("Câu trả lời mẫu sinh từ dữ liệu hệ thống (không dùng mô hình ngôn ngữ).")
        if m.get("unverified"):
            st.warning("Lưu ý: các số " + ", ".join(m["unverified"]) + " không có trong dữ liệu hệ thống đã tra cứu; hãy kiểm tra lại "
                       "ở các trang tương ứng.")


for m in chat:
    show(m)

quick = None
with common.button_row():
    for kind, text in A.QUICK.items():
        if st.button(text, key=f"q_{kind}"):
            quick = kind
question = st.chat_input("Nhập câu hỏi, ví dụ: Vì sao hệ thống khuyên giữ nguyên danh mục?", disabled=not live)
if quick:
    question = A.QUICK[quick]

if question:
    user = {"role": "user", "content": question}
    chat.append(user)
    show(user)
    history = [(m["role"], m["content"]) for m in chat[:-1]]
    with st.spinner("Đang tra cứu dữ liệu và soạn câu trả lời"):
        kind, p = (None, None) if quick else JR.try_route(question, conn)
        rep = (A.Reply(False, reason="jev_route") if kind else bot.ask(question, history, make_ctx(), known) if live
               else A.Reply(False, reason="no_key" if not bot.available else "budget"))
        if rep.sources:
            st.session_state["assistant_sources"] = (known + rep.sources)[-MAX_SOURCES:]
        if rep.ok:
            ans = {"role": "assistant", "content": rep.text, "tools": rep.tools, "unverified": rep.unverified, "usd": rep.usd,
                   "rounds": rep.rounds}
        elif kind:
            with common.guard("Không tạo được câu trả lời mẫu"):
                text = A.offline_answer(kind, make_ctx())
            ans = {"role": "assistant", "content": text, "offline": True, "jev_kind": A.QUICK[kind], "jev_p": p}
        elif quick:
            with common.guard("Không tạo được câu trả lời mẫu"):
                text = A.offline_answer(quick, make_ctx())
            note = "" if not live else f" (trợ lý không phản hồi: {REASON_VI.get(rep.reason, rep.reason)})"
            ans = {"role": "assistant", "content": text + note, "offline": True}
        else:
            ans = {"role": "assistant", "content": f"Chưa trả lời được câu này: {REASON_VI.get(rep.reason, rep.reason)}. "
                                                    "Hãy thử lại hoặc chọn một câu hỏi nhanh (có câu trả lời mẫu)."}
    chat.append(ans)
    show(ans)

if chat and st.button("Xoá hội thoại", icon=":material/delete:"):
    st.session_state["assistant_chat"] = []
    st.session_state["assistant_sources"] = []
    st.rerun()
st.caption("Trợ lý không đưa ra lời khuyên đầu tư ngoài khuyến nghị của hệ thống; mọi phương án đều đã qua 9 luật cứng. "
           + ("Câu hỏi, câu trả lời và chi phí được ghi vào dss.assistant_calls (giả định A83)." if expert else ""))
