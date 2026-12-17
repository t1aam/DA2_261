"""Phần dùng chung của các trang Streamlit: đường dẫn import, CSS, kết nối DB, thiết lập hiện hành, lớp cache mỏng.

Mỗi trang chạy được độc lập (`streamlit run app/ui/pages/<trang>.py`) và qua `Home.py` (st.navigation).
"""
import re
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import duckdb
import streamlit as st

from app.db import engine
from app.ui import basic
from app.ui import data as D

CSS = """
<style>
:root { --focus: #0072B2; --line: rgba(128, 128, 128, 0.35); --card: rgba(11, 83, 148, 0.035); }
.block-container { max-width: 1280px; padding-top: 2.2rem; overflow-wrap: anywhere; }
h1 { font-size: 2.1rem !important; letter-spacing: -0.01em; }
h2, h3 { margin-top: 0.6rem !important; }
[data-testid="stMetricValue"], [data-testid="stTable"] td, [data-testid="stTable"] th { font-variant-numeric: tabular-nums; }
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--line); border-radius: 0.75rem; padding: 0.8rem 1rem; }
[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 600; }
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stElementContainer"]:has(> [data-testid="stMetric"]),
[data-testid="stHorizontalBlock"] [data-testid="stMetric"] { height: 100%; }
[data-testid="stMetricLabel"] p { font-size: 0.86rem; opacity: 0.8; }
.dss-lead { font-size: 1.05rem; opacity: 0.75; margin: -0.6rem 0 1rem 0; }
.dss-card { border-radius: 0.8rem; padding: 1rem 1.2rem; margin: 0.4rem 0 1rem 0; border: 1px solid var(--line); }
.dss-card .k { font-size: 0.85rem; opacity: 0.75; text-transform: uppercase; letter-spacing: 0.04em; }
.dss-card .v { font-size: 1.55rem; font-weight: 700; margin: 0.15rem 0; }
.dss-card .s { opacity: 0.85; }
.dss-ok { background: rgba(0, 158, 115, 0.08); border-left: 5px solid #009E73; }
.dss-info { background: rgba(11, 83, 148, 0.07); border-left: 5px solid #0B5394; }
.dss-warn { background: rgba(230, 159, 0, 0.10); border-left: 5px solid #E69F00; }
.dss-bad { background: rgba(213, 94, 0, 0.09); border-left: 5px solid #D55E00; }
button:focus-visible, [role="tab"]:focus-visible, a:focus-visible, input:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def inject_css():
    """Chèn CSS chung cho các trang."""
    st.markdown(CSS, unsafe_allow_html=True)


def lead(text):
    """Dòng mô tả ngắn ngay dưới tiêu đề trang."""
    import html
    st.markdown(f'<p class="dss-lead">{html.escape(text)}</p>', unsafe_allow_html=True)


def kpis(items):
    """Hàng thẻ số: mỗi phần tử (nhãn, giá trị[, delta[, help[, chart_data]]]); delta là chuỗi đã định dạng hoặc None."""
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        label, value, delta, hlp, chart = (*it, None, None, None)[:5]
        kw = {"chart_data": list(chart), "chart_type": "area"} if chart is not None and len(chart) > 1 else {}
        c.metric(label, value, delta, help=hlp, **kw)


def card(kind, key_text, value, sub=""):
    """Thẻ quyết định nổi bật; kind ∈ ok/info/warn/bad (màu luôn kèm chữ, không chỉ dựa vào màu)."""
    import html
    e = html.escape
    st.markdown(f'<div class="dss-card dss-{kind}"><div class="k">{e(key_text)}</div><div class="v">{e(value)}</div>'
                f'<div class="s">{e(sub)}</div></div>', unsafe_allow_html=True)


_ASSUME_PAREN = re.compile(r"\s*\((?:[Gg]iả định|theo giả định)\s+A[^)]*\)")
_ASSUME = re.compile(r"\s*(?:là\s+)?(?:[Gg]iả định|theo giả định)\s+A[\w-]+(?:\s*\([^)]*\))?(?:\s*(?:và|,)\s*A[\w-]+)*\.?")


def note(text, expert):
    """Chú thích nhỏ; chế độ Cơ bản bỏ phần tham chiếu giả định ('Giả định A70.') vốn chỉ có nghĩa với người đọc tài liệu."""
    st.caption(text if expert else _ASSUME.sub("", _ASSUME_PAREN.sub("", text)).strip())


def button_row():
    """Vùng xếp nút theo hàng ngang, sát nhau (thay cho st.columns cách xa trên màn rộng)."""
    return st.container(horizontal=True, gap="small")


def get_conn():
    """Kết nối DuckDB theo DUCKDB_PATH; DB bị tiến trình khác khoá (ví dụ backtest đang ghi) hoặc chưa có lược đồ thì báo rõ
    và dừng trang."""
    try:
        conn = engine.get_conn()
        conn.cursor().execute("SELECT 1 FROM market.prices_daily LIMIT 1")
        return conn
    except duckdb.CatalogException:
        st.info(f"Cơ sở dữ liệu {engine.db_path()} chưa có lược đồ. Kiểm tra DUCKDB_PATH hoặc chạy `make migrate` rồi tải dữ liệu.")
        st.stop()
    except duckdb.Error as e:
        st.error(f"Không mở được cơ sở dữ liệu {engine.db_path()}: {e}. Nếu backtest đang chạy, đợi xong rồi tải lại trang.")
        st.stop()


@contextmanager
def guard(what):
    """Bắt lỗi tính toán/dữ liệu ở một chỗ: hiện thông báo tiếng Việt thay cho traceback rồi dừng trang."""
    try:
        yield
    except Exception as e:                      # noqa: BLE001
        st.error(f"{what}: {D.fmt_msg(e)}. Kiểm tra dữ liệu ở trang Dữ liệu và mô hình hoặc đổi thiết lập.")
        st.stop()


def require_data(conn):
    """Trả ngày dữ liệu mới nhất; DB chưa có giá thì báo và dừng trang."""
    latest = D.latest_date(conn)
    if latest is None:
        st.info("Cơ sở dữ liệu chưa có giá. Chạy `python -m app.data.jobs full` để tải dữ liệu rồi tải lại trang.")
        st.stop()
    return latest


def key(conn):
    """Khoá cache: đổi khi DB khác, có giá mới, có nhận định mới hoặc có kết quả backtest mới."""
    row = conn.cursor().execute("SELECT (SELECT max(date) FROM market.prices_daily), (SELECT count(*) FROM model.views), "
                                "(SELECT count(*) FROM dss.backtest_metrics)").fetchone()
    return (str(engine.db_path()), *row)


@st.cache_data(ttl=600, show_spinner=False)
def overview(k, period, _conn):
    """Tổng quan thị trường theo kỳ (cache)."""
    return D.market_overview(_conn, period)


@st.cache_data(ttl=600, show_spinner=False)
def status(k, today, _conn):
    """Trạng thái dữ liệu tại `today` (cache)."""
    return D.data_status(_conn, today)


@st.cache_resource(ttl=600, show_spinner=False, max_entries=8)
def bundle(k, setup, today, _conn):
    """Gói kết quả DSS cho thiết lập hiện tại (cache theo tài nguyên)."""
    _, views = D.load_live_views(_conn)
    return D.build_bundle(_conn, setup, views, today)


def demo_holdings(text=None):
    """Danh mục mẫu cho demo/ảnh chụp từ biến môi trường `DSS_DEMO_HOLDINGS` ("FPT:1000,VCB:800"); không đặt hoặc sai định dạng → ()."""
    import os
    text = os.environ.get("DSS_DEMO_HOLDINGS", "") if text is None else text
    out = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        t, _, n = part.partition(":")
        try:
            if t.strip() and float(n) > 0:
                out.append((t.strip().upper(), float(n)))
        except ValueError:
            return ()
    return tuple(sorted(out))


def current_setup(conn):
    """(Setup đã lưu ở trang Thiết lập hoặc mặc định, đã lưu hay chưa). Nếu đặt `DSS_DEMO_HOLDINGS` (chỉ dùng cho demo/ảnh chụp) và
    chưa lưu thiết lập, thiết lập mặc định kèm danh mục mẫu đó được coi là đã lưu."""
    s = st.session_state.get("setup")
    if s is not None:
        return s, True
    demo = demo_holdings()
    if demo:
        import dataclasses
        s = dataclasses.replace(D.default_setup(), holdings=demo)
        st.session_state["setup"] = s
        return s, True
    return D.default_setup(), False


def show_setup_note(saved):
    """Ghi chú khi đang dùng thiết lập mặc định."""
    if not saved:
        st.caption("Đang dùng thiết lập mặc định (vốn, hồ sơ Cân bằng, chưa có cổ phiếu đang giữ). Đổi ở trang Thiết lập.")


MODES = ("Cơ bản", "Chuyên gia")
DEMO_NOTE = ("Chế độ demo: chưa cập nhật được dữ liệu mới nên ngày quyết định được giả lập là ngày sau phiên cuối có dữ liệu. "
             "Chỉ để kiểm thử, không dùng cho giao dịch thật.")


def mode_switch():
    """Công tắc chế độ ở thanh bên (lưu st.session_state['ui_mode'], mặc định Cơ bản); True nếu đang ở chế độ Chuyên gia."""
    with st.sidebar:
        st.radio("Chế độ hiển thị", MODES, key="ui_mode", help="Cơ bản: số liệu bằng tiền, giải thích ngắn. Chuyên gia: đầy đủ bảng kỹ thuật. "
                 "Khuyến nghị giống nhau ở cả hai chế độ.")
        if D.demo_mode():
            st.warning(DEMO_NOTE)
    return st.session_state["ui_mode"] == MODES[1]


def glossary(terms=None):
    """Expander chú giải thuật ngữ (mọi thuật ngữ nếu terms là None)."""
    with st.expander("Thuật ngữ"):
        for t in terms or basic.GLOSSARY:
            st.markdown(f"**{t}**: {basic.GLOSSARY[t]}")
