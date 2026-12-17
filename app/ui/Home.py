"""Điểm vào giao diện DSS-Jev VN30: `PYTHONPATH=. streamlit run app/ui/Home.py`. Chọn CSDL bằng biến DUCKDB_PATH."""
# ruff: noqa: N999
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.ui import common

ASSETS = Path(__file__).resolve().parent / "assets"
st.set_page_config(page_title="DSS VN30 – Hỗ trợ quyết định danh mục", page_icon=str(ASSETS / "icon.svg"), layout="wide")
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")
common.inject_css()
st.navigation({
    "Thị trường": [
        st.Page("pages/1_Tong_quan.py", title="Tổng quan thị trường", icon=":material/monitoring:", default=True),
    ],
    "Danh mục của bạn": [
        st.Page("pages/2_Thiet_lap.py", title="Thiết lập", icon=":material/tune:"),
        st.Page("pages/3_Phuong_an.py", title="Phương án danh mục", icon=":material/donut_small:"),
        st.Page("pages/4_Kich_ban.py", title="Kịch bản", icon=":material/thunderstorm:"),
        st.Page("pages/5_Khuyen_nghi.py", title="Khuyến nghị", icon=":material/task_alt:"),
        st.Page("pages/8_Theo_doi.py", title="Theo dõi danh mục", icon=":material/radar:"),
        st.Page("pages/9_Tro_ly.py", title="Trợ lý", icon=":material/forum:"),
    ],
    "Đánh giá hệ thống": [
        st.Page("pages/6_Backtest.py", title="Backtest và đánh giá", icon=":material/query_stats:"),
        st.Page("pages/7_Du_lieu_mo_hinh.py", title="Dữ liệu và mô hình", icon=":material/database:"),
    ],
}).run()
