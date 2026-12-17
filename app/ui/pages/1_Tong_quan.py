"""Trang 1: tổng quan thị trường VN30 theo tuần / tháng / quý."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import streamlit as st

from app.ui import charts, common
from app.ui import data as D

conn = common.get_conn()
expert = common.mode_switch()
common.require_data(conn)
k = common.key(conn)

st.title("Tổng quan thị trường VN30")
period = st.radio("Kỳ", list(D.PERIODS), format_func=D.PERIODS.get, horizontal=True, key="period", label_visibility="collapsed")
with common.guard("Chưa đủ dữ liệu thị trường để tổng quan"):
    ov = common.overview(k, period, conn)
stt = common.status(k, D.today(conn), conn)

if stt["lag"] > 1:
    st.warning(f"Dữ liệu mới nhất ngày {D.fmt_date(stt['latest'])}, chậm {stt['lag']} phiên: khuyến nghị sẽ tạm khoá cho tới khi cập nhật."
               + (" Hệ luật R01; cập nhật bằng `python -m app.data.jobs run_daily`." if expert else ""))
else:
    common.lead(f"Dữ liệu cập nhật đến phiên {D.fmt_date(stt['latest'])} · {stt['n_latest']} mã có giá · "
                f"kỳ {D.PERIODS[period].lower()} {D.fmt_date(ov['period_start'])} – {D.fmt_date(ov['period_end'])}")
if expert:
    if len(stt["flag_counts"]):
        st.caption("Cờ chất lượng: " + "; ".join(f"{r['cờ']} {r['số_dòng']} dòng" for _, r in stt["flag_counts"].iterrows())
                   + ". Chi tiết ở trang Dữ liệu và mô hình.")
    else:
        st.caption("Cờ chất lượng: không có dòng nào bị gắn cờ.")

ir, chart = ov["index_return"], ov["index_chart"]
common.kpis([
    ("VN30-Index trong kỳ", D.fmt_pct(ir.get("VN30")), None, "Lợi suất chỉ số VN30 từ phiên cuối kỳ trước tới phiên mới nhất.",
     chart["VN30"].tail(60) if "VN30" in chart else None),
    ("VNINDEX trong kỳ", D.fmt_pct(ir.get("VNINDEX")), None, None, chart["VNINDEX"].tail(60) if "VNINDEX" in chart else None),
    ("Mã VN30 tăng giá", D.fmt_pct(ov["breadth"], 0), None, "Tỷ lệ mã trong rổ VN30 tăng giá trong kỳ (độ rộng thị trường)."),
    ("Biến động VN30 (năm hoá)", D.fmt_pct(ov["vol20"].get("VN30"), 1), None, "Độ lệch chuẩn lợi suất ngày 20 phiên gần nhất, năm hoá."),
])

if expert:
    tbl = pd.DataFrame({"Lợi suất trong kỳ": [D.fmt_pct(ir.get(c)) for c in ("VN30", "VNINDEX")],
                        "Biến động thực hiện (năm hoá, trong kỳ)": [D.fmt_pct(ov["vol_period"].get(c)) for c in ("VN30", "VNINDEX")],
                        "Biến động thực hiện (năm hoá, 20 phiên)": [D.fmt_pct(ov["vol20"].get(c)) for c in ("VN30", "VNINDEX")]},
                       index=["VN30-Index", "VNINDEX"])
    st.table(tbl)

st.plotly_chart(charts.line_fig(chart.rename(columns={"VN30": "VN30-Index"}), "Chỉ số (quy về 100 đầu đoạn)",
                                title="Diễn biến chỉ số", bench="VNINDEX"))

left, right = st.columns([3, 2], gap="large")
with left:
    st.plotly_chart(charts.bar_fig(ov["sector_return"], "", title="Lợi suất theo ngành (trung bình các mã)", horizontal=True))
with right:
    st.markdown("**Tăng mạnh nhất**")
    st.table(pd.DataFrame({"Lợi suất": ov["top_gain"].map(D.fmt_pct)}).rename_axis("Mã"))
    st.markdown("**Giảm mạnh nhất**")
    st.table(pd.DataFrame({"Lợi suất": ov["top_loss"].map(D.fmt_pct)}).rename_axis("Mã"))

common.glossary(["β (beta)"])
