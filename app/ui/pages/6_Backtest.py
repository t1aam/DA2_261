"""Trang 6: kết quả backtest đọc từ DuckDB (NAV so với VN30-Index, drawdown, bảng chỉ số), tải metrics.xlsx. Không có run thì báo rõ.

Cơ bản: chọn một chiến lược để xem thẻ số + vùng sụt giảm, bảng gọn 6 chỉ số với tên tiếng Việt. Chuyên gia: mọi nhóm chỉ số (bỏ cột rỗng),
mã run, commit, seed và ghi chú giả định.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st

from app.backtest import report
from app.config import ROOT
from app.ui import charts, common
from app.ui import data as D

conn = common.get_conn()
expert = common.mode_switch()
st.title("Backtest và đánh giá")
runs = D.backtest_runs(conn)
if runs.empty:
    st.info("Chưa có kết quả backtest trong cơ sở dữ liệu. Chạy `PYTHONPATH=. python scripts/run_backtest.py baseline` "
            "(job dài) rồi tải lại trang.")
    st.stop()

n_strat = runs["strategies"].str.count(",") + 1
default = int(n_strat.to_numpy().argmax())
if expert:
    label = {r.run_id: f"{r.run_id} ({r.strategies})" for r in runs.itertuples()}
else:
    label = {r.run_id: f"{r.created_at:%d/%m/%Y %H:%M} · {r.strategies}" for r in runs.itertuples()}
run_id = st.selectbox("Lần chạy", list(runs["run_id"]), index=default, format_func=label.get)
rows = D.run_rows(conn, run_id)
cfg = rows[0]["config"]
historical = (cfg.get("backtest") or {}).get("universe") == "historical"
if expert:
    st.caption(f"Tạo lúc {rows[0]['created_at']:%H:%M %d/%m/%Y}, git {str(rows[0]['git_commit'])[:8]}, seed {cfg.get('seed')}, "
               f"mô phỏng đến {cfg.get('end', '–')}. Jev: {cfg.get('jev_mode', '–')}. R và R_B4 là quyết định của hệ 14 luật; "
               "chỉ số chất lượng quyết định Jev (Brier, ECE, top-1) là NOT RUN khi Jev tắt.")
else:
    end = cfg.get("end")
    common.lead((f"Mô phỏng đến {D.fmt_date(end)} · " if end else "")
                + ("rổ VN30 theo từng thời kỳ · " if historical else "") + "có tính phí giao dịch và thuế bán")

nav = D.run_nav(conn, run_id)
strategies = [r["strategy"] for r in rows]
name = (lambda s: s) if expert else D.strategy_label
focus = strategies[0]
if len(strategies) > 1:
    focus = st.radio("Xem chiến lược", strategies, format_func=name, horizontal=True, key="bt_focus")
perf = next(r for r in rows if r["strategy"] == focus)["metrics"].get("performance") or {}
common.kpis([
    ("Lợi suất năm", D._fmt_metric("ann_return", perf.get("ann_return")), None, "Lợi suất kép bình quân mỗi năm."),
    ("Sharpe", D._fmt_metric("sharpe", perf.get("sharpe")), None, "Lợi suất trên mỗi đơn vị biến động (lãi suất phi rủi ro = 0)."),
    ("Sụt giảm tối đa", D._fmt_metric("mdd", perf.get("mdd")), None, "Mức giảm lớn nhất từ đỉnh xuống đáy của NAV."),
    ("NAV cuối", f"{D._fmt_metric('final_nav', perf.get('final_nav'))} đ", None, "Giá trị danh mục cuối kỳ mô phỏng.",
     nav[focus].iloc[::5] if focus in nav else None),
])

if nav.empty:
    st.warning("Run này có chỉ số nhưng không có chuỗi NAV.")
else:
    shown = nav.rename(columns=name)
    vn30 = D.index_series(conn, nav.index.min(), nav.index.max())
    if len(vn30):
        vn30 = vn30.reindex(nav.index).ffill()
        shown["VN30-Index"] = vn30 / vn30.dropna().iloc[0] * 100
    st.plotly_chart(charts.line_fig(shown, "NAV (quy về 100)", title="Giá trị danh mục so với VN30-Index", bench="VN30-Index",
                                    highlight=None if expert else name(focus)))
    dd = report.drawdown(nav)
    if expert:
        st.plotly_chart(charts.line_fig(dd, "Sụt giảm từ đỉnh", pct=True, title="Drawdown"))
    else:
        st.plotly_chart(charts.area_fig(dd[focus].rename(name(focus)), "Sụt giảm từ đỉnh",
                                        title=f"Mức sụt giảm từ đỉnh – {name(focus)}"))

if expert:
    for title, tbl in D.readable_tables(D.metric_tables(rows)).items():
        st.subheader(title)
        st.dataframe(tbl)
else:
    st.subheader("So sánh các chiến lược")
    st.dataframe(D.basic_metric_table(rows))

xl = ROOT / "reports" / "tables" / "metrics.xlsx"
if xl.is_file():
    with common.button_row():
        st.download_button("Tải metrics.xlsx", xl.read_bytes(), file_name="metrics.xlsx", icon=":material/table_view:",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
elif expert:
    st.caption("Chưa có reports/tables/metrics.xlsx. Tạo bằng `PYTHONPATH=. python -m app.backtest.report --group all`.")

if expert:
    st.subheader("Ghi chú khi đọc kết quả")
    st.markdown(
        "- A25: Sharpe tính với lãi suất phi rủi ro bằng 0 (chưa có chuỗi lợi suất TPCP 1 năm có nguồn).\n"
        "- A31: quyết định dùng dữ liệu đến ngày t, lệnh khớp ở giá đóng cửa điều chỉnh phiên t+1.\n"
        f"- {report.universe_note(rows)}.\n"
        "- A33: tracking error và IR so với VN30-Index giá thuần trong khi NAV có cổ tức tái đầu tư, nên IR thiên cao.")
else:
    with st.expander("Lưu ý khi đọc kết quả"):
        st.markdown(
            "- Đây là mô phỏng trên dữ liệu quá khứ, không bảo đảm kết quả tương lai.\n"
            "- Quyết định dùng dữ liệu đến hết ngày t, lệnh giả định khớp ở giá đóng cửa phiên kế tiếp.\n"
            + ("- Rổ VN30 thay đổi theo từng kỳ như thực tế, nên kết quả không chỉ tính các mã còn trụ lại tới nay.\n" if historical else
               "- Rổ VN30 hiện tại được dùng cho cả kỳ nên kết quả có thể lạc quan hơn thực tế.\n")
            + "- Đường VN30-Index là chỉ số giá (không gồm cổ tức), còn NAV có cổ tức tái đầu tư.")

common.glossary(["Sharpe", "MDD"])
