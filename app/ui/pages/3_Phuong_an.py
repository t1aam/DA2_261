"""Trang 3: biên hiệu quả (CLA) và các phương án HOLD / MIN_VAR / CONSERVATIVE / BALANCED / GROWTH / MAX_RET."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import streamlit as st

from app.ui import basic, charts, common
from app.ui import data as D

conn = common.get_conn()
expert = common.mode_switch()
common.require_data(conn)
setup, saved = common.current_setup(conn)
with common.guard("Không dựng được bối cảnh quyết định"):
    b = common.bundle(common.key(conn), setup, D.today(conn), conn)

st.title("Phương án danh mục")
common.show_setup_note(saved)
if expert:
    st.caption(f"Ngày dữ liệu {D.fmt_date(b.ctx.as_of)}, hồ sơ {setup.profile}, w_max {D.fmt_pct(setup.w_max, 0)}, "
               f"g_max {D.fmt_pct(setup.g_max, 0)}. {b.view_note}")
else:
    common.lead(f"Dữ liệu phiên {D.fmt_date(b.ctx.as_of)} · hồ sơ {setup.profile} · tối đa {D.fmt_pct(setup.w_max, 0)} mỗi mã, "
                f"{D.fmt_pct(setup.g_max, 0)} mỗi ngành")
if not expert and b.view is None:
    st.caption("Chưa có nhận định của mô hình dự báo nên lợi suất kỳ vọng lấy theo mức cân bằng thị trường (π).")
OPT_VI = {"HOLD": "Giữ nguyên", "MIN_VAR": "Rủi ro thấp nhất", "CONSERVATIVE": "Thận trọng", "BALANCED": "Cân bằng",
          "GROWTH": "Tăng trưởng", "MAX_RET": "Lợi suất cao"}

with common.guard("Không tính được các phương án"):
    cands, d, _ = D.evaluate(b)
if expert:
    st.subheader("Biên hiệu quả")
    try:
        f = D.frontier(b)
        pts = {c.name: (c.metrics["vol_h"], c.metrics["exp_ret_h"]) for c in cands}
        st.plotly_chart(charts.frontier_fig(f["curve"], f["corners"], pts))
        st.caption("Biên chỉ ràng buộc w_max (không có trần ngành g_max), nên các phương án có trần ngành có thể nằm bên trong biên. "
                   "Lợi suất và độ lệch chuẩn theo kỳ giữ H phiên.")
    except ValueError as e:
        st.error(f"Không dựng được biên hiệu quả: {e}")

    st.subheader("Chỉ số và kết quả luật cứng")
    st.dataframe(D.candidate_table(cands, d.events))
    bad = [c.name for c in cands if not c.passed_hard_rules]
    if bad:
        st.write("Phương án vi phạm luật cứng: " + ", ".join(bad) + ". Chi tiết:")
        st.table([{"Luật": e.rule_id, "Phương án": e.candidate, "Nội dung": D.fmt_msg(e.message)}
                  for e in d.events if e.severity == "hard" and e.candidate])
    st.caption("Phương án không qua luật cứng không được chọn làm quyết định.")
else:
    bad = [c.name for c in cands if not c.passed_hard_rules]
    st.write("Hệ thống dựng sẵn các phương án từ an toàn đến mạo hiểm; khuyến nghị chỉ chọn trong các phương án đạt điều kiện an toàn. "
             + (f"Không đạt: {', '.join(OPT_VI.get(x, x) for x in bad)}." if bad else "Hiện mọi phương án đều đạt."))
    st.subheader("So sánh nhanh")
    st.dataframe(pd.DataFrame([{"Phương án": OPT_VI.get(c.name, c.name),
                                f"Lợi suất kỳ vọng ({b.cfg['settings']['portfolio']['rebalance_every_h']} phiên)": D.fmt_pct(c.metrics["exp_ret_h"]),
                                "Độ lệch chuẩn": D.fmt_pct(c.metrics["vol_h"]),
                                "VaR 95% (đồng)": D.fmt_num(basic.var_vnd(c.metrics["vol_h"], b.ctx.nav)),
                                "Số mã": int((c.weights > 1e-6).sum()),
                                "Đạt điều kiện an toàn": "Có" if c.passed_hard_rules else "Không"} for c in cands]).set_index("Phương án"))

st.subheader("Tỷ trọng theo mã")
w = D.weight_table(b.ctx.tickers, {(c.name if expert else OPT_VI.get(c.name, c.name)): c.weights for c in cands})
st.dataframe(w.map(D.fmt_pct))
st.caption("Chỉ hiện mã có tỷ trọng từ 0,5% ở ít nhất một phương án. " + ("HOLD" if expert else "Giữ nguyên")
           + " là danh mục đang giữ (phần còn lại là tiền mặt).")

common.glossary(["Luật cứng", "λ"])
