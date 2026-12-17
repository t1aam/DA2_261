"""Trang 7: chất lượng dữ liệu, nhật ký tải, S_i từng mã, phiên bản mô hình, lịch sử gọi Jev.

Cơ bản: thẻ số tình trạng dữ liệu, bảng cờ và nhật ký tải bằng lời dễ hiểu, tóm tắt độ phủ nhận định. Chuyên gia: bảng kỹ thuật đầy đủ.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import streamlit as st

from app.models import retrain
from app.ui import common
from app.ui import data as D

FLAG_VI = {"BAD_JUMP": "Giá nhảy bất thường", "BAD_PRICE": "Giá không hợp lệ"}
MODE_VI = {"full": "Tải toàn bộ", "incremental": "Cập nhật"}
STATUS_VI = {"OK": "Thành công", "ERROR": "Lỗi", "PARTIAL": "Một phần"}

conn = common.get_conn()
expert = common.mode_switch()
common.require_data(conn)
k = common.key(conn)
st.title("Dữ liệu và mô hình")
s = common.status(k, D.today(conn), conn)
log = D.ingestion_summary(conn)
common.lead(f"Dữ liệu cập nhật đến phiên {D.fmt_date(s['latest'])} · {s['n_latest']} mã có giá phiên đó")

last = log.iloc[0] if not log.empty else None
if last is not None and pd.isna(last["finished_at"]):
    last = last.copy()
    last["finished_at"] = last["started_at"]
common.kpis([
    ("Phiên dữ liệu mới nhất", D.fmt_date(s["latest"]), None, "Ngày giao dịch gần nhất có giá đóng cửa trong cơ sở dữ liệu."),
    ("Chậm so với hôm nay", "Không chậm" if s["lag"] == 0 else f"{s['lag']} phiên", None,
     "Số phiên làm việc chưa có dữ liệu; từ 2 phiên trở lên khuyến nghị sẽ bị khoá."),
    ("Lần tải gần nhất", "–" if last is None or pd.isna(last["finished_at"]) else f"{pd.Timestamp(last['finished_at']):%H:%M %d/%m}", None,
     None if last is None else f"{MODE_VI.get(last['mode'], last['mode'])}: {STATUS_VI.get(last['status'], last['status'])}."),
    ("Dòng giá bị gắn cờ", D.fmt_num(len(s["flag_rows"])), None, "Dòng giá bị loại khỏi tính toán vì bất thường."),
])

st.subheader("Chất lượng dữ liệu")
if len(s["flag_rows"]):
    fr = s["flag_rows"].copy()
    fr["date"] = pd.to_datetime(fr["date"]).dt.strftime("%d/%m/%Y")
    if not expert:
        fr["quality_flag"] = fr["quality_flag"].map(lambda f: FLAG_VI.get(f, f))
    st.dataframe(fr.rename(columns={"ticker": "Mã", "date": "Ngày", "quality_flag": "Cờ" if expert else "Vấn đề"}), hide_index=True)
    if not expert:
        st.caption("Các dòng này không được dùng để tính lợi suất và rủi ro.")
else:
    st.write("Không có dòng giá nào bị gắn cờ chất lượng.")

st.subheader("Nhật ký tải dữ liệu")
if log.empty:
    st.write("Chưa có lần tải nào trong nhật ký.")
elif expert:
    st.dataframe(log, hide_index=True)
else:
    when = pd.to_datetime(log["finished_at"].fillna(log["started_at"]))
    st.dataframe(pd.DataFrame({"Thời điểm": when.dt.strftime("%H:%M %d/%m/%Y"), "Kiểu": log["mode"].map(lambda m: MODE_VI.get(m, m)),
                               "Số dòng": log["rows"].map(D.fmt_num), "Kết quả": log["status"].map(lambda x: STATUS_VI.get(x, x))}).head(8),
                 hide_index=True)

run_id, sk = D.skill_table(conn)
if expert:
    st.subheader("Nhận định của mô hình (S_i từng mã)")
    if run_id is None:
        st.info("Chưa có nhận định nào trong model.views. Chạy `PYTHONPATH=. python scripts/prepare_demo.py` để huấn luyện B3 và B4 trên "
                "toàn bộ dữ liệu (job dài, ghi bộ live_*).")
    else:
        st.caption(f"Bộ {run_id}, ngày {D.fmt_date(sk['rebalance_date'].iloc[0])}. S_i = 1 − MSE mô hình / MSE nền; "
                   "chỉ giữ nhận định khi S_i > 0.")
        show = sk.drop(columns="rebalance_date").rename(columns={"model": "Mô hình", "ticker": "Mã", "q": "q (log, kỳ H)",
                                                                 "omega": "Ω", "skill": "S_i", "kept": "Giữ"})
        for m, g in show.groupby("Mô hình"):
            st.write(f"{m}: giữ {int(g['Giữ'].sum())} trên {len(g)} mã")
            st.dataframe(g.drop(columns="Mô hình"), hide_index=True)
else:
    st.subheader("Nhận định của mô hình")
    if run_id is None:
        st.write("Chưa có nhận định của mô hình dự báo; lợi suất kỳ vọng đang lấy theo mức cân bằng thị trường.")
    else:
        names = {"B3": "LSTM (B3)", "B4": "Hypernetwork-LSTM (B4)"}
        for m, g in sk.groupby("model"):
            st.write(f"{names.get(m, m)}, ngày {D.fmt_date(g['rebalance_date'].iloc[0])}: {int(g['kept'].sum())} trên {len(g)} mã có "
                     "nhận định đủ tin cậy để dùng (mô hình dự báo tốt hơn mức nền trên dữ liệu kiểm tra).")

st.subheader("Phiên bản mô hình (huấn luyện lại)")
has_reg = conn.cursor().execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'model' "
                                "AND table_name = 'retrain_registry'").fetchone()[0]
reg = retrain.list_registry(conn.cursor()) if has_reg else None
if reg is None or reg.empty:
    st.info("Chưa có lần huấn luyện lại nào.")
elif expert:
    st.dataframe(reg.drop(columns=["artifact_path"]).rename(columns={
        "model_id": "Mã bản", "model_name": "Mô hình", "data_cutoff": "Dữ liệu đến", "trained_at": "Huấn luyện lúc", "seed": "Seed",
        "config_hash": "Hash cấu hình", "hit_rate": "Hit rate", "ic": "IC", "mean_skill": "S_i trung bình", "kept_rate": "Tỷ lệ giữ view",
        "train_vol": "Biến động lúc huấn luyện", "status": "Trạng thái", "reason": "Lý do", "promoted_at": "Thăng cấp lúc"}), hide_index=True)
else:
    for m, g in reg.groupby("model_name"):
        ch = g[g["status"] == "champion"]
        r = (ch if len(ch) else g).iloc[0]
        st.write(f"Mô hình {m} cập nhật lần cuối ngày {D.fmt_date(r['trained_at'].date())}, dùng dữ liệu tới {D.fmt_date(r['data_cutoff'])}.")

if expert:
    st.subheader("Lịch sử gọi Jev")
    jc = D.jev_calls(conn)
    if jc.empty:
        st.write("Chưa có lần gọi Jev nào (Jev mới chỉ chạy smoke, mọi kết quả demo dùng hệ luật).")
    else:
        st.dataframe(jc, hide_index=True)
        st.write(f"Tổng chi phí: {D.fmt_num(float(jc['usd'].sum()), 4)} USD.")

common.glossary(["View (nhận định)", "Jev"])
