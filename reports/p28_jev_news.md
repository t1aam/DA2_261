# Jev đọc tiêu đề tin theo mã

Sinh bởi `python -m scripts.run_jev_news eval` lúc 2026-12-18 01:27, run `jevN_p28`, mô hình `typesafe/jev-1.14-20261014`, bộ câu hỏi v6. Giả định A113. Mọi số do script sinh. Tiêu chí K0–K3 ghi trước lần gọi Jev đầu tiên; chỉ SHADOW.

- Tin CafeF trong CSDL: 56016 (2011-03-10 → 2026-12-17).
- Lời gọi Jev trả tiền: 3279 (OK 3279), chi phí 0.495997 USD, độ trễ trung vị 774 ms. Trạng thái theo (mã, mốc): NO_NEWS 81, OK 3279.

## K0 — Jev có làm đúng vai (xếp loại tiêu đề) không

200 tiêu đề, tác giả gán nhãn trước khi gọi Jev. Jev đúng 85.0% (Wilson 95% [79.4%; 89.3%]), LEX đúng 78.5%, đoán luôn lớp đông nhất đúng 76.0%; chỉ Jev đúng 33, chỉ LEX đúng 20, McNemar một phía p = 0.049; thiếu câu trả lời 0. K0 (≥ 80%): **ĐẠT**.

## Ngoài mẫu (từ 01/01/2022) — dùng để kết luận

60 mốc, 1800 cặp (mã, mốc).

| Điểm | AUC theo ngày | CI 95% | p (> 0,5) |
|---|---|---|---|
| JEV | 0.517 | [0.492; 0.542] | 0.100 |
| INS | 0.471 | [0.443; 0.499] | 0.975 |
| MOM | 0.521 | [0.479; 0.561] | 0.167 |
| B3 | 0.508 | [0.474; 0.542] | 0.334 |
| B4 | 0.520 | [0.487; 0.553] | 0.120 |
| LEX | 0.503 | [0.475; 0.530] | 0.423 |

Mốc so sánh tốt nhất: MOM.
- JEV: p Holm 0.199, K1 **không đạt**; hơn MOM -0.004, p cặp 0.563, K2 **không đạt**.
- INS: p Holm 0.975, K1 **không đạt**; hơn MOM -0.050, p cặp 0.970, K2 **không đạt**.

## Trong mẫu (trước 2022) — chỉ báo cáo

51 mốc, 1530 cặp (mã, mốc).

| Điểm | AUC theo ngày | CI 95% | p (> 0,5) |
|---|---|---|---|
| JEV | 0.501 | [0.466; 0.536] | 0.483 |
| INS | 0.529 | [0.502; 0.556] | 0.022 |
| MOM | 0.519 | [0.484; 0.556] | 0.153 |
| B3 | 0.559 | [0.519; 0.597] | 0.002 |
| B4 | 0.492 | [0.455; 0.530] | 0.662 |
| LEX | 0.498 | [0.459; 0.535] | 0.548 |

Mốc so sánh tốt nhất: B3.
- JEV: p Holm 0.483, K1 **không đạt**; hơn B3 -0.058, p cặp 0.981, K2 **không đạt**.
- INS: p Holm 0.043, K1 **ĐẠT**; hơn B3 -0.030, p cặp 0.887, K2 **không đạt**.

## K3 — log loss ngoài mẫu

Hồi quy logistic một biến trên hạng trong mốc, fit trên đoạn trong mẫu; CONST chỉ có hệ số chặn. ln 2 = 0,6931.

| Mô hình | Log loss ngoài mẫu | Hệ số (chặn, dốc) | p (thấp hơn CONST) | K3 |
|---|---|---|---|---|
| CONST | 0.6925 | -0.073 | | |
| JEV | 0.6925 | -0.073, -0.001 | 0.903 | không |
| INS | 0.6962 | -0.080, +0.370 | 0.998 | không |
| MOM | 0.6919 | -0.077, +0.231 | 0.321 | không |
| B3 | 0.6962 | -0.085, +0.688 | 0.891 | không |
| B4 | 0.6931 | -0.072, -0.104 | 0.916 | không |
| LEX | 0.6925 | -0.073, -0.039 | 0.614 | không |

## Kết luận theo quy tắc đăng ký trước

- JEV hiệu quả (K0, K1, K2): **không đạt**.
- INS hiệu quả (K1, K2): **không đạt**.

JEV = Σ (p_tốt − p_xấu) trên tối đa 10 tin mới nhất trong 20 phiên tới t; LEX = Σ điểm từ khoá trên cùng các tin; INS = số đăng ký mua − bán của giao dịch nội bộ công bố trong 90 ngày tới t; MOM = đà tăng 12-1; B3, B4 = q_raw của view tại mốc. Lưu ý: đoạn từ 2022 đã được xem nhiều lần, p là danh nghĩa.
