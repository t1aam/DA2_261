# P27 — Jev định tuyến câu hỏi Trợ lý (run `jevR_p27`)

Sinh bởi `scripts/run_jev_router.py eval` lúc 2026-12-17 20:43. Giả định A112 (`docs/ASSUMPTIONS.md`); tiêu chí ghi trước lần gọi Jev đầu tiên.

## Thiết lập
- Bộ câu hỏi `config/jev_router/questions_v1.csv`: 200 câu, 7 lớp (6 câu hỏi nhanh có câu trả lời mẫu + `khac`). Dev 100 câu, test 100 câu (phân tầng theo lớp, hạt giống 20261217).
- Jev: `config/jev_router/v1.yaml`, một câu choice Q_ROUTE, state = câu hỏi. Mô hình `typesafe/jev-1.14-20261014`, 200 lời gọi trả tiền (200 OK), 178,065 token vào, 0.007479 USD, độ trễ trung vị 675 ms. Câu thiếu câu trả lời OK tính là `khac`, p = 0: 0 câu.
- Đối chứng bằng mã: TF-IDF n-gram ký tự 2–5 + hồi quy logistic, huấn luyện trên dev; θ chọn trên dự đoán kiểm định chéo 5 lớp của dev.
- θ = giá trị nhỏ nhất trong [0.5, 0.6, 0.7, 0.8, 0.9] có tỷ lệ trả lời sai mẫu trên dev ≤ 5%.

## Kết quả trên test

| Phương pháp | θ (dev) | Độ chính xác 7 lớp | Độ phủ | Trả lời bằng mẫu | Sai | Tỷ lệ sai [Wilson 95%] | K1 |
|---|---|---|---|---|---|---|---|
| Jev | 0.5 | 99.0% | 98.3% | 60 | 1 | 1.7% [0.3%; 8.9%] | đạt |
| Đối chứng TF-IDF + LR | không có | 54.0% | 0.0% | 0 | 0 | – [–; –] | không đạt |

McNemar chính xác trên test: chỉ Jev đúng 46 câu, chỉ đối chứng đúng 1 câu; p một phía (Jev hơn) = 0.0000, p một phía (đối chứng hơn) = 1.0000.

- K1 (Jev dùng được): **đạt**.
- K2 (Jev hơn mã): **đạt**.
- Quyết định theo đăng ký: **bật** bộ định tuyến Jev với θ = 0.5.

Trên dev (chỉ để chọn θ): Jev độ chính xác 96.0%, đối chứng (kiểm định chéo) 48.0%.

## Theo lớp (test, số câu đúng / số câu)

| Lớp | Jev | Đối chứng |
|---|---|---|
| backtest | 10/10 | 4/10 |
| du_lieu | 10/10 | 4/10 |
| jev | 10/10 | 1/10 |
| khac | 39/40 | 38/40 |
| khuyen_nghi | 10/10 | 0/10 |
| rui_ro | 10/10 | 3/10 |
| thi_truong | 10/10 | 4/10 |

## Câu Jev trả lời nhầm bằng mẫu (test)

- q172 (khac → thi_truong, p = 0.51): VN30 năm 2022 giảm bao nhiêu?

Bảng từng câu: `reports/tables/p27_jev_router_rows.csv`.
