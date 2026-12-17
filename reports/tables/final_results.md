# Kết quả tổng hợp (final_results)

Nguồn: `D:\Portfolio\data\dss_vn30.duckdb` (`dss.backtest_metrics`, lần chạy mới nhất mỗi chiến lược); kiểm định từ sheet `stats` của `metrics.xlsx` (`scripts/run_stats.py`). Sinh ngày 2026-12-17 bởi `scripts/final_results.py`. Chiến lược chưa có run ghi `NOT RUN`; `–` = không có số.

Ghi chú: r_f = 0 (A25/A45), Sharpe năm hoá ddof = 1; A63/A65: rổ VN30 theo từng thời kỳ (giảm thiên lệch sống sót A32); các kỳ 1/2018–7/2026 đã đối chiếu báo chí trích HOSE (research/vn30-history.md, xác minh 2026-11-20), đoạn trước 22/01/2018 phụ thuộc kỳ 7/2017 (tham khảo). Số vi phạm luật cứng phải = 0. Chi phí Jev (USD) là tổng `dss.jev_calls` của run. `lw_p_boot` = p bootstrap Ledoit–Wolf của cặp 'A vs B' (A là chiến lược của dòng); CI95% Sharpe và DSR (N = số thử ghi trong cột `n_trials` của sheet `stats`) lấy từ `stats`.

| strategy | ann_return | ann_vol | sharpe | mdd | hard_violations | latency_p95_ms | jev_usd | lw_p_boot | sharpe_ci_lo | sharpe_ci_hi | dsr | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 6,55% | 20,23% | 0,42 | 48,26% | 0 | 14,92 | – | – | -0,27 | 1,14 | 0,5642 | p22b_20261210_0055 |
| B1 | -0,40% | 15,86% | 0,05 | 47,25% | 0 | 15,76 | – | – | -0,80 | 0,89 | 0,1821 | p22b_20261210_0055 |
| B2 | 2,20% | 21,85% | 0,21 | 54,14% | 0 | 2,29 | – | – | -0,56 | 1,03 | 0,3280 | p22b_20261210_0055 |
| B3 | 11,57% | 19,64% | 0,66 | 37,95% | 0 | 30,65 | – | B3 vs B2: 0.0418 | -0,04 | 1,35 | 0,8064 | r2_20261210_b |
| B4 | 11,54% | 19,78% | 0,65 | 37,16% | 0 | 20,82 | – | B4 vs B3: 0.8758 | -0,04 | 1,35 | 0,8026 | r2_20261210_p |
| B5 | 11,23% | 20,15% | 0,63 | 38,08% | 0 | 1,70 | – | – | -0,07 | 1,33 | 0,7844 | p22b_20261210_0055 |
| R | 9,97% | 19,59% | 0,58 | 41,03% | 0 | 125,63 | – | R vs B3: 0.0474 | -0,12 | 1,29 | 0,7436 | r2_20261210_b |
| R_B4 | 9,97% | 19,70% | 0,58 | 41,09% | 0 | 104,94 | – | R_B4 vs R: 0.9492; R_B4 vs B0: 0.1452; R_B4 vs B5: 0.1316; R_B4 vs B4: 0.0186 | -0,12 | 1,28 | 0,7416 | r2_20261210_p |
| J | 11,57% | 19,64% | 0,66 | 37,95% | 0 | 1157,33 | 0,0026 | J vs R: 0.0474; J vs MV_ALWAYS: 0.0092; J vs R_HOLD2MV: 0.0092; J vs R (ngoài mẫu): 0.4704; J vs MV_ALWAYS (ngoài mẫu): 0.0118; J vs R_HOLD2MV (ngoài mẫu): 0.0118 | -0,04 | 1,35 | 0,8064 | jevE_p24v4h_J |
| J_B4 | 11,54% | 19,78% | 0,65 | 37,16% | 0 | 1324,67 | 0,0027 | J_B4 vs R_B4: 0.0186; J_B4 vs MV_ALWAYS_B4: 0.0084; J_B4 vs R_HOLD2MV_B4: 0.0134; J_B4 vs R_B4 (ngoài mẫu): 0.5302; J_B4 vs MV_ALWAYS_B4 (ngoài mẫu): 0.0106; J_B4 vs R_HOLD2MV_B4 (ngoài mẫu): 0.0108 | -0,04 | 1,35 | 0,8026 | jevE_p24v4h_J_B4 |

## Thang cải tiến (1 baseline + các bậc cải tiến)

Δ Sharpe = Sharpe(bậc) − Sharpe(bậc trước) toàn kỳ; p = p bootstrap Ledoit–Wolf của cặp 'bậc vs bậc trước' (sheet `stats`, `scripts/run_stats.py`); cột 'ngoài mẫu' chỉ có cho cặp Jev (từ 2022-01-01, đoạn θ chưa nhìn). p ≥ 0,05 = không khác biệt có ý nghĩa. Mốc tham chiếu không thuộc thang. Mỗi dòng ghi run_id nguồn.

| bậc | chiến lược | thêm gì | so với | Sharpe | Δ Sharpe | p toàn kỳ | p ngoài mẫu | run_id |
|---|---|---|---|---|---|---|---|---|
| M0 | B2 | Baseline: Markowitz MV trên lịch sử (không dự báo) | — | 0,209 | — | — | — | p22b_20261210_0055 |
| M1 | B3 | Black–Litterman + view từ LSTM | B2 | 0,656 | +0,447 | 0,0418 | — | r2_20261210_b |
| M2 | B4 | Thay LSTM bằng Hypernetwork-LSTM | B3 | 0,651 | -0,005 | 0,8758 | — | r2_20261210_p |
| M3 | R_B4 | + 14 luật quyết định (hệ luật) | B4 | 0,582 | -0,070 | 0,0186 | — | r2_20261210_p |
| M4 | J_B4 | + Jev chọn phương án đã qua luật cứng (DSS-Jev) | R_B4 | 0,651 | +0,070 | 0,0186 | 0,5302 | jevE_p24v4h_J_B4 |
| nhánh B3 | R | B3 + 14 luật | B3 | 0,584 | -0,072 | 0,0474 | — | r2_20261210_b |
| nhánh B3 | J | B3 + 14 luật + Jev | R | 0,656 | +0,072 | 0,0474 | 0,4704 | jevE_p24v4h_J |
| tham chiếu | B0 | Trọng số đều trên tập đủ điều kiện (chiếu lên ràng buộc) | — | 0,415 | — | — | — | p22b_20261210_0055 |
| tham chiếu | B1 | Phương sai tối thiểu trên Σ lịch sử (θ = 0) | — | 0,054 | — | — | — | p22b_20261210_0055 |
| tham chiếu | B5 | Trọng số theo vốn hoá thị trường (chiếu lên ràng buộc) | — | 0,630 | — | — | — | p22b_20261210_0055 |
| tham chiếu | MV_ALWAYS | Luôn chọn MIN_VAR (B3; replay, MockJev qua Judge; p8) | — | 0,066 | — | — | — | exp_20261125_1403 |
| tham chiếu | MV_ALWAYS_B4 | Luôn chọn MIN_VAR (B4; replay, MockJev qua Judge; p8) | — | 0,053 | — | — | — | exp_20261125_1403 |

## Bảng chỉ số đánh giá

Mỗi dòng ghi run_id nguồn. `—` = không áp dụng/không có số. Log loss hướng: mốc ngẫu nhiên ln 2 = 0,693 (thấp hơn mốc = có thông tin); log loss portfolio của Jev: mốc đều ln k (k = số phương án khả thi khác HOLD, trung bình theo mốc). MAE, log loss hướng, NLL tính hậu kiểm từ `model.views` (`report.forecast_scores_from_views`, chỉ view giữ, ω hữu hạn > 0); độ phủ 90% lấy từ backtest (dùng σ̂ của B4, B3 không có). Công thức: `docs/02_design/metrics.md`. B0/B1/B2/B5 không có view nên không xuất hiện ở bảng dự báo.

### Danh mục

| chiến lược | ann_return | ann_vol | sharpe | sortino | calmar | mdd | cvar95 | turnover_annual | run_id |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 6,55% | 20,23% | 0,415 | 0,551 | 0,136 | 48,26% | 3,46% | 39,43% | p22b_20261210_0055 |
| B1 | -0,40% | 15,86% | 0,054 | 0,074 | -0,008 | 47,25% | 2,43% | 66,40% | p22b_20261210_0055 |
| B2 | 2,20% | 21,85% | 0,209 | 0,281 | 0,041 | 54,14% | 3,61% | 170,07% | p22b_20261210_0055 |
| B3 | 11,57% | 19,64% | 0,656 | 0,891 | 0,305 | 37,95% | 3,26% | 61,91% | r2_20261210_b |
| B4 | 11,54% | 19,78% | 0,651 | 0,885 | 0,310 | 37,16% | 3,27% | 41,23% | r2_20261210_p |
| B5 | 11,23% | 20,15% | 0,630 | 0,853 | 0,295 | 38,08% | 3,35% | 41,97% | p22b_20261210_0055 |
| R | 9,97% | 19,59% | 0,584 | 0,791 | 0,243 | 41,03% | 3,25% | 34,28% | r2_20261210_b |
| R_B4 | 9,97% | 19,70% | 0,582 | 0,789 | 0,243 | 41,09% | 3,26% | 20,51% | r2_20261210_p |
| J | 11,57% | 19,64% | 0,656 | 0,891 | 0,305 | 37,95% | 3,26% | 61,91% | jevE_p24v4h_J |
| J_B4 | 11,54% | 19,78% | 0,651 | 0,885 | 0,310 | 37,16% | 3,27% | 41,23% | jevE_p24v4h_J_B4 |

### Dự báo view (chỉ B3/B4; R/J dùng cùng view)

| chiến lược | rmse | mae | hit_rate | ic_spearman | coverage90 | log_loss_dir | log_loss_dir_oos | log_loss_dir_cal | nll_gauss | run_id |
|---|---|---|---|---|---|---|---|---|---|---|
| B3 | 0,108 | 0,079 | 53,88% | 0,065 | — | 0,694 | 0,711 | 0,706 | -0,699 | r2_20261210_b |
| B4 | — | — | — | — | — | — | — | — | — | r2_20261210_p |
| R | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | r2_20261210_b |
| R_B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | r2_20261210_p |
| J | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | như B3 | jevE_p24v4h_J |
| J_B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | như B4 | jevE_p24v4h_J_B4 |

### Jev (ngoài mẫu 2022–nay)

| chiến lược | brier | log_loss_portfolio | log_loss_portfolio_uniform | log_loss_portfolio_cal | ece | ece_cal | top1_portfolio | regret | run_id |
|---|---|---|---|---|---|---|---|---|---|
| J | 0,444 | — | — | — | 0,448 | — | — | — | jevE_p24v4h_J |
| J_B4 | 0,374 | — | — | — | 0,351 | — | — | — | jevE_p24v4h_J_B4 |

### Vận hành

| chiến lược | latency_p95_ms | hard_violations | usd_total | run_id |
|---|---|---|---|---|
| B0 | 14,9 | 0 | — | p22b_20261210_0055 |
| B1 | 15,8 | 0 | — | p22b_20261210_0055 |
| B2 | 2,3 | 0 | — | p22b_20261210_0055 |
| B3 | 30,6 | 0 | — | r2_20261210_b |
| B4 | 20,8 | 0 | — | r2_20261210_p |
| B5 | 1,7 | 0 | — | p22b_20261210_0055 |
| R | 125,6 | 0 | — | r2_20261210_b |
| R_B4 | 104,9 | 0 | — | r2_20261210_p |
| J | 1157,3 | 0 | 0,003 | jevE_p24v4h_J |
| J_B4 | 1324,7 | 0 | 0,003 | jevE_p24v4h_J_B4 |
