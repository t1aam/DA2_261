# GIẢ ĐỊNH — DSS-Jev VN30

Mọi tham số **không** có trong đề cương/đặc tả được ghi ở đây kèm lý do. Đổi giá trị nào thì sửa ở `config/` và cập nhật dòng tương ứng. Ngưỡng θ chốt ở Phase 5 bằng hiệu chỉnh, không phải bằng tay.

| Mã | Giả định | Giá trị v0 | Lý do / nguồn | Kiểm ở |
|---|---|---|---|---|
| A1 | Trần tỷ trọng một mã w_max | 20% | Ví dụ state trong đặc tả 2.4; nằm trong lưới độ nhạy {10, 15, 20}% | Phase 6 độ nhạy |
| A2 | Phí giao dịch một chiều | 0,25% | Điểm giữa lưới độ nhạy {0,15; 0,25; 0,35}% của đặc tả; thuế bán 0,1% cộng riêng | Phase 6 độ nhạy |
| A3 | H, L, τ mặc định | H = 20, L = 60, τ = 0,025 | Điểm giữa các lưới độ nhạy đặc tả Phase 6 | Phase 6 độ nhạy |
| A4 | Ánh xạ hồ sơ → (λ, g_max, ngưỡng CVaR₉₅ H phiên, ngưỡng drawdown) | Thận trọng (6; 30%; 6%; 10%), Cân bằng (3; 40%; 8%; 15%), Tăng trưởng (1,5; 50%; 10%; 20%) | λ = 3 cho "Cân bằng" theo ví dụ state; g_max theo lưới {30, 40, 50}%; ngưỡng CVaR/drawdown là lựa chọn ban đầu, chưa có nguồn | Phase 6 (λ theo 3 hồ sơ) |
| A5 | Điểm phương án trên biên | MIN_VAR θ = 0; CONSERVATIVE/BALANCED/GROWTH lấy λ của 3 hồ sơ; MAX_RET θ → ∞ | Đặc tả 2.2 nêu λ_cons, λ_bal, λ_growth nhưng không cho số | Phase 5 |
| A6 | θ_lo, θ_alert | 0,3; 0,5 | Đặc tả chỉ cho θ_hi = 0,5; Phase 5 hiệu chỉnh cả ba | Phase 5 calibration |
| A7 | Tham số luật mềm | τ_warn turnover = 30% (theo ví dụ "R10: turnover 38% > 30%"); R11 HHI > 0,15 hoặc < 5 mã; R02 biên độ ±7% (HOSE) | HHI 0,15 ≈ dưới 6,7 mã hiệu dụng; với w_max = 20% thì HHI tối đa thực tế ≈ 0,2 | Phase 4–5 |
| A8 | Không dùng SQLAlchemy | SQL thuần qua `duckdb` + `app/db/migrations/*.sql` | Đặc tả 2.8 đã bỏ Alembic; ORM không thêm giá trị cho DuckDB nhúng, một người dùng (CODING_RULES: Simplicity First). `app/db/models.py` trong 2.6 không tạo | — |
| A9 | Cột `dss.settings.risk_lambda` thay `lambda` | — | `lambda` là từ khoá của DuckDB | — |
| A10 | Bộ câu hỏi Jev chỉ ở `config/jev_questions/` | — | Đặc tả 2.6 ghi cả `app/dss/monitoring/questions/`; giữ một nơi để tránh lệch phiên bản | — |
| A11 | Turnover một chiều | ½·Σ\|w_new − w_old\| | Quy ước phổ biến; đặc tả không định nghĩa (công thức (11) đề cương chưa chép vào đặc tả) | Phase 2-core |
| A12 | HOLD không khả thi (danh mục rỗng, hoặc vi phạm luật cứng) | Hệ luật chọn BALANCED nếu không có R12/R14, ngược lại MIN_VAR | Đặc tả 2.4 chỉ nêu "ngược lại HOLD"; HOLD với danh mục rỗng nghĩa là để toàn tiền mặt, trái mục 0.1 | Phase 2-core |
| A13 | VaR/CVaR₉₅ tham số trên H phiên | Phân phối chuẩn: VaR = −(μ_H − 1,645σ_H), CVaR = −(μ_H − σ_H·φ(1,645)/0,05); μ_H = wᵀμ_BL, σ_H = √(wᵀΣ_BL w), cả hai đã ở kỳ hạn H (A14) | Đặc tả 2.2 yêu cầu "tham số + lịch sử" nhưng không cho công thức | Phase 2-core |
| A14 | Đơn vị kỳ hạn của BL và phương án | Mọi đầu vào/ra BL ở kỳ hạn H phiên: Σ_H = H·Σ_phiên, π = λ_mkt·Σ_H·w_mkt, q là lợi suất tích luỹ H phiên; `metrics` của phương án cũng theo H | q của LSTM là lợi suất tích luỹ H phiên (đặc tả 2.1) nên π và Σ phải cùng kỳ hạn | Phase 2-core |
| A15 | Tập lựa chọn của Q_PORTFOLIO | Chỉ các phương án khác HOLD đã qua luật cứng; HOLD chỉ đến từ Q_ACTION (vẫn có trong `state` làm mốc so sánh) | Đặc tả 2.4 và 2.9(e) lệch nhau; cách này tránh Q_ACTION = REBALANCE mà Q_PORTFOLIO = HOLD. **Người dùng đồng ý 2026-11-13** | Phase 2-core |
| A16 | "conf" trong Judge | Trường `confidence` của câu trả lời choice/score; noul dùng thẳng `noul`. Thiếu `confidence` → INCONCLUSIVE (không coi là 0); thiếu `probabilities` khi trộn mềm → chọn cứng | Schema Decisions API (`DA2/docs/jev/api_api-reference_alphadecisions_submit-a-decisions-request.md`): hai trường này không bắt buộc | 2-smoke |
| A17 | Phạm vi và cách tính `JEV_BUDGET_USD` | Tổng `usd` mọi dòng `dss.jev_calls` không phải cache hit trong cả file DB, kiểm trước mỗi lần gọi. Thiếu biến hoặc giá trị không hợp lệ → **chặn gọi**. Phản hồi thiếu `usage.cost` → không kiểm được chi phí hoặc có mà không đọc được (chuỗi, âm, NaN, tràn) → trạng thái `COST_UNKNOWN`, **dừng gọi tiếp** (JEV_UNAVAILABLE) trên file DB đó; gỡ chặn chỉ bằng tay sau khi người dùng đối chiếu chi phí trên OpenRouter (sửa `status` của dòng đó). Timeout/5xx có thể đã bị tính phí mà không biết số → chấp nhận, đối chiếu với trang usage của OpenRouter sau mỗi đợt chạy | Hướng chặt nhất vì là tiền thật; `usage.cost` không bắt buộc trong schema nên 2-smoke phải xác nhận API thật có trả. **Người dùng đồng ý 2026-11-13** | 2-smoke |
| A18 | HOLD là hành động, không phải nghiệm tối ưu | HOLD = danh mục đang giữ (tổng có thể < 1 do tiền mặt lẻ, đặc tả 0.1); **không** kiểm R04 dạng tổng = 1 mà kiểm tổng ≤ 1 (+ tol) và w ≥ 0 — tổng > 1 nghĩa là tiền mặt âm/đòn bẩy, trái đặc tả 0.1 → chặn; vẫn kiểm R02, R03, R05, R06 — trôi giá vượt w_max/g_max hoặc chứa mã xấu → HOLD bị chặn, hệ luật buộc tái cân bằng; danh mục rỗng → theo A12 | HOLD không sinh lệnh nên tổng = 1 không có nghĩa; R05/R06 là luật cứng nên không nới. **Người dùng đồng ý 2026-11-13** | Phase 2-core |
| A19 | Mã dính R02 (chất lượng xấu) và R03 (ngoài VN30) | Loại khỏi tập tối ưu trước khi sinh phương án (w_i = 0 trong mọi phương án khác HOLD); R02/R03 vẫn chạy lại như lưới an toàn | Tránh mất cả MIN_VAR khi một mã xấu (báo cáo tester p2-core) | Phase 2-core |
| A20 | Chế độ `jev.mode = OFF` | Trạng thái Judge riêng `OFF` (nguồn RULES), không gộp vào JEV_UNAVAILABLE | Để tỷ lệ UNAVAILABLE ở đặc tả 2.7 chỉ đếm lỗi thật | Phase 2-core |
| A21 | Không dùng Anthropic API | `.env` chỉ có khoá OpenRouter (Jev); `narration.enabled = false`, diễn giải (đặc tả Phase 5 bước 6, tùy chọn) dùng mẫu văn bản sinh từ số liệu hệ thống thay vì Claude Haiku | **Người dùng yêu cầu 2026-11-13** | Phase 5 |
| A22 | Xuất kết quả đánh giá ra Excel | Bên cạnh demo, mỗi lần chạy báo cáo sinh `reports/tables/metrics.xlsx` (mỗi nhóm chỉ số đặc tả 2.7 một sheet, kèm `run_id`, cấu hình, hạt giống); cần thêm gói `openpyxl` (chưa có trong venv) | **Người dùng yêu cầu 2026-11-13** | Phase 4–6 |
| A23 | Đơn vị của view q | Lợi suất **log** tích luỹ H phiên (tổng lợi suất log ngày); Σ_H = H·Σ của lợi suất log ngày (A14) | Nhất quán với `model.returns_daily` (lợi suất log) | Phase 4–5 |
| A24 | Mô hình gốc trong S_i (13) | Trung bình lịch sử lợi suất H phiên trên cùng tập huấn luyện | Đề cương (13) không chép công thức base vào đặc tả | Phase 4–5 |
| A25 | Lãi suất phi rủi ro r_f | 0 (Sharpe báo với r_f = 0) cho tới khi có nguồn lợi suất TPCP 1 năm có link | Đặc tả 2.7 yêu cầu TPCP 1 năm nhưng chưa có nguồn dữ liệu | Phase 4–6 |
| A26 | Lịch walk-forward | Huấn luyện từ 2015-01-01, kiểm tra từ 2018-01-01, cửa sổ mở rộng, huấn luyện lại mỗi 6 mốc tái cân bằng (~6 tháng với H = 20) | Giữ tổng thời gian CPU < 2 giờ (đặc tả mục 8.7) và phủ đủ các giai đoạn Phase 6 | Phase 4–5 |
| A27 | Siêu tham số B3/B4 | Trong `config/settings.yaml → models` (B3 ẩn 16; B4 ≤ 50k tham số) | Đặc tả mục 8.7: LSTM nhỏ, hypernet ≤ 50k tham số; chưa tinh chỉnh | Phase 5 |
| A28 | Giao diện demo | **Streamlit** (thay FastAPI + 7 trang HTML của đặc tả Phase 6). Trang 1: tổng quan thị trường VN30 — xu hướng theo tuần / tháng / quý (VN30-Index, VNINDEX, độ rộng, biến động, ngành, top tăng/giảm). Các trang sau: tối ưu danh mục (thiết lập, phương án + biên hiệu quả, kịch bản, khuyến nghị + lệnh + phê duyệt, backtest & đánh giá, dữ liệu & mô hình). Logic nằm trong `app/`, Streamlit chỉ gọi | **Người dùng yêu cầu 2026-11-13**; lệch đặc tả Phase 6 (`uvicorn` + 7 trang) — ghi trong báo cáo | Phase 6 |
| A29 | Tách mẫu cho mạng (B3, B4) | Theo thời gian: huấn luyện → **early stopping** (nửa đầu của phần `val_frac` cuối, theo skill/IC, `patience`) → **ước lượng ω_i, S_i** (nửa sau, không dùng để chọn gì). Không có embargo giữa các khúc ngoài đúng ràng buộc nhãn của A26 | Đặc tả Phase 5 bước 1 yêu cầu early stopping theo skill tập kiểm định; dùng chung một khúc cho cả dừng sớm lẫn S_i sẽ thổi phồng S_i | Phase 5 |
| A30 | Chi tiết cài đặt B3/B4 | Theo `reports/p5-nets.md` mục "Giả định" 1–3, 5–10 (mục 4 thay bằng A29): LSTM dùng chung mọi mã, chuẩn hoá theo σ từng mã trên dòng huấn luyện (cắt ±10); Adam, batch 256, cắt chuẩn gradient 1,0; B4: W(s) = W0 + ΔW(s) cho lớp đầu ra, σ̂ = softplus + 1e-3, float32, tất định; s_t gồm vol20, breadth20, mom60, drawdown, avg_corr60 — chỉ dữ liệu ≤ t; < 20 mẫu ước lượng → không giữ view; early stopping theo skill gộp mọi mã | Đặc tả 2.1 chỉ nêu khung; orchestrator duyệt 2026-11-13 | Phase 5 |
| A31 | Thời điểm khớp lệnh trong backtest | Quyết định dùng dữ liệu ≤ t_k, **khớp ở giá đóng cửa phiên t_k+1** (không trượt giá thêm) | Khớp ở chính giá t_k đã thấy là lạc quan (review p4-backtest #1) | Phase 4–5 |
| A32 | Rổ VN30 trong backtest | Rổ hiện hành (2026-11) cho toàn kỳ 2015 → nay; **có thiên lệch sống sót** — mọi kết quả tuyệt đối có xu hướng lạc quan, so sánh tương đối giữa chiến lược ít bị ảnh hưởng hơn | API VCI không có lịch sử thành phần (research/vci-api.md); đặc tả Phase 3 cho phép nếu ghi rõ | Phase 4–6 |
| A33 | Chuẩn so sánh TE/IR | VN30-Index giá thuần (không có bản tổng lợi suất) trong khi NAV có cổ tức tái đầu tư → IR thiên cao; ghi chú cạnh mọi bảng IR | Không có dữ liệu chỉ số tổng lợi suất | Phase 4–6 |
| A34 | Ngưỡng cờ nhảy giá (R02) | ±15% (+0,5%), bỏ 3 phiên đầu sau niêm yết | ±7% (HOSE) gắn 205 cờ giả vì nhiều mã từng ở HNX (±10%)/UPCoM (±15%), API không có lịch sử sàn; hạn chế: nhảy 7–15% trên HOSE không bị gắn cờ (`reports/p3-data.md` §3.4) | Phase 3 |
| A35 | Giá VCI | Đơn vị **đồng**, **đã điều chỉnh** cổ tức/chia tách (smoke 2026-11-13: FPT không rơi ở GDKHQ) → `adj_close = close`; `run_daily` tải lại 10 phiên chồng lấn, lệch thì tải lại cả mã | `reports/p3-data.md` §2 | Phase 3 |
| A36 | Ngành cho g_max | ICB cấp 2 của Vietcap: ngân hàng 13/30 mã là một ngành, BĐS tách khỏi dịch vụ tài chính; chỉ có ngành hiện tại | `reports/p3-data.md` §3.2 | Phase 3 |
| A37 | Vốn hoá cho w_mkt | Vốn hoá cuối quý từ 2018-03-31 (gắn ngày cuối quý — có thể sớm hơn ngày công bố, lệch nhân quả nhẹ) + ảnh chụp hôm nay kèm free-float; trước 2018-03-31 không có vốn hoá | `reports/p3-data.md` §3.3 | Phase 3–4 |
| A38 | Giai đoạn trước niêm yết | Cắt dòng giá phẳng/khối lượng 0 trước phiên đầu có ≥ 18/20 phiên khối lượng > 0 (VHM bắt đầu 2018-05-17); heuristic chưa đối chiếu ngày niêm yết HOSE | `reports/p3-data.md` §3.6 | Phase 3 |
| A39 | Giả định giao diện demo | Theo `reports/p6-ui.md` "A-UI" 1–6: ngày quyết định = ngày giá mới nhất, R01 tính theo ngày làm việc (không trừ lễ); vốn = NAV, tiền mặt = vốn − giá trị cổ phiếu (≥ 0), cổ phiếu đang giữ coi như đã về, drawdown hiện tại = 0 (R14 không kích hoạt trên UI); λ/g_max/w_max nhập tay ghi đè hồ sơ; sốc VN30: μ_BL += β·ln(1+sốc) (β hồi quy 252 phiên), sốc ngành: μ += ln(1+sốc), Σ giữ nguyên; nhận định tay: Ω_i = τΣ_ii; biên CLA vẽ chỉ với w_max | Đơn giản hoá cho demo, orchestrator duyệt 2026-11-14 | Phase 6 |
| A40 | Thực nghiệm Phase 6 không huấn luyện lại | Replay view đã lưu trong `model.views` của `baseline_20261114_0104` (B3) và `proposed_20261114_0109` (B4) cho mọi ô lưới/ablation; mạng giữ nguyên tham số huấn luyện ở cấu hình gốc (τ, w_max, phí… đổi nhưng q, Ω, S_i không đổi). H và L (cần huấn luyện lại) chưa chạy. Kết quả ô lưới ghi ở `dss.experiment_results` (run `exp_<yyyymmdd_hhmm>`), không vào `dss.backtest_metrics` | Người dùng cho phép làm nốt trong hạn; tránh job huấn luyện dài; run `exp_*` không lẫn vào báo cáo/UI backtest | Phase 6 |
| A41 | Nguồn Ω thay thế (He–Litterman, P = I) | Ω_i = τ·H·Var_i với Var_i = phương sai mẫu lợi suất log ngày của chính mã i từ `train_start` đến ngày mốc (không co Ledoit–Wolf), chỉ cho các view đã giữ; S_min lọc theo S_i đã lưu (kept ∧ S_i > S_min) | Cài đơn giản theo yêu cầu; không phải Idzorek (cần độ tin cậy do người dùng nhập) | Phase 6 |
| A42 | Chỉ số theo giai đoạn | Mỗi năm tính trên các ngày của năm cộng NAV phiên liền trước (lợi suất ngày đầu tính đủ); 2018 bắt đầu từ NAV vốn ban đầu; lần dựng danh mục đầu tách khỏi turnover/năm; chi phí chia cho NAV đầu kỳ; 2023–nay quy năm hoá theo số phiên | Chuẩn hoá cách cắt kỳ để so sánh giữa chiến lược | Phase 6 |
| A43 | Lưới độ nhạy | Một-yếu-tố-một-lúc quanh cấu hình gốc (τ 0,025, Cân bằng, w_max 20%, g_max 40%, phí 0,25%); đổi hồ sơ λ đổi cả λ lẫn g_max và giới hạn CVaR/drawdown của hồ sơ; "phí" chỉ đổi `fee_rate` (thuế bán giữ 0,1%); "bỏ ràng buộc ngành" = g_max 100%; B0–B2, B5 không chạy lại (không dùng view) | Đặc tả Phase 6; chọn gọn để vừa thời gian | Phase 6 |
| A44 | TOPSIS | 8 tiêu chí trọng số bằng nhau: lợi suất năm, Sharpe, Sortino, Calmar (lớn tốt), MDD, CVaR95, turnover/năm, chi phí/NAV đầu (nhỏ tốt); chuẩn hoá vectơ; 4 tiêu chí lợi suất–rủi ro tương quan nên thực chất được trọng số lớn hơn; kết quả nhạy với bộ tiêu chí/trọng số | Đặc tả không nêu trọng số | Phase 6 |
| A45 | Sharpe và kiểm định thống kê | Lợi suất ngày = `pct_change` của NAV, r_f = 0 (khớp bảng Sharpe r_f=0); Sharpe theo kỳ, năm hoá × √252 chỉ khi hiển thị. Moment LW chia T; bootstrap LW chia se* theo độ dài mẫu l·b; hai chuỗi ghép theo ngày | Theo `research/stats-tests.md` (mã tác giả LW không thống nhất T / T−1 / l·b) | Phase 6 |
| A46 | Độ dài khối | LW: b = ceil(b_CB Politis–White của r₁−r₂), chặn [1, 10] (không hiệu chỉnh bằng mô phỏng như bài gốc); CI Sharpe: b_SB = max(b_SB(r), b_SB(r²)) (thận trọng vì Sharpe phụ thuộc moment bậc 2; không có nguồn chuẩn) — ra b ≈ 37–59 do dao động biến động mạnh trong r² | Chi phí tính toán; đề xuất thực hành | Phase 6 |
| A47 | N cho Deflated Sharpe | N = 8 chiến lược gốc + 60 ô thực nghiệm (15 ô không phải 'base' × B3/R/B4/R_B4) của `exp_20261114_0231` = 68; V[SR] = phương sai Sharpe theo ngày giữa 68 cấu hình; coi các cấu hình độc lập nên N thô lớn hơn N hiệu dụng (các ô tương quan mạnh) → DSR thận trọng | Các ô cùng dữ liệu kiểm định; chưa ước lượng N hiệu dụng (độ nhạy: N = 8 cho SR₀ 0,215 so với 0,220 ở N = 68 — kết luận không đổi) | Phase 6 |
| A48 | Kiểm định không hiệu chỉnh đa kiểm định | 5 cặp LW do orchestrator chọn trước khi chạy kiểm định, báo p thô; seed 20261114, M = 4999, B = 5000 | Số cặp nhỏ, xác định trước | Phase 6 |
| A49 | Backtest Jev: ẩn danh và tập hiệu chỉnh | State gửi Jev bỏ ngày phiên và vốn tuyệt đối, bỏ mã cổ phiếu (tỷ trọng đang giữ → danh sách giảm dần; `top5` → chỉ tỷ trọng), chỉ gồm chế độ thị trường (vol 20 phiên, mom 60, drawdown 252 phiên, độ rộng 20 phiên, tương quan TB 60 phiên), tóm tắt view không kèm mã, chất lượng dự báo cuốn chiếu 6 mốc, chỉ số phương án; tất cả chỉ từ dữ liệu ≤ t. Tập hiệu chỉnh θ = SHADOW các mốc ≤ 2021-12-31; ngoài mẫu = từ 2022. ENFORCE chạy 2018–nay với θ hiệu chỉnh nên 2018–2021 của ENFORCE là trong mẫu | Giảm khả năng LLM nhận ra giai đoạn/mã (không loại được: chế độ thị trường là dấu vân tay); tách hiệu chỉnh khỏi đánh giá | Phase 5 |
| A50 | Nhãn ex-post của Jev | U_k = lợi suất mua-giữ H phiên sau mốc − `est_cost` (phương án khác HOLD) − (λ/2)·(phương sai lợi suất ngày trong cửa sổ × H), giá điều chỉnh. Nhãn Q_PORTFOLIO = phương án khả thi khác HOLD có U cao nhất (A15); nhãn Q_ACTION = HOLD nếu HOLD có U cao nhất, REDUCE_RISK nếu tốt nhất là MIN_VAR/CONSERVATIVE, còn lại REBALANCE (REVIEW không bao giờ đúng). Nhãn view đáng tin = tỷ lệ đúng chiều của view giữ > 50% sau H phiên; nhãn cảnh báo = HOLD sụt ≥ 5% trong H phiên. Quyết định thô của Jev: HOLD nếu Q_ACTION = HOLD, REVIEW → hệ luật, còn lại Q_PORTFOLIO. Brier đa lớp trên xác suất đã chuẩn hoá; ECE 10 bin đều theo `confidence` (thiếu → xác suất lớn nhất) | Đặc tả 2.5/2.7 chỉ nêu "lợi suất H phiên − λ/2·phương sai" và "HOLD đúng nếu lợi ích < chi phí" | Phase 5 |
| A51 | Hiệu chỉnh θ | θ_hi: lưới {0,3…0,9}, Judge chạy lại offline trên câu trả lời đã lưu, chọn regret quyết định nhỏ nhất với INCONCLUSIVE ≤ 25% (không ô nào thoả → bỏ ràng buộc, ghi rõ); hoà → gần 0,5. θ_lo, θ_alert: Brier của dự báo nhị phân hoá (= tỷ lệ sai) so với nhãn A50, lưới {0,05…0,5} và {0,2…0,8}; θ_lo ≤ θ_hi. Hỏi lại Q_PORTFOLIO khi thu hẹp chỉ mô phỏng được cho tập đã hỏi lúc SHADOW (θ_lo = 0,3) nên θ_hi được chọn với θ_lo = 0,3. Không dùng Sharpe ròng để chọn (mẫu nhỏ, đặc tả 2.5 cho phép regret/Brier theo yêu cầu người dùng). Ngưỡng ghi ở `config/jev_thresholds_calibrated.yaml`, không sửa `settings.yaml` | Mẫu ~100 mốc/chiến lược, hai chiến lược không độc lập | Phase 5 |
| A52 | Chạy Jev thật | Mỗi mốc 1 request (đủ 5 câu) cộng 1 request hỏi lại khi Q_VIEW_TRUST ≤ θ_lo; SHADOW rồi ENFORCE dùng chung cache theo hash(state, câu hỏi) nên ENFORCE chỉ gọi lại ở state khác; trần ~600 request thật tổng (CappedClient dừng backtest, không rơi lặng lẽ về hệ luật) và `JEV_BUDGET_USD`; view replay từ `model.views` của run gốc (không huấn luyện lại) | Người dùng cho phép 2026-11-14 | Phase 5 |
| A53 | Bảng `dss.experiment_results` | Tạo bằng `CREATE TABLE IF NOT EXISTS` trong `app/backtest/experiments.py`, không qua `make migrate` (thêm vào migration làm hỏng `tests/test_db.py`); DB mới chỉ có bảng sau lần chạy thực nghiệm đầu | Giữ lược đồ lõi ổn định; ghi theo review E1 | Phase 6 |
| A54 | Giai đoạn đối sánh | 2018, 2020, 2021, 2022, 2023–nay đúng danh sách đặc tả Phase 6; **2019 không báo riêng** (vẫn nằm trong toàn kỳ) | Đặc tả không liệt kê 2019 | Phase 6 |
| A55 | Huấn luyện lại có kiểm soát (`app/models/retrain.py`) | Registry `model.retrain_registry` (tạo bằng `CREATE TABLE IF NOT EXISTS`, như A53, vì `tests/test_db.py` cố định danh sách migration; trọng số pickle ở `runs/models/`, chỉ file do chính hệ thống ghi). Kích hoạt: theo lịch (≥ H phiên kể từ `data_cutoff` của champion) hoặc trôi dạt (IC/hit rate cuốn chiếu của champion trên `holdout_points` mốc đã có nhãn thực hiện (≤ as_of − H; có thể sát khúc ước lượng cuối của champion nên phát hiện thận trọng), hoặc biến động 20 phiên của trung bình ngang-mã ngoài [vol_train/band, vol_train×band]). Chấm: challenger fit tại c = as_of − H − points×step phiên, chấm cùng champion tại các mốc c<s≤as_of−H (nhãn thực hiện ≤ as_of); thăng cấp khi IC ≥ IC_champion + margin và hit ≥ hit_champion, rồi fit lại tại as_of để lưu. Ngưỡng ở `settings.yaml: retrain` | Giữ so sánh công bằng (champion chưa thấy nhãn các mốc này nhờ embargo H); IC/hit/ngưỡng là giả định, mẫu chấm nhỏ (≈4 mốc × ≤30 mã) nên kết quả nhiễu | P7 |
| A56 | Chế độ Cơ bản của giao diện | Bảng 4 câu hỏi khẩu vị, mỗi câu 3 đáp án điểm 1–3; tổng ≤ 6 → Thận trọng, ≤ 9 → Cân bằng, ≥ 10 → Tăng trưởng (hồ sơ và λ lấy từ `settings.yaml`); đèn rủi ro theo tỷ lệ biến động kỳ H của danh mục / danh mục vốn hoá thị trường (đại diện VN30, cùng Σ): ≤ 0,9 xanh, ≤ 1,1 vàng, còn lại đỏ; VaR 95% = 1,645·σ_H·NAV (chuẩn, bỏ qua kỳ vọng); thay đổi giá trị khi VN30 sốc = NAV·Σ wᵢβᵢ·sốc. Chỉ đổi cách hiển thị, khuyến nghị không đổi giữa hai chế độ | Ngưỡng và ánh xạ không có nguồn chuẩn, đặt để người mới dễ dùng | P7 |
| A57 | Bản vá retrain (blue-team p7-retrain), bổ sung A55 | Chỉ unpickle file nằm trong `runs/models/` (resolve đường dẫn) và có SHA-256 khớp cột `artifact_sha256` của registry (bản ghi cũ không có băm bị từ chối); bỏ champion có `data_cutoff` > as_of; trong `retrain` champion và challenger chấm trên cùng tập mốc ngoài mẫu (`eval_as_of`); chỉ số NaN không được thăng cấp. Riêng phát hiện trôi dạt trong `should_retrain` vẫn chấm trên các mốc có nhãn ≤ as_of − H (có thể sát cutoff của champion, như A55) | Giữ test cũ `test_drift_trigger_hit_rate`; trôi dạt chỉ là tín hiệu kích hoạt, quyết định thăng cấp vẫn qua chấm công bằng | P7 |
| A58 | Chế độ thị trường trong `reports/error_analysis.md` | Phân loại theo lợi suất và biến động VN30 60 phiên với ngưỡng ±5% (lợi suất) và 20%/năm (biến động), do `app/backtest/error_analysis.py` định nghĩa | Không có nguồn chuẩn; chỉ dùng để chia nhóm khi phân tích lỗi, không dùng trong quyết định | P7 |
| A59 | Rủi ro còn lại của huấn luyện lại (review p7 #3, #5) | (a) Băm SHA-256 và `artifact_path` cùng nằm trong DuckDB: ai ghi được DB thì thay được cả hai, nên lớp kiểm băm chỉ chống file pickle bị thay hoặc hỏng ngoài DB, không chống người có quyền ghi DB. (b) Kích hoạt trôi dạt theo biến động so `train_vol` (độ lệch chuẩn trên toàn cửa sổ huấn luyện) với biến động 20 phiên gần nhất: hai cửa sổ khác nhau nên dải `band` là ngưỡng thô | Hệ thống một người dùng, DB cục bộ; trôi dạt chỉ là tín hiệu kích hoạt, thăng cấp vẫn qua chấm ngoài mẫu (A57) | P7 |
| A60 | Độ trễ vốn hoá quý (p7-caplag) | `load_market_cap(as_of)`: dòng có ngày cuối quý (31/3, 30/6, 30/9, 31/12) chỉ khả dụng khi date + `data.market_cap_quarter_lag_days` (= 45 ngày lịch) ≤ as_of; dòng ngày khác (ảnh chụp `get_company` hằng ngày) khả dụng từ chính ngày đó. `_market_cap_rows` bỏ điểm quý MỚI NHẤT nếu marketCap bằng (sai số tương đối < 1e-9) marketCap ảnh chụp cùng lần gọi (quý cũ trùng live chỉ do giá trùng — bước giá 100 đồng, ca thật SAB 30/06/2026 — được giữ), vì API `get_market_cap_quarterly` trả quý gần nhất bằng vốn hoá hiện tại (live) gắn ngày cuối quý, và ghi log cảnh báo | 45 ngày là giả định (thời hạn công bố BCTC quý); chưa có nguồn trong `research/`, không trích văn bản pháp luật. Hệ quả: π (prior Black–Litterman) và B5 dùng vốn hoá trễ hơn so với trước | P7 Nguồn (p8, `research/disclosure-deadline.md`): Thông tư 96/2020/TT-BTC Điều 14 khoản 3 — BCTC quý 20 ngày, công ty mẹ 30 ngày, BCTC quý đã soát xét tối đa 45 ngày ⇒ 45 ngày là mức bảo thủ (chưa kiểm các văn bản sửa đổi sau). |
| A61 | Ẩn danh ngành trong state Jev (p8-small) | Với `build_state(anonymous=True)`, mọi ngành có < 2 mã trong tập mã của state (hoặc nhãn ngành chính là mã) được gộp vào nhãn "Khác" (cộng tỷ trọng); state không ẩn danh giữ nguyên | Ngành chỉ có 1 mã (vd. Công nghệ Thông tin = FPT) làm lộ danh tính mã qua `sector_weights` (reports/p6-e3-redteam.md). Đổi hash state nên cache Jev cũ không còn khớp | P8 |
| A64 | Bộ lọc view theo ý nghĩa của S_i (p8-sfilter) | Giữ view của mã i khi S_i > z_(1−α)·se(S_i) (một phía, H0: kỹ năng ≤ 0). d_t = (y_t − base)² − err_t² trên khúc ước lượng ngoài mẫu của mã; S_i = mean(d)/MSE_base; se(S_i) = √(Var_NW(d)/n)/MSE_base, Var_NW = phương sai dài hạn Newey–West (trọng số Bartlett, H−1 độ trễ) vì nhãn H phiên chồng lấn (n_eff = n·Var(d)/Var_NW; bản n_eff = n/H cho 1/30 mã giữ nên bị bỏ). α = `views.skill_alpha` = 0,10; `views.skill_filter: positive` = hành vi cũ (S_i > 0, để ablation/replay). Mã không đạt có S_i lưu = 0 (không giữ view). Dùng chung B3 và B4 qua `oos_stats` | **Thay đổi so với đề cương (S_i > 0), người dùng duyệt 2026-11-19**: S_i > 0 giữ ~56% mã trên nhiễu trắng. α = 0,10 và chọn Newey–West/Bartlett là GIẢ ĐỊNH (không nguồn trong `research/`) | P8 |
| A62 | Hiệu chỉnh xác suất (p8-calib, `app/dss/decision/calibration.py`) | (a) Hướng view: p = Φ(q/√ω) → chọn giữa nhiệt độ T (p' = Φ(q/(T√ω))) và co về 0,5 (p' = 0,5 + α(p − 0,5)) theo log loss trên view giữ ≤ 2021-12-31; chỉ báo cáo (`log_loss_dir_cal` ngoài mẫu trong `final_results`), KHÔNG đổi cách Black–Litterman dùng ω. (b) Jev đa lớp (Q_PORTFOLIO, Q_ACTION riêng): p' ∝ (p + ε)^(1/T) trên các lớp hợp lệ, ε ∈ lưới {1e-4…100}, T ∈ [0,01; 20] cực tiểu log loss trên SHADOW trong mẫu (≤ CAL_END, đã purge, gộp hai chiến lược). `run_jev_backtest.py --stage calibrate` ghi khoá `prob_calibration` vào `config/jev_thresholds_calibrated.yaml` và tune θ trên xác suất đã hiệu chỉnh; Judge (nếu ngưỡng có `prob_calibration`) thay `confidence` của Q_ACTION/Q_PORTFOLIO bằng p'[lựa chọn] trước khi so θ_hi — Q_VIEW_TRUST/Q_ALERT (noul) không đổi; không có khoá → hành vi cũ. Hiệu chỉnh chỉ đổi xác suất dùng so ngưỡng, Jev vẫn không tạo tỷ trọng, lỗi vẫn → JEV_UNAVAILABLE | Log loss thô của view (0,728/0,767 > ln 2) và Jev (p = 0 cho ~32% mốc) cho thấy quá tự tin; ~100 mốc có nhãn nên tham số nhiễu; T lớn ở Q_ACTION (~11) nghĩa là hiệu chỉnh gần như về đều, tức Q_ACTION của Jev không có thông tin vượt mốc | P8 |
| A63 | Rổ VN30 lịch sử cho backtest (p8-history, giảm thiên lệch sống sót A32) | `config/vn30_history.csv` chép từ `research/vn30-history.md` (báo chí trích công bố HOSE, link từng dòng; chưa đọc công bố gốc hsx.vn). `scripts/load_vn30_history.py` suy ngược từ rổ hiện hành (`market.vn30_membership`, valid_to IS NULL) qua các thay đổi → 15 đoạn (mỗi đoạn kiểm đúng 30 mã) ghi vào `market.vn30_membership_hist` (tạo bằng `CREATE TABLE IF NOT EXISTS`, không migration; `market.vn30_membership` không đổi). `backtest.universe: historical` dùng rổ hiệu lực tại mốc t; mã ra rổ rời `allowed` nên bán ở mốc kế tiếp qua cơ chế non_members sẵn có (T+2 vẫn áp dụng). `current` (mặc định) chỉ giữ cột thuộc rổ hiện hành, nên mã cựu thành viên đã tải không làm đổi run cũ. Giá/vốn hoá/ngành 24 mã cựu thành viên tải từ VCI cùng chuẩn hoá `full`; ROS đã huỷ niêm yết (dữ liệu đến 2022-08-11) | CHƯA XÁC MINH: kỳ 1/2018 (nên đoạn 24/07/2017–22/07/2018 chỉ là SUY RA, cờ `unverified`); kỳ 1/2026 (chỉ tin dự báo ACBS, hiệu lực dự kiến 02/02/2026); ngày hiệu lực DGC → BSR (GIẢ ĐỊNH `assumed_date` = 2026-02-02, cận dưới của khoảng "sau 02/2026, trước 08/2026"); kỳ quý 10/2025, 4/2026, 10/2026 (không rõ có thay đổi). Hai đoạn 2026 gắn `unverified`; mọi đoạn trước đó là suy ngược nên đúng khi không còn thay đổi bất thường nào chưa biết. Kết quả `historical` trước 23/07/2018 phải ghi chú là rổ suy ra | P8 |
| A65 | Rổ backtest của cấu hình chính (p8) | `config/settings.yaml` giữ `backtest.universe: current` (test và DB tạm không có rổ lịch sử); biến môi trường `DSS_UNIVERSE` (`current`/`historical`) chỉ ghi đè khoá này; `Makefile` đặt `UNIVERSE ?= historical` cho mọi job dài ⇒ kết quả chính p8 (`make all`, stamp Jev `p8`) dùng rổ VN30 lịch sử (A63); bộ rổ hiện hành = stamp 20261119 để đối chiếu | Giảm thiên lệch sống sót mà không phá bộ test | P8 |
| A66 | Ngưỡng cảnh báo lệch tỷ trọng ở trang Theo dõi danh mục (p8-monitor, `app/ui/monitor.py`) | Cảnh báo (mức "lech") khi \|tỷ trọng hiện tại − tỷ trọng mục tiêu của khuyến nghị gần nhất\| > 5 điểm phần trăm (`DRIFT_THRESHOLD = 0.05`); vượt w_max (mỗi mã) hoặc g_max (mỗi ngành) của Thiết lập là mức "tran" (đèn Đỏ). Tiền mặt = vốn − Σ số cổ phiếu × giá đóng cửa ngày khuyến nghị (hoặc ngày dữ liệu mới nhất nếu chưa có khuyến nghị); NAV = tiền mặt + Σ số cổ phiếu × giá hiện tại | 5 điểm là GIẢ ĐỊNH (không nguồn trong `research/`), chọn để cảnh báo trước khi lệch bằng một phần tư w_max; chỉ hiển thị, không tạo lệnh, không đổi quyết định | P8 |
| A67 | Few-shot mốc tương tự cho Jev (p9-fewshot, bộ câu hỏi `v2.yaml`, `app/dss/monitoring/analogs.py`) | State v2 thêm khoá `analogs`: k = 3 mốc quá khứ gần nhất (khoảng cách Euclid trên 6 đặc trưng chuẩn hoá theo các mốc đã có nhãn: vol20 VN30, mom60, drawdown 252, độ rộng, tương quan TB, độ phân tán lợi suất 20 phiên giữa các mã; đặc trưng thiếu → z = 0), mỗi ví dụ = đặc trưng làm tròn + phương án Q_PORTFOLIO tốt nhất ex-post (nhãn `jev_eval.make_labels`, A50) + khoảng cách. Chỉ mốc có t_mốc + H ≤ t (giá ≤ t; phương án đọc từ `model.candidates` của chính run, mốc quá khứ). Chọn bộ câu hỏi bằng `jev_settings(questions_version=…)` / cờ `--questions`, không đổi `settings.yaml`; v1 không đổi hash. Hướng dẫn trong `v2.yaml` cho phép phân bố xác suất rộng khi không chắc | k = 3, 6 đặc trưng và khoảng cách Euclid là lựa chọn của người làm, chưa tune; ví dụ đầu run ít (0–2 mốc); ví dụ mới nói "phương án nào thắng ex-post" chứ không bảo đảm tốt cho mốc hiện tại | p9-fewshot |
| A68 | Dải không giao dịch (p9-band, `orders.make_orders`) | `portfolio.no_trade_band` (mặc định 0 = tắt, hành vi cũ): chỉ đặt lệnh cho mã có \|w_đích − w_hiện tại\| > band; ½Σ\|Δw\| ≤ band → không giao dịch cả mốc; mã ngoài VN30/cờ chất lượng xấu đang giữ luôn bán. Danh mục sau lệnh vi phạm luật cứng (R02–R06, hold) hoặc tiền mặt âm → giao dịch đầy đủ như cũ (sự kiện `BAND`). Band chọn theo Sharpe trong mẫu ≤ 2021-12-31 trên lưới {0; 1; 2; 3; 5; 7,5; 10; 15}% (hoà → nhỏ hơn); `reports/band_report.md` | Giảm turnover/phí; nếu band chọn chạm biên lưới thì tối ưu có thể nằm xa hơn; kết quả ngoài mẫu từ MỘT lần chia mẫu, p theo LW bootstrap  `tests/test_band.py`, `reports/band_report.md` |
| A69 | Hệ quả và giới hạn của các thay đổi p8 (review p8 #2, #5) | (a) `views.skill_filter` mặc định `significant` (A64) và rổ lịch sử (A63/A65) làm đổi MỌI kết quả B3/B4/R/R_B4/J so với bộ 20261119 (rổ hiện hành, S_i > 0); bộ cũ giữ trong DB để đối chiếu, tái tạo bằng `make all UNIVERSE=current` + `views.skill_filter: positive`. (b) Gộp ngành < 2 mã (A61) đổi hash state ẩn danh nên cache Jev cũ không dùng lại. (c) `valid_from` của rổ lịch sử là ngày hiệu lực theo tin báo chí trích HOSE (`research/vn30-history.md`), chưa đối chiếu văn bản gốc hsx.vn | Minh bạch khi so sánh giữa các phase | P8 |
| A70 | Module kịch bản/what-if và theo dõi (p10, `app/ui/scenario.py`, trang 4 và 8) | (a) Stress lịch sử: với mỗi giai đoạn của `analysis.REGIMES`, tự tìm đợt sụt giảm lớn nhất của VN30-Index (đỉnh → đáy) từ dữ liệu; μ kỳ H = trung bình lợi suất log ngày của đợt × H, Σ = hiệp phương sai ngày co Ledoit–Wolf × H; mã có giá < 80% số phiên của đợt được ước bằng β_i × lợi suất VN30, phương sai riêng ≥ Σ_ii gốc. (b) Sốc kết hợp cộng dồn theo log; sốc Σ: độ lệch chuẩn × hệ số, tương quan C' = (1−ρ)C + ρJ (giữ nửa xác định dương). (c) VaR/CVaR 95% tham số theo phân phối chuẩn của lợi suất danh mục kỳ H (có trừ kỳ vọng); khác VaR ở chế độ Cơ bản/trang 5 (`basic.var_vnd`, bỏ kỳ vọng). (d) Monte Carlo: lợi suất log chuẩn hoặc Student-t đa biến (μ, Σ), lãi/lỗ = NAV·Σ w_i(e^{r_i}−1), hạt giống cố định 20261125. (e) What-if dùng cùng kiểm tra đầu vào với trang Thiết lập (`check_setup`). (f) Trang 8: ngưỡng cắt lỗ mặc định 10%/mã, chốt lời tắt; lịch sử NAV trong phiên lưu ở session_state (tối đa 500 điểm, mất khi đóng trình duyệt); biểu đồ 60 phiên giữ nguyên số cổ phiếu hiện tại | Mọi tham số (ngưỡng, phân phối, 80%, hạt giống) là GIẢ ĐỊNH để minh hoạ; kịch bản là mô phỏng, không phải dự báo; không ghi DB, không gọi Jev | p10 |
| A71 | Chế độ thị trường cho bảng so sánh giữa kỳ (`app/backtest/midterm.py`, `reports/midterm_report.md`) | Ngày t của VN30-Index: lợi suất 60 phiên close_t/close_{t−60} − 1 > +5% = Tăng, < −5% = Giảm, còn lại Đi ngang; biến động 20 phiên (độ lệch chuẩn lợi suất ngày × √252) > trung vị MỞ RỘNG của chính chuỗi đó đến t = Cao, ngược lại Thấp. Lợi suất ngày t của chiến lược nhận nhãn của phiên chỉ số liền trước t. Phân rã trong/ngoài mẫu tại 2021-12-31/2022-01-01 (như A68). Độ nhạy phí hậu kiểm r'_t = r_t + (1 − k)·cost_t/NAV_{t−1} là xấp xỉ (giữ nguyên lệnh, lô, quyết định). Bootstrap Sharpe: stationary bootstrap khối TB 20 phiên, 2.000 lần, chung chỉ số giữa các chiến lược | Ngưỡng ±5%/60 phiên và trung vị vol là quy ước mô tả, không có nguồn chuẩn; chỉ dùng để phân tích hậu kiểm, không vào quyết định | Giữa kỳ |
| A72 | Tinh chỉnh siêu tham số sơ bộ (p9-hparam, `app/models/hparam.py`, `scripts/run_hparam_probe.py`) | Giao thức lồng: chọn chỉ trên dữ liệu ≤ 2021-12-31, chấm trên ≥ 2022-01-01. (A) Mức dự báo: lưới B3 hidden {8, 16, 32} × lr {0,003; 0,01} × L {40, 60, 120} (18 cấu hình), B4 hidden {8, 16} × emb_dim {2, 4} × lr {0,001; 0,003} (8; hyper_hidden 16). Huấn luyện lại tại mốc thưa: 4 mốc 2019–2021, nhãn H = 20 kết thúc ≤ 2021-12-31 (purge), và 3 mốc 2022–2026; các mốc cách nhau ≥ H; mỗi fit dùng embargo/3 khúc của `views.py`, seed 42. Chọn theo IC Spearman trung bình trên mốc trong mẫu (hoà thì lấy cấu hình xuất hiện trước), chấm trên μ thô (không qua bộ lọc S_i). Rút gọn vì ngân sách CPU: huấn luyện trên 750 phiên cuối ≤ t, epochs ≤ 8, patience 3 (cấu hình chính: cửa sổ mở rộng, 30, 5). (B) Mức danh mục: replay view B3 của `baseline_20261119_2055` trên lưới τ {0,01; 0,025; 0,05; 0,1} × hồ sơ λ {Thận trọng, Cân bằng, Tăng trưởng} cho B3 và R, g_max 0,40; chọn ô có Sharpe trong mẫu lớn nhất, so với mặc định (τ 0,025, Cân bằng) bằng LW bootstrap ngoài mẫu (M = 4999, seed 20261125) | Kết quả `reports/hparam_report.md` (run `hparam_20261125_1209`): cấu hình chọn kém mặc định ngoài mẫu ở cả 4 bài, không hiệu nào có ý nghĩa ⇒ **giữ mặc định**, `config/settings.yaml` không đổi. Lưới, ngưỡng mốc và các phép rút gọn là lựa chọn của người làm (GIẢ ĐỊNH); chỉ một lần chia mẫu, chưa hiệu chỉnh kiểm định bội; xấp xỉ rút gọn có thể xếp hạng cấu hình khác cấu hình chính | p9-hparam |
| A73 | Dữ liệu trong phiên và lịch tự động (p10, `app/data/intraday_store.py`, `scripts/intraday_collector.py`, `scripts/windows/register_tasks.ps1`) | Bộ thu thập lấy bảng giá VCI nhóm VN30 (endpoint không có tài liệu chính thức, A66/p8-monitor) mỗi 15 giây trong 9:00–11:30 và 13:00–14:45 thứ Hai–Sáu (không biết ngày lễ), ghi SQLite WAL `intraday.sqlite` cạnh file DuckDB (tách khỏi DuckDB vì DuckDB khoá file khi có tiến trình ghi). Trang 8 dùng giá kho nếu lần lấy gần nhất đủ mọi mã đang giữ và không cũ hơn 120 giây, nếu không gọi VCI trực tiếp, cuối cùng là giá đóng cửa DuckDB. Thời điểm là giờ lấy (snapshot không có giờ khớp). Task Scheduler: bộ thu thập 08:55, `run_daily --check-retrain` 15:30 (`default_end` chỉ lấy nến đã đóng sau 15:15) | Chu kỳ 15 giây, ngưỡng 120 giây, giờ phiên là GIẢ ĐỊNH/quy ước HOSE chưa đối chiếu văn bản; dữ liệu trong phiên chỉ phục vụ theo dõi/cảnh báo, không vào khuyến nghị (H = 20 phiên). (p11, 26/11) Hai tác vụ chạy ẩn qua `conhost.exe --headless`: bản cũ mở cửa sổ cmd, cửa sổ bị đóng lúc 10:06:31 ngày 26/11 (mã thoát 0xC000013A) nên kho giá trong phiên trống từ 10:06 đến khi khởi động lại 11:56 | p10 |
| A74 | Huấn luyện trước song song trong backtest (p10, `app/backtest/prefit.py`, `run_backtest(prefit_workers=…)`, `scripts/run_backtest.py --workers N`) | Các lần fit ở mốc k % retrain_every = 0 chạy song song trên N tiến trình (spawn), mỗi tiến trình BLAS 1 luồng (đặt OPENBLAS/OMP/MKL_NUM_THREADS = 1 trước khi con nạp numpy, tránh cạn bộ nhớ commit trên Windows); mô hình dùng torch tối đa 6 tiến trình. Tập cột đoán trước = mã có giá ngày mốc, thêm phương án ∪ mã không có giá nhưng từng có giá từ test_start (kẹt trong danh mục, vd. ROS). Mô hình chỉ được dùng khi khoá (tên, ngày, tuple cột) khớp CHÍNH XÁC `universe` thật, nếu không fit tại chỗ; số lần dùng/không dùng ghi `dss.runs.config["prefit"]`. Kiểm thật 2026-11-25 (bản sao DB, baseline rổ lịch sử): NAV, phí, turnover trùng tuyệt đối bản tuần tự trên 13.314 dòng; `model.views.omega` lệch 1 ulp (tương đối 1,7e-16) ở 6/5.957 dòng (REE, mốc fit 2018-06-29) do thứ tự cộng dồn của numpy phụ thuộc căn chỉnh bộ nhớ — không đổi quyết định | Mặc định `--workers 1` (hành vi cũ); số tiến trình và giới hạn torch là GIẢ ĐỊNH theo máy thử (24 lõi logic, 31 GB RAM) | p10 |
| A75 | Ablation chính sách hệ luật (p10, `app/backtest/rule_ablation.py`, `scripts/run_rule_ablation.py`) | Mỗi biến thể bỏ cảnh báo mềm của một nhóm luật (R10, R12, R13, R14, R12+R14, mọi luật mềm) khỏi đầu vào `rule_decision` qua bao `jev_gate.rule_decision`; luật cứng R01–R09, lô 100, T+2, phí giữ nguyên. Replay view đã lưu của run baseline_*/proposed_* mới nhất trên bản sao DB tạm (xoá khi xong). Trong/ngoài mẫu tách tại 2022-01-01; LW bootstrap M = 4999, seed 20261125, không hiệu chỉnh đa kiểm định | Biến thể tốt nhất theo Sharpe toàn kỳ là chọn trên dữ liệu đánh giá: chỉ để giải thích nguồn gốc chênh lệch R so với B3, không dùng chọn cấu hình | p10 |
| A77 | Ràng buộc khớp lệnh thực tế (p10, `app/backtest/execution.py`, `backtest.execution` trong settings, `scripts/run_execution_compare.py`) | Mặc định TẮT (khớp giá đóng cửa phiên sau như A31, kết quả cũ không đổi từng bit — có test). Khi bật: lợi suất phiên khớp (giá điều chỉnh) ≥ +6,7% → coi chạm trần, lệnh mua không khớp; ≤ −6,7% → chạm sàn, lệnh bán không khớp; mỗi lệnh ≤ 10% khối lượng TB 20 phiên trước (làm tròn xuống lô 100; < 1 lô → bỏ); trượt giá s = 5 bps + σ20·√(cổ phiếu/ADV20), mua p(1+s), bán p(1−s), phần trượt cộng vào chi phí. ADV, σ chỉ dùng phiên trước phiên khớp | Ngưỡng 6,7% (HOSE ±7%, làm tròn bước giá), 10% ADV, 5 bps và dạng căn bậc hai của tác động giá là GIẢ ĐỊNH, không hiệu chỉnh trên dữ liệu khớp lệnh thật; dùng giá điều chỉnh nên ngày chia cổ tức không bị nhận là sàn nhưng biên độ thật tính trên giá tham chiếu chưa điều chỉnh | p10 |
| A78 | Bộ chọn phương án không dùng LLM (p10, `app/backtest/selector.py`, `scripts/run_selector.py`) | Thay câu trả lời Jev bằng bầu chọn của k mốc quá khứ tương tự (6 đặc trưng chế độ thị trường của A67, khoảng cách Euclid trên z-score; nhãn = phương án tốt nhất ex-post theo `jev_eval.make_labels`, chỉ mốc có t_mốc + H ≤ t). Chỉ bầu trong tập đã qua luật cứng; độ tin cậy = tỷ lệ phiếu; Q_VIEW_TRUST 0,5, Q_ALERT 0, Q_RISK trung tính. Judge, luật cứng, lệnh, phí không đổi; θ_hi = 0,5 của settings (không áp hiệu chỉnh xác suất p8). k ∈ {3, 5, 9} chọn theo Sharpe trong mẫu < 2022-01-01 | Tập k nhỏ và một lần chia mẫu; nhãn ex-post phụ thuộc λ hồ sơ Cân bằng | p10 |
| A76 | Probe mô hình dự báo v2 (p10 mục 4, `app/models/views_v2.py`, `app/models/probe_v2.py`, `scripts/run_model_v2_probe.py`) | Biến thể: (a) nhãn = hạng chéo của lợi suất log H phiên tới tại cùng ngày, đổi về ((hạng − 0,5)/n − 0,5)·√12, bỏ ngày < 5 mã; view tương đối đổi sang q = TB nhãn huấn luyện + κ·điểm, κ = sd(nhãn trừ TB chéo)·max(IC, 0,02)/sd(điểm) trên khúc early stopping (quy tắc "α = IC × σ × điểm"; sàn 0,02 để không đảo dấu); (b) 5 đặc trưng/mã/ngày, cửa sổ cuộn 20 phiên kết thúc ở t: r_t, độ lệch chuẩn 20 phiên, log(1+V_t) − log(1+TB 20 phiên V) (khối lượng `market.prices_daily.volume`, nạp qua `load_panel(as_of, "volume")` nếu không truyền), r_t − lợi suất log VN30, tổng 20 phiên; chuẩn hoá gộp theo đặc trưng trên khúc huấn luyện, L = 20 (L = 60 cho biến thể chỉ ret); (c) AdamW weight decay 0,05 + dropout 0,2 + trung bình 5 seed (42..46), đặt trước, không tinh chỉnh; LSTM torch hidden 16, lr 0,003, lô 256, epochs ≤ 20, patience 3 (rút gọn vì ngân sách CPU), early stopping theo IC Spearman TB theo ngày trên khúc ES; ridge đóng trên 5 đặc trưng tại t, α ∈ {0,01; 0,1; 1; 10; 100}·n chọn theo IC khúc ES; tín hiệu mom20, rev20 = −mom20, rev5. Giao thức: 10 mốc thưa trong mẫu (2017-08..2021-12, nhãn ≤ 2021-12-31) + 10 ngoài mẫu (≥ 2022-01-01) cho mọi biến thể, thêm mốc dày cách H (54 + 59) cho biến thể rẻ; cửa sổ mở rộng; chọn theo IC TB theo mốc trong mẫu; t của IC = TB/(sd/√n) (mốc cách ≥ H nên coi độc lập) kèm Newey–West 1 trễ | Ngân sách ~40 phút CPU; mốc cách ≥ H để nhãn không chồng lấn; κ chỉ ảnh hưởng mức q (log loss, hit tuyệt đối), không ảnh hưởng IC/tercile/hit tương đối. Kết quả run `modelv2_20261125_1737`: biến thể chọn `ab_rank_feat` không hơn B3 mặc định ngoài mẫu (hiệu IC −0,021, t −0,44) ⇒ không đổi mô hình mặc định | p10 (`reports/model_v2_report.md`) |

## A79 — Jev qua API chat của OpenRouter (2026-11-25)
- Decisions API (`/api/alpha/decisions`, `typesafe/jev-1.14`) không còn phục vụ; OpenRouter chỉ còn liệt kê `typesafe/jev-router`
  (router tự chọn mô hình/mức suy luận, không ghim phiên bản, giá thay đổi theo yêu cầu). `jev.api: chat` gọi
  `/api/v1/chat/completions` với `response_format` JSON schema strict sinh từ bộ câu hỏi v1 (`answer_schema`); phản hồi được quy về
  dạng Decisions nên Judge, 14 luật, cache, ngân sách A17 và kiểm tra lộ khoá không đổi. Mô hình thật mà router chọn được lưu ở
  `dss.jev_calls.model_version` mỗi lần gọi.
- Câu `noul`/`score` được yêu cầu trả số trong [0, 1] (score: 0 = mức đầu, 1 = mức cuối của criteria); `choice` bắt buộc có
  `confidence` và `probabilities` (schema strict).
- Ngưỡng θ và hiệu chỉnh xác suất đã fit trên jev-1.14 (p6–p8) chưa được kiểm lại cho jev-router: phải chạy SHADOW và hiệu chỉnh lại
  trước khi dùng ENFORCE; số liệu Jev cũ trong báo cáo vẫn là của jev-1.14.
- Kiểm tra 2026-11-25: với khoá hiện có, mọi POST (Decisions lẫn chat, kể cả yêu cầu tối giản) trả HTTP 400 "Request path cannot be
  relayed", trong khi GET `/api/v1/key` 200 và POST không khoá trả 401 bình thường → lỗi gắn với khoá/tài khoản, không phải mã nguồn.
  Test định dạng cũ chạy với `DSS_JEV_API=decisions` (tests/conftest.py).

## A80 — Bộ chọn học có giám sát làm mốc đối chiếu cho Jev (2026-11-25)
- Đặc trưng = 6 đặc trưng chế độ thị trường (A67) + tỷ lệ view hợp lệ + tỷ lệ đúng chiều và S_i trung bình gần đây (cùng khối thông tin
  Jev nhận trong state, không gồm ngày/mã). Nhãn = phương án khả thi (gồm HOLD) có độ hữu dụng thực hiện lớn nhất trong H phiên sau mốc
  (`jev_eval.realized_utilities`, λ hồ sơ Cân bằng), chỉ dùng khi i_m + H ≤ i.
- Huấn luyện lại tại mỗi mốc trên mọi mốc đã có nhãn, tối thiểu 15 mốc và ≥ 2 lớp; trước đó tin cậy 0 → hệ luật. Độ tin cậy gửi Judge
  = xác suất dự đoán chuẩn hoá trên tập đã qua luật cứng (chưa hiệu chỉnh), θ giữ nguyên.
- 3 biến thể đặt trước, không tinh chỉnh thêm: logistic C ∈ {0,1; 1} (điền trung vị + chuẩn hoá), cây tăng cường histogram độ sâu 2,
  60 vòng, lá ≥ 5, seed 42. Chọn theo Sharpe trong mẫu < 2022 riêng từng nhánh; báo cáo ngoài mẫu.
- (Bổ sung 26/11) Biến thể MLP (điền trung vị + chuẩn hoá, 1 lớp ẩn 16 nút ReLU, L2 alpha = 1, lbfgs ≤ 2000 vòng, seed 42) thêm SAU khi
  đã có kết quả 3 biến thể trên, nên chạy cùng và báo cáo riêng, không đưa vào phép chọn trong mẫu (tránh chọn sau khi xem kết quả).

## A81 — Dự báo B4 nhanh và dự báo trong phiên (2026-11-25)
- `market_state(..., rows=[p])` chỉ tính tương quan trung bình 60 phiên tại dòng cần dùng; mỗi dòng chỉ phụ thuộc cửa sổ của nó nên
  giá trị trùng từng bit bản đầy đủ (kiểm bằng test và trên dữ liệu thật ngày 25/11/2026). `predict` dùng cách này; `fit` giữ nguyên.
- Dự báo trong phiên (trang Theo dõi, bật bằng công tắc): ghép phiên tạm = ln(giá khớp hiện tại / đóng cửa gần nhất) cho mọi mã (chưa
  khớp → 0) và VN30-Index hiện tại vào cuối chuỗi, rồi gọi `predict` của B4 đã huấn luyện một lần trên dữ liệu ≤ ngày cuối trong CSDL;
  không huấn luyện lại. Đây là ước tính tạm thời: mô hình học trên lợi suất cả ngày, giá trong phiên chưa trọn ngày, và ngày giao dịch
  không hưởng quyền có thể làm lệch so với giá điều chỉnh. Khuyến nghị chính thức vẫn chốt theo giá đóng cửa.
- Độ trễ đo trên máy phát triển (CPU), làm nóng 1 lần, p50/p95 (`reports/latency_report.md`); không gồm thời gian lấy giá qua mạng.
- (A81, bổ sung 26/11) 9:00–9:15 là phiên khớp lệnh định kỳ mở cửa (ATO) của HOSE: giá bảng giá trong khung này là giá dự kiến khớp,
  dao động mạnh (26/11 lúc 09:00:16 FPT 43.500 so với 46.050 lúc 09:00:00, về 46.000 lúc 09:01:06). Trang Theo dõi ghi chú khi dữ
  liệu/dự báo trong phiên rơi vào khung này; không lọc bỏ điểm nào.

## A82 — Ghim mô hình cho Jev qua API chat (2026-11-26)
- Thử SHADOW 3 mốc đầu 2018 với `typesafe/jev-router` (stamp `p11t`, 9 lần gọi, 0,1797 USD): router trả lời câu hỏi chính bằng
  `google/gemini-4-hydrogen` (0,026–0,033 USD/lần, 16–25 s) và câu hỏi lại bằng `deepseek/deepseek-v4.1-flash-1017` (0,0006–0,0009 USD)
  ⇒ trộn hai mô hình trong cùng một run (không tái lập được, trái đặc tả 0.7 "ghim phiên bản") và ước ~8 USD cho SHADOW toàn kỳ, vượt
  hạn mức khoá (5 USD).
- Vì vậy `jev.model` = `deepseek/deepseek-v4.1-flash-1017`: bản có ngày (ghim) do chính jev-router chọn ở smoke 26/11, hỗ trợ
  structured output; giá niêm yết OpenRouter 26/11: 0,30 USD / 1 triệu token vào, 1,20 USD / 1 triệu token ra. Thử lại 3 mốc (stamp
  `p11t2`): 10 lần gọi, 0 lỗi, 0,0246 USD (~0,0025 USD/lần), NAV SHADOW trùng run gốc (sai số 0).
- Hệ quả: kết quả Jev p11 là của mô hình này, không so trực tiếp được với jev-1.14 (p6–p8); khoá cache gồm tên mô hình nên không dùng
  lại câu trả lời cũ. Hai run thử `jevS_p11t_*`, `jevS_p11t2_*` giữ trong DB để kiểm toán chi phí, không dùng trong báo cáo.
- `jev.timeout_s` 30 → 120 s: mô hình suy luận có lần mất > 30 s (smoke 32,6 s); hết giờ rồi gọi lại có thể bị tính tiền hai lần.

## A83 — Trợ lý hỏi đáp (trang 9, 2026-11-26)
- Mô hình `anthropic/claude-haiku-5.5` qua OpenRouter API chat có gọi công cụ (`assistant` trong settings), vì dự án chỉ có khoá
  OpenRouter (A21 bỏ khoá Anthropic). Giá niêm yết OpenRouter 26/11: 0,10 / 0,50 USD mỗi 1 triệu token vào / ra; `reasoning.effort`
  = low; tối đa 6 lần gọi mô hình mỗi câu hỏi, 8 lượt hội thoại trước, 1.200 token ra.
- Trợ lý chỉ có 9 công cụ ĐỌC (trạng thái dữ liệu, thiết lập, khuyến nghị, phương án, thị trường, mã, backtest, luật, thuật ngữ).
  Khuyến nghị tính đúng chuỗi bước của `decide_session` (phương án → luật cứng → hệ luật, Jev OFF) nhưng không ghi DB; trợ lý không có
  cách nào đổi tỷ trọng, đặt lệnh hay phê duyệt. Lời nhắc hệ thống buộc chỉ dùng số từ công cụ; số trong câu trả lời không tìm thấy
  trong kết quả công cụ được liệt kê cho người dùng (kiểm theo chuỗi, bỏ số nguyên ≤ 2 chữ số). Nhận xét so sánh bằng lời ("cao
  nhất", "kém hơn") không được kiểm tự động.
- Ngân sách: tổng `usage.cost` trong `dss.assistant_calls` < `ASSISTANT_BUDGET_USD` (không đặt → 0,5 USD); thiếu `usage.cost` → ước
  theo giá niêm yết, đánh dấu `cost_estimated`. Bảng lưu câu hỏi, câu trả lời, tên công cụ đã gọi, token, chi phí (không lưu khoá).
- Không có khoá / hết ngân sách / lỗi mạng: 5 câu hỏi nhanh có câu trả lời mẫu sinh trực tiếp từ công cụ, không dùng mô hình ngôn ngữ.
- Thử thật 26/11 (bản sao DB 25/11, 4 câu hỏi): 3,6–5,0 s, 0,0006–0,0010 USD mỗi câu, không có số nào ngoài dữ liệu công cụ; câu "mua
  50% HPG" bị từ chối và hướng về trang Thiết lập.
- Bổ sung 26/11 tối (thử thật trên demo cổng 8599, 2 câu, 7,6–9,7 s, 0,0008–0,0010 USD mỗi câu) phát hiện 3 lỗi và đã sửa:
  (a) công cụ khuyến nghị gửi cảnh báo mềm của MỌI phương án không kèm tên phương án, nên mô hình nói cảnh báo CVaR 9,5% của phương án
  Thận trọng là của danh mục đang giữ → `split_warnings` tách `canh_bao_nhe` (danh mục được chọn hoặc cả phiên) và
  `canh_bao_phuong_an_khac` (ghi tên phương án);
  (b) kiểm số chỉ so với kết quả công cụ của câu hiện tại, nên câu thứ hai nhắc lại tỷ trọng đã tra ở câu đầu bị báo "không có trong dữ
  liệu" → kết quả công cụ các lượt trước trong cùng hội thoại (tối đa 30, xoá cùng "Xoá hội thoại") cũng được tính là nguồn;
  (c) công cụ trạng thái dữ liệu trả số DÒNG giá cả lịch sử bị gắn cờ dưới tên `co_chat_luong`, mô hình đọc thành "4 mã đang có cờ" →
  đổi tên khoá, thêm danh sách mã bị gắn cờ ở phiên mới nhất; công cụ thiết lập thêm tỷ trọng từng mã và tiền mặt (trước đó mô hình tự
  chia nên số bị đánh dấu). Sau khi sửa, hỏi lại 2 câu: cảnh báo gán đúng phương án, không còn số nào bị đánh dấu.

## A84 — Bản demo công khai qua Cloudflare Quick Tunnel (2026-11-26)
- `scripts/windows/public_demo.ps1` do NGƯỜI DÙNG tự chạy (mở máy ra Internet qua link ngẫu nhiên `*.trycloudflare.com`, không cần tài
  khoản; ai có link đều vào được; Ctrl+C tắt cả đường hầm lẫn Streamlit). Chọn cách này thay cho Hugging Face Spaces vì hạn nộp: không
  cần đóng gói DB 126 MB, dữ liệu và bộ thu thập trong phiên dùng nguyên như máy phát triển; đổi lại app chỉ sống khi máy bật và
  chạy script.
- Cách ly: chạy trên bản sao DB trong %TEMP% (nút chạy/phê duyệt khuyến nghị của khách không ghi DB thật); `JEV_BUDGET_USD=0` (Jev không
  gọi được dù ai bật); `ASSISTANT_BUDGET_USD` mặc định 0,3 USD tính trên bản sao (hết thì trợ lý chỉ dùng câu trả lời mẫu);
  `-NoAssistantKey` bỏ hẳn khoá. Không có đăng nhập: không đưa dữ liệu cá nhân thật vào bản demo công khai.
- Đã kiểm trên máy (chế độ `-NoTunnel`, 26/11): Streamlit lên ở cổng 8600, 9/9 trang mở không có lỗi. Phần đường hầm chưa chạy thử
  (chờ người dùng cài cloudflared và tự bật).

## A85 — "Hỏi Jev (tham khảo)" trên trang Khuyến nghị (2026-11-26, người dùng đồng ý)
- Chế độ Chuyên gia, sau khi đã chạy khuyến nghị: nút gọi Jev THẬT một lượt (`app/ui/jev_live.py`) cho đúng tình huống của người dùng,
  theo chuỗi DSS-Jev ENFORCE của backtest (`run_gate`, mode ENFORCE, θ + hiệu chỉnh xác suất từ `config/jev_thresholds_calibrated.yaml`).
  Hiện câu trả lời, xác suất, kết luận Judge và phương án "nếu áp dụng Jev". Khuyến nghị chính thức vẫn của hệ luật (Jev OFF);
  không ghi `dss.decisions`/`orders`/`model.candidates`/`runs`, chỉ `dss.jev_calls` (run_id `uijev_<ngày>_<mã>`) để tính ngân sách.
- State ẩn danh (A49) như lúc hiệu chỉnh để θ đã fit còn hợp lệ. Khác backtest: không có `forecast_quality` (cần chuỗi view lịch sử
  theo mốc) và `pnl_since_rebalance` = 0 ⇒ câu trả lời live không so trực tiếp từng mốc với SHADOW.
- Nút chỉ hiện khi có khoá và tổng chi Jev < `JEV_BUDGET_USD`; bản demo công khai đặt 0 nên trang báo "Jev bị khoá". Module tự nạp
  `.env` (không ghi đè biến đã đặt).
- Đo thật 26/11 trên giao diện (dữ liệu 25/11, hồ sơ Cân bằng, danh mục demo FPT/VCB/HPG): 2 request (chính + hỏi lại), 40,7 s,
  0,0027 USD; Jev: giữ nguyên 45% (sau hiệu chỉnh 25%), phương án MIN_VAR 40%; Judge INCONCLUSIVE → hệ luật (HOLD), trùng khuyến
  nghị chính thức. Bấm lại cùng tình huống: cache, 0,2 s, 0 USD. Lời gọi ghi vào bản sao DB của demo (`%TEMP%\demo.duckdb`),
  không vào DB chính.

## A86 — Dữ liệu bổ sung: phái sinh VN30 và khối ngoại theo mã (2026-11-30, người dùng đồng ý)

Nguồn và xác minh: `research/vn30f-foreign-flow.md`. Mặc định TẮT (`models.b4.state_extra: []`): mọi run cũ và khuyến nghị hiện hành không đổi.
- **Nguồn.** VN30F1M ngày: VCI `gap-chart` (2.309 phiên, 2017-08-10 → 2026-11-30, gọi thật). Khối ngoại và OI trong phiên: bảng giá VCI
  `getList`. Khối ngoại lịch sử: CafeF — endpoint web không chính thức, trang tối đa 30 dòng, dữ liệu FPT 2019–2021 trùng lặp nặng;
  chỉ dùng sau `extra_sources.clean_foreign` (bỏ trùng giống hệt, bỏ ngày trùng mâu thuẫn, bỏ ngày ngoài lịch VNINDEX, bỏ số âm). OI lịch
  sử không có nguồn → không dùng để huấn luyện.
- **Đặc trưng s_t thêm** (`hypernet_lstm.EXTRA_NEEDS`): basis = đóng cửa VN30F1M / VN30-Index − 1; basis5 = TB 5 phiên; fut_vol =
  ln(KL hợp đồng / TB 20 phiên); foreign5 = Σ5 phiên (mua − bán) / Σ5 phiên (mua + bán) giá trị khối ngoại của các mã thuộc rổ VN30
  tại chính ngày đó (bảng thành viên theo `backtest.universe`). Ngày thiếu dữ liệu nguồn → NaN, không lấp từ ngày trước; khi dự báo
  NaN → mức trung bình huấn luyện (như s_t gốc).
- **Thời điểm khả dụng.** Nến phái sinh và khối ngoại của phiên t có sau 14:45 phiên t; quyết định tại đóng cửa t, khớp ở đóng cửa t+1
  (A31) nên dùng được tại t. Đổi giả định khớp lệnh thì phải trễ 1 phiên.
- **Giai đoạn 2015 → 2017-08** (chưa có phái sinh): người dùng chọn huấn luyện từ 2017-08-10; trong probe mọi biến thể so sánh dùng
  cùng mốc bắt đầu này (`probe_state.TRAIN_START`), B4 hiện hành (từ 2015) chỉ để tham chiếu.
- **Trong phiên.** Bộ thu thập lưu khối ngoại cộng dồn của 30 mã và giá/KL/OI hợp đồng hiện hành (mã KRX lấy qua `VN30F1M`); nowcast
  dùng giá HĐ trong phiên cho basis và tổng khối ngoại trong phiên cho foreign5; KL hợp đồng trong phiên chưa trọn ngày nên fut_vol = NaN.
- **Basis ngoại lai** (8 phiên |basis| > 5%: 11/2017, 3–5/2020) giữ nguyên, không cắt; 21/05/2020 trùng ngày đáo hạn (có thể do VCI
  nối chuỗi khi chuyển hợp đồng) — chưa xác minh.
- **Bổ sung tối 2026-11-30.** Biến thể "điền 0 kèm cờ" (`basis0`, `basis5_0`, `fut_live`; giữ dữ liệu từ 2015): fut_live = 1 từ phiên đầu ≤ t có
  giá HĐ. Probe `datav2_20261130_2324`: theo quy tắc chọn đặt trước vẫn chọn B4 hiện hành → `state_extra` giữ rỗng. Khối ngoại lịch sử CafeF
  không dùng (độ phủ 2019–2021 chỉ 8–41%, research/vn30f-foreign-flow.md); khối ngoại chỉ thu từ nay qua bảng giá VCI.

## A87 — Nguồn nhận định B4F: B4 + đặc trưng VN30F1M "điền 0 kèm cờ" (2026-12-03, người dùng uỷ quyền orchestrator duyệt)

- **Cấu hình.** B4 hiện hành (cùng siêu tham số, seed, rổ historical, huấn luyện từ 2015) với `state_extra = (basis0, basis5_0, fut_live)` (A86).
  Đây là biến thể phái sinh duy nhất chạy được từ mốc 2018-01-02: bản chỉ dùng dữ liệu từ 2017-08 thiếu mẫu ở các mốc 2018 (p12).
- **Chạy.** `DSS_UNIVERSE=historical DSS_B4_STATE_EXTRA=basis0,basis5_0,fut_live python scripts/run_backtest.py proposed --workers 6
  --prefix propfut --end 2026-11-23` → run `propfut_20261203_1014` (3,1 phút, prefit 19 hits / 0 misses). Biến môi trường
  `DSS_B4_STATE_EXTRA` (`config.load_settings`) bảo đảm tiến trình con prefit đọc cùng cấu hình; `dss.runs.config` không lưu
  `state_extra` nên cấu hình được ghi ở đây. Bằng chứng đặc trưng có hiệu lực: view khác B4 hiện hành (|Δq| lớn nhất 0,207) dù cùng seed.
- **Dữ liệu.** VN30F1M nạp vào DB chính (`python -m app.data.extra_sources futures`, 1 request, 2.311 phiên 2017-08-10 → 2026-12-02);
  DB sao lưu trước ở `data/backup/dss_vn30_20261203_pre_p13.duckdb`. Cấu hình mặc định `models.b4.state_extra` vẫn `[]`: khuyến nghị
  hiện hành không đổi.
- **Khối ngoại:** không chạy (độ phủ lịch sử 8–41%, A86); chỉ thu thập từ 01/12/2026.

## A88 — Chọn cuốn chiếu giữa các biến thể DSS (CC, 2026-12-03, đăng ký trước trong PROGRESS.md task p13-improve)

- **Ứng viên.** {B4 `proposed_20261125_1339`, B3 `baseline_20261125_1255`, B4F `propfut_20261203_1014`} × 7 biến thể luật mềm của A75 =
  21 chiến lược hệ luật, Jev OFF, replay view đã lưu (`app/backtest/rolling_select.py`).
- **Quy tắc.** Tại mỗi mốc t_k: chọn ứng viên có Sharpe năm hoá (lợi suất ngày NAV, ddof 1, r_f = 0) cao nhất trên đúng 252 phiên kết
  thúc tại t_k, chỉ dùng NAV ≤ t_k (NAV tại t_k là giá đóng cửa t_k, đã biết lúc quyết định; khớp ở t_k+1, A31). Chưa đủ 252 phiên → R_B4;
  hoà → thứ tự nguồn B4, B3, B4F rồi thứ tự biến thể. Một danh mục liên tục; tại t_k dùng view của nguồn được chọn và bỏ cảnh báo mềm theo
  biến thể được chọn; phí, thuế, T+2, lô 100 tính đủ khi đổi ứng viên.
- **Đánh giá.** LW so R_B4 và B5; DSR với N = 92 (70 của stats_report + 12 biến thể A75 của B3/B4 + 7 ứng viên B4F + CC + 2 cửa sổ độ nhạy; reviewer p13). Cửa sổ 126/504
  chỉ là độ nhạy. Tập ứng viên được lập sau khi đã biết kết quả ablation A75 toàn kỳ; để giảm thiên lệch chọn tập, tập gồm **mọi** biến thể
  đã thử chứ không chỉ biến thể thắng.

## A89 — Kiểm định ý nghĩa IC của nhận định (2026-12-03, người dùng đồng ý)

- **Đại lượng.** IC_t = Spearman(q_{i,t}, ln(P_{i,t+H}/P_{i,t})) trên các mã có view **được giữ** tại mốc t (≥ 3 mã, q và y có biến
  thiên) — trùng định nghĩa `metrics.forecast_quality` (đối chiếu: IC tính lại khớp IC đã lưu của B3, B4, B4F). Không tính được IC trên
  mọi mã vì model.views lưu q = 0 cho mã không được giữ (dự báo thô không lưu); muốn có phải huấn luyện lại.
- **Kiểm định.** H0: E[IC] = 0; t = trung bình / sai số chuẩn Newey–West trọng số Bartlett **3 độ trễ** trên chuỗi IC theo mốc (mốc cách
  nhau H = 20 phiên nên nhãn gần như không chồng lấn; 3 độ trễ để phòng tương quan theo chế độ thị trường); p hai phía theo phân phối t với
  n − 1 bậc tự do. Cặp B4F − B4: cùng cách trên chuỗi hiệu ở các mốc chung. Đa kiểm định: báo cả ngưỡng Bonferroni α/3.
- `app/backtest/ic_test.py`, `scripts/run_ic_test.py` → `reports/ic_test_report.md`.

## A90 — Kiểm định năng lực Jev trước khi trao quyền (2026-12-03, đăng ký trước trong PROGRESS.md task p14-jev-competence)
- **Vì sao.** Hiệu chỉnh ≤ 2021 cho Q_ACTION log loss = ln 4 (xác suất đều) ⇒ Judge luôn INCONCLUSIVE là đúng theo quy tắc Chow; hạ θ
  sẽ cho Jev PASS trên nhiễu. Thay vào đó mỗi vai trò của Jev phải qua kiểm định so với mốc so sánh trước khi được dùng.
- **Dữ liệu.** Bản ghi SHADOW `in_sample` (≤ 2021-12-31) gộp hai chiến lược của run hiệu chỉnh (p11: `jevS_p11_R_shadow`,
  `jevS_p11_R_B4_shadow`); không gọi Jev. Mốc cách nhau H = 20 phiên nên coi gần độc lập (như A89).
- **Luật.** `decision`: d = U(quyết định thô của Jev) − U(hệ luật), cấp quyền khi TB d > 0 và t-test cặp một phía p < 0,05.
  `view_trust`: AUC(1 − Q_VIEW_TRUST, nhãn view không đáng tin) > 0,5, Mann–Whitney một phía p < 0,05. `alert`: AUC(Q_ALERT, nhãn
  HOLD sụt ≥ 5%) > 0,5, Mann–Whitney một phía p < 0,05. < 10 mốc hợp lệ → không cấp quyền. Không hiệu chỉnh đa kiểm định (3 vai trò
  độc lập về chức năng; báo kèm ngưỡng Bonferroni α/3 để tham khảo).
- **Hệ quả.** Vai trò chưa đạt bị bỏ qua: `decision` → INCONCLUSIVE kèm lý do → hệ luật; `view_trust` → không thu hẹp; `alert` → không
  cảnh báo. Không đổi θ, bộ câu hỏi hay tỷ trọng. Kết quả sinh vào `config/jev_competence.yaml` (không sửa tay).

## A91 — Tái cân bằng theo ngưỡng lệch (p15-drift-rebalance)
- **Quy tắc.** `portfolio.drift_rebalance` = δ (mặc định 0 = tắt, kết quả trùng từng bit bản cũ). Với δ > 0, ở mỗi phiên i không phải mốc
  định kỳ, mỗi chiến lược không có lệnh chờ tính max_i |w_đích_i − w_hiện_i| (w_đích = tỷ trọng đích của mốc gần nhất, w_hiện tính theo giá
  đóng cửa ngày i, chỉ dữ liệu ≤ i). Nếu vượt δ → lập lệnh bằng `make_orders` (R07–R09, T+2, dải không giao dịch nếu bật), khớp ở phiên i+1 (A31);
  phí/thuế/turnover tính như lệnh mốc. Số lần kích hoạt ghi ở `metrics[s].operations.n_drift_rebalances` và `dss.runs.config.drift_rebalance`.
- **Giới hạn.** Không chạy lại mô hình, không gọi `decide_session`/Jev giữa hai mốc: chỉ kéo danh mục về mục tiêu cũ. δ là giả định,
  chọn trên lưới {0; 3; 5; 7,5; 10; 15}% theo Sharpe trong mẫu ≤ 2021-12-31 (hoà → δ lớn hơn), báo ngoài mẫu ≥ 2022-01-01, chỉ một lần chia mẫu.
  Chiến lược hệ luật có quyết định gần nhất là HOLD không kích hoạt. Tỷ trọng tính trên giá điều chỉnh (như toàn backtest).
  Lệnh lệch không phải lệnh mốc khởi đầu (không thành `init_day`; tính vào `rb_days`). Tập mã ngoài VN30 (`non_members`) giữ như ở mốc
  gần nhất (rổ chỉ đổi theo kỳ); cờ chất lượng lấy của chính ngày i.

## A92 — Giao diện React song song (p16-react-ui)
- **Kiến trúc.** Giữ nguyên Streamlit (`app/ui/`). Thêm backend FastAPI `app/api/` (`uvicorn app.api.main:app --host 127.0.0.1 --port 8600`) và
  frontend React ở `web/` (Vite, origin dev `http://localhost:5173`/`http://127.0.0.1:5173`, CORS chỉ cho hai origin này). API chỉ bọc lại hàm của
  `app/ui/data.py`, `scenario.py`, `monitor.py`, `export.py`, `basic.py`, `assistant.py`, `jev_live.py`: không viết lại logic DSS, không đổi số.
  Phần tách khỏi `st` (kiểm tra kết nối, khoá cache, dựng kịch bản/what-if/theo dõi) chép sang `app/api/` kèm nguồn trong docstring.
- **Không trạng thái.** Thiết lập (vốn, hồ sơ, λ, w_max, g_max, danh mục đang giữ, nguồn nhận định) gửi kèm mỗi yêu cầu, qua pydantic có cận
  (vốn ∈ (0; 1e13], ≤ 30 mã, mã 3 chữ in hoa, số lượng ≥ 0 hữu hạn, chuỗi ≤ 500 ký tự, Monte Carlo ≤ 20000, mọi list có trần) rồi qua
  `data.check_setup` như trang 2. Server cache `build_bundle` theo (khoá DB như `common.key`, thiết lập, ngày), LRU 8, TTL 600 s, có khoá luồng;
  khuyến nghị đã chạy giữ trong LRU 16 (TTL 1 giờ) để xuất file, duyệt và đối chiếu ở trang Theo dõi (hết hạn → chạy lại). Lịch sử NAV trong phiên
  do client giữ và gửi lại. Bài QP chạy trên một luồng sống lâu (như `_solver_thread` của trang 4).
- **Ghi DB.** Chỉ ở chỗ Streamlit đang ghi: chạy khuyến nghị (`run_recommendation`), duyệt/bỏ qua (`save_approval`), nhật ký Trợ lý/Jev của lõi.
  Xem trước khuyến nghị (`/api/recommendation/preview`) không ghi. Jev live chỉ gọi khi `jev_live.budget_status` cho phép; Trợ lý không có khoá
  hoặc hết ngân sách → câu trả lời mẫu offline. Jev không tạo/sửa tỷ trọng (đặc tả mục 0).
- **Giới hạn đã biết.** Dự báo B4 trong phiên (nowcast) của trang 8 chưa có trong API (phải huấn luyện B4 ~15 giây). Lỗi trả JSON
  `{"detail": "<tiếng Việt>"}`, không traceback, không đường dẫn tuyệt đối, không khoá API.
- **Hội thoại Trợ lý.** Nguồn số "đã kiểm" giữ theo `conversation_id` (uuid do server cấp ở câu đầu; LRU 32 hội thoại, TTL 1 giờ, có khoá luồng); client chỉ gửi lại id, không gửi số (`known` bị bỏ qua); id lạ hoặc hết hạn → hội thoại mới.
- **Chạy một giao diện tại một thời điểm.** DuckDB chỉ cho một tiến trình ghi nên không chạy Streamlit và API (hay hai API) cùng lúc trên cùng
  file DB; dừng giao diện này trước khi mở giao diện kia.
- **Bổ sung (gói web-int).** (1) Khuyến nghị đã chạy lưu ở LRU 16 mục, hạn 1 giờ; `GET /api/recommendation/{run_id}` hiện lại nội dung như `/run`
  (hết hạn → 404 tiếng Việt, trang xoá khoá `dss.recRunId`). (2) Lịch sử NAV trong phiên do client giữ (không lưu server). (3) Ngày tiền/cổ phiếu
  về hiện dạng chữ "sau T+2": client KHÔNG tự tính ngày (bỏ qua ngày lễ sẽ cho ngày sai); chỉ hiện ngày nếu API trả sẵn (hiện chưa có). (4) Dự báo
  B4 trong phiên (nowcast) của trang Theo dõi chưa có ở bản React. (5) Ô số nhận dấu phẩy thập phân kiểu Việt Nam ("1,5" = 1,5; dấu chấm là phân
  cách nghìn) và hiện theo vi-VN.

## A93 — Quay lại Jev thật, bộ câu hỏi v3, θ trên xác suất nhãn (p17-jev-gate, 2026-12-08)
- **Cấu hình.** `jev.api: decisions`, `base_url` `https://openrouter.ai/api/alpha/decisions`, `model: typesafe/jev-1.14` (ghim; phản hồi trả
  `typesafe/jev-1.14-20261014`, lưu ở `model_version`), `timeout_s: 30`, `questions_version: v3`; `mode` giữ `OFF`, θ không đổi. Lý do: smoke 08/12
  (1 request, 1,3 s, 0,0000477 USD) xác nhận Decisions API chạy lại và trả phân phối xác suất thật; A79/A82 (chat/deepseek từ 25/11) là LLM chat,
  không phải Jev (research/jev-typesafe.md), nên mọi kết quả gọi "Jev" p11+ là của deepseek.
- **v3.** Criteria Q_PORTFOLIO/Q_ACTION = định nghĩa nhãn `make_labels` (A50), để xác suất Jev là hậu nghiệm của đúng nhãn được chấm (quy tắc
  Chow, chương 2); Q_VIEW_TRUST/Q_ALERT/Q_RISK khớp `label_untrusted`/`label_alert`/`realized_vol`. State thêm khối `decision_facts` do code tính
  (E[U_k] = exp_ret_h − est_cost − (λ/2)·vol_h², xếp hạng, mệnh đề so sánh); v1/v2 giữ nguyên hash. Thứ tự nhãn Q_PORTFOLIO/Q_ACTION xoay tất định theo
  hash state (giảm thiên lệch vị trí). Giả định: E[U] dùng μ_BL/Σ_BL của đường nhanh nên chỉ là dự báo của U thực hiện; mức "Rất thấp…Rất cao" của
  Q_RISK không có ngưỡng cố định trong code chấm (chỉ dùng để xếp hạng vol thực hiện).
- **Judge (J4).** θ so với `probabilities[choice]` (đã co nhiệt độ nếu có `prob_calibration`, không thì xác suất thô), không dùng `confidence`;
  thiếu `probabilities` → INCONCLUSIVE. Hệ quả: câu trả lời chỉ có `confidence` không còn PASS được.
- **Ngân sách.** Cơ chế sẵn có: `JevClient` chặn khi tổng `usd` (không cache hit) ≥ `JEV_BUDGET_USD`; đặt `JEV_BUDGET_USD=1.0` để dừng ở 1,0 USD.
- **Chốt chặn chỉ Jev (người dùng: "chỉ dùng JEV — TypeSafe").** `JevClient.ask` chỉ chạy khi `api == "decisions"` và model khớp `typesafe/jev-<phiên bản>`
  (cấm `typesafe/jev-router`, deepseek, mọi model khác); sai → `JEV_UNAVAILABLE` lý do `model_not_jev`, KHÔNG gọi mạng (→ quyết định hệ luật). Model
  trong phản hồi cũng phải bắt đầu `typesafe/jev-` (không thì bỏ câu trả lời; tiền đã tính vẫn ghi). Đường `api: chat` còn trong mã (test định dạng cũ)
  nhưng không kích hoạt được qua `ask`. Phản hồi thiếu trường `model` → dùng model đã cấu hình (đã qua chốt chặn). Trang Trợ lý (Claude Haiku) ngoài cổng.

## A94 — Đầu vào BL: δ cố định và cửa sổ Σ theo mã đủ lịch sử (p17-bl-inputs, 2026-12-08)
- **δ cố định.** Π = δΣw_mkt với δ = `portfolio.delta_mkt` = 3,0 (bằng λ mặc định hồ sơ Cân bằng; khoá riêng để λ người dùng chọn ở Thiết lập không kéo theo điểm tựa thị trường), không còn ước lượng từ 756 phiên VN30-Index kẹp [1, 10]. Lý do: BL (chương 2)
  lấy cân bằng thị trường làm điểm tựa trung tính; tối ưu ngược Π = δΣw_mkt là điều kiện bậc nhất của w_mkt với cùng δ, nên δ ước lượng nhiễu làm điểm tựa
  trôi (reports/p17-audit-eval.md F3). `market_lambda` còn trong mã chỉ để hiển thị/đối chiếu; `Inputs.delta_source = "fixed_delta_mkt"`.
- **Cửa sổ Σ.** Trước đây `X = R[cols].dropna()` lấy giao ngày của mọi mã nên mã niêm yết gần nhất quyết định độ dài cửa sổ (F5). Nay mã chỉ vào Σ (và được
  mua mới) khi có ≥ `MIN_SIGMA_OBS` = 252 lợi suất hợp lệ trong cửa sổ ước lượng (γ = 252 phiên/năm, chương 2); Σ ước lượng trên giao ngày của các mã đủ
  điều kiện và cửa sổ đó cũng phải ≥ 252 (không thì không mã nào ok). Mã không đủ đi đường "không ok" sẵn có (R03: đường chéo trung bình, w mục tiêu 0, giữ thì
  chỉ bán/giữ; R04 chặn mua thêm). Giả định: 252 là ngưỡng, chưa kiểm độ nhạy.
- **Lùi an toàn.** Nếu số mã có ≥ 252 lợi suất × `w_max` < 1 (không thể Σw = 1) hoặc giao ngày của chúng < 252, `build_inputs` KHÔNG làm hệ rỗng: quay về
  cách cũ (mọi mã đủ `lookback_l` quan sát cuối, Σ trên giao ngày của chúng) và ghi cảnh báo `A94` vào log. Ngưỡng khi lùi là L, không phải 252.

## A95 — "Turnover hợp lý" trong quyết định hệ luật = tiện ích ròng (p17, 2026-12-08, sửa SAU khi xem run baseline_20261208_0206)
- Đặc tả 2.4: "REBALANCE sang BALANCED nếu turnover hợp lý…". Trước đây giả định "hợp lý" = không dính R10 (turnover > 30%). Run đăng ký trước
  `baseline_20261208_0206` cho thấy trạng thái hút: REDUCE_RISK vào MIN_VAR không kiểm turnover, nhưng turnover MIN_VAR→BALANCED luôn 49–75% > 30%
  nên R kẹt ở HOLD (MIN_VAR) từ 2019-03 (82/111 mốc HOLD) — cùng loại lỗi G01 (R14 hút).
- Nay: tái cân bằng khi U(BALANCED) − chi phí ≥ U(HOLD), U = E[r_H] − λ/2·σ_H² với λ của nhà đầu tư (`ctx.risk_lambda`); chi phí = `est_cost`
  (phí + thuế theo turnover, chương 2: chi phí ∝ turnover). Cùng định nghĩa U với nhãn Q_PORTFOLIO (A15) và khoá quyết định trong phiên.
- R10 vẫn sinh cảnh báo chi phí cho người dùng/Jev (rules.yaml: action warn), không còn là phủ quyết. R13, R14 vẫn chặn tái cân bằng.
- Đây là thay đổi SAU khi xem kết quả: báo cáo ghi cả run đăng ký trước (R theo A-rules cũ) lẫn run sau sửa, nêu rõ.
- Kết quả (run `proposed_20261208_0230`, chẩn đoán trên bản sao DB): R_B4 TRÙNG HỆT run trước. Thước tiện ích ròng cũng chặn: lợi ích kỳ vọng một kỳ H của
  BALANCED so với danh mục MIN_VAR cũ ≈ 0,25% < chi phí chuyển ≈ 0,40–0,46% (turnover 0,6–0,8). Tức HOLD kéo dài là quyết định đúng của mô hình một kỳ
  (lợi ích tính trên một kỳ H, chi phí trả một lần), không phải lỗi ngưỡng. A95 được giữ vì thay ngưỡng tuỳ ý 30% bằng tiêu chí có cơ sở và cho lý do định lượng
  ("lợi ích kỳ vọng … so với chi phí …") trong `reasons`. Giới hạn: tầm nhìn một kỳ (không khấu hao chi phí qua nhiều kỳ) — ghi ở phần hạn chế.

## A96 — Chi phí khấu hao /k và R13 thành cảnh báo trong quyết định hệ luật (p18, 2026-12-08, sửa SAU khi xem kết quả P17)
- Nhánh thường (HOLD khả thi, không R14, không R12 trên HOLD): chọn phương án khả thi (không dính R14) có U ròng cao nhất,
  U_k(c) = E[r_H] − est_cost/k − λ/2·σ_H² (est_cost = 0 với HOLD); thắng là HOLD → HOLD, không thì REBALANCE sang phương án đó. k = 1 ≡ A95.
- k = `portfolio.cost_amortization_k` = 8, đăng ký trước: k = 1/mean(½‖w*_t − w*_{t−1}‖₁) của mục tiêu BALANCED trong mẫu = 8,03 → 8
  (chi phí của một lần chuyển được trả dần qua ≈ k kỳ H; A95 chỉ nhìn một kỳ).
- R13 (dự báo yếu) thành CẢNH BÁO, không còn chặn tái cân bằng: chương 2, Mệnh đề `md:2-bllimit` (dự báo yếu ⇒ ω → ∞ ⇒ μ_BL → Π) cho thấy
  trình tối ưu đã tự giảm trọng số view yếu. R10 vẫn là cảnh báo. Nhánh giảm rủi ro (R12/R14, cvar95_limit, drawdown_limit), HOLD không khả thi (A12) và dự phòng giữ nguyên.
- Đây là thay đổi SAU khi xem kết quả P17 (post-hoc). Kết quả P17 (A95, k = 1, R13 chặn) vẫn giữ làm tham chiếu; báo cáo nêu cả hai.
- Cấu hình thiếu khoá `cost_amortization_k` thì code dùng k = 1 (hành vi A95, để run/cấu hình cũ tái lập được), không phải 8.

## A97 — Năm thay đổi tầng dự báo B3/B4 (p18-forecast, 2026-12-08, quyết định SAU khi xem kết quả P17)
- Nguồn lập luận: `research/forecast-skill-improvement.md` §1.4–1.7 và §2 (dòng 1–4). Mỗi thay đổi nằm sau một khoá cấu hình; giá trị P17
  (`backtest.train_universe: members_or_held`, `models.ensemble_seeds: []`, `views.target: raw`, `views.label_shift: 0`) tái tạo hành vi cũ từng bit.
  1. **Tập huấn luyện độc lập danh mục** (`backtest.train_universe: members`): `ret_u` chỉ gồm mã có giá tại mốc và thuộc rổ ≤ t, không thêm mã chỉ vì
     đang được giữ; `prefit.plan` bỏ phương án "mã bị kẹt" tương ứng nên khoá prefit vẫn khớp. Mã đang giữ nằm ngoài tập này không có view (ω = ∞ → BL dùng π).
  2. **Ensemble seed** (`models.ensemble_seeds`, M = 5: 42–46): μ dự báo = trung bình μ các thành viên; ω, S_i, skill_raw tính bằng `oos_stats` trên
     dự báo TRUNG BÌNH. Thành viên huấn luyện tuần tự trong một lần fit (prefit đã chạy song song theo mốc × mô hình); thời gian huấn luyện ≈ ×M.
     `seed` truyền tường minh vào constructor = không ensemble. σ̂ của B4 = trung bình σ̂ các thành viên (chỉ dùng khi `omega_source` ≠ oos).
     μ thô từng thành viên lưu ở `model.views_members(run_id, rebalance_date, ticker, model, seed, q_raw)`.
  3. **Nhãn vượt trội lát cắt + view tương đối** (`views.target: excess`): nhãn y_{i,s} − TB_j y_{j,s} trên mã có mẫu tại s; đầu vào r_i − TB_j r_j theo ngày
     (1 kênh, độ lệch chuẩn tính trên chuỗi đã trừ TB); mốc cơ sở của S_i = 0. Trong BL, mỗi view giữ i là hàng P_i = e_i − 1_U/|U| (U = mã ok tại mốc),
     Q_i = q_i, Ω_ii = ω_i. View do người dùng nhập tay ở trang kịch bản vẫn là view tuyệt đối (hàng e_i) cạnh các view tương đối của mô hình. View đọc lại
     từ DB coi là tương đối khi cấu hình là `excess` và `q_raw` không rỗng (giả định: run lưu trước P18 có q_raw rỗng nên là tuyệt đối).
  4. **Lưu μ thô**: `ViewSet.q_raw` (μ trước bộ lọc S_i, NaN = mã không có dự báo) và cột `model.views.q_raw` (migration 004; dòng cũ NULL).
     `ic_test.ic_series(raw=True)` chấm IC trên mọi mã có `q_raw`, `excess=True` trừ TB lát cắt của y (Spearman bất biến nhưng giữ tường minh).
  5. **Dịch nhãn** (`views.label_shift: 1`): nhãn Σ r_{s+1+shift..s+H+shift} khớp lệnh đóng cửa t+1 (A31). `label_cutoff` dịch +shift để khoảng cách embargo
     giữa ngày cuối nhãn và cửa sổ dự báo giữ nguyên (ngày cuối nhãn vẫn ≤ t); purge giữa các khúc không đổi vì cả hai cửa sổ nhãn cùng dịch. IC (`ic_test.realized`)
     và chỉ số dự báo trong backtest dùng đúng cùng cửa sổ; chỉ số view tương đối chấm với lợi suất vượt trội lát cắt. Kiểm định hold-out của `retrain` KHÔNG đổi.
- Đây là thay đổi quyết định SAU khi xem kết quả P17 (post-hoc), không phải đăng ký trước; M = 5 được chốt TRƯỚC khi chạy (không dò).
  Kết quả P17 vẫn là tham chiếu; báo cáo phải nêu cả hai và coi hiệu ứng lên phần ngoài mẫu ≥ 2022 là đã dò dữ liệu.

## A98 — Jev v4: một câu noul nhị phân, T do code chọn, binning 3 bin, Chow hai ngưỡng (p18-jev-v4, 2026-12-08)
- Nguồn thiết kế: `research/jev-gate-improvement.md` ("Thiết kế chính v4", phụ lục Bước 0, tiêu chí K1–K6). Chọn bằng `jev.questions_version: v4`; v1–v3 không đổi.
- **Chọn T bằng code** (`trade_gate.choose_target`): T = phương án hệ luật (A96) chọn nếu khác HOLD; hệ luật chọn HOLD thì T = BALANCED nếu khả thi, không thì phương án
  khả thi đầu tiên theo `ORDER`. HOLD hoặc T không khả thi → không hỏi Jev, hệ luật quyết. Jev chỉ trả lời Q_TRADE ("U thực hiện của T > U thực hiện của HOLD?"),
  nên không tạo/sửa tỷ trọng (bất biến).
- **State v4** chỉ có dữ kiện của HOLD và T (exp_ret_h, vol_h, est_cost, turnover, CVaR95, n_names), chế độ thị trường, chất lượng dự báo, cảnh báo luật của HOLD/T/cấp phiên, λ, k.
  Không có xếp hạng, phán quyết, E[U], `policy`: Bước 0 cho thấy v3 trùng argmax E[U] ở 111/111 mốc, nên v3 chỉ đọc lại câu kết luận của code.
- **Nhãn** `label_trade = 1[U_thực(T) > U_thực(HOLD)]`, cùng `realized_utilities` với v3. Mốc không có T hoặc không có giá sau H phiên: không nhãn.
- **Binning** (Guo 2017 §4.1): 3 bin cố định [0; 0,3) [0,3; 0,7) [0,7; 1], fit trên mốc ≤ 2021-12-31 (đã purge như v3); p hiệu chỉnh = tần suất `label_trade = 1` trong bin;
  bin < 10 mốc trong mẫu → tỷ lệ nền trong mẫu. Gộp B3 và B4 để fit (một file `config/jev_thresholds_v4.yaml`, do giai đoạn calibrate ghi).
- **Cổng Chow hai ngưỡng**: p_cal ≥ θ_hi → chuyển sang T; p_cal ≤ θ_lo → HOLD; còn lại INCONCLUSIVE → hệ luật, `needs_review`. Lỗi Jev/schema sai → `JEV_UNAVAILABLE` → hệ luật (không coi là p = 0).
- **Lưới θ** trong mẫu: θ_hi ∈ {0,6; 0,7; 0,8} × θ_lo ∈ {0,2; 0,3; 0,4}; tiêu chí: tối đa TB[U(cổng) − U(luật)] (mốc không nhận có d = 0) với độ phủ (tỷ lệ PASS trên mốc có nhãn) ≥ 30%;
  không ô nào đạt → θ = null, cổng không bao giờ nhận. A90 giữ vai trò: trong mẫu TB d > 0 với t cặp một phía p < 0,05, không đạt → `v4_admitted: false`, cổng không có quyền.
  Các mốc B3/B4 được gộp nên p trong mẫu coi các mốc độc lập (gần đúng, như A90).
- **Mốc so sánh** (chỉ báo cáo): luôn HOLD, luôn T, argmax E[U] bằng code (E[U] như `decision_facts`: exp_ret_h − est_cost (0 với HOLD) − λ/2·vol_h², trên mọi phương án khả thi), ngẫu nhiên = trung bình
  U(HOLD), U(T). Mốc không có T: mọi mốc so sánh = hệ luật (d = 0).
- **Đây là thay đổi SAU khi xem kết quả P17 và Bước 0 (post-hoc)**: v4 thiết kế sau khi đã xem kết quả ngoài mẫu v1–v3, nên ≥ 2022 chỉ là "ngoài mẫu giả" về thiết kế (và Jev có thể đã thấy giai đoạn đó khi huấn luyện).
  Lưới θ, bin, tiêu chí K1–K6 và `v4.yaml` được đóng băng trước lần chạy SHADOW đầu; đánh giá ≥ 2022 chạy một lần.
- Lưu ý từ review (`reports/p18-jev-v4-review.md`): (1) kiểm định năng lực A90 của v4 chạy trên cùng mẫu đã fit bin và chọn θ, lại gộp B3+B4 cùng ngày (n hiệu dụng ≈ một nửa) ⇒ p trong mẫu lạc quan; chuẩn đánh giá là kết quả cổng ngoài mẫu (K1–K6). (2) Trần `--max-requests` đếm theo lượt `ask`, không theo HTTP retry; chi tiêu thật bị chặn bởi `JEV_BUDGET_USD` (cộng dồn `dss.jev_calls`). (3) T gồm hai nguồn (lựa chọn của hệ luật, hoặc BALANCED dự phòng khi luật chọn HOLD) dùng chung 3 bin; báo cáo nên tách theo nguồn T.

## A99 — Baseline B6 = BL với view chuyên gia giả lập (p18-b6, 2026-12-08)
- **Định nghĩa:** một view tuyệt đối cho mỗi mã ok (P = I), Q_i = μ_hist,i (trung bình lịch sử × H, cùng ước lượng và cùng thang kỳ hạn H với B2 và Π), Ω_ii = τ·Σ_ii (quy ước nhận định tay như A39 / `manual_posterior`). Hậu nghiệm `bl_posterior` rồi `optimise` như B3/B4 (θ = 1/λ hồ sơ, w_max, g_max, ngành). Luôn tuyệt đối, bất kể `views.target`.
- **Ý nghĩa:** chuyên gia giả lập, không phải nhận định chuyên gia thật; không có dữ liệu khuyến nghị của công ty chứng khoán. Nó ngoại suy quá khứ gần với độ tin cậy ngang mức tiên nghiệm, nhằm tách việc view LSTM có hơn view ngây thơ đi qua cùng BL hay không. Đây là giả định thiết kế, không phải số liệu.

## A100 — R12 (CVaR vượt hạn mức hồ sơ) chỉ còn cảnh báo, không kích hoạt giảm rủi ro (p18, 2026-12-08, SAU khi xem run P18)
- Phát hiện trên run `baseline_20261208_1000` / `proposed_20261208_1053` (A96): hệ luật dao động BALANCED ↔ MIN_VAR (R_B4: REBALANCE 50,
  REDUCE_RISK 49; turnover ≈ 600%/năm). Nguyên nhân là lỗi nhất quán: R12 kích hoạt nhánh giảm rủi ro khi danh mục ĐANG GIỮ vượt hạn mức
  CVaR, nhưng không chặn việc chọn ĐÍCH BALANCED (BALANCED vượt hạn mức ở 107/111 mốc) ⇒ kỳ sau HOLD = BALANCED dính R12 ⇒ MIN_VAR ⇒ lại BALANCED.
- Cách chọn (ghi trong PLAN trước khi xem ablation P18): biến thể chọn theo Sharpe TRONG MẪU (< 2022) của ablation A75 trên view đã lưu
  (`reports/rule_ablation.md`, bản sao DB cắt giá ≤ 2026-11-23). Biến thể "bỏ R12" có Sharpe trong mẫu cao nhất (R 0,542; R_B4 0,481).
  Biến thể "bỏ R12+R14" cao hơn ở toàn kỳ/ngoài mẫu nhưng KHÔNG được chọn (chọn theo ngoài mẫu là dò dữ liệu); chỉ báo cáo như độ nhạy.
- Cài đặt: `portfolio.r12_reduce_risk: false` → `rule_decision(cvar_reduce=False)`; nhánh giảm rủi ro chỉ còn do R14 (drawdown vượt hạn mức
  hồ sơ). Rủi ro vẫn được tính trong tiện ích qua λ; CVaR và R12 vẫn hiển thị cho người dùng. `true` = hành vi P17/A96.
- Hạn chế cần nêu: hạn mức CVaR 8%/kỳ của hồ sơ Cân bằng (A4) mâu thuẫn với chính điểm BALANCED (λ = 3) trên biên ở hầu hết mốc — hai tham số
  của cùng hồ sơ chưa được hiệu chỉnh cùng nhau.

## A101 — Nhận định của người dùng: mức tin c → ω (p19-user-prefs, 2026-12-08)
Người dùng nhập (mã i, q_i là lợi suất log kỳ H, mức tin c ∈ (0; 1)). Nhận định tuyệt đối P = e_iᵀ, Ω_ii = τΣ_ii·(1−c)/c. Lý do: theo Mệnh đề giới hạn (d) của chương 2 (N = 1, P = 1), μ_BL = Π + [τσ²/(τσ²+ω)](Q − Π); đặt hệ số kéo bằng c cho ω = τσ²(1−c)/c. c = 0,5 cho ω = τΣ_ii, trùng quy ước cũ của nhận định tay trang Kịch bản. Với nhiều mã, c chỉ còn là trọng số xấp xỉ (tương quan làm lan ảnh hưởng) — ghi rõ trên giao diện. Nhận định người dùng thay nhận định mô hình của cùng mã; các mã khác giữ nhận định mô hình. c phải nằm trong khoảng mở (0; 1), ngoài khoảng này thì báo lỗi (không kẹp âm thầm, tránh nhầm đơn vị % thành 0,99); trong khoảng thì kẹp vào [0,01; 0,99] để Ω ≻ 0 theo Định lý BL (quyết định sau red-team p19, 08/12).

## A102 — Cận tỷ trọng từng mã do người dùng đặt (p19-user-prefs, 2026-12-08)
0 ≤ l_i ≤ u_i ≤ w_max: người dùng chỉ siết, không nới trần w_max của hồ sơ. Cận là ràng buộc cứng (R05 mở rộng: w_i > u_i hoặc w_i < l_i → loại phương án), áp cho mọi phương án kể cả HOLD (giữ mã người dùng muốn loại → HOLD không khả thi). Định lý KKT và mệnh đề CLA của chương 2 giữ nguyên khi thay cận 0, w_max bằng l_i, u_i (ràng buộc vẫn affine, chứng minh y hệt). Không cận nào được đặt → đường tính cũ không đổi.

## A103 — Phương án người dùng USER (p19-user-prefs, 2026-12-08)
USER không vào tập 𝒜_t mà hệ luật/Jev chọn: hệ thống chỉ tính chỉ số, kiểm luật, so tiện ích ròng U_k với phương án hệ thống, và đề xuất bản chiếu Euclid argmin‖w − w_user‖² trên tập khả thi (cùng ràng buộc với 𝒜_t) khi USER vi phạm luật cứng. Người dùng tự chọn USER (hoặc bản chiếu) để sinh lệnh lô 100 và ghi phê duyệt (dss.approvals.decision = 'USER', note chứa tỷ trọng). Giữ nguyên tắc Jev không tạo/sửa tỷ trọng.

## A104 — Tập mã giao dịch được khi kiểm tra Thiết lập (p19-user-prefs, 2026-12-08, sau red-team)
Kiểm tra đầu vào (`market_info` → kiểm tra phân bổ w_max/g_max và sở thích) dùng đúng tập mã mà lõi tối ưu thật sự dùng trong `build_bundle`: thành viên có giá ngày quyết định, không gắn cờ, đủ lịch sử để ước lượng Σ (A94). Trước đây tập kiểm tra rộng hơn (bỏ qua điều kiện lịch sử), nên một thiết lập có thể qua kiểm tra rồi mới vô nghiệm ở lõi. Thay đổi này chỉ đổi kiểm tra (một thiết lập sát biên có thể bị từ chối sớm hơn), không đổi quyết định hay số liệu của bất kỳ lần chạy nào. Giới hạn đã biết: lệnh của phương án USER chỉ xuất CSV (khuyến nghị hệ thống vẫn có Excel/PDF/CSV); nút Phê duyệt/Bỏ qua bấm sau USER ghi đè lựa chọn USER (lựa chọn sau cùng là lựa chọn được ghi).

## A105 — Tinh chỉnh siêu tham số B4 với cấu hình đầy đủ (p20-hparam-b4, 2026-12-09)
Giao thức đăng ký trước trong PROGRESS.md `### Task: p20-hparam-b4`: B4 với cấu hình chính (cửa sổ mở rộng từ 2015, epochs 30, patience 5, trung bình 5 seed), lưới 32 cấu hình hidden {8, 16} × hyper_hidden {8, 16} × emb_dim {2, 4} × lr 0,003 × weight_decay {0; 0,05} (AdamW) × dropout {0; 0,2} (trên f = [h_T; e_mã]); weight_decay và dropout lấy đúng giá trị đặt trước của A76; lr và hidden 32 bỏ khỏi lưới vì ngân sách CPU. 10 mốc chọn 2019–2021 (nhãn ≤ 2021-12-31), 10 mốc kiểm tra 2022–2026; chấm μ thô, chọn theo IC TB trong mẫu; cấu hình chọn chỉ thay mặc định nếu hiệu IC ghép cặp ngoài mẫu có TB > 0 và t ≥ 2. Kết quả (`reports/hparam_b4_full_report.md`, `runs/hparam_b4_full/`): chọn hidden 16, hyper_hidden 8, emb_dim 2, không điều chuẩn; IC trong 0,150 (t 2,77), ngoài 0,043; hiệu so với mặc định +0,009 (t 0,17) ⇒ **giữ mặc định** (số chấm lại 17/12 theo nhãn của mô hình, fix-view-label; bản đầu chấm lợi suất thô không dịch: 0,169, 0,004, −0,034), `config/settings.yaml` không đổi. Núm weight_decay/dropout mặc định 0 (đường cũ y hệt). Giới hạn: lưới và giá trị điều chuẩn là lựa chọn của người làm (GIẢ ĐỊNH); một lần chia mẫu; 10 mốc kiểm tra cho lực thấp.

## A106 — Cổng kỹ năng mức mô hình trước bộ lọc view từng mã (p21-model-gate, 2026-12-09)
- **Vấn đề:** bộ lọc A64 kiểm định riêng từng mã (~30 kiểm định mỗi lần fit, α = 0,10), nên khi mô hình không có kỹ năng vẫn có khoảng α số mã lọt. Tỷ lệ giữ ngoài mẫu đo được 0,099 (B3) / 0,133 (B4) ≈ α trong khi IC ≈ 0 (`reports/p18-forecast-eval.md`): các view lọt chủ yếu là nhiễu, và BL, hệ luật, Jev phía sau quyết định trên nhiễu đó.
- **Quy tắc:** trước khi giữ view, kiểm định một lần cho cả mô hình: S_gộp = 1 − Σe²/Σ(y − base)² trên khúc va của mọi mã đủ điều kiện (eq:2-skill áp cho mẫu gộp, đơn vị chuẩn hoá), se Newey–West Bartlett H − 1 độ trễ trên chuỗi tổng theo ngày (gộp theo ngày để tính đến tương quan giữa các mã cùng ngày). Giữ view (vẫn qua bộ lọc từng mã như cũ) chỉ khi S_gộp > z_{1−α}·se, cùng α = `views.skill_alpha`. Không qua → không view nào → μ_BL = Π, Σ_BL = (1 + τ)Σ (Mệnh đề md:2-bllimit(a)), và hệ luật chọn theo U_k trên Π, Σ, tức chỉ theo mô hình rủi ro và cân bằng.
- **Cơ sở:** chỉ dùng eq:2-skill, phương sai dài hạn Newey–West của chương 3 và md:2-bllimit(a); không thêm lý thuyết. α không dò (giữ 0,10 của A64).
- **Giả định:** việc dùng cùng α cho cổng gộp và dùng tổng theo ngày là lựa chọn của người làm (GIẢ ĐỊNH). `views.model_gate: false` (hoặc thiếu khoá) = hành vi P18 y hệt.
- **Hạn chế:** cổng vẫn có xác suất mở nhầm α ở mỗi lần fit khi không có kỹ năng; khúc va ngắn (năm đầu ít mẫu) nên lực kiểm định thấp, cổng có thể đóng cả khi có kỹ năng nhỏ (chấp nhận: chi phí của việc bỏ view thật là quay về Π, đã được chứng minh không hại, xem B5 ≈ B3).

## A107 — τ của Black–Litterman = H/T (p22-params, 2026-12-10, thay τ = 0,025 của A3)
- **Quy tắc:** `portfolio.tau_bl: auto` → τ = H/T, T = số phiên của mẫu dùng ước lượng Σ tại mốc (`Inputs.n_obs`; T = số phiên mà mọi mã trong rổ đều có giá; trên 111 mốc T = 248–1.273, τ = 0,016–0,081, trung vị 0,027). Không ước lượng được Σ (n_obs = 0) → T = `MIN_SIGMA_OBS`.
- **Cơ sở:** Palomar (2025) tr. 68, sau (3.17): τ có thể chọn bằng kiểm định chéo "or simply chosen as τ = 1/T" (TLTK, DOI 10.1017/9781009428095). Σ của hệ thống ở kỳ hạn H phiên (A14), nên số quan sát độc lập theo kỳ hạn H là T/H ⇒ τ = H/T. Không thêm lý thuyết mới: τΣ là sai số ước lượng của Π, giảm theo cỡ mẫu.
- **Giả định:** việc đổi đơn vị T sang kỳ hạn H là suy luận của người làm (GIẢ ĐỊNH ghi rõ). Một số trong `tau_bl` vẫn được chấp nhận làm ghi đè (lưới độ nhạy τ ∈ {0,01; 0,025; 0,05; 0,1} giữ nguyên). Riêng ablation Ω = τΣ (`experiments.replay_class`, omega `tauPSigmaP`) không có mẫu Σ của mốc nên dùng xấp xỉ T = số phiên từ `train_start` đến t (chỉ dữ liệu ≤ t), có thể lớn hơn n_obs của `build_inputs` (Σ ước lượng trên giao ngày các mã đủ lịch sử); chỉ ảnh hưởng ô ablation đó (review p22 #1).
- **Ảnh hưởng:** B3/B4/B6 và ablation Ω = τΣ dùng `strategies.tau_of`; mọi kết quả chạy sau p22 khác số với run trước (τ mới đổi theo mốc quanh giá trị cũ 0,025: mốc có mẫu ngắn thì τ lớn hơn, view kéo μ_BL mạnh hơn; mốc có mẫu dài thì ngược lại).

## A108 — Hạn mức CVaR của R12 suy từ điểm hiệu quả của hồ sơ (p22-params, 2026-12-10, thay 6/8/10% của A4)
- **Quy tắc:** `profiles.*.cvar95_limit: auto` → hạn mức R12 tại mốc t = CVaR₉₅ tham số (md:2-cvar) của phương án CONSERVATIVE / BALANCED / GROWTH ứng với hồ sơ (θ = 1/λ_hồ sơ). R12 cảnh báo phương án có CVaR lớn hơn mức đó. Phương án của hồ sơ không khả thi ở mốc → R12 không kiểm ở mốc đó.
- **Cơ sở:** md:2-cla: với λ của hồ sơ, điểm biên tối ưu là mức rủi ro hồ sơ chấp nhận; số 6/8/10% cũ không có nguồn (A4 ghi "chưa có nguồn"). Thay số tự đặt bằng đại lượng suy ra từ λ đã có.
- **Giả định:** lấy CVaR tham số (không phải lịch sử) và lấy đúng điểm của hồ sơ (không cộng biên) là lựa chọn của người làm (GIẢ ĐỊNH). Số trong `cvar95_limit` vẫn được chấp nhận làm ghi đè. Hệ quả theo định nghĩa: chính phương án của hồ sơ không bao giờ dính R12 (CVaR bằng hạn mức), phương án rủi ro hơn trên biên (θ lớn hơn) luôn dính; R12 còn có ý nghĩa với HOLD và MAX_RET (review p22 #2).
- **Ảnh hưởng:** R12 chỉ là cảnh báo trong quyết định hệ luật (A100, `r12_reduce_risk: false`), nên **không** đổi NAV backtest; đổi cảnh báo hiển thị, state gửi Jev và số lần R12 trong báo cáo luật.

## A109 — Bộ luật v2: mỗi ngưỡng có nguồn hoặc chứng minh (rules-v2, 2026-12-10)
- **Quy tắc:** R06 g_max 40% cho mọi hồ sơ; R10 cảnh báo khi U_k(phương án) < U_k(HOLD) (`turnover_warn: auto`, số = ghi đè của người dùng); R11 < 6 mã hoặc HHI > 0,11; R13 khi không nhận định nào qua kiểm định; R14 so với đỉnh 252 phiên, ngưỡng `auto` = 1 − exp(−1,96·σ_năm), chỉ cảnh báo (`portfolio.r14_reduce_risk: false`). Quyết định hệ luật = argmax U_k.
- **Cơ sở:** `research/rules-v2.md`; chứng minh R07, R11, R14 ở Phụ lục A của báo cáo; nguồn luật và biểu phí ở mục 3.2 của báo cáo.
- **Công bố:** R14 được sửa SAU khi đã biết ablation 08/12 (bỏ R12+R14 làm Sharpe R tăng). Sharpe R / R_B4 (Jev OFF): 0,417 / 0,315 (p22b, p22p) → 0,584 / 0,582 (run `r2_20261210_b`, `r2_20261210_p`, replay view của p22, không huấn luyện lại, không gọi Jev). Không phải bằng chứng ngoài mẫu.
- **Ảnh hưởng:** giá trị nhập tay của người dùng (CVaR, drawdown, turnover) vẫn dùng được; kết quả cổng Jev (`p18v4`) chạy trước thay đổi này và chưa chạy lại.
- **Cập nhật 14/12 (p24):** cổng Jev đã chạy lại trên hệ thống cuối (luật v2), run `jevS_p24v4h_*`, `jevE_p24v4h_*`; xem A110.

## A110 — Hoàn thiện bản nộp: cổng Jev trên hệ thống cuối, chẩn đoán D1–D3, số lô trên giá điều chỉnh (p24-hoan-thien, 2026-12-14)
- **Jev:** quy trình và tiêu chí K1–K6 y hệt `p18v4` (A98), bộ câu hỏi v4, mô hình `typesafe/jev-1.14-20261014` qua API Decisions (chốt chặn A93 bảo đảm không dùng mô hình khác), view của `p22b`/`p22p`, luật v2, rổ historical, end 2026-11-23. Hiệu chỉnh trong mẫu: 97/98 câu trả lời ở bin [0; 0,3) → θ_hi 0,6, θ_lo 0,2 (`config/jev_thresholds_v4.yaml`; bản p18v4 lưu ở `data/backup/jev_thresholds_v4_p18v4.yaml`). AUC ngoài mẫu 0,500; cổng tái cân bằng 111/111 mốc nên J ≡ B3, J_B4 ≡ B4 (NAV trùng tuyệt đối). Run `jevS_p24v4_*` chạy nhầm rổ current: không hợp lệ, giữ trong DB, không dùng.
- **Chẩn đoán (đăng ký trước, chỉ báo cáo):** D1 hệ luật theo mục tiêu, D2 mốc dự báo tuyến tính, D3 đối chứng dương với nhận định oracle có nhiễu; `scripts/run_p24_diagnostics.py`, `reports/p24_diagnostics.md`. Không đổi tham số nào theo kết quả.
- **Giả định số lô (GĐ8 của báo cáo):** backtest tính số cổ phiếu mỗi lệnh trên giá đã điều chỉnh cổ tức (`adj_close = close` của VCI, điều chỉnh ngược). Lợi suất đúng; ở các năm đầu giá điều chỉnh thấp hơn giá giao dịch khi đó nên số lô và ngưỡng lệnh tối thiểu có thể lệch nhẹ. Chưa đo độ lớn.
- **Bảng tổng hợp:** `scripts/run_stats.py --override STRAT=RUN` (lấy R/R_B4 từ run replay luật v2) và thêm B6 vào danh sách thử của DSR (N = 67); `scripts/final_results.py --jev-run/--jev-b4-run` (run Jev v4 bị `latest_runs` bỏ qua vì settings giữ `questions_version: v3` cho ứng dụng).

## A112 — Jev định tuyến câu hỏi tự do của trang Trợ lý (jev-router, 2026-12-17)
- **Vai trò:** Jev xếp câu người dùng gõ vào 1 trong 7 lớp (6 câu hỏi nhanh có câu trả lời mẫu + `khac`); lớp mẫu với p ≥ θ → câu trả lời mẫu `offline_answer` (số lấy từ công cụ đọc CSDL), còn lại → trợ lý sinh văn bản như cũ. Đúng loại việc TypeSafe mô tả cho Jev (phán đoán nguyên tử: định tuyến, phân loại), không chạm tỷ trọng, quyết định hay luật. Cổng Q_TRADE (A110) giữ nguyên.
- **Giả định:** bộ 200 câu có nhãn (`config/jev_router/questions_v1.csv`) do người làm đồ án viết và gán nhãn khi viết, đại diện cho câu hỏi thật của người dùng; chưa có câu hỏi thật đủ nhiều để thay. Quy tắc nhãn và tiêu chí K1, K2 ghi trước lần gọi Jev đầu (PROGRESS.md, Task jev-router).
- **Ngưỡng:** θ = 0,5, chọn trên nửa dev theo quy tắc đăng ký trước (nhỏ nhất trong {0,5…0,9} có tỷ lệ trả lời sai mẫu ≤ 5%); không chỉnh theo kết quả test. Câu Jev lỗi tính là `khac`.
- **Kết quả:** run `jevR_p27`, `reports/p27_jev_router.md`. Lời gọi từ trang Trợ lý ghi vào `dss.jev_calls` với run_id `assistant_router`, dùng chung trần `JEV_BUDGET_USD`; không có khoá thì không gọi.

## A113 — Jev đọc tiêu đề tin theo mã: kiểm vai trò và kiểm dự báo (jevN_p28, 2026-12-17)
- Chỉ SHADOW, không vào quyết định. Quy trình, nhãn và tiêu chí K0–K3 ghi trước lần gọi Jev đầu tiên; mã `app/backtest/jev_news.py`, `scripts/run_jev_news.py`, kết quả `reports/p28_jev_news.md`.
- Tin từ endpoint web không chính thức của CafeF (`Events_RelatedNews_New.aspx`, `app/data/news_sources.py`); giờ đăng theo trang, tin chỉ có ngày ghi 00:00. Mục "tin liên quan" có cả bài chung về ngành, thị trường.
- 200 nhãn kiểm tra vai trò (`config/jev_news/labels_v1.csv`) do tác giả gán trước khi gọi Jev, một người gán, không đo độ đồng thuận.
- Mỗi mã ở mỗi mốc chỉ lấy tối đa 10 tin mới nhất trong 20 phiên tới t (giới hạn chi phí). Mô hình nền của Jev có thể đã thấy tin 2018–2026 khi huấn luyện.
- Giao dịch nội bộ VCI dùng `publicDate` (có thể muộn hơn ngày đăng ký) để không nhìn trước.

## A114 — Cảnh báo mềm từ tin trên trang Khuyến nghị (news-alerts, 2026-12-18)
- Jev xếp loại tiêu đề tin của các mã đang giữ hoặc sẽ giữ đúng như cách đã kiểm ở A113 (bộ v6, mỗi mã một lời gọi, tối đa 10 tin mới nhất trong 20 phiên tới ngày dữ liệu). Cảnh báo = tin mà lựa chọn của Jev là `tin_xau_cho_co_dong`; không thêm ngưỡng mới.
- Chỉ để tham khảo: không đổi tỷ trọng, không vào hệ luật, cổng Jev hay backtest. Kết quả A113 cho thấy điểm tin không dự báo được lợi suất vượt trội 20 phiên (AUC ngoài mẫu 0,517, p = 0,10), nên cảnh báo không được trình bày như tín hiệu giao dịch.
- Lỗi Jev hay thiếu khoá → tin chưa có nhãn, không coi là trung tính; trang ghi số tin đã xếp loại trên tổng số tin trong cửa sổ.
- Cập nhật: `python -m app.dss.monitoring.news_alerts update` (trình khởi động gọi sau khi cập nhật giá) tải trang tin mới của rổ hiện hành rồi gán nhãn tin chưa có nhãn; lời gọi ghi `dss.jev_calls` với run_id `news_live`, dùng chung trần `JEV_BUDGET_USD`. Nhãn lưu ở `dss.news_labels`; tin đã có nhãn không hỏi lại.
