# DSS-Jev VN30: hướng dẫn cài đặt và chạy thử

Hệ hỗ trợ quyết định tối ưu danh mục VN30 theo thời gian thực: Hypernetwork-LSTM → nhận định → Black–Litterman → CLA/QP → 14 luật
cứng → cổng quyết định Jev. Đồ án 2 của Nguyễn Thành Lâm, GVHD TS. Trần Ngọc Thăng.

## 0. Lấy mã nguồn

- **Cách 1 (nên dùng):** vào mục **Releases** của repo, tải tệp `DSS_Jev_VN30_<ngày>.zip`. Gói có sẵn cơ sở dữ liệu, mô hình đã
  huấn luyện và giao diện React đã build; giải nén rồi làm theo mục 3.
- **Cách 2:** `git clone https://github.com/t1aam/DA2_261.git`. Repo không chứa cơ sở dữ liệu (khoảng 190 MB) và bản build React:
  - chép `data/dss_vn30.duckdb` từ tệp zip ở Releases vào thư mục `data/` của bản clone;
  - muốn dùng giao diện React thì cài Node.js 22.12 trở lên (hoặc 20.19+) rồi chạy `cd web`, `npm ci`, `npm run build`.

## 1. Nội dung gói

| Thành phần | Ghi chú |
|---|---|
| `CaiDat.bat` | Cài đặt lần đầu |
| `ChayStreamlit.bat` | Mở giao diện chính (Streamlit, 9 trang) |
| `ChayReact.bat` | Mở giao diện React (cùng 9 trang, cùng mã Python phía sau) |
| `KiemThu.bat` | Chạy bộ test tự động |
| `app/` | Mã nguồn: `data` (tải giá VCI), `db` (DuckDB), `models` (LSTM, Hypernetwork-LSTM), `dss` (Black–Litterman, CLA/QP, luật, Jev), `backtest`, `ui` (Streamlit), `api` (FastAPI) |
| `web/` | Mã nguồn giao diện React; `web/dist` là bản đã build sẵn (chỉ có trong tệp zip) |
| `scripts/` | Script thực nghiệm và `launch.py` (trình khởi động mà các file .bat gọi) |
| `tests/` | Bộ test pytest |
| `config/` | Tham số hệ thống (`settings.yaml`), 14 luật (`rules.yaml`), bộ câu hỏi Jev |
| `docs/ASSUMPTIONS.md` | Bảng giả định của hệ thống (ngưỡng luật, ánh xạ hồ sơ rủi ro → λ, phí, …) |
| `data/dss_vn30.duckdb` | Cơ sở dữ liệu: giá VN30 từ 05/01/2015, kết quả backtest, nhận định đã fit cho phiên mới nhất trong gói (chỉ có trong tệp zip) |
| `runs/models/` | Mô hình đã huấn luyện mà trang 7 hiển thị |
| `reports/tables/` | Bảng kết quả mà trang 6 và trang Trợ lý đọc |
| `GIT_COMMIT` | Mã commit nguồn của bản gửi, được ghi kèm mỗi lần chạy vào cơ sở dữ liệu (chỉ có trong tệp zip; bản clone đọc từ git) |

## 2. Yêu cầu

- Windows 10 hoặc 11, 64-bit; khoảng 3 GB đĩa trống cho thư viện Python.
- Python 3.12 64-bit, tải tại https://www.python.org/downloads/ (bản cài mặc định có sẵn lệnh `py`).
- Internet khi cài đặt. Khi chạy, Internet dùng để cập nhật giá mới; không có Internet thì hệ thống chạy ở chế độ demo (mục 4).

## 3. Cài đặt và chạy

1. Giải nén gói vào một thư mục bất kỳ (hoặc dùng bản clone đã chép cơ sở dữ liệu, mục 0).
2. Nhấp đúp `CaiDat.bat`. Bước này tải vài trăm MB thư viện, riêng PyTorch bản CPU là 127 MB; thư mục `.venv` sau khi cài chiếm
   khoảng 1,6 GB. Trên máy thử, khi pip đã có sẵn bộ đệm, bước này mất 6 phút. Cài xong cửa sổ báo "Cai dat xong".
3. Nhấp đúp `ChayStreamlit.bat`. Trình khởi động lần lượt:
   - cập nhật giá VN30 tới phiên mới nhất từ VCI;
   - nếu có phiên mới, fit lại nhận định của LSTM và Hypernetwork-LSTM cho ngày mới nhất, trên máy thử mất khoảng 9 phút;
   - mở trình duyệt tại http://127.0.0.1:8501. Giao diện chỉ mở được từ chính máy này.

   Giữ cửa sổ dòng lệnh mở trong lúc dùng; nhấn Ctrl+C trong cửa sổ đó để dừng.
4. Muốn dùng giao diện React thì dừng Streamlit rồi nhấp đúp `ChayReact.bat` (http://127.0.0.1:8600). Mỗi lúc chỉ chạy một giao
   diện vì DuckDB chỉ cho một tiến trình ghi.

## 4. Chế độ demo

Luật cứng R01 chặn mọi khuyến nghị khi dữ liệu trễ quá 1 phiên. Nếu không cập nhật được giá (không có Internet, VCI lỗi), trình
khởi động bật chế độ demo: ngày quyết định được giả lập là ngày sau phiên cuối có dữ liệu, giao diện hiện cảnh báo "Chế độ demo"
ở thanh bên (Streamlit) hoặc đầu trang (React). Mọi chức năng vẫn chạy như bình thường trên dữ liệu đó. Chạy demo ngay, không cập
nhật giá:

```
ChayStreamlit.bat --offline
```

Khi không có Internet, cửa sổ dòng lệnh in thông báo lỗi kết nối của bước cập nhật (VciError) rồi đi tiếp; đó là hành vi dự kiến.

## 5. Gợi ý trình tự thử

1. **Tổng quan**: diễn biến VN30 theo tuần, tháng, quý.
2. **Thiết lập**: nhập vốn, trả lời 4 câu hỏi khẩu vị rủi ro, nhập danh mục đang giữ (nếu có), bấm "Lưu thiết lập".
3. **Khuyến nghị**: bấm "Chạy khuyến nghị" để xem quyết định, tỷ trọng, lệnh lô 100, lời giải thích, tin cần lưu ý; tải Excel hoặc PDF.
4. Đổi công tắc "Chế độ hiển thị" ở thanh bên sang **Chuyên gia** để xem tập phương án, kết quả 14 luật và trạng thái cổng Jev.
5. **Phương án danh mục**: biên hiệu quả và các phương án đã qua luật cứng. Jev chỉ chọn trong tập này, không tạo tỷ trọng.
6. **Kịch bản**: sốc VN30, ngành, mã; stress theo các đợt sụt giảm lịch sử; what-if đổi hồ sơ rủi ro; Monte Carlo, VaR/CVaR.
7. **Backtest và đánh giá**: so sánh các chiến lược trên dữ liệu lịch sử.
8. **Theo dõi danh mục**: lãi lỗ theo giá trong phiên (trong giờ giao dịch) hoặc giá đóng cửa.
9. **Trợ lý**: hỏi đáp về khuyến nghị và dữ liệu.

## 6. Jev và trợ lý hỏi đáp

Hai chức năng này gọi mô hình qua OpenRouter và tốn phí, nên gói không kèm khoá. Jev là mô hình quyết định không sinh văn bản: chỉ trả lời câu hỏi có kiểu bằng xác suất; trợ lý hỏi đáp dùng mô hình ngôn ngữ. Không có khoá, hệ thống vẫn chạy đủ:

- Cổng Jev ở chế độ OFF (`config/settings.yaml`, `jev.mode`): quyết định cuối do hệ luật đưa ra.
- Kết quả Jev đã chạy thật trong các lần backtest nằm sẵn trong cơ sở dữ liệu: xem ở trang **Backtest và đánh giá** và mục
  "Lịch sử gọi Jev" của trang **Dữ liệu và mô hình**.
- Trang **Trợ lý** chuyển sang chế độ trả lời mẫu: 6 câu hỏi nhanh, trong đó có "Jev quyết định thế nào và có hiệu quả không?";
  câu trả lời sinh trực tiếp từ dữ liệu, không dùng mô hình ngôn ngữ.

Muốn hỏi Jev trực tiếp cho phiên hiện tại (mục "Hỏi Jev (tham khảo)" ở trang Khuyến nghị, chế độ Chuyên gia) và hỏi tự do ở
trang Trợ lý: tạo khoá tại https://openrouter.ai/keys, chép `.env.example` thành `.env` trong thư mục gốc, điền
`OPENROUTER_API_KEY` rồi mở lại giao diện. `JEV_BUDGET_USD` và `ASSISTANT_BUDGET_USD` (không đặt thì 0,5) là trần chi phí tính
bằng USD; tiêu hết trần thì chức năng tự khoá. Tệp `.env` đã nằm trong `.gitignore`, không đưa lên GitHub.

Khi có khoá, câu hỏi tự do ở trang Trợ lý đi qua Jev trước: Jev xếp câu hỏi vào một trong 6 câu hỏi nhanh với xác suất từ 0,5 thì
câu trả lời mẫu sinh từ dữ liệu được dùng; còn lại mô hình ngôn ngữ trả lời. Trên 100 câu kiểm tra, Jev xếp đúng 99 câu
(`reports/tables/p27_jev_router_rows.csv`, cấu hình `config/jev_router/`).

Mục **Tin cần lưu ý** ở trang Khuyến nghị liệt kê tin CafeF của các mã đang giữ hoặc sẽ giữ mà Jev xếp là xấu cho cổ đông (10 tin
mới nhất mỗi mã trong 20 phiên). Mục này chỉ để tham khảo, không đổi tỷ trọng hay quyết định. Trên 200 tiêu đề gán tay, Jev xếp
đúng 85%; điểm tin không dự báo được lợi suất (AUC ngoài mẫu 0,517), nên không dùng làm tín hiệu giao dịch
(`reports/tables/p28_jev_news_scores.csv`, nhãn `config/jev_news/labels_v1.csv`). Gói có sẵn nhãn của tin tới ngày đóng gói; khi
`ChayStreamlit.bat` hoặc `ChayReact.bat` cập nhật dữ liệu, tin mới được tải và chỉ được Jev xếp loại nếu có khoá (mỗi mã một lời
gọi, khoảng 0,004 USD cho cả rổ).

## 7. Kiểm thử

- Nhấp đúp `KiemThu.bat`. Bộ test dùng cơ sở dữ liệu tạm và mô hình giả, không ghi vào `data/dss_vn30.duckdb`. Trên máy thử
  bộ test chạy khoảng 5 phút, kết quả `1501 passed, 5 skipped`. Năm test bỏ qua vì môi trường: Windows không có `make` và
  `signal.SIGALRM`, chưa cài `pypdf`, gói không kèm bản sao CSDL phát triển `data/ui_dev_copy.duckdb`, và một test đo thời gian
  chỉ chạy khi đặt `RUN_SLOW=1`.
- Test giao diện React, cần Node.js: `cd web`, `npm ci`, rồi `npm run test`.

## 8. Chạy bằng dòng lệnh

Từ thư mục gốc của gói, trong PowerShell:

```powershell
.venv\Scripts\python.exe scripts\launch.py --help                     # các tuỳ chọn: --ui, --offline, --no-fit, --no-browser, --port
.venv\Scripts\python.exe -m app.data.jobs run_daily                   # chỉ cập nhật giá
.venv\Scripts\python.exe scripts\prepare_demo.py                      # chỉ fit lại nhận định cho ngày mới nhất
.venv\Scripts\python.exe -m streamlit run app\ui\Home.py              # mở Streamlit trực tiếp, không qua trình khởi động
```

Các script thực nghiệm trong `scripts/` (backtest, tinh chỉnh siêu tham số, Jev) chạy lâu, có script tốn phí gọi API; chúng không
cần cho việc chạy thử ứng dụng.

## 9. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| "Khong tim thay Python 3.12" | Cài Python 3.12 64-bit rồi chạy lại `CaiDat.bat` |
| `pip` báo lỗi mạng | Kiểm tra Internet hoặc proxy, chạy lại `CaiDat.bat`; phần đã tải không phải tải lại |
| "Không mở được cơ sở dữ liệu" | Đang có một cửa sổ giao diện khác chạy; đóng nó rồi chạy lại |
| Cổng 8501 hoặc 8600 đã bị dùng | Thêm `--port 8502` sau tên file .bat khi chạy từ dòng lệnh |
| Mở Streamlit trực tiếp, trang Khuyến nghị báo bị chặn bởi R01 | Dữ liệu trễ; mở qua file .bat để trình khởi động cập nhật giá hoặc bật chế độ demo |

Kết quả thực nghiệm và hạn chế của hệ thống được trình bày ở chương 4 của báo cáo Đồ án 2.
