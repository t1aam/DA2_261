# DSS-Jev VN30: hệ hỗ trợ ra quyết định tối ưu hóa danh mục đầu tư theo thời gian thực

Đồ án 2, Khoa Toán - Tin, Đại học Bách khoa Hà Nội.
Sinh viên: Nguyễn Thành Lâm. Giảng viên hướng dẫn: TS. Trần Ngọc Thăng.

## 1. Giới thiệu

Cứ mỗi 20 phiên, hệ thống trả lời ba câu hỏi cho nhà đầu tư trên rổ VN30: có nên thay đổi danh mục không, chuyển sang tỷ trọng
nào và đặt lệnh gì. Danh mục là long-only, có trần tỷ trọng theo mã và theo ngành, lô 100, thanh toán T+2, phí và thuế. Khuyến
nghị kèm lời giải thích và chỉ được thực hiện khi người dùng phê duyệt.

Lõi của hệ thống là chuỗi LSTM hoặc Hypernetwork-LSTM → nhận định → Black–Litterman → tối ưu CLA/QP → 14 luật → cổng quyết định
Jev. Thiết kế tách vai trò giữa toán học và mô hình quyết định Jev `typesafe/jev-1.14`:

- mọi điều kiện kiểm được bằng số, gồm ràng buộc, rủi ro và tính khả thi của lệnh, do mã tất định bảo đảm;
- Jev chỉ trả lời có nên chuyển sang phương án đích không, trong tập phương án đã qua luật cứng; Jev không tạo hay sửa tỷ trọng;
- câu trả lời không đủ tin cậy bị từ chối, Jev lỗi thì quyết định chuyển về hệ luật;
- mọi đại lượng tại ngày t chỉ dùng dữ liệu đến ngày t.

## 2. Chức năng

Giao diện Streamlit gồm 9 trang, có chế độ Cơ bản và Chuyên gia. Giao diện React có cùng 9 trang, gọi cùng mã Python qua API
FastAPI.

| Trang | Nội dung |
|---|---|
| Tổng quan | Diễn biến VN30 theo tuần, tháng, quý |
| Thiết lập | Vốn, 4 câu hỏi khẩu vị rủi ro, danh mục đang giữ |
| Phương án danh mục | Biên hiệu quả và các phương án đã qua luật cứng |
| Kịch bản | Sốc VN30, ngành, mã; stress theo các đợt sụt giảm lịch sử; đổi hồ sơ rủi ro; Monte Carlo, VaR, CVaR |
| Khuyến nghị | Quyết định, tỷ trọng, lệnh lô 100, lời giải thích, tin cần lưu ý; xuất Excel, PDF. Chế độ Chuyên gia hiện thêm tập phương án, kết quả 14 luật và trạng thái cổng Jev |
| Backtest và đánh giá | So sánh các chiến lược trên dữ liệu lịch sử |
| Dữ liệu và mô hình | Chất lượng dữ liệu, nhận định của mô hình, phiên bản mô hình, lịch sử gọi Jev |
| Theo dõi danh mục | Lãi lỗ theo giá trong phiên hoặc giá đóng cửa |
| Trợ lý | Hỏi đáp về khuyến nghị và dữ liệu |

Giá ngày được cập nhật từ API VCI, dữ liệu bắt đầu từ 05/01/2015. Trong giờ giao dịch, hệ thống lấy giá khoảng 15 giây một lần
và chạy lại vòng quyết định trong phiên, mỗi vòng mất 24,5 ms. Khuyến nghị trong phiên chỉ để tham khảo; khuyến nghị chính thức
chốt theo giá đóng cửa.

## 3. Kiến trúc

Một phiên quyết định đi qua 9 bước:

1. Dữ liệu: giá, chỉ số, vốn hóa và rổ VN30 từ API VCI; luật R01, R02 kiểm tra chất lượng và độ trễ dữ liệu.
2. Bối cảnh: mọi truy vấn dữ liệu thị trường đi qua một hàm duy nhất `load_panel(as_of)`.
3. Dự báo: LSTM hoặc Hypernetwork-LSTM, 5 seed, sinh nhận định kèm độ bất định lấy từ sai số ngoài mẫu. Hai kiểm định kỹ năng,
   cho cả mô hình và cho từng mã, loại nhận định không có ý nghĩa thống kê.
4. Black–Litterman: ma trận hiệp phương sai Ledoit–Wolf và tiên nghiệm cân bằng cho phân phối hậu nghiệm.
5. Tối ưu: đường tới hạn hoặc QP cho 6 phương án HOLD, MIN_VAR, CONSERVATIVE, BALANCED, GROWTH, MAX_RET.
6. Hệ luật: 9 luật cứng loại phương án không khả thi, 5 luật mềm cho quyết định của hệ luật.
7. Cổng Jev: xác suất của Jev được hiệu chỉnh rồi so với hai ngưỡng, vùng giữa bị từ chối. Cổng có ba chế độ OFF, SHADOW, ENFORCE.
8. Luật cứng lần cuối và sinh lệnh: lô 100, bán trước mua sau, T+2.
9. Người dùng phê duyệt; quyết định, lệnh và lời gọi Jev được lưu vết trong DuckDB.

Jev còn làm hai việc chỉ đọc, không chạm tới tỷ trọng: xếp câu hỏi tự do ở trang Trợ lý vào 6 câu hỏi mẫu, và xếp loại tiêu đề
tin CafeF của các mã đang giữ hoặc sẽ giữ thành tốt, xấu hay trung tính để cảnh báo ở trang Khuyến nghị.

Mã nguồn chia năm lớp: giao diện, điều phối, nghiệp vụ, dữ liệu và dịch vụ ngoài. Lớp nghiệp vụ gồm các hàm thuần nên kiểm thử
được độc lập. Dịch vụ ngoài chỉ được gọi qua hai mô-đun kết nối, một cho VCI và một cho Jev qua OpenRouter. Vì DuckDB chỉ cho
một tiến trình ghi, giá trong phiên được ghi vào một CSDL SQLite riêng.

## 4. Kết quả

Kiểm thử cuốn chiếu từ 02/01/2018 đến 23/11/2026 gồm 111 mốc tái cân bằng, rổ VN30 theo từng thời kỳ, đủ chi phí giao dịch,
lãi suất phi rủi ro bằng 0. Không chiến lược nào vi phạm luật cứng.

| Chiến lược | Lợi suất năm | Sharpe | Sụt giảm tối đa |
|---|---:|---:|---:|
| Trọng số đều | 6,55% | 0,415 | 48,26% |
| Markowitz trên dữ liệu lịch sử | 2,20% | 0,209 | 54,14% |
| Trọng số theo vốn hóa | 11,23% | 0,630 | 38,08% |
| Black–Litterman với LSTM | 11,57% | 0,656 | 37,95% |
| Black–Litterman với Hypernetwork-LSTM | 11,54% | 0,651 | 37,16% |
| Hệ luật trên LSTM | 9,97% | 0,584 | 41,03% |
| Hệ luật trên Hypernetwork-LSTM | 9,97% | 0,582 | 41,09% |
| Hệ đầy đủ có cổng Jev | 11,57% | 0,656 | 37,95% |

Nguồn: `reports/tables/final_results.md`, mỗi dòng ghi `run_id` của lần chạy trong cơ sở dữ liệu.

- Black–Litterman tăng Sharpe thêm 0,447 so với Markowitz, p = 0,042. Mức tăng này chủ yếu đến từ tiên nghiệm cân bằng: kiểm
  định kỹ năng loại gần hết nhận định, và hai mô hình không khác danh mục theo vốn hóa có ý nghĩa thống kê.
- Hệ luật giảm chi phí cả kỳ từ 4,6% xuống 2,5% vốn ban đầu nhưng làm Sharpe giảm khoảng 0,07 và không giảm được sụt giảm tối đa.
- Xác suất của Jev không phân biệt được lúc nên chuyển với lúc nên giữ, AUC ngoài mẫu 0,500. Sau hiệu chỉnh cổng luôn tái cân
  bằng nên hệ đầy đủ trùng Black–Litterman với LSTM. Cổng vẫn bảo đảm an toàn: Jev không sửa được tỷ trọng và không có vi phạm
  luật cứng.
- Khi câu trả lời nằm trong dữ liệu đầu vào, Jev làm tốt: định tuyến đúng 99 trên 100 câu hỏi kiểm tra của trang Trợ lý và xếp
  loại đúng 85,0% trên 200 tiêu đề tin gán tay, khoảng tin cậy 95% là 79,4–89,3%. Điểm tin không dự báo được lợi suất 20 phiên,
  AUC ngoài mẫu 0,517 với p = 0,10, nên nhãn tin chỉ dùng làm cảnh báo mềm.
- Không chiến lược nào có Deflated Sharpe đạt 0,95; cao nhất là Black–Litterman với LSTM, 0,806.

Đồ án không tìm ra chiến lược thắng thị trường. Đóng góp chính là một quy trình ra quyết định có kiểm soát, trong đó từng tầng
được kiểm định riêng và con người quyết định cuối cùng. Phân tích đầy đủ ở chương 4 của báo cáo Đồ án 2.

## 5. Cài đặt và chạy

### Lấy mã nguồn

- Cách nên dùng: tải tệp `DSS_Jev_VN30_<ngày>.zip` ở mục Releases của repo. Gói có sẵn cơ sở dữ liệu, mô hình đã huấn luyện và
  giao diện React đã build.
- Clone repo: `git clone https://github.com/t1aam/DA2_261.git`. Repo không chứa cơ sở dữ liệu, khoảng 190 MB, và bản build React:
  - chép `data/dss_vn30.duckdb` từ tệp zip ở Releases vào thư mục `data/` của bản clone;
  - muốn dùng giao diện React thì cài Node.js 22.12 trở lên hoặc 20.19+, rồi chạy `cd web`, `npm ci`, `npm run build`.

### Yêu cầu

- Windows 10 hoặc 11, 64-bit; khoảng 3 GB đĩa trống cho thư viện Python.
- Python 3.12 64-bit, tải tại https://www.python.org/downloads/; bản cài mặc định có sẵn lệnh `py`.
- Internet khi cài đặt. Khi chạy, Internet dùng để cập nhật giá mới; không có Internet thì hệ thống chạy ở chế độ demo.

### Các bước

1. Giải nén gói vào một thư mục bất kỳ, hoặc dùng bản clone đã chép cơ sở dữ liệu.
2. Nhấp đúp `CaiDat.bat`. Bước này tải vài trăm MB thư viện, riêng PyTorch bản CPU là 127 MB; thư mục `.venv` sau khi cài chiếm
   khoảng 1,6 GB. Trên máy thử, khi pip đã có sẵn bộ đệm, bước này mất 6 phút. Cài xong cửa sổ báo "Cai dat xong".
3. Nhấp đúp `ChayStreamlit.bat`. Trình khởi động lần lượt:
   - cập nhật giá VN30 tới phiên mới nhất từ VCI;
   - tải tin CafeF mới của các mã trong rổ;
   - nếu có phiên mới, fit lại nhận định của LSTM và Hypernetwork-LSTM cho ngày mới nhất, trên máy thử mất khoảng 9 phút;
   - mở trình duyệt tại http://127.0.0.1:8501. Giao diện chỉ mở được từ chính máy này.

   Giữ cửa sổ dòng lệnh mở trong lúc dùng; nhấn Ctrl+C trong cửa sổ đó để dừng.
4. Muốn dùng giao diện React thì dừng Streamlit rồi nhấp đúp `ChayReact.bat`, địa chỉ http://127.0.0.1:8600. Mỗi lúc chỉ chạy
   một giao diện vì DuckDB chỉ cho một tiến trình ghi.

Trình tự thử gợi ý: trang Thiết lập để nhập vốn và trả lời câu hỏi khẩu vị rủi ro, bấm "Lưu thiết lập"; sang trang Khuyến nghị,
bấm "Chạy khuyến nghị"; đổi công tắc "Chế độ hiển thị" ở thanh bên sang Chuyên gia để xem tập phương án, kết quả 14 luật và
trạng thái cổng Jev.

### Chế độ demo

Luật cứng R01 chặn mọi khuyến nghị khi dữ liệu trễ quá 1 phiên. Nếu không cập nhật được giá do không có Internet hoặc VCI lỗi,
trình khởi động bật chế độ demo: ngày quyết định được giả lập là ngày sau phiên cuối có dữ liệu, giao diện hiện cảnh báo "Chế độ
demo" ở thanh bên của Streamlit hoặc đầu trang React. Mọi chức năng vẫn chạy như bình thường trên dữ liệu đó. Chạy demo ngay,
không cập nhật giá:

```
ChayStreamlit.bat --offline
```

Khi không có Internet, cửa sổ dòng lệnh in thông báo lỗi kết nối của bước cập nhật (VciError) rồi đi tiếp; đó là hành vi dự kiến.

### Jev và trợ lý hỏi đáp

Jev và trợ lý hỏi đáp gọi mô hình qua OpenRouter và tốn phí, nên gói không kèm khoá. Không có khoá, hệ thống vẫn chạy đủ:

- cổng Jev ở chế độ OFF, đặt ở `jev.mode` trong `config/settings.yaml`, và quyết định cuối do hệ luật đưa ra;
- kết quả Jev đã chạy thật trong các lần backtest có sẵn trong cơ sở dữ liệu, xem ở trang Backtest và đánh giá và mục "Lịch sử gọi
  Jev" của trang Dữ liệu và mô hình;
- trang Trợ lý trả lời 6 câu hỏi nhanh bằng câu trả lời sinh trực tiếp từ dữ liệu, không dùng mô hình ngôn ngữ;
- mục Tin cần lưu ý dùng nhãn tin có sẵn tới ngày đóng gói; tin tải về sau chỉ được Jev xếp loại khi có khoá.

Để bật Jev và trợ lý: tạo khoá tại https://openrouter.ai/keys, chép `.env.example` thành `.env` trong thư mục gốc, điền
`OPENROUTER_API_KEY` và `JEV_BUDGET_USD` rồi mở lại giao diện. `JEV_BUDGET_USD` và `ASSISTANT_BUDGET_USD` là trần chi phí tính
bằng USD; chưa đặt `JEV_BUDGET_USD` thì Jev không được gọi, chưa đặt `ASSISTANT_BUDGET_USD` thì trợ lý dùng mức 0,5. Tiêu hết trần
thì chức năng tự khoá. Xếp loại tin cần mỗi mã một lời gọi, khoảng 0,004 USD cho cả rổ. Tệp `.env` nằm trong `.gitignore`, không
đưa lên GitHub.

### Chạy bằng dòng lệnh

Từ thư mục gốc của gói, trong PowerShell:

```powershell
.venv\Scripts\python.exe scripts\launch.py --help                     # các tuỳ chọn: --ui, --offline, --no-fit, --no-browser, --port
.venv\Scripts\python.exe -m app.data.jobs run_daily                   # chỉ cập nhật giá
.venv\Scripts\python.exe scripts\prepare_demo.py                      # chỉ fit lại nhận định cho ngày mới nhất
.venv\Scripts\python.exe -m streamlit run app\ui\Home.py              # mở Streamlit trực tiếp, không qua trình khởi động
```

Các script thực nghiệm trong `scripts/` dùng để tái lập kết quả ở mục 4: backtest, tinh chỉnh siêu tham số, đánh giá Jev. Chúng
chạy lâu, có script tốn phí gọi API, và không cần cho việc chạy ứng dụng.

### Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| "Khong tim thay Python 3.12" | Cài Python 3.12 64-bit rồi chạy lại `CaiDat.bat` |
| `pip` báo lỗi mạng | Kiểm tra Internet hoặc proxy, chạy lại `CaiDat.bat`; phần đã tải không phải tải lại |
| "Không mở được cơ sở dữ liệu" | Đang có một cửa sổ giao diện khác chạy; đóng nó rồi chạy lại |
| Cổng 8501 hoặc 8600 đã bị dùng | Thêm `--port 8502` sau tên file .bat khi chạy từ dòng lệnh |
| Mở Streamlit trực tiếp, trang Khuyến nghị báo bị chặn bởi R01 | Dữ liệu trễ; mở qua file .bat để trình khởi động cập nhật giá hoặc bật chế độ demo |

## 6. Kiểm thử

- Nhấp đúp `KiemThu.bat`. Bộ test dùng cơ sở dữ liệu tạm và mô hình giả, không ghi vào `data/dss_vn30.duckdb`. Trên máy thử bộ
  test chạy khoảng 5 phút, kết quả `1501 passed, 5 skipped`. Năm test bỏ qua vì môi trường: Windows không có `make` và
  `signal.SIGALRM`, chưa cài `pypdf`, gói không kèm bản sao CSDL phát triển `data/ui_dev_copy.duckdb`, và một test đo thời gian
  chỉ chạy khi đặt `RUN_SLOW=1`.
- Bộ test gồm test dữ liệu, mô hình, tối ưu, hệ luật, cổng Jev, kiểm thử chiến lược, giao diện, đầu cuối và test tấn công trong
  `tests/attack/`. Lời gọi Jev trong test dùng mô hình giả, không tốn phí.
- Test giao diện React, cần Node.js: `cd web`, `npm ci`, rồi `npm run test`.

## 7. Cấu trúc thư mục

| Thành phần | Nội dung |
|---|---|
| `CaiDat.bat`, `ChayStreamlit.bat`, `ChayReact.bat`, `KiemThu.bat` | Cài đặt, mở giao diện Streamlit, mở giao diện React, chạy test |
| `app/data` | Tải giá VCI, tin CafeF, tác vụ cập nhật hằng ngày |
| `app/db` | Lược đồ DuckDB và hàm truy cập dữ liệu `load_panel(as_of)` |
| `app/models` | LSTM, Hypernetwork-LSTM, sinh nhận định, huấn luyện lại |
| `app/dss` | Black–Litterman, CLA/QP, 14 luật, cổng Jev, sinh lệnh, phiên quyết định |
| `app/backtest` | Kiểm thử cuốn chiếu, kiểm định thống kê, báo cáo |
| `app/ui`, `app/api`, `web/` | Giao diện Streamlit, API FastAPI, giao diện React; `web/dist` là bản đã build, chỉ có trong tệp zip |
| `scripts/` | Script thực nghiệm và `launch.py`, trình khởi động mà các file .bat gọi |
| `tests/` | Bộ test pytest |
| `config/` | Tham số hệ thống `settings.yaml`, 14 luật `rules.yaml`, bộ câu hỏi Jev |
| `docs/ASSUMPTIONS.md` | Bảng giả định của hệ thống: ngưỡng luật, ánh xạ hồ sơ rủi ro sang λ, phí |
| `data/dss_vn30.duckdb` | Giá VN30 từ 05/01/2015, tin CafeF, kết quả backtest và lời gọi Jev; chỉ có trong tệp zip |
| `runs/models/` | Mô hình đã huấn luyện mà trang Dữ liệu và mô hình hiển thị |
| `reports/tables/` | Bảng kết quả thực nghiệm, gồm các bảng mà trang Backtest và trang Trợ lý đọc |
| `GIT_COMMIT` | Mã commit nguồn của bản gửi, ghi kèm mỗi lần chạy vào cơ sở dữ liệu; chỉ có trong tệp zip, bản clone đọc từ git |

## 8. Giấy phép

MIT, xem `LICENSE`.
