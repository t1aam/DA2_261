"""Chụp ảnh màn hình demo Streamlit (9 trang × 2 chế độ hiển thị + 2 trang ở bề rộng điện thoại) bằng Playwright + Google Chrome đã cài.
Thêm trang 9 Trợ lý (không có khoá thì bấm một câu hỏi nhanh → câu trả lời mẫu) và `--ask-jev` (trang 5 Chuyên gia bấm "Hỏi Jev").

Playwright KHÔNG nằm trong requirements.txt: dùng venv riêng.
    python3.11 -m venv ~/.venvs/shots && ~/.venvs/shots/bin/pip install playwright
    DUCKDB_PATH=<bản sao DB> PYTHONPATH=. streamlit run app/ui/Home.py --server.port 8599 --server.headless true
    ~/.venvs/shots/bin/python scripts/take_screenshots.py --url http://localhost:8599 --out reports/screenshots

Trang 5 bấm "Chạy khuyến nghị" (ghi một run live vào DB đang dùng) — chạy trên bản sao DB, không chạy trên DB thật.
Windows: `--channel msedge` nếu không có Chrome; đặt `DSS_DEMO_HOLDINGS="FPT:1000,VCB:800,HPG:3000"` cho tiến trình streamlit và
thêm `--no-fill` để không phải nhập danh mục bằng chuột. Trang Kịch bản chụp thêm từng tab (`4_kich_ban_tab<k>_<chế độ>.png`).
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = [("Tổng quan thị trường", "1_tong_quan"), ("Thiết lập", "2_thiet_lap"), ("Phương án danh mục", "3_phuong_an"),
         ("Kịch bản", "4_kich_ban"), ("Khuyến nghị", "5_khuyen_nghi"), ("Theo dõi danh mục", "8_theo_doi"), ("Trợ lý", "9_tro_ly"),
         ("Backtest và đánh giá", "6_backtest"), ("Dữ liệu và mô hình", "7_du_lieu_mo_hinh")]
QUICK_Q = "Khuyến nghị cho phiên tới là gì, vì sao?"


def settle(page, timeout=60_000):
    """Chờ Streamlit chạy xong script (biểu tượng 'Running' biến mất)."""
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(800)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_timeout(1200)


def shot(page, path, width):
    """Chụp trọn trang: Streamlit cuộn trong khung stMain nên full_page không đủ → nới khung nhìn theo chiều cao nội dung."""
    h = page.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); return m ? m.scrollHeight : 900; }")
    page.set_viewport_size({"width": width, "height": min(max(h + 40, 900), 8000)})
    settle(page)
    page.screenshot(path=str(path), full_page=True)
    page.set_viewport_size({"width": 1440, "height": 900})
    settle(page)


def goto(page, label):
    """Chuyển trang bằng liên kết ở thanh bên (giữ session_state, khác với page.goto)."""
    page.locator('[data-testid="stSidebarNav"] a', has_text=label).first.click()
    settle(page)


def set_mode(page, mode):
    """Chọn chế độ hiển thị của trang."""
    page.locator('[data-testid="stSidebar"] label', has_text=mode).first.click()
    settle(page)


HOLDINGS = (("FPT", "1000"), ("VCB", "800"), ("HPG", "3000"))


def fill_holdings(page, rows=HOLDINGS):
    """Nhập danh mục mẫu ở trang Thiết lập (bảng glide: nhấp dòng trống để thêm dòng, Esc, nhấp đúp ô rồi gõ) và bấm Lưu."""
    goto(page, "Thiết lập")
    page.set_viewport_size({"width": 1440, "height": 1600})
    ed = page.locator('[data-testid="stDataFrame"]').first
    for i, (ticker, shares) in enumerate(rows):
        box = ed.bounding_box()
        y = box["y"] + 53 + 35 * i
        for x, text in ((box["x"] + 150, ticker), (box["x"] + box["width"] - 100, shares)):
            if x == box["x"] + 150:
                page.mouse.click(x, y)
                page.wait_for_timeout(800)
                page.keyboard.press("Escape")
            page.mouse.dblclick(x, y)
            page.wait_for_timeout(600)
            page.keyboard.type(text, delay=30)
            page.keyboard.press("Enter")
            page.wait_for_timeout(600)
    page.keyboard.press("Escape")
    page.mouse.click(10, 10)
    settle(page)
    page.get_by_role("button", name="Lưu thiết lập").click()
    page.set_viewport_size({"width": 1440, "height": 900})
    settle(page)


def main():
    """Điểm vào: chụp ảnh các trang giao diện."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8599")
    ap.add_argument("--out", default="reports/screenshots")
    ap.add_argument("--channel", default="chrome", help="chrome | msedge (trình duyệt đã cài)")
    ap.add_argument("--no-fill", action="store_true", help="không nhập danh mục mẫu (đã đặt DSS_DEMO_HOLDINGS cho streamlit)")
    ap.add_argument("--ask-jev", action="store_true",
                    help="trang 5 Chuyên gia: bấm 'Hỏi Jev' (A85). Tình huống mới là MỘT lượt gọi Jev thật (~0,003 USD); đã hỏi thì lấy cache, 0 USD")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=a.channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, locale="vi-VN")
        page.goto(a.url)
        settle(page)
        if not a.no_fill:
            fill_holdings(page)
        for mode, tag in (("Cơ bản", "co_ban"), ("Chuyên gia", "chuyen_gia")):
            for label, name in PAGES:
                goto(page, label)
                set_mode(page, mode)
                if name == "5_khuyen_nghi":
                    page.get_by_role("button", name="Chạy khuyến nghị").click()
                    settle(page, timeout=120_000)
                if name == "9_tro_ly":
                    box = page.locator('[data-testid="stChatInputTextArea"]')
                    if box.count() and box.first.is_disabled() and not page.locator('[data-testid="stChatMessage"]').count():
                        page.get_by_role("button", name=QUICK_Q).first.click()
                        settle(page, timeout=120_000)
                shot(page, out / f"{name}_{tag}.png", 1440)
                print("chụp", name, tag)
                if name == "5_khuyen_nghi" and tag == "chuyen_gia" and a.ask_jev:
                    btn = page.get_by_role("button", name="Hỏi Jev")
                    if btn.count():
                        btn.first.click()
                        settle(page, timeout=240_000)
                        shot(page, out / f"{name}_hoi_jev_{tag}.png", 1440)
                        print("chụp", name, "hoi_jev", tag)
                    else:
                        print("cảnh báo: không có nút 'Hỏi Jev' (chưa có khoá hoặc JEV_BUDGET_USD khoá) — bỏ qua ảnh hoi_jev")
                if name == "4_kich_ban":
                    tabs = page.locator('[role="tab"]')
                    for k in range(1, tabs.count()):
                        tabs.nth(k).click()
                        settle(page)
                        shot(page, out / f"{name}_tab{k + 1}_{tag}.png", 1440)
                        print("chụp", name, f"tab{k + 1}", tag)
                    tabs.nth(0).click()
                    settle(page)
                if name == "8_theo_doi" and tag == "co_ban":
                    page.get_by_text("Dự báo B4 cập nhật trong phiên").first.click()
                    try:
                        page.get_by_text("Thời gian dự báo").or_(page.get_by_text("Chỉ chạy trong giờ giao dịch")).first.wait_for(
                            timeout=180_000)
                    except Exception as e:                 # noqa: BLE001
                        print("cảnh báo: chưa thấy kết quả dự báo trong phiên:", type(e).__name__)
                    settle(page, timeout=60_000)
                    shot(page, out / f"{name}_nowcast_{tag}.png", 1440)
                    print("chụp", name, "nowcast", tag)
                if tag == "co_ban" and name in ("1_tong_quan", "5_khuyen_nghi"):
                    shot(page, out / f"{name}_mobile.png", 390)
                    print("chụp", name, "mobile")
        browser.close()


if __name__ == "__main__":
    main()
