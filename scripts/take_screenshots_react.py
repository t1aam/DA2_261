"""Chụp ảnh màn hình bản React (web/): 9 trang × 2 chế độ (Cơ bản/Chuyên gia) ở 1280×800, 360 px cho 2 trang, 1920×1080 cho 1 trang,
bằng Playwright + trình duyệt đã cài.

Playwright KHÔNG nằm trong requirements.txt: dùng venv riêng (như scripts/take_screenshots.py).
    python3.11 -m venv ~/.venvs/shots && ~/.venvs/shots/bin/pip install playwright
Chạy API trên BẢN SAO DB (endpoint khuyến nghị/duyệt ghi DB), rồi Vite (vite.config.ts proxy /api tới cổng 8600; muốn cổng khác thì chạy
Vite với file cấu hình riêng đặt proxy trỏ cổng đó):
    DUCKDB_PATH=<bản sao DB> PYTHONPATH=. python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8600
    cd web && npm run dev -- --port 5173
    ~/.venvs/shots/bin/python scripts/take_screenshots_react.py --url http://localhost:5173 --out reports/screenshots/react
Windows: đặt `python -X utf8`; `--channel msedge` nếu không có Chrome. Một phần: `--pages theo-doi,tro-ly --prefix web3_ --mobile theo-doi,tro-ly --wide ""`.
Thiết lập mẫu (danh mục FPT/VCB/HPG) được ghi thẳng vào localStorage `dss.setup`, không cần nhập tay. Trang Trợ lý KHÔNG gửi câu hỏi nào
(mỗi câu có thể là một lượt gọi mô hình tính tiền); muốn chụp câu trả lời mẫu, chạy API không có khoá và dùng `--ask-quick`.
"""
import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = [("", "1_tong_quan"), ("thiet-lap", "2_thiet_lap"), ("phuong-an", "3_phuong_an"), ("kich-ban", "4_kich_ban"),
         ("khuyen-nghi", "5_khuyen_nghi"), ("theo-doi", "8_theo_doi"), ("tro-ly", "9_tro_ly"), ("backtest", "6_backtest"),
         ("du-lieu-mo-hinh", "7_du_lieu_mo_hinh")]
SETUP = {"capital": 500000000, "profile": "Cân bằng", "riskLambda": 3, "wMax": 0.2, "gMax": 0.4,
         "holdings": {"FPT": 1000, "VCB": 800, "HPG": 3000}, "viewModel": "B4"}
MODES = (("Cơ bản", "co_ban"), ("Chuyên gia", "chuyen_gia"))


def csv(s):
    """Chuỗi 'a,b' thành tập; chuỗi rỗng là tập rỗng."""
    return {x.strip() for x in s.split(",") if x.strip()}


def settle(page):
    """Chờ mạng yên, skeleton biến mất và biểu đồ vẽ xong."""
    page.wait_for_load_state("networkidle")
    try:
        page.wait_for_function("() => !document.querySelector('[aria-busy=\"true\"]')", timeout=60_000)
    except Exception:                                # noqa: BLE001
        print("cảnh báo: trang vẫn đang tải khi chụp")
    page.wait_for_timeout(1000)


def shot(page, path, width, height):
    """Chụp trọn trang: khung nội dung của AppShell cuộn riêng nên nới khung nhìn theo chiều cao nội dung cuộn dài nhất."""
    page.set_viewport_size({"width": width, "height": height})
    page.wait_for_timeout(300)
    h = page.evaluate("""() => Math.max(document.documentElement.scrollHeight, ...[...document.querySelectorAll('*')]
        .filter(e => ['auto', 'scroll'].includes(getComputedStyle(e).overflowY) && e.scrollHeight > e.clientHeight).map(e => e.scrollHeight))""")
    page.set_viewport_size({"width": width, "height": min(max(h + 8, height), 9000)})
    page.wait_for_timeout(600)
    page.screenshot(path=str(path), full_page=True)
    print("chụp", path.name)


def main():
    """Điểm vào: chụp ảnh các trang bản React."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5173")
    ap.add_argument("--out", default="reports/screenshots/react")
    ap.add_argument("--channel", default="chrome", help="chrome | msedge (trình duyệt đã cài)")
    ap.add_argument("--pages", default="", help="chỉ chụp các đường dẫn này (vd. theo-doi,tro-ly; '_' là trang chủ); rỗng = cả 9")
    ap.add_argument("--prefix", default="", help="tiền tố tên ảnh, vd. web3_")
    ap.add_argument("--mobile", default="_,khuyen-nghi", help="trang chụp thêm ở 360 px (chế độ Cơ bản); '_' là trang chủ")
    ap.add_argument("--wide", default="_", help="trang chụp thêm ở 1920×1080 (chế độ Cơ bản)")
    ap.add_argument("--no-setup", action="store_true", help="không ghi thiết lập mẫu vào localStorage")
    ap.add_argument("--ask-quick", action="store_true", help="trang Trợ lý: bấm câu hỏi nhanh đầu tiên (chỉ khi API không có khoá: câu trả lời mẫu, 0 USD)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only, mobile, wide = csv(a.pages), csv(a.mobile), csv(a.wide)
    pages = [(p or "_", n) for p, n in PAGES if not only or (p or "_") in only]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=a.channel, headless=True)
        for mode, tag in MODES:
            ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale="vi-VN")
            init = f"localStorage.setItem('dss.mode', {json.dumps(mode)});"
            if not a.no_setup:
                init += f"localStorage.setItem('dss.setup', {json.dumps(json.dumps(SETUP))});"
            ctx.add_init_script(init)
            page = ctx.new_page()
            for path, name in pages:
                page.set_viewport_size({"width": 1280, "height": 800})
                page.goto(f"{a.url}/{'' if path == '_' else path}")
                settle(page)
                if name == "9_tro_ly" and a.ask_quick:
                    page.get_by_role("button", name="Khuyến nghị cho phiên tới là gì, vì sao?").click()
                    page.get_by_text("Trợ lý", exact=True).first.wait_for(timeout=120_000)
                    settle(page)
                shot(page, out / f"{a.prefix}{name}_{tag}.png", 1280, 800)
                if tag == "co_ban" and path in mobile:
                    shot(page, out / f"{a.prefix}{name}_360.png", 360, 800)
                if tag == "co_ban" and path in wide:
                    shot(page, out / f"{a.prefix}{name}_1920.png", 1920, 1080)
            ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
