"""Trình khởi động bản gửi chạy thử (Windows): chuẩn bị dữ liệu rồi mở giao diện.

    python scripts/launch.py [--ui streamlit|react] [--offline] [--no-fit] [--no-browser] [--port N]

1. Tạo/cập nhật lược đồ DuckDB (`app.db.migrate`, không đổi dữ liệu đã có).
2. Trừ khi --offline: cập nhật giá VN30 tới phiên mới nhất từ VCI (`python -m app.data.jobs run_daily`, giới hạn thời gian); có phiên
   mới thì fit lại nhận định B3/B4 cho ngày mới nhất (`scripts/prepare_demo.py`, vài phút; bỏ bằng --no-fit). Cũng tải tin CafeF mới
   của rổ và cho Jev xếp loại tin mới nếu có khoá (`python -m app.dss.monitoring.news_alerts update`, cảnh báo mềm).
3. Dữ liệu vẫn trễ quá ngưỡng của luật R01 (không có mạng, VCI lỗi, hoặc --offline) → chế độ demo `DSS_DEMO=1`: ngày quyết định giả lập
   là ngày sau phiên dữ liệu mới nhất, giao diện hiện cảnh báo (`app.ui.data.today`).
4. Mở Streamlit (http://127.0.0.1:8501) hoặc API kèm giao diện React đã build (http://127.0.0.1:8600) rồi mở trình duyệt. Ctrl+C để dừng.
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
UPDATE_TIMEOUT_S = 900
NEWS_TIMEOUT_S = 600
FIT_TIMEOUT_S = 1800
READY_TIMEOUT_S = 120
PORTS = {"streamlit": 8501, "react": 8600}


def need_demo(stale, max_stale):
    """Bật chế độ demo khi dữ liệu trễ hơn ngưỡng R01 (khi đó R01 sẽ chặn mọi khuyến nghị)."""
    return not stale <= max_stale


def say(msg):
    print(f"[DSS] {msg}", flush=True)


def child_env(demo=False):
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
    if demo:
        env["DSS_DEMO"] = "1"
    else:
        env.pop("DSS_DEMO", None)
    return env


def run_step(args, timeout, label):
    """Chạy một bước con (cùng Python); True nếu thoát mã 0 trong thời hạn."""
    say(f"{label} ...")
    try:
        r = subprocess.run([sys.executable, *args], check=False, cwd=ROOT, env=child_env(), timeout=timeout)
    except subprocess.TimeoutExpired:
        say(f"{label}: quá {timeout // 60} phút, bỏ qua.")
        return False
    if r.returncode != 0:
        say(f"{label}: lỗi (mã {r.returncode}), bỏ qua.")
    return r.returncode == 0


def data_state():
    """(ngày dữ liệu mới nhất, số phiên trễ so với hôm nay, ngưỡng R01) đọc từ CSDL ở chế độ chỉ đọc."""
    from app.config import load_rules, load_settings
    from app.db import engine
    from app.dss.rules.engine import make_cfg
    from app.ui import data as D
    conn = engine.get_conn(None, read_only=True)
    try:
        latest = D.latest_date(conn)
    finally:
        engine.close()
    max_stale = make_cfg(load_settings(), load_rules())["params"]["R01"]["max_stale_sessions"]
    if latest is None:
        return None, None, max_stale
    return latest, max(0, D.stale_sessions(latest)), max_stale


def wait_ready(url):
    t0 = time.time()
    while time.time() - t0 < READY_TIMEOUT_S:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except OSError:
            time.sleep(1)
    return False


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ui", choices=sorted(PORTS), default="streamlit")
    ap.add_argument("--offline", action="store_true", help="không cập nhật dữ liệu từ VCI (chạy chế độ demo nếu dữ liệu cũ)")
    ap.add_argument("--no-fit", action="store_true", help="không fit lại nhận định khi có phiên mới")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--port", type=int)
    a = ap.parse_args(argv)
    os.chdir(ROOT)

    if not run_step(["-m", "app.db.migrate"], 300, "Kiểm tra lược đồ cơ sở dữ liệu"):
        say("Không mở được cơ sở dữ liệu data/dss_vn30.duckdb (đang có cửa sổ ứng dụng khác mở?). Dừng.")
        return 1
    before, _, _ = data_state()
    if a.offline:
        say("Chạy offline: không cập nhật dữ liệu.")
    else:
        run_step(["-m", "app.data.jobs", "run_daily"], UPDATE_TIMEOUT_S, "Cập nhật giá VN30 từ VCI (cần Internet)")
        run_step(["-m", "app.dss.monitoring.news_alerts", "update"], NEWS_TIMEOUT_S,
                 "Cập nhật tin CafeF; Jev xếp loại tin mới nếu có khoá (chỉ để cảnh báo, không đổi tỷ trọng)")
    latest, stale, max_stale = data_state()
    if latest is None:
        say("Cơ sở dữ liệu chưa có giá. Chạy lại khi có Internet (bỏ --offline). Dừng.")
        return 1
    if before is not None and latest > before and not a.no_fit:
        run_step(["scripts/prepare_demo.py"], FIT_TIMEOUT_S, "Có phiên mới: fit lại nhận định B3/B4 (vài phút)")
    demo = need_demo(stale, max_stale)
    say(f"Dữ liệu đến phiên {latest:%d/%m/%Y}, trễ {stale} phiên so với hôm nay.")
    if demo:
        say("CHẾ ĐỘ DEMO: dữ liệu cũ hơn ngưỡng luật R01 nên ngày quyết định được giả lập là ngày sau phiên cuối có dữ liệu.")

    port = a.port or PORTS[a.ui]
    if a.ui == "streamlit":
        cmd = ["-m", "streamlit", "run", "app/ui/Home.py", "--server.address", "127.0.0.1", "--server.port", str(port),
               "--server.headless", "true", "--browser.gatherUsageStats", "false"]
        url, health = f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port}/_stcore/health"
    else:
        if not (ROOT / "web" / "dist" / "index.html").is_file():
            say("Thiếu giao diện React đã build (web/dist). Dùng --ui streamlit. Dừng.")
            return 1
        cmd = ["-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", str(port)]
        url, health = f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port}/api/health"
    proc = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, env=child_env(demo))
    try:
        if wait_ready(health):
            say(f"Giao diện sẵn sàng: {url}  (giữ cửa sổ này mở; Ctrl+C để dừng)")
            if not a.no_browser:
                webbrowser.open(url)
        else:
            say(f"Giao diện chưa phản hồi sau {READY_TIMEOUT_S} s; xem thông báo lỗi phía trên.")
        return proc.wait()
    except KeyboardInterrupt:
        say("Đang dừng ...")
        proc.terminate()
        return 0


if __name__ == "__main__":
    sys.exit(main())
