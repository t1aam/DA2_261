"""Bộ thu thập giá trong phiên chạy nền: lấy bảng giá VN30 + VN30-Index của VCI mỗi `--every` giây trong giờ giao dịch,
ghi vào kho SQLite `app/data/intraday_store.py`. Không ghi DuckDB chính, không gọi Jev.

    PYTHONPATH=. python scripts/intraday_collector.py                 # chạy đến hết phiên chiều hôm nay rồi thoát
    PYTHONPATH=. python scripts/intraday_collector.py --once          # lấy một lần (kiểm tra)
    PYTHONPATH=. python scripts/intraday_collector.py --forever       # chạy liên tục qua nhiều ngày

Ngoài giờ giao dịch thì ngủ tới phiên kế tiếp. Lỗi mạng: ghi nhật ký LOI, thử lại ở chu kỳ sau (không dừng).
"""
import argparse
import json
import time as _time
from datetime import datetime

from app.data import intraday
from app.data import intraday_store as store
from app.data.vci_client import ICT


def now_ict():
    """Giờ hiện tại theo ICT, không múi giờ."""
    return datetime.now(ICT).replace(tzinfo=None)


def collect_once(conn, now=None, fetch_prices=intraday.latest_prices, fetch_index=intraday.latest_index, fetch_board=None,
                 fetch_futures=None):
    """Một lần lấy giá: ghi giá + chỉ số, trả số mã đã ghi (0 nếu lỗi). `fetch_board`/`fetch_futures` (None = bỏ qua)
    lấy thêm khối ngoại cộng dồn của các mã vừa có giá và giá/KL/OI hợp đồng tương lai VN30; lỗi phần này chỉ ghi chú, không làm hỏng
    lần lấy giá."""
    now = now or now_ict()
    intraday.TIMING.clear()
    t_send, t0 = now_ict(), _time.perf_counter()
    px = fetch_prices(None, now=now)
    if px is None:
        reason = _reason()
        store.log(conn, "LOI", 0, "không lấy được bảng giá VCI" + (f" ({reason})" if reason else ""), now,
                  **_timing(t_send, None, (_time.perf_counter() - t0) * 1000, None, reason))
        return 0
    idx = fetch_index()
    ms_fetch, t_recv, w0 = (_time.perf_counter() - t0) * 1000, now_ict(), _time.perf_counter()
    n = store.save_snapshot(conn, px, idx)
    ms_write = (_time.perf_counter() - w0) * 1000
    note = ""
    if fetch_board is not None or fetch_futures is not None:
        b0 = _time.perf_counter()
        board = fetch_board(list(px["ticker"])) if fetch_board is not None else None
        fut = fetch_futures() if fetch_futures is not None else None
        w0 = _time.perf_counter()
        ms_fetch += (w0 - b0) * 1000
        nb, nf = store.save_extra(conn, now, board, fut)
        ms_write += (_time.perf_counter() - w0) * 1000
        note = f"khối ngoại {nb} mã, phái sinh {nf}" + ("" if fetch_board is None or board is not None else "; LỖI bảng giá chi tiết") + (
            "" if fetch_futures is None or fut is not None else "; LỖI phái sinh")
    store.log(conn, "OK", n, note, now, **_timing(t_send, t_recv, ms_fetch, ms_write, _reason()))
    return n


def _reason():
    """Loại lỗi đầu tiên trong các request của lần lấy này (timeout / http_xxx / net / json) hoặc None."""
    return next((k for _p, _t, _ms, k in intraday.TIMING if k != "ok"), None)


def _timing(t_send, t_recv, ms_fetch, ms_write, reason):
    """Các cột đo của collector_log; `req_ms` = JSON [[path, ms, loại], ...]."""
    iso = lambda t: None if t is None else t.isoformat(timespec="milliseconds")
    return {"t_send": iso(t_send), "t_recv": iso(t_recv), "ms_fetch": ms_fetch, "ms_write": ms_write, "reason": reason,
            "req_ms": json.dumps([[p, round(ms, 1), k] for p, _t, ms, k in intraday.TIMING])}


def run(every=15, forever=False, once=False, sleep=_time.sleep, clock=now_ict, **kw):
    """Vòng lặp thu thập; `sleep`/`clock` thay được để test. Trả số lần lấy thành công."""
    conn = store.connect()
    ok = 0
    try:
        if once:
            return int(collect_once(conn, clock(), **kw) > 0)
        while True:
            now = clock()
            if store.is_trading_time(now):
                ok += collect_once(conn, now, **kw) > 0
                sleep(every)
                continue
            nxt = store.next_open(now)
            if not forever and (nxt.date() > now.date()):
                store.log(conn, "NGOAI_GIO", 0, f"hết phiên ngày {now:%d/%m/%Y}, thoát", now)
                return ok
            sleep(max(1.0, min((nxt - now).total_seconds(), 3600)))
    finally:
        conn.close()


def main():
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(prog="python scripts/intraday_collector.py")
    ap.add_argument("--every", type=float, default=15.0, help="chu kỳ lấy giá (giây), mặc định 15")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--forever", action="store_true")
    a = ap.parse_args()
    if a.every < 5:
        ap.error("--every tối thiểu 5 giây (không gửi dồn dập tới VCI)")
    n = run(a.every, a.forever, a.once, fetch_board=intraday.latest_board, fetch_futures=intraday.latest_futures)
    print(f"thu thập xong: {n} lần thành công; kho {store.db_path()}")


if __name__ == "__main__":
    main()
