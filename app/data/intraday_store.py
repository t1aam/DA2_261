"""Kho giá trong phiên: SQLite chế độ WAL, tách khỏi DuckDB chính để bộ thu thập nền ghi trong khi giao diện đọc.

DuckDB chỉ cho một tiến trình mở file khi có tiến trình ghi, nên giá trong phiên không ghi vào `data/dss_vn30.duckdb`.
Đường dẫn: biến môi trường `INTRADAY_DB_PATH`, mặc định `data/intraday.sqlite`. Mọi thời điểm là giờ Việt Nam (ICT), không múi giờ.
Chỉ lưu giá khớp gần nhất theo từng lần lấy (không phải từng lệnh khớp).
"""
from __future__ import annotations

import csv
import os
import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path

import pandas as pd

from app.config import ROOT
from app.data.vci_client import ICT

DEFAULT_PATH = ROOT / "data" / "intraday.sqlite"
SESSIONS = ((time(9, 0), time(11, 30)), (time(13, 0), time(14, 45)))
DDL = """
CREATE TABLE IF NOT EXISTS ticks (ts TEXT NOT NULL, ticker TEXT NOT NULL, price REAL NOT NULL, PRIMARY KEY (ts, ticker));
CREATE TABLE IF NOT EXISTS index_bars (ts TEXT NOT NULL, code TEXT NOT NULL, close REAL NOT NULL, PRIMARY KEY (ts, code));
CREATE TABLE IF NOT EXISTS collector_log (ts TEXT NOT NULL, status TEXT NOT NULL, n INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS foreign_ticks (ts TEXT NOT NULL, ticker TEXT NOT NULL, buy_vol REAL, sell_vol REAL, buy_val REAL,
                                          sell_val REAL, room REAL, PRIMARY KEY (ts, ticker));
CREATE TABLE IF NOT EXISTS futures_ticks (ts TEXT NOT NULL, symbol TEXT NOT NULL, code TEXT, price REAL, volume REAL,
                                          open_interest REAL, foreign_buy_vol REAL, foreign_sell_vol REAL, PRIMARY KEY (ts, symbol));
"""


LOG_COLS = {"t_send": "TEXT", "t_recv": "TEXT", "ms_fetch": "REAL", "ms_write": "REAL", "reason": "TEXT", "req_ms": "TEXT"}


def _migrate(conn):
    have = {r[1] for r in conn.execute("PRAGMA table_info(collector_log)")}
    for c, t in LOG_COLS.items():
        if c not in have:
            conn.execute(f"ALTER TABLE collector_log ADD COLUMN {c} {t}")


def latency_log_dir():
    """Thư mục log đo độ trễ (CSV): `LATENCY_LOG_DIR`, hoặc `runs/` khi dùng kho mặc định, nếu không thì cạnh kho (test/bản sao)."""
    d = os.environ.get("LATENCY_LOG_DIR")
    if d:
        return Path(d)
    return ROOT / "runs" if db_path().parent == DEFAULT_PATH.parent else db_path().parent


def append_csv(name, row):
    """Thêm một dòng vào CSV trong `latency_log_dir()` (tạo tiêu đề nếu file mới). Lỗi ghi file bị nuốt — đo không được làm hỏng luồng chính."""
    try:
        p = latency_log_dir() / name
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
    except OSError:
        pass


def log_read(kind, source, age_s, ms, ms_extend=None, ms_predict=None):
    """Một lần UI/API đọc giá: t_đọc (ICT), nguồn (store/vci/close), tuổi snapshot (giây), thời gian xử lý (ms) → monitor_latency.csv."""
    append_csv("monitor_latency.csv", {"t_read": datetime.now(ICT).replace(tzinfo=None).isoformat(timespec="milliseconds"), "kind": kind,
                                       "source": source, "age_s": age_s, "ms": round(ms, 3), "ms_extend": ms_extend, "ms_predict": ms_predict})


def db_path(path=None):
    """Đường dẫn file SQLite của kho trong phiên: `path`, `INTRADAY_DB_PATH`, hoặc `intraday.sqlite` cạnh file DuckDB đang dùng
    (DB tạm của test → kho tạm, không lẫn kho thật)."""
    from app.db import engine
    return Path(path or os.environ.get("INTRADAY_DB_PATH") or engine.db_path().parent / DEFAULT_PATH.name)


def connect(path=None, readonly=False):
    """Kết nối SQLite (WAL, chờ khoá tối đa 5 s). readonly: mở chế độ chỉ đọc; file chưa có thì ném FileNotFoundError."""
    p = db_path(path)
    if readonly:
        if not p.exists():
            raise FileNotFoundError(p)
        conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=5)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(p, timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(DDL)
        _migrate(conn)
    return conn


def is_trading_time(now):
    """True nếu `now` (ICT) là ngày thứ Hai–Sáu và nằm trong một phiên. Không biết ngày nghỉ lễ (khi đó bảng giá không đổi)."""
    return now.weekday() < 5 and any(a <= now.time() <= b for a, b in SESSIONS)


def next_open(now):
    """Thời điểm mở phiên kế tiếp sau `now` (ICT, bỏ thứ Bảy/Chủ nhật; không biết ngày lễ)."""
    d = now
    for _ in range(8):
        for a, _b in SESSIONS:
            t = datetime.combine(d.date(), a)
            if t > now and t.weekday() < 5:
                return t
        d = datetime.combine(d.date() + timedelta(days=1), time(0, 0))
    raise RuntimeError("không tìm được phiên kế tiếp")


def _ts(x):
    return pd.Timestamp(x).strftime("%Y-%m-%d %H:%M:%S")


def save_snapshot(conn, prices, index=None):
    """Ghi một lần lấy giá: `prices` DataFrame(ticker, price, time); `index` (điểm, thời điểm nến) của VN30 hoặc None. Trả số dòng giá."""
    rows = [(_ts(r.time), r.ticker, float(r.price)) for r in prices.itertuples(index=False)]
    with conn:
        conn.executemany("INSERT OR REPLACE INTO ticks VALUES (?, ?, ?)", rows)
        if index is not None:
            conn.execute("INSERT OR REPLACE INTO index_bars VALUES (?, 'VN30', ?)", (_ts(index[1]), float(index[0])))
    return len(rows)


def save_extra(conn, ts, board=None, futures=None):
    """Ghi khối ngoại cộng dồn trong phiên của các mã (`board` từ intraday.latest_board) và một dòng hợp đồng tương lai
    (`futures` từ intraday.latest_futures) tại thời điểm lấy `ts`. Trả (số mã, số dòng phái sinh)."""
    t = _ts(ts)
    nb = nf = 0
    with conn:
        if board is not None and len(board):
            rows = [(t, r.symbol, r.foreign_buy_vol, r.foreign_sell_vol, r.foreign_buy_val, r.foreign_sell_val,
                     None if pd.isna(r.room) else r.room) for r in board.itertuples(index=False)]
            conn.executemany("INSERT OR REPLACE INTO foreign_ticks VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            nb = len(rows)
        if futures is not None and len(futures):
            r = futures.iloc[0]
            conn.execute("INSERT OR REPLACE INTO futures_ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (t, r["symbol"], r["ticker"], r["price"], r["acc_volume"],
                          None if pd.isna(r["open_interest"]) else r["open_interest"], r["foreign_buy_vol"], r["foreign_sell_vol"]))
            nf = 1
    return nb, nf


def latest_extra(conn, now, max_age_s):
    """Giá trị trong phiên cho cột `market` của nowcast: {VN30F1M: giá HĐ, FOREIGN_BUY/FOREIGN_SELL: tổng giá trị khối ngoại
    cộng dồn của các mã ở lần lấy gần nhất}; chỉ lấy lần lấy không cũ hơn `max_age_s` giây so với `now`. Thiếu → không có khoá."""
    out = {}
    for table, q in (("futures_ticks", "SELECT price FROM futures_ticks WHERE ts = ? AND symbol = 'VN30F1M'"),
                     ("foreign_ticks", "SELECT SUM(buy_val), SUM(sell_val) FROM foreign_ticks WHERE ts = ?")):
        row = conn.execute(f"SELECT MAX(ts) FROM {table}").fetchone()
        if not row or row[0] is None or (pd.Timestamp(now) - pd.Timestamp(row[0])).total_seconds() > max_age_s:
            continue
        v = conn.execute(q, (row[0],)).fetchone()
        if table == "futures_ticks" and v and v[0]:
            out["VN30F1M"] = float(v[0])
        elif table == "foreign_ticks" and v and v[0] is not None:
            out["FOREIGN_BUY"], out["FOREIGN_SELL"] = float(v[0]), float(v[1])
    return out


def log(conn, status, n=0, note="", now=None, **timing):
    """Ghi một dòng nhật ký của bộ thu thập (OK / LOI / NGOAI_GIO); `timing`: các cột trong LOG_COLS, bỏ qua = NULL."""
    extra = {k: v for k, v in timing.items() if k in LOG_COLS}
    cols = ", ".join(["ts", "status", "n", "note", *extra])
    with conn:
        conn.execute(f"INSERT INTO collector_log ({cols}) VALUES ({', '.join('?' * (4 + len(extra)))})",
                     (_ts(now or datetime.now()), status, n, note[:500], *extra.values()))


def latest(conn, tickers, now, max_age_s):
    """Giá mới nhất của các mã nếu lần lấy gần nhất chứa đủ mã và không cũ hơn `max_age_s` giây so với `now`; ngược lại None.
    Trả DataFrame(ticker, price, time)."""
    row = conn.execute("SELECT MAX(ts) FROM ticks").fetchone()
    if not row or row[0] is None:
        return None
    ts = pd.Timestamp(row[0])
    if (pd.Timestamp(now) - ts).total_seconds() > max_age_s:
        return None
    q = f"SELECT ticker, price FROM ticks WHERE ts = ? AND ticker IN ({','.join('?' * len(tickers))})"
    df = pd.DataFrame(conn.execute(q, [row[0], *tickers]).fetchall(), columns=["ticker", "price"])
    if set(df["ticker"]) != set(tickers):
        return None
    out = df.assign(time=ts)
    out.attrs["age_s"] = (pd.Timestamp(now) - ts).total_seconds()
    return out


def nav_series(conn, held, cash, day):
    """NAV theo từng lần lấy giá trong ngày `day` của danh mục `held` {mã: số cổ phiếu}: tiền mặt + Σ số cp × giá; chỉ các lần lấy đủ
    mọi mã. Trả Series (index thời điểm) — rỗng nếu chưa có."""
    if not held:
        return pd.Series(dtype=float)
    d0 = pd.Timestamp(day).strftime("%Y-%m-%d")
    q = (f"SELECT ts, ticker, price FROM ticks WHERE ts >= ? AND ts < date(?, '+1 day') "
         f"AND ticker IN ({','.join('?' * len(held))})")
    df = pd.DataFrame(conn.execute(q, [d0, d0, *held]).fetchall(), columns=["ts", "ticker", "price"])
    if df.empty:
        return pd.Series(dtype=float)
    w = df.pivot(index="ts", columns="ticker", values="price").dropna()
    s = cash + (w * pd.Series(held)).sum(axis=1)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def status(conn, n=5):
    """Các dòng nhật ký gần nhất của bộ thu thập (DataFrame ts, status, n, note)."""
    return pd.DataFrame(conn.execute("SELECT ts, status, n, note FROM collector_log ORDER BY ts DESC LIMIT ?", (n,)).fetchall(),
                        columns=["ts", "status", "n", "note"])
