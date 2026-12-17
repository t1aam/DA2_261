"""Thu thập dữ liệu VN30 từ VCI vào DuckDB.

    python -m app.data.jobs full|run_daily|export_raw [--db PATH]

- `full`: tải toàn bộ từ universe.start_date. `run_daily`: tải cửa sổ chồng lấn (OVERLAP_DAYS) sau max(date) mỗi mã;
  giá VCI đã điều chỉnh hồi tố, nên nếu mức giá cũ trong cửa sổ lệch thì tải lại cả mã.
- Thành phần VN30 chỉ có rổ hiện hành (không có lịch sử) → dùng rổ hiện hành cho toàn kỳ (thiên lệch sống sót).
- Ngành = ICB cấp 2 (ngân hàng 8300 là ngành riêng). Vốn hoá: theo quý (từ 2018) + ảnh chụp hôm nay kèm free-float.
"""
import argparse
import logging
import uuid
from datetime import UTC, datetime, timedelta

import pandas as pd

from app.config import ROOT, load_settings
from app.db import engine, migrate
from app.db.repository import upsert

from .preprocess import process_prices
from .vci_client import ICT, VciBlocked, VciClient, VciError

OVERLAP_DAYS = 10
RESTATE_TOL = 1e-6
INDEXES = ("VN30", "VNINDEX")
RAW_TABLES = {"prices_daily": "market.prices_daily", "index_daily": "market.index_daily",
              "market_cap": "market.market_cap", "tickers": "market.tickers",
              "vn30_membership": "market.vn30_membership"}

log = logging.getLogger(__name__)


def default_end(now=None):
    """Ngày phiên đã đóng gần nhất: trước 15:15 ICT thì nến hôm nay chưa đủ → lấy hôm qua."""
    now = (now or datetime.now(UTC)).astimezone(ICT)
    return (now if (now.hour, now.minute) >= (15, 15) else now - timedelta(days=1)).date()


def _log(conn, run_id, mode, ticker, rows, status, error, t0):
    df = pd.DataFrame([{"run_id": run_id, "mode": mode, "ticker": ticker, "rows": rows, "status": status,
                        "error": error, "started_at": t0, "finished_at": datetime.now()}])
    upsert("market.ingestion_log", df, ["run_id", "ticker"], conn)


def _max_dates(conn, table, key):
    return {k: pd.Timestamp(d) for k, d in conn.execute(f"SELECT {key}, MAX(date) FROM {table} GROUP BY {key}").fetchall()}


def _restated(conn, ticker, new, last):
    """True nếu close cũ trong DB (date < last, tránh nến cuối có thể chưa đủ) lệch close mới."""
    old = conn.execute("SELECT date, close FROM market.prices_daily WHERE ticker = ? AND date >= ? AND date < ?",
                       [ticker, new["date"].min(), last]).df()
    if old.empty:
        return False
    old["date"] = pd.to_datetime(old["date"])
    m = old.merge(new, on="date", suffixes=("_old", "_new"))
    return bool(((m["close_new"] / m["close_old"] - 1).abs() > RESTATE_TOL).any())


def _market_cap_rows(client, ticker, today):
    rows = []
    d = client.get_company(ticker)
    live = float(d["marketCap"]) if d.get("marketCap") else None
    qs = [s for s in client.get_market_cap_quarterly(ticker)
          if s.get("marketCap") and 1 <= int(s["quarter"]) <= 4]
    last = max(((int(s["year"]), int(s["quarter"])) for s in qs), default=None)
    for s in qs:
        if ((int(s["year"]), int(s["quarter"])) == last and live is not None
                and abs(float(s["marketCap"]) / live - 1) < 1e-9):
            log.warning("%s: điểm quý %s/%s bằng vốn hoá live của get_company, bỏ (A60)", ticker, s["year"], s["quarter"])
            continue
        q_end = pd.Timestamp(int(s["year"]), 3 * int(s["quarter"]), 1) + pd.offsets.MonthEnd(0)
        rows.append({"ticker": ticker, "date": q_end.date(), "market_cap": float(s["marketCap"]), "free_float": None})
    if live is not None:
        rows.append({"ticker": ticker, "date": today, "market_cap": live,
                     "free_float": d.get("freeFloatPercentage")})
    return rows


def _sync_membership(conn, members, first_dates, today):
    """Rổ hiện hành → vn30_membership. Lần đầu: valid_from = ngày giá đầu tiên của mã (không dựng lịch sử rổ);
    mã vào rổ sau đó: valid_from = hôm nay; mã rời rổ: valid_to = hôm qua."""
    first_load = conn.execute("SELECT COUNT(*) FROM market.vn30_membership").fetchone()[0] == 0
    with engine.write(conn):
        conn.execute("UPDATE market.vn30_membership SET valid_to = ? WHERE valid_to IS NULL AND ticker NOT IN "
                     "(SELECT UNNEST(?))", [today - timedelta(days=1), list(members)])
        open_ = {r[0] for r in conn.execute("SELECT ticker FROM market.vn30_membership WHERE valid_to IS NULL").fetchall()}
        new = [{"ticker": t, "valid_from": first_dates.get(t, today) if first_load else today, "valid_to": None}
               for t in members if t not in open_]
        upsert("market.vn30_membership", pd.DataFrame(new), ["ticker", "valid_from"], conn)


def run(mode, client, conn, today=None, start=None, run_id=None, n_members=30):
    """`mode`: 'full' | 'incremental'. Trả về dict tóm tắt (run_id, rows, lỗi, retries). 403 → ghi log BLOCKED rồi ném."""
    run_id = run_id or f"{mode}-{datetime.now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    t0 = datetime.now()
    try:
        return _run(mode, client, conn, today, start, run_id, n_members)
    except VciBlocked as e:
        _log(conn, run_id, mode, "*", 0, "BLOCKED", f"{e}; retries={client.retries}", t0)
        raise


def _load_indexes(mode, client, conn, today, start, run_id):
    """Tải chỉ số; trả (số dòng ghi, tập phiên VNINDEX)."""
    idx_max = _max_dates(conn, "market.index_daily", "index_code") if mode == "incremental" else {}
    calendar, total = None, 0
    for code in INDEXES:
        t0 = datetime.now()
        s = idx_max[code] - timedelta(days=OVERLAP_DAYS) if code in idx_max else start
        df = client.get_ohlcv(code, s, today)
        df = df[(df["close"] > 0)].assign(index_code=code)
        df["date"] = df["date"].dt.date
        n = upsert("market.index_daily", df[["index_code", "date", "close", "volume"]].fillna({"volume": 0}).astype({"volume": "int64"}),
                   ["index_code", "date"], conn)
        total += n
        _log(conn, run_id, mode, code, n, "OK", None, t0)
        if code == "VNINDEX":
            calendar = {pd.Timestamp(d[0]) for d in conn.execute(
                "SELECT date FROM market.index_daily WHERE index_code = 'VNINDEX'").fetchall()}
    return total, calendar


def _load_tickers(client, conn, n_members):
    """Lấy rổ VN30 + ICB, ghi market.tickers; trả danh sách mã."""
    members = client.get_vn30_members()
    if len(members) != n_members:
        raise VciError(f"rổ VN30 có {len(members)} mã (kỳ vọng {n_members}): {members}")
    icb = {x["code"]: x for x in client.get_icb()}
    tk = [{"ticker": t, "name": icb.get(t, {}).get("name"), "exchange": icb.get(t, {}).get("floor"),
           "icb_sector": icb.get(t, {}).get("icbLv2", {}).get("name")} for t in members]
    upsert("market.tickers", pd.DataFrame(tk), ["ticker"], conn)
    return members


def _load_mcaps(client, conn, members, today, mode, run_id):
    """Tải vốn hoá từng mã; trả danh sách `mã:mcap` lỗi."""
    errors = []
    for t in members:
        t0 = datetime.now()
        try:
            rows = _market_cap_rows(client, t, today)
            n = upsert("market.market_cap", pd.DataFrame(rows), ["ticker", "date"], conn)
            _log(conn, run_id, mode, f"{t}:mcap", n, "OK", None, t0)
        except VciBlocked:
            raise
        except VciError as e:
            errors.append(f"{t}:mcap")
            _log(conn, run_id, mode, f"{t}:mcap", 0, "ERROR", str(e), t0)
    return errors


def _run(mode, client, conn, today, start, run_id, n_members):
    today = pd.Timestamp(today or default_end()).date()
    start = pd.Timestamp(start or load_settings()["universe"]["start_date"])
    t_run, total, errors = datetime.now(), 0, []
    migrate.migrate(conn)

    members = _load_tickers(client, conn, n_members)
    n_idx, calendar = _load_indexes(mode, client, conn, today, start, run_id)
    total += n_idx

    px_max = _max_dates(conn, "market.prices_daily", "ticker") if mode == "incremental" else {}
    for t in members:
        t0 = datetime.now()
        try:
            last = px_max.get(t)
            s = last - timedelta(days=OVERLAP_DAYS) if last is not None else start
            raw = client.get_ohlcv(t, s, today)
            note = None
            if last is not None and not raw.empty and _restated(conn, t, raw, last.date()):
                raw = client.get_ohlcv(t, start, today)
                s, last, note = start, None, "RESTATED: giá cũ lệch → tải lại cả mã"
            df, n_bad = process_prices(raw, calendar, prelisting=last is None) if not raw.empty else (pd.DataFrame(), 0)
            if last is not None and not df.empty:
                df = df.iloc[1:]
            if not df.empty:
                df.insert(0, "ticker", t)
                df["source"] = "VCI"
            n = upsert("market.prices_daily", df, ["ticker", "date"], conn)
            total += n
            if n_bad:
                note = f"{note + '; ' if note else ''}bỏ {n_bad} dòng BAD_PRICE"
            _log(conn, run_id, mode, t, n, "OK", note, t0)
        except VciBlocked as e:
            _log(conn, run_id, mode, t, 0, "BLOCKED", str(e), t0)
            raise
        except VciError as e:
            errors.append(t)
            _log(conn, run_id, mode, t, 0, "ERROR", str(e), t0)
    first = {t: conn.execute("SELECT MIN(date) FROM market.prices_daily WHERE ticker = ?", [t]).fetchone()[0]
             for t in members}
    _sync_membership(conn, members, {t: pd.Timestamp(d).date() for t, d in first.items() if d}, today)

    errors += _load_mcaps(client, conn, members, today, mode, run_id)

    status = "OK" if not errors else "PARTIAL"
    _log(conn, run_id, mode, "*", total, status,
         f"retries={client.retries} failures={client.failures} lỗi={errors}", t_run)
    return {"run_id": run_id, "rows": total, "errors": errors, "retries": client.retries,
            "failures": client.failures, "status": status}


def load_tickers(client, conn, tickers, today=None, start=None, run_id=None):
    """Tải giá + vốn hoá + ngành cho các mã ngoài rổ hiện hành (cựu thành viên) với cùng chuẩn hoá như `full`.
    Không đụng vn30_membership. Trả về {'ok': [...], 'no_data': [...], 'errors': {mã: lý do}, 'run_id'}.
    Mã không có nến trên VCI (đã huỷ niêm yết) vào 'no_data'; lỗi vốn hoá/ngành không chặn việc ghi giá."""
    run_id = run_id or f"hist-{datetime.now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    today = pd.Timestamp(today or default_end()).date()
    start = pd.Timestamp(start or load_settings()["universe"]["start_date"])
    migrate.migrate(conn)
    calendar = {pd.Timestamp(d[0]) for d in conn.execute(
        "SELECT date FROM market.index_daily WHERE index_code = 'VNINDEX'").fetchall()}
    icb = {x["code"]: x for x in client.get_icb()}
    out = {"ok": [], "no_data": [], "errors": {}, "run_id": run_id}
    for t in tickers:
        t0 = datetime.now()
        try:
            raw = client.get_ohlcv(t, start, today)
            df, n_bad = process_prices(raw, calendar, prelisting=True) if not raw.empty else (pd.DataFrame(), 0)
            if df.empty:
                out["no_data"].append(t)
                _log(conn, run_id, "full", t, 0, "NO_DATA", "VCI không trả nến", t0)
                continue
            df.insert(0, "ticker", t)
            df["source"] = "VCI"
            n = upsert("market.prices_daily", df, ["ticker", "date"], conn)
            x = icb.get(t, {})
            upsert("market.tickers", pd.DataFrame([{"ticker": t, "name": x.get("name"), "exchange": x.get("floor"),
                                                    "icb_sector": x.get("icbLv2", {}).get("name")}]), ["ticker"], conn)
            _log(conn, run_id, "full", t, n, "OK", f"bỏ {n_bad} dòng BAD_PRICE" if n_bad else None, t0)
            out["ok"].append(t)
            try:
                upsert("market.market_cap", pd.DataFrame(_market_cap_rows(client, t, today)), ["ticker", "date"], conn)
            except VciError as e:
                out["errors"][t] = f"vốn hoá: {e}"
        except VciBlocked:
            raise
        except VciError as e:
            out["errors"][t] = str(e)
            _log(conn, run_id, "full", t, 0, "ERROR", str(e), t0)
    return out


def export_raw(conn, out_dir=None):
    """Xuất bản sao Parquet vào data/raw/; chỉ tạo mới, không ghi đè file đã có. Trả về {tên: (số dòng, đã tạo)}."""
    out_dir = out_dir or ROOT / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, table in RAW_TABLES.items():
        f = out_dir / f"{name}.parquet"
        made = not f.exists()
        if made:
            conn.execute(f"COPY {table} TO '{f}' (FORMAT PARQUET)")
        res[name] = (conn.execute(f"SELECT COUNT(*) FROM read_parquet('{f}')").fetchone()[0], made)
    return res


def retrain_models(conn, names, force=False):
    """Mỗi mô hình: chỉ huấn luyện lại khi `should_retrain` (hoặc `force`). Dữ liệu ≤ ngày mới nhất trong DB."""
    from app.models import retrain as rt
    as_of = conn.execute("SELECT MAX(date) FROM market.prices_daily").fetchone()[0]
    out = {}
    for n in names:
        need, why = (True, "--force") if force else rt.should_retrain(conn, n, as_of)
        out[n] = rt.retrain(conn, n, as_of, reason=why) if need else {"skipped": why}
    return out


def main(argv=None):
    """Điểm vào dòng lệnh của job tải dữ liệu."""
    ap = argparse.ArgumentParser(prog="python -m app.data.jobs")
    ap.add_argument("cmd", choices=["full", "run_daily", "export_raw", "retrain"])
    ap.add_argument("--db")
    ap.add_argument("--model", choices=["B3", "B4"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check-retrain", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd != "retrain" and (a.model or a.force):
        ap.error("--model/--force chỉ dùng với lệnh retrain")
    if a.check_retrain and a.cmd != "run_daily":
        ap.error("--check-retrain chỉ dùng với lệnh run_daily")
    conn = engine.get_conn(a.db)
    if a.cmd == "export_raw":
        print(export_raw(conn))
        return
    if a.cmd == "retrain":
        print(retrain_models(conn, [a.model] if a.model else ["B3", "B4"], force=a.force))
        return
    client = VciClient()
    try:
        print(run("full" if a.cmd == "full" else "incremental", client, conn))
    finally:
        client.close()
    if a.check_retrain and a.cmd == "run_daily":
        print(retrain_models(conn, ["B3", "B4"]))


if __name__ == "__main__":
    main()
