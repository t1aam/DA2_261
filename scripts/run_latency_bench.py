"""Đo độ trễ nội bộ của chuỗi "gần thời gian thực" (reports/p17-audit-realtime.md mục B2/B3) → thư mục `runs/latency_<giờ>/`.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_latency_bench.py [--db PATH] [--n 200] [--warmup 20] [--out DIR]
    ... --cold                          # mỗi mẫu một tiến trình mới (nhập thư viện, nối DB, huấn luyện B4, lần đầu nowcast/khuyến nghị)
    ... --replay-date 2026-11-26 [--speeds 1 10 100] [--intraday-db PATH]   # phát lại ticks đã ghi trong intraday.sqlite
    ... --real-jev                      # CHỈ KHI ĐƯỢC PHÉP: gọi Jev thật (TỐN TIỀN); mặc định tắt

Chế độ nóng (mặc định): huấn luyện B4 một lần trên BẢN SAO DuckDB tạm (DB chính không bị ghi), rồi đo `--n` mẫu sau `--warmup` lần làm nóng của
`predict` (B4 cả rổ), `nowcast` (tách ms_extend / ms_predict) và `recommend_mock` (dựng bối cảnh + decide_session với MockJev, nhãn MOCK,
ghi vào bản sao DB). Mỗi mẫu khuyến nghị có `state_hash` khác nhau (nhiễu `pnl_since_rebalance`) nên không trúng cache Jev.
Xuất mẫu thô `samples_<mục>.csv`, `summary.md`, `config.json`; p50/p95/p99 kèm CI bootstrap 95% (≥ 2000 lần lấy mẫu lại); p99 chỉ báo khi n ≥ 1000.

Phát lại (B3): mỗi snapshot đã ghi được ghi vào một kho SQLite tạm → `store.latest` → `nowcast` → `compare_table`; thời gian tính toán đo thật,
thời gian đến của snapshot theo đồng hồ giả (giờ ghi / tốc độ), hàng đợi một luồng cho ra độ trễ `lag` (gồm chờ) và thông lượng. Không đo mạng/sàn.
"""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_P99 = 1000
BOOT = 2000


def pct_ci(x, q, rng, boot=BOOT):
    """(giá trị, cận dưới, cận trên) của phân vị q (0–100) với CI bootstrap 95% (`boot` lần lấy mẫu lại có hoàn lại)."""
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (boot, len(x)))
    d = np.percentile(x[idx], q, axis=1)
    return float(np.percentile(x, q)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def summarize(x, seed=20261208):
    """{n, mean, max, p50, p50_lo, p50_hi, p95..., p99...}; p99 = None khi n < 1000."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    out = {"n": len(x)}
    if not len(x):
        return out
    rng = np.random.default_rng(seed)
    out.update(mean=float(x.mean()), max=float(x.max()))
    for q in (50, 95, 99):
        k = f"p{q}"
        if q == 99 and len(x) < MIN_P99:
            out[k] = out[k + "_lo"] = out[k + "_hi"] = None
        else:
            out[k], out[k + "_lo"], out[k + "_hi"] = pct_ci(x, q, rng)
    return out


def machine_config():
    """Cấu hình máy và tải nền (CPU% đo 1 giây trước khi chạy) để ghi cùng kết quả (B2)."""
    cfg = {"time": datetime.now().isoformat(timespec="seconds"), "cpu": platform.processor() or platform.machine(),
           "cpu_count": os.cpu_count(), "os": f"{platform.system()} {platform.release()} {platform.version()}",
           "python": platform.python_version(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
           "ram_gb": None, "cpu_percent_background": None}
    for mod in ("numpy", "pandas", "torch", "duckdb"):
        try:
            cfg[mod] = __import__(mod).__version__
        except ImportError:
            cfg[mod] = None
    if cfg["torch"]:
        import torch
        cfg["torch_threads"] = torch.get_num_threads()
    try:
        import psutil
        cfg["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
        cfg["cpu_percent_background"] = psutil.cpu_percent(interval=1.0)
    except ImportError:
        cfg["note"] = "psutil chưa cài: RAM và CPU% nền lấy qua PowerShell (Windows) nếu được"
        try:
            ps = ("$p = Get-CimInstance Win32_Processor | Select-Object -First 1; "
                  "$m = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; "
                  "ConvertTo-Json @{name = $p.Name; load = $p.LoadPercentage; ram = $m}")
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                               capture_output=True, text=True, timeout=30, check=False)
            j = json.loads(r.stdout)
            cfg.update(cpu=j["name"], ram_gb=round(j["ram"] / 2 ** 30, 1), cpu_percent_background=j["load"])
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            pass
    return cfg


def collect(fn, n, warmup):
    """Gọi fn(i) `warmup` lần bỏ đi rồi `n` lần ghi lại; fn trả dict có khoá "ms"."""
    for i in range(warmup):
        fn(i)
    return [fn(warmup + i) for i in range(n)]


def build_env(conn, factory, real_jev=False):
    """Huấn luyện B4 một lần và dựng các hàm đo {tên: fn(i) → dict}; trả (env, thông tin)."""
    from app.config import load_rules
    from app.dss.monitoring.jev_client import MockJev
    from app.dss.rules.engine import make_cfg
    from app.dss.session import decide_session
    from app.models import nowcast as NC
    from app.models.retrain import _data
    from app.ui import data as D
    latest = conn.execute("SELECT max(date) FROM market.prices_daily").fetchone()[0]
    ret, mkt = _data(conn, latest)
    t = time.perf_counter()
    m = factory().fit(ret, latest, mkt)
    fit_ms = (time.perf_counter() - t) * 1000
    base = m.predict(ret, latest, mkt)
    from app.db import repository
    close = repository.load_panel(latest, field="close", conn=conn).ffill().iloc[-1]
    day = pd.Timestamp(np.busday_offset(np.datetime64(pd.Timestamp(latest).date()), 1, roll="forward"))
    idx_live = float(mkt["VN30"].dropna().iloc[-1]) * 1.003
    rng = np.random.default_rng(20261125)

    def timed(f):
        t0 = time.perf_counter()
        r = f()
        return r, (time.perf_counter() - t0) * 1000

    def predict(_):
        return {"ms": timed(lambda: m.predict(ret, latest, mkt))[1]}

    def nowcast(_):
        live = (close * (1 + rng.normal(0, 0.005, len(close)))).to_dict()
        nc, ms = timed(lambda: NC.nowcast(m, ret, mkt, live, close, idx_live, day, base=base))
        return {"ms": ms, "ms_extend": nc.ms_extend, "ms_predict": nc.ms_predict}

    setup = D.default_setup()
    _, views = D.load_live_views(conn)
    s = D.make_settings(setup)
    s["jev"]["mode"] = "ENFORCE"
    cfg = make_cfg(s, load_rules())
    today = D.latest_date(conn)

    def answers(_state, questions):
        a = {}
        for k, q in questions.items():
            if q["type"] == "choice":
                a[k] = {"type": "choice", "choice": min(q["criteria"]), "confidence": 0.8}
            elif q["type"] == "score":
                a[k] = {"type": "score", "score": 0.5}
            else:
                a[k] = {"type": "noul", "noul": 0.2}
        return a

    def recommend(i):
        t0 = time.perf_counter()
        b = D.build_bundle(conn, setup, views, today)
        t1 = time.perf_counter()
        if real_jev:
            from app.dss.monitoring.jev_client import JevClient
            client = JevClient(conn, s)
        else:
            client = MockJev(answers)
        res = decide_session(b.ctx, b.mu, b.sigma, b.inp.pi, client, b.inp.hist, run_id=f"lat_{uuid.uuid4().hex[:8]}", mode="live",
                             cfg=cfg, conn=conn, extras={"pnl_since_rebalance": 1e-9 * (i + 1)})
        t2 = time.perf_counter()
        return {"ms": (t2 - t0) * 1000, "ms_bundle": (t1 - t0) * 1000, "ms_decide": (t2 - t1) * 1000,
                "jev_calls": None if real_jev else len(client.calls), "status": res.decision.status,
                "label": "REAL" if real_jev else "MOCK"}
    from app.dss.monitoring.jev_client import JevClient
    env = {"predict": predict, "nowcast": nowcast, "recommend_mock" if not real_jev else "recommend_real": recommend}
    return env, {"latest": str(latest), "fit_ms": fit_ms, "n_tickers": ret.shape[1], "model": m, "ret": ret, "mkt": mkt, "close": close,
                 "base": base, "day": day, "bundle": D.build_bundle(conn, setup, views, today), "cfg": cfg,
                 "client": (lambda: JevClient(conn, s)) if real_jev else (lambda: MockJev(answers))}


def replay(info, src_sqlite, day_str, n, warmup, speeds, decide=False):
    """Phát lại ticks của ngày `day_str` (B3). Trả (mẫu từng snapshot, bảng độ trễ theo tốc độ, ghi chú).
    `decide`: thêm vòng quyết định trong phiên (C2) sau nowcast; `ms` khi đó là t_nhận → khuyến nghị sẵn sàng."""
    from app.data import intraday_store as store
    from app.dss.intraday import IntradayState, decide_intraday, log_tick
    from app.models import nowcast as NC
    sc = store.connect(src_sqlite, readonly=True)
    try:
        d0 = pd.Timestamp(day_str).strftime("%Y-%m-%d")
        ticks = pd.DataFrame(sc.execute("SELECT ts, ticker, price FROM ticks WHERE ts >= ? AND ts < date(?, '+1 day') ORDER BY ts",
                                        [d0, d0]).fetchall(), columns=["ts", "ticker", "price"])
        ix = pd.DataFrame(sc.execute("SELECT ts, close FROM index_bars WHERE ts >= ? AND ts < date(?, '+1 day') ORDER BY ts",
                                     [d0, d0]).fetchall(), columns=["ts", "close"])
    finally:
        sc.close()
    snaps = [(pd.Timestamp(ts), g) for ts, g in ticks.groupby("ts")][:warmup + n]
    if len(snaps) <= warmup:
        raise SystemExit(f"ngày {day_str} chỉ có {len(snaps)} snapshot trong {src_sqlite}, cần > warmup={warmup}")
    ixs = pd.Series(ix["close"].to_numpy(), index=pd.to_datetime(ix["ts"])) if len(ix) else pd.Series(dtype=float)
    tmp = Path(tempfile.mkdtemp(prefix="replay_"))
    tc = store.connect(tmp / "replay.sqlite")
    rows = []
    st = IntradayState()
    client = info["client"]() if decide else None
    try:
        base, m, ret, mkt, close, day = (info[k] for k in ("base", "model", "ret", "mkt", "close", "day"))
        for k, (ts, g) in enumerate(snaps):
            tickers = list(g["ticker"])
            px = pd.DataFrame({"ticker": tickers, "price": g["price"].to_numpy(), "time": ts})
            iv = ixs.asof(ts) if len(ixs) else np.nan
            t0 = time.perf_counter()
            store.save_snapshot(tc, px)
            t1 = time.perf_counter()
            lat = store.latest(tc, tickers, ts + pd.Timedelta(seconds=1), 120)
            t2 = time.perf_counter()
            nc = NC.nowcast(m, ret, mkt, lat.set_index("ticker")["price"].to_dict(), close, None if pd.isna(iv) else float(iv), day, base=base)
            NC.compare_table(nc)
            t3 = time.perf_counter()
            rows.append({"ts": ts.isoformat(), "ms_write": (t1 - t0) * 1000, "ms_read": (t2 - t1) * 1000, "ms_nowcast": (t3 - t2) * 1000,
                         "ms_extend": nc.ms_extend, "ms_predict": nc.ms_predict, "age_s": lat.attrs["age_s"],
                         "ms": (t3 - t1) * 1000})
            if decide:
                res = decide_intraday(info["bundle"], lat.set_index("ticker")["price"].to_dict(), nc.views, st, client, cfg=info["cfg"],
                                      t_recv=t1, ms_nowcast=nc.ms_extend + nc.ms_predict)
                rows[-1].update({**res.timing, "ms": res.timing["ms_e2e"], "key_changed": res.key_changed, "jev_called": res.jev_called,
                                 "jev_reused": res.jev_reused, "status": res.decision.status, "portfolio": res.decision.portfolio,
                                 "n_orders": len(res.orders)})
                log_tick(res, ts.isoformat(), info["cfg"]["settings"]["jev"]["mode"], "MOCK" if hasattr(client, "calls") else "REAL")
    finally:
        tc.close()
        shutil.rmtree(tmp, ignore_errors=True)
    rows = rows[warmup:]
    arr = np.array([(pd.Timestamp(r["ts"]) - pd.Timestamp(rows[0]["ts"])).total_seconds() for r in rows])
    cost = np.array([r["ms"] for r in rows]) / 1000
    gap = np.diff(arr, append=np.nan)
    gap[-1] = np.nanmedian(gap[:-1]) if len(gap) > 1 else np.nan
    table = []
    for sp in speeds:
        arrive = arr / sp
        finish = np.empty(len(rows))
        prev = -np.inf
        for k in range(len(rows)):
            prev = max(arrive[k], prev) + cost[k]
            finish[k] = prev
        lag = (finish - arrive) * 1000
        for r, v in zip(rows, lag, strict=True):
            r[f"lag_ms_x{sp:g}"] = float(v)
        span = finish[-1] - arrive[0]
        extra = {}
        if decide:
            ok = [r["ms"] <= g / sp * 1000 for r, g in zip(rows, gap, strict=True) if np.isfinite(g)]
            extra = {"deadline_rate": sum(ok) / len(ok) if ok else None, "jev_called": sum(r["jev_called"] for r in rows),
                     "jev_reused": sum(r["jev_reused"] for r in rows), "key_changes": sum(r["key_changed"] for r in rows)}
        table.append({"speed": sp, "snapshots": len(rows), "throughput_per_s": len(rows) / span if span > 0 else None, **extra,
                      **{f"lag_{k}": v for k, v in summarize(lag).items() if k in ("p50", "p95", "p99", "max")}})
    return rows, table, f"{len(snaps)} snapshot đọc, bỏ {warmup} đầu; giá thật của ngày {day_str} gắn vào phiên tạm {day:%Y-%m-%d} của DB bản sao"


def cold_once(db):
    """Chạy trong tiến trình con (`--cold-once`): thời gian từng bước từ lúc tiến trình bắt đầu nhập thư viện."""
    t0 = time.perf_counter()
    import torch  # noqa: F401

    from app.db import engine
    from app.models import hypernet_lstm as HL
    t1 = time.perf_counter()
    conn = engine.get_conn(db)
    t2 = time.perf_counter()
    env, info = build_env(conn, HL.HypernetLSTMViews)
    t3 = time.perf_counter()
    first = {k: f(0)["ms"] for k, f in env.items() if k != "predict"}
    engine.close()
    print("COLD " + json.dumps({"import_ms": (t1 - t0) * 1000, "connect_ms": (t2 - t1) * 1000, "fit_ms": info["fit_ms"],
                                "build_total_ms": (t3 - t2) * 1000, **{f"first_{k}_ms": v for k, v in first.items()}}))


def run_cold(db, n, out):
    """`n` tiến trình con mới; mỗi tiến trình ghi một mẫu (wall_ms = từ lúc khởi chạy đến khi thoát)."""
    rows = []
    for i in range(n):
        t = time.perf_counter()
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cold-once", "--db", str(db)], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": str(ROOT), "LATENCY_LOG_DIR": str(out)}, check=False)
        wall = (time.perf_counter() - t) * 1000
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("COLD ")), None)
        if p.returncode or line is None:
            raise SystemExit(f"mẫu cold {i} lỗi (mã {p.returncode}): {p.stderr[-500:]}")
        rows.append({"ms": wall, **json.loads(line[5:])})
    return rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(v):
    return "n/a" if v is None else f"{v:,.2f}"


def main(argv=None, factory=None):
    """Điểm vào dòng lệnh; `factory` (test) thay lớp HypernetLSTMViews."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", help="DuckDB nguồn (mặc định DUCKDB_PATH / data/dss_vn30.duckdb); luôn đo trên BẢN SAO")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--cold", action="store_true", help="mỗi mẫu một tiến trình mới (n nhỏ: mỗi mẫu huấn luyện B4)")
    ap.add_argument("--cold-once", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--replay-date", help="YYYY-MM-DD: phát lại ticks của ngày này trong intraday.sqlite")
    ap.add_argument("--decide", action="store_true", help="với --replay-date: chạy vòng quyết định trong phiên (nowcast → luật → Jev → lệnh)")
    ap.add_argument("--speeds", type=float, nargs="+", default=[1, 10, 100])
    ap.add_argument("--intraday-db", help="intraday.sqlite nguồn cho --replay-date (mặc định kho thật, chỉ đọc)")
    ap.add_argument("--real-jev", action="store_true", help="GỌI JEV THẬT, TỐN TIỀN (JEV_BUDGET_USD); mặc định tắt")
    ap.add_argument("--out", help="thư mục kết quả (mặc định runs/latency_<giờ>)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.cold_once:
        return cold_once(a.db)
    if a.real_jev:
        print("CẢNH BÁO: --real-jev gọi Jev thật, mỗi mẫu tốn tiền theo JEV_BUDGET_USD.")
        if input("Gõ YES để tiếp tục: ").strip() != "YES":
            raise SystemExit("đã hủy")
    from app.db import engine
    src = Path(a.db) if a.db else engine.db_path()
    out = Path(a.out) if a.out else ROOT / "runs" / f"latency_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="lat_"))
    db = tmp / "lat.duckdb"
    shutil.copy2(src, db)
    old_env = os.environ.get("LATENCY_LOG_DIR")
    os.environ["LATENCY_LOG_DIR"] = str(out)
    cfg = {**machine_config(), "source_db": str(src), "n": a.n, "warmup": a.warmup, "mode": "cold" if a.cold else "warm",
           "jev": "REAL" if a.real_jev else "MOCK"}
    L = [f"# Độ trễ nội bộ (p17) {cfg['time']}", "", "Cấu hình: " + json.dumps(cfg, ensure_ascii=False), "",
         "Số liệu `recommend_mock` dùng MockJev (MOCK): không vào báo cáo kết quả Jev.", ""]
    tables = []
    try:
        if a.cold:
            rows = run_cold(db, a.n, out)
            write_csv(out / "samples_cold.csv", rows)
            tables += [("cold", k, summarize([r[k] for r in rows])) for k in rows[0]]
        else:
            conn = engine.get_conn(db)
            from app.models.hypernet_lstm import HypernetLSTMViews
            env, info = build_env(conn, factory or HypernetLSTMViews, a.real_jev)
            cfg["fit_ms_once"], cfg["data_latest"], cfg["n_tickers"] = info["fit_ms"], info["latest"], info["n_tickers"]
            if a.replay_date:
                from app.data import intraday_store as store
                rows, table, note = replay(info, a.intraday_db or store.db_path(), a.replay_date, a.n, a.warmup, a.speeds, a.decide)
                write_csv(out / f"samples_replay_{a.replay_date}.csv", rows)
                L += [f"## Phát lại {a.replay_date}", note, "", "| tốc độ | số snapshot | thông lượng (/s) | lag p50 ms | p95 ms | p99 ms | max ms |",
                      "|---|---|---|---|---|---|---|"]
                L += [f"| x{t['speed']:g} | {t['snapshots']} | {fmt(t['throughput_per_s'])} | {fmt(t['lag_p50'])} | {fmt(t['lag_p95'])} | "
                      f"{fmt(t['lag_p99'])} | {fmt(t['lag_max'])} |" for t in table]
                if a.decide:
                    L += ["", "| tốc độ | đạt hạn chót | tick | Jev gọi | Jev dùng lại | khoá đổi |", "|---|---|---|---|---|---|"]
                    L += [f"| x{t['speed']:g} | {fmt(None if t['deadline_rate'] is None else 100 * t['deadline_rate'])}% | {t['snapshots']} | "
                          f"{t['jev_called']} | {t['jev_reused']} | {t['key_changes']} |" for t in table]
                    L += ["", "Jev: " + ("REAL" if a.real_jev else "MOCK (không vào báo cáo kết quả Jev)")]
                for k in ("ms", "ms_fast", "ms_rules", "ms_jev", "ms_orders", "ms_write", "ms_read", "ms_nowcast", "ms_extend", "ms_predict"):
                    if k in rows[0]:
                        tables.append(("replay", k, summarize([r[k] for r in rows])))
            else:
                for name, fn in env.items():
                    rows = collect(fn, a.n, a.warmup)
                    write_csv(out / f"samples_{name}.csv", rows)
                    tables += [(name, k, summarize([r[k] for r in rows])) for k in rows[0] if k.startswith("ms")]
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)
        if old_env is None:
            os.environ.pop("LATENCY_LOG_DIR", None)
        else:
            os.environ["LATENCY_LOG_DIR"] = old_env
    L += ["", "| mục | chỉ số | n | p50 [CI95] | p95 [CI95] | p99 [CI95] | mean | max |", "|---|---|---|---|---|---|---|---|"]
    for name, k, s in tables:
        c = lambda q, s=s: "n/a" if s.get(q) is None else f"{fmt(s[q])} [{fmt(s[q + '_lo'])}; {fmt(s[q + '_hi'])}]"
        L.append(f"| {name} | {k} | {s['n']} | {c('p50')} | {c('p95')} | {c('p99')} | {fmt(s.get('mean'))} | {fmt(s.get('max'))} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))
    print(f"\nmẫu thô và tóm tắt: {out}")
    return out


if __name__ == "__main__":
    main()
