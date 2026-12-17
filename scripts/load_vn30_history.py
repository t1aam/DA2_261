"""Dựng rổ VN30 lịch sử từ config/vn30_history.csv và tải giá cựu thành viên (job tải dữ liệu — bọc `caffeinate -is`).

    PYTHONPATH=. python scripts/load_vn30_history.py [--db PATH] [--fetch]

Suy ngược từ rổ hiện hành (market.vn30_membership, valid_to IS NULL) qua các thay đổi có ngày (effective_date, hoặc
assumed_date nếu thiếu); ghi các đoạn hiệu lực vào market.vn30_membership_hist. Không sửa market.vn30_membership.
`--fetch`: gọi API VCI tải giá/vốn hoá/ngành cho mã chưa có giá trong DB.
"""
import argparse
import csv
from datetime import date, timedelta

from app.config import ROOT
from app.db import engine, repository

CSV = ROOT / "config" / "vn30_history.csv"
UNVERIFIED_BEFORE = date(2018, 1, 22)


def read_changes(path=CSV):
    """Các thay đổi có mã vào/ra: [(ngày, ra_set, vao_set, verified)] sắp theo ngày; dòng không có mã (ghi chú) bỏ qua."""
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            vao, ra = set(r["tickers_in"].split()), set(r["tickers_out"].split())
            if not (vao or ra):
                continue
            d = r["effective_date"] or r["assumed_date"]
            if not d:
                raise ValueError(f"thay đổi {sorted(vao)}/{sorted(ra)} không có ngày hiệu lực lẫn assumed_date")
            out.append((date.fromisoformat(d), vao, ra, r["status"] == "verified" and bool(r["effective_date"])))
    return sorted(out, key=lambda c: c[0])


def build_segments(current, changes, n=30):
    """Suy ngược từ rổ `current` (tập mã) qua `changes` → [(valid_from, valid_to|None, tập mã, flag)] theo thời gian.
    Đoạn trước thay đổi sớm nhất bị bỏ (không biết). Mỗi đoạn phải đúng n mã và mỗi thay đổi phải khớp (mã vào ∈ rổ sau,
    mã ra ∉ rổ sau), nếu không ném ValueError. flag 'unverified' nếu đoạn bắt đầu trước 23/07/2018 hoặc trong khoảng ngày của các thay
    đổi chưa xác minh; ngược lại 'ok' (mọi đoạn đều là SUY RA ngược từ rổ hiện hành, nên phụ thuộc các thay đổi sau nó)."""
    basket = set(current)
    if len(basket) != n:
        raise ValueError(f"rổ hiện hành có {len(basket)} mã, kỳ vọng {n}")
    by_date = {}
    for d, vao, ra, ver in changes:
        e = by_date.setdefault(d, [set(), set(), True])
        e[0] |= vao
        e[1] |= ra
        e[2] &= ver
    segs, end = [], None
    unver = [d for d, e in by_date.items() if not e[2]]
    lo, hi = min(unver, default=None), max(unver, default=None)
    for d in sorted(by_date, reverse=True):
        vao, ra, _ = by_date[d]
        if not vao <= basket or ra & basket:
            raise ValueError(f"{d}: thay đổi không khớp rổ (vào ngoài rổ: {sorted(vao - basket)}, ra còn trong rổ: {sorted(ra & basket)})")
        flag = "unverified" if d < UNVERIFIED_BEFORE or (unver and lo <= d <= hi) else "ok"
        segs.append((d, end, set(basket), flag))
        basket = (basket - vao) | ra
        end = d - timedelta(days=1)
    for d, e, b, _ in segs:
        if len(b) != n:
            raise ValueError(f"đoạn {d}..{e} có {len(b)} mã, kỳ vọng {n}")
    return segs[::-1]


def save_segments(conn, segs):
    """Ghi (thay hoàn toàn) market.vn30_membership_hist."""
    rows = [(t, d, e, f) for d, e, b, f in segs for t in sorted(b)]
    with engine.write(conn):
        conn.execute(repository.HIST_DDL)
        conn.execute("DELETE FROM market.vn30_membership_hist")
        conn.executemany("INSERT INTO market.vn30_membership_hist VALUES (?, ?, ?, ?)", rows)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args(argv)
    conn = engine.get_conn(a.db)
    cur = [r[0] for r in conn.execute("SELECT ticker FROM market.vn30_membership WHERE valid_to IS NULL").fetchall()]
    segs = build_segments(cur, read_changes())
    save_segments(conn, segs)
    print(f"{len(segs)} đoạn rổ (mỗi đoạn 30 mã):")
    for d, e, b, f in segs:
        print(f"  {d} .. {e or 'nay'}  {f}")
    tickers = sorted(set().union(*(b for _, _, b, _ in segs)))
    have = {r[0] for r in conn.execute("SELECT DISTINCT ticker FROM market.prices_daily").fetchall()}
    missing = [t for t in tickers if t not in have]
    print(f"{len(tickers)} mã từng trong rổ; chưa có giá: {missing}")
    if a.fetch and missing:
        from app.data.jobs import load_tickers
        from app.data.vci_client import VciClient
        client = VciClient()
        try:
            r = load_tickers(client, conn, missing)
        finally:
            client.close()
        print(f"tải được {len(r['ok'])}: {r['ok']}\nkhông có dữ liệu VCI: {r['no_data']}\nlỗi: {r['errors']}\nrun_id={r['run_id']}")


if __name__ == "__main__":
    main()
