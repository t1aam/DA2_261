"""Jev đọc tiêu đề tin theo mã. Tiêu chí K0–K3 ghi trước lần gọi Jev đầu tiên.

    python -m scripts.run_jev_news --db D events [--tickers ...]  # sự kiện VCI (giao dịch nội bộ) của 56 mã
    python -m scripts.run_jev_news --db D sample                  # 200 tin để tác giả gán nhãn → config/jev_news/labels_v1.csv
    python -m scripts.run_jev_news --db D ask --dates 2019-01-03  # gọi Jev thật ở vài ngày (TỐN TIỀN, người dùng đã đồng ý ≤ 1 USD)
    python -m scripts.run_jev_news --db D ask                     # gọi Jev thật ở 111 mốc, ngoài mẫu trước (TỐN TIỀN)
    python -m scripts.run_jev_news --db D eval                    # chấm → reports/p28_jev_news.md, reports/tables/p28_jev_news_*.csv

Tin CafeF tải bằng `python -m app.data.news_sources`. Ngân sách: tổng đã tiêu trước task + `--extra-usd`, tính trên cả hai run của
task (chạy lại sau khi bị ngắt không nới trần). Khoá API đọc từ môi trường hoặc `--env-file`, không in ra.
"""
import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import jev_news as JN
from app.config import load_env, load_settings
from app.db import engine, repository
from app.dss.monitoring.jev_client import JevClient

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "config" / "jev_news" / "labels_v1.csv"
RUN_ID, SEED, N_LABEL = "jevN_p28", 20261217, 200


def anchors(conn):
    """111 mốc của run Jev v4 trên hệ thống cuối."""
    return [r[0] for r in conn.execute("SELECT DISTINCT date FROM dss.jev_eval WHERE run_id = 'jevE_p24v4h_J' ORDER BY date")
            .fetchall()]


def tickers(conn):
    """Hợp các thành viên rổ lịch sử ở mọi mốc."""
    return sorted({t for d in anchors(conn) for t in repository.load_members(d, conn=conn, universe="historical")})


def cmd_events(conn, only=None):
    """Sự kiện VCI (mọi loại) của các mã (hoặc chỉ `only`) từ 2017-08-01, ghi `market.events_vci`."""
    from app.data.vci_client import VciClient, VciError
    conn.execute(JN.EVENTS_DDL)
    c, rep = VciClient(), {}
    try:
        for t in only or tickers(conn):
            try:
                rows = [r for y in range(2017, datetime.now().year + 1)
                        for r in c.get_events(t, max(f"{y}-01-01", "2017-08-01"), f"{y}-12-31")]
            except VciError as e:
                rep[t] = type(e).__name__
                continue
            df = pd.DataFrame([{"ticker": t, "id": str(r.get("id")), "event_code": r.get("eventCode"),
                                "public_date": pd.to_datetime(r.get("publicDate")).date() if r.get("publicDate") else None,
                                "action": r.get("actionTypeVi"), "title": r.get("eventTitleVi")} for r in rows])
            if len(df):
                repository.upsert("market.events_vci", df.drop_duplicates("id"), ["ticker", "id"], conn)
            rep[t] = len(df)
    finally:
        c.close()
    print({"tickers": len(rep), "rows": sum(v for v in rep.values() if isinstance(v, int)),
           "errors": [t for t, v in rep.items() if not isinstance(v, int)]})


def windows(conn, days):
    """DataFrame (date, ticker, url, published_at, title) của mọi tin sẽ gửi Jev ở các mốc `days` (thành viên có giá tại mốc)."""
    px = repository.load_panel("2100-01-01", conn=conn)
    parts = []
    for d in days:
        members = set(repository.load_members(d, conn=conn, universe="historical"))
        ok = {m for m in members if m in px.columns and np.isfinite(px[m].loc[:pd.Timestamp(d)].iloc[-1])}
        for t, g in JN.window_news(conn, d, px.index[px.index <= pd.Timestamp(d)]).items():
            if t in ok:
                parts.append(g.assign(date=pd.Timestamp(d), ticker=t))
    return pd.concat(parts, ignore_index=True)


def cmd_sample(conn):
    """200 tin (url duy nhất) phân tầng theo năm đăng, hạt giống cố định; cột label để trống cho tác giả gán TRƯỚC khi gọi Jev."""
    if LABELS.exists():
        print(f"{LABELS} đã có (đã đóng băng), không ghi đè")
        return
    w = windows(conn, anchors(conn)).drop_duplicates("url")
    w["year"] = w["published_at"].dt.year
    years = sorted(w["year"].unique())
    rng = np.random.RandomState(SEED)
    per = {y: N_LABEL // len(years) + (1 if i < N_LABEL % len(years) else 0) for i, y in enumerate(years)}
    pick = pd.concat([g.iloc[rng.permutation(len(g))[:per[y]]] for y, g in w.groupby("year")])
    pick = pick.sort_values("published_at").reset_index(drop=True)
    pick.insert(0, "id", [f"n{i + 1:03d}" for i in range(len(pick))])
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    pick.assign(label="")[["id", "ticker", "published_at", "url", "title", "label"]].to_csv(LABELS, index=False)
    print({"pool": len(w), "picked": len(pick), "per_year": {int(k): int(v) for k, v in pick["published_at"].dt.year
                                                             .value_counts().sort_index().items()}})


def _spent(conn):
    return float(conn.execute("SELECT COALESCE(SUM(usd), 0) FROM dss.jev_calls WHERE NOT cache_hit AND run_id IS DISTINCT FROM ?",
                              [RUN_ID]).fetchone()[0])


def cmd_ask(conn, dates, extra_usd, env_file):
    """Gọi Jev thật; mốc ngoài mẫu trước (đăng ký trước). Trần = đã tiêu ngoài run này + extra_usd."""
    load_env(env_file)
    settings = copy.deepcopy(load_settings())
    settings["jev"]["questions_version"] = JN.VERSION
    client = JevClient(conn, settings, budget_usd=_spent(conn) + extra_usd)
    if dates:
        days = [pd.Timestamp(d).date() for d in dates]
    else:
        a = anchors(conn)
        days = [d for d in a if pd.Timestamp(d) >= JN.SPLIT] + [d for d in a if pd.Timestamp(d) < JN.SPLIT]
    ok = JN.run(conn, client, days, RUN_ID)
    used = conn.execute("SELECT COALESCE(SUM(usd), 0), COUNT(*), median(latency_ms) FROM dss.jev_calls "
                        "WHERE run_id = ? AND NOT cache_hit", [RUN_ID]).fetchone()
    print({"days": len(days), "ok_calls": ok, "run_usd": round(float(used[0]), 6), "paid_calls": used[1],
           "median_ms": used[2]})


def _fmt(s):
    return f"{s['auc']:.3f} | [{s['ci'][0]:.3f}; {s['ci'][1]:.3f}] | {s['p']:.3f}"


def cmd_eval(conn):
    """Chấm theo tiêu chí đăng ký trước; ghi báo cáo và bảng."""
    a = set(pd.to_datetime(anchors(conn)))
    px = repository.load_panel("2100-01-01", conn=conn)
    events = conn.execute("SELECT ticker, event_code, public_date, action FROM market.events_vci").df()
    events["public_date"] = pd.to_datetime(events["public_date"])
    df = JN.score_frame(conn, RUN_ID, px, events)
    df = df[df["date"].isin(a)] if not df.empty else df
    if df.empty:
        print("chưa có mốc nào")
        return
    res = JN.evaluate(df)
    rows = conn.execute("SELECT date, record FROM dss.jev_eval WHERE run_id = ? AND strategy = ?", [RUN_ID, JN.STRATEGY]).fetchall()
    ans, status = {}, {}
    for d, raw in rows:
        for v in json.loads(raw)["tickers"].values():
            status[v["status"]] = status.get(v["status"], 0) + 1
            for it in v["items"]:
                ans.setdefault(it["url"], it.get("choice"))
    lab = pd.read_csv(LABELS)
    role = JN.role_check(lab, ans)
    meta = conn.execute("SELECT COUNT(*), COALESCE(SUM(usd), 0), MAX(model_version), SUM(CASE WHEN status = 'OK' THEN 1 ELSE 0 END), "
                        "median(latency_ms) FROM dss.jev_calls WHERE run_id = ? AND NOT cache_hit", [RUN_ID]).fetchone()
    n_news = conn.execute("SELECT COUNT(*), MIN(published_at), MAX(published_at) FROM market.news_cafef").fetchone()
    mock = meta[2] == "MOCK"
    tables = ROOT / "reports" / "tables"
    df.to_csv(tables / "p28_jev_news_scores.csv", index=False)
    per = pd.DataFrame({c: JN.date_auc(df, c) for c in JN.CANDIDATES + JN.BASELINES})
    per.index.name = "date"
    per.to_csv(tables / "p28_jev_news_date_auc.csv")
    yes = lambda b: "**ĐẠT**" if b else "**không đạt**"
    L = [f"# Jev đọc tiêu đề tin theo mã{' — MOCK, KHÔNG DÙNG' if mock else ''}", "",
         (f"Sinh bởi `python -m scripts.run_jev_news eval` lúc {datetime.now():%Y-%m-%d %H:%M}, run `{RUN_ID}`, mô hình `{meta[2]}`, "
          "bộ câu hỏi v6. Giả định A113. Mọi số do script sinh. Tiêu chí K0–K3 ghi trước lần gọi Jev đầu tiên; chỉ SHADOW."), "",
         f"- Tin CafeF trong CSDL: {n_news[0]} ({n_news[1]:%Y-%m-%d} → {n_news[2]:%Y-%m-%d}).",
         (f"- Lời gọi Jev trả tiền: {meta[0]} (OK {meta[3]}), chi phí {meta[1]:.6f} USD, độ trễ trung vị {meta[4]:.0f} ms. "
          f"Trạng thái theo (mã, mốc): {', '.join(f'{k} {v}' for k, v in sorted(status.items()))}."), "",
         "## K0 — Jev có làm đúng vai (xếp loại tiêu đề) không", "",
         (f"{role['n']} tiêu đề, tác giả gán nhãn trước khi gọi Jev. Jev đúng {role['acc_jev']:.1%} "
          f"(Wilson 95% [{role['ci_jev'][0]:.1%}; {role['ci_jev'][1]:.1%}]), LEX đúng {role['acc_lex']:.1%}, đoán luôn lớp đông nhất "
          f"đúng {role['acc_major']:.1%}; chỉ Jev đúng "
          f"{role['only_jev']}, chỉ LEX đúng {role['only_lex']}, McNemar một phía p = {role['p_mcnemar']:.2g}; thiếu câu trả lời "
          f"{role['missing']}. K0 (≥ 80%): {yes(role['K0'])}."), ""]
    for name, title in (("out", "Ngoài mẫu (từ 01/01/2022) — dùng để kết luận"), ("in", "Trong mẫu (trước 2022) — chỉ báo cáo")):
        s = res[name]
        L += [f"## {title}", "", f"{s['n_dates']} mốc, {s['n_obs']} cặp (mã, mốc).", "",
              "| Điểm | AUC theo ngày | CI 95% | p (> 0,5) |", "|---|---|---|---|"]
        L += [f"| {c} | {_fmt(s[c])} |" for c in JN.CANDIDATES + JN.BASELINES]
        L += ["", f"Mốc so sánh tốt nhất: {s['best']}."]
        for c in JN.CANDIDATES:
            v = s[c]
            L += [(f"- {c}: p Holm {v['p_holm']:.3f}, K1 {yes(v['K1'])}; hơn {s['best']} {v['vs_best']['diff']:+.3f}, "
                   f"p cặp {v['vs_best']['p']:.3f}, K2 {yes(v['K2'])}.")]
        L += [""]
    ll = res["logloss"]
    L += ["## K3 — log loss ngoài mẫu", "",
          "Hồi quy logistic một biến trên hạng trong mốc, fit trên đoạn trong mẫu; CONST chỉ có hệ số chặn. ln 2 = 0,6931.", "",
          "| Mô hình | Log loss ngoài mẫu | Hệ số (chặn, dốc) | p (thấp hơn CONST) | K3 |", "|---|---|---|---|---|",
          f"| CONST | {ll['CONST']['mean']:.4f} | {ll['CONST']['coef'][0]:+.3f} | | |"]
    L += [f"| {c} | {ll[c]['mean']:.4f} | {ll[c]['coef'][0]:+.3f}, {ll[c]['coef'][1]:+.3f} | {ll[c]['p_vs_const']:.3f} | "
          f"{'đạt' if ll[c]['K3'] else 'không'} |" for c in JN.CANDIDATES + JN.BASELINES]
    jev_ok = role["K0"] and res["out"]["JEV"]["K1"] and res["out"]["JEV"]["K2"]
    ins_ok = res["out"]["INS"]["K1"] and res["out"]["INS"]["K2"]
    L += ["", "## Kết luận theo quy tắc đăng ký trước", "",
          f"- JEV hiệu quả (K0, K1, K2): {yes(jev_ok)}.", f"- INS hiệu quả (K1, K2): {yes(ins_ok)}.", "",
          ("JEV = Σ (p_tốt − p_xấu) trên tối đa 10 tin mới nhất trong 20 phiên tới t; LEX = Σ điểm từ khoá trên cùng các tin; "
           "INS = số đăng ký mua − bán của giao dịch nội bộ công bố trong 90 ngày tới t; MOM = đà tăng 12-1; B3, B4 = q_raw của view tại mốc. Lưu ý: đoạn từ "
           "2022 đã được xem nhiều lần, p là danh nghĩa."), ""]
    out = ROOT / "reports" / "p28_jev_news.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(out, {"K0": role["K0"], "acc": round(role["acc_jev"], 3),
                **{c: (round(res["out"][c]["auc"], 4), res["out"][c]["K1"], res["out"][c]["K2"]) for c in JN.CANDIDATES},
                "JEV_ok": jev_ok, "INS_ok": ins_ok})


def main(argv=None):
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(prog="python -m scripts.run_jev_news")
    ap.add_argument("cmd", choices=["events", "sample", "ask", "eval"])
    ap.add_argument("--db")
    ap.add_argument("--dates", nargs="+")
    ap.add_argument("--extra-usd", type=float, default=1.0)
    ap.add_argument("--env-file")
    ap.add_argument("--tickers", nargs="+", help="events: chỉ tải lại các mã này")
    a = ap.parse_args(argv)
    conn = engine.get_conn(a.db)
    {"events": lambda: cmd_events(conn, a.tickers), "sample": lambda: cmd_sample(conn),
     "ask": lambda: cmd_ask(conn, a.dates, a.extra_usd, a.env_file), "eval": lambda: cmd_eval(conn)}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
