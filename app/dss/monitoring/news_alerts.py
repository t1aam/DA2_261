"""Cảnh báo mềm từ tin: Jev xếp loại từng tiêu đề tin CafeF của mã là tốt, xấu hay trung tính cho cổ đông (bộ v6).

Chỉ để tham khảo trên trang Khuyến nghị: không đổi tỷ trọng, không vào hệ luật hay cổng Jev, không dự báo lợi suất (run
jevN_p28: AUC ngoài mẫu 0,517, p = 0,10). Cách hỏi giữ đúng như lần kiểm vai trò K0 (đúng 85% trên 200 tiêu đề gán tay): mỗi mã
một lời gọi với tối đa 10 tin mới nhất đăng trong 20 phiên tới t, chỉ dữ liệu ≤ t. Lỗi Jev → tin chưa có nhãn, không coi là
trung tính. Cảnh báo = tin mà lựa chọn của Jev là `tin_xau_cho_co_dong`.

    python -m app.dss.monitoring.news_alerts update [--db D] [--as-of YYYY-MM-DD] [--env-file F]
"""
import argparse
import copy
import sys
from datetime import date, timedelta

import pandas as pd

from app.backtest import jev_news as JN
from app.config import load_env, load_settings
from app.data.news_sources import CafefNews, cafef_link, load_news
from app.db import engine, repository
from app.dss.monitoring.jev_client import JevClient

RUN_ID = "news_live"
LABELS = (JN.NEUTRAL, JN.POS, JN.NEG)


def calendar(conn, as_of):
    """Các phiên VNINDEX tới `as_of` (gồm `as_of`)."""
    rows = conn.execute("SELECT date FROM market.index_daily WHERE index_code = 'VNINDEX' AND date <= ? ORDER BY date",
                        [pd.Timestamp(as_of).date()]).fetchall()
    return pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows])


def _window(conn, as_of):
    cal = calendar(conn, as_of)
    return JN.window_news(conn, as_of, cal) if len(cal) else {}


def label_new(conn, client, as_of, tickers, run_id=RUN_ID):
    """Gọi Jev một lần cho mỗi mã trong `tickers` có tin chưa có nhãn trong cửa sổ tới `as_of`; ghi nhãn của các tin đó vào
    `dss.news_labels` (tin đã có nhãn giữ nguyên). Trả {mã: trạng thái lời gọi}."""
    news = _window(conn, as_of)
    done = set(conn.execute("SELECT ticker, url FROM dss.news_labels").fetchall())
    out = {}
    for t in sorted(set(tickers) & set(news)):
        g = news[t]
        if all((t, u) in done for u in g["url"]):
            continue
        state, ids = JN.state_of(t, list(g["title"]))
        res = client.ask(state, JN.questions(ids), run_id=run_id, as_of=pd.Timestamp(as_of).date())
        out[t] = res.status
        if res.status != "OK":
            continue
        rows = []
        for i, u in zip(ids, g["url"], strict=True):
            a = res.answers.get(f"Q_{i}") or {}
            if (t, u) in done or a.get("choice") not in LABELS:
                continue
            pr = a.get("probabilities") or {}
            rows.append({"ticker": t, "url": u, "choice": a["choice"], "p_good": pr.get(JN.POS), "p_bad": pr.get(JN.NEG),
                         "model_version": res.model, "run_id": run_id, "labeled_at": pd.Timestamp.now()})
        if rows:
            repository.upsert("dss.news_labels", pd.DataFrame(rows), ["ticker", "url"], conn)
    return out


def held_tickers(tickers, hold, weights, orders):
    """Mã đang giữ (`hold`) hoặc sẽ giữ sau quyết định (`weights` khi có lệnh, không thì danh mục không đổi)."""
    after = weights if weights is not None and orders else hold
    return [t for t, h, a in zip(tickers, hold, after, strict=True) if h > 1e-6 or a > 1e-6]


def alerts(conn, as_of, tickers):
    """Tin trong cửa sổ tới `as_of` của `tickers` mà Jev xếp là xấu cho cổ đông, mới nhất trước. Chỉ đọc, không gọi Jev.

    Trả {"items": [{ticker, published_at, title, url, p_bad}], "n_news": số tin trong cửa sổ, "n_labeled": số tin có nhãn}."""
    news = _window(conn, as_of)
    g = [news[t] for t in sorted(set(tickers) & set(news))]
    df = pd.concat(g, ignore_index=True) if g else pd.DataFrame(columns=["ticker", "url", "published_at", "title"])
    lab = conn.execute("SELECT ticker, url, choice, p_bad FROM dss.news_labels").df()
    df = df.merge(lab, on=["ticker", "url"], how="left")
    bad = df[df["choice"] == JN.NEG].sort_values(["published_at", "ticker"], ascending=[False, True])
    items = [{"ticker": r.ticker, "published_at": f"{r.published_at:%Y-%m-%d %H:%M}", "title": r.title, "url": r.url,
              "link": cafef_link(r.url), "p_bad": None if pd.isna(r.p_bad) else round(float(r.p_bad), 3)} for r in bad.itertuples()]
    return {"items": items, "n_news": len(df), "n_labeled": int(df["choice"].notna().sum())}


def safe_alerts(conn, as_of, tickers):
    """`alerts` nhưng lỗi đọc (vd. CSDL chưa có lược đồ tin) chỉ thành {"items": [], "n_news": 0, "n_labeled": 0, "error": tên lỗi}:
    cảnh báo tin chỉ để tham khảo nên không được làm hỏng khuyến nghị."""
    try:
        return alerts(conn, as_of, tickers)
    except Exception as e:                      # noqa: BLE001
        return {"items": [], "n_news": 0, "n_labeled": 0, "error": type(e).__name__}


def update(conn, as_of=None, fetcher=None, client=None, log=print):
    """Tải trang tin mới của rổ VN30 hiện hành rồi gán nhãn tin mới trong cửa sổ bằng Jev (khoá, ngân sách từ môi trường).
    Lỗi mạng hay Jev chỉ ghi vào kết quả. Trả {"news": {mã: số tin hoặc lỗi}, "jev": {mã: trạng thái}}."""
    as_of = pd.Timestamp(as_of or date.today()).date()
    cal = calendar(conn, as_of)
    as_of = cal[-1].date() if len(cal) else as_of
    tickers = repository.load_members(as_of, conn=conn)
    own = fetcher is None
    fetcher = fetcher or CafefNews(max_pages=3)
    try:
        news = load_news(conn, fetcher, tickers, since=as_of - timedelta(days=40), log=log, max_errors=3)
    finally:
        if own:
            fetcher.close()
    if client is None:
        settings = copy.deepcopy(load_settings())
        settings["jev"]["questions_version"] = JN.VERSION
        client = JevClient(conn, settings)
    return {"news": news, "jev": label_new(conn, client, as_of, tickers)}


def main(argv=None):
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(prog="python -m app.dss.monitoring.news_alerts")
    ap.add_argument("cmd", choices=["update"])
    ap.add_argument("--db")
    ap.add_argument("--as-of")
    ap.add_argument("--env-file")
    a = ap.parse_args(argv)
    load_env(a.env_file)
    res = update(engine.get_conn(a.db), a.as_of, log=lambda *x: None)
    jev = pd.Series(res["jev"], dtype=object).value_counts().to_dict()
    err = {t: v for t, v in res["news"].items() if isinstance(v, str)}
    print({"news_tickers": len(res["news"]), "news_errors": err, "jev_calls": jev})
    return 0


if __name__ == "__main__":
    sys.exit(main())
