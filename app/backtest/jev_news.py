"""Jev đọc tiêu đề tin theo mã. Tiêu chí K0–K3 (`role_check`, `evaluate`) ghi trước lần gọi Jev đầu tiên.

Vai của Jev: xếp loại từng tiêu đề tin là tốt, xấu hay trung tính cho cổ đông (câu `choice`, bộ v6); câu trả lời nằm trong câu chữ.
Code gộp: điểm của mã tại mốc t = Σ (p_tốt − p_xấu) trên tối đa 10 tin mới nhất đăng trong 20 phiên tới t (chỉ dữ liệu ≤ t).
Chỉ đo ở chế độ SHADOW, không vào quyết định. Mốc: 111 ngày của run Jev v4; nhãn: lợi suất log 20 phiên từ phiên sau mốc vượt
trung bình các mã; chấm bằng AUC theo ngày và log loss của hồi quy logistic một biến fit trên đoạn trong mẫu.
"""
import json
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from app.backtest import ic_test as IT
from app.backtest.jev_backtest import DDL as EVAL_DDL
from app.config import load_questions
from app.db import repository

STRATEGY, VERSION = "JEV_NEWS", "v6"
H, SHIFT, SPLIT = 20, 1, pd.Timestamp("2022-01-01")
VIEW_RUNS = {"B3": ("p22b_20261210_0055", "B3"), "B4": ("p22p_20261210_0126", "B4")}
WINDOW, MAX_NEWS, INS_DAYS = 20, 10, 90
NEUTRAL, POS, NEG = "trung_tinh_hoac_khong_lien_quan", "tin_tot_cho_co_dong", "tin_xau_cho_co_dong"
CANDIDATES = ("JEV", "INS")
BASELINES = ("MOM", "B3", "B4", "LEX")
ALPHA, MIN_ACC = 0.05, 0.80
INSIDER_CODES = ("DDIND", "DDINS", "DDRP")
EVENTS_DDL = ("CREATE TABLE IF NOT EXISTS market.events_vci (ticker VARCHAR NOT NULL, id VARCHAR NOT NULL, event_code VARCHAR, "
              "public_date DATE, action VARCHAR, title VARCHAR, PRIMARY KEY (ticker, id))")

POS_WORDS = ("lãi", "lợi nhuận tăng", "tăng trưởng", "kỷ lục", "vượt kế hoạch", "vượt", "mua vào", "đăng ký mua", "đăng kí mua",
             "đã mua", "muốn mua", "trúng thầu", "hợp đồng", "khuyến nghị mua", "nâng hạng", "tăng trần", "bứt phá", "tăng mạnh",
             "mua ròng", "tăng cổ tức", "khả quan", "tích cực")
NEG_WORDS = ("lỗ", "thua lỗ", "giảm", "sụt", "lao dốc", "phạt", "xử phạt", "điều tra", "khởi tố", "bị bắt", "kiện", "nợ xấu",
             "bán ra", "đăng ký bán", "đăng kí bán", "đã bán", "muốn bán", "thoái vốn", "bán ròng", "giảm sàn", "bị hạ",
             "hạ xếp hạng", "hạ mục tiêu", "cảnh báo",
             "vi phạm", "đình chỉ", "pha loãng", "tiêu cực", "lao đao")
_words = lambda ws: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(ws, key=len, reverse=True)) + r")\b")
_POS, _NEG = _words(POS_WORDS), _words(NEG_WORDS)


def lex(title):
    """+1 / 0 / −1 theo số từ tích cực trừ tiêu cực ("lãi suất" không tính là "lãi")."""
    t = title.lower().replace("lãi suất", " ")
    return int(np.sign(len(_POS.findall(t)) - len(_NEG.findall(t))))


def lex_label(title):
    """Nhãn v6 của LEX cho kiểm tra vai trò."""
    return {1: POS, -1: NEG}.get(lex(title), NEUTRAL)


def momentum(px, members):
    """{mã: đà tăng 12-1 vượt trung bình} của các mã trong `members` có giá tại dòng cuối của `px` (đã cắt ≤ t); log, 4 chữ số.
    Thiếu lịch sử 251 phiên → None."""
    lp = np.log(px[list(members)].astype(float))
    ok = [m for m in members if np.isfinite(lp[m].iloc[-1])]
    lp = lp[ok]
    mom = (lp.iloc[-21] - lp.iloc[-251]) if len(lp) > 250 else pd.Series(np.nan, index=ok)
    mom = mom - mom.mean()
    return {m: round(float(mom[m]), 4) if np.isfinite(mom[m]) else None for m in ok}


def _view_scores(conn, day):
    """{tên mốc: Series q_raw theo mã} của B3, B4 tại `day`."""
    out = {}
    for name, (run_id, model) in VIEW_RUNS.items():
        v = conn.execute("SELECT ticker, q_raw FROM model.views WHERE run_id = ? AND model = ? AND rebalance_date = ?",
                         [run_id, model, pd.Timestamp(day).date()]).df()
        out[name] = v.set_index("ticker")["q_raw"].astype(float)
    return out


def date_auc(df, col):
    """AUC theo ngày của điểm `col` với nhãn `up` (hạng trung bình khi hoà); mốc chỉ có một lớp bị bỏ. Series index date."""
    out = {}
    for day, g in df.groupby("date"):
        n1 = int(g["up"].sum())
        n0 = len(g) - n1
        if n1 and n0:
            rk = stats.rankdata(g[col])
            out[day] = (rk[g["up"].values == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return pd.Series(out, dtype=float)


def _boot_ci(x, b=10_000, seed=20261217):
    m = np.random.default_rng(seed).choice(x, size=(b, len(x))).mean(axis=1)
    return tuple(float(v) for v in np.percentile(m, [2.5, 97.5]))


def window_news(conn, day, cal):
    """{mã: DataFrame (url, published_at, title)} gồm tối đa 10 tin mới nhất đăng từ phiên thứ 20 tính lùi tới `day` (gồm `day`).

    `cal`: lịch phiên (DatetimeIndex) tới ít nhất `day`."""
    day = pd.Timestamp(day)
    past = cal[cal <= day]
    start = past[-WINDOW] if len(past) >= WINDOW else past[0]
    df = conn.execute("SELECT ticker, url, published_at, title FROM market.news_cafef "
                      "WHERE CAST(published_at AS DATE) BETWEEN ? AND ? ORDER BY ticker, published_at DESC, url",
                      [start.date(), day.date()]).df()
    return {t: g.head(MAX_NEWS).reset_index(drop=True) for t, g in df.groupby("ticker")}


def state_of(ticker, titles):
    """(state gửi Jev, danh sách id) cho các tiêu đề của một mã."""
    ids = [f"h{i + 1:02d}" for i in range(len(titles))]
    return {"ma": ticker, "tin": dict(zip(ids, titles, strict=True))}, ids


def questions(ids):
    """Bộ câu hỏi v6: một câu choice `Q_<id>` cho mỗi id."""
    tpl = load_questions(VERSION)["template"]
    sub = lambda s, i: s.replace("{id}", i)
    return {f"Q_{i}": {"type": tpl["type"], "instructions": sub(tpl["instructions"], i),
                       "criteria": {k: sub(v, i) for k, v in tpl["criteria"].items()}} for i in ids}


def tone(answer):
    """p_tốt − p_xấu của một câu trả lời choice; thiếu xác suất → None."""
    pr = (answer or {}).get("probabilities")
    if not isinstance(pr, dict):
        return None
    return float(pr.get(POS, 0.0)) - float(pr.get(NEG, 0.0))


def run(conn, client, anchors, run_id, log=print):
    """Hỏi Jev cho từng mã có tin ở từng mốc; ghi một dòng dss.jev_eval (strategy JEV_NEWS) mỗi mốc. Trả số lời gọi OK."""
    conn.execute(EVAL_DDL)
    ok = 0
    for day in anchors:
        px = repository.load_panel(day, conn=conn)
        members = sorted(set(repository.load_members(day, conn=conn, universe="historical")) & set(px.columns))
        mom = momentum(px, members)
        news = window_news(conn, day, px.index)
        tick = {}
        for t in sorted(mom):
            g = news.get(t)
            if g is None or g.empty:
                tick[t] = {"status": "NO_NEWS", "items": []}
                continue
            state, ids = state_of(t, list(g["title"]))
            res = client.ask(state, questions(ids), run_id=run_id, as_of=pd.Timestamp(day).date())
            items = [{"url": u, "title": ti, "published_at": f"{p:%Y-%m-%d %H:%M}"}
                     for u, ti, p in zip(g["url"], g["title"], g["published_at"], strict=True)]
            if res.status == "OK":
                ok += 1
                for i, it in zip(ids, items, strict=True):
                    a = res.answers.get(f"Q_{i}") or {}
                    it.update({"choice": a.get("choice"), "probabilities": a.get("probabilities")})
            tick[t] = {"status": res.status, "reason": res.reason, "items": items}
        rec = {"in_sample": pd.Timestamp(day) < SPLIT, "tickers": tick, "mom": mom}
        df = pd.DataFrame({"run_id": [run_id], "strategy": [STRATEGY], "date": [pd.Timestamp(day).date()],
                           "record": [json.dumps(rec, ensure_ascii=False)]})
        repository.upsert("dss.jev_eval", df, ["run_id", "date"], conn)
        n_call = sum(1 for v in tick.values() if v["status"] != "NO_NEWS")
        log(pd.Timestamp(day).date(), f"{n_call} mã có tin", f"OK lũy kế {ok}")
    return ok


def insider_score(events, day):
    """{mã: số đăng ký mua − số đăng ký bán} của giao dịch nội bộ công bố trong 90 ngày tới `day` (public_date ≤ day)."""
    day = pd.Timestamp(day)
    e = events[(events["public_date"] <= day) & (events["public_date"] > day - pd.Timedelta(days=INS_DAYS))
               & events["event_code"].isin(INSIDER_CODES)]
    sign = e["action"].map({"Mua": 1, "Bán": -1}).fillna(0)
    return sign.groupby(e["ticker"]).sum().to_dict()


def score_frame(conn, run_id, px_full, events):
    """Bảng (date, ticker, in_sample, y, up, JEV, INS, MOM, B3, B4, LEX) trên các mốc của run và mã có nhãn.

    Mã mà lời gọi Jev lỗi bị bỏ khỏi mốc đó ở mọi điểm (lỗi Jev không phải xác suất 0). Mã không có tin: JEV = LEX = 0.
    Điểm thiếu của MOM, B3, B4 → trung vị của mốc."""
    rows = conn.execute("SELECT date, record FROM dss.jev_eval WHERE run_id = ? AND strategy = ? ORDER BY date",
                        [run_id, STRATEGY]).fetchall()
    parts = []
    for day, raw in rows:
        rec = json.loads(raw)
        y = IT.realized(px_full, day, H, SHIFT)
        if y is None:
            continue
        keep = {t: v for t, v in rec["tickers"].items() if v["status"] in ("OK", "NO_NEWS")}
        jev = {t: sum(tone(it) or 0.0 for it in v["items"]) for t, v in keep.items()}
        lx = {t: sum(lex(it["title"]) for it in v["items"]) for t, v in keep.items()}
        ins = insider_score(events, day)
        tick = list(keep)
        df = pd.DataFrame({"ticker": tick, "y": y.reindex(tick).astype(float).values,
                           "JEV": [jev[t] for t in tick], "LEX": [float(lx[t]) for t in tick],
                           "INS": [float(ins.get(t, 0)) for t in tick],
                           "MOM": [rec["mom"].get(t) for t in tick]}).dropna(subset=["y"])
        df["MOM"] = df["MOM"].astype(float)
        df["up"] = (df["y"] - df["y"].mean() > 0).astype(int)
        views = _view_scores(conn, day)
        for name in ("B3", "B4"):
            df[name] = views[name].reindex(df["ticker"]).values
        for c in ("MOM", "B3", "B4"):
            df[c] = df[c].fillna(df[c].median()).fillna(0.0)
        df.insert(0, "date", pd.Timestamp(day))
        df["in_sample"] = bool(rec["in_sample"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def holm(p):
    """p đã hiệu chỉnh Holm–Bonferroni (dict tên → p)."""
    order = sorted(p, key=p.get)
    out, run_max = {}, 0.0
    for k, name in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - k) * p[name]))
        out[name] = run_max
    return out


def _rank_x(df, col):
    """Hạng phần trăm của `col` trong từng mốc, trừ 0,5 (hoà → hạng trung bình)."""
    return df.groupby("date")[col].rank(pct=True) - 0.5


def log_losses(df):
    """Log loss theo mốc trên đoạn ngoài mẫu của hồi quy logistic một biến (hạng trong mốc) fit trên đoạn trong mẫu.

    CONST: chỉ hệ số chặn. Trả DataFrame (index ngày ngoài mẫu, cột = điểm) và dict hệ số."""
    ins, out = df[df["in_sample"]], df[~df["in_sample"]]
    eps, res, coef = 1e-12, {}, {}
    p0 = float(np.clip(ins["up"].mean(), eps, 1 - eps))
    ll = lambda y, p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    res["CONST"] = ll(out["up"], p0).groupby(out["date"]).mean()
    coef["CONST"] = (float(np.log(p0 / (1 - p0))), 0.0)
    for c in CANDIDATES + BASELINES:
        m = LogisticRegression(C=1e6, max_iter=1000).fit(_rank_x(ins, c).to_frame(), ins["up"])
        p = np.clip(m.predict_proba(_rank_x(out, c).to_frame())[:, 1], eps, 1 - eps)
        res[c] = ll(out["up"], p).groupby(out["date"]).mean()
        coef[c] = (float(m.intercept_[0]), float(m.coef_[0, 0]))
    return pd.DataFrame(res), coef


def evaluate(df):
    """Tiêu chí đăng ký trước. AUC theo ngày (TB, CI, p > 0,5) cho trong và ngoài mẫu; kết luận chỉ trên ngoài mẫu:
    K1[c] — AUC ngoài mẫu > 0,5 với p Holm (trên hai ứng viên JEV, INS) < 0,05; K2[c] — K1 và c hơn mốc so sánh có AUC ngoài mẫu
    cao nhất với p cặp < 0,05; K3[c] — log loss ngoài mẫu thấp hơn CONST với p cặp theo mốc < 0,05."""
    res = {}
    for name, part in (("in", df[df["in_sample"]]), ("out", df[~df["in_sample"]])):
        auc = {c: date_auc(part, c) for c in CANDIDATES + BASELINES}
        s = {"n_dates": int(auc["JEV"].size), "n_obs": len(part)}
        for c, a in auc.items():
            s[c] = {"auc": float(a.mean()), "ci": _boot_ci(a.values),
                    "p": float(stats.ttest_1samp(a.values, 0.5, alternative="greater").pvalue)}
        best = max(BASELINES, key=lambda c: s[c]["auc"])
        s["best"] = best
        adj = holm({c: s[c]["p"] for c in CANDIDATES})
        for c in CANDIDATES:
            d = (auc[c] - auc[best]).dropna()
            s[c]["p_holm"] = adj[c]
            s[c]["vs_best"] = {"diff": float(d.mean()),
                               "p": float(stats.ttest_1samp(d.values, 0.0, alternative="greater").pvalue)}
            s[c]["K1"] = s[c]["auc"] > 0.5 and adj[c] < ALPHA
            s[c]["K2"] = s[c]["K1"] and s[c]["vs_best"]["diff"] > 0 and s[c]["vs_best"]["p"] < ALPHA
        res[name] = s
    ll, coef = log_losses(df)
    res["logloss"] = {c: {"mean": float(ll[c].mean()), "coef": coef[c]} for c in ll}
    for c in CANDIDATES + BASELINES:
        d = (ll["CONST"] - ll[c]).dropna()
        res["logloss"][c]["p_vs_const"] = float(stats.ttest_1samp(d.values, 0.0, alternative="greater").pvalue)
        res["logloss"][c]["K3"] = bool(d.mean() > 0 and res["logloss"][c]["p_vs_const"] < ALPHA)
    return res


def role_check(labels, answers):
    """K0 — vai trò: độ đúng của Jev so với nhãn tác giả gán trước (≥ 80%), so với LEX bằng McNemar một phía.

    `labels`: DataFrame (url, title, label); `answers`: {url: lựa chọn của Jev}. Tin không có câu trả lời → tính sai."""
    from app.backtest.jev_router_eval import mcnemar_greater, wilson
    y = labels["label"].tolist()
    jev = [answers.get(u) for u in labels["url"]]
    lx = [lex_label(t) for t in labels["title"]]
    cj = [a == b for a, b in zip(jev, y, strict=True)]
    cl = [a == b for a, b in zip(lx, y, strict=True)]
    n = len(y)
    only_j, only_l, p = mcnemar_greater(cj, cl)
    acc = sum(cj) / n
    return {"n": n, "acc_jev": acc, "ci_jev": wilson(sum(cj), n), "acc_lex": sum(cl) / n,
            "acc_major": max(y.count(k) for k in set(y)) / n,
            "only_jev": only_j, "only_lex": only_l, "p_mcnemar": float(p),
            "missing": sum(a is None for a in jev), "K0": acc >= MIN_ACC}
