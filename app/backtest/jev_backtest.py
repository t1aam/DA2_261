"""Backtest Jev: SHADOW rồi ENFORCE cho hệ luật R (B3) và R_B4 (B4), replay view đã lưu (không huấn luyện lại).

- `jev_extras(env)`: ngữ cảnh gửi Jev (chế độ thị trường, tóm tắt view, chất lượng dự báo) chỉ từ dữ liệu ≤ dates[i]; state còn được
  ẩn danh ở `build_state(anonymous=True)` (không ngày/mã/giá tuyệt đối).
- `CappedClient`: bọc client, vượt số request thật tối đa thì DỪNG backtest (không rơi lặng lẽ về hệ luật).
- `build_records`: mỗi mốc một dict (phương án, U ex-post, nhãn, câu trả lời Jev, quyết định thật) lưu ở `dss.jev_eval` để báo cáo/hiệu chỉnh
  chạy lại offline mà không gọi Jev.
(docs/ASSUMPTIONS.md).
"""
import json
import math

import numpy as np
import pandas as pd
import yaml

from app.backtest import experiments as E
from app.backtest import jev_eval as JE
from app.backtest.backtest import run_backtest
from app.backtest.jev_competence import load_competence
from app.config import ROOT, load_settings
from app.db import engine, repository
from app.dss.decision import calibration as C
from app.dss.decision.trade_gate import choose_target
from app.dss.monitoring import analogs as AN
from app.dss.monitoring.jev_client import state_hash

CAL_END = "2021-12-31"
PAIRS = (("B3", "R_shadow", "J"), ("B4", "R_B4_shadow", "J_B4"))
THRESH_FILE = ROOT / "config" / "jev_thresholds_calibrated.yaml"
THRESH_FILE_V4 = ROOT / "config" / "jev_thresholds_v4.yaml"
DDL = ("CREATE TABLE IF NOT EXISTS dss.jev_eval (run_id VARCHAR NOT NULL, strategy VARCHAR NOT NULL, date DATE NOT NULL, "
       "record JSON, PRIMARY KEY (run_id, date))")


def regime(idx, ret):
    """Chế độ thị trường từ VN30-Index `idx` (Series mức, ≤ t) và lợi suất log ngày `ret` (DataFrame, ≤ t)."""
    lv = idx.dropna()
    lr = np.log(lv).diff().dropna()
    r20 = ret.tail(20)
    c60 = ret.tail(60).dropna(axis=1)
    corr = c60.corr().to_numpy() if c60.shape[1] > 1 else None
    return {"vn30_vol20": float(lr.tail(20).std() * math.sqrt(252)) if len(lr) >= 20 else None,
            "mom60": float(lv.iloc[-1] / lv.iloc[-61] - 1) if len(lv) > 60 else None,
            "drawdown": float(lv.iloc[-1] / lv.tail(252).max() - 1),
            "breadth_vn30": float((r20.sum() > 0).sum() / max(r20.notna().any().sum(), 1)),
            "avg_corr": float((corr.sum() - len(corr)) / (len(corr) * (len(corr) - 1))) if corr is not None else None}


def view_summary(v):
    """Tóm tắt ViewSet không kèm mã: tỷ lệ view giữ, 3 view q cao nhất và thấp nhất (q, Ω, S_i)."""
    kept = np.flatnonzero(np.asarray(v.kept, dtype=bool))
    order = kept[np.argsort(np.asarray(v.q)[kept])]
    pick = lambda ix: [{"q": float(v.q[j]), "omega": float(v.omega[j]), "skill": float(v.skill[j])} for j in ix]
    return {"valid_ratio": float(len(kept) / max(len(v.q), 1)), "top": pick(order[::-1][:3]), "bottom": pick(order[:3])}


def rolling_quality(view_log, raw, cols, i, h, n=6):
    """Tỷ lệ đúng chiều của n view gần nhất đã đáo hạn (i_k + H ≤ i) và S_i trung bình của view hiện tại."""
    hits = []
    for ik, v in [x for x in view_log if x[0] + h <= i][-n:]:
        for t, q, k in zip(v.tickers, v.q, v.kept, strict=True):
            if k and t in cols:
                y = np.log(raw[ik + h, cols.index(t)] / raw[ik, cols.index(t)])
                if getattr(v, "relative", False):
                    y -= np.nanmean([np.log(raw[ik + h, cols.index(u)] / raw[ik, cols.index(u)]) for u in v.tickers if u in cols])
                if np.isfinite(y) and y != 0:
                    hits.append(np.sign(q) == np.sign(y))
    cur = view_log[-1][1]
    ks = np.asarray(cur.skill)[np.asarray(cur.kept, dtype=bool)]
    return {"rolling_hit_rate": float(np.mean(hits)) if hits else None, "rolling_skill": float(ks.mean()) if len(ks) else None,
            "n_hits": len(hits)}


def jev_extras(env):
    """kwargs cho build_state từ `env` của run_backtest (chỉ đọc raw[:i+1], ret, idx đã cắt ≤ dates[i])."""
    i, h = env["i"], env["H"]
    return {"market_regime": regime(env["idx"]["VN30"], env["ret"]), "views": view_summary(env["view"]),
            "forecast_quality": rolling_quality(env["view_log"], env["raw"], env["cols"], i, h),
            "pnl_since_rebalance": env["pnl"]}


def make_jev_extras(conn, run_id, lam, k=3):
    """`jev_extras` cho bộ câu hỏi v2 (few-shot): như `jev_extras` + `analogs` = k mốc quá khứ tương tự kèm phương án tốt nhất ex-post.

    Nhãn của mốc m tính bằng `JE.make_labels` từ giá ≤ t (chỉ khi i_m + H ≤ i — không rò rỉ), phương án của chính run này đã ghi ở
    `model.candidates` cho mốc m (mốc quá khứ). Closure giữ trạng thái: dùng một bản cho đúng một lần chạy."""
    anchors = []

    def extras(env):
        i, h = env["i"], env["H"]
        out = jev_extras(env)
        feat = AN.features(out["market_regime"], env["ret"])
        pxf = pd.DataFrame(env["raw"][:i + 1]).ffill().fillna(0.0).to_numpy(dtype=float)
        for a in anchors:
            if not a["done"] and a["i"] + h <= i:
                a["done"] = True
                cr = conn.execute("SELECT name, weights, metrics, passed_hard_rules FROM model.candidates WHERE run_id = ? AND "
                                  "rebalance_date = ?", [run_id, env["dates"][a["i"]].date()]).fetchall()
                if cr:
                    sel = [env["cols"].index(t) for t in a["tickers"]]
                    W = {n: np.asarray(w, dtype=float) for n, w, _, _ in cr}
                    cost = {n: json.loads(m).get("est_cost") or 0.0 for n, _, m, _ in cr}
                    U, _, _ = JE.realized_utilities(W, pxf[a["i"]:a["i"] + h + 1][:, sel], lam, cost, h)
                    a["label"] = JE.make_labels(U, {n: bool(p) for n, _, _, p in cr})[0]
        out["analogs"] = AN.nearest_analogs(feat, [{"i_label": a["i"] + h, "feat": a["feat"], "label": a["label"]} for a in anchors],
                                            i, k)
        anchors.append({"i": i, "tickers": list(env["ctx"].tickers), "feat": feat, "label": None, "done": False})
        return out
    return extras


class CappedClient:
    """Bọc JevClient/MockJev: đếm lời gọi KHÔNG phải cache hit; vượt `max_requests` thì ném RuntimeError (dừng backtest)."""

    def __init__(self, client, max_requests):
        """Bọc `client` và giới hạn số lần gọi tối đa `max_requests`."""
        self.client, self.max, self.real, self.hits = client, max_requests, 0, 0

    def ask(self, state, questions, run_id=None, as_of=None):
        """Gọi client như `JevClient.ask`; vượt trần số lần gọi thật thì ném RuntimeError (trước khi gửi request)."""
        if self.real >= self.max and not self._cached(state, questions):
            raise RuntimeError(f"vượt trần {self.max} request Jev thật: dừng backtest (kết quả dở dang không dùng)")
        r = self.client.ask(state, questions, run_id=run_id, as_of=as_of)
        if r.cache_hit:
            self.hits += 1
        else:
            self.real += 1
        return r

    def _cached(self, state, questions):
        """Request này sẽ trúng cache (không tốn tiền)? Client không có DB (mock) → coi như không."""
        conn = getattr(self.client, "conn", None)
        if conn is None:
            return False
        h = state_hash(self.client.model, state, questions)
        return conn.execute("SELECT 1 FROM dss.jev_calls WHERE state_hash = ? AND status = 'OK' LIMIT 1", [h]).fetchone() is not None


def run_strategy(conn, strategy, model, views, settings, client, run_id, end=None):
    """Chạy run_backtest cho đúng một chiến lược hệ luật/Jev với view replay; trả BacktestResult.

    `settings["jev"]["questions_version"]` = v2 → thêm ví dụ mốc tương tự vào state (`make_jev_extras`); v1 → không thêm."""
    p = settings["portfolio"]
    cls = E.replay_class(model, views, tau=p["tau_bl"], h=p["rebalance_every_h"], train_start=settings["backtest"]["train_start"])
    extras = jev_extras if settings["jev"]["questions_version"] in ("v1", "v3", "v4") else make_jev_extras(
        conn, run_id, settings["profiles"]["Cân bằng"]["lambda"])
    return run_backtest({model: cls}, strategies=[strategy], settings=settings, run_id=run_id, conn=conn, end=end,
                        client=client, jev_extras=extras)


def _san(o):
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(v) for v in o]
    if isinstance(o, (np.generic,)):
        return _san(o.item())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return o


def split_calls(calls):
    """[(ngày, answers JSON)] theo thứ tự ghi → {Timestamp: {'main': ..., 'reask': ...}}.

    Chính = lời gọi OK ĐẦU TIÊN của mốc có Q_ACTION (lời gọi chính luôn đủ câu hỏi đã kiểm lược đồ); hỏi lại = lời gọi OK kế tiếp SAU nó.
    - Không phân hỏi lại theo khoá trả về: phản hồi hỏi lại có thể kèm khoá thừa `Q_ACTION` (tests/attack/test_p6e3_records.py).
    - Bỏ qua dòng không có Q_ACTION đứng TRƯỚC lời gọi chính: chạy lại cùng run_id để lại dòng gọi thật cũ của lượt hỏi lại trước
      dòng cache mới; lấy dòng OK đầu tiên làm chính sẽ ghi nhầm câu hỏi lại → KeyError 'Q_ACTION'."""
    by_day = {}
    for d, a in calls:
        a = json.loads(a) if isinstance(a, str) else a
        if not isinstance(a, dict):
            continue
        day = by_day.setdefault(pd.Timestamp(d), {})
        if "main" not in day:
            if "Q_ACTION" in a or "Q_TRADE" in a:
                day["main"] = a
        else:
            day.setdefault("reask", a)
    return {k: v for k, v in by_day.items() if v}


def build_records(conn, run_id, strategy, model, res, views, settings):
    """Danh sách bản ghi mỗi mốc (xem jev_eval): U ex-post cần giá SAU mốc nên chỉ dùng để chấm điểm, không bao giờ đưa vào quyết định."""
    px = repository.load_panel("2100-01-01", conn=conn)
    dates, cols, pxf = px.index, list(px.columns), px.ffill().fillna(0.0).to_numpy(dtype=float)
    raw = px.to_numpy(dtype=float)
    vn30 = repository.load_index("2100-01-01", conn=conn)["VN30"]
    lam = settings["profiles"]["Cân bằng"]["lambda"]
    h = settings["portfolio"]["rebalance_every_h"]
    v4 = settings["jev"]["questions_version"] == "v4"
    calls = conn.execute("SELECT date, answers FROM dss.jev_calls WHERE run_id = ? AND status = 'OK' ORDER BY date, rowid", [run_id]).fetchall()
    by_day = split_calls(calls)
    out = []
    for d in res.decisions:
        day = d["date"]
        i = dates.get_loc(day)
        cr = conn.execute("SELECT name, weights, metrics, passed_hard_rules FROM model.candidates WHERE run_id = ? AND "
                          "rebalance_date = ?", [run_id, day.date()]).fetchall()
        cands = {n: {"passed": bool(p), "vol_h": json.loads(m).get("vol_h")} for n, _, m, p in cr}
        rec = {"strategy": strategy, "date": str(day.date()), "in_sample": bool(day <= pd.Timestamp(CAL_END)),
               "source": d["source"], "status": d["status"], "portfolio": d["portfolio"], "rule_portfolio": d["rule_portfolio"],
               "cands": cands, "U": {}, "label_portfolio": None, "label_action": None, "label_untrusted": None,
               "label_alert": None, "realized_vol": None, "answers": by_day.get(day, {}).get("main"),
               "reask": by_day.get(day, {}).get("reask"), "reask_set": None}
        if v4:
            rec["target"] = choose_target({n for n, c in cands.items() if c["passed"]}, d["rule_portfolio"])
            mm = {n: json.loads(m) for n, _, m, p in cr if p}
            eu = {n: m["exp_ret_h"] - (0.0 if n == "HOLD" else m.get("est_cost") or 0.0) - lam / 2 * m["vol_h"] ** 2
                  for n, m in mm.items() if m.get("exp_ret_h") is not None and m.get("vol_h") is not None}
            rec["argmax_eu"], rec["label_trade"] = (max(eu, key=eu.get) if eu else None), None
        if i + h < len(dates) and dates[i + h] > pd.Timestamp(CAL_END) >= day:
            rec["in_sample"] = False
        if i + h < len(dates) and cr:
            sel = [cols.index(t) for t in d["tickers"]]
            W = {n: np.asarray(w, dtype=float) for n, w, _, _ in cr}
            cost = {n: json.loads(m).get("est_cost") or 0.0 for n, _, m, _ in cr}
            U, _, DD = JE.realized_utilities(W, pxf[i:i + h + 1][:, sel], lam, cost, h)
            rec["U"] = U
            rec["label_portfolio"], rec["label_action"] = JE.make_labels(U, {n: c["passed"] for n, c in cands.items()})
            if v4 and rec["target"]:
                rec["label_trade"] = JE.label_trade(U, rec["target"])
            rec["label_alert"] = int(DD.get("HOLD", 0.0) <= -0.05)
            win = np.log(vn30.reindex(dates[i:i + h + 1]).ffill()).diff().dropna()
            rec["realized_vol"] = float(win.std() * math.sqrt(252))
            v = views[model].get(day)
            if v is not None:
                kept = v[v["kept"].astype(bool)]
                y = {t: np.log(raw[i + h, cols.index(t)] / raw[i, cols.index(t)]) for t in kept.index if t in cols}
                hit = [np.sign(kept.loc[t, "q"]) == np.sign(yy) for t, yy in y.items() if np.isfinite(yy) and yy != 0]
                rec["label_untrusted"] = int(np.mean(hit) <= 0.5) if hit else None
        out.append(_san(rec))
    return out


def save_records(conn, run_id, recs):
    """Lưu bản ghi Jev của `run_id` vào DuckDB."""
    with engine.write(conn):
        conn.execute(DDL)
        conn.execute("DELETE FROM dss.jev_eval WHERE run_id = ?", [run_id])
        conn.executemany("INSERT INTO dss.jev_eval VALUES (?, ?, ?, ?)",
                         [(run_id, r["strategy"], r["date"], json.dumps(r, ensure_ascii=False)) for r in recs])


def load_records(conn, run_id):
    """Đọc lại bản ghi Jev của `run_id` từ DuckDB."""
    conn.execute(DDL)
    return [json.loads(x[0]) for x in conn.execute("SELECT record FROM dss.jev_eval WHERE run_id = ? ORDER BY date", [run_id]).fetchall()]


def call_stats(conn, run_id, n_moc):
    """Token, USD, độ trễ (chỉ lời gọi mạng thật), số cache hit/UNAVAILABLE của một run."""
    real = conn.execute("SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(usd), 0), "
                        "quantile_cont(latency_ms, 0.5), quantile_cont(latency_ms, 0.95) FROM dss.jev_calls WHERE run_id = ? "
                        "AND NOT cache_hit AND status = 'OK'", [run_id]).fetchone()
    hit, bad = conn.execute("SELECT COUNT(*) FILTER (WHERE cache_hit), COUNT(*) FILTER (WHERE status <> 'OK') FROM dss.jev_calls "
                            "WHERE run_id = ?", [run_id]).fetchone()
    return {"requests_real": real[0], "requests_cache_hit": hit, "requests_failed": bad, "input_tokens": int(real[1]),
            "output_tokens": int(real[2]), "usd_total": float(real[3]), "usd_per_moc": float(real[3]) / max(n_moc, 1),
            "tokens_per_moc": (int(real[1]) + int(real[2])) / max(n_moc, 1),
            "latency_p50_ms": real[4], "latency_p95_ms": real[5]}


def scalar(m, keys):
    """Giữ các khoá có giá trị vô hướng (bỏ list/dict) của `m`."""
    return {k: m[k] for k in keys if k in m and not isinstance(m[k], (list, dict))}


SPLIT_KEYS = ("brier", "log_loss_portfolio_cal", "log_loss_action_cal", "brier_cal", "ece_cal", "log_loss_portfolio", "log_loss_action", "log_loss_portfolio_uniform", "log_loss_clipped_share", "ece", "top1_portfolio", "top1_action", "regret", "value_added_vs_rules", "rate_PASS", "rate_INCONCLUSIVE",
              "rate_JEV_UNAVAILABLE", "rate_BLOCKED", "n_moc")


def split_metrics(recs, th=None, decision="actual", cal=None, v4=False):
    """{'all', 'in', 'oos'} → jev_metrics (v4: trade_metrics) trên toàn kỳ / tập hiệu chỉnh (≤ CAL_END) / ngoài mẫu."""
    parts = {"all": recs, "in": [r for r in recs if r["in_sample"]], "oos": [r for r in recs if not r["in_sample"]]}
    return {k: JE.trade_metrics(v) if v4 else JE.jev_metrics(v, th, decision, cal) for k, v in parts.items()}


def store_jev_metrics(conn, run_id, strategy, metrics, ops):
    """Thay `jev` trong dss.backtest_metrics của (run_id, strategy) bằng số thật: chỉ số tiêu đề lấy từ NGOÀI MẪU (θ đã nhìn nhãn
    trong mẫu), kèm tiền tố in_/oos_ + vận hành."""
    flat = {**scalar(metrics["oos"], (*JE_KEYS, "regret_rules", "regret_jev_raw", "value_added_raw", "q_risk_spearman",
                                      "rate_PASS", "rate_INCONCLUSIVE", "rate_JEV_UNAVAILABLE", "rate_BLOCKED", "n_moc")),
            **{f"{p}_{k}": metrics[p][k] for p in ("in", "oos") for k in SPLIT_KEYS if k in metrics[p]}, **ops,
            "reason": f"số thật từ {ops['requests_real']} request Jev (run {run_id}); chi tiết reports/calibration_report.md"}
    m = json.loads(conn.execute("SELECT metrics FROM dss.backtest_metrics WHERE run_id = ? AND strategy = ?",
                                [run_id, strategy]).fetchone()[0])
    m["jev"] = _san(flat)
    with engine.write(conn):
        conn.execute("UPDATE dss.backtest_metrics SET metrics = ? WHERE run_id = ? AND strategy = ?", [json.dumps(m), run_id, strategy])


JE_KEYS = ("brier", "log_loss_portfolio_cal", "log_loss_action_cal", "brier_cal", "ece_cal", "log_loss_portfolio", "log_loss_action", "log_loss_portfolio_uniform", "log_loss_clipped_share", "ece", "top1_portfolio", "top1_action", "regret", "value_added_vs_rules")


def write_thresholds(cal, meta, path=THRESH_FILE):
    """Ghi θ đã hiệu chỉnh + nguồn (run_id, khoảng dữ liệu) vào file mới; KHÔNG sửa config/settings.yaml."""
    doc = {"thresholds": cal["thresholds"], **({"prob_calibration": cal["prob_calibration"]} if cal.get("prob_calibration") else {}),
           "calibration": {**meta, "constraint_met": cal["constraint_met"], "n_moc": cal["n_moc"],
           "method": "theta_hi: regret quyết định nhỏ nhất (Judge chạy lại, INCONCLUSIVE ≤ 25%); theta_lo, theta_alert: Brier nhị phân hoá"}}
    path.write_text("# Sinh bởi scripts/run_jev_backtest.py — không sửa tay (A49–A51).\n" + yaml.safe_dump(doc, allow_unicode=True,
                                                                                                    sort_keys=False), encoding="utf-8")
    return path


def write_thresholds_v4(cal, meta, path=THRESH_FILE_V4):
    """Ghi kết quả `JE.calibrate_trade` (θ, bin, năng lực) + nguồn vào file v4 mới; KHÔNG sửa settings.yaml."""
    doc = {"thresholds": cal["thresholds"], "v4_bins": cal["v4_bins"], "v4_admitted": cal["v4_admitted"],
           "calibration": {**meta, "competence": cal["competence"], "constraint_met": cal["constraint_met"], "n_moc": cal["n_moc"],
                           "n_labeled": cal["n_labeled"], "grid": cal["grid"],
                           "method": "bin 3 cố định fit trên mốc <= CAL_END; theta: max TB[U(cổng) − U(luật)] với độ phủ >= 30% (A98)"}}
    path.write_text("# Sinh bởi scripts/run_jev_backtest.py --questions v4 --stage calibrate — không sửa tay (A98).\n"
                    + yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def load_thresholds_v4(path=THRESH_FILE_V4):
    """Ngưỡng v4 dạng dict cho Judge (`theta_hi`, `theta_lo`, `v4_bins`, `v4_admitted`) + khối `calibration`."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {**doc["thresholds"], "v4_bins": doc["v4_bins"], "v4_admitted": doc["v4_admitted"]}, doc["calibration"]


def load_thresholds(path=THRESH_FILE, competence_path=None):
    """Đọc file ngưỡng Jev đã hiệu chỉnh; có khoá `prob_calibration` thì gộp vào dict ngưỡng để Judge áp dụng (không có → không hiệu chỉnh).
    `competence_path` (opt-in để các script báo cáo cũ tái lập được số) trỏ tới file tồn tại thì gộp thêm khoá `competence`."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    comp = load_competence(competence_path) if competence_path else None
    return {**doc["thresholds"], **({"prob_calibration": doc["prob_calibration"]} if doc.get("prob_calibration") else {}),
            **({"competence": comp} if comp else {})}, doc["calibration"]


def fit_prob_calibration(recs):
    """Fit (ε, T) cho Q_PORTFOLIO và Q_ACTION CHỈ từ bản ghi SHADOW trong mẫu (in_sample, ≤ CAL_END, đã purge); thiếu dữ liệu → bỏ khoá."""
    recs = [r for r in recs if r["in_sample"]]
    out = {}
    for key, q, lab in (("portfolio", "Q_PORTFOLIO", "label_portfolio"), ("action", "Q_ACTION", "label_action")):
        items = []
        for r in recs:
            if r["answers"] is None or q not in r["answers"] or not r[lab] or not r["answers"][q].get("probabilities"):
                continue
            cl = JE._classes(r, key)
            if r[lab] in cl:
                items.append((JE._probs(r["answers"][q], cl), cl.index(r[lab])))
        fit = C.fit_multiclass(items)
        if fit:
            out[key] = fit
    return out


def jev_settings(thresholds=None, questions_version=None):
    """Cấu hình `settings` có áp ngưỡng Jev đã hiệu chỉnh (và phiên bản bộ câu hỏi nếu truyền)."""
    s = load_settings()
    if questions_version:
        s["jev"]["questions_version"] = questions_version
    if thresholds:
        s["jev"]["thresholds"] = {**s["jev"]["thresholds"], **thresholds}
    return s
