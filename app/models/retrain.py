"""Huấn luyện lại có kiểm soát cho mô hình view B3/B4.

Champion/challenger lưu ở `model.retrain_registry` (tạo bằng CREATE TABLE IF NOT EXISTS: `tests/test_db.py` cố định
danh sách migration); trọng số pickle ở `settings.retrain.models_dir` (chỉ đọc lại file do chính hệ thống ghi).
Mọi bước fit/chấm chỉ dùng dữ liệu ≤ as_of qua `repository.load_returns/load_index`.
"""
import hashlib
import json
import pickle
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import ROOT, load_settings
from app.db import engine, repository

TABLE = "model.retrain_registry"
DDL = f"""CREATE TABLE IF NOT EXISTS {TABLE} (
    model_id VARCHAR PRIMARY KEY, model_name VARCHAR NOT NULL, data_cutoff DATE NOT NULL, trained_at TIMESTAMP NOT NULL,
    seed INTEGER, config_hash VARCHAR, hit_rate DOUBLE, ic DOUBLE, mean_skill DOUBLE, kept_rate DOUBLE, train_vol DOUBLE,
    status VARCHAR NOT NULL CHECK (status IN ('champion', 'challenger', 'retired')),
    reason VARCHAR, artifact_path VARCHAR, promoted_at TIMESTAMP, artifact_sha256 VARCHAR, eval_as_of DATE)"""
EXTRA = ["artifact_sha256 VARCHAR", "eval_as_of DATE"]
COLS = ["model_id", "model_name", "data_cutoff", "trained_at", "seed", "config_hash", "hit_rate", "ic", "mean_skill",
        "kept_rate", "train_vol", "status", "reason", "artifact_path", "promoted_at", "artifact_sha256", "eval_as_of"]


def ensure_schema(conn):
    """Tạo bảng đăng ký mô hình nếu chưa có."""
    with engine.write(conn):
        conn.execute(DDL)
        for c in EXTRA:
            conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS {c}")


def default_factory(model_name):
    """Lớp mô hình thật (nhập muộn để không kéo torch khi dùng B3)."""
    if model_name == "B3":
        from app.models.views import LSTMViews
        return LSTMViews
    if model_name == "B4":
        from app.models.hypernet_lstm import HypernetLSTMViews
        return HypernetLSTMViews
    raise ValueError(f"model_name phải là B3 hoặc B4, nhận {model_name!r}")


def _champion(conn, model_name):
    r = conn.execute(f"SELECT {', '.join(COLS)} FROM {TABLE} WHERE model_name = ? AND status = 'champion'",
                     [model_name]).fetchone()
    return dict(zip(COLS, r)) if r else None


def list_registry(conn, model_name=None):
    """DataFrame registry (mới nhất trước) cho giao diện."""
    ensure_schema(conn)
    where, par = ("WHERE model_name = ?", [model_name]) if model_name else ("", [])
    return conn.execute(f"SELECT {', '.join(COLS)} FROM {TABLE} {where} ORDER BY trained_at DESC", par).df()


def _data(conn, as_of):
    ret = repository.load_returns(as_of, conn=conn)
    if ret.empty:
        raise ValueError("không có dữ liệu lợi suất ≤ as_of")
    ret.index = pd.DatetimeIndex(ret.index)
    mkt = repository.load_model_market(as_of, conn=conn)
    if not mkt.empty:
        mkt.index = pd.DatetimeIndex(mkt.index)
    return ret, mkt


def _pos(dates, d):
    return int(dates.searchsorted(pd.Timestamp(d), side="right")) - 1


def _evaluate(model, ret, mkt, H, p, positions):
    """Dự báo tại các vị trí `positions` (chỉ dùng dữ liệu ≤ mốc), so với lợi suất thực hiện H phiên sau (≤ p).

    IC (Spearman) và hit rate tính GỘP các cặp (mốc, mã) có view được giữ: mã bị lọc S_i có q = 0 (dấu 0 không bao giờ "trúng"),
    còn B4 thường chỉ giữ 2–3 view mỗi mốc nên tính riêng từng mốc thì hầu hết mốc bị bỏ. n = số mốc có ít nhất một view được giữ;
    < 3 cặp gộp → IC, hit = NaN. kept_rate, mean_skill tính theo từng mốc trên mọi mã."""
    qs, ys, n, skills, kept = [], [], 0, [], []
    for s in positions:
        d = ret.index[s]
        v = model.predict(ret.iloc[:s + 1], d, mkt.loc[:d])
        y = ret.iloc[s + 1:s + H + 1].sum().reindex(v.tickers).to_numpy()
        q = np.asarray(v.q, float)
        fin = np.isfinite(q) & np.isfinite(y)
        if fin.sum() < 3:
            continue
        skills.append(np.mean(np.asarray(v.skill, float)[fin]))
        kept.append(np.mean(np.asarray(v.kept, bool)))
        ok = fin & np.asarray(v.kept, bool)
        if ok.any():
            n += 1
            qs.append(q[ok])
            ys.append(y[ok])
    f = lambda a: float(np.nanmean(a)) if len(a) and not np.all(np.isnan(a)) else float("nan")
    q_all = np.concatenate(qs) if qs else np.zeros(0)
    y_all = np.concatenate(ys) if ys else np.zeros(0)
    ic = hit = float("nan")
    if len(q_all) >= 3:
        ic = float(pd.Series(q_all).corr(pd.Series(y_all), method="spearman")) if np.ptp(q_all) > 0 and np.ptp(y_all) > 0 else 0.0
        hit = float(np.mean(np.sign(q_all) == np.sign(y_all)))
    return {"ic": ic, "hit_rate": hit, "mean_skill": f(skills), "kept_rate": f(kept), "n": n}


def _positions(p, H, K, step):
    return [p - H - j * step for j in range(K)]


def _models_dir(cfg):
    d = Path(cfg["retrain"]["models_dir"])
    return d if d.is_absolute() else ROOT / d


def _load(champ, cfg):
    """Chỉ unpickle file nằm trong models_dir và khớp SHA-256 đã lưu. Thiếu file -> FileNotFoundError."""
    path, root = Path(champ["artifact_path"]).resolve(), _models_dir(cfg).resolve()
    if not path.is_relative_to(root):
        path = (root / Path(champ["artifact_path"].replace("\\", "/")).name).resolve()
        if path.parent != root:
            raise ValueError(f"artifact_path ngoài models_dir: {champ['artifact_path']}")
    data = path.read_bytes()
    if not champ["artifact_sha256"] or hashlib.sha256(data).hexdigest() != champ["artifact_sha256"]:
        raise ValueError(f"artifact {path.name} không khớp băm SHA-256 trong registry")
    return pickle.loads(data)


def _check_cutoff(ch, as_of):
    if pd.Timestamp(ch["data_cutoff"]) > pd.Timestamp(as_of):
        raise ValueError(f"champion có data_cutoff {ch['data_cutoff']} > as_of {pd.Timestamp(as_of).date()}")


def _last_eval(conn, model_name, ch):
    """Ngày as_of gần nhất đã đánh giá (champion hoặc challenger bị từ chối) kể từ lần thăng cấp champion hiện tại."""
    return conn.execute(f"SELECT MAX(eval_as_of) FROM {TABLE} WHERE model_name = ? AND trained_at >= ?",
                        [model_name, ch["promoted_at"] or ch["trained_at"]]).fetchone()[0]


def should_retrain(conn, model_name, as_of, settings=None):
    """-> (bool, lý do): theo lịch, theo trôi dạt IC/hit rate của champion, hoặc biến động 20 phiên ra khỏi dải huấn luyện."""
    cfg = settings or load_settings()
    ensure_schema(conn)
    ch = _champion(conn, model_name)
    if ch is None:
        return True, "chưa có champion"
    H, r = cfg["portfolio"]["rebalance_every_h"], cfg["retrain"]
    _check_cutoff(ch, as_of)
    ret, mkt = _data(conn, as_of)
    p = _pos(ret.index, as_of)
    cc = _pos(ret.index, ch["data_cutoff"])
    le = _last_eval(conn, model_name, ch)
    if le is not None and pd.Timestamp(le) >= ret.index[p]:
        return False, f"đã đánh giá tại {pd.Timestamp(le).date()}, chưa có dữ liệu mới"
    c = max(cc, _pos(ret.index, le)) if le is not None else cc
    if p - c >= H:
        return True, f"theo lịch: {p - c} phiên mới ≥ H={H} kể từ data_cutoff {ch['data_cutoff']}"
    pos = [s for s in _positions(p, H, r["holdout_points"], r["holdout_step"]) if s >= 0]
    if len(pos) >= r["drift_min_points"]:
        try:
            champ = _load(ch, cfg)
        except FileNotFoundError:
            return True, "artifact champion bị mất"
        m = _evaluate(champ, ret, mkt, H, p, pos)
        if m["n"] >= r["drift_min_points"]:
            if m["ic"] < r["drift_min_ic"]:
                return True, f"trôi dạt: IC cuốn chiếu {m['ic']:.3f} < {r['drift_min_ic']}"
            if m["hit_rate"] < r["drift_min_hit"]:
                return True, f"trôi dạt: hit rate cuốn chiếu {m['hit_rate']:.3f} < {r['drift_min_hit']}"
    mean = ret.iloc[:p + 1].mean(axis=1)
    vol = float(mean.tail(20).std())
    if ch["train_vol"] and not (ch["train_vol"] / r["vol_band"] <= vol <= ch["train_vol"] * r["vol_band"]):
        return True, f"trôi dạt biến động: {vol:.4f} ngoài dải quanh {ch['train_vol']:.4f} (×{r['vol_band']})"
    return False, "không cần"


def _save(conn, cfg, model_name, model, cutoff, metrics, vol, status, reason, promote, eval_as_of):
    now = datetime.now()
    mid = f"{model_name}_{pd.Timestamp(cutoff):%Y%m%d}_{now:%H%M%S}_{uuid.uuid4().hex[:4]}"
    d = _models_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{mid}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    key = "b3" if model_name == "B3" else "b4"
    chash = hashlib.sha1(json.dumps([cfg["models"][key], cfg["portfolio"]["lookback_l"],
                                     cfg["portfolio"]["rebalance_every_h"]], sort_keys=True).encode()).hexdigest()[:12]
    row = [mid, model_name, pd.Timestamp(cutoff).date(), now, cfg["models"]["seed"], chash, metrics["hit_rate"],
           metrics["ic"], metrics["mean_skill"], metrics["kept_rate"], vol, status, reason, str(path),
           now if promote else None, sha, pd.Timestamp(eval_as_of).date()]
    with engine.write(conn):
        if promote:
            conn.execute(f"UPDATE {TABLE} SET status = 'retired' WHERE model_name = ? AND status = 'champion'", [model_name])
        conn.execute(f"INSERT INTO {TABLE} ({', '.join(COLS)}) VALUES ({', '.join('?' * len(COLS))})", row)
    return mid


def _decide(m_new, ch, old, common, ret, mkt, H, p, r):
    """(promote, why): challenger có thay champion không."""
    fin = lambda m: bool(np.isfinite(m["ic"]) and np.isfinite(m["hit_rate"]))
    if not fin(m_new):
        promote, why = False, "challenger không chấm được (chỉ số không hữu hạn)"
    elif ch is None:
        promote, why = True, "chưa có champion"
    elif old is None:
        promote, why = True, "artifact champion bị mất"
    elif not common:
        promote, why = True, "champion không có mốc ngoài mẫu để so sánh"
    else:
        m_old = _evaluate(old, ret, mkt, H, p, common)
        if not fin(m_old):
            promote, why = True, "champion không chấm được (chỉ số không hữu hạn)"
        else:
            promote = bool(m_new["ic"] >= m_old["ic"] + r["promote_ic_margin"] and m_new["hit_rate"] >= m_old["hit_rate"])
            why = f"IC {m_new['ic']:.3f} vs {m_old['ic']:.3f}; hit {m_new['hit_rate']:.3f} vs {m_old['hit_rate']:.3f}"
    return promote, why


def retrain(conn, model_name, as_of, reason="thủ công", settings=None, factory=None):
    """Fit challenger chỉ với dữ liệu ≤ as_of, chấm với champion ngoài mẫu; thăng cấp nếu tốt hơn. -> dict kết quả."""
    cfg = settings or load_settings()
    ensure_schema(conn)
    factory = factory or default_factory(model_name)
    H, r = cfg["portfolio"]["rebalance_every_h"], cfg["retrain"]
    ret, mkt = _data(conn, as_of)
    p = _pos(ret.index, as_of)
    c = p - H - r["holdout_points"] * r["holdout_step"]
    if c < 0:
        raise ValueError("không đủ dữ liệu cho holdout")
    pos = [s for s in _positions(p, H, r["holdout_points"], r["holdout_step"])]
    cd = ret.index[c]
    ch = _champion(conn, model_name)
    if ch is not None:
        _check_cutoff(ch, as_of)
    ev = factory().fit(ret.iloc[:c + 1], cd, mkt.loc[:cd])
    old, common = None, pos
    if ch is not None:
        try:
            old = _load(ch, cfg)
        except FileNotFoundError:
            old = None
        common = [s for s in pos if s >= _pos(ret.index, ch["data_cutoff"])]
    m_new = _evaluate(ev, ret, mkt, H, p, common or pos)
    promote, why = _decide(m_new, ch, old, common, ret, mkt, H, p, r)
    vol = float(ret.iloc[:p + 1].mean(axis=1).std())
    if promote:
        ad = ret.index[p]
        model = factory().fit(ret.iloc[:p + 1], ad, mkt.loc[:ad])
        mid = _save(conn, cfg, model_name, model, ad, m_new, vol, "champion", f"{reason} | {why}", True, ad)
    else:
        mid = _save(conn, cfg, model_name, ev, cd, m_new, float(ret.iloc[:c + 1].mean(axis=1).std()), "challenger",
                    f"{reason} | không thăng cấp: {why}", False, ret.index[p])
    return {"model_id": mid, "promoted": promote, "reason": why, "metrics": m_new}


def rollback(conn, model_name):
    """Champion hiện tại -> retired; champion trước đó (retired, đã từng thăng cấp, gần nhất) -> champion. -> model_id."""
    ensure_schema(conn)
    ch = _champion(conn, model_name)
    if ch is None:
        raise ValueError("chưa có champion")
    r = conn.execute(f"SELECT model_id FROM {TABLE} WHERE model_name = ? AND status = 'retired' AND promoted_at < ? "
                     "ORDER BY promoted_at DESC LIMIT 1", [model_name, ch["promoted_at"]]).fetchone()
    if r is None:
        raise ValueError("không có phiên bản trước để quay lại")
    with engine.write(conn):
        conn.execute(f"UPDATE {TABLE} SET status = 'retired', promoted_at = NULL WHERE model_id = ?", [ch["model_id"]])
        conn.execute(f"UPDATE {TABLE} SET status = 'champion', promoted_at = ? WHERE model_id = ?",
                     [datetime.now(), r[0]])
    return r[0]
