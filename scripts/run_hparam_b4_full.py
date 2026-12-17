"""Tinh chỉnh siêu tham số B4 với cấu hình đầy đủ — giao thức chọn cố định trước khi chạy.

    PYTHONPATH=. DSS_UNIVERSE=historical python scripts/run_hparam_b4_full.py [--workers 5] [--out runs/hparam_b4_full]

Khác: cửa sổ mở rộng từ 2015, epochs/patience của cấu hình chính (30/5), trung bình 5 seed, 10 mốc chọn + 10 mốc kiểm tra,
lưới `hparam.B4_FULL_GRID` (32 cấu hình, có weight_decay/dropout/hyper_hidden). Pha 1 chạy mọi cấu hình trên mốc chọn rồi ghi cấu hình
chọn c* vào `selection.json`; pha 2 chạy mốc kiểm tra. Mỗi fit ghi ngay một dòng vào `records.jsonl` (chạy lại thì bỏ qua fit đã có).
CSDL chỉ đọc, không gọi Jev, không đổi config/settings.yaml. Ghi reports/hparam_b4_full_report.md, reports/tables/hparam_b4_full_*.csv.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hparam_probe as RP

from app.config import load_settings
from app.db import engine, repository
from app.models import hparam as HP
from app.models.hypernet_lstm import HypernetLSTMViews
from app.models.views import view_options

ROOT = Path(__file__).resolve().parents[1]
N_SEL, N_TEST = 10, 10
_W = {}


def _low_priority():
    """Windows: mức ưu tiên BELOW_NORMAL để job dài không chiếm CPU của ứng dụng người dùng đang dùng."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def _init(data):
    _low_priority()
    _W.update(data)


def _task(job):
    cfg, k = job
    a = _W["anchors"].iloc[k]
    t0 = time.time()
    rec = HP.anchor_record(lambda c: HypernetLSTMViews(**c), cfg, _W["returns"], _W["market"], (a["date"], int(a["pos"])),
                           _W["H"], _W["universe"][k], _W["members"][k])
    return HP.config_id(cfg), a["split"], a["date"], rec, time.time() - t0


def _dump(f, cid, split, day, rec, secs):
    row = {"config_id": cid, "split": split, "date": str(pd.Timestamp(day).date()), "secs": secs,
           **{k: (np.asarray(v, float).tolist() if k in ("q", "y", "omega") else v) for k, v in rec.items()}}
    f.write(json.dumps(row, allow_nan=True) + "\n")
    f.flush()


def load_records(path):
    """-> list (model, config_id, split, date, rec, secs) như `run_hparam_probe.probe_tables` cần."""
    out, seen = [], set()
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (r["config_id"], r["split"], r["date"])
        if key in seen:
            continue
        seen.add(key)
        rec = {k: (np.asarray(r[k], float) if k in ("q", "y", "omega") else r[k])
               for k in ("q", "y", "omega", "kept_frac", "epochs_run", "best_epoch")}
        out.append(("B4", r["config_id"], r["split"], pd.Timestamp(r["date"]), rec, r["secs"]))
    return out


def run_phase(data, cfgs, split, path, workers, log):
    done = {(c, s, d.date()) for _, c, s, d, _, _ in load_records(path)}
    ks = [k for k in range(len(data["anchors"])) if data["anchors"].iloc[k]["split"] == split]
    jobs = [(c, k) for c in sorted(cfgs, key=lambda c: c["hidden"] * c["hyper_hidden"], reverse=True) for k in ks
            if (HP.config_id(c), split, data["anchors"].iloc[k]["date"].date()) not in done]
    log(f"pha {split}: {len(jobs)} fit cần chạy ({len(cfgs) * len(ks) - len(jobs)} đã có)")
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f, ProcessPoolExecutor(workers, initializer=_init, initargs=(data,)) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_task, j) for j in jobs]), 1):
            _dump(f, *fut.result())
            if i % 20 == 0 or i == len(jobs):
                el = time.time() - t0
                log(f"  {split}: {i}/{len(jobs)} fit, {el / 60:.1f} phút, còn ~{el / i * (len(jobs) - i) / 60:.0f} phút")
    return time.time() - t0


def relabel(records, data, conn, uni_kind):
    """Y lưu trong records.jsonl là Σ r_{t+1..t+H} thô (hparam.realized trước khi sửa), không phải nhãn của mô hình.
    Tính lại y theo nhãn của mô hình (`view_options()`: target, shift; như `hparam.anchor_record` sau khi sửa). Ngày mốc lấy từ bản ghi
    (CSDL có thêm dữ liệu sau job nên `make_anchors` hôm nay cho mốc kiểm tra khác); thứ tự mã như `run_hparam_probe.load_probe_data`
    (mã có giá tại t, lọc thành viên rổ tại t); dừng nếu y cũ không khớp từng phần tử (đảm bảo đúng mã)."""
    target, shift, _ = view_options()
    ret = data["returns"]
    px = repository.load_panel("2100-01-01", conn=conn)
    out = []
    for model, cid, split, day, rec, secs in records:
        pos = ret.index.get_loc(day)
        row = px.loc[day] if day in px.index else px.loc[:day].iloc[-1]
        uni = [c for c in ret.columns if np.isfinite(row.get(c, np.nan))]
        m = np.isin(uni, list(repository.load_members(day, conn=conn, universe=uni_kind)))
        if not np.allclose(HP.realized(ret, pos, data["H"], uni)[m], rec["y"], rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"y cũ không khớp tại {day.date()} ({cid}): sai rổ? (cần DSS_UNIVERSE=historical)")
        y = HP.realized(ret, pos, data["H"], uni, shift)
        if target == "excess":
            y = y - np.nanmean(y[m])
        out.append((model, cid, split, day, {**rec, "y": y[m]}, secs))
    return out


def fmt(v, d=3):
    return RP.fmt(v, d)


def report(records, selection, timing, out_md, tables, note=None):
    scores, ic = RP.probe_tables(records)
    scores = scores.drop(columns=["model"])
    ic = ic.drop(columns=["model"])
    tables.mkdir(parents=True, exist_ok=True)
    scores.to_csv(tables / "hparam_b4_full_scores.csv", index=False)
    ic.to_csv(tables / "hparam_b4_full_ic.csv", index=False)
    default = HP.config_id(HP.B4_FULL_DEFAULT)
    chosen = selection["chosen"]
    piv = scores.pivot(index="config_id", columns="split", values="ic_spearman")
    pt = scores.pivot(index="config_id", columns="split", values="ic_t")
    be0 = ic.assign(be0=ic.best_epoch.eq(0)).groupby(["config_id", "split"]).be0.mean().unstack()
    both = piv.dropna()
    rho = float(both["sel"].rank().corr(both["test"].rank())) if len(both) > 2 else None
    ic2 = ic.assign(model="B4")
    d_mean, d_t, d_n = RP.paired_ic(ic2, "B4", chosen, default) if chosen != default else (0.0, None, 0)
    passed = chosen != default and d_mean is not None and d_t is not None and d_mean > 0 and d_t >= 2
    test_rows = scores[scores.split == "test"].set_index("config_id")
    lines = [
        "# Tinh chỉnh siêu tham số B4 với cấu hình đầy đủ (p20, A105)", "",
        ("Sinh bởi `scripts/run_hparam_b4_full.py`, rổ `historical`, CSDL chỉ đọc. Giao thức đăng ký trước: PROGRESS.md `### Task: p20-hparam-b4`. "
         + (f"Thời gian: pha chọn {timing['sel'] / 60:.0f} phút, pha kiểm tra {timing['test'] / 60:.0f} phút (lần chạy cuối; fit đã có từ lần trước không tính lại)."
            if timing else "Thời gian chạy: xem `runs/hparam_b4_full/log.txt` (báo cáo này dựng lại từ bản ghi đã có).")), "",
        *([note, ""] if note else []),
        "## Giao thức", "",
        "- B4 với cấu hình chính hiện hành: cửa sổ mở rộng từ 2015, epochs 30, patience 5, trung bình 5 seed (A97), target theo `view_options()`.",
        (f"- Lưới {len(HP.grid(HP.B4_FULL_GRID))} cấu hình: " + " × ".join(f"{k} {v}" for k, v in HP.B4_FULL_GRID.items())
         + " (weight_decay, dropout = giá trị đặt trước của A76)."),
        "- Mốc chọn: " + ", ".join(str(d.date()) for d in selection["sel_dates"]) + ".",
        "- Mốc kiểm tra: " + ", ".join(str(d.date()) for d in selection["test_dates"]) + ".",
        ("- Chấm μ thô (bộ lọc S_i tắt); IC Spearman theo mốc, t = TB/(sd/√n). Chọn c* = IC TB lớn nhất trên mốc chọn (ghi vào `selection.json` "
        f"lúc {selection['time']}, trước pha kiểm tra)."),
        "- Quy tắc đăng ký trước: c* tốt hơn mặc định chỉ khi hiệu IC ghép cặp trên mốc kiểm tra có TB > 0 và t ≥ 2.", "",
        "## Kết quả", "",
        f"- Cấu hình chọn c*: `{chosen}`; mặc định: `{default}`" + (" (c* trùng mặc định)." if chosen == default else "."),
        (f"- IC trong mẫu: c* {fmt(piv.loc[chosen, 'sel'])} (t {fmt(pt.loc[chosen, 'sel'], 2)}), mặc định {fmt(piv.loc[default, 'sel'])} "
        f"(t {fmt(pt.loc[default, 'sel'], 2)})."),
        (f"- IC ngoài mẫu: c* {fmt(piv.loc[chosen].get('test'))} (t {fmt(pt.loc[chosen].get('test'), 2)}), mặc định "
        f"{fmt(piv.loc[default].get('test'))} (t {fmt(pt.loc[default].get('test'), 2)})."),
        f"- Hiệu IC ghép cặp ngoài mẫu (c* − mặc định): TB {fmt(d_mean)}, t {fmt(d_t, 2)}, {d_n} mốc ⇒ "
        + ("**ĐẠT quy tắc: dừng, hỏi người dùng trước khi chạy lại backtest.**" if passed else "**không đạt quy tắc ⇒ giữ cấu hình mặc định.**"),
        f"- Tương quan hạng Spearman giữa IC trong mẫu và ngoài mẫu trên {len(both)} cấu hình: {fmt(rho)}.",
        f"- Tỷ lệ fit có epoch tốt nhất = 0 (mọi cấu hình, mọi mốc): {fmt(float(ic.best_epoch.eq(0).mean()), 2)}.", "",
        "## Theo điều chuẩn (trung bình trên các cấu hình)", "",
        "| weight_decay | dropout | IC trong TB | IC ngoài TB | tỷ lệ epoch tốt nhất = 0 |", "|---|---|---|---|---|"]
    meta = pd.DataFrame([dict(c, config_id=HP.config_id(c)) for c in HP.grid(HP.B4_FULL_GRID)]).set_index("config_id")
    j = meta.join(piv).join(be0.mean(axis=1).rename("be0"))
    for (wd, dr), g in j.groupby(["weight_decay", "dropout"]):
        lines.append(f"| {wd} | {dr} | {fmt(g['sel'].mean())} | {fmt(g['test'].mean()) if 'test' in g else 'n/a'} | {fmt(g['be0'].mean(), 2)} |")
    lines += ["", "## 15 cấu hình có IC trong mẫu cao nhất (và mặc định)", "",
              "| cấu hình | IC trong | t | IC ngoài | t | hit ngoài | log loss ngoài | epoch tốt nhất = 0 |", "|---|---|---|---|---|---|---|---|"]
    order = piv["sel"].sort_values(ascending=False).index.tolist()
    show = order[:15] + ([default] if default not in order[:15] else [])
    for c in show:
        tag = " **(chọn)**" if c == chosen else (" *(mặc định)*" if c == default else "")
        tr = test_rows.loc[c] if c in test_rows.index else None
        lines.append(f"| `{c}`{tag} | {fmt(piv.loc[c, 'sel'])} | {fmt(pt.loc[c, 'sel'], 2)} | {fmt(piv.loc[c].get('test'))} | "
                     f"{fmt(pt.loc[c].get('test'), 2)} | {fmt(None if tr is None else tr['hit_rate'])} | "
                     f"{fmt(None if tr is None else tr['log_loss_dir'])} | {fmt(be0.loc[c].mean(), 2)} |")
    lines += ["", f"Bảng đủ {len(piv)} cấu hình: `reports/tables/hparam_b4_full_scores.csv`; IC từng mốc: `reports/tables/hparam_b4_full_ic.csv`."]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"chosen": chosen, "default": default, "d_mean": d_mean, "d_t": d_t, "d_n": d_n, "passed": passed, "rho": rho}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "runs" / "hparam_b4_full"))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--relabel", action="store_true", help="chấm lại y theo nhãn của mô hình (fix-view-label), dùng với --report-only")
    a = ap.parse_args()
    _low_priority()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "records.jsonl"

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line.encode("ascii", "replace").decode(), flush=True)
        with open(out / "log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    settings = load_settings()
    conn = engine.get_conn(None, read_only=True)
    data = RP.load_probe_data(conn, settings, N_SEL, N_TEST)
    if not a.relabel:
        conn.close()
    cfgs = HP.grid(HP.B4_FULL_GRID)
    anchors = data["anchors"]
    timing = {}
    if not a.report_only:
        timing["sel"] = run_phase(data, cfgs, "sel", path, a.workers, log)
    sel_path = out / "selection.json"
    if not sel_path.exists():
        sel_recs = [r for r in load_records(path) if r[2] == "sel"]
        need = len(cfgs) * int((anchors.split == "sel").sum())
        if len(sel_recs) < need:
            log(f"pha chọn chưa đủ ({len(sel_recs)}/{need} fit): không chốt cấu hình chọn")
            return
        order = {HP.config_id(c): i for i, c in enumerate(cfgs)}
        scores, _ = RP.probe_tables(sorted(sel_recs, key=lambda r: order[r[1]]))
        chosen = HP.select(scores)
        sel_path.write_text(json.dumps({"chosen": chosen, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False), encoding="utf-8")
        log(f"cấu hình chọn (trước pha kiểm tra): {chosen}")
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    if not a.report_only:
        timing["test"] = run_phase(data, cfgs, "test", path, a.workers, log)
    selection.update(sel_dates=list(anchors[anchors.split == "sel"]["date"]), test_dates=list(anchors[anchors.split == "test"]["date"]))
    records, note = load_records(path), None
    if a.relabel:
        records = relabel(records, data, conn, settings["backtest"]["universe"])
        conn.close()
        selection.update({f"{s}_dates": sorted({r[3] for r in records if r[2] == s}) for s in ("sel", "test")})
        note = ("**Chấm lại (fix-view-label, 2026-12-17):** bản trước của báo cáo chấm bằng lợi suất thô t+1..t+H (`hparam.realized` cũ) trong khi "
                "mô hình dự báo lợi suất vượt trội lát cắt dịch 1 phiên (A97). Mọi số dưới đây chấm lại theo nhãn của mô hình từ cùng "
                "`records.jsonl` (không huấn luyện lại; y cũ đã kiểm khớp từng phần tử). c* giữ nguyên lựa chọn đăng ký trước trong "
                "`selection.json` (chọn bằng nhãn cũ); với nhãn đúng, cấu hình có IC TB lớn nhất trên mốc chọn vẫn là c*.")
    res = report(records, selection, timing, ROOT / "reports" / "hparam_b4_full_report.md", ROOT / "reports" / "tables", note)
    log(f"xong: {res}")


if __name__ == "__main__":
    main()
