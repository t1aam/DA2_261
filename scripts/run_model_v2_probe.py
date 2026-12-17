"""Probe mức dự báo cho các biến thể view mới: chọn lồng nhau trên mốc ≤ 2021, chấm trên mốc ≥ 2022.

    env PYTHONPATH=. DSS_UNIVERSE=historical DUCKDB_PATH=<bản sao> python scripts/run_model_v2_probe.py [--workers 10]

Biến thể (`app/models/probe_v2.py`): B3 mặc định (tham chiếu), (a) nhãn hạng chéo, (b) 5 đặc trưng, (c) weight decay + dropout +
trung bình 5 seed, ridge và tín hiệu trơn (mom20, rev20, rev5). Mọi biến thể chấm trên cùng tập mốc thưa; biến thể rẻ chấm thêm trên
mốc dày (cách H phiên, nhãn không chồng lấn). Chọn = IC Spearman TB theo ngày lớn nhất trên mốc thưa trong mẫu.
KHÔNG chạy backtest. Không đổi config/settings.yaml. Ghi reports/model_v2_report.md, reports/tables/model_v2_*.csv,
reports/figures/model_v2_ic.png, runs/model_v2_<run_id>.pkl (record thô để sinh lại báo cáo: --reuse).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import load_settings
from app.models import probe_v2 as PV

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
SEL_START, SEL_END, TEST_START = "2017-08-01", "2021-12-31", "2022-01-01"
REF = "B3_default"
OKABE = {"sel": "#0072B2", "test": "#E69F00"}


def run(data, variants, workers, dense, log=print):
    """Chạy mọi (biến thể, mốc) song song -> list record."""
    an = data["anchors"]
    jobs = [(v, k) for v in variants for k in range(len(an)) if an.loc[k, "set"] == "sparse"]
    if dense:
        jobs += [(v, k) for v in variants if v in PV.CHEAP for k in range(len(an)) if an.loc[k, "set"] == "dense"]
    jobs.sort(key=lambda j: -PV.COST.get(j[0], 1) * (1 + j[1] / len(an)))
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=PV.init_worker, initargs=(data,)) as ex:
        futs = [ex.submit(PV.run_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % 20 == 0 or i == len(jobs):
                log(f"{i}/{len(jobs)} fit, {time.time() - t0:.0f}s", flush=True)
    return out, time.time() - t0


def tables(recs):
    """(bảng điểm biến thể × tập mốc × split, bảng theo mốc)."""
    df = pd.DataFrame(recs)
    rows = [{"variant": v, "set": s, "split": sp, **PV.split_metrics(list(g.to_dict("records")))}
            for (v, s, sp), g in df.groupby(["variant", "set", "split"], sort=False)]
    sc = pd.DataFrame(rows)
    sc["order"] = sc.variant.map({v: k for k, v in enumerate(PV.VARIANTS)})
    sc = sc.sort_values(["set", "order", "split"]).drop(columns="order").reset_index(drop=True)
    an = pd.DataFrame([{"variant": r["variant"], "set": r["set"], "split": r["split"], "date": r["date"].date(),
                        **PV.date_stats(r), "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                        "secs": round(r["secs"], 1)} for r in recs])
    return sc, an.sort_values(["set", "variant", "date"]).reset_index(drop=True)


def select(sc, candidates, set_="sparse"):
    """Biến thể có IC TB theo ngày lớn nhất trên split 'sel' (hoà -> xuất hiện trước trong VARIANTS)."""
    s = sc[(sc.set == set_) & (sc.split == "sel") & sc.variant.isin(candidates)].copy()
    if s.empty:
        return None
    s["order"] = s.variant.map({v: k for k, v in enumerate(PV.VARIANTS)})
    s = s.sort_values("order").reset_index(drop=True)
    return s.loc[int(s.ic_mean.astype(float).fillna(-np.inf).idxmax()), "variant"]


def paired(recs, a, b, set_="sparse", split="test"):
    """Hiệu IC theo ngày a − b."""
    pick = lambda v: [r for r in recs if r["variant"] == v and r["set"] == set_ and r["split"] == split]
    return PV.paired_ic(pick(a), pick(b))


def fmt(v, d=3):
    """Số -> chuỗi (n/a nếu thiếu)."""
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def figure(sc, sel, path):
    """IC TB theo ngày (± 1 sai số chuẩn) trong mẫu vs ngoài mẫu từng biến thể, mốc thưa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = sc[sc.set == "sparse"]
    names = [v for v in PV.VARIANTS if v in set(s.variant)]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = np.arange(len(names))[::-1]
    for off, sp, mk, lab in ((0.17, "sel", "o", f"trong mẫu (mốc ≤ {SEL_END[:4]})"), (-0.17, "test", "s", f"ngoài mẫu (mốc ≥ {TEST_START[:4]})")):
        g = s[s.split == sp].set_index("variant").reindex(names)
        se = g.ic_sd / np.sqrt(g.n_dates)
        ax.errorbar(g.ic_mean, y + off, xerr=se, fmt=mk, color=OKABE[sp], ms=7, lw=1.6, capsize=0, label=lab)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{v} ★" if v == sel else v for v in names], fontsize=9)
    ax.set_xlabel("IC Spearman trung bình theo mốc (± 1 sai số chuẩn)")
    ax.set_title("Biến thể view: IC trong mẫu vs ngoài mẫu (★ = chọn theo IC trong mẫu)", fontsize=10)
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def report(meta, sc, recs, sel, sel_nn, sel_cheap):
    """Markdown (số sinh từ record; phần kết luận viết tay thêm sau)."""
    a = meta["anchors"]
    sp = a[a.set == "sparse"]
    dn = a[a.set == "dense"]
    L = ["# Probe mô hình dự báo v2 (p10 mục 4, A76)", "",
         (f"Sinh bởi `scripts/run_model_v2_probe.py`, run_id `{meta['run_id']}`, seed mô hình {meta['seed']} (ensemble: seed..seed+4), "
          f"rổ `{meta['universe']}`, DB bản sao (`DUCKDB_PATH`). Không backtest, không đổi `config/settings.yaml`. "
          f"Thời gian {meta['secs'] / 60:.1f} phút ({meta['workers']} tiến trình, BLAS/torch 1 luồng)."), "",
         "## Giao thức", "",
         f"- Mốc thưa (mọi biến thể): {(sp.split == 'sel').sum()} trong mẫu ({SEL_START[:4]}–{SEL_END[:4]}, nhãn kết thúc ≤ {SEL_END}): "
         + ", ".join(str(d.date()) for d in sp[sp.split == "sel"].date) + f"; {(sp.split == 'test').sum()} ngoài mẫu (≥ {TEST_START}): "
         + ", ".join(str(d.date()) for d in sp[sp.split == "test"].date) + ".",
         (f"- Mốc dày (chỉ biến thể rẻ: ridge, tín hiệu): {(dn.split == 'sel').sum()} trong mẫu + {(dn.split == 'test').sum()} ngoài mẫu, cách ≥ H = "
          f"{meta['H']} phiên (nhãn không chồng lấn)." if len(dn) else "- Không chạy mốc dày."),
         ("- Tại mỗi mốc t: fit trên lợi suất ≤ t (cửa sổ mở rộng từ 2015, như cấu hình chính; embargo H và 3 khúc có purge của "
          "`views.py`), predict tại t; nhãn chấm = tổng lợi suất log H phiên t+1..t+H. Mốc lấy bằng `hparam.make_anchors`."),
         "- Chấm μ thô của mọi mã hợp lệ thuộc rổ VN30 tại t (bộ lọc S_i tắt, như `hparam.raw_forecast`).",
         ("- Chỉ số: IC Spearman TB theo mốc (t = TB/(sd/√n), và t Newey–West 1 trễ; mốc cách ≥ H nên nhãn không chồng lấn), IC gộp "
          "(mọi cặp mốc × mã), hit tuyệt đối sign(q) = sign(y), hit tương đối (so với TB chéo), log loss hướng p = Φ(q/√ω) so với ln 2 = 0,693, "
          "chênh lệch tercile = TB y của 1/3 mã có q cao nhất − 1/3 thấp nhất (lợi suất log H phiên)."),
         (f"- Rút gọn vì ngân sách CPU (A76): LSTM v2 epochs ≤ {PV.V2_NN['epochs']}, patience {PV.V2_NN['patience']}; B3 mặc định giữ "
          "nguyên cấu hình (30 epochs, patience 5). (c) đặt trước, không tinh chỉnh: weight decay 0,05 (AdamW), dropout 0,2, 5 seed."), ""]
    for set_, title in (("sparse", "Mốc thưa — mọi biến thể"), ("dense", "Mốc dày — biến thể rẻ")):
        s = sc[sc.set == set_]
        if s.empty:
            continue
        L += [f"## {title}", "",
              "| biến thể | IC trong | t | IC ngoài | t | t NW | IC gộp ngoài | hit ngoài | hit tương đối ngoài | log loss ngoài | tercile ngoài | t | epoch chạy TB |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        w = s.set_index(["variant", "split"])
        for v in [x for x in PV.VARIANTS if x in set(s.variant)]:
            i, o = w.loc[(v, "sel")], w.loc[(v, "test")]
            tag = " **(chọn)**" if set_ == "sparse" and v == sel else (" *(tham chiếu)*" if v == REF else "")
            L.append(f"| `{v}`{tag} | {fmt(i.ic_mean)} | {fmt(i.ic_t, 2)} | {fmt(o.ic_mean)} | {fmt(o.ic_t, 2)} | {fmt(o.ic_t_nw1, 2)} | "
                     f"{fmt(o.ic_pooled)} | {fmt(o.hit_abs)} | {fmt(o.hit_rel)} | {fmt(o.log_loss_dir)} | {fmt(o.spread_mean, 4)} | "
                     f"{fmt(o.spread_t, 2)} | {fmt(o.epochs_run, 1)} |")
        L += ["", "Trong mẫu (cùng các cột):", "",
              "| biến thể | IC gộp trong | hit trong | hit tương đối trong | log loss trong | tercile trong | t |", "|---|---|---|---|---|---|---|"]
        for v in [x for x in PV.VARIANTS if x in set(s.variant)]:
            i = w.loc[(v, "sel")]
            L.append(f"| `{v}` | {fmt(i.ic_pooled)} | {fmt(i.hit_abs)} | {fmt(i.hit_rel)} | {fmt(i.log_loss_dir)} | {fmt(i.spread_mean, 4)} | "
                     f"{fmt(i.spread_t, 2)} |")
        L.append("")
    L += ["## Chọn lồng nhau và so với B3 mặc định (mốc thưa, ngoài mẫu)", "",
          "| bài chọn | biến thể chọn | IC ngoài (chọn) | IC ngoài (B3 mặc định) | hiệu TB theo mốc | t | số mốc |", "|---|---|---|---|---|---|---|"]
    s = sc[(sc.set == "sparse") & (sc.split == "test")].set_index("variant")
    for lab, v in (("mọi biến thể", sel), ("chỉ LSTM v2", sel_nn), ("chỉ biến thể rẻ", sel_cheap)):
        if v is None or REF not in s.index:
            continue
        d, t, n = paired(recs, v, REF)
        L.append(f"| {lab} | `{v}` | {fmt(s.loc[v, 'ic_mean'])} | {fmt(s.loc[REF, 'ic_mean'])} | {fmt(d)} | {fmt(t, 2)} | {n} |")
    L += ["", "Hình: `reports/figures/model_v2_ic.png`. Bảng: `reports/tables/model_v2_scores.csv`, `model_v2_anchor_ic.csv`, `model_v2_tests.csv`.", ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    """Điểm vào."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-sel", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--variants", nargs="+", default=list(PV.VARIANTS), choices=list(PV.VARIANTS))
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--reuse", help="file .pkl record của lần chạy trước: chỉ sinh lại bảng/báo cáo")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    settings = load_settings()
    out = Path(a.out)
    for d in ("tables", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if a.reuse:
        with open(a.reuse, "rb") as f:
            meta, recs = pickle.load(f)
    else:
        from app.db import engine
        meta = {"run_id": f"modelv2_{time.strftime('%Y%m%d_%H%M')}", "seed": settings["models"]["seed"],
                "universe": settings["backtest"]["universe"], "workers": a.workers}
        data = PV.load_data(engine.get_conn(), settings, SEL_START, SEL_END, TEST_START, a.n_sel, a.n_test)
        meta.update(anchors=data["anchors"], H=data["H"])
        print(data["anchors"].groupby(["set", "split"]).size().to_string(), flush=True)
        recs, meta["secs"] = run(data, a.variants, a.workers, not a.no_dense)
        (ROOT / "runs").mkdir(exist_ok=True)
        with open(ROOT / "runs" / f"model_v2_{meta['run_id']}.pkl", "wb") as f:
            pickle.dump((meta, recs), f)
    sc, an = tables(recs)
    names = set(sc.variant)
    sel = select(sc, names)
    sel_nn = select(sc, [v for v in names if v not in PV.CHEAP and v != REF])
    sel_cheap = select(sc, [v for v in names if v in PV.CHEAP])
    sc.insert(0, "run_id", meta["run_id"])
    sc.to_csv(out / "tables" / "model_v2_scores.csv", index=False)
    an.insert(0, "run_id", meta["run_id"])
    an.to_csv(out / "tables" / "model_v2_anchor_ic.csv", index=False)
    tests = []
    for v in sorted(names, key=list(PV.VARIANTS).index):
        for set_ in ("sparse", "dense"):
            if v == REF or not ((sc.variant == v) & (sc.set == set_)).any():
                continue
            ref = REF if set_ == "sparse" else "mom20"
            if v == ref:
                continue
            d, t, n = paired(recs, v, ref, set_)
            tests.append({"run_id": meta["run_id"], "variant": v, "set": set_, "vs": ref, "split": "test", "ic_diff": d, "t": t, "n_dates": n})
    pd.DataFrame(tests).to_csv(out / "tables" / "model_v2_tests.csv", index=False)
    figure(sc, sel, out / "figures" / "model_v2_ic.png")
    (out / "model_v2_report.md").write_text(report(meta, sc, recs, sel, sel_nn, sel_cheap), encoding="utf-8")
    cfg = {k: v for k, v in meta.items() if k != "anchors"}
    cfg.update(selected=sel, selected_nn=sel_nn, selected_cheap=sel_cheap, v2_nn=PV.V2_NN, reg=PV.REG)
    (out / "tables" / "model_v2_run_config.json").write_text(json.dumps(cfg, default=str, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(cfg, default=str, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
