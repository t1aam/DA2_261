"""Probe B4 với đặc trưng trạng thái thị trường bổ sung: chọn lồng nhau trên mốc ≤ 2021, chấm trên mốc ≥ 2022.

    env PYTHONPATH=. DSS_UNIVERSE=historical DUCKDB_PATH=<bản sao> python scripts/run_state_probe.py [--workers 6]

Biến thể (`app/models/probe_state.py`): B4 gốc, + phái sinh (basis, basis5, fut_vol), + khối ngoại (foreign5, chỉ khi đã nạp
market.foreign_daily), + cả hai — cùng huấn luyện từ 2017-08-10; B4 hiện hành (từ 2015) để tham chiếu. KHÔNG backtest, không đổi
config/settings.yaml. Ghi reports/data_v2_report.md, reports/tables/data_v2_{scores,anchor_ic}.csv, data_v2_run_config.json,
runs/data_v2_<run_id>.pkl (--reuse để sinh lại báo cáo).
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
from app.models import probe_state as PS
from app.models import probe_v2 as PV

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
SEL_START, SEL_END, TEST_START = "2019-01-02", "2021-12-31", "2022-01-01"


def fmt(v, d=3):
    """Số -> chuỗi (n/a nếu thiếu)."""
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def run(data, variants, workers, log=print):
    """Mọi (biến thể, mốc) song song -> (list record, giây)."""
    jobs = [(v, k) for v in variants for k in range(len(data["anchors"]))]
    jobs.sort(key=lambda j: -j[1])
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=PS.init_worker, initargs=(data,)) as ex:
        for i, f in enumerate(as_completed([ex.submit(PS.run_job, j) for j in jobs]), 1):
            out.append(f.result())
            if i % 10 == 0 or i == len(jobs):
                log(f"{i}/{len(jobs)} fit, {time.time() - t0:.0f}s", flush=True)
    return out, time.time() - t0


def report(meta, sc, recs, sels):
    """Markdown; mọi số sinh từ record. `sels` = {họ: biến thể chọn}."""
    a = meta["anchors"]
    chosen = set(sels.values())
    refs = {fam[0] for fam in PS.FAMILIES.values()}
    runs = f"run_id `{meta['run_id']}`" + (f" (gộp record của `{meta['merged_from']}`)" if meta.get("merged_from") else "")
    L = ["# Probe B4 với dữ liệu bổ sung: phái sinh VN30 và khối ngoại (p12, A86)", "",
         (f"Sinh bởi `scripts/run_state_probe.py`, {runs}, seed {meta['seed']}, rổ `{meta['universe']}`, DB bản sao. "
          f"Không backtest, không đổi `config/settings.yaml`. {meta['secs'] / 60:.1f} phút, {meta['workers']} tiến trình."), "",
         "## Giao thức", "",
         f"- Mốc trong mẫu ({(a.split == 'sel').sum()}): " + ", ".join(str(d.date()) for d in a[a.split == "sel"].date)
         + f"; ngoài mẫu ({(a.split == 'test').sum()}): " + ", ".join(str(d.date()) for d in a[a.split == "test"].date) + ".",
         (f"- Hai họ so sánh, mỗi họ cùng giai đoạn dữ liệu huấn luyện (cửa sổ mở rộng ≤ t, embargo H, 3 khúc có purge như `views.py`): "
          f"**từ {PS.TRAIN_START}** (phiên đầu có VN30F1M; người dùng chọn 2026-11-30) — tham chiếu `B4_base`; **từ 2015** — tham chiếu "
          "`B4_prod_2015` (B4 hiện hành), so với `B4_fut_fill` (basis = 0 kèm cờ trước khi có phái sinh)."),
         "- Đặc trưng thêm (A86): basis = VN30F1M/VN30 − 1, basis5 = TB 5 phiên, fut_vol = ln(KL HĐ / TB 20 phiên), foreign5 = Σ5(mua − bán)/Σ5(mua + bán) giá trị khối ngoại rổ VN30 tại ngày đó; fut_live = 1 từ phiên đầu có giá HĐ, basis0/basis5_0 = basis/basis5 với 0 trước đó.",
         "- Chọn = IC Spearman TB theo mốc lớn nhất trong mẫu, trong từng họ; chấm ngoài mẫu so với tham chiếu của họ bằng hiệu IC theo mốc.",
         f"- Biến thể chạy: {', '.join(meta['variants'])}." + ("" if set(PS.NEEDS_FOREIGN) <= set(meta["variants"]) else
                                                               " Biến thể khối ngoại KHÔNG chạy: chưa nạp market.foreign_daily (NOT RUN)."), "",
         "## Kết quả", "",
         "| biến thể | IC trong | t | IC ngoài | t | t NW | IC gộp ngoài | hit tương đối ngoài | log loss ngoài | tercile ngoài | tỷ lệ giữ view | epoch TB |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    w = sc.set_index(["variant", "split"])
    for v in [x for x in PS.VARIANTS if x in set(sc.variant)]:
        i, o = w.loc[(v, "sel")], w.loc[(v, "test")]
        tag = " **(chọn trong họ)**" if v in chosen else (" *(tham chiếu)*" if v in refs else "")
        L.append(f"| `{v}`{tag} | {fmt(i.ic_mean)} | {fmt(i.ic_t, 2)} | {fmt(o.ic_mean)} | {fmt(o.ic_t, 2)} | {fmt(o.ic_t_nw1, 2)} | "
                 f"{fmt(o.ic_pooled)} | {fmt(o.hit_rel)} | {fmt(o.log_loss_dir)} | {fmt(o.spread_mean, 4)} | {fmt(o.kept_frac)} | "
                 f"{fmt(o.epochs_run, 1)} |")
    L += ["", "## Hiệu IC ngoài mẫu so với tham chiếu của họ (theo mốc)", "",
          "| họ | biến thể | so với | hiệu TB | t | số mốc |", "|---|---|---|---|---|---|"]
    have = set(sc.variant)
    for fam, members in PS.FAMILIES.items():
        ref = members[0]
        for v in [x for x in members[1:] if x in have and ref in have]:
            d, t, n = PS.paired(recs, v, ref)
            L.append(f"| {fam} | `{v}` | `{ref}` | {fmt(d)} | {fmt(t, 2)} | {n} |")
    if "B4_base" in have and "B4_prod_2015" in have:
        d, t, n = PS.paired(recs, "B4_prod_2015", "B4_base")
        L.append(f"| khác họ (độ dài dữ liệu) | `B4_prod_2015` | `B4_base` | {fmt(d)} | {fmt(t, 2)} | {n} |")
    errs = [r for r in recs if "error" in r]
    if errs:
        L += ["", "## Lượt fit lỗi (mốc bị loại khỏi mọi so sánh)", ""]
        L += [f"- `{r['variant']}` {r['date'].date()}: {r['error']}" for r in errs]
    L += ["", "Bảng: `reports/tables/data_v2_scores.csv`, `data_v2_anchor_ic.csv`.", ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    """Điểm vào."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-sel", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--variants", nargs="+", choices=list(PS.VARIANTS))
    ap.add_argument("--reuse")
    ap.add_argument("--merge", help=".pkl của lần chạy trước (cùng mốc, seed): giữ record các biến thể không chạy lại")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    settings = load_settings()
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    if a.reuse:
        with open(a.reuse, "rb") as f:
            meta, recs = pickle.load(f)
    else:
        from app.db import engine
        data = PS.load_data(engine.get_conn(), settings, SEL_START, SEL_END, TEST_START, a.n_sel, a.n_test)
        variants = [v for v in (a.variants or PS.VARIANTS) if v in PS.available(data["market"])]
        meta = {"run_id": f"datav2_{time.strftime('%Y%m%d_%H%M')}", "seed": settings["models"]["seed"],
                "universe": settings["backtest"]["universe"], "workers": a.workers, "variants": variants,
                "anchors": data["anchors"], "H": data["H"],
                "futures_rows": int(data["market"]["VN30F1M"].notna().sum()),
                "foreign_rows": int(data["market"]["FOREIGN_BUY"].notna().sum())}
        print(meta["variants"], data["anchors"].groupby("split").size().to_dict(), flush=True)
        recs, meta["secs"] = run(data, variants, a.workers)
        if a.merge:
            with open(a.merge, "rb") as f:
                m0, r0 = pickle.load(f)
            if list(m0["anchors"].date) != list(meta["anchors"].date) or m0["seed"] != meta["seed"] or m0["universe"] != meta["universe"]:
                raise SystemExit("--merge: mốc/seed/rổ khác lần chạy trước, không gộp được")
            recs = [r for r in r0 if r["variant"] not in variants] + recs
            meta.update(merged_from=m0["run_id"], secs=meta["secs"] + m0["secs"],
                        variants=[v for v in PS.VARIANTS if v in {r["variant"] for r in recs}])
        (ROOT / "runs").mkdir(exist_ok=True)
        with open(ROOT / "runs" / f"data_v2_{meta['run_id']}.pkl", "wb") as f:
            pickle.dump((meta, recs), f)
    sc = PS.scores(recs)
    have = set(sc.variant)
    sels = {fam: PS.select(sc, [v for v in members if v in have]) for fam, members in PS.FAMILIES.items()
            if len([v for v in members if v in have]) > 1}
    sc.insert(0, "run_id", meta["run_id"])
    sc.to_csv(out / "tables" / "data_v2_scores.csv", index=False)
    an = pd.DataFrame([{"run_id": meta["run_id"], "variant": r["variant"], "split": r["split"], "date": r["date"].date(),
                        **PV.date_stats(r), "best_epoch": r["best_epoch"], "secs": round(r["secs"], 1)} for r in PS.usable(recs)])
    an.sort_values(["variant", "date"]).to_csv(out / "tables" / "data_v2_anchor_ic.csv", index=False)
    (out / "data_v2_report.md").write_text(report(meta, sc, recs, sels), encoding="utf-8")
    cfg = {k: v for k, v in meta.items() if k != "anchors"}
    cfg.update(selected=sels, train_start=PS.TRAIN_START, sel=[SEL_START, SEL_END], test_start=TEST_START)
    (out / "tables" / "data_v2_run_config.json").write_text(json.dumps(cfg, default=str, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(cfg, default=str, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
