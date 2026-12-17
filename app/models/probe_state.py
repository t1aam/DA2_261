"""Probe mức dự báo B4 với đặc trưng trạng thái thị trường bổ sung: phái sinh VN30 (basis, basis5, fut_vol) và khối
ngoại rổ VN30 (foreign5). Cùng giao thức với `probe_v2`: mốc `hparam.make_anchors`, fit trên dữ liệu ≤ t, predict tại t, chấm
μ thô của mã thuộc rổ tại t; chỉ số bằng `probe_v2.split_metrics` / `paired_ic`.

Mọi biến thể so sánh huấn luyện trên lợi suất từ TRAIN_START (ngày đầu có phái sinh) để B4 gốc và
B4 có đặc trưng mới dùng cùng giai đoạn mẫu. `B4_prod_2015` (B4 hiện hành, dữ liệu từ 2015) chỉ để tham chiếu, không vào phép chọn.
"""
import time

import numpy as np
import pandas as pd

from app.models import hparam as HP
from app.models import probe_v2 as PV

TRAIN_START = "2017-08-10"
FUT = ("basis", "basis5", "fut_vol")
VARIANTS = {
    "B4_base": ((), True),
    "B4_fut": (FUT, True),
    "B4_foreign": (("foreign5",), True),
    "B4_fut_foreign": ((*FUT, "foreign5"), True),
    "B4_prod_2015": ((), False),
    "B4_fut_fill": (("basis0", "basis5_0", "fut_live"), False),
}
REF = "B4_base"
NEEDS_FOREIGN = ("B4_foreign", "B4_fut_foreign")
FAMILIES = {"từ 2017-08": ("B4_base", "B4_fut", "B4_foreign", "B4_fut_foreign"), "từ 2015": ("B4_prod_2015", "B4_fut_fill")}


def load_data(conn, settings, sel_start, sel_end, test_start, n_sel, n_test):
    """Như probe_v2.load_data (mốc thưa, rổ huấn luyện/chấm) nhưng `market` có đủ cột phái sinh và khối ngoại."""
    import copy

    from app.db import repository as R
    data = PV.load_data(conn, settings, sel_start, sel_end, test_start, n_sel, n_test)
    an = data["anchors"]
    keep = an["set"] == "sparse"
    data["universe"] = [u for u, k in zip(data["universe"], keep, strict=True) if k]
    data["members"] = [m for m, k in zip(data["members"], keep, strict=True) if k]
    data["anchors"] = an[keep].reset_index(drop=True)
    s = copy.deepcopy(settings)
    s["models"]["b4"]["state_extra"] = list(VARIANTS["B4_fut_foreign"][0])
    data["market"] = R.load_model_market("2100-01-01", conn=conn, settings=s).astype(float)
    data["market"].index = pd.DatetimeIndex(data["market"].index)
    data["train_lo"] = int(pd.DatetimeIndex(data["returns"].index).searchsorted(pd.Timestamp(TRAIN_START)))
    return data


def available(market):
    """Biến thể chạy được với dữ liệu hiện có (khối ngoại chưa nạp → bỏ biến thể cần khối ngoại)."""
    has_f = "FOREIGN_BUY" in market and market["FOREIGN_BUY"].notna().sum() > 250
    has_fut = "VN30F1M" in market and market["VN30F1M"].notna().sum() > 250
    return [v for v, (ex, _) in VARIANTS.items()
            if (has_f or v not in NEEDS_FOREIGN) and (has_fut or not set(ex) & set(FUT))]


_W = {}


def init_worker(data):
    """Khởi tạo tiến trình con với dữ liệu chung."""
    _W.update(data)


def run_job(job):
    """(biến thể, chỉ số mốc) -> record chấm như probe_v2.run_job."""
    from app.models.hypernet_lstm import HypernetLSTMViews
    name, k = job
    extra, from_2017 = VARIANTS[name]
    a = _W["anchors"].iloc[k]
    day, pos = a["date"], int(a["pos"])
    uni, mem = _W["universe"][k], _W["members"][k]
    t0 = time.time()
    lo = _W["train_lo"] if from_2017 else 0
    ret = _W["returns"][uni].iloc[lo:pos + 1]
    mkt = _W["market"].loc[:day]
    try:
        model = HypernetLSTMViews(state_extra=extra).fit(ret, day, mkt)
    except ValueError as e:
        return {"variant": name, "set": "sparse", "split": a["split"], "date": day, "error": str(e), "secs": time.time() - t0}
    q, om = HP.raw_forecast(model, ret, day, mkt)
    m = np.isin(uni, list(mem))
    y = HP.realized(_W["returns"], pos, _W["H"], uni)
    return {"variant": name, "set": "sparse", "split": a["split"], "date": day, "q": q[m], "y": y[m], "omega": om[m],
            "kept_frac": float(np.mean(np.asarray(model.skill_) > 0)), "epochs_run": float(len(model.es_history_)),
            "best_epoch": float(model.best_epoch_), "secs": time.time() - t0}


def usable(recs):
    """Record dùng được: bỏ record lỗi và mọi record ở mốc mà có biến thể lỗi (so sánh trên cùng tập mốc)."""
    bad = {r["date"] for r in recs if "error" in r}
    return [r for r in recs if r["date"] not in bad]


def scores(recs):
    """Bảng chỉ số biến thể × split (thứ tự VARIANTS) trên record dùng được."""
    df = pd.DataFrame(usable(recs))
    rows = [{"variant": v, "split": sp, **PV.split_metrics(list(g.to_dict("records")))}
            for (v, sp), g in df.groupby(["variant", "split"], sort=False)]
    sc = pd.DataFrame(rows)
    sc["order"] = sc.variant.map({v: k for k, v in enumerate(VARIANTS)})
    return sc.sort_values(["order", "split"]).drop(columns="order").reset_index(drop=True)


def select(sc, candidates):
    """Biến thể có IC TB theo mốc lớn nhất trên split 'sel' trong `candidates` (hoà → xuất hiện trước trong VARIANTS). Gọi theo
    từng họ trong FAMILIES để không so biến thể khác giai đoạn dữ liệu huấn luyện."""
    s = sc[(sc.split == "sel") & sc.variant.isin(list(candidates))].copy()
    if s.empty:
        return None
    s["order"] = s.variant.map({v: k for k, v in enumerate(VARIANTS)})
    s = s.sort_values("order").reset_index(drop=True)
    return s.loc[int(s.ic_mean.astype(float).fillna(-np.inf).idxmax()), "variant"]


def paired(recs, a, b, split="test"):
    """Hiệu IC theo mốc a − b trên split."""
    ok = usable(recs)
    pick = lambda v: [r for r in ok if r["variant"] == v and r["split"] == split]
    return PV.paired_ic(pick(a), pick(b))
