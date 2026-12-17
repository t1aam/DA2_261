"""Jev định tuyến câu hỏi tự do của trang Trợ lý. Tiêu chí ghi trước lần gọi Jev đầu tiên.

    python -m scripts.run_jev_router ask --limit 2     # gọi Jev thật vài câu đầu (TỐN TIỀN, cần người dùng đồng ý)
    python -m scripts.run_jev_router ask               # gọi Jev thật mọi câu của bộ câu hỏi (TỐN TIỀN)
    python -m scripts.run_jev_router eval              # chấm → reports/p27_jev_router.md, reports/tables/p27_jev_router_rows.csv

Ngân sách: tổng đã tiêu ngoài run này + `--extra-usd` (mặc định 0,05), nên chạy lại sau khi bị ngắt không nới trần. Khoá API chỉ
đọc từ môi trường hoặc .env, không in ra.
"""
import argparse
import copy
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from app.backtest import jev_router_eval as E
from app.config import load_env, load_settings
from app.db import engine
from app.dss.monitoring.jev_client import JevClient
from app.ui import jev_router as JR

ROOT = Path(__file__).resolve().parents[1]
RUN_ID, VERSION = "jevR_p27", "v1"


def cmd_ask(conn, limit, extra_usd):
    """Gọi Jev thật cho từng câu của bộ câu hỏi (mỗi câu một request); trần = đã tiêu ngoài run này + extra_usd."""
    load_env()
    spec = JR.load_spec(VERSION)
    settings = copy.deepcopy(load_settings())
    settings["jev"]["questions_version"] = spec["version"]
    spent = conn.execute("SELECT COALESCE(SUM(usd), 0) FROM dss.jev_calls WHERE NOT cache_hit AND run_id IS DISTINCT FROM ?",
                         [RUN_ID]).fetchone()[0]
    client = JevClient(conn, settings, budget_usd=float(spent) + extra_usd)
    rows = E.load_dataset(VERSION)[:limit or None]
    bad = {}
    for r in rows:
        res = client.ask(JR.state_of(r["question"]), spec["questions"], run_id=RUN_ID)
        if res.status != "OK":
            bad[r["id"]] = res.reason
    used = conn.execute("SELECT COALESCE(SUM(usd), 0), COUNT(*) FROM dss.jev_calls WHERE run_id = ? AND NOT cache_hit",
                        [RUN_ID]).fetchone()
    print({"questions": len(rows), "ok": len(rows) - len(bad), "failed": bad, "run_usd": round(float(used[0]), 6), "paid_calls": used[1]})


def jev_answers(conn, rows, spec):
    """id → (loại, p) từ các dòng OK của run trong dss.jev_calls (khớp theo câu hỏi trong state)."""
    by_q = {}
    for st, ans in conn.execute("SELECT state, answers FROM dss.jev_calls WHERE run_id = ? AND status = 'OK' ORDER BY call_id",
                                [RUN_ID]).fetchall():
        by_q.setdefault(json.loads(st).get("cau_hoi"), JR.parse(json.loads(ans), spec))
    return {r["id"]: by_q[r["question"]] for r in rows if r["question"] in by_q}


def _pct(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _th(t):
    return "không có" if t is None else f"{t:.1f}"


def cmd_eval(conn):
    """Chấm theo tiêu chí đăng ký trước, ghi báo cáo và bảng từng câu."""
    spec, rows = JR.load_spec(VERSION), E.load_dataset(VERSION)
    jev = jev_answers(conn, rows, spec)
    if not jev:
        print("chưa có câu trả lời OK nào của run", RUN_ID)
        return
    res = E.evaluate(rows, jev)
    meta = conn.execute("SELECT COUNT(*), COALESCE(SUM(usd), 0), MAX(model_version), MEDIAN(latency_ms), SUM(input_tokens), "
                        "SUM(CASE WHEN status = 'OK' THEN 1 ELSE 0 END) FROM dss.jev_calls WHERE run_id = ? AND NOT cache_hit",
                        [RUN_ID]).fetchone()
    q = {r["id"]: r["question"] for r in rows}
    tab = pd.DataFrame(res["dev_rows"] + res["test_rows"])
    tab.insert(3, "question", tab["id"].map(q))
    out = ROOT / "reports" / "tables" / "p27_jev_router_rows.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out, index=False, encoding="utf-8")
    j, b = res["jev"], res["base"]
    test = tab[tab["split"] == "test"]
    per = (test.assign(jev_ok=test["jev"] == test["label"], base_ok=test["base"] == test["label"])
           .groupby("label")[["jev_ok", "base_ok"]].agg(["sum", "count"]))
    lines = [f"# P27 — Jev định tuyến câu hỏi Trợ lý (run `{RUN_ID}`)", "",
             (f"Sinh bởi `scripts/run_jev_router.py eval` lúc {datetime.now():%Y-%m-%d %H:%M}. Giả định A112 (`docs/ASSUMPTIONS.md`); "
             "tiêu chí ghi trước lần gọi Jev đầu tiên."), "",
             "## Thiết lập",
             (f"- Bộ câu hỏi `config/jev_router/questions_{VERSION}.csv`: {len(rows)} câu, 7 lớp (6 câu hỏi nhanh có câu trả lời mẫu + "
             f"`khac`). Dev {res['n_dev']} câu, test {res['n_test']} câu (phân tầng theo lớp, hạt giống {E.SEED})."),
             (f"- Jev: `config/jev_router/{VERSION}.yaml`, một câu choice Q_ROUTE, state = câu hỏi. Mô hình `{meta[2]}`, "
             f"{meta[0]} lời gọi trả tiền ({meta[5]} OK), {int(meta[4] or 0):,} token vào, {meta[1]:.6f} USD, "
             f"độ trễ trung vị {meta[3]:.0f} ms. Câu thiếu câu trả lời OK tính là `khac`, p = 0: {len(rows) - len(jev)} câu."),
             ("- Đối chứng bằng mã: TF-IDF n-gram ký tự 2–5 + hồi quy logistic, huấn luyện trên dev; θ chọn trên dự đoán kiểm định "
             "chéo 5 lớp của dev."),
             f"- θ = giá trị nhỏ nhất trong {list(E.GRID)} có tỷ lệ trả lời sai mẫu trên dev ≤ {E.MAX_WRONG:.0%}.", "",
             "## Kết quả trên test", "",
             "| Phương pháp | θ (dev) | Độ chính xác 7 lớp | Độ phủ | Trả lời bằng mẫu | Sai | Tỷ lệ sai [Wilson 95%] | K1 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, m, th in (("Jev", j, res["theta_jev"]), ("Đối chứng TF-IDF + LR", b, res["theta_base"])):
        ci = m["wrong_ci"]
        lines.append(f"| {name} | {_th(th)} | {_pct(m['acc'])} | {_pct(m['coverage'])} | {m['answered']} | {m['wrong']} | "
                     f"{_pct(m['wrong_rate'])} [{_pct(ci[0])}; {_pct(ci[1])}] | {'đạt' if m['k1'] else 'không đạt'} |")
    mj, mb = res["mcnemar_jev_gt_base"], res["mcnemar_base_gt_jev"]
    lines += ["", (f"McNemar chính xác trên test: chỉ Jev đúng {mj[0]} câu, chỉ đối chứng đúng {mj[1]} câu; p một phía (Jev hơn) "
              f"= {mj[2]:.4f}, p một phía (đối chứng hơn) = {mb[2]:.4f}."), "",
              f"- K1 (Jev dùng được): **{'đạt' if j['k1'] else 'không đạt'}**.",
              f"- K2 (Jev hơn mã): **{'đạt' if res['k2'] else 'không đạt'}**.",
              f"- Quyết định theo đăng ký: **{'bật' if res['enable'] else 'không bật'}** bộ định tuyến Jev"
              + (f" với θ = {res['theta_jev']:.1f}." if res["enable"] else "."), "",
              "Trên dev (chỉ để chọn θ): Jev độ chính xác " + _pct(res["dev_jev"]["acc"]) + ", đối chứng (kiểm định chéo) "
              + _pct(res["dev_base_cv"]["acc"]) + ".", "",
              "## Theo lớp (test, số câu đúng / số câu)", "", "| Lớp | Jev | Đối chứng |", "|---|---|---|"]
    for lab, r in per.iterrows():
        lines.append(f"| {lab} | {int(r[('jev_ok', 'sum')])}/{int(r[('jev_ok', 'count')])} | "
                     f"{int(r[('base_ok', 'sum')])}/{int(r[('base_ok', 'count')])} |")
    th = res["theta_jev"] if res["theta_jev"] is not None else math.inf
    wrong = test[(test["jev"] != JR.OTHER) & (test["jev_p"] >= th) & (test["jev"] != test["label"])]
    lines += ["", "## Câu Jev trả lời nhầm bằng mẫu (test)", ""]
    lines += [f"- {r.id} ({r.label} → {r.jev}, p = {r.jev_p:.2f}): {r.question}" for r in wrong.itertuples()] or ["- Không có."]
    lines += ["", f"Bảng từng câu: `reports/tables/{out.name}`."]
    (ROOT / "reports" / "p27_jev_router.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({"theta_jev": res["theta_jev"], "jev": {k: j[k] for k in ("acc", "coverage", "answered", "wrong", "k1")},
           "base": {k: b[k] for k in ("acc", "coverage", "answered", "wrong", "k1")}, "k2": res["k2"], "enable": res["enable"],
           "mcnemar": [mj, mb]})
    return res


def main(argv=None):
    """Điểm vào dòng lệnh."""
    ap = argparse.ArgumentParser(prog="python -m scripts.run_jev_router")
    ap.add_argument("cmd", choices=["ask", "eval"])
    ap.add_argument("--db")
    ap.add_argument("--limit", type=int, default=0, help="chỉ hỏi N câu đầu (chạy thử)")
    ap.add_argument("--extra-usd", type=float, default=0.05)
    a = ap.parse_args(argv)
    conn = engine.get_conn(a.db)
    if a.cmd == "ask":
        cmd_ask(conn, a.limit, a.extra_usd)
    else:
        cmd_eval(conn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
