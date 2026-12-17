"""Sinh reports/error_analysis.md và reports/figures/err_*.png từ DuckDB (chỉ đọc, read_only; KHÔNG gọi Jev).

    PYTHONPATH=. python scripts/run_error_analysis.py [--db PATH] [--out reports] [--qp-log runs/jev_backtest_p7_enforce2.log]

Run nguồn: lần chạy mới nhất mỗi chiến lược (`app.backtest.report.latest_runs`). Mọi số đọc từ DB hoặc tính từ dữ liệu trong DB bởi
`app/backtest/error_analysis.py`; mục 5–6 (bảng lỗi đã gặp, hạn chế) chép từ nhật ký phát triển, có ghi nguồn từng dòng.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.backtest import error_analysis as EA
from app.backtest import report as R
from app.config import ROOT
from app.db import engine, repository

H = 20
CMD = "PYTHONPATH=. ~/.venvs/dss_vn30/bin/python scripts/run_error_analysis.py"
RULE_NAMES = {"R01": "dữ liệu trễ", "R02": "cờ chất lượng xấu", "R03": "mã ngoài VN30", "R04": "tổng/âm/NaN", "R05": "trần mã w_max",
              "R06": "trần ngành g_max", "R07": "lệnh/lô (R07)", "R08": "tiền mua > khả dụng (R08)", "R09": "T+2 (R09)",
              "R10": "turnover cao", "R11": "đa dạng hoá (số mã/HHI)", "R12": "CVaR95 vượt hồ sơ", "R13": "tỷ lệ view hợp lệ thấp",
              "R14": "drawdown vượt hồ sơ"}


def pct(x, d=1):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:.{d}f}%".replace(".", ",")


def num(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}".replace(".", ",")


def table(df, fmt=None):
    """DataFrame → bảng markdown (cột đầu = index). fmt: {cột: hàm}."""
    fmt = fmt or {}
    df = df.reset_index()
    head = "| " + " | ".join(str(c) for c in df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(fmt.get(c, lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))(r[c])
                                     for c in df.columns) + " |\n" for r in df.to_dict("records"))
    return head + body


def _save(fig, out, name):
    p = Path(out) / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return f"figures/{name}"


def q(conn, sql, params=None):
    return conn.cursor().execute(sql, params or []).df()


def load_views(conn, run_id):
    return q(conn, "SELECT rebalance_date, ticker, q, omega, skill, kept FROM model.views WHERE run_id = ?", [run_id])


def load_records(conn, run_id):
    rows = conn.cursor().execute("SELECT record FROM dss.jev_eval WHERE run_id = ? ORDER BY date", [run_id]).fetchall()
    return [json.loads(r[0]) for r in rows]


def qp_fallback_rate(lines):
    """(số lệnh sinh phương án, số phương án rơi về QP, tổng phương án) từ các dòng log 'QP fallback: a/b phương án'."""
    m = [re.search(r"QP fallback: (\d+)/(\d+) phương án", s) for s in lines]
    m = [x for x in m if x]
    return len(m), sum(int(x.group(1)) for x in m), sum(int(x.group(2)) for x in m)


def sec_forecast(conn, runs, prices, vn30, out, md):
    md.append("## 1. Sai số dự báo view\n")
    md.append("Chấm theo `app/backtest/metrics.forecast_quality`: chỉ view được giữ (S_i > 0); y = ln(P[t+20 phiên]/P[t]) từ giá điều chỉnh "
              "trong DB; mốc cuối không đủ 20 phiên bị bỏ. Độ phủ 90% ở báo cáo này tính theo √ω (ω lưu ở `model.views`); đây KHÔNG phải σ̂ của B4 mà "
              "`dss.backtest_metrics` dùng (σ̂ không được lưu nên không tái tạo được 86,4%; B3 không có σ̂ nên DB để trống), vì vậy hai cột phủ 90% "
              "ở 1.1 không so với nhau được, chỉ hit, IC, kept_rate, n phải khớp. **Chế độ thị trường là GIẢ ĐỊNH của báo cáo này** (không phải cấu hình dự án): "
              "xu hướng = lợi suất VN30-Index 60 phiên (> +5% Tăng, < −5% Giảm, còn lại Đi ngang); biến động = độ lệch chuẩn log 60 phiên "
              "× √252 (> 20% Cao). Chỉ dùng chỉ số ≤ t.\n")
    frames, check = {}, []
    for m in ("B3", "B4"):
        rid = runs[m]["run_id"]
        f = EA.view_frame(load_views(conn, rid), prices, H, *R.view_label(conn, rid))
        reg = EA.regime_labels(vn30, pd.DatetimeIndex(sorted(f.rebalance_date.unique())))
        f = f.join(reg[["trend", "vol"]], on="rebalance_date")
        frames[m] = (f, rid)
        s = EA.score(f)
        mt = runs[m]["metrics"]["forecast"]
        check.append({"mô hình": m, "run_id": rid, "hit (script)": pct(s["hit_rate"], 2), "hit (DB)": pct(mt["hit_rate"], 2),
                      "IC (script)": num(s["ic"], 4), "IC (DB)": num(mt["ic_spearman"], 4), "phủ 90% theo √ω (script)": pct(s["coverage90"], 2),
                      "phủ 90% theo σ̂ (DB)": pct(mt["coverage90"], 2), "kept_rate (script)": pct(s["kept_rate"], 2),
                      "kept_rate (DB)": pct(mt["kept_rate"], 2), "n_kept": s["n_kept"], "n_obs (DB)": mt["n_obs"]})
    md.append("### 1.1 Đối chiếu với số đã có trong DB (`dss.backtest_metrics.forecast`)\n")
    md.append(table(pd.DataFrame(check).set_index("mô hình")))
    sc = {m: EA.score(f) for m, (f, _) in frames.items()}
    md.append(f"\nKỹ năng dự báo ≈ 0: hit rate B3 {pct(sc['B3']['hit_rate'])}, B4 {pct(sc['B4']['hit_rate'])} (ngẫu nhiên = 50%); IC B3 "
              f"{num(sc['B3']['ic'], 4)}, B4 {num(sc['B4']['ic'], 4)}. Chỉ {pct(sc['B3']['kept_rate'])} (B3) và {pct(sc['B4']['kept_rate'])} (B4) "
              "view vượt bộ lọc S_i > 0.\n")
    for key, title, label in (("year", "1.2 Theo năm", "năm"), ("trend", "1.3 Theo xu hướng thị trường (VN30 60 phiên)", "xu hướng"),
                              ("vol", "1.4 Theo biến động thị trường (VN30 60 phiên)", "biến động")):
        md.append(f"### {title}\n")
        parts = []
        for m, (f, rid) in frames.items():
            t = EA.forecast_by(f.dropna(subset=[key]), key)
            if key == "trend":
                t = t.reindex([c for c in EA.TREND_ORDER if c in t.index])
            t.insert(0, "mô hình / run_id", f"{m} / {rid}")
            parts.append(t)
        t = pd.concat(parts)
        t.index.name = label
        t = t.rename(columns={"coverage90": "phủ90 (√ω)"})
        md.append(table(t[["mô hình / run_id", "n_kept", "kept_rate", "hit_rate", "ic", "phủ90 (√ω)", "rmse"]],
                        {"kept_rate": pct, "hit_rate": pct, "ic": lambda v: num(v, 3), "phủ90 (√ω)": pct, "rmse": lambda v: num(v, 4),
                         "n_kept": lambda v: str(int(v))}))
        md.append("")
    md.append("### 1.5 Theo mã (view giữ; mã có < 10 view giữ xếp cuối vì mẫu quá nhỏ)\n")
    tk = {}
    for m, (f, rid) in frames.items():
        te = EA.ticker_errors(f)
        tk[m] = te
        md.append(f"**{m}** (run `{rid}`) — 8 mã hit thấp nhất:\n")
        md.append(table(te.head(8)[["n_all", "n_kept", "kept_rate", "hit_rate", "ic_pooled", "rmse"]],
                        {"kept_rate": pct, "hit_rate": pct, "ic_pooled": lambda v: num(v, 3), "rmse": lambda v: num(v, 4),
                         "n_all": lambda v: str(int(v)), "n_kept": lambda v: str(int(v))}))
        md.append("")
    both = sorted(set(tk["B3"].index[tk["B3"].enough][:5]) & set(tk["B4"].index[tk["B4"].enough][:8]))
    md.append("Mã nằm trong nhóm hit thấp nhất của cả hai mô hình: " + (", ".join(both) if both else "không có") + ".\n")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    yrs = sorted(frames["B3"][0].year.unique())
    for k, (m, (f, _)) in enumerate(frames.items()):
        t = EA.forecast_by(f, "year").reindex(yrs)
        ax[0].bar(np.arange(len(yrs)) + 0.4 * k - 0.2, t.hit_rate, 0.4, label=m)
        ax[1].bar(np.arange(len(yrs)) + 0.4 * k - 0.2, t.ic, 0.4, label=m)
    ax[0].axhline(0.5, color="k", ls="--", lw=1)
    ax[1].axhline(0, color="k", lw=1)
    for a, t_ in zip(ax, ("Hit rate theo năm (view giữ)", "IC Spearman theo năm")):
        a.set_xticks(np.arange(len(yrs)), yrs, rotation=45)
        a.set_title(t_)
        a.legend()
    f1 = _save(fig, out, "err_forecast_year.png")
    fig, ax = plt.subplots(figsize=(11, 4))
    order = tk["B3"].sort_index().index
    for k, m in enumerate(("B3", "B4")):
        ax.bar(np.arange(len(order)) + 0.4 * k - 0.2, tk[m].reindex(order).hit_rate, 0.4, label=m)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(np.arange(len(order)), order, rotation=90)
    ax.set_title("Hit rate theo mã (view giữ)")
    ax.legend()
    f2 = _save(fig, out, "err_forecast_ticker.png")
    md.append(f"Hình: `{f1}`, `{f2}`.\n")
    return frames


def sec_drawdown(conn, runs, prices, sectors, out, md):
    md.append("## 2. Ba đợt sụt giảm lớn nhất\n")
    md.append("Đợt = từ đỉnh NAV đến khi NAV lấy lại đỉnh (không chồng lấn), xếp theo độ sâu đáy. Đóng góp lỗ = Σ_t w[t−1]·r[t] trên "
              "(đỉnh, đáy] với w là tỷ trọng ĐÍCH của quyết định gần nhất (`dss.decisions.final_weights`, áp dụng từ phiên khớp lệnh "
              "t_k+1; thứ tự mã theo `model.views` của cùng run + thứ tự cột giá). **Xấp xỉ**: bỏ qua trôi tỷ trọng giữa các mốc, lô 100, "
              "phí và tiền mặt; cột 'Σ đóng góp' đối chiếu với thay đổi NAV thật để thấy độ lệch.\n")
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, s in zip(axs, ("R", "R_B4", "J")):
        rid = runs[s]["run_id"]
        nav = q(conn, "SELECT date, nav FROM dss.backtest_results WHERE run_id = ? AND strategy = ? ORDER BY date", [rid, s])
        nav = nav.set_index(pd.to_datetime(nav.date)).nav
        dec = q(conn, "SELECT date, final_weights FROM dss.decisions WHERE run_id = ? ORDER BY date", [rid])
        vw = q(conn, "SELECT rebalance_date, ticker FROM model.views WHERE run_id = ?", [rid])
        cols = list(prices.columns)
        tick = vw.groupby("rebalance_date").ticker.apply(lambda x, c=cols: sorted(x, key=c.index))
        tickers = [tick.loc[pd.Timestamp(d)] if pd.Timestamp(d) in tick.index else tick.loc[pd.Timestamp(d).date()] for d in dec.date]
        w = EA.weights_by_day(dec.date, dec.final_weights, tickers, nav.index)
        eps = EA.drawdown_episodes(nav, 3)
        dd = nav / nav.cummax() - 1
        ax.fill_between(dd.index, dd, 0, color="tab:red", alpha=0.3)
        rows = []
        for i, e in enumerate(eps, 1):
            ax.axvspan(e["peak"], e["trough"], color="k", alpha=0.15)
            ax.annotate(str(i), (e["trough"], e["depth"]), ha="center", va="top")
            c, tot = EA.contributions(w, prices.reindex(nav.index), e["peak"], e["trough"])
            sec = EA.by_sector(c, sectors)
            real = nav.loc[e["trough"]] / nav.loc[e["peak"]] - 1
            rows.append({"#": i, "đỉnh": e["peak"].date(), "đáy": e["trough"].date(), "hồi phục": e["end"].date() if e["recovered"] else "chưa",
                         "độ sâu": pct(e["depth"]), "phiên đỉnh→đáy": int(nav.index.get_loc(e["trough"]) - nav.index.get_loc(e["peak"])),
                         "mã lỗ nhiều nhất": ", ".join(f"{t} {pct(v)}" for t, v in c.head(3).items()),
                         "ngành lỗ nhiều nhất": ", ".join(f"{t} {pct(v)}" for t, v in sec.head(2).items()),
                         "Σ đóng góp / NAV thật": f"{pct(tot)} / {pct(real)}"})
        ax.set_title(f"{s} — drawdown (run {rid})")
        md.append(f"### {s} — run `{rid}`\n")
        md.append(table(pd.DataFrame(rows).set_index("#")))
        md.append("")
    f = _save(fig, out, "err_drawdowns.png")
    md.append(f"Hình: `{f}` (vùng xám = đỉnh→đáy của 3 đợt).\n")


def sec_rules(conn, runs, out, md):
    md.append("## 3. Luật: tần suất kích hoạt, luật chặn phương án, tỷ lệ rơi về QP\n")
    names = [("R", "baseline"), ("R_B4", "proposed"), ("J", "enforce"), ("J_B4", "enforce")]
    tabs = {}
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, (s, _) in enumerate(names):
        rid = runs[s]["run_id"]
        ev = q(conn, "SELECT date, rule_id, severity, candidate FROM dss.rule_events WHERE run_id = ?", [rid])
        cd = q(conn, "SELECT rebalance_date AS date, name, passed_hard_rules AS passed FROM model.candidates WHERE run_id = ?", [rid])
        n_moc = int(q(conn, "SELECT COUNT(*) n FROM dss.decisions WHERE run_id = ?", [rid]).n[0])
        rs, bl = EA.rule_stats(ev, cd, n_moc)
        tabs[s] = (rid, n_moc, rs, bl, EA.hard_block_by_rule(ev))
        t = rs.set_index("rule_id")
        ax.bar(np.arange(len(t)) + 0.2 * k - 0.3, t.moc, 0.2, label=s)
        ax.set_xticks(np.arange(len(t)), t.index)
    ax.set_title("Số mốc kích hoạt mỗi luật (R10–R14 mềm; R04–R08 cứng)")
    ax.legend()
    f = _save(fig, out, "err_rules.png")
    rid, n_moc, rs, bl, hb = tabs["R"]
    md.append(f"### 3.1 R — run `{rid}` ({n_moc} mốc)\n")
    rs = rs.assign(mo_ta=rs.rule_id.map(RULE_NAMES)).set_index("rule_id")
    md.append(table(rs[["mo_ta", "severity", "su_kien", "moc", "ty_le_moc"]], {"ty_le_moc": pct}))
    md.append("\nPhương án bị luật cứng chặn (`model.candidates.passed_hard_rules = false`):\n")
    md.append(table(bl, {"ty_le_moc": pct}))
    md.append("\nLuật cứng theo đối tượng (số mốc):\n")
    md.append(table(hb.set_index("rule_id")))
    cl = hb[hb.candidate != "(cấp phiên/lệnh)"].groupby("rule_id").moc.sum().sort_values(ascending=False)
    md.append(f"\nLuật chặn PHƯƠNG ÁN nhiều mốc nhất ở R (R02–R06, mức phương án): **{cl.index[0]}** ({RULE_NAMES.get(cl.index[0], '')}, "
              f"{int(cl.iloc[0])} mốc / {n_moc}), tiếp theo " + ", ".join(f"{k} ({int(v)})" for k, v in cl.iloc[1:].items()) +
              ". Chỉ phương án HOLD bị chặn (giữ danh mục lệch trần w_max/g_max hoặc rỗng); các phương án tối ưu đều qua luật cứng ở mọi mốc. "
              "R07/R08 là luật cấp lệnh (cắt/co lệnh trong `orders.py`), không loại phương án; số mốc kích hoạt nằm ở bảng trên.\n")
    md.append("### 3.2 Các run khác (số mốc kích hoạt mỗi luật)\n")
    wide = pd.DataFrame({f"{s} ({v[0]})": v[2].set_index("rule_id").moc for s, v in tabs.items()}).fillna(0).astype(int)
    md.append(table(wide.sort_index()))
    md.append("\nPhương án HOLD bị chặn (số mốc): " + "; ".join(f"{s}: {int(v[3].loc['HOLD', 'moc_bi_chan']) if 'HOLD' in v[3].index else 0}/{v[1]}"
                                                           for s, v in tabs.items()) + ".\n")
    md.append(f"Hình: `{f}`.\n")
    md.append("### 3.3 Tỷ lệ rơi về QP\n")


def sec_qp(qp_log, md):
    p = Path(qp_log)
    if not p.exists():
        md.append(f"NOT RUN: không có log `{qp_log}`. Tỷ lệ rơi về QP chỉ ghi ở log, không lưu trong DuckDB.\n")
        return
    n, bad, tot = qp_fallback_rate(p.read_text(encoding="utf-8", errors="ignore").splitlines())
    md.append(f"Nguồn: log `{qp_log}` (ENFORCE J, J_B4; dòng `QP fallback: a/b phương án` của `candidates.py`, chỉ ở log, không lưu DB). "
              f"{n} lần sinh phương án; {bad}/{tot} = **{pct(bad / tot if tot else None)}** phương án có nghiệm nhanh vi phạm trần ngành g_max nên "
              "được giải lại bằng QP. Mỗi mốc có thể sinh phương án nhiều lần (cổng + hỏi lại) nên đây là tỷ lệ theo lần gọi, không phải theo mốc.\n")


def sec_jev(conn, runs, regimes, out, md):
    md.append("## 4. Lỗi của Jev\n")
    pairs = [("R_shadow", "SHADOW B3"), ("R_B4_shadow", "SHADOW B4"), ("J", "ENFORCE B3"), ("J_B4", "ENFORCE B4")]
    dec = pd.concat([q(conn, "SELECT run_id, judge_status, source FROM dss.decisions WHERE run_id = ?", [runs[s]["run_id"]]) for s, _ in pairs])
    md.append("### 4.1 Phân bố trạng thái quyết định (`dss.decisions`)\n")
    md.append("SHADOW: Jev được hỏi nhưng quyết định luôn do hệ luật (nguồn RULES); `judge_status` là phán quyết Judge nếu cho áp dụng. "
              "ENFORCE: PASS → nguồn JEV; INCONCLUSIVE/JEV_UNAVAILABLE/BLOCKED → hệ luật.\n")
    st = EA.status_table(dec)
    md.append(table(st.set_index("run_id")))
    recs = {s: load_records(conn, runs[s]["run_id"]) for s, _ in pairs}
    md.append("\nHỏi lại (Q_PORTFOLIO thu hẹp theo Q_VIEW_TRUST ≤ θ_lo) và BLOCKED/UNAVAILABLE theo bản ghi `dss.jev_eval` (SHADOW luôn hỏi lại mọi mốc theo A51 nên 'hỏi lại' = số mốc; ENFORCE chỉ hỏi lại khi Q_VIEW_TRUST ≤ θ_lo):\n")
    rr = [{"chiến lược": s, "run_id": runs[s]["run_id"], "n_moc": len(r),
           "hỏi lại": sum(1 for x in r if x.get("reask")), "BLOCKED": sum(1 for x in r if x["status"] == "BLOCKED"),
           "JEV_UNAVAILABLE": sum(1 for x in r if x["status"] == "JEV_UNAVAILABLE"),
           "INCONCLUSIVE": sum(1 for x in r if x["status"] == "INCONCLUSIVE")} for s, r in recs.items()]
    md.append(table(pd.DataFrame(rr).set_index("chiến lược")))
    md.append("\n### 4.2 Ca lỗi vận hành thật: mất mạng ở lần ENFORCE đầu\n")
    calls = q(conn, "SELECT run_id, status, cache_hit FROM dss.jev_calls WHERE run_id LIKE 'jevE_%' OR run_id LIKE 'jevS_20%'")
    ct = EA.call_status(calls)
    md.append("`dss.jev_calls` theo run (run_id `*_neterr` = lần ENFORCE đầu bị mất mạng từ 11:41 ngày 2026-11-19, orchestrator đổi tên để giữ vết "
              "và chi phí; nguồn: PROGRESS.md mục Task p7):\n")
    md.append(table(ct.set_index("run_id")))
    ne = ct[ct.run_id.str.endswith("_neterr") & (ct.status == "JEV_UNAVAILABLE")].groupby("run_id").so_loi_goi.sum()
    if len(ne):
        md.append("\n" + "; ".join(f"`{k}`: {int(v)} lời gọi JEV_UNAVAILABLE" for k, v in ne.items()) +
                  ". Đúng bất biến: lỗi Jev → JEV_UNAVAILABLE → quyết định hệ luật (không coi là xác suất 0, không tạo tỷ trọng). Hệ quả: "
                  "kết quả lần đó phản ánh hệ luật chứ không phải DSS-Jev nên bị loại, chạy lại và dùng run `jevE_20261114_*` "
                  "(0 request thất bại). 76 câu trả lời thật đã thu được vẫn được dùng lại qua cache `state_hash`.\n")
    md.append("### 4.3 Phương án Jev chọn theo chế độ thị trường (Q_PORTFOLIO, SHADOW — hỏi mọi mốc)\n")
    for s, lab in pairs[:2]:
        m = EA.choice_by_regime(recs[s], regimes)
        md.append(f"**{lab}** (run `{runs[s]['run_id']}`; cột = xu hướng VN30 60 phiên, giả định mục 1):\n")
        md.append(table(m) if len(m) else "(không có dữ liệu)")
        rule_m = pd.crosstab(pd.Series([r["rule_portfolio"] for r in recs[s]], name="hệ luật"),
                             pd.Series([regimes.loc[pd.Timestamp(r["date"]), "trend"] for r in recs[s]], name="trend"))
        md.append("\nĐối chiếu — phương án hệ luật (`rule_portfolio`) cùng mốc:\n")
        md.append(table(rule_m.reindex(columns=[c for c in EA.TREND_ORDER if c in rule_m.columns])))
        md.append("")
    md.append("### 4.4 Mốc Jev lệch hệ luật và kết quả ex-post (ΔU = U[Jev] − U[hệ luật], U theo A50)\n")
    dv = []
    for s, lab in pairs:
        for actual in (False, True):
            if actual and s.endswith("shadow"):
                continue
            df, _ = EA.divergences(recs[s], actual)
            for part, d in (("toàn kỳ", df), ("ngoài mẫu 2022–nay", df[~df.in_sample.astype(bool)] if len(df) else df)):
                x = d.dU
                dv.append({"chiến lược": s, "run_id": runs[s]["run_id"], "lựa chọn": "quyết định thật" if actual else "thô (Q_ACTION/Q_PORTFOLIO)",
                           "giai đoạn": part, "mốc lệch": len(d), "Jev thắng": int((x > 0).sum()), "Jev thua": int((x < 0).sum()),
                           "ΔU trung bình": num(x.mean() if len(x) else np.nan, 4), "ΔU tổng": num(x.sum() if len(x) else np.nan, 3),
                           "ΔU tổng bỏ mốc thua nặng nhất": num(x.sum() - x.min() if len(x) else np.nan, 3)})
    md.append(table(pd.DataFrame(dv).set_index("chiến lược")))
    md.append("\nSHADOW: Jev được hỏi mọi mốc nên 'lựa chọn thô' là phương án Jev sẽ chọn nếu không có Judge; ENFORCE 'quyết định thật' chỉ gồm mốc PASS "
              "mà phương án khác hệ luật. Mốc 2018-01-02 là mốc đầu (danh mục rỗng; HOLD = giữ tiền mặt) và là mốc thua nặng nhất, kéo ΔU tổng; "
              "cột cuối cho thấy tổng khi bỏ mốc thua nặng nhất.\n")
    md.append("Ví dụ các mốc thua nặng nhất (lựa chọn thô, SHADOW B3):\n")
    df, _ = EA.divergences(recs["R_shadow"], False)
    md.append(table(df.sort_values("dU").head(5).set_index("date")[["jev", "rules", "status", "dU"]].assign(dU=lambda d: d.dU.map(lambda v: num(v, 4)))))
    md.append("\n### 4.5 Quá tự tin (ECE, biểu đồ tin cậy) và Q_RISK so với biến động thực hiện\n")
    md.append("Dùng lại `app/backtest/jev_eval.jev_metrics` (ECE gộp Q_PORTFOLIO + Q_ACTION; bin đều 10 khoảng). 'Ngoài mẫu' = mốc không thuộc tập hiệu chỉnh θ (≥ 2022, có purge H phiên).\n")
    cal_rows, fig, axs = [], *plt.subplots(1, 2, figsize=(10, 4))
    for s, lab in pairs:
        for part, rr_ in (("toàn kỳ", recs[s]), ("ngoài mẫu", [x for x in recs[s] if not x["in_sample"]])):
            c = EA.calibration(rr_)
            cal_rows.append({"chiến lược": s, "run_id": runs[s]["run_id"], "giai đoạn": part, "n_moc": c["n_moc"], "n có câu trả lời": c["n_answered"],
                             "ECE": num(c["ece"]), "Brier": num(c["brier"]), "top-1 portfolio": pct(c["top1_portfolio"]),
                             "Spearman Q_RISK–vol": num(c["q_risk_spearman"]), "n Q_RISK": c["n_q_risk"]})
            if part == "ngoài mẫu" and c["bins"]:
                b = np.array(c["bins"])
                axs[0].plot(b[:, 0], b[:, 1], "o-", label=f"{s} ({int(b[:, 2].sum())})")
    axs[0].plot([0, 1], [0, 1], "k--")
    axs[0].set(xlabel="độ tin cậy Jev", ylabel="tỷ lệ đúng", title="Độ tin cậy Q_PORTFOLIO (ngoài mẫu)")
    axs[0].legend()
    md.append(table(pd.DataFrame(cal_rows).set_index("chiến lược")))
    rk = pd.concat([EA.qrisk_by_vol(recs[s]).assign(chiến_lược=s) for s in ("R_shadow", "R_B4_shadow")])
    for s in ("R_shadow", "R_B4_shadow"):
        t = EA.qrisk_by_vol(recs[s])
        if len(t):
            axs[1].plot(t.vol_tb, t.q_risk_tb, "o-", label=s)
    axs[1].set(xlabel="biến động thực hiện VN30 (tercile)", ylabel="Q_RISK trung bình", title="Q_RISK theo biến động thực hiện")
    axs[1].legend()
    f = _save(fig, out, "err_jev_reliability.png")
    md.append("\nQ_RISK trung bình theo tercile biến động thực hiện (toàn kỳ, SHADOW):\n")
    md.append(table(rk.reset_index(names="tercile").set_index("chiến_lược").rename_axis("chiến lược"), {"q_risk_tb": num, "vol_tb": pct}))
    md.append(f"\nHình: `{f}`.\n")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sw = st.assign(k=st.judge_status + "/" + st.source).pivot_table(index="run_id", columns="k", values="so_moc", fill_value=0)
    sw.plot.barh(stacked=True, ax=ax)
    ax.set_title("Trạng thái quyết định theo run")
    f = _save(fig, out, "err_jev_status.png")
    md.append(f"Hình: `{f}`.\n")


ERR_TABLE = [
    ("Đo lường #1: `forecast_quality` tính cả mã không giữ view (q = 0, σ̂ = ∞)", "chấm cả mã bị loại bởi S_i ≤ 0", "hit rate 21% vô nghĩa, độ phủ 90% thổi lên 94,7% (chỉ số, không ảnh hưởng NAV)",
     "chỉ chấm view giữ, thêm `kept_rate`", "tests/test_backtest.py::test_forecast_quality_scores_only_kept_views", "PROGRESS.md, Task Phase 4–5 (2026-11-14)"),
    ("Đo lường #2: độ trễ khuyến nghị gộp thời gian huấn luyện lại", "đo cả `fit` trong `latency`", "p95 B3 = 21,7 s (sai)", "chỉ đo `predict` + quyết định",
     "PROGRESS.md ghi 'sửa + test hồi quy' nhưng không nêu tên test; chưa xác minh được test cụ thể", "PROGRESS.md, Task Phase 4–5"),
    ("E3 #1: ENFORCE 2018–2021 dùng θ hiệu chỉnh từ nhãn ex-post cùng giai đoạn", "θ nhìn dữ liệu sau t; `verdict_lines` vẫn kết luận hơn/kém cho 'trong mẫu'",
     "vi phạm bất biến 'chỉ dùng ≤ t' (mức vừa)", "chỉ OOS có kết luận Sharpe; chỉ số tiêu đề lấy từ `oos`", "tests/attack/test_p6e3_metrics.py::test_verdict_lines_concludes_superiority_on_periods_where_theta_saw_the_data", "reports/p6-e3-redteam.md, p6-e3-blueteam.md"),
    ("E3 #2: phân loại câu trả lời chính/hỏi lại theo khoá `Q_ACTION`", "tin khoá do phía ngoài trả về", "câu hỏi lại ghi đè câu trả lời chính → top-1/Brier/ECE/lưới θ sai (vừa)",
     "theo thứ tự lời gọi OK trong mốc", "tests/attack/test_p6e3_records.py::test_reask_answer_with_extra_q_action_key_is_recorded_as_main", "như trên"),
    ("E3 #3: `jev_metrics` crash ở mốc BLOCKED có U", "`max()` trên dãy rỗng", "hỏng bước lưu chỉ số sau khi đã tốn tiền gọi Jev (vừa)", "`labeled` chỉ gồm mốc có phương án passed",
     "tests/attack/test_p6e3_metrics.py::test_jev_metrics_crashes_on_labeled_moc_without_feasible_candidate", "như trên"),
    ("E3 #4: Brier loại mốc Jev chọn sai", "tập lớp = khoá `probabilities` (Jev chỉ trả xác suất cho lựa chọn của nó)", "Brier = 0 dù top-1 50% (vừa)", "tập lớp = phương án khả thi ∪ khoá xác suất ∪ nhãn",
     "tests/attack/test_p6e3_metrics.py::test_brier_ignores_wrong_predictions_when_probabilities_only_cover_choice", "như trên"),
    ("E3 #5: nhãn mốc cuối trong mẫu dùng giá sau CAL_END", "thiếu purge H phiên", "tập hiệu chỉnh chồng ngoài mẫu (thấp)", "mốc t ≤ CAL_END nhưng t+H > CAL_END → `in_sample = False`",
     "tests/attack/test_p6e3_records.py::test_in_sample_labels_use_prices_after_cal_end", "như trên"),
    ("E3 #6: `simulate_decision` suy tập hỏi lại từ khoá `probabilities`", "Jev bỏ lớp xác suất 0", "mô phỏng JEV_UNAVAILABLE trong khi Judge thật PASS (thấp)", "bỏ `reask_set`, dùng `reask` đã lưu",
     "tests/attack/test_p6e3_metrics.py::test_simulate_decision_diverges_from_live_judge_when_reask_probabilities_partial", "như trên"),
    ("E3 #7: mốc BLOCKED mô phỏng thành JEV_UNAVAILABLE", "không xét `status == BLOCKED`", "rate_BLOCKED mô phỏng luôn 0 (thấp)", "trả BLOCKED khi status BLOCKED",
     "tests/attack/test_p6e3_metrics.py::test_simulate_decision_reports_blocked_moc_as_jev_unavailable", "như trên"),
    ("E3 #8: ECE = 0 với xác suất âm", "bin âm bị bỏ nhưng vẫn ở mẫu số", "ECE 'hoàn hảo' khi mọi dự đoán sai (thấp)", "`_conf` loại độ tin cậy ngoài [0, 1] / không hữu hạn",
     "tests/attack/test_p6e3_metrics.py::test_ece_reports_perfect_calibration_for_out_of_range_probabilities", "như trên"),
    ("E3 #9: `CappedClient` cho N+1 request trả tiền", "gọi client rồi mới so trần", "vượt trần 1 request (thấp)", "kiểm trần trước khi gọi; trúng cache vẫn cho qua",
     "tests/attack/test_p6e3_records.py::test_capped_client_lets_one_paid_request_past_the_cap", "như trên"),
    ("E3 #10: mã cổ phiếu lọt vào state ẩn danh qua `sector_weights`", "ngành NULL được gán bằng chính mã", "lộ danh tính mã cho Jev (thấp; DB thật đủ ngành)", "`build_state(anonymous=True)` gộp khoá là mã vào 'Khác'",
     "tests/attack/test_p6e3_records.py::test_anonymous_state_leaks_ticker_through_sector_fallback", "như trên"),
    ("D08: `var95_hist` của HOLD = NaN khi `hist_returns` có NaN", "`candidates.py:57` lấy trung bình trên dãy rỗng", "chỉ lộ khi gọi trực tiếp; đường production đã `dropna()` (thấp)",
     "orchestrator vá: bỏ phiên có NaN ở mã đang giữ; chỉ rẽ nhánh khi có NaN", "tests/test_edge_cases.py::test_D08_nan_prices_in_hist_returns_do_not_poison_metrics", "reports/p7-edge-tester.md; PROGRESS.md Task p7"),
    ("Hồi quy độ chính xác QP do cache (p7-perf)", "bài QP cache dạng DPP + warm start của cvxpy 1.9 kém chính xác ở bài suy biến (32 cảnh báo 'may be inaccurate')",
     "chạy chung nhiều file test thì fast vs cvxpy lệch tối đa 1,6e-4 > 1e-8 (2 test đỏ)", "`warm_start=False`; trạng thái ≠ optimal → giải lại bằng bài dựng mới (`_solve_fresh`); sau vá lệch 2,68e-9, CLA 3,27e-10",
     "tests/test_cla.py::test_cla_matches_cvxpy_20_problems; tests/test_fast_path.py::test_fast_long_only_matches_cvxpy_and_cla_1000; tests/test_perf.py", "PROGRESS.md Task p7; reports/perf_report.md"),
    ("Mất mạng ở ENFORCE lần 1 (vận hành)", "ENOTFOUND/ConnectError từ 11:41 ngày 2026-11-19", "J: 76 request thật + 60 JEV_UNAVAILABLE; J_B4: 108 JEV_UNAVAILABLE → hệ luật; calibration_report/metrics.xlsx sinh từ số này không dùng được",
     "đổi run_id thành `jevE_20261114_{J,J_B4}_neterr`, chạy lại ENFORCE (trần 850 request)", "không có test riêng (sự cố hạ tầng); hành vi JEV_UNAVAILABLE → hệ luật đã có test: tests/test_edge_cases.py (nhóm J01)", "PROGRESS.md Task p7"),
    ("run_id ghi cứng ở `experiments.py` (`SOURCES`) và `run_stats.py` (`RUNS`, `EXP_RUN`)", "tích hợp `make all` bỏ sót run mới", "stats/experiments tính trên run cũ",
     "mặc định lấy run mới nhất, cho ghi đè (`resolve_sources`, `latest_run`) — có trong cây làm việc, chưa commit", "tests/test_experiments.py::test_resolve_sources_latest_and_override; ::test_latest_run_missing_raises", "PROGRESS.md Task p7; app/backtest/experiments.py"),
]

OTHER_ROUNDS = [
    ("p2-core (lõi quyết định, Jev client)", "15 lỗi red-team (5 cao): JSON lồng sâu → RecursionError; số nguyên khổng lồ/NaN/inf trong câu trả lời; `check_weights` bỏ NaN; chi phí sai schema không tính ngân sách",
     "bắt `RecursionError`; `_num` chỉ nhận số hữu hạn; vectơ không hữu hạn → R04; đọc `usage.cost` trước validate; khoá `_budget_lock`; cờ `_failed` ở `engine.write`", "tests/attack/test_p2core_*.py", "reports/p2-core-redteam.md, p2-core-blueteam.md"),
    ("p2-core-c (phiên quyết định, migration)", "8 lỗi (2 cao): chạy lại cùng `run_id` xoá mọi ngày trước; `usage.cost` không đọc được → gọi không giới hạn; A17/A18 xung đột test cũ",
     "DELETE lọc theo ngày; COST_UNKNOWN dừng gọi tiếp; từ chối chạy lại khi có `approvals`; migration 002 dừng nếu bảng có dữ liệu; HOLD tổng ≤ 1 + tol (vòng 2)", "tests/attack/test_p2corec_*.py", "reports/p2-core-c-redteam.md, p2-core-c-blueteam.md"),
    ("p6-ui (giao diện)", "10 lỗi (0 cao): traceback khi thiếu dữ liệu/DB chưa migrate, khuyến nghị cũ còn hiện sau đổi thiết lập, số en-US trong thông điệp lõi",
     "`common.guard`, `market_info.tradable`, so `setup` của khuyến nghị, `fmt_msg`", "tests/attack/test_p6ui_*.py", "reports/p6-ui-redteam.md, p6-ui-blueteam.md"),
    ("p7-retrain (huấn luyện lại tự động)", "11 lỗi red-team (3 cao: unpickle đường dẫn ngoài `models_dir`, không kiểm băm artifact, champion chấm bằng dữ liệu > as_of); 16 test đỏ",
     "chỉ unpickle file trong `models_dir` + kiểm SHA-256 lưu trong registry; bỏ champion có data_cutoff > as_of; chấm champion/challenger cùng tập ngoài mẫu; NaN không thăng cấp; rollback/gọi lặp/CLI",
     "tests/attack/test_p7retrain_*.py", "reports/p7-retrain-redteam.md, p7-retrain-blueteam.md"),
]

LIMITS = """## 6. Hạn chế còn lại và đề xuất cải tiến

Mỗi dòng ghi nguồn; số do script này tính nằm ở các mục 1–4.

1. **Kỹ năng dự báo xấp xỉ 0** (mục 1.1: hit ≈ 50%, IC ≈ 0 ở cả B3 và B4). Hai test nhiễu trắng `tests/test_nets_independent.py::test_white_noise_kept_fraction_not_above_chance` (2 tham số) còn đỏ, là hạn chế đã biết (reports/p6-ui-blueteam.md, PROGRESS.md Task p7): bộ lọc S_i > 0 giữ ~56% mã nhiễu trắng (reports/p5-nets-review.md, vấn đề 2). Đề xuất (chưa làm, cần người dùng quyết): ngưỡng S_i > margin hoặc kiểm định ý nghĩa; mẫu S_i/ω chỉ ~10% cuối với nhãn H phiên chồng lấn.
2. **Jev quá tự tin**: ECE 0,34–0,41 (mục 4.5) trong khi top-1 portfolio ngoài mẫu chỉ 35–38% (ngẫu nhiên 20%, PROGRESS.md Task p7); Jev gần như luôn chọn MIN_VAR (mục 4.3) nên không phân biệt được chế độ thị trường; INCONCLUSIVE > 50% ở SHADOW nên ràng buộc ≤ 25% không thoả ở ô θ nào (reports/calibration_report.md). Đề xuất: hiệu chỉnh xác suất (nhiệt độ/isotonic) trước khi so ngưỡng; kiểm định cặp J–R (stamp 20261119, sau sửa rò rỉ vốn hoá A60): ngoài mẫu J vs R Δ Sharpe +0,180 (0,680 vs 0,500), p bootstrap 0,187; J_B4 vs R_B4 +0,025, p 0,635; toàn kỳ J vs R p 0,137 — không có ý nghĩa 5% (reports/stats_report.md). Hệ luật chọn HOLD ở 34/111 mốc (B3) trong khi Jev chọn MIN_VAR gần như mọi mốc ⇒ phần chênh J–R chủ yếu do thay HOLD bằng MIN_VAR (mục 4.3).
3. **Ngành chỉ có 1 mã vẫn lộ danh tính trong state ẩn danh** (vd. 'Công nghệ Thông tin'; reports/p6-e3-redteam.md, p6-e3-blueteam.md: không vá, không có test). Đề xuất: gộp ngành có < 2 mã vào 'Khác' trong `build_state(anonymous=True)` và thêm test.
4. **Mẫu nhỏ**: 111 mốc/chiến lược (H = 20), ngoài mẫu 2022–nay chỉ ~61 mốc/chiến lược; các chia theo năm/chế độ/mã ở mục 1 có ô vài chục quan sát, nên chênh lệch nhỏ không có ý nghĩa thống kê. Đề xuất: báo khoảng tin cậy bootstrap khi chia nhóm.
5. **Số liệu một seed, một cấu hình** (experiments_report.md E1 review: kết luận Ω = τΣ_ii chỉ đúng cho cấu hình này); hồ sơ λ và các ngưỡng luật là giả định (docs/ASSUMPTIONS.md).
6. **Xấp xỉ trong mục 2** (tỷ trọng đích không trôi, bỏ phí/lô/tiền mặt) và **chế độ thị trường là giả định** (mục 1). Đề xuất: lưu tỷ trọng thực hiện hằng ngày trong backtest để quy đóng góp chính xác.
7. **Các nhận xét reviewer chưa rõ đã xử lý** (reports/p4-backtest-review.md): khớp lệnh tại đóng cửa t_k (lạc quan), phí lần mua đầu không vào lợi suất, TE/IR so adj_close với VN30 giá thuần, thiên lệch sống sót (A32). `reports/p5-nets-review.md`: tất định chỉ trên cùng máy, Hypernet chỉ thích nghi mức head.
8. **Chưa vá**: `engine._lock` ↔ `_budget_lock` có thể khoá chết (reports/p2-core-c-redteam.md, 'chưa xác minh'); `git_commit()` subprocess ~15 ms và đọc YAML lặp ~17 ms (reports/perf_report.md; PROGRESS.md Task p7).
"""


def sec_errors(md):
    md.append("## 5. Lỗi đã gặp trong dự án và cách khắc phục\n")
    md.append("Chép từ các báo cáo nêu ở cột nguồn; không số nào do script tính. Tên test là nguyên văn trong nguồn (đường dẫn kiểm bằng cách mở file).\n")
    md.append("### 5.1 Lỗi đo lường, E3, ca góc, hồi quy, vận hành\n")
    md.append("| lỗi | nguyên nhân | ảnh hưởng | khắc phục | test hồi quy | nguồn |\n|---|---|---|---|---|---|\n")
    for r in ERR_TABLE:
        md.append("| " + " | ".join(r) + " |\n")
    md.append("\n### 5.2 Các vòng red/blue khác (tóm tắt theo vòng)\n")
    md.append("| vòng | lỗi | khắc phục | test | nguồn |\n|---|---|---|---|---|\n")
    for r in OTHER_ROUNDS:
        md.append("| " + " | ".join(r) + " |\n")
    md.append("\n")


def build(conn, out, qp_log):
    rows = R.latest_runs(conn, "all")
    runs = {r["strategy"]: r for r in rows}
    prices = repository.load_panel("2100-01-01", conn=conn)
    vn30 = repository.load_index("2100-01-01", conn=conn)["VN30"]
    sectors = repository.load_sectors(conn).to_dict()
    md = ["# Báo cáo phân tích lỗi và giải pháp khắc phục\n",
          f"Sinh tự động từ DuckDB `data/dss_vn30.duckdb` (chỉ đọc) bởi `scripts/run_error_analysis.py`; tái hiện: `{CMD}`. " +
          "Không gọi Jev. Mỗi bảng ghi run_id nguồn. Số lấy từ lần chạy mới nhất mỗi chiến lược (`app.backtest.report.latest_runs`):\n",
          "| chiến lược | run_id |\n|---|---|\n" + "".join(f"| {s} | `{runs[s]['run_id']}` |\n" for s in
                                                          ("B0", "B1", "B2", "B3", "B4", "B5", "R", "R_B4", "R_shadow", "R_B4_shadow", "J", "J_B4") if s in runs),
          "\nGhi chú: các run ENFORCE bị mất mạng được đổi tên `jevE_20261114_{J,J_B4}_neterr` (mục 4.2) và không dùng làm nguồn. Số MOCK không được dùng.\n"]
    frames = sec_forecast(conn, runs, prices, vn30, out, md)
    regimes = EA.regime_labels(vn30, prices.index)
    sec_drawdown(conn, runs, prices, sectors, out, md)
    sec_rules(conn, runs, out, md)
    sec_qp(qp_log, md)
    sec_jev(conn, runs, regimes, out, md)
    sec_errors(md)
    md.append(LIMITS)
    return "".join(x if x.endswith("\n") else x + "\n" for x in md), frames


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=None)
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--qp-log", default=str(ROOT / "runs" / "jev_backtest_p7_enforce2.log"))
    a = ap.parse_args(argv)
    conn = engine.get_conn(a.db, read_only=True)
    text, _ = build(conn, a.out, a.qp_log)
    (Path(a.out) / "error_analysis.md").write_text(text, encoding="utf-8")
    print(f"đã ghi {Path(a.out) / 'error_analysis.md'}")


if __name__ == "__main__":
    sys.exit(main())
