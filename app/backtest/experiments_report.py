"""Báo cáo tự sinh của thực nghiệm: `reports/experiments_report.md`, các sheet `exp_*` thêm vào
`reports/tables/metrics.xlsx` (giữ sheet cũ) và `reports/figures/exp_*.png`. Mọi số lấy từ kết quả `run_experiments`;
phần "Đọc kết quả" chỉ nêu các so sánh tính trực tiếp từ bảng.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from app.backtest import experiments as E
from app.backtest.report import PCT
from app.config import ROOT, load_settings

LABEL = {"ann_return": "Lợi suất năm", "ann_vol": "Biến động", "sharpe": "Sharpe", "sortino": "Sortino", "calmar": "Calmar",
         "mdd": "MDD", "cvar95": "CVaR95", "turnover_annual": "Turnover/năm", "cost_pct_initial": "Chi phí/NAV đầu"}
PCT_KEYS = PCT | {"ann_return", "ann_vol", "mdd", "cvar95", "turnover_annual", "cost_pct_initial"}
FACTOR_NAME = {"tau": "τ", "profile": "hồ sơ λ", "w_max": "w_max", "g_max": "g_max", "fee": "phí", "s_min": "S_min", "omega": "nguồn Ω"}
ORDER = ["B0", "B1", "B2", "B3", "B5", "R", "B4", "R_B4"]


def _f(k, v):
    if v is None or pd.isna(v):
        return "–"
    return f"{v:.2%}" if k in PCT_KEYS else f"{v:.3f}"


def _md(df, fmt=None, index_name=""):
    cols = list(df.columns)
    out = f"| {index_name} | " + " | ".join(str(c) for c in cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    for i, r in df.iterrows():
        out += f"| {i} | " + " | ".join((fmt(c, r[c]) if fmt else str(r[c])) for c in cols) + " |\n"
    return out


def _levels():
    """[(nhãn, id ô)] theo từng yếu tố của lưới, giữ thứ tự khai báo (mức gốc → ô 'base')."""
    return [(f"{FACTOR_NAME[f]} = {v}", E.cell_id(f, v)) for f, vals in E.GRID.items() for v in vals]


def _ablation_rows():
    return [(f"{FACTOR_NAME[f]} = {v}" if f != "g_max" else "bỏ ràng buộc ngành (g_max = 1)", E.cell_id(f, v)) for f, v in E.ABLATION]


def cell_table(res, rows, key):
    """Bảng chỉ số `key` theo (hàng ô, chiến lược)."""
    cm = res["cell_metrics"]
    return pd.DataFrame({s: [cm[c][s][key] if c in cm else None for _, c in rows] for s in E.STRATS}, index=[n for n, _ in rows])


def reading(res):
    """Các nhận xét kiểm chứng được trực tiếp từ bảng (không suy diễn nguyên nhân)."""
    top = max(res["fidelity"].values())
    out = [f"- Replay cấu hình gốc tái tạo NAV bốn chiến lược gốc với sai số tương đối lớn nhất {top:.1e} (ngưỡng {E.TOL:.0e}): "
           + "các ô lưới khác nhau chỉ ở tham số đang đổi."]
    pm = res.get("periods")
    if pm is not None:
        for p in pm.index.get_level_values("period").unique():
            sh = pm.loc[p, "sharpe"].dropna().sort_values(ascending=False)
            out.append(f"- {p}: Sharpe cao nhất {sh.index[0]} ({sh.iloc[0]:.2f}), thấp nhất {sh.index[-1]} ({sh.iloc[-1]:.2f}); "
                       f"MDD lớn nhất {pm.loc[p, 'mdd'].idxmax()} ({pm.loc[p, 'mdd'].max():.1%}).")
    cm = res["cell_metrics"]
    sens = [c for _, c in _levels() if c in cm]
    if len(sens) > 1:
        sh = cell_table(res, [(c, c) for c in dict.fromkeys(sens)], "sharpe")
        out.append(f"- Độ nhạy (Sharpe qua {len(sh)} ô lưới): " + "; ".join(
            f"{s} từ {sh[s].min():.2f} đến {sh[s].max():.2f}" for s in E.STRATS) + ".")
        out.append(f"- R_B4 có Sharpe cao hơn R ở {int((sh['R_B4'] > sh['R']).sum())}/{len(sh)} ô; B4 cao hơn B3 ở "
                   f"{int((sh['B4'] > sh['B3']).sum())}/{len(sh)} ô; R cao hơn B3 ở {int((sh['R'] > sh['B3']).sum())}/{len(sh)} ô; "
                   f"R_B4 cao hơn B4 ở {int((sh['R_B4'] > sh['B4']).sum())}/{len(sh)} ô.")
    ab = [c for _, c in _ablation_rows() if c in cm]
    if ab:
        base = cm["base"]
        out.append("- Ablation (Δ Sharpe so với ô gốc, B3 / R / B4 / R_B4): " + "; ".join(
            f"{n}: " + " / ".join(f"{cm[c][s]['sharpe'] - base[s]['sharpe']:+.3f}" for s in E.STRATS) for n, c in _ablation_rows() if c in cm) + ".")
        k = res["kept"]
        out.append("- Số view giữ trung bình mỗi mốc (B3 / B4) theo S_min: " + "; ".join(
            f"{sm}: {v['B3']:.1f} / {v['B4']:.1f}" for sm, v in k.items()) + ".")
    tp = res.get("topsis")
    if tp is not None:
        r = tp["toàn kỳ"].sort_values(ascending=False)
        out.append("- TOPSIS toàn kỳ (trọng số bằng nhau): " + " > ".join(f"{s} ({v:.3f})" for s, v in r.items()) + ".")
        out.append("- Thứ hạng TOPSIS theo giai đoạn đổi nhiều (xem bảng): kết luận 'chiến lược tốt nhất' phụ thuộc giai đoạn và bộ tiêu chí.")
    return "\n".join(out)


def minvar_table(res):
    """Bảng markdown ablation MIN_VAR cạnh R, R_B4 (R/R_B4 không có cột đếm → '–')."""
    mv, full = res["minvar"], res["full"]
    cnt = ["n", "min_var", "rules_fallback", "rule_hold", "switched"]
    rows = {k: {**{c: m[c] for c in ("ann_return", "ann_vol", "sharpe", "mdd")}, **mv["counts"][k]} for k, m in mv["metrics"].items()}
    rows.update({s: {c: full.loc[s, c] for c in ("ann_return", "ann_vol", "sharpe", "mdd")} for s in ("R", "R_B4")})
    t = pd.DataFrame(rows).T[["ann_return", "ann_vol", "sharpe", "mdd", *cnt]]
    t = t.rename(columns={**LABEL, "n": "số mốc", "min_var": "mốc MIN_VAR", "rules_fallback": "mốc rơi về hệ luật",
                          "rule_hold": "mốc hệ luật chọn HOLD", "switched": "HOLD → MIN_VAR"})
    inv = {v: k for k, v in LABEL.items()}
    md = _md(t, lambda k, v: _f(inv[k], v) if k in inv else ("–" if pd.isna(v) else f"{int(v)}"), "Chiến lược")
    return md + minvar_note(mv)


def minvar_note(mv):
    """Ghi chú khi biến thể HOLD→MIN_VAR chọn MIN_VAR ở mọi mốc: khi đó NAV trùng MV_ALWAYS là đúng (hệ luật chỉ chọn MIN_VAR hoặc HOLD),
    không phải lỗi; 'mốc rơi về hệ luật' ở biến thể này là các mốc hệ luật vốn đã chọn MIN_VAR."""
    out = []
    for k, c in mv["counts"].items():
        if k.startswith("R_HOLD2MV") and c.get("n") and c.get("min_var") == c.get("n"):
            out.append(f"{k} chọn MIN_VAR ở cả {int(c['n'])}/{int(c['n'])} mốc ({int(c.get('rules_fallback', 0))} mốc hệ luật tự chọn "
                       f"MIN_VAR + {int(c.get('switched', 0))} mốc HOLD đổi sang MIN_VAR) nên NAV trùng MV_ALWAYS cùng mô hình — đúng theo "
                       "định nghĩa, không phải lỗi.")
    return ("\n\n" + " ".join(out) + "\n") if out else ""


def _pct_band(b):
    """Band dạng % giữ một chữ số thập phân khi cần (7,5% không bị làm tròn thành 8%)."""
    return f"{100 * b:.1f}".rstrip("0").rstrip(".").replace(".", ",") + "%"


def _universe_sentence():
    """Câu ghi chú rổ VN30 theo `backtest.universe` thực dùng khi replay (settings, có ghi đè DSS_UNIVERSE)."""
    u = load_settings()["backtest"].get("universe", "current")
    return ("A63: rổ VN30 theo từng thời kỳ (giảm thiên lệch sống sót A32)" if u == "historical"
            else "A32: rổ VN30 hiện hành → thiên lệch sống sót")


def markdown(res):
    """Dựng báo cáo markdown của thực nghiệm từ kết quả `res`."""
    cm, md = res["cell_metrics"], []
    md.append(f"# Thực nghiệm Phase 6 — theo giai đoạn, độ nhạy, ablation, TOPSIS\n\nSinh tự động (`scripts/run_experiments.py`), "
              f"run_id `{res['run_id']}`, seed mô hình gốc {res['seed']} (replay không có thành phần ngẫu nhiên). "
              f"View lấy từ `model.views` của `{res['sources']['B3']}` (B3) và `{res['sources']['B4']}` (B4): **không huấn luyện lại "
              "mạng, không gọi Jev** (R, R_B4 chạy `jev.mode = OFF`). Cấu hình gốc: τ 0,025, hồ sơ Cân bằng (λ 3), w_max 20%, g_max 40%, "
              f"phí 0,25%, S_min 0, Ω theo mạng. r_f = 0 (A25). {_universe_sentence()}; A33 áp dụng cho IR "
              "(không báo ở đây).\n")
    if "periods" in res:
        pm = res["periods"]
        md.append("\n## 1. Chỉ số theo giai đoạn (NAV của hai run gốc, không chạy lại)\n\nMỗi giai đoạn tính trên các ngày của năm kèm "
                  "NAV phiên liền trước (A42); 2018: turnover/năm bỏ lần dựng danh mục đầu.\n")
        for p in pm.index.get_level_values("period").unique():
            md.append(f"\n### {p}\n\n" + _md(pm.loc[p].loc[[s for s in ORDER if s in pm.loc[p].index]].rename(columns=LABEL),
                                          lambda k, v: _f({v_: k_ for k_, v_ in LABEL.items()}[k], v), "Chiến lược"))
    if len(cm) > 1:
        sens = [(n, c) for n, c in _levels()]
        md.append("\n## 2. Độ nhạy một-yếu-tố-một-lúc (quanh cấu hình gốc)\n\nMỗi ô: một backtest đầy đủ 2018–nay với view replay. "
                  "'Hồ sơ λ' đổi cả λ lẫn g_max của hồ sơ (A43); hàng g_max đổi riêng g_max ở hồ sơ Cân bằng.\n")
        for key in ("sharpe", "ann_return", "mdd", "turnover_annual"):
            md.append(f"\n**{LABEL[key]}**\n\n" + _md(cell_table(res, sens, key), lambda k, v, key=key: _f(key, v), "Cấu hình"))
        md.append("\n![độ nhạy](figures/exp_sensitivity_heatmap.png)\n")
    ab = _ablation_rows()
    if any(c in cm for _, c in ab):
        md.append("\n## 3. Ablation\n\nGốc = ô 'base'. Bỏ hypernet = B3 so với B4; bỏ luật = B3 so với R (B4 so với R_B4). "
                  "Ω thay thế: Ω_i = τ·H·Var_i của chính mã đó (A41), nên mọi view giữ có tin cậy như prior.\n")
        rows = [("gốc", "base"), *ab]
        for key in ("sharpe", "ann_return", "mdd"):
            md.append(f"\n**{LABEL[key]}**\n\n" + _md(cell_table(res, rows, key), lambda k, v, key=key: _f(key, v), "Cấu hình"))
        k = res["kept"]
        md.append("\nSố view giữ trung bình mỗi mốc (tính trực tiếp từ view đã lưu):\n\n" + _md(
            pd.DataFrame(k).T.rename_axis("S_min").round(1), None, "S_min"))
        base = cm["base"]
        md.append("\nBỏ hypernet (B3 → B4) / bỏ luật (B3 → R, B4 → R_B4) trên ô gốc:\n\n" + _md(pd.DataFrame(
            {"Sharpe": [base[s]["sharpe"] for s in E.STRATS], "MDD": [base[s]["mdd"] for s in E.STRATS],
             "Biến động": [base[s]["ann_vol"] for s in E.STRATS]}, index=list(E.STRATS)),
            lambda k, v: _f({"Sharpe": "sharpe", "MDD": "mdd", "Biến động": "ann_vol"}[k], v), "Chiến lược"))
    if "topsis" in res:
        md.append("\n## 4. TOPSIS\n\nTiêu chí (đặc tả 2.7, có sẵn từ NAV): lợi suất năm, Sharpe, Sortino, Calmar (càng lớn càng tốt); MDD, "
                  "CVaR95, turnover/năm, chi phí (càng nhỏ càng tốt). Trọng số bằng nhau, chuẩn hoá vectơ (A44). Bốn tiêu chí lợi suất–rủi ro "
                  "tương quan mạnh nên thực chất chiếm trọng số lớn hơn ở nhóm đó. Giá trị C ∈ [0,1], cao hơn = tốt hơn.\n\n" +
                  _md(res["topsis"].loc[[s for s in ORDER if s in res["topsis"].index]].round(3), None, "Chiến lược"))
        md.append("\n![equity & drawdown](figures/exp_equity_drawdown.png)\n\n![tỷ trọng R_B4](figures/exp_weights_R_B4.png)\n")
    if "minvar" in res:
        md.append("\n## 5. Ablation MIN_VAR cố định (p8)\n\nMV_ALWAYS: mỗi mốc chọn MIN_VAR trong tập phương án đã qua luật cứng; MIN_VAR bị chặn → "
                  "hệ luật (cột 'mốc rơi về hệ luật'; ở R_HOLD2MV cột này gồm cả mọi mốc hệ luật chọn phương án khác HOLD, vốn giữ nguyên quyết định hệ luật). R_HOLD2MV: quyết định hệ luật, nhưng mốc hệ luật chọn HOLD thì thay bằng MIN_VAR (nếu khả thi). "
                  "Cài đặt: replay view đã lưu, đúng đường `run_backtest` ENFORCE (Judge, luật cứng lần cuối, lệnh lô 100, phí) với `MockJev` luôn "
                  "trả câu trả lời hợp lệ chọn MIN_VAR (tin cậy 1, không cảnh báo) — không gọi Jev thật, số này không phải đầu ra của LLM; "
                  "Judge chấp nhận như với câu trả lời thật. Kiểm định so với J, J_B4: `reports/stats_report.md`.\n\n" +
                  minvar_table(res))
    md.append("\n## Đọc kết quả (tính trực tiếp từ các bảng trên)\n\n" + reading(res) + "\n\n"
              "Hạn chế: bảng này không kèm kiểm định; kiểm định Ledoit–Wolf/bootstrap/PSR/DSR các cặp chính ở `reports/stats_report.md`, "
              "chênh lệch Sharpe nhỏ giữa các ô không nên đọc là khác biệt thật. Độ nhạy H ở `reports/horizon_report.md`; L, siêu tham số "
              "mạng và τ×λ chọn lồng nhau (≤ 2021 / ≥ 2022) ở `reports/hparam_report.md`. Phí chỉ đổi `fee_rate` (thuế bán giữ 0,1%). "
              "Độ nhạy chọn cấu hình tốt nhất trên cùng dữ liệu đánh giá sẽ lạc quan (chọn tham số trên mẫu kiểm tra): số ở đây dùng để "
              "xem độ ổn định, không để chọn cấu hình.\n")
    return "".join(md)


def figures(res, out):
    """Vẽ các hình thực nghiệm vào `out`."""
    out.mkdir(parents=True, exist_ok=True)
    nav = res["nav"][[s for s in ORDER if s in res["nav"].columns]]
    n100 = nav / nav.iloc[0] * 100
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for s in n100:
        ax[0].plot(n100.index, n100[s], label=s, lw=1.4 if s.startswith("R") else 0.9)
    ax[0].set_title("Equity (NAV = 100 ngày đầu)")
    ax[0].legend(ncol=4, fontsize=8)
    dd = n100 / n100.cummax() - 1
    for s in dd:
        ax[1].plot(dd.index, dd[s], lw=0.9)
    ax[1].set_title("Drawdown")
    fig.tight_layout()
    fig.savefig(out / "exp_equity_drawdown.png", dpi=110)
    plt.close(fig)
    if len(res["cell_metrics"]) > 1:
        rows = _levels() + _ablation_rows()
        rows = [r for r in rows if r[1] in res["cell_metrics"]]
        fig, ax = plt.subplots(1, 2, figsize=(11, 0.32 * len(rows) + 2))
        for a, (key, title) in zip(ax, (("sharpe", "Sharpe"), ("mdd", "MDD"))):
            t = cell_table(res, rows, key).astype(float)
            im = a.imshow(t.to_numpy(), aspect="auto", cmap="viridis" if key == "sharpe" else "viridis_r")
            a.set_xticks(range(len(t.columns)), t.columns)
            a.set_yticks(range(len(t)), t.index if a is ax[0] else [""] * len(t))
            for i in range(t.shape[0]):
                for j in range(t.shape[1]):
                    a.text(j, i, f"{t.iat[i, j]:.2f}" if key == "sharpe" else f"{t.iat[i, j]:.0%}", ha="center", va="center",
                           color="w", fontsize=7)
            a.set_title(title)
            fig.colorbar(im, ax=a, shrink=0.6)
        fig.tight_layout()
        fig.savefig(out / "exp_sensitivity_heatmap.png", dpi=110)
        plt.close(fig)
    w = pd.DataFrame({d: w_ for d, w_ in res["weights_R_B4"].items() if w_}).T.fillna(0.0)
    w = w.loc[:, w.mean().sort_values(ascending=False).index]
    top = w.iloc[:, :10].copy()
    top["Khác"] = w.iloc[:, 10:].sum(axis=1)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.stackplot(top.index, top.T.to_numpy(), labels=top.columns)
    ax.set_title("Tỷ trọng mục tiêu theo thời gian — R_B4 (10 mã lớn nhất theo tỷ trọng trung bình)")
    ax.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out / "exp_weights_R_B4.png", dpi=110)
    plt.close(fig)


def sheets(res):
    """Các sheet DataFrame để ghi vào workbook Excel."""
    out = {}
    if "periods" in res:
        out["exp_periods"] = res["periods"].reset_index()
        out["exp_topsis"] = res["topsis"].rename_axis("strategy").reset_index()
    cm = res["cell_metrics"]
    if len(cm) > 1:
        out["exp_cells"] = pd.DataFrame([{"cell": c, **{k: v for k, v in res["cells"][c].items()}, "strategy": s,
                                          **{k: m[k] for k in E.PERIOD_KEYS}} for c, met in cm.items() for s, m in met.items()])
    if "minvar" in res:
        out["exp_minvar"] = pd.DataFrame({k: {**m, **res["minvar"]["counts"][k]} for k, m in res["minvar"]["metrics"].items()}).T.rename_axis("strategy").reset_index()
    out["exp_runs"] = pd.DataFrame([{"run_id": res["run_id"], "seed": res["seed"], "source_B3": res["sources"]["B3"],
                                     "source_B4": res["sources"]["B4"], "max_rel_nav_diff": max(res["fidelity"].values())}])
    return out


def build(res, db=None, out=None):
    """Ghi .md, hình và sheet exp_* (giữ sheet cũ của metrics.xlsx); trả đường dẫn md."""
    out = Path(out) if out else ROOT / "reports"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    figures(res, out / "figures")
    md = out / "experiments_report.md"
    md.write_text(markdown(res), encoding="utf-8")
    xl = out / "tables" / "metrics.xlsx"
    new = sheets(res)
    if xl.exists():
        with pd.ExcelWriter(xl, engine="openpyxl", mode="a", if_sheet_exists="replace") as xw:
            for name, df in new.items():
                df.to_excel(xw, sheet_name=name, index=False)
    else:
        with pd.ExcelWriter(xl, engine="openpyxl") as xw:
            for name, df in new.items():
                df.to_excel(xw, sheet_name=name, index=False)
    return md


def band_markdown(res):
    """Báo cáo dải không giao dịch: bảng theo band × chiến lược × giai đoạn, band chọn trong mẫu, kiểm định ngoài mẫu."""
    keys = ("sharpe", "ann_return", "mdd", "turnover_annual", "cost_pct_initial")
    md = ["# Dải không giao dịch (no-trade band, A68)\n",
          (f"Replay view đã lưu (B3 `{res['sources']['B3']}`, B4 `{res['sources']['B4']}`), không huấn luyện lại, không gọi Jev; "
          "cấu hình BASE, chỉ đổi `portfolio.no_trade_band`. Band 0 tái tạo NAV run gốc "
          f"(sai số tương đối lớn nhất {max(res['fidelity'].values()):.1e}). Band chọn theo Sharpe TRONG MẪU (≤ 2021-12-31); "
          "ngoài mẫu (≥ 2022) chỉ để chấm.\n")]
    for per in E.BAND_PERIODS:
        md.append(f"\n## {per}\n")
        rows = {(s, b): {LABEL[k]: res["pm"][b].loc[(per, s), k] for k in keys} for s in E.STRATS for b in res["bands"]}
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index = [f"{s} / band {_pct_band(b)}" for s, b in df.index]
        md.append(_md(df, lambda c, v: _f(next(k for k in keys if LABEL[k] == c), v), "chiến lược / band"))
    md.append("\n## Band đã chọn (trong mẫu) so với band 0 — ngoài mẫu\n")
    md.append("| chiến lược | band chọn | Sharpe trong mẫu (chọn / 0) | Sharpe ngoài mẫu (chọn / 0) | turnover/năm ngoài mẫu (chọn / 0) | p (LW bootstrap) | p HAC |\n|---|---|---|---|---|---|---|\n")
    for s, b in res["chosen"].items():
        def g(per, k, bb, s=s):
            return res["pm"][bb].loc[(per, s), k]
        t = res["tests"][s]
        md.append(f"| {s} | {_pct_band(b)} | {g('trong mẫu', 'sharpe', b):.3f} / {g('trong mẫu', 'sharpe', 0.0):.3f} | "
                  f"{g('ngoài mẫu', 'sharpe', b):.3f} / {g('ngoài mẫu', 'sharpe', 0.0):.3f} | "
                  f"{g('ngoài mẫu', 'turnover_annual', b):.2%} / {g('ngoài mẫu', 'turnover_annual', 0.0):.2%} | "
                  + ("– (band 0)" if t is None else f"{t['p']:.3f} | {t['p_hac']:.3f}") + (" | –" if t is None else "") + " |\n")
    return "".join(md)


def band_sheet(res):
    """Sheet `band`: (band, chiến lược, giai đoạn) × chỉ số, kèm cờ band được chọn."""
    rows = [{"band": b, "strategy": s, "period": p, "chosen": res["chosen"][s] == b, **{k: res["pm"][b].loc[(p, s), k] for k in E.PERIOD_KEYS}}
            for b in res["bands"] for s in E.STRATS for p in E.BAND_PERIODS]
    return pd.DataFrame(rows)


def build_band(res, out=None):
    """Ghi `reports/band_report.md` và sheet `band` trong metrics.xlsx (giữ sheet khác); trả đường dẫn md."""
    out = Path(out) if out else ROOT / "reports"
    md = out / "band_report.md"
    md.write_text(band_markdown(res), encoding="utf-8")
    xl = out / "tables" / "metrics.xlsx"
    with pd.ExcelWriter(xl, engine="openpyxl", mode="a" if xl.exists() else "w", **({"if_sheet_exists": "replace"} if xl.exists() else {})) as xw:
        band_sheet(res).to_excel(xw, sheet_name="band", index=False)
    return md
