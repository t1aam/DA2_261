"""EDA VN30 và số liệu thị trường cho giao diện.

Hàm thuần: nhận DataFrame, trả DataFrame/số. CLI: `python -m app.analysis eda --parquet-dir data`
đọc Parquet (không mở DuckDB) và sinh reports/eda_report.md, reports/figures/*.png, reports/tables/*.csv.
"""
from __future__ import annotations

import argparse
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
REGIMES = {
    "2018": ("2018-01-01", "2018-12-31"),
    "2020": ("2020-01-01", "2020-12-31"),
    "2021": ("2021-01-01", "2021-12-31"),
    "2022": ("2022-01-01", "2022-12-31"),
    "2023-nay": ("2023-01-01", "2100-01-01"),
}
_FREQ = {"W": "W", "M": "M", "Q": "Q"}


def wide_close(prices: pd.DataFrame) -> pd.DataFrame:
    """Bảng giá đóng cửa (ngày x mã); ô thiếu để NaN."""
    p = prices.assign(date=pd.to_datetime(prices["date"]))
    return p.pivot(index="date", columns="ticker", values="close").sort_index()


def log_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Lợi suất log ngày; không điền qua ô thiếu."""
    return np.log(close).diff()


def describe_returns(ret: pd.DataFrame) -> pd.DataFrame:
    """Thống kê mô tả lợi suất theo mã."""
    rows = {}
    for t in ret:
        r = ret[t].dropna()
        rows[t] = {
            "n": len(r),
            "mean_daily": r.mean(),
            "vol_ann": r.std(ddof=1) * np.sqrt(ANN),
            "skew": stats.skew(r),
            "kurt_excess": stats.kurtosis(r),
            "jb_p": stats.jarque_bera(r).pvalue,
        }
    return pd.DataFrame(rows).T


def adf_table(close: pd.DataFrame, ret: pd.DataFrame) -> pd.DataFrame:
    """Kiểm định ADF (nghiệm đơn vị) cho giá đóng cửa và lợi suất từng mã."""
    from statsmodels.tsa.stattools import adfuller

    rows = {}
    for t in close:
        rows[t] = {
            "adf_p_logprice": adfuller(np.log(close[t].dropna()), autolag="AIC")[1],
            "adf_p_return": adfuller(ret[t].dropna(), autolag="AIC")[1],
        }
    return pd.DataFrame(rows).T


def acf_table(ret: pd.DataFrame, lag: int = 10) -> pd.DataFrame:
    """Bảng tự tương quan (ACF) của lợi suất đến độ trễ `lag`."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    rows = {}
    for t in ret:
        r = ret[t].dropna()
        rows[t] = {
            "acf1_ret": r.autocorr(1),
            "acf1_sq": (r**2).autocorr(1),
            f"lb_p_ret_{lag}": acorr_ljungbox(r, lags=[lag])["lb_pvalue"].iloc[0],
            f"lb_p_sq_{lag}": acorr_ljungbox(r**2, lags=[lag])["lb_pvalue"].iloc[0],
        }
    return pd.DataFrame(rows).T


def garch_table(ret: pd.DataFrame) -> pd.DataFrame:
    """GARCH(1,1), trung bình hằng, phân phối chuẩn, lợi suất tính theo %."""
    from arch import arch_model

    rows = {}
    for t in ret:
        r = ret[t].dropna() * 100
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
        a, b = res.params["alpha[1]"], res.params["beta[1]"]
        rows[t] = {"alpha": a, "beta": b, "alpha_plus_beta": a + b, "converged": res.convergence_flag == 0}
    return pd.DataFrame(rows).T


def cluster_order(ret: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Tương quan cặp, liên kết trung bình trên khoảng cách sqrt(0.5(1-rho)); trả (corr, linkage, thứ tự lá)."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    corr = ret.corr()
    dist = np.sqrt(0.5 * (1 - corr.clip(-1, 1)))
    d = dist.to_numpy().copy()
    np.fill_diagonal(d, 0.0)
    z = linkage(squareform(d, checks=False), method="average")
    return corr, z, [corr.columns[i] for i in leaves_list(z)]


def sector_structure(tickers: pd.DataFrame, market_cap: pd.DataFrame) -> pd.DataFrame:
    """Số mã và tỷ trọng vốn hoá (quan sát gần nhất mỗi mã) theo ngành."""
    mc = market_cap.assign(date=pd.to_datetime(market_cap["date"])).sort_values("date")
    last = mc.dropna(subset=["market_cap"]).groupby("ticker").tail(1).set_index("ticker")["market_cap"]
    df = tickers.set_index("ticker")[["icb_sector"]].join(last)
    g = df.groupby("icb_sector").agg(n_tickers=("market_cap", "size"), market_cap=("market_cap", "sum"))
    g["cap_weight"] = g["market_cap"] / g["market_cap"].sum()
    return g.sort_values("cap_weight", ascending=False)


def regime_stats(index_close: pd.Series, segments: dict = REGIMES) -> pd.DataFrame:
    """Lợi suất (từ đóng cửa phiên trước giai đoạn), biến động năm hoá (log), MDD theo giai đoạn."""
    c = index_close.copy()
    c.index = pd.to_datetime(c.index)
    c = c.sort_index()
    rows = {}
    for name, (s, e) in segments.items():
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        sub = c[(c.index >= s) & (c.index <= e)]
        if sub.empty:
            continue
        path = pd.concat([c[c.index < s].tail(1), sub])
        lr = np.log(path).diff().dropna()
        rows[name] = {
            "start": sub.index[0].date(),
            "end": sub.index[-1].date(),
            "n_days": len(sub),
            "return": path.iloc[-1] / path.iloc[0] - 1,
            "vol_ann": lr.std(ddof=1) * np.sqrt(ANN),
            "mdd": (path / path.cummax() - 1).min(),
        }
    return pd.DataFrame(rows).T


def market_trend(prices: pd.DataFrame, index: pd.DataFrame, period: str, sectors: pd.Series | None = None) -> dict:
    """Xu hướng kỳ gần nhất (tuần W thứ Hai-CN / tháng M / quý Q lịch) tới ngày cuối của dữ liệu.

    Lợi suất kỳ = đóng cửa cuối kỳ / đóng cửa phiên cuối của kỳ trước - 1 (mã chưa có giá kỳ trước thì bỏ).
    Trả dict: index_return (Series theo index_code), breadth (tỷ lệ mã tăng), top_gain, top_loss (5 mã),
    sector_return (trung bình cộng lợi suất mã trong ngành; None nếu không có `sectors`: Series ticker -> ngành).
    """
    freq = _FREQ[period]
    close = wide_close(prices)
    idx = index.assign(date=pd.to_datetime(index["date"])).pivot(index="date", columns="index_code", values="close").sort_index()
    cur = close.index.max().to_period(freq)

    def period_ret(df: pd.DataFrame) -> pd.Series:
        per = df.index.to_period(freq)
        end = df[per == cur].ffill().iloc[-1]
        base = df[per < cur].ffill().iloc[-1]
        return (end / base - 1).dropna()

    tr = period_ret(close)
    out = {
        "period_start": close.index[close.index.to_period(freq) == cur][0].date(),
        "period_end": close.index.max().date(),
        "index_return": period_ret(idx),
        "breadth": float((tr > 0).mean()),
        "top_gain": tr.nlargest(5),
        "top_loss": tr.nsmallest(5),
        "sector_return": None,
    }
    if sectors is not None:
        out["sector_return"] = tr.groupby(sectors.reindex(tr.index)).mean().sort_values(ascending=False)
    return out


def _md(df: pd.DataFrame, fmt: str = "{:.4g}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, row in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


def run_eda(parquet_dir: Path, out_dir: Path) -> Path:
    """Chạy toàn bộ EDA từ parquet, ghi báo cáo và hình vào `out_dir`; trả đường dẫn báo cáo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram

    t0 = time.time()
    raw, proc = parquet_dir / "raw", parquet_dir / "processed"
    prices = pd.read_parquet(proc / "prices_daily.parquet")
    index = pd.read_parquet(raw / "index_daily.parquet")
    mcap = pd.read_parquet(raw / "market_cap.parquet")
    tick = pd.read_parquet(raw / "tickers.parquet")
    tab, fig = out_dir / "tables", out_dir / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    close = wide_close(prices)
    ret = log_returns(close)
    desc, adf, acf, garch = describe_returns(ret), adf_table(close, ret), acf_table(ret), garch_table(ret)
    corr, z, order = cluster_order(ret)
    sect = sector_structure(tick, mcap)
    vn30 = index[index["index_code"] == "VN30"].set_index("date")["close"]
    reg = regime_stats(vn30)
    for name, df in [("descriptive", desc), ("adf", adf), ("acf_ljungbox", acf), ("garch11", garch),
                     ("correlation", corr), ("sector_structure", sect), ("regimes_vn30", reg)]:
        df.to_csv(tab / f"{name}.csv")

    c = corr.loc[order, order]
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.4]})
    dendrogram(z, labels=list(corr.columns), orientation="left", ax=ax1)
    ax1.set_title("Phân cụm phân cấp (liên kết trung bình)")
    im = ax2.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    ax2.set_yticks(range(len(order)), order, fontsize=7)
    ax2.set_title("Tương quan lợi suất log ngày (sắp theo cụm)")
    f.colorbar(im, ax=ax2, shrink=0.8)
    f.tight_layout()
    f.savefig(fig / "corr_cluster.png", dpi=130)
    plt.close(f)

    f, ax = plt.subplots(figsize=(10, 4))
    vn30.index = pd.to_datetime(vn30.index)
    vn30.plot(ax=ax, lw=1)
    for name, row in reg.iterrows():
        ax.axvline(pd.Timestamp(row["start"]), color="grey", ls=":", lw=0.8)
        ax.text(pd.Timestamp(row["start"]), ax.get_ylim()[1] * 0.97, name, fontsize=8, va="top")
    ax.set_title("VN30-Index và các giai đoạn")
    f.tight_layout()
    f.savefig(fig / "vn30_regimes.png", dpi=130)
    plt.close(f)

    d0, d1 = close.index.min().date(), close.index.max().date()
    n_ret = int(desc["n"].sum())
    pct = lambda s: s.map(lambda v: f"{v:.2%}")
    reg_show = reg.assign(**{k: pct(reg[k]) for k in ("return", "vol_ann", "mdd")})
    sect_show = sect.assign(market_cap=(sect["market_cap"] / 1e12).round(1), cap_weight=pct(sect["cap_weight"]))
    sect_show = sect_show.rename(columns={"market_cap": "market_cap_nghin_ty"})
    bad = int((prices["quality_flag"] != "OK").sum())
    md = f"""# EDA VN30

- Nguồn dữ liệu: `{proc / 'prices_daily.parquet'}`, `{raw / 'index_daily.parquet'}`, `{raw / 'market_cap.parquet'}`, `{raw / 'tickers.parquet'}` (bản sao Parquet của DuckDB, nguồn VCI; xem `reports/p3-data.md`).
- Khoảng ngày giá: {d0} -> {d1}; số mã: {close.shape[1]}; số phiên lịch chung: {len(close)}; số quan sát lợi suất: {n_ret}; dòng cờ chất lượng khác OK: {bad}.
- Thời điểm chạy: {datetime.now():%Y-%m-%d %H:%M:%S} (giờ máy); thời gian chạy {time.time() - t0:.1f}s.
- Lợi suất = log ngày của `close` (đã điều chỉnh, A35); không điền ô thiếu; mỗi mã dùng toàn bộ quan sát của nó (mã niêm yết muộn có chuỗi ngắn, vd TCX, VPL).
- Hạn chế: **A32** rổ VN30 hiện hành cho toàn kỳ, có thiên lệch sống sót (thống kê tuyệt đối có xu hướng lạc quan); **A34** cờ nhảy giá ±15%, bước nhảy 7-15% của mã trên HOSE không bị gắn cờ; **A37** vốn hoá là ảnh chụp cuối quý, lấy quan sát gần nhất mỗi mã (không phải thời điểm lịch sử). Ngành chỉ là ngành hiện tại (A36). Giá thuần (không tổng lợi suất) cho chỉ số (A33).
- Notebook `notebooks/01_eda.ipynb` của đặc tả: **NOT RUN** (jupyter chưa cài); báo cáo này thay thế.
- Bảng đầy đủ: `reports/tables/*.csv`; hình: `reports/figures/*.png`.

## 1. Thống kê mô tả lợi suất log ngày
`mean_daily` là trung bình ngày, `vol_ann` = std x sqrt(252), `kurt_excess` là độ nhọn dư, `jb_p` là p-value Jarque-Bera.

{_md(desc)}

Số mã bác bỏ chuẩn (JB p < 0,05): {int((desc['jb_p'] < 0.05).sum())}/{len(desc)}.

## 2. ADF (p-value; H0: nghiệm đơn vị; autolag AIC)
{_md(adf)}

Số mã p < 0,05: giá log {int((adf['adf_p_logprice'] < 0.05).sum())}/{len(adf)}; lợi suất {int((adf['adf_p_return'] < 0.05).sum())}/{len(adf)}.

## 3. ACF và Ljung-Box (lag 10; p-value, H0: không tự tương quan)
{_md(acf)}

Số mã p < 0,05: lợi suất {int((acf['lb_p_ret_10'] < 0.05).sum())}/{len(acf)}; bình phương lợi suất {int((acf['lb_p_sq_10'] < 0.05).sum())}/{len(acf)}.

## 4. GARCH(1,1) (trung bình hằng, phân phối chuẩn, lợi suất %)
{_md(garch)}

Trung vị alpha+beta: {garch['alpha_plus_beta'].median():.4f}; số mã alpha+beta >= 1: {int((garch['alpha_plus_beta'] >= 1).sum())}; số mã không hội tụ: {int((~garch['converged'].astype(bool)).sum())}.

## 5. Tương quan và phân cụm
![corr](figures/corr_cluster.png)

Tương quan cặp trung bình (ngoài đường chéo): {(corr.values.sum() - len(corr)) / (len(corr) ** 2 - len(corr)):.3f}. Thứ tự lá dendrogram: {', '.join(order)}. Ma trận đầy đủ: `tables/correlation.csv`.

## 6. Cấu trúc ngành (ICB cấp 2, A36)
Tỷ trọng vốn hoá theo quan sát gần nhất mỗi mã (A37), đơn vị nghìn tỷ đồng.

{_md(sect_show, "{:.4g}")}

## 7. Phân đoạn chế độ thị trường (VN30-Index, giá thuần)
Lợi suất tính từ đóng cửa phiên trước giai đoạn; biến động từ lợi suất log ngày; MDD trong giai đoạn. Nhãn "giảm/tăng" của đặc tả không được suy diễn ở đây, chỉ báo số.

![regimes](figures/vn30_regimes.png)

{_md(reg_show)}
"""
    p = out_dir / "eda_report.md"
    p.write_text(md, encoding="utf-8")
    return p


def main() -> None:
    """Điểm vào dòng lệnh của EDA."""
    ap = argparse.ArgumentParser(prog="python -m app.analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eda")
    e.add_argument("--parquet-dir", default="data")
    e.add_argument("--out-dir", default="reports")
    a = ap.parse_args()
    print(run_eda(Path(a.parquet_dir), Path(a.out_dir)))


if __name__ == "__main__":
    main()
