"""Chuẩn hoá giá VCI: ngày ICT (do vci_client), giá về đồng, lịch giao dịch chung, bỏ dòng không dùng được.

`adj_close = close` vì giá VCI đã điều chỉnh theo sự kiện quyền (đã kiểm khi tải thử).
"""
import pandas as pd

from .quality import BAD_PRICE, flag_quality

COLS = ["date", "open", "high", "low", "close", "volume"]


def to_vnd(df, factor=1.0):
    """Nhân giá với `factor` (VCI trả đồng nên mặc định 1). Phát hiện đổi đơn vị: trung vị close 20 phiên cuối phải
    nằm trong [1.000; 1.000.000] đồng (cổ phiếu VN30), ngược lại ném lỗi."""
    out = df.copy()
    out[["open", "high", "low", "close"]] *= factor
    tail = out["close"].dropna().tail(20)
    if len(tail) and not 1_000 <= tail.median() <= 1_000_000:
        raise ValueError(f"đơn vị giá bất thường: trung vị close = {tail.median():.4g} (kỳ vọng đồng)")
    return out


def align_calendar(df, calendar):
    """Giữ các dòng có date thuộc lịch giao dịch chung (ngày có VNINDEX)."""
    return df[df["date"].isin(set(pd.to_datetime(list(calendar))))].reset_index(drop=True)


def drop_prelisting(df, window=20, need=18, min_gap=20):
    """VCI lấp giá phẳng, khối lượng 0 hoặc lẻ tẻ cho giai đoạn trước niêm yết (VHM: 2015 → 2018-05). Cắt mọi dòng trước
    phiên đầu tiên mà `window` phiên kể từ đó có >= `need` phiên khối lượng > 0, chỉ khi đoạn bị cắt dài hơn `min_gap`
    (vài dòng khối lượng 0 đầu kỳ là thật)."""
    ahead = (df["volume"].fillna(0) > 0).astype(int).rolling(window).sum().shift(-(window - 1)) >= need
    if not ahead.any():
        return df
    first = int(ahead.to_numpy().argmax())
    return df.iloc[first:].reset_index(drop=True) if first > min_gap else df


def process_prices(raw, calendar=None, prelisting=False):
    """raw (date, OHLCV) → (DataFrame sẵn ghi với adj_close, quality_flag; số dòng BAD_PRICE đã bỏ).

    Dòng giá NaN/<= 0 không lưu được làm giá hợp lệ nên bị bỏ (đếm lại để ghi `ingestion_log`).
    `prelisting=True` (tải cả mã từ đầu) thì cắt giai đoạn lấp trước niêm yết."""
    df = to_vnd(raw[COLS]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if prelisting:
        df = drop_prelisting(df)
    if calendar is not None:
        df = align_calendar(df, calendar)
    df["quality_flag"] = flag_quality(df)
    n_bad = int((df["quality_flag"] == BAD_PRICE).sum())
    df = df[df["quality_flag"] != BAD_PRICE].copy()
    df["volume"] = df["volume"].fillna(0).astype("int64")
    df["adj_close"] = df["close"]
    df["date"] = df["date"].dt.date
    return df.reset_index(drop=True), n_bad
