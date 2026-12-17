"""Cờ chất lượng giá (R02): `BAD_PRICE` (NaN hoặc <= 0) và `BAD_JUMP` (nhảy vượt biên độ sàn không do sự kiện quyền).

Giá VCI đã điều chỉnh nên sự kiện quyền không tạo bước nhảy; bước nhảy còn lại là bất thường.
Biên độ: HOSE ±7% chỉ đúng khi mã đang trên HOSE; lịch sử sàn niêm yết của từng mã không có trong API (ACB, SHB trên HNX
±10%, BSR trên UPCoM ±15% trong quá khứ; lần chạy thử với ±7% gắn 205 cờ giả), nên dùng trần chung ±15% (UPCoM) cho cả kỳ.
TOL hấp thụ sai số làm tròn của giá điều chỉnh; vài phiên đầu sau niêm yết (biên độ rộng hơn) không xét.
"""
import pandas as pd

LIMIT = 0.15
TOL = 0.005
WARMUP = 3
OK, BAD_PRICE, BAD_JUMP = "OK", "BAD_PRICE", "BAD_JUMP"
PRICE_COLS = ["open", "high", "low", "close"]


def flag_quality(df, limit=LIMIT, tol=TOL, warmup=WARMUP):
    """Series cờ cùng index với `df` (cột date, open, high, low, close; đã sắp theo date)."""
    flags = pd.Series(OK, index=df.index, dtype=object)
    bad = df[PRICE_COLS].isna().any(axis=1) | (df[PRICE_COLS] <= 0).any(axis=1)
    flags[bad] = BAD_PRICE
    good = df.loc[~bad, "close"]
    jump = (good / good.shift(1) - 1).abs() > limit + tol
    jump &= pd.Series(range(len(good)), index=good.index) >= warmup
    flags[jump[jump].index] = BAD_JUMP
    return flags
