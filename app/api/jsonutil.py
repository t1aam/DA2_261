"""Chuyển kết quả của lõi (numpy/pandas/ngày) sang JSON thuần: NaN/inf → None, ngày → ISO, DataFrame → {columns, rows}."""
import datetime as dt
import math

import numpy as np
import pandas as pd


def clean(x):
    """Đệ quy đổi `x` thành kiểu JSON an toàn (float hữu hạn hoặc None; ngày ISO; DataFrame → {columns, rows})."""
    if x is None or x is pd.NaT:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, str):
        return x
    if isinstance(x, np.datetime64):
        x = pd.Timestamp(x)
    if isinstance(x, pd.Timestamp):
        return None if pd.isna(x) else (x.date().isoformat() if x == x.normalize() else x.isoformat())
    if isinstance(x, (dt.datetime, dt.date)):
        return x.isoformat()
    if isinstance(x, pd.DataFrame):
        return frame(x)
    if isinstance(x, pd.Series):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    return str(x)


def frame(df, index=True):
    """DataFrame → {"columns": [...], "rows": [[...], ...]}; `index=True` thêm chỉ mục làm cột đầu (tên cột = tên chỉ mục hoặc "")."""
    cols = [str(c) for c in df.columns]
    rows = []
    for idx, row in zip(df.index, df.itertuples(index=False, name=None), strict=True):
        vals = [clean(v) for v in row]
        rows.append([clean(idx), *vals] if index else vals)
    return {"columns": [str(df.index.name or ""), *cols] if index else cols, "rows": rows}


def items(series, fmt=None):
    """Series → [{"name", "value", "fmt"?}] giữ thứ tự; `fmt` là hàm định dạng chuỗi tuỳ chọn."""
    out = []
    for k, v in series.items():
        d = {"name": str(k), "value": clean(v)}
        if fmt is not None:
            d["fmt"] = fmt(v)
        out.append(d)
    return out
