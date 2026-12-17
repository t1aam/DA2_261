"""Truy cập dữ liệu DuckDB: upsert hàng loạt và điểm đọc nhân quả duy nhất `load_panel(as_of)`."""
import duckdb
import pandas as pd

from app.config import load_settings

from . import engine


def upsert(table, df, keys, conn=None):
    """INSERT ... ON CONFLICT (keys) DO UPDATE: chạy lại không nhân bản. Trả về số dòng ghi."""
    if df.empty:
        return 0
    conn = conn or engine.get_conn()
    cols = list(df.columns)
    missing = set(keys) - set(cols)
    if missing:
        raise ValueError(f"thiếu cột khoá {sorted(missing)}")
    collist = ", ".join(f'"{c}"' for c in cols)
    others = [c for c in cols if c not in keys]
    action = ("DO UPDATE SET " + ", ".join(f'"{c}" = excluded."{c}"' for c in others)) if others else "DO NOTHING"
    sql = (f"INSERT INTO {table} ({collist}) SELECT {collist} FROM _upsert_df "
           f"ON CONFLICT ({', '.join(keys)}) {action}")
    with engine.write(conn):
        conn.register("_upsert_df", df)
        try:
            conn.execute(sql)
        finally:
            conn.unregister("_upsert_df")
    return len(df)


def load_panel(as_of, field="adj_close", tickers=None, conn=None):
    """Ma trận rộng T×N của `field` với mọi date <= as_of. Đây là điểm đọc giá duy nhất cho mô hình/backtest."""
    if field not in {"open", "high", "low", "close", "adj_close", "volume"}:
        raise ValueError(f"field không hợp lệ: {field}")
    conn = (conn or engine.get_conn()).cursor()
    sql = f"SELECT ticker, date, {field} AS v FROM market.prices_daily WHERE date <= ?"
    params = [pd.Timestamp(as_of).date()]
    if tickers is not None:
        sql += " AND ticker IN (SELECT UNNEST(?))"
        params.append(list(tickers))
    df = conn.execute(sql, params).df()
    if df.empty:
        return pd.DataFrame()
    return df.pivot(index="date", columns="ticker", values="v").sort_index()


def _day(as_of):
    return pd.Timestamp(as_of).date()


def load_returns(as_of, tickers=None, conn=None):
    """Ma trận rộng T×N lợi suất log ngày (view model.returns_daily) với mọi date <= as_of; bỏ dòng toàn NaN."""
    conn = (conn or engine.get_conn()).cursor()
    sql = "SELECT ticker, date, ret FROM model.returns_daily WHERE date <= ?"
    params = [_day(as_of)]
    if tickers is not None:
        sql += " AND ticker IN (SELECT UNNEST(?))"
        params.append(list(tickers))
    df = conn.execute(sql, params).df()
    if df.empty:
        return pd.DataFrame()
    return df.pivot(index="date", columns="ticker", values="ret").sort_index().dropna(how="all")


def load_index(as_of, codes=("VN30", "VNINDEX"), conn=None):
    """Giá đóng cửa chỉ số (T×len(codes)) với date <= as_of; chỉ đại diện thị trường."""
    conn = (conn or engine.get_conn()).cursor()
    df = conn.execute("SELECT index_code, date, close FROM market.index_daily "
                      "WHERE date <= ? AND index_code IN (SELECT UNNEST(?))", [_day(as_of), list(codes)]).df()
    if df.empty:
        return pd.DataFrame()
    return df.pivot(index="date", columns="index_code", values="close").sort_index()


def load_market_cap(as_of, conn=None):
    """Dòng vốn hoá gần nhất khả dụng tại as_of của mỗi mã: DataFrame index ticker, cột date, market_cap, free_float.
    Dòng ngày cuối quý (31/3, 30/6, 30/9, 31/12) chỉ khả dụng từ date + data.market_cap_quarter_lag_days;
    ảnh chụp hằng ngày khả dụng từ chính ngày đó."""
    conn = (conn or engine.get_conn()).cursor()
    day = _day(as_of)
    qcut = (pd.Timestamp(day) - pd.Timedelta(days=load_settings()["data"]["market_cap_quarter_lag_days"])).date()
    df = conn.execute("SELECT ticker, date, market_cap, free_float FROM market.market_cap WHERE date <= ? "
                      "AND (date <= ? OR (month(date), day(date)) NOT IN ((3, 31), (6, 30), (9, 30), (12, 31))) "
                      "QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) = 1", [day, qcut]).df()
    return df.set_index("ticker").sort_index()


def load_sectors(conn=None):
    """Series ticker → ngành ICB (danh mục tĩnh, không phụ thuộc thời gian)."""
    conn = (conn or engine.get_conn()).cursor()
    df = conn.execute("SELECT ticker, icb_sector FROM market.tickers WHERE icb_sector IS NOT NULL").df()
    return df.set_index("ticker")["icb_sector"].sort_index()


HIST_DDL = ("CREATE TABLE IF NOT EXISTS market.vn30_membership_hist (ticker VARCHAR NOT NULL, valid_from DATE NOT NULL, "
            "valid_to DATE, flag VARCHAR, PRIMARY KEY (ticker, valid_from))")


def _members_table(universe):
    if universe not in ("current", "historical"):
        raise ValueError(f"universe phải là current|historical, nhận {universe!r}")
    return "market.vn30_membership" if universe == "current" else "market.vn30_membership_hist"


def has_members(conn, universe="current"):
    """True nếu bảng thành viên của `universe` có dữ liệu (historical: bảng chưa tạo → False)."""
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {_members_table(universe)}").fetchone()[0] > 0
    except duckdb.CatalogException:
        return False


def load_member_tickers(universe="current", conn=None):
    """Mọi mã từng thuộc rổ của `universe` (tập cột được phép trong backtest)."""
    conn = (conn or engine.get_conn()).cursor()
    return [r[0] for r in conn.execute(f"SELECT DISTINCT ticker FROM {_members_table(universe)} ORDER BY ticker").fetchall()]


def load_member_since(universe="current", conn=None):
    """{mã: ngày đầu tiên thuộc rổ của `universe`} (M2: tập cột huấn luyện tại t = mã có since ≤ t)."""
    conn = (conn or engine.get_conn()).cursor()
    return {r[0]: pd.Timestamp(r[1]) for r in conn.execute(
        f"SELECT ticker, MIN(valid_from) FROM {_members_table(universe)} GROUP BY ticker").fetchall()}


def load_members(as_of, conn=None, universe="current"):
    """Thành viên VN30 hiệu lực tại as_of: valid_from <= as_of <= valid_to (valid_to NULL = còn hiệu lực).
    `universe='historical'` đọc rổ lịch sử market.vn30_membership_hist."""
    conn = (conn or engine.get_conn()).cursor()
    d = _day(as_of)
    rows = conn.execute(f"SELECT DISTINCT ticker FROM {_members_table(universe)} "
                        "WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to >= ?) ORDER BY ticker",
                        [d, d]).fetchall()
    return [r[0] for r in rows]


def load_quality_flags(as_of, conn=None):
    """Các dòng giá có cờ chất lượng khác 'OK' với date <= as_of: DataFrame (ticker, date, quality_flag)."""
    conn = (conn or engine.get_conn()).cursor()
    return conn.execute("SELECT ticker, date, quality_flag FROM market.prices_daily "
                        "WHERE date <= ? AND quality_flag IS NOT NULL AND quality_flag <> 'OK' "
                        "ORDER BY ticker, date", [_day(as_of)]).df()


FUT_DDL = ("CREATE TABLE IF NOT EXISTS market.futures_daily (symbol VARCHAR NOT NULL, date DATE NOT NULL, open DOUBLE, "
           "high DOUBLE, low DOUBLE, close DOUBLE, volume BIGINT, source VARCHAR DEFAULT 'VCI', "
           "ingested_at TIMESTAMP DEFAULT current_timestamp, PRIMARY KEY (symbol, date))")
FOREIGN_DDL = ("CREATE TABLE IF NOT EXISTS market.foreign_daily (ticker VARCHAR NOT NULL, date DATE NOT NULL, buy_vol DOUBLE, "
               "sell_vol DOUBLE, buy_val DOUBLE, sell_val DOUBLE, room DOUBLE, own_pct DOUBLE, close_raw DOUBLE, "
               "source VARCHAR DEFAULT 'CAFEF', ingested_at TIMESTAMP DEFAULT current_timestamp, PRIMARY KEY (ticker, date))")
FUT_SYMBOL = "VN30F1M"
EXTRA_COLS = {"futures": (FUT_SYMBOL, FUT_SYMBOL + "_VOL"), "foreign": ("FOREIGN_BUY", "FOREIGN_SELL")}


def ensure_extra_tables(conn):
    """Tạo bảng phái sinh và khối ngoại nếu chưa có."""
    for ddl in (FUT_DDL, FOREIGN_DDL):
        conn.execute(ddl)


def _query_or_empty(conn, sql, params):
    try:
        return conn.execute(sql, params).df()
    except duckdb.CatalogException:
        return pd.DataFrame()


def load_futures(as_of, conn=None, symbol=FUT_SYMBOL):
    """Đóng cửa và khối lượng hợp đồng tương lai `symbol` với date <= as_of: DataFrame index date, cột (symbol, symbol_VOL)."""
    conn = (conn or engine.get_conn()).cursor()
    df = _query_or_empty(conn, "SELECT date, close, volume FROM market.futures_daily WHERE symbol = ? AND date <= ? ORDER BY date",
                         [symbol, _day(as_of)])
    if df.empty:
        return pd.DataFrame(columns=[symbol, symbol + "_VOL"])
    return df.set_index("date").rename(columns={"close": symbol, "volume": symbol + "_VOL"}).astype(float)


def load_foreign_basket(as_of, conn=None, universe=None):
    """Tổng giá trị khối ngoại mua/bán (đồng) mỗi ngày date <= as_of của các mã thuộc rổ VN30 TẠI chính ngày đó
    (bảng thành viên của `universe`, mặc định theo backtest.universe): DataFrame index date, cột FOREIGN_BUY, FOREIGN_SELL."""
    conn = (conn or engine.get_conn()).cursor()
    uni = universe or load_settings()["backtest"].get("universe", "current")
    df = _query_or_empty(conn, f"SELECT f.date, SUM(f.buy_val) AS FOREIGN_BUY, SUM(f.sell_val) AS FOREIGN_SELL "
                               f"FROM market.foreign_daily f JOIN {_members_table(uni)} m ON f.ticker = m.ticker "
                               "AND m.valid_from <= f.date AND (m.valid_to IS NULL OR m.valid_to >= f.date) "
                               "WHERE f.date <= ? GROUP BY f.date ORDER BY f.date", [_day(as_of)])
    if df.empty:
        return pd.DataFrame(columns=list(EXTRA_COLS["foreign"]))
    return df.set_index("date").astype(float)


def load_model_market(as_of, conn=None, settings=None):
    """`market` cho mô hình nhận định: load_index(as_of) và, nếu `models.b4.state_extra` có đặc trưng cần, thêm cột phái sinh
    (VN30F1M, VN30F1M_VOL) và khối ngoại rổ (FOREIGN_BUY, FOREIGN_SELL). state_extra rỗng (mặc định) → trùng load_index."""
    conn = conn or engine.get_conn()
    s = settings or load_settings()
    idx = load_index(as_of, conn=conn)
    need = {src for f in s["models"]["b4"].get("state_extra") or () for src in _EXTRA_SOURCE.get(f, ())}
    if "futures" in need:
        idx = idx.join(load_futures(as_of, conn), how="left")
    if "foreign" in need:
        idx = idx.join(load_foreign_basket(as_of, conn, s["backtest"].get("universe", "current")), how="left")
    for src in need:
        for c in EXTRA_COLS[src]:
            if c not in idx:
                idx[c] = float("nan")
    return idx


_EXTRA_SOURCE = {"basis": ("futures",), "basis5": ("futures",), "fut_vol": ("futures",), "foreign5": ("foreign",),
                 "basis0": ("futures",), "basis5_0": ("futures",), "fut_live": ("futures",)}
