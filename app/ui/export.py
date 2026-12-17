"""Xuất báo cáo khuyến nghị (Excel bằng openpyxl, PDF bằng matplotlib PdfPages) từ `st.session_state["rec"]` của trang 5.

Mọi số lấy từ kết quả đã hiển thị; hàm trả bytes. Font PDF là DejaVu Sans (đi kèm matplotlib) để hiện tiếng Việt có dấu."""
import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from openpyxl import Workbook
from openpyxl.styles import Font

from app.ui import basic
from app.ui import data as D

DISCLAIMER = "Báo cáo do hệ hỗ trợ quyết định tạo ra, không phải lời khuyên đầu tư. Phê duyệt và đặt lệnh là quyết định của người dùng."


def _after(rec):
    d, res = rec["res"].decision, rec["res"]
    if d.weights is None:
        return None
    return d.weights if res.orders else rec["hold"]


def _tables(rec, lot):
    """(tóm tắt [(nhãn, giá trị)], danh mục DataFrame số thực, lệnh DataFrame, luật DataFrame)."""
    res, d, s = rec["res"], rec["res"].decision, rec["setup"]
    buy = sum(o.est_value for o in res.orders if o.side == "BUY")
    sell = sum(o.est_value for o in res.orders if o.side == "SELL")
    summary = [("Ngày dữ liệu", D.fmt_date(rec["as_of"])), ("Mã lần chạy (run_id)", res.run_id),
               ("Vốn (đồng)", s.capital), ("Hồ sơ", s.profile), ("Hệ số ngại rủi ro λ", s.risk_lambda),
               ("Tỷ trọng tối đa một mã", s.w_max), ("Mức tập trung tối đa nhóm", s.g_max), ("Mô hình nhận định", s.view_model),
               ("Trạng thái Judge", d.status), ("Nguồn quyết định", d.source),
               ("Hành động", D.ACTION_VI.get(d.action, d.action or "–")), ("Phương án chọn", d.portfolio or "–"),
               ("Cần xem xét thủ công", "Có" if d.needs_review else "Không"), (f"Số lệnh lô {lot}", len(res.orders)),
               ("Tổng giá trị mua (đồng)", buy), ("Tổng giá trị bán (đồng)", sell),
               ("Diễn giải", D.explain(rec["facts"]))]
    f = rec["facts"]
    if "vol" in f:
        nav = float(s.capital)
        summary += [("Lợi suất kỳ vọng kỳ H", f["exp_ret"]), ("Độ lệch chuẩn kỳ H", f["vol"]),
                    ("VaR 95% kỳ H (đồng, chuẩn)", float(basic.var_vnd(f["vol"], nav)))]
    summary.append(("Lưu ý", DISCLAIMER))
    after = _after(rec)
    cols = {"Hiện tại": rec["hold"]}
    if after is not None:
        cols["Sau quyết định"] = after
    port = D.weight_table(rec["weights"], cols)
    orders = pd.DataFrame([{"Mã": o.ticker, "Chiều": "Mua" if o.side == "BUY" else "Bán", "Số cổ phiếu": o.shares,
                            "Giá trị ước tính (đồng)": o.est_value} for o in res.orders],
                          columns=["Mã", "Chiều", "Số cổ phiếu", "Giá trị ước tính (đồng)"])
    rules = pd.DataFrame([{"Luật": e.rule_id, "Mức": "Cứng" if e.severity == "hard" else "Cảnh báo mềm",
                           "Phương án": e.candidate or "Cả phiên", "Nội dung": D.fmt_msg(e.message)} for e in res.events],
                         columns=["Luật", "Mức", "Phương án", "Nội dung"])
    return summary, port, orders, rules


def sector_table(port, sectors):
    """Phân bổ theo ngành từ bảng danh mục (mã × cột tỷ trọng) và dict mã → ngành; thêm dòng Tiền mặt = 1 − tổng."""
    g = port.groupby(lambda t: sectors.get(t, t)).sum().sort_values(port.columns[-1], ascending=False)
    g.loc["Tiền mặt"] = (1.0 - port.sum()).clip(lower=0.0)
    return g


def to_excel(rec, lot=100, sectors=None):
    """Excel nhiều sheet (Tóm tắt, Danh mục, Lệnh, Luật; thêm Ngành nếu có `sectors` mã → ngành); ô số giữ số thực."""
    summary, port, orders, rules = _tables(rec, lot)
    wb = Workbook()
    ws = wb.active
    ws.title = "Tóm tắt"
    ws.append(["Mục", "Giá trị"])
    for row in summary:
        ws.append(list(row))
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 32, 90
    sheets = [("Danh mục", port.reset_index(names="Mã")), ("Lệnh", orders), ("Luật", rules)]
    if sectors is not None:
        sheets.append(("Ngành", sector_table(port, sectors).reset_index(names="Ngành")))
    for name, df in sheets:
        sh = wb.create_sheet(name)
        sh.append([str(c) for c in df.columns])
        for r in df.itertuples(index=False):
            sh.append([x.item() if isinstance(x, np.generic) else x for x in r])
        for col in sh.columns:
            sh.column_dimensions[col[0].column_letter].width = 26 if name != "Luật" or col[0].column_letter != "D" else 90
    for sh in wb.worksheets:
        for c in sh[1]:
            c.font = Font(bold=True)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _table_pages(pdf, title, df, fmt, rows=28, widths=None):
    """Vẽ bảng thành các trang A4 ngang/dọc; df rỗng thì một trang ghi 'Không có'."""
    chunks = [df.iloc[i:i + rows] for i in range(0, len(df), rows)] or [df]
    for n, ch in enumerate(chunks):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, title + (f" (trang {n + 1}/{len(chunks)})" if len(chunks) > 1 else ""), fontsize=14, weight="bold")
        if df.empty:
            fig.text(0.07, 0.9, "Không có.", fontsize=11)
        else:
            cell = [[fmt(c, v) for c, v in zip(ch.columns, r)] for r in ch.itertuples(index=False)]
            t = fig.add_axes([0.05, 0.05, 0.9, 0.85]).table(cellText=cell, colLabels=list(ch.columns), loc="upper center",
                                                              colWidths=widths, cellLoc="left")
            t.auto_set_font_size(False)
            t.set_fontsize(8)
            t.scale(1, 1.4)
            fig.axes[0].axis("off")
        pdf.savefig(fig)
        plt.close(fig)


def to_pdf(rec, lot=100):
    """PDF: trang tóm tắt, bảng danh mục + biểu đồ tỷ trọng, bảng lệnh, bảng luật."""
    summary, port, orders, rules = _tables(rec, lot)
    buf = io.BytesIO()
    with plt.rc_context({"font.family": "DejaVu Sans"}), PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "Báo cáo khuyến nghị danh mục VN30", fontsize=16, weight="bold")
        y = 0.91
        for k, v in summary:
            v = D.fmt_num(v, 2 if isinstance(v, float) and abs(v) < 1000 else 0) if isinstance(v, (int, float)) else str(v)
            lines = textwrap.wrap(v, 70) or [""]
            fig.text(0.07, y, k, fontsize=9, weight="bold")
            for ln in lines:
                fig.text(0.38, y, ln, fontsize=9)
                y -= 0.019
            y -= 0.006
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        fig.suptitle("Tỷ trọng danh mục", fontsize=14, weight="bold", x=0.07, ha="left")
        if port.empty:
            ax.text(0.5, 0.5, "Không có mã nào có tỷ trọng đáng kể (toàn tiền mặt).", ha="center")
            ax.axis("off")
        else:
            port.mul(100).plot.barh(ax=ax)
            ax.invert_yaxis()
            ax.set_xlabel("Tỷ trọng (%)")
        pdf.savefig(fig)
        plt.close(fig)

        _table_pages(pdf, "Danh mục trước và sau", port.reset_index(names="Mã"),
                     lambda c, v: v if c == "Mã" else D.fmt_pct(v))
        _table_pages(pdf, f"Lệnh lô {lot}", orders,
                     lambda c, v: D.fmt_num(v) if c in ("Số cổ phiếu", "Giá trị ước tính (đồng)") else str(v))
        _table_pages(pdf, "Luật kích hoạt và cảnh báo", rules, lambda c, v: "\n".join(textwrap.wrap(str(v), 60)) or "",
                     rows=14, widths=[0.08, 0.15, 0.15, 0.62])
    return buf.getvalue()


def _cell(x):
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (pd.Timestamp,)):
        return x.to_pydatetime()
    return x


def _workbook(sheets, number_format=None):
    """Workbook từ list (tên sheet, DataFrame hoặc list cặp (mục, giá trị)); hàng tiêu đề in đậm, NaN → ô trống.
    `number_format(sheet, cột, nhãn dòng)` → định dạng số Excel cho ô số (None = mặc định)."""
    wb = Workbook()
    wb.remove(wb.active)
    for name, df in sheets:
        sh = wb.create_sheet(name[:31])
        if isinstance(df, list):
            sh.append(["Mục", "Giá trị"])
            for k, v in df:
                sh.append([str(k), _cell(v)])
        else:
            sh.append([str(c) for c in df.columns])
            for r in df.itertuples(index=False):
                sh.append([_cell(x) for x in r])
        if number_format:
            hdr = [c.value for c in sh[1]]
            for row in sh.iter_rows(min_row=2):
                for c, h in zip(row, hdr, strict=True):
                    if isinstance(c.value, (int, float)) and not isinstance(c.value, bool):
                        f = number_format(sh.title, h, row[0].value)
                        if f:
                            c.number_format = f
        for col in sh.columns:
            sh.column_dimensions[col[0].column_letter].width = 24
        for c in sh[1]:
            c.font = Font(bold=True)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


SCEN_COLS = {"ret": "Lợi suất kỳ vọng", "vol": "Độ lệch chuẩn", "var95_vnd": "VaR 95% (đồng)", "cvar95_vnd": "CVaR 95% (đồng)",
             "n_names": "Số mã", "turnover": "Turnover so với hiện tại"}
MC_COLS = {"p_loss": "Xác suất lỗ", "median": "Trung vị lãi/lỗ (đồng)", "var95": "VaR 95% (đồng)", "cvar95": "CVaR 95% (đồng)"}


def scenarios_to_excel(tab, num, w, meta, mc=None):
    """Excel kết quả kịch bản: Tham số, Quyết định (chuỗi như trên trang), Rủi ro (số thực), Tỷ trọng (mã × kịch bản), Monte Carlo."""
    sheets = [("Tham số", list(meta.items()) + [("Lưu ý", DISCLAIMER)]),
              ("Quyết định", tab.reset_index()),
              ("Rủi ro", num.rename(columns=SCEN_COLS).reset_index(names="Kịch bản")),
              ("Tỷ trọng", w.reset_index(names="Mã"))]
    if mc is not None and len(mc):
        sheets.append(("Monte Carlo", mc.rename(columns=MC_COLS).reset_index(names="Kịch bản")))
    return _workbook(sheets, _whatif_format)


def scenarios_to_pdf(tab, num, w, meta, mc=None):
    """PDF kết quả kịch bản: tham số, bảng quyết định, bảng rủi ro, biểu đồ tỷ trọng theo kịch bản, Monte Carlo."""
    buf = io.BytesIO()
    money = {"VaR 95% (đồng)", "CVaR 95% (đồng)", "Trung vị lãi/lỗ (đồng)"}

    def fmt(c, v):
        if isinstance(v, str):
            return v
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "–"
        if c in money:
            return D.fmt_num(v)
        if c == "Số mã":
            return str(int(v))
        return D.fmt_pct(v)

    with plt.rc_context({"font.family": "DejaVu Sans"}), PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "Báo cáo kịch bản và what-if danh mục VN30", fontsize=16, weight="bold")
        y = 0.91
        for k, v in list(meta.items()) + [("Lưu ý", DISCLAIMER)]:
            v = D.fmt_num(v, 2 if isinstance(v, float) and abs(v) < 1000 else 0) if isinstance(v, (int, float)) else str(v)
            fig.text(0.07, y, str(k), fontsize=9, weight="bold")
            for ln in textwrap.wrap(v, 62) or [""]:
                fig.text(0.42, y, ln, fontsize=9)
                y -= 0.019
            y -= 0.006
        pdf.savefig(fig)
        plt.close(fig)
        _table_pages(pdf, "Quyết định theo kịch bản", tab.reset_index(), lambda c, v: "\n".join(textwrap.wrap(str(v), 18)),
                     rows=20)
        _table_pages(pdf, "Rủi ro theo kịch bản (kỳ H)", num.rename(columns=SCEN_COLS).reset_index(names="Kịch bản"), fmt)
        wt = w.fillna(0.0)
        wt = wt[(wt.abs() >= 0.005).any(axis=1)]
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        fig.suptitle("Tỷ trọng quyết định theo kịch bản", fontsize=14, weight="bold", x=0.07, ha="left")
        if wt.empty:
            ax.text(0.5, 0.5, "Không có mã nào có tỷ trọng đáng kể.", ha="center")
            ax.axis("off")
        else:
            colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
            wt.mul(100).plot.barh(ax=ax, color=[colors[i % len(colors)] for i in range(len(wt.columns))])
            ax.invert_yaxis()
            ax.set_xlabel("Tỷ trọng (%)")
        pdf.savefig(fig)
        plt.close(fig)
        if mc is not None and len(mc):
            _table_pages(pdf, "Monte Carlo lãi/lỗ kỳ H", mc.rename(columns=MC_COLS).reset_index(names="Kịch bản"), fmt)
    return buf.getvalue()


def orders_csv(rec, lot=100):
    """CSV bảng lệnh của khuyến nghị (UTF-8 có BOM)."""
    return _tables(rec, lot)[2].to_csv(index=False).encode("utf-8-sig")


def weights_csv(w):
    """CSV tỷ trọng (mã × cột) mã hoá UTF-8 có BOM để Excel đọc đúng tiếng Việt."""
    return w.reset_index(names="Mã").to_csv(index=False).encode("utf-8-sig")


WI_PCT = {"Tỷ trọng tối đa một mã", "Tỷ trọng tối đa một ngành", "Lợi suất kỳ vọng", "Độ lệch chuẩn", "Tỷ trọng tiền mặt"}
WI_MONEY = {"VaR 95% (đồng)", "CVaR 95% (đồng)"}
ORDER_COLS = ["Mã", "Chiều", "Số cổ phiếu", "Giá trị ước tính (đồng)"]


def _whatif_format(sheet, col, row_label):
    if sheet == "So sánh" and col != "Chỉ số":
        return "0.00%" if row_label in WI_PCT else "#,##0" if row_label in WI_MONEY else None
    if sheet == "Tỷ trọng":
        return "0.00%"
    if sheet.startswith("Lệnh"):
        return "#,##0"
    return None


def orders_frame(orders):
    """Bảng lệnh (Mã, Chiều, Số cổ phiếu, Giá trị ước tính) từ list Order."""
    return pd.DataFrame([{"Mã": o.ticker, "Chiều": "Mua" if o.side == "BUY" else "Bán", "Số cổ phiếu": o.shares,
                          "Giá trị ước tính (đồng)": o.est_value} for o in orders], columns=ORDER_COLS)


def whatif_to_excel(cmp, wt, orders, meta):
    """Excel what-if: Tham số, So sánh (chỉ số × Hiện tại/Thử/Chênh lệch, số thực có định dạng % và đồng),
    Tỷ trọng (mã × Hiện tại/Thử/Chênh lệch), Lệnh theo thông số thử."""
    wt = wt.assign(**{"Chênh lệch": wt["Thử"] - wt["Hiện tại"]}) if {"Hiện tại", "Thử"} <= set(wt.columns) else wt
    return _workbook([("Tham số", list(meta.items()) + [("Lưu ý", DISCLAIMER)]),
                      ("So sánh", cmp.reset_index(names="Chỉ số")),
                      ("Tỷ trọng", wt.reset_index(names="Mã")),
                      ("Lệnh theo thông số thử", orders_frame(orders))], _whatif_format)


def whatif_csv(cmp):
    """CSV bảng so sánh what-if (UTF-8 có BOM)."""
    return cmp.reset_index(names="Chỉ số").to_csv(index=False).encode("utf-8-sig")


def whatif_to_pdf(show, wt, orders, meta):
    """PDF what-if: tham số, bảng so sánh (chuỗi đã định dạng như trên trang), biểu đồ tỷ trọng hiện tại/thử, bảng lệnh."""
    buf = io.BytesIO()
    with plt.rc_context({"font.family": "DejaVu Sans"}), PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "Báo cáo what-if thông số rủi ro", fontsize=16, weight="bold")
        y = 0.91
        for k, v in list(meta.items()) + [("Lưu ý", DISCLAIMER)]:
            v = D.fmt_num(v, 2 if isinstance(v, float) and abs(v) < 1000 else 0) if isinstance(v, (int, float)) else str(v)
            fig.text(0.07, y, str(k), fontsize=9, weight="bold")
            for ln in textwrap.wrap(v, 62) or [""]:
                fig.text(0.42, y, ln, fontsize=9)
                y -= 0.019
            y -= 0.006
        pdf.savefig(fig)
        plt.close(fig)
        _table_pages(pdf, "So sánh thiết lập hiện tại và thông số thử", show.reset_index(names="Chỉ số"), lambda c, v: str(v))
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        fig.suptitle("Tỷ trọng từng mã: hiện tại và thử", fontsize=14, weight="bold", x=0.07, ha="left")
        if wt.empty:
            ax.text(0.5, 0.5, "Không có mã nào có tỷ trọng đáng kể.", ha="center")
            ax.axis("off")
        else:
            wt.mul(100).plot.barh(ax=ax, color=["#0072B2", "#009E73"][:len(wt.columns)])
            ax.invert_yaxis()
            ax.set_xlabel("Tỷ trọng (%)")
        pdf.savefig(fig)
        plt.close(fig)
        _table_pages(pdf, "Lệnh theo thông số thử", orders_frame(orders),
                     lambda c, v: D.fmt_num(v) if c in ("Số cổ phiếu", "Giá trị ước tính (đồng)") else str(v))
    return buf.getvalue()


def monitor_to_excel(pos, drift, warns, hist, meta):
    """Excel trang Theo dõi: Tóm tắt, Vị thế (lãi/lỗ theo mã), Tỷ trọng (hiện tại/mục tiêu/lệch nếu có), Cảnh báo, Lịch sử NAV."""
    pos_vi = pos.rename(columns={"ticker": "Mã", "shares": "Số cổ phiếu", "price": "Giá (đồng)", "value": "Giá trị (đồng)",
                                 "base": "Giá so sánh (đồng)", "from_cost": "Theo giá vốn", "pnl": "Lãi/lỗ (đồng)", "pnl_pct": "Lãi/lỗ (%)"})
    sheets = [("Tóm tắt", list(meta.items()) + [("Lưu ý", DISCLAIMER)]), ("Vị thế", pos_vi)]
    if drift is not None:
        sheets.append(("Tỷ trọng", drift.rename(columns={"current": "Hiện tại", "target": "Mục tiêu", "drift": "Lệch"})
                       .reset_index(names="Mã")))
    sheets.append(("Cảnh báo", pd.DataFrame([{"Mức": "Vượt trần" if k == "tran" else "Lệch mục tiêu" if k == "lech" else "Lãi/lỗ",
                                              "Nội dung": m} for k, m in warns], columns=["Mức", "Nội dung"])))
    if hist is not None and len(hist):
        sheets.append(("Lịch sử NAV", hist.reset_index().rename(columns={"time": "Thời điểm", "nav": "NAV (đồng)", "pnl": "Lãi/lỗ (đồng)"})))
    return _workbook(sheets)
