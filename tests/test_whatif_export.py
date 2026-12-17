"""Trang 4 — tab What-if tham số: cột chênh lệch, xuất Excel/PDF/CSV và nút tải trên trang."""
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from app.ui import export
from app.ui import scenario as SC
from scripts import prepare_demo
from tests.test_ui import FakeModel, conn, page  # noqa: F401


def _cmp():
    return pd.DataFrame({"Hiện tại": {"Hồ sơ": "Cân bằng", "λ": 3.0, "Lợi suất kỳ vọng": 0.01, "VaR 95% (đồng)": 1.0e6, "Số lệnh": 0},
                         "Thử": {"Hồ sơ": "Thận trọng", "λ": 6.0, "Lợi suất kỳ vọng": 0.004, "VaR 95% (đồng)": 6.0e5, "Số lệnh": 3}},
                        dtype=object)


def test_whatif_delta_numeric_rows_only():
    d = SC.whatif_delta(_cmp())
    assert np.isnan(d["Hồ sơ"]) and d["λ"] == 3.0 and np.isclose(d["Lợi suất kỳ vọng"], -0.006)
    assert d["VaR 95% (đồng)"] == -4.0e5 and d["Số lệnh"] == 3


def test_whatif_excel_pdf_csv():
    cmp = _cmp()
    cmp["Chênh lệch"] = SC.whatif_delta(cmp)
    wt = pd.DataFrame({"Hiện tại": [0.6, 0.4], "Thử": [0.5, 0.2]}, index=["AAA", "BBB"])
    orders = [SimpleNamespace(ticker="BBB", side="SELL", shares=200, est_value=5.0e6)]
    meta = {"Ngày dữ liệu": "25/11/2026", "Hồ sơ (hiện tại → thử)": "Cân bằng → Thận trọng"}
    wb = load_workbook(io.BytesIO(export.whatif_to_excel(cmp, wt, orders, meta)))
    assert wb.sheetnames == ["Tham số", "So sánh", "Tỷ trọng", "Lệnh theo thông số thử"]
    rows = {r[0].value: r for r in wb["So sánh"].iter_rows(min_row=2)}
    assert rows["Lợi suất kỳ vọng"][1].value == 0.01 and rows["Lợi suất kỳ vọng"][1].number_format == "0.00%"
    assert rows["VaR 95% (đồng)"][3].value == -4.0e5 and rows["VaR 95% (đồng)"][3].number_format == "#,##0"
    assert rows["Hồ sơ"][3].value is None
    assert [c.value for c in wb["Tỷ trọng"][1]] == ["Mã", "Hiện tại", "Thử", "Chênh lệch"]
    assert np.isclose(wb["Tỷ trọng"]["D3"].value, -0.2)
    assert list(next(wb["Lệnh theo thông số thử"].iter_rows(min_row=2, values_only=True))) == ["BBB", "Bán", 200, 5.0e6]
    assert dict(wb["Tham số"].iter_rows(min_row=2, values_only=True))["Lưu ý"] == export.DISCLAIMER
    show = cmp.astype(str)
    pdf = export.whatif_to_pdf(show, wt, orders, meta)
    assert pdf[:4] == b"%PDF" and b"DejaVuSans" in pdf
    assert export.whatif_to_pdf(show, wt.iloc[:0], [], meta)[:4] == b"%PDF"
    assert export.whatif_csv(cmp).decode("utf-8-sig").splitlines()[0] == "Chỉ số,Hiện tại,Thử,Chênh lệch"


def test_page4_whatif_downloads_and_main_excel_sheet(conn):  # noqa: F811
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = page("4_Kich_ban.py", timeout=120)
    at.session_state["ui_mode"] = "Chuyên gia"
    at.run()
    labels = {d.label for d in at.get("download_button")}
    assert "Tải Excel what-if" not in labels
    at.number_input(key=next(w.key for w in at.number_input if w.key and w.key.startswith("wi_lam_"))).set_value(8.0).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {d.label for d in at.get("download_button")}
    assert {"Tải Excel what-if", "Tải PDF what-if", "Tải CSV so sánh", "Tải Excel"} <= labels
    assert any("Đã đổi" in m.value and "λ" in m.value for m in at.markdown)
    assert {"Phương án", "VaR 95% (đồng)"} <= {m.label for m in at.metric}
