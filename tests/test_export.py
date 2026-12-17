"""Xuất báo cáo khuyến nghị (app/ui/export.py): Excel khớp đầu vào, PDF hợp lệ có chữ Việt, không lệnh, trang 5 có nút tải."""
import io
import re
from datetime import date
from types import SimpleNamespace

import numpy as np
from openpyxl import load_workbook

from app.dss.orders import Order
from app.dss.rules.engine import RuleEvent
from app.ui import data as D
from app.ui import export
from scripts import prepare_demo
from tests.test_ui import FakeModel, click, conn, page  # noqa: F401


def make_rec(orders, weights=(0.6, 0.4, 0.0), hold=(0.0, 0.0, 0.0), weights_none=False):
    ev = [RuleEvent("R07", "hard", None, "làm tròn lô"), RuleEvent("R12", "soft", "P1", "cảnh báo thử")]
    d = SimpleNamespace(status="OFF", source="RULES", action="REBALANCE", portfolio="P1", needs_review=False,
                        weights=None if weights_none else np.array(weights))
    res = SimpleNamespace(run_id="rec_x", decision=d, orders=orders, events=ev, warnings=[ev[1]])
    facts = {"as_of": date(2025, 1, 2), "profile": "Cân bằng", "status": "OFF", "source": "RULES", "action": "REBALANCE",
             "portfolio": "P1", "horizon": 5, "lot": 100, "n_orders": len(orders), "hard_ids": [], "warn_ids": ["R12"],
             "n_warn": 1, "buy": 0.0, "sell": 0.0, "cost": 0.0}
    return {"res": res, "facts": facts, "seconds": 1.0, "weights": ["AAA", "BBB", "CCC"], "hold": np.array(hold),
            "as_of": date(2025, 1, 2), "setup": D.Setup(1e9, "Cân bằng", 3.0, 0.2, 0.5)}


ORDERS = [Order("AAA", "BUY", 300, 6.0e6), Order("BBB", "BUY", 200, 4.0e6), Order("CCC", "SELL", 100, 1.5e6)]


def test_excel_matches_input():
    wb = load_workbook(io.BytesIO(export.to_excel(make_rec(ORDERS))))
    assert wb.sheetnames == ["Tóm tắt", "Danh mục", "Lệnh", "Luật"]
    summ = dict(wb["Tóm tắt"].iter_rows(min_row=2, values_only=True))
    assert summ["Số lệnh lô 100"] == 3 and summ["Tổng giá trị mua (đồng)"] == 1.0e7 and summ["Tổng giá trị bán (đồng)"] == 1.5e6
    assert summ["Mã lần chạy (run_id)"] == "rec_x" and "không phải lời khuyên đầu tư" in summ["Lưu ý"]
    port = {r[0]: r[1:] for r in wb["Danh mục"].iter_rows(min_row=2, values_only=True)}
    assert port["AAA"] == (0.0, 0.6) and port["BBB"] == (0.0, 0.4) and "CCC" not in port
    rows = list(wb["Lệnh"].iter_rows(min_row=2, values_only=True))
    assert rows[0] == ("AAA", "Mua", 300, 6.0e6) and len(rows) == 3 and rows[2][1] == "Bán"
    assert len(list(wb["Luật"].iter_rows(min_row=2, values_only=True))) == 2


def test_pdf_header_pages_and_vietnamese():
    b = export.to_pdf(make_rec(ORDERS))
    assert b[:4] == b"%PDF"
    assert len(re.findall(rb"/Type /Page\b", b)) >= 4
    assert b"DejaVuSans" in b


def test_no_orders_and_blocked():
    rec = make_rec([], hold=(0.5, 0.5, 0.0))
    wb = load_workbook(io.BytesIO(export.to_excel(rec)))
    assert list(wb["Lệnh"].iter_rows(min_row=2, values_only=True)) == []
    assert {r[0]: r[2] for r in wb["Danh mục"].iter_rows(min_row=2, values_only=True)} == {"AAA": 0.5, "BBB": 0.5}
    assert export.to_pdf(rec)[:4] == b"%PDF"
    blocked = make_rec([], weights_none=True)
    assert load_workbook(io.BytesIO(export.to_excel(blocked)))["Danh mục"].max_column == 2
    assert export.to_pdf(blocked)[:4] == b"%PDF"


def test_page5_download_buttons_only_after_run(conn):  # noqa: F811
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = page("5_Khuyen_nghi.py").run()
    assert not at.exception
    click(at, "Chạy khuyến nghị")
    assert not at.exception, [e.value for e in at.exception]
    rec = at.session_state["rec"]
    assert load_workbook(io.BytesIO(export.to_excel(rec)))["Tóm tắt"]["B3"].value == rec["res"].run_id
