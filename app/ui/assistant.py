"""Trợ lý hỏi đáp: mô hình ngôn ngữ qua OpenRouter (API chat, gọi công cụ) + công cụ CHỈ ĐỌC trạng thái hệ thống.

Bất biến:
- Trợ lý không tạo/sửa tỷ trọng, không đặt lệnh, không phê duyệt: chỉ có công cụ đọc (`TOOLS`). Khuyến nghị lấy từ đúng quy trình của
  trang Khuyến nghị (phương án → 9 luật cứng → hệ luật, Jev OFF) nhưng KHÔNG ghi DB (`preview`).
- Mọi số trong câu trả lời phải lấy từ kết quả công cụ (lời nhắc hệ thống); `unverified_numbers` liệt kê số trong câu trả lời không tìm
  thấy trong kết quả công cụ (của lượt này và các lượt trước cùng hội thoại, tham số `known`) để giao diện cảnh báo.
- Cảnh báo mềm gửi cho mô hình tách riêng phần của danh mục được khuyến nghị và phần của các phương án khác (`split_warnings`).
- Lỗi (thiếu khoá, HTTP, hết ngân sách, quá số vòng, JSON hỏng) → `Reply(ok=False, reason=...)`, không ném; giao diện dùng câu trả lời
  mẫu không cần mô hình ngôn ngữ (`offline_answer`).
- Khoá chỉ đọc từ `OPENROUTER_API_KEY`, không vào log/DB/thông báo. Chi phí theo `usage.cost` (thiếu → ước theo giá trong settings),
  cộng dồn ở `dss.assistant_calls`, chặn khi tổng ≥ `ASSISTANT_BUDGET_USD` (không đặt → `assistant.budget_usd` trong settings).
- Jev là bước ra quyết định chính; trợ lý chỉ giải thích. Công cụ về Jev và kết quả backtest đọc đúng run của hệ thống cuối
  (`jevE_<stamp>_*`, `jevS_<stamp>_*`, stamp trong `config/jev_thresholds_v4.yaml`).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime

import httpx
import numpy as np
import pandas as pd

from app.backtest import jev_backtest as JB
from app.backtest import jev_eval as JE
from app.backtest import jev_v4_report as JV4
from app.backtest import report
from app.config import ROOT, load_rules, load_settings
from app.db import engine, repository
from app.dss.decision.jev_gate import run_gate
from app.dss.optimization.candidates import generate_candidates
from app.dss.orders import make_orders
from app.dss.session import SessionResult
from app.ui import basic
from app.ui import data as D

log = logging.getLogger(__name__)
ENV_KEY, ENV_BUDGET = "OPENROUTER_API_KEY", "ASSISTANT_BUDGET_USD"
DDL = ("CREATE TABLE IF NOT EXISTS dss.assistant_calls (call_id VARCHAR PRIMARY KEY, created_at TIMESTAMP DEFAULT current_timestamp, "
       "model VARCHAR, question VARCHAR, answer VARCHAR, tools JSON, rounds INTEGER, input_tokens INTEGER, output_tokens INTEGER, "
       "usd DOUBLE, cost_estimated BOOLEAN, status VARCHAR, reason VARCHAR, latency_ms DOUBLE)")

SYSTEM = (
    "Bạn là Trợ lý của hệ hỗ trợ quyết định danh mục cổ phiếu VN30 (DSS VN30). Trả lời bằng tiếng Việt, ngắn gọn (tối đa khoảng 150 "
    "chữ trừ khi được hỏi chi tiết), dễ hiểu với nhà đầu tư cá nhân.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ dùng số liệu lấy từ công cụ. Gọi công cụ trước khi nêu bất kỳ con số nào và chép số đúng như công cụ trả về (đã định dạng "
    "kiểu Việt Nam). Công cụ không có dữ liệu thì nói rõ hệ thống chưa có, không ước đoán.\n"
    "2. Bạn không tạo, sửa hay đề xuất tỷ trọng, số cổ phiếu hay lệnh nào khác với khuyến nghị của hệ thống (công cụ xem_khuyen_nghi). "
    "Không đặt lệnh, không phê duyệt thay người dùng. Người dùng muốn danh mục khác thì hướng dẫn đổi hồ sơ rủi ro hoặc giới hạn ở trang "
    "Thiết lập rồi chạy lại khuyến nghị; mọi phương án đều phải qua 9 luật cứng của hệ thống.\n"
    "3. Lợi suất kỳ vọng là ước lượng của mô hình, kết quả backtest là quá khứ: không hứa hẹn lợi nhuận.\n"
    "4. Chỉ trả lời trong phạm vi rổ VN30 và hệ thống này; câu hỏi ngoài phạm vi thì từ chối lịch sự.\n"
    "5. Không nhắc tên công cụ, JSON hay mã nội bộ trong câu trả lời; dùng tên tiếng Việt của phương án và chiến lược.\n"
    "6. Jev là bước ra quyết định chính của hệ thống: ở mỗi mốc Jev cho biết có nên chuyển sang phương án đã qua luật cứng hay giữ "
    "danh mục; hệ luật chỉ quyết định khi Jev không đủ tin cậy, không được hỏi hoặc lỗi. Nguồn quyết định của từng trường hợp có trong "
    "kết quả công cụ. Bạn chỉ giải thích quyết định và kết quả đã có, không tự đưa ra quyết định hay khuyến nghị khác.")


def _tool(name, desc, props=None, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {}, "required": list(required), "additionalProperties": False}}}


TOOLS = [
    _tool("xem_trang_thai_du_lieu", "Ngày dữ liệu giá mới nhất, số phiên bị trễ, số mã có giá, cờ chất lượng dữ liệu."),
    _tool("xem_thiet_lap", "Thiết lập hiện tại của người dùng: vốn, hồ sơ rủi ro, giới hạn tỷ trọng, cổ phiếu đang giữ và giá trị."),
    _tool("xem_khuyen_nghi", "Khuyến nghị của hệ thống cho phiên kế tiếp (hệ luật, đã qua luật cứng): hành động, phương án, lệnh cần đặt, "
          "lợi suất kỳ vọng, độ lệch chuẩn, VaR, cảnh báo."),
    _tool("xem_phuong_an", "Các phương án danh mục ứng viên với lợi suất kỳ vọng, độ lệch chuẩn, chi phí, kết quả luật cứng."),
    _tool("xem_thi_truong", "Tổng quan thị trường VN30 theo kỳ: lợi suất chỉ số, độ rộng, mã tăng/giảm mạnh, ngành, biến động.",
          {"ky": {"type": "string", "enum": list(D.PERIODS), "description": "W = tuần, M = tháng, Q = quý"}}, ["ky"]),
    _tool("xem_ma", "Thông tin một mã cổ phiếu: giá đóng cửa, lợi suất 20 phiên, ngành, có trong VN30 không, nhận định của mô hình, "
          "số cổ phiếu đang giữ.", {"ma": {"type": "string", "description": "mã cổ phiếu, ví dụ FPT"}}, ["ma"]),
    _tool("xem_ket_qua_backtest", "Kết quả kiểm định lịch sử (backtest) của các chiến lược: lợi suất năm, biến động, Sharpe, sụt giảm tối đa."),
    _tool("xem_luat", "Danh sách 14 luật an toàn của hệ thống (9 luật cứng, 5 luật mềm) và ý nghĩa."),
    _tool("giai_thich_thuat_ngu", "Chú giải các thuật ngữ (Sharpe, VaR, Black–Litterman, view, Jev, beta...)."),
    _tool("xem_danh_gia_jev", "Vai trò của Jev (bước ra quyết định chính) và kết quả kiểm định lịch sử của Jev: số mốc Jev quyết định, "
          "xác suất Jev trả lời, Jev có phân biệt được mốc nên chuyển với mốc nên giữ không, so với hệ luật, kết luận."),
    _tool("giai_thich_quyet_dinh", "Quyết định của Jev trong kiểm định lịch sử ở một mốc tái cân bằng: Jev được hỏi gì, trả lời xác suất bao "
          "nhiêu, vì sao chuyển hay giữ, hệ luật sẽ chọn gì, kết quả thực tế sau kỳ giữ.",
          {"ngay": {"type": "string", "description": "ngày dạng dd/mm/yyyy, lấy mốc gần nhất không sau ngày này; để trống = mốc cuối"},
           "nhanh": {"type": "string", "enum": ["B3", "B4"], "description": "B3 = nhận định LSTM, B4 = nhận định Hypernetwork-LSTM"}}),
    _tool("xem_kiem_dinh", "Đóng góp của từng tầng (Black–Litterman, Hypernetwork, hệ luật, Jev) vào Sharpe kèm p kiểm định, khoảng tin "
          "cậy 95% và Deflated Sharpe của các chiến lược."),
]


@dataclass
class ToolContext:
    """Ngữ cảnh cho công cụ: kết nối DB, thiết lập người dùng, ngày hôm nay; bundle/khuyến nghị tính lười và nhớ lại trong lượt."""
    conn: object
    setup: object
    today: date = field(default_factory=date.today)
    bundle_fn: object = None
    _bundle: object = None
    _preview: object = None

    @property
    def bundle(self):
        """Gói DSS cho thiết lập hiện tại (tính một lần)."""
        if self._bundle is None:
            if self.bundle_fn is not None:
                self._bundle = self.bundle_fn()
            else:
                _, views = D.load_live_views(self.conn)
                self._bundle = D.build_bundle(self.conn, self.setup, views, self.today)
        return self._bundle

    @property
    def preview(self):
        """(phương án, SessionResult) như trang Khuyến nghị nhưng không ghi DB (tính một lần)."""
        if self._preview is None:
            self._preview = preview(self.bundle)
        return self._preview


def preview(b):
    """Đúng chuỗi bước của `session.decide_session` (phương án → cổng luật/Jev OFF → lệnh) nhưng không ghi DB."""
    cands = generate_candidates(b.ctx, b.mu, b.sigma, b.inp.pi, b.inp.hist, settings=b.cfg["settings"])
    d = run_gate(b.ctx, cands, None, b.cfg)
    events, orders = list(d.events), []
    if d.source != "BLOCKED" and d.weights is not None:
        orders, ev = make_orders(d.weights, b.ctx, b.cfg)
        events += ev
    return cands, SessionResult("assistant_preview", d, orders, events, [e for e in events if e.severity == "soft"])


def _rule_desc():
    return {r["id"]: r["desc"] for r in load_rules()["rules"]}


def t_data_status(ctx):
    """Trạng thái dữ liệu."""
    s = D.data_status(ctx.conn, ctx.today)
    fr = s["flag_rows"]
    latest_flagged = sorted(fr.loc[pd.to_datetime(fr["date"]).dt.date == s["latest"], "ticker"].astype(str)) if len(fr) else []
    return {"ngay_du_lieu_moi_nhat": D.fmt_date(s["latest"]), "so_phien_tre": int(s["lag"]), "so_ma_co_gia": int(s["n_latest"]),
            "so_dong_gia_lich_su_bi_gan_co": {str(r["cờ"]): int(r["số_dòng"]) for _, r in s["flag_counts"].iterrows()},
            "ma_bi_gan_co_o_phien_moi_nhat": latest_flagged,
            "ghi_chu": "Dữ liệu trễ quá 1 phiên thì hệ thống khoá khuyến nghị cho tới khi cập nhật. so_dong_gia_lich_su_bi_gan_co là số "
                       "dòng giá trong toàn bộ lịch sử (từ 2015) bị gắn cờ chất lượng, không phải số mã đang có vấn đề; mã bị gắn cờ ở "
                       "phiên mới nhất (ma_bi_gan_co_o_phien_moi_nhat) bị đặt tỷ trọng 0 theo luật cứng R02."}


def t_setup(ctx):
    """Thiết lập hiện tại và giá trị cổ phiếu đang giữ theo giá đóng cửa gần nhất."""
    s, c = ctx.setup, ctx.bundle.ctx
    nav = float(c.nav) if c.nav else float("nan")
    held = [{"ma": t, "so_co_phieu": D.fmt_num(n), "gia_tri_dong": D.fmt_num(n * c.prices[c.tickers.index(t)]),
             "ty_trong": D.fmt_pct(n * c.prices[c.tickers.index(t)] / nav)}
            for t, n in s.holdings if t in c.tickers]
    return {"von_dong": D.fmt_num(s.capital), "ho_so_rui_ro": s.profile, "he_so_ngai_rui_ro_lambda": D.fmt_num(s.risk_lambda, 1),
            "tran_ty_trong_moi_ma": D.fmt_pct(s.w_max, 0), "tran_ty_trong_nganh": D.fmt_pct(s.g_max, 0),
            "mo_hinh_nhan_dinh": {"B4": "Hypernetwork-LSTM", "B3": "LSTM", "none": "không dùng"}.get(s.view_model, s.view_model),
            "co_phieu_dang_giu": held, "tien_mat_dong": D.fmt_num(c.cash), "ty_trong_tien_mat": D.fmt_pct(c.cash / nav),
            "tong_gia_tri_danh_muc_dong": D.fmt_num(nav), "ngay_gia": D.fmt_date(c.as_of),
            "ghi_chu": "Tỷ trọng tính trên tổng giá trị danh mục (cổ phiếu theo giá đóng cửa ngày giá + tiền mặt)."}


def split_warnings(events, chosen, desc):
    """Cảnh báo mềm tách theo đối tượng: (của danh mục được khuyến nghị hoặc cả phiên, của phương án KHÁC kèm tên phương án).
    Tách để mô hình không nhận cảnh báo CVaR của phương án Thận trọng là của danh mục đang giữ."""
    mine, other = [], []
    for e in events:
        text = desc.get(e.rule_id, e.rule_id) + ": " + D.fmt_msg(e.message)
        if e.candidate in (None, "FINAL", chosen):
            mine.append(text)
        else:
            other.append(f"phương án {D.PORTFOLIO_VI.get(e.candidate, e.candidate)}: {text}")
    return mine, other


def t_recommendation(ctx):
    """Khuyến nghị (không ghi DB) kèm diễn giải bằng lời của trang Khuyến nghị."""
    b = ctx.bundle
    _, res = ctx.preview
    d, f = res.decision, D.facts_of(b, res)
    desc = _rule_desc()
    mine, other = split_warnings(res.warnings, d.portfolio, desc)
    out = {"ngay_du_lieu": D.fmt_date(b.ctx.as_of), "ho_so": b.ctx.profile,
           "hanh_dong": D.ACTION_VI.get(d.action, d.action or "–"),
           "phuong_an": D.PORTFOLIO_VI.get(d.portfolio, d.portfolio or "–"),
           "nguon_quyet_dinh": {"RULES": "hệ luật an toàn", "JEV": "Jev", "BLOCKED": "bị chặn"}.get(d.source, d.source),
           "can_xem_xet_thu_cong": bool(d.needs_review), "dien_giai": D.explain_plain(f),
           "lenh": [{"ma": o.ticker, "chieu": "Mua" if o.side == "BUY" else "Bán", "so_co_phieu": D.fmt_num(o.shares),
                     "gia_tri_uoc_tinh_dong": D.fmt_num(o.est_value)} for o in res.orders],
           "canh_bao_nhe": mine, "canh_bao_phuong_an_khac": other,
           "ghi_chu_canh_bao": "canh_bao_nhe là cảnh báo của danh mục được khuyến nghị hoặc của cả phiên. canh_bao_phuong_an_khac là "
                               "cảnh báo của các phương án KHÔNG được chọn (ghi tên phương án ở đầu), không phải của danh mục khuyến nghị.",
           "nhan_dinh_mo_hinh": b.view_note}
    if d.source == "BLOCKED":
        out["ly_do_bi_chan"] = sorted({desc.get(e.rule_id, e.rule_id) + ": " + D.fmt_msg(e.message)
                                       for e in res.events if e.severity == "hard"})[:5]
    if "vol" in f:
        light, text = basic.risk_light(f["vol"], basic.market_vol(b))
        out.update({"ky_giu_phien": f["horizon"], "loi_suat_ky_vong_ky": D.fmt_pct(f["exp_ret"]), "do_lech_chuan_ky": D.fmt_pct(f["vol"]),
                    "den_rui_ro": f"{light} ({text})", "var95_ky_dong": D.fmt_num(basic.var_vnd(f["vol"], b.ctx.nav)),
                    "ma_lon_nhat": [{"ma": t, "ty_trong": D.fmt_pct(w)} for t, w in f["top"]]})
    if res.orders:
        out.update({"tong_mua_dong": D.fmt_num(f["buy"]), "tong_ban_dong": D.fmt_num(f["sell"]), "phi_thue_uoc_tinh_dong": D.fmt_num(f["cost"])})
    return out


def t_candidates(ctx):
    """Bảng phương án ứng viên."""
    cands, res = ctx.preview
    tbl = D.candidate_table(cands, res.events).reset_index()
    tbl["Phương án"] = tbl["Phương án"].map(lambda n: D.PORTFOLIO_VI.get(n, n))
    return {"phuong_an": tbl.drop(columns=["HHI"]).to_dict("records"),
            "ghi_chu": "Lợi suất kỳ vọng và độ lệch chuẩn tính cho kỳ giữ danh mục; phương án vi phạm luật cứng không được chọn."}


def t_market(ctx, ky="M"):
    """Tổng quan thị trường kỳ `ky`."""
    ky = ky if ky in D.PERIODS else "M"
    ov = D.market_overview(ctx.conn, ky)
    ir = ov["index_return"]
    sec = ov["sector_return"]
    return {"ky": D.PERIODS[ky], "tu_ngay": D.fmt_date(ov["period_start"]), "den_ngay": D.fmt_date(ov["period_end"]),
            "loi_suat_vn30_index": D.fmt_pct(ir.get("VN30")), "loi_suat_vnindex": D.fmt_pct(ir.get("VNINDEX")),
            "ty_le_ma_vn30_tang": D.fmt_pct(ov["breadth"], 0), "bien_dong_vn30_20_phien_nam_hoa": D.fmt_pct(ov["vol20"].get("VN30"), 1),
            "tang_manh_nhat": {t: D.fmt_pct(v) for t, v in ov["top_gain"].items()},
            "giam_manh_nhat": {t: D.fmt_pct(v) for t, v in ov["top_loss"].items()},
            "nganh": {} if sec is None else {str(k): D.fmt_pct(v) for k, v in sec.items()}}


def t_ticker(ctx, ma=""):
    """Thông tin một mã."""
    t = str(ma).strip().upper()
    as_of = D.latest_date(ctx.conn)
    px = repository.load_panel(as_of, conn=ctx.conn)
    if t not in px.columns:
        return {"loi": f"không có mã {t} trong dữ liệu (chỉ có các mã từng thuộc VN30)"}
    s = px[t].dropna()
    members = set(repository.load_members(as_of, conn=ctx.conn))
    out = {"ma": t, "nganh": str(repository.load_sectors(ctx.conn).get(t, "–")), "thuoc_vn30_hien_hanh": t in members,
           "gia_dong_cua": D.fmt_num(float(s.iloc[-1])) if len(s) else "–",
           "ngay_gia": D.fmt_date(s.index[-1]) if len(s) else "–",
           "loi_suat_20_phien": D.fmt_pct(float(s.iloc[-1] / s.iloc[-21] - 1)) if len(s) > 20 else "–",
           "so_co_phieu_dang_giu": D.fmt_num(ctx.setup.held.get(t, 0))}
    v = ctx.bundle.view
    if v is not None and t in v.tickers:
        i = v.tickers.index(t)
        h = ctx.bundle.cfg["settings"]["portfolio"]["rebalance_every_h"]
        out["nhan_dinh_mo_hinh"] = {"mo_hinh": v.model, "ngay": D.fmt_date(v.as_of),
                                    f"loi_suat_du_bao_{h}_phien" + ("_so_voi_trung_binh_ro" if getattr(v, "relative", False) else ""):
                                        D.fmt_pct(float(np.expm1(v.q[i]))),
                                    "duoc_dung": bool(v.kept[i]),
                                    "giai_thich": "chỉ dùng khi mô hình dự báo mã này tốt hơn mức nền (kỹ năng S > 0)"}
    return out


def _jev_v4():
    """(stamp, ngưỡng) của cổng Jev trong hệ thống cuối; một nguồn duy nhất là `config/jev_thresholds_v4.yaml`."""
    th, cal = JB.load_thresholds_v4()
    return cal["stamp"], th


def backtest_runs(conn):
    """{chiến lược: lần chạy} như `report.latest_runs`, riêng J và J_B4 lấy run ENFORCE của hệ thống cuối (`jevE_<stamp>_*`) nếu có.
    `latest_runs` chỉ giữ run Jev cùng bộ câu hỏi với cấu hình ứng dụng nên trả run Jev cũ thay cho run v4 của hệ thống cuối."""
    runs = {r["strategy"]: r for r in report.latest_runs(conn, "all")}
    stamp = _jev_v4()[0]
    for s in ("J", "J_B4"):
        row = conn.cursor().execute("SELECT m.metrics, r.created_at FROM dss.backtest_metrics m JOIN dss.runs r USING (run_id) "
                                    "WHERE m.run_id = ? AND m.strategy = ?", [f"jevE_{stamp}_{s}", s]).fetchone()
        if row:
            runs[s] = {"run_id": f"jevE_{stamp}_{s}", "strategy": s, "metrics": json.loads(row[0]), "created_at": row[1]}
    return runs


def t_backtest(ctx):
    """Chỉ số chính của lần chạy backtest mới nhất cho mỗi chiến lược (Jev: run của hệ thống cuối)."""
    rows = [r for r in backtest_runs(ctx.conn).values() if not str(r["strategy"]).endswith("_shadow")]
    rows.sort(key=lambda r: -float((r["metrics"].get("performance") or {}).get("sharpe") or float("-inf")))
    out = []
    for r in rows:
        p = r["metrics"].get("performance") or {}
        if not p:
            continue
        item = {"chien_luoc": D.strategy_label(r["strategy"]), "loi_suat_nam": D.fmt_pct(p.get("ann_return")),
                "bien_dong_nam": D.fmt_pct(p.get("ann_vol")), "sharpe": D.fmt_num(p.get("sharpe"), 2),
                "sut_giam_toi_da": D.fmt_pct(p.get("mdd")), "ngay_chay": str(pd.Timestamp(r["created_at"]).date())}
        if str(r["strategy"]).startswith("J"):
            rate = (r["metrics"].get("operations") or {}).get("rate_JEV")
            item["ty_le_quyet_dinh_theo_jev"] = D.fmt_pct(rate, 0) if rate is not None else "–"
        out.append(item)
    return {"ket_qua": out, "ghi_chu": "Sắp theo Sharpe giảm dần. Kiểm định trên dữ liệu lịch sử, rổ VN30 theo từng thời điểm; kết quả "
                                        "quá khứ không bảo đảm tương lai. Sharpe càng cao càng tốt, sụt giảm tối đa càng nhỏ càng an "
                                        "toàn. Chiến lược Jev có tỷ lệ quyết định theo Jev 0% thì kết quả trùng hệ luật tương ứng."}


SOURCE_VI = {"RULES": "hệ luật an toàn", "JEV": "Jev", "BLOCKED": "bị chặn"}
STATUS_VI = {"PASS": "Jev được chấp nhận", "INCONCLUSIVE": "Jev không được hỏi hoặc chưa đủ tin cậy, hệ luật quyết định",
             "JEV_UNAVAILABLE": "Jev lỗi, hệ luật quyết định", "BLOCKED": "bị chặn bởi luật cứng"}
VIEW_MODEL_VI = {"B3": "LSTM", "B4": "Hypernetwork-LSTM"}
_P_CAL = re.compile(r"p_cal=([0-9.]+)")


def _jev_records(conn, run_id):
    """Bản ghi từng mốc của run Jev `run_id` (`dss.jev_eval`); bảng chưa có → []. Không dùng `JB.load_records` vì hàm đó tạo bảng."""
    cur = conn.cursor()
    if not cur.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = 'dss' AND table_name = 'jev_eval'").fetchone():
        return []
    return [json.loads(x[0]) for x in cur.execute("SELECT record FROM dss.jev_eval WHERE run_id = ? ORDER BY date", [run_id]).fetchall()]


def _sharpe(run):
    return ((run or {}).get("metrics", {}).get("performance") or {}).get("sharpe")


def t_jev_review(ctx):
    """Vai trò và kết quả của Jev trong hệ thống cuối: quyết định thật của run ENFORCE theo nhánh; tiêu chí đăng ký trước từ 2022 tính
    trên run SHADOW đúng như `jev_v4_report.build` (Holm qua hai nhánh); kết luận sinh từ số liệu."""
    stamp, th = _jev_v4()
    bins = th["v4_bins"]
    out = {"vai_tro": ("Jev là bước ra quyết định chính. Ở mỗi mốc tái cân bằng, hệ thống hỏi Jev: chuyển sang phương án đích (phương "
                       "án hệ luật chọn, hoặc phương án cân bằng nếu hệ luật chọn giữ) có tốt hơn giữ danh mục hiện tại trong kỳ giữ tới "
                       "không. Xác suất Jev trả lời được hiệu chỉnh trên dữ liệu đến hết 2021: đạt ngưỡng chuyển thì chuyển, không vượt "
                       "ngưỡng giữ thì giữ; ở giữa hai ngưỡng, Jev lỗi hoặc không được hỏi (giữ danh mục hay phương án đích không qua luật "
                       "cứng) thì hệ luật quyết định. Jev không tạo hay sửa tỷ trọng."),
           "nguong_chuyen": D.fmt_num(th["theta_hi"], 1), "nguong_giu": D.fmt_num(th["theta_lo"], 1),
           "ty_le_moc_chuyen_tot_hon_giu_den_2021": D.fmt_pct(bins["base_rate"], 0), "nhanh": []}
    shadow = {name: _jev_records(ctx.conn, f"jevS_{stamp}_{s}") for name, s, _ in JV4.NAMES}
    res = {name: JV4.evaluate(recs, th) for name, recs in shadow.items() if recs}
    adj = dict(zip(res, JV4.holm([JV4._p_pos(r["d_rules"]) for r in res.values()]), strict=True))
    runs = backtest_runs(ctx.conn)
    for name, _, enforce in JV4.NAMES:
        rid = f"jevE_{stamp}_{enforce}"
        dec = ctx.conn.cursor().execute("SELECT source, action, portfolio, count(*) FROM dss.decisions WHERE run_id = ? GROUP BY ALL "
                                        "ORDER BY 4 DESC", [rid]).fetchall()
        if not dec:
            continue
        n = sum(r[3] for r in dec)
        item = {"nhanh": VIEW_MODEL_VI[name], "chien_luoc": D.strategy_label(enforce), "so_moc": n,
                "quyet_dinh": [{"nguon": SOURCE_VI.get(s, s), "hanh_dong": D.ACTION_VI.get(a, a), "phuong_an": D.PORTFOLIO_VI.get(pf, pf),
                                "so_moc": k} for s, a, pf, k in dec],
                "vi_pham_luat_cung": (runs.get(enforce, {}).get("metrics", {}).get("operations") or {}).get("hard_violations", "–")}
        p = np.array([x for x in map(JE.trade_p, _jev_records(ctx.conn, rid)) if x is not None])
        note = []
        if len({(a, pf) for _, a, pf, _ in dec}) == 1:
            note.append(f"Cả {n} mốc đều {D.ACTION_VI.get(dec[0][1], dec[0][1])} sang phương án {D.PORTFOLIO_VI.get(dec[0][2], dec[0][2])}.")
        if len(p):
            item.update(so_lan_jev_tra_loi=len(p), xac_suat_jev_trung_vi=D.fmt_num(float(np.median(p)), 2),
                        ty_le_tra_loi_duoi_0_3=D.fmt_pct(float(np.mean(p < 0.3)), 0))
            if min(bins["p"]) >= th["theta_hi"]:
                note.append(f"Sau hiệu chỉnh mọi xác suất đều từ {D.fmt_num(min(bins['p']), 2)} trở lên, không thấp hơn ngưỡng chuyển "
                            f"{D.fmt_num(th['theta_hi'], 1)}, nên mỗi lần Jev được hỏi cổng đều chuyển.")
        if name in res:
            m, v = res[name]["oos"], JV4.verdicts(res[name], adj[name])
            ok = {k: v[k][0] == "ĐẠT" for k in ("K3", "K4", "K5")}
            item["tu_2022"] = {"so_moc": m["n_moc"], "so_moc_jev_tra_loi_co_ket_qua": m["n_asked"], "auc": D.fmt_num(m["auc"], 3),
                               "p_auc": D.fmt_num(m["auc_p"], 3), "loi_ich_tb_moi_ky_cua_cong": D.fmt_pct(m["u_gate"]),
                               "loi_ich_tb_moi_ky_cua_he_luat": D.fmt_pct(m["u_rules"]),
                               "chenh_lech_cong_tru_he_luat": D.fmt_pct(m["value_added_vs_rules"]),
                               "tieu_chi_xac_suat_phan_biet_duoc": v["K3"][0], "tieu_chi_hon_he_luat": v["K4"][0],
                               "tieu_chi_khong_kem_chon_ngau_nhien": v["K5"][0]}
            note.append(f"Từ 2022, xác suất của Jev {'' if ok['K3'] else 'không '}phân biệt được mốc nên chuyển với mốc nên giữ "
                        f"(AUC {D.fmt_num(m['auc'], 3)}); cổng {'' if ok['K4'] else 'không '}hơn hệ luật có ý nghĩa thống kê "
                        f"(chênh lệch lợi ích mỗi kỳ {D.fmt_pct(m['value_added_vs_rules'])}) và "
                        f"{'không kém' if ok['K5'] else 'có thể kém'} cách chọn ngẫu nhiên giữa chuyển và giữ.")
        sj, sb = _sharpe(runs.get(enforce)), _sharpe(runs.get(name))
        if sj is not None and sb is not None and abs(sj - sb) < 5e-7:
            note.append(f"Kết quả của chiến lược Jev trùng {D.strategy_label(name)} (Sharpe {D.fmt_num(sj, 3)})"
                        + (": giá trị đó đến từ việc luôn tái cân bằng, không phải từ khả năng dự báo của Jev."
                           if all(a == "REBALANCE" for _, a, _, _ in dec) else "."))
        note.append("Điều cổng bảo đảm là an toàn: Jev chỉ chọn trong các phương án đã qua luật cứng, câu trả lời không đủ tin cậy bị "
                    "bỏ qua và lỗi thì hệ luật quyết định.")
        item["ket_luan"] = " ".join(note)
        out["nhanh"].append(item)
    if not out["nhanh"]:
        out["ghi_chu"] = "Chưa có kết quả kiểm định Jev của hệ thống cuối trong cơ sở dữ liệu."
    return out


def _parse_day(s):
    """'dd/mm/yyyy' hoặc 'yyyy-mm-dd' → date; rỗng → date.max (mốc cuối); sai dạng → None."""
    s = str(s or "").strip()
    if not s:
        return date.max
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def t_jev_decision(ctx, ngay="", nhanh="B3"):
    """Quyết định của cổng Jev (run ENFORCE của hệ thống cuối, nhánh `nhanh`) ở mốc tái cân bằng gần nhất không sau `ngay`."""
    day, enforce = _parse_day(ngay), {n: e for n, _, e in JV4.NAMES}.get(nhanh)
    if day is None or enforce is None:
        return {"loi": "ngày phải có dạng dd/mm/yyyy và nhánh là B3 hoặc B4"}
    stamp, th = _jev_v4()
    rid = f"jevE_{stamp}_{enforce}"
    cur = ctx.conn.cursor()
    row = cur.execute("SELECT date, judge_status, action, portfolio, source, reasons FROM dss.decisions WHERE run_id = ? AND date <= ? "
                      "ORDER BY date DESC LIMIT 1", [rid, day]).fetchone()
    if row is None:
        first = cur.execute("SELECT min(date) FROM dss.decisions WHERE run_id = ?", [rid]).fetchone()[0]
        return {"ghi_chu": "Chưa có quyết định Jev của hệ thống cuối trong cơ sở dữ liệu." if first is None
                else f"Mốc tái cân bằng đầu tiên là {D.fmt_date(first)}."}
    d, status, action, pf, source, reasons = row
    out = {"ngay_moc": D.fmt_date(d), "nhanh": VIEW_MODEL_VI[nhanh], "hanh_dong": D.ACTION_VI.get(action, action or "–"),
           "phuong_an": D.PORTFOLIO_VI.get(pf, pf or "–"), "nguon_quyet_dinh": SOURCE_VI.get(source, source),
           "trang_thai_cong": STATUS_VI.get(status, status)}
    rec = next((r for r in _jev_records(ctx.conn, rid) if r["date"] == str(d)), None)
    if rec is None:
        return out
    out["he_luat_se_chon"] = D.PORTFOLIO_VI.get(rec["rule_portfolio"], rec["rule_portfolio"])
    out["phuong_an_khong_qua_luat_cung"] = [D.PORTFOLIO_VI.get(k, k) for k, c in rec["cands"].items() if not c["passed"]]
    p, target = JE.trade_p(rec), rec.get("target")
    if target is None:
        out["jev_duoc_hoi"] = False
        out["vi_sao_khong_hoi"] = "Giữ danh mục hiện tại hoặc phương án đích không qua luật cứng nên Jev không được hỏi; hệ luật quyết định."
    elif p is None:
        out["jev_duoc_hoi"] = True
        out["vi_sao_khong_dung_jev"] = "Jev không trả lời được; hệ luật quyết định."
    else:
        m = _P_CAL.search(" ".join(json.loads(reasons) if reasons else []))
        out.update(jev_duoc_hoi=True, cau_hoi_cho_jev=(f"Chuyển sang phương án {D.PORTFOLIO_VI.get(target, target)} có tốt hơn giữ danh "
                                                        "mục hiện tại trong kỳ giữ tới không?"),
                   xac_suat_jev_tra_loi=D.fmt_num(p, 2), nguong_chuyen=D.fmt_num(th["theta_hi"], 1), nguong_giu=D.fmt_num(th["theta_lo"], 1))
        if m:
            out["xac_suat_sau_hieu_chinh"] = D.fmt_num(float(m.group(1)), 2)
    U = rec.get("U") or {}
    if pf in U and "HOLD" in U:
        out["sau_ky_giu"] = {"loi_ich_thuc_te_phuong_an_da_chon": D.fmt_pct(U[pf]), "loi_ich_thuc_te_neu_giu": D.fmt_pct(U["HOLD"]),
                             "loi_ich_thuc_te_phuong_an_he_luat": D.fmt_pct(U.get(rec["rule_portfolio"])),
                             "phuong_an_tot_nhat_sau_ky": D.PORTFOLIO_VI.get(rec["label_portfolio"], rec["label_portfolio"] or "–"),
                             "ghi_chu": "Lợi ích thực tế = lợi suất kỳ giữ trừ chi phí giao dịch và phần phạt rủi ro theo hồ sơ Cân bằng, "
                                        "tính khi kỳ giữ đã kết thúc; chỉ dùng để đánh giá, không dùng khi quyết định."}
    else:
        out["sau_ky_giu"] = "Kỳ giữ chưa kết thúc nên chưa có kết quả thực tế."
    return out


TABLES = ROOT / "reports" / "tables"


def t_tests(ctx):
    """Đóng góp của từng tầng và kiểm định, đọc từ `reports/tables/ladder.csv`, `final_results.csv` (scripts/final_results.py sinh từ
    DB). Bỏ dòng của bảng bậc thang không có trong bảng kết quả cuối (dòng tham chiếu chạy bằng MockJev)."""
    if not (TABLES / "ladder.csv").exists() or not (TABLES / "final_results.csv").exists():
        return {"ghi_chu": "Chưa có bảng kiểm định của hệ thống cuối."}
    lad, fin = pd.read_csv(TABLES / "ladder.csv"), pd.read_csv(TABLES / "final_results.csv").set_index("strategy")
    lad = lad[lad["strategy"].isin(fin.index)]

    def f3(x, sign=False):
        return "–" if pd.isna(x) else ("+" if sign and x > 0 else "") + D.fmt_num(float(x), 3)
    return {"cac_tang": [{"buoc": r.bac, "chien_luoc": D.strategy_label(r.strategy), "them": r.them_gi,
                          "so_voi": D.strategy_label(r.so_voi) if isinstance(r.so_voi, str) else "–", "sharpe": f3(r.sharpe),
                          "chenh_lech_sharpe": f3(r.delta_sharpe, True), "p_toan_ky": f3(r.p_boot_toan_ky),
                          "p_tu_2022": f3(r.p_boot_ngoai_mau)} for r in lad.itertuples()],
            "do_tin_cay": [{"chien_luoc": D.strategy_label(s), "sharpe": f3(r.sharpe),
                            "khoang_tin_cay_95": f"[{f3(r.sharpe_ci_lo)}; {f3(r.sharpe_ci_hi)}]", "deflated_sharpe": f3(r.dsr)}
                           for s, r in fin.iterrows()],
            "ghi_chu": ("p là p hai phía của kiểm định chênh lệch Sharpe Ledoit–Wolf (bootstrap) so với chiến lược ở cột so_voi; p < 0,05 "
                        "coi là khác biệt có ý nghĩa. Đoạn từ 2022 đã được xem khi chỉnh thiết kế nên không phải kiểm định độc lập. "
                        "Khoảng tin cậy 95% của Sharpe tính bằng bootstrap. Deflated Sharpe tính đến số cấu hình đã thử; từ 0,95 trở lên "
                        "mới coi Sharpe có ý nghĩa sau khi trừ yếu tố thử nhiều lần.")}


def t_rules(ctx):
    """14 luật."""
    return {"luat": [{"ma": r["id"], "loai": "cứng (chặn/sửa)" if r["kind"] == "hard" else "mềm (cảnh báo)", "noi_dung": r["desc"]}
                     for r in load_rules()["rules"]]}


def t_glossary(ctx):
    """Chú giải thuật ngữ."""
    return dict(basic.GLOSSARY)


HANDLERS = {"xem_trang_thai_du_lieu": t_data_status, "xem_thiet_lap": t_setup, "xem_khuyen_nghi": t_recommendation,
            "xem_phuong_an": t_candidates, "xem_thi_truong": t_market, "xem_ma": t_ticker, "xem_ket_qua_backtest": t_backtest,
            "xem_luat": t_rules, "giai_thich_thuat_ngu": t_glossary, "xem_danh_gia_jev": t_jev_review,
            "giai_thich_quyet_dinh": t_jev_decision, "xem_kiem_dinh": t_tests}


def run_tool(ctx, name, args):
    """Chạy công cụ `name`; lỗi → {"loi": ...} (mô hình được báo lỗi thay vì cả lượt hỏng)."""
    fn = HANDLERS.get(name)
    if fn is None:
        return {"loi": f"không có công cụ {name}"}
    try:
        return fn(ctx, **(args or {}))
    except TypeError:
        return {"loi": "tham số không hợp lệ"}
    except Exception as e:                      # noqa: BLE001
        return {"loi": D.fmt_msg(e)}


_NUM = re.compile(r"[-−]?\d[\d.,]*%?")


def unverified_numbers(answer, sources):
    """Số trong `answer` không xuất hiện trong văn bản kết quả công cụ `sources` (bỏ số nguyên ≤ 2 chữ số: đếm, ngày, tháng)."""
    out = []
    for m in _NUM.finditer(answer or ""):
        tok = m.group().replace("−", "-").rstrip(".,")
        core = tok.lstrip("-").rstrip("%")
        if not core or (core.isdigit() and len(core) <= 2):
            continue
        if tok not in sources and tok.lstrip("-") not in sources and core not in sources:
            out.append(tok)
    return sorted(set(out))


@dataclass
class Reply:
    """Kết quả một lượt hỏi."""
    ok: bool
    text: str = ""
    reason: str | None = None
    tools: list = field(default_factory=list)
    unverified: list = field(default_factory=list)
    usd: float = 0.0
    rounds: int = 0
    model: str | None = None
    sources: list = field(default_factory=list)


class Assistant:
    """Hỏi đáp có gọi công cụ qua OpenRouter (`assistant` trong settings)."""

    def __init__(self, conn, settings=None, api_key=None, budget_usd=None, transport=None):
        """Đọc cấu hình; khoá/ngân sách từ tham số hoặc biến môi trường (không in ra)."""
        a = (settings or load_settings())["assistant"]
        self.conn, self.cfg = conn, a
        self._key = api_key if api_key is not None else os.environ.get(ENV_KEY)
        if budget_usd is None:
            try:
                budget_usd = float(os.environ.get(ENV_BUDGET, a["budget_usd"]))
            except ValueError:
                budget_usd = 0.0
        self.budget, self._transport = budget_usd, transport

    @property
    def available(self):
        """Có khoá API (chưa xét ngân sách)."""
        return bool(self._key)

    def spent(self):
        """Tổng chi phí đã ghi ở dss.assistant_calls (chưa có bảng → 0)."""
        try:
            return float(self.conn.cursor().execute("SELECT COALESCE(SUM(usd), 0) FROM dss.assistant_calls").fetchone()[0])
        except Exception:                        # noqa: BLE001
            return 0.0

    def ask(self, question, history, ctx, known=None):
        """Trả lời `question` với lịch sử [(vai, nội dung)] (chỉ lời người dùng và trợ lý, không có kết quả công cụ cũ).
        `known`: kết quả công cụ của các lượt trước trong cùng hội thoại; số lấy lại từ đó không bị đánh dấu là chưa kiểm
        (để câu sau nhắc lại tỷ trọng đã tra ở câu trước không bị báo 'không có trong dữ liệu')."""
        t0 = time.perf_counter()
        if not self._key:
            return self._done(question, Reply(False, reason="no_key"), t0, 0, 0, False)
        if not self.spent() < self.budget:
            return self._done(question, Reply(False, reason="budget"), t0, 0, 0, False)
        msgs = [{"role": "system", "content": SYSTEM}]
        msgs += [{"role": r, "content": c} for r, c in history[-self.cfg["max_history"]:] if r in ("user", "assistant") and c]
        msgs.append({"role": "user", "content": question})
        rep, sources, tin, tout, est = Reply(False, model=self.cfg["model"]), [], 0, 0, False
        for rnd in range(1, self.cfg["max_rounds"] + 1):
            rep.rounds = rnd
            reason, data = self._post(msgs)
            if reason:
                rep.reason = reason
                break
            usd, i_tok, o_tok, guessed = self._cost(data)
            rep.usd, tin, tout, est = rep.usd + usd, tin + i_tok, tout + o_tok, est or guessed
            rep.model = data.get("model") if isinstance(data.get("model"), str) else rep.model
            try:
                msg = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                rep.reason = "bad_schema"
                break
            calls = msg.get("tool_calls") or []
            if not calls:
                rep.ok, rep.text = bool((msg.get("content") or "").strip()), (msg.get("content") or "").strip()
                rep.reason = None if rep.ok else "empty"
                break
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for c in calls:
                name = (c.get("function") or {}).get("name", "")
                try:
                    args = json.loads((c.get("function") or {}).get("arguments") or "{}")
                except ValueError:
                    args = None
                res = run_tool(ctx, name, args if isinstance(args, dict) else {}) if args is not None else {"loi": "tham số không phải JSON"}
                body = json.dumps(res, ensure_ascii=False, default=str)
                sources.append(body)
                rep.tools.append((name, args))
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": body})
        else:
            rep.reason = "max_rounds"
        rep.sources = sources
        if rep.ok:
            rep.unverified = unverified_numbers(rep.text, "\n".join([*sources, *(known or [])]))
        return self._done(question, rep, t0, tin, tout, est)

    def _payload(self, msgs):
        p = {"model": self.cfg["model"], "messages": msgs, "tools": TOOLS, "tool_choice": "auto",
             "max_tokens": self.cfg["max_tokens"], "usage": {"include": True}}
        if self.cfg.get("reasoning_effort"):
            p["reasoning"] = {"effort": self.cfg["reasoning_effort"]}
        return p

    def _post(self, msgs):
        headers = {"Authorization": f"Bearer {self._key}", "User-Agent": self.cfg["user_agent"]}
        try:
            with httpx.Client(timeout=self.cfg["timeout_s"], transport=self._transport) as c:
                r = c.post(self.cfg["base_url"], json=self._payload(msgs), headers=headers)
        except httpx.TimeoutException:
            return "timeout", None
        except Exception as e:                  # noqa: BLE001
            return f"error_{type(e).__name__}", None
        if r.status_code != 200:
            return f"http_{r.status_code}", None
        try:
            data = r.json()
        except ValueError:
            return "bad_json", None
        if not isinstance(data, dict):
            return "bad_schema", None
        if self._key and self._key in json.dumps(data, ensure_ascii=False):
            return "key_echo", None
        return None, data

    def _cost(self, data):
        """(usd, token vào, token ra, có phải ước tính): thiếu `usage.cost` → ước theo giá niêm yết trong settings."""
        u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        i, o = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        c = u.get("cost")
        if isinstance(c, (int, float)) and c >= 0:
            return float(c), i, o, False
        return (i * self.cfg["price_in_per_mtok"] + o * self.cfg["price_out_per_mtok"]) / 1e6, i, o, True

    def _done(self, question, rep, t0, tin, tout, est):
        ms = (time.perf_counter() - t0) * 1000
        if rep.reason in ("no_key", "budget"):
            return rep
        try:
            with engine.write(self.conn):
                self.conn.execute(DDL)
                self.conn.execute("INSERT INTO dss.assistant_calls (call_id, model, question, answer, tools, rounds, input_tokens, "
                                  "output_tokens, usd, cost_estimated, status, reason, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                  [uuid.uuid4().hex, rep.model, question, rep.text,
                                   json.dumps([n for n, _ in rep.tools], ensure_ascii=False), rep.rounds, tin, tout, rep.usd, est,
                                   "OK" if rep.ok else "FAILED", rep.reason, ms])
        except Exception as e:                   # noqa: BLE001
            log.warning("không ghi được dss.assistant_calls: %s", type(e).__name__)
        return rep


QUICK = {"khuyen_nghi": "Khuyến nghị cho phiên tới là gì, vì sao?", "rui_ro": "Danh mục sau khuyến nghị rủi ro thế nào?",
         "du_lieu": "Dữ liệu đã cập nhật chưa?", "thi_truong": "Thị trường VN30 tháng này thế nào?",
         "backtest": "Chiến lược nào có kết quả lịch sử tốt nhất?", "jev": "Jev quyết định thế nào và có hiệu quả không?"}


def offline_answer(kind, ctx):
    """Câu trả lời mẫu từ công cụ cho các câu hỏi nhanh khi không gọi được mô hình ngôn ngữ; mọi số lấy từ công cụ."""
    if kind == "khuyen_nghi":
        r = t_recommendation(ctx)
        s = r["dien_giai"]
        if r["canh_bao_nhe"]:
            s += f" Có {len(r['canh_bao_nhe'])} cảnh báo nhẹ: " + "; ".join(r["canh_bao_nhe"][:3]) + "."
        return s + " Quyết định do hệ luật an toàn đưa ra từ các phương án đã qua luật cứng."
    if kind == "rui_ro":
        r = t_recommendation(ctx)
        if "do_lech_chuan_ky" not in r:
            return "Danh mục sau khuyến nghị chưa có cổ phiếu nên chưa có chỉ số rủi ro."
        return (f"Trong {r['ky_giu_phien']} phiên tới, độ lệch chuẩn ước tính {r['do_lech_chuan_ky']}, đèn rủi ro {r['den_rui_ro']}. "
                f"Mức lỗ ước tính VaR 95% khoảng {r['var95_ky_dong']} đồng (khoảng 1 trong 20 kỳ có thể lỗ nhiều hơn).")
    if kind == "du_lieu":
        r = t_data_status(ctx)
        lag = "đúng hạn" if r["so_phien_tre"] <= 1 else f"chậm {r['so_phien_tre']} phiên, khuyến nghị đang bị khoá"
        return f"Dữ liệu giá mới nhất là phiên {r['ngay_du_lieu_moi_nhat']} ({r['so_ma_co_gia']} mã có giá), {lag}."
    if kind == "thi_truong":
        r = t_market(ctx, "M")
        up = ", ".join(f"{t} {v}" for t, v in list(r["tang_manh_nhat"].items())[:3])
        return (f"Từ {r['tu_ngay']} đến {r['den_ngay']}, VN30-Index {r['loi_suat_vn30_index']}, {r['ty_le_ma_vn30_tang']} số mã VN30 "
                f"tăng giá; tăng mạnh nhất: {up}.")
    if kind == "backtest":
        rows = t_backtest(ctx)["ket_qua"]
        if not rows:
            return "Chưa có kết quả backtest trong cơ sở dữ liệu."

        def sharpe(r):
            try:
                return float(r["sharpe"].replace(".", "").replace(",", "."))
            except ValueError:
                return float("-inf")
        best = sorted(rows, key=sharpe, reverse=True)[:3]
        return ("Theo Sharpe (lợi suất trên mỗi đơn vị rủi ro) trong kiểm định lịch sử: "
                + "; ".join(f"{r['chien_luoc']} Sharpe {r['sharpe']}, lợi suất năm {r['loi_suat_nam']}" for r in best)
                + ". Kết quả quá khứ không bảo đảm tương lai.")
    if kind == "jev":
        r = t_jev_review(ctx)
        if not r["nhanh"]:
            return r["ghi_chu"]
        b = r["nhanh"][0]
        return f"{r['vai_tro']} Với nhận định {b['nhanh']}: {b['ket_luan']}"
    raise ValueError(kind)
