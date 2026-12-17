"""Red-team: phương án người dùng USER — `evaluate_user_portfolio`, `project_weights`."""
import dataclasses

import numpy as np

from app.dss.optimization.qp import project_weights
from app.dss.types import validate_bounds
from app.dss.user_portfolio import evaluate_user_portfolio
from tests.test_p19_prefs import CFG, SET, make_ctx, make_problem


def test_user_portfolio_ignores_r01_stale_data_block():
    """Kịch bản: dữ liệu trễ 999 phiên (R01 là luật cứng chặn CẢ phiên → hệ thống BLOCKED, nút Phê duyệt bị khoá). Người dùng
    nhập USER chia đều 12 mã (thoả R02–R06) rồi bấm Đánh giá.

    Hiện tại: `evaluate_user_portfolio` chỉ gọi `apply_hard_rules` (R02–R06), bỏ qua `check_data` (R01) → `ev.hard` rỗng, trang 5
    báo "đạt mọi điều kiện an toàn bắt buộc" và cho bấm "Chọn phương án của tôi" (sinh lệnh, ghi approvals 'USER') trên dữ liệu cũ.
    Đúng: USER phải bị đánh dấu vi phạm luật cứng R01 (R01 chặn phiên).
    """
    ctx, rng = make_ctx(n=12, g_max=0.4, w_max=0.3)
    mu, Sg = make_problem(rng, 12)
    stale = dataclasses.replace(ctx, stale_sessions=999)
    ev = evaluate_user_portfolio(stale, mu, Sg, mu, None, SET, CFG, {t: 1 / 12 for t in ctx.tickers})
    assert any(e.rule_id == "R01" for e in ev.hard), [(e.rule_id, e.message) for e in ev.hard]


def test_projection_reports_infeasible_for_large_user_weights():
    """Kịch bản: gọi API với tỷ trọng lớn (mã đầu = 1e4, tức gõ nhầm đơn vị) — tập khả thi KHÔNG rỗng (12 mã, w_max 0,3,
    g_max 0,4 đủ chỗ cho 100%). Phép chiếu Euclid của c·e_0 lên tập lồi khác rỗng luôn tồn tại và duy nhất.

    Hiện tại: `project_weights` dựng sum_squares(w − w_user) không chuẩn hoá thang → CLARABEL trả "infeasible" → RuntimeError
    "QP không giải được: infeasible" (trái docstring: chỉ ném khi tập rỗng); `evaluate_user_portfolio` báo "không chiếu được".
    Đúng: trả nghiệm khả thi (tổng 1, trong cận, trần ngành).
    """
    ctx, _ = make_ctx(n=12, g_max=0.4, w_max=0.3)
    lo, hi = validate_bounds(ctx)
    groups = [np.array([i for i, t in enumerate(ctx.tickers) if ctx.sectors[t] == s]) for s in dict.fromkeys(ctx.sectors.values())]
    w_user = np.zeros(12)
    w_user[0] = 1e4
    wp = project_weights(w_user, lo, hi, groups, ctx.g_max)
    assert abs(wp.sum() - 1) < 1e-8 and (wp >= lo - 1e-9).all() and (wp <= hi + 1e-9).all()
    assert all(wp[g].sum() <= ctx.g_max + 1e-9 for g in groups)
