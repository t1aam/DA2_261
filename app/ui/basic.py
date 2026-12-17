"""Hàm thuần cho chế độ Cơ bản của giao diện: bảng câu hỏi khẩu vị, đèn rủi ro, quy đổi VND, thuật ngữ. Không tính lại quyết định."""
import math

import numpy as np

QUESTIONS = [
    ("Bạn dự định giữ danh mục trong bao lâu?", ["Dưới 1 năm", "1 đến 3 năm", "Trên 3 năm"]),
    ("Nếu danh mục giảm 15% trong một tháng, bạn sẽ làm gì?", ["Bán bớt để tránh lỗ thêm", "Giữ nguyên và chờ", "Mua thêm"]),
    ("Mục tiêu chính của bạn là gì?", ["Giữ an toàn vốn", "Cân bằng giữa an toàn và sinh lời", "Tối đa hoá lợi nhuận dài hạn"]),
    ("Khoản tiền này chiếm bao nhiêu trong tổng tài sản của bạn?", ["Phần lớn", "Khoảng một nửa", "Phần nhỏ"]),
]
CUTS = (6, 9)
PROFILES = ("Thận trọng", "Cân bằng", "Tăng trưởng")
LIGHT_CUTS = (0.9, 1.1)
VAR_Z = 1.645

GLOSSARY = {
    "Sharpe": "Lợi suất vượt lãi suất phi rủi ro chia cho độ biến động; càng cao càng tốt (ở đây lãi suất phi rủi ro bằng 0).",
    "MDD": "Mức sụt giảm lớn nhất từ đỉnh xuống đáy trong kỳ; càng nhỏ càng an toàn.",
    "VaR": "Mức lỗ có thể bị vượt với xác suất 5% trong kỳ giữ danh mục (ước lượng theo phân phối chuẩn).",
    "Black–Litterman": "Cách ước lượng lợi suất kỳ vọng: xuất phát từ cân bằng thị trường rồi điều chỉnh theo nhận định của mô hình.",
    "View (nhận định)": "Dự báo lợi suất của một cổ phiếu do mô hình đưa ra, kèm độ tin cậy; chỉ dùng khi mô hình tốt hơn mức nền.",
    "Jev": "Mô hình ngôn ngữ chỉ được chọn một phương án trong tập đã qua luật cứng; không tạo hay sửa tỷ trọng.",
    "Luật cứng": "Điều kiện bắt buộc (tỷ trọng tối đa, dữ liệu mới, ...); phương án vi phạm không được chọn.",
    "β (beta)": "Mức nhạy với VN30-Index: β = 1 nghĩa là VN30 giảm 10% thì cổ phiếu giảm khoảng 10%.",
    "λ": "Hệ số ngại rủi ro: càng lớn danh mục càng thận trọng.",
}


def profile_from_answers(answers):
    """Danh sách chỉ số trả lời (0-2) cho từng câu -> tên hồ sơ có sẵn trong config."""
    if len(answers) != len(QUESTIONS) or any(a not in (0, 1, 2) for a in answers):
        raise ValueError("cần trả lời đủ các câu hỏi")
    total = sum(a + 1 for a in answers)
    return PROFILES[0] if total <= CUTS[0] else PROFILES[1] if total <= CUTS[1] else PROFILES[2]


def risk_light(vol, vol_ref):
    """(đèn, nhãn chữ) theo biến động danh mục so với VN30 (cùng kỳ H); trạng thái luôn kèm chữ."""
    if not (math.isfinite(vol) and math.isfinite(vol_ref)) or vol_ref <= 0:
        return "–", "Chưa đủ số liệu để đánh giá"
    r = vol / vol_ref
    if r <= LIGHT_CUTS[0]:
        return "Xanh", f"Rủi ro thấp: biến động bằng {r:.0%} VN30"
    if r <= LIGHT_CUTS[1]:
        return "Vàng", f"Rủi ro ngang thị trường: biến động bằng {r:.0%} VN30"
    return "Đỏ", f"Rủi ro cao: biến động bằng {r:.0%} VN30"


def market_vol(b):
    """Biến động kỳ H của danh mục vốn hoá thị trường (đại diện VN30) từ cùng Σ với danh mục."""
    w = np.asarray(b.inp.w_mkt, dtype=float)
    return float(math.sqrt(max(w @ b.sigma @ w, 0.0)))


def var_vnd(vol, nav):
    """VaR (VND) = VAR_Z × độ biến động × NAV."""
    return VAR_Z * vol * nav


def shock_loss_vnd(w, beta, nav, shock):
    """Thay đổi giá trị danh mục (đồng) khi VN30 đổi `shock` (ví dụ -0,1): NAV·Σ w_i β_i·shock; phần tiền mặt không đổi."""
    return float(nav * np.asarray(w, dtype=float) @ np.asarray(beta, dtype=float) * shock)
