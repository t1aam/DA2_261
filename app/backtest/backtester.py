"""Module backtester (tên theo đề cương): điểm vào thống nhất của framework backtest walk-forward.

Cài đặt nằm ở `app/backtest/backtest.py`: walk-forward với embargo, huấn luyện lại mỗi `retrain_every` mốc, mọi đại lượng
tại t chỉ dùng dữ liệu ≤ t, khớp lệnh T+2, lô 100, phí và thuế, rổ VN30 hiện hành hoặc lịch sử. Module này chỉ tái
xuất các hàm công khai để mã và tài liệu dùng được cả hai tên.

    from app.backtest.backtester import run_backtest
"""
from app.backtest.backtest import run_backtest

__all__ = ["run_backtest"]
