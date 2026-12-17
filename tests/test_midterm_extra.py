"""Mục (h) báo cáo giữa kỳ đọc đúng số từ bảng đã sinh; thiếu bảng → NOT RUN (không bịa số)."""
import pandas as pd

from app.backtest import midterm as MT


def test_missing_tables_are_not_run(tmp_path):
    df = MT.extra_experiments(tmp_path)
    assert len(df) == 7 and df["Kết quả chính"].str.startswith("NOT RUN").all() and (df["p"] == "–").all()


def test_reads_numbers_from_tables(tmp_path):
    pd.DataFrame({"biến thể": ["đầy đủ", "bỏ R12+R14"], "chiến lược": ["R", "R"], "sharpe": [0.0726, 0.5974],
                  "sharpe_ngoai_mau": [-0.2587, 0.5574]}).to_csv(tmp_path / "rule_ablation.csv", index=False)
    pd.DataFrame({"biến thể": ["bỏ R12+R14"], "chiến lược": ["R"], "so với": ["R đầy đủ"], "p_boot": [0.0301]}).to_csv(
        tmp_path / "rule_ablation_tests.csv", index=False)
    pd.DataFrame({"bộ chọn": ["SEL_k3", "SEL_k3"], "so với": ["R", "R"], "đoạn": ["toàn kỳ", "ngoài mẫu"],
                  "sharpe_bộ_chọn": [0.44, 0.1727], "sharpe_so_với": [0.07, -0.2588], "p_boot": [0.06, 0.0946]}).to_csv(
        tmp_path / "selector_tests.csv", index=False)
    df = MT.extra_experiments(tmp_path).set_index("Thực nghiệm")
    abl = df.loc["Ablation chính sách hệ luật (A75)"]
    assert "0,073 → 0,597" in abl["Kết quả chính"] and "-0,259 → 0,557" in abl["Kết quả chính"] and abl["p"] == "0,030"
    knn = df.loc["Bộ chọn k mốc tương tự thay Jev (A78)"]
    assert "SEL_k3 0,173 vs R -0,259" in knn["Kết quả chính"] and knn["p"] == "0,095"
    assert df.loc["Khớp lệnh thực tế (A77)", "Kết quả chính"].startswith("NOT RUN")
