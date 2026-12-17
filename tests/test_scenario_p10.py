"""Module kịch bản (app/ui/scenario.py), xuất kịch bản/theo dõi (app/ui/export.py), lịch sử NAV và ngưỡng lãi/lỗ (app/ui/monitor.py),
trang 4 (5 khu vực) và trang 8 (biểu đồ, xuất) ở cả hai chế độ."""
import io
from datetime import date

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from app.data import intraday
from app.ui import data as D
from app.ui import export, monitor
from app.ui import scenario as SC
from scripts import prepare_demo
from tests.test_export import ORDERS, make_rec
from tests.test_ui import TICK, FakeModel, conn, page  # noqa: F401

MODES = ["Cơ bản", "Chuyên gia"]


def _bundle(conn):  # noqa: F811
    return D.build_bundle(conn, D.default_setup(), None, date.today())


def test_multi_shock_adds_logs_by_hand():
    tick = ["A", "B", "C"]
    mu, beta = np.array([0.01, 0.02, 0.03]), np.array([1.0, 0.5, 2.0])
    out = SC.multi_shock_mu(mu, beta, tick, {"A": "X", "B": "X", "C": "Y"},
                            [("index", None, -0.1), ("sector", "X", -0.2), ("ticker", "C", 0.1)])
    lg = np.log
    assert np.allclose(out, mu + beta * lg(0.9) + np.array([lg(0.8), lg(0.8), lg(1.1)]))
    assert np.allclose(SC.multi_shock_mu(mu, beta, tick, {}, []), mu)
    for bad in ([("index", None, -1.0)], [("sector", "Z", -0.1)], [("ticker", "Q", 0.1)], [("khac", None, 0.1)],
                [("index", None, float("nan"))]):
        with pytest.raises(ValueError):
            SC.multi_shock_mu(mu, beta, tick, {"A": "X"}, bad)


def test_shock_sigma_scales_vol_and_pulls_corr_psd():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 4))
    s = np.cov(a.T)
    assert np.allclose(SC.shock_sigma(s), s)
    s2 = SC.shock_sigma(s, vol_mult=1.5)
    assert np.allclose(np.sqrt(np.diag(s2)), 1.5 * np.sqrt(np.diag(s)))
    s3 = SC.shock_sigma(s, corr_pull=1.0)
    sd = np.sqrt(np.diag(s))
    assert np.allclose(s3, np.outer(sd, sd))
    s4 = SC.shock_sigma(s, 2.0, 0.5)
    assert np.linalg.eigvalsh(s4).min() > -1e-12
    for kw in ({"vol_mult": 0}, {"vol_mult": float("inf")}, {"corr_pull": -0.1}, {"corr_pull": 1.1}):
        with pytest.raises(ValueError):
            SC.shock_sigma(s, **kw)


def test_stress_window_finds_peak_to_trough():
    idx = pd.bdate_range("2020-01-01", periods=10)
    s = pd.Series([100, 110, 120, 90, 80, 85, 130, 100, 95, 125], index=idx, dtype=float)
    peak, trough = SC.stress_window(s, "2020-01-01", "2020-12-31")
    assert (peak, trough) == (idx[2], idx[4])
    assert SC.stress_window(pd.Series([1.0, 2.0, 3.0], index=idx[:3]), "2020-01-01", "2020-12-31") is None
    assert SC.stress_window(s, "2030-01-01", "2030-12-31") is None


def test_historical_scenario_mean_times_h_and_beta_proxy():
    idx = pd.bdate_range("2020-01-01", periods=40)
    rng = np.random.default_rng(3)
    m = pd.Series(rng.normal(-0.01, 0.02, 40), index=idx)
    ix = 1000 * np.exp(m.cumsum())
    r = pd.DataFrame({"A": rng.normal(-0.005, 0.02, 40), "B": np.nan}, index=idx)
    beta, base = np.array([1.0, 2.0]), np.diag([0.01, 0.04])
    mu, cov, note = SC.historical_scenario(r, ix, ["A", "B"], beta, base, idx[0], idx[-1], 20)
    used = np.log(ix).diff().reindex(idx).notna()
    assert np.isclose(mu[0], r["A"][used].mean() * 20)
    assert np.isclose(mu[1], 2.0 * np.log(ix).diff()[used].mean() * 20)
    assert cov[1, 1] >= 0.04 and np.linalg.eigvalsh(cov).min() > -1e-12 and "B" in note
    with pytest.raises(ValueError):
        SC.historical_scenario(r, ix, ["A", "B"], beta, base, idx[0], idx[2], 20)


def test_risk_metrics_by_hand():
    w, mu, s = np.array([0.5, 0.5]), np.array([0.02, 0.0]), np.diag([0.01, 0.01])
    m = SC.risk_metrics(w, mu, s, 1e9)
    vol = np.sqrt(0.5)*0.1
    assert np.isclose(m["ret"], 0.01) and np.isclose(m["vol"], vol)
    assert np.isclose(m["var95_vnd"], 1e9 * (1.6448536 * vol - 0.01), rtol=1e-6)
    assert m["cvar95_vnd"] > m["var95_vnd"] and m["n_names"] == 2


def test_monte_carlo_matches_normal_and_is_reproducible():
    w, mu, s = np.array([1.0]), np.array([0.0]), np.array([[0.0025]])
    a = SC.monte_carlo(w, mu, s, 1e6, n=20000, seed=1)
    b = SC.monte_carlo(w, mu, s, 1e6, n=20000, seed=1)
    assert np.array_equal(a["pnl"], b["pnl"])
    assert abs(a["var95"] - 1e6 * -np.expm1(-1.6449 * 0.05)) < 3000
    assert 0.45 < a["p_loss"] < 0.55 and a["cvar95"] > a["var95"]
    t = SC.monte_carlo(w, mu, s, 1e6, n=20000, seed=1, df=4)
    assert t["cvar95"] / t["var95"] > a["cvar95"] / a["var95"]
    cash = SC.monte_carlo(np.array([0.0]), mu, s, 1e6, n=200)
    assert cash["var95"] == 0 and cash["p_loss"] == 0
    with pytest.raises(ValueError):
        SC.monte_carlo(w, mu, s, 1e6, n=10)
    with pytest.raises(ValueError):
        SC.monte_carlo(w, mu, s, 1e6, df=2)


def test_scenario_numeric_and_stress_test(conn):  # noqa: F811
    b = _bundle(conn)
    scen = {"Gốc": (b.mu, b.sigma), "Sốc": (D.shock_mu(b, "index", -0.2), SC.shock_sigma(b.sigma, 1.5))}
    _tab, w = D.scenario_table(b, scen)
    hold = b.ctx.shares * b.ctx.prices / b.ctx.nav
    num = SC.scenario_numeric(w, scen, b.ctx.nav, hold)
    assert list(num.index) == list(scen)
    r0 = SC.risk_metrics(w["Gốc"].to_numpy(), b.mu, b.sigma, b.ctx.nav)
    assert np.isclose(num.loc["Gốc", "vol"], r0["vol"]) and np.isclose(num.loc["Gốc", "var95_vnd"], r0["var95_vnd"])
    assert num.loc["Sốc", "vol"] > 0
    pnl = SC.stress_test(w[["Gốc"]], scen["Sốc"], b.ctx.nav)
    assert np.isclose(pnl["Gốc"], b.ctx.nav * w["Gốc"].to_numpy() @ np.expm1(scen["Sốc"][0]))


def test_whatif_compare_rows(conn):  # noqa: F811
    b = _bundle(conn)
    alt = D.Setup(b.ctx.nav, "Thận trọng", 6.0, 0.2, 0.4)
    b2 = D.build_bundle(conn, alt, None, date.today())
    _, d0, o0 = D.evaluate(b)
    _, d1, o1 = D.evaluate(b2)
    cmp = SC.whatif_compare({"Hiện tại": {"setup": D.default_setup(), "decision": d0, "orders": o0, "w": d0.weights, "mu": b.mu,
                                         "sigma": b.sigma, "nav": b.ctx.nav}},
                            {"Thử": {"setup": alt, "decision": d1, "orders": o1, "w": d1.weights, "mu": b2.mu, "sigma": b2.sigma,
                                     "nav": b.ctx.nav}})
    assert list(cmp.columns) == ["Hiện tại", "Thử"] and cmp.loc["λ", "Thử"] == 6.0 and cmp.loc["Hồ sơ", "Thử"] == "Thận trọng"
    if d1.weights is not None:
        assert float(np.max(d1.weights)) <= 0.2 + 1e-6


def test_history_dedup_order_and_cap():
    h = monitor.append_history([], "2026-11-25 10:00", 100, 1)
    h = monitor.append_history(h, "2026-11-25 09:59", 99, 0)
    h = monitor.append_history(h, "2026-11-25 10:00", 101, 2)
    assert [r[1] for r in h] == [99.0, 101.0]
    for i in range(10):
        h = monitor.append_history(h, pd.Timestamp("2026-11-25 11:00") + pd.Timedelta(minutes=i), i, 0, max_points=5)
    assert len(h) == 5 and h[-1][1] == 9.0
    assert list(monitor.history_frame(h).columns) == ["nav", "pnl"] and monitor.history_frame([]).empty


def test_pnl_alerts_thresholds():
    pos = pd.DataFrame({"ticker": ["A", "B", "C"], "pnl_pct": [-0.12, 0.25, 0.0]})
    a = monitor.pnl_alerts(pos, 0.10, 0.20)
    assert [m.split()[0] for _, m in a] == ["A", "B"] and all(k == "pnl" for k, _ in a)
    assert monitor.pnl_alerts(pos, 0, 0) == [] and monitor.pnl_alerts(pos, None, None) == []


def test_holdings_value_series_by_hand():
    idx = pd.bdate_range("2026-01-01", periods=3)
    close = pd.DataFrame({"A": [np.nan, 10.0, 11.0], "B": [5.0, np.nan, 6.0], "Z": 1.0}, index=idx)
    v = monitor.holdings_value_series(close, {"A": 100, "B": 10}, 1000.0)
    assert list(v.index) == list(idx[1:]) and v.tolist() == [1000 + 1000 + 50, 1000 + 1100 + 60]


def test_sector_sheet_and_risk_rows():
    rec = make_rec(ORDERS)
    rec["facts"].update(exp_ret=0.01, vol=0.05, n_names=2, top=[("AAA", 0.6), ("BBB", 0.4)])
    wb = load_workbook(io.BytesIO(export.to_excel(rec, sectors={"AAA": "Ngân hàng", "BBB": "Ngân hàng", "CCC": "Dầu khí"})))
    assert wb.sheetnames == ["Tóm tắt", "Danh mục", "Lệnh", "Luật", "Ngành"]
    sec = {r[0]: r[1:] for r in wb["Ngành"].iter_rows(min_row=2, values_only=True)}
    assert sec["Ngân hàng"] == (0.0, 1.0) and sec["Tiền mặt"][0] == 1.0
    summ = dict(wb["Tóm tắt"].iter_rows(min_row=2, values_only=True))
    assert summ["Độ lệch chuẩn kỳ H"] == 0.05 and np.isclose(summ["VaR 95% kỳ H (đồng, chuẩn)"], 1.645 * 0.05 * 1e9)
    assert list(summ)[-1] == "Lưu ý"
    csv = export.orders_csv(rec).decode("utf-8-sig")
    assert csv.splitlines()[0] == "Mã,Chiều,Số cổ phiếu,Giá trị ước tính (đồng)" and len(csv.splitlines()) == 4


def test_scenarios_export_excel_pdf_csv(conn):  # noqa: F811
    b = _bundle(conn)
    scen = {"Gốc": (b.mu, b.sigma), "Sốc": (D.shock_mu(b, "index", -0.1), b.sigma)}
    tab, w = D.scenario_table(b, scen)
    num = SC.scenario_numeric(w, scen, b.ctx.nav, b.ctx.shares * b.ctx.prices / b.ctx.nav)
    mc = pd.DataFrame({"Gốc": {"p_loss": 0.4, "median": 1.0, "var95": 2.0, "cvar95": 3.0}}).T
    wb = load_workbook(io.BytesIO(export.scenarios_to_excel(tab, num, w, {"Ngày dữ liệu": "x", "Vốn (đồng)": 1e9}, mc)))
    assert wb.sheetnames == ["Tham số", "Quyết định", "Rủi ro", "Tỷ trọng", "Monte Carlo"]
    risk = {r[0]: r for r in wb["Rủi ro"].iter_rows(min_row=2, values_only=True)}
    assert np.isclose(risk["Gốc"][2], num.loc["Gốc", "vol"])
    assert [c.value for c in wb["Tỷ trọng"][1]] == ["Mã", "Gốc", "Sốc"]
    pdf = export.scenarios_to_pdf(tab, num, w, {"Ngày dữ liệu": "x"}, mc)
    assert pdf[:4] == b"%PDF" and b"DejaVuSans" in pdf
    assert export.weights_csv(w).decode("utf-8-sig").startswith("Mã,Gốc,Sốc")


def test_monitor_export():
    pos = monitor.positions({"A": 100}, pd.Series({"A": 11.0}), pd.Series({"A": 10.0}))
    drift = monitor.drift_table(pd.Series({"A": 0.6, monitor.CASH: 0.4}), pd.Series({"A": 0.5, monitor.CASH: 0.5}))
    hist = monitor.history_frame(monitor.append_history([], "2026-11-25 10:00", 1100, 100))
    wb = load_workbook(io.BytesIO(export.monitor_to_excel(pos, drift, [("lech", "A lệch")], hist, {"NAV": 1100})))
    assert wb.sheetnames == ["Tóm tắt", "Vị thế", "Tỷ trọng", "Cảnh báo", "Lịch sử NAV"]
    assert next(iter(wb["Vị thế"].iter_rows(min_row=2, values_only=True)))[6] == 100
    wb2 = load_workbook(io.BytesIO(export.monitor_to_excel(pos, None, [], monitor.history_frame([]), {})))
    assert wb2.sheetnames == ["Tóm tắt", "Vị thế", "Cảnh báo"]


@pytest.mark.parametrize("mode", MODES)
def test_page4_all_sections_both_modes(conn, mode):  # noqa: F811
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = page("4_Kich_ban.py", timeout=120)
    at.session_state["ui_mode"] = mode
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == ["Sốc tham số", "Stress lịch sử", "What-if tham số", "Monte Carlo"]
    labels = {d.label for d in at.get("download_button")}
    assert {"Tải Excel", "Tải PDF", "Tải CSV tỷ trọng"} <= labels
    txt = " ".join(str(df.value) for df in at.dataframe)
    assert "Gốc" in txt and "Sốc VN30" in txt and "VaR 95% (đồng)" in txt


def test_page4_expert_combined_shock_and_whatif(conn):  # noqa: F811
    prepare_demo.prepare(conn, models=(FakeModel,))
    at = page("4_Kich_ban.py", timeout=120)
    at.session_state["ui_mode"] = "Chuyên gia"
    at.run()
    at.number_input(key="vol_mult").set_value(1.5).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Sốc kết hợp" in " ".join(str(df.value) for df in at.dataframe)
    at.selectbox(key="wi_profile").set_value("Thận trọng").run()
    assert not at.exception, [e.value for e in at.exception]
    at.slider(key="wi_gmax_Thận trọng").set_value(0.3).run()
    assert any("quá chặt" in e.value for e in at.error)
    at.slider(key="wi_gmax_Thận trọng").set_value(0.5).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Thử" in str(df.value) for df in at.dataframe)
    next(b for b in at.button if b.label == "Lưu làm thiết lập").click().run()
    assert at.session_state["setup"].profile == "Thận trọng"


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(intraday, "latest_prices", lambda *a, **k: None)
    monkeypatch.setattr(intraday, "latest_index", lambda *a, **k: None)


@pytest.mark.parametrize("mode", MODES)
def test_page8_chart_alerts_and_export(conn, offline, mode):  # noqa: F811
    at = page("8_Theo_doi.py")
    at.session_state["ui_mode"] = mode
    s = D.default_setup()
    at.session_state["setup"] = D.Setup(s.capital, s.profile, s.risk_lambda, s.w_max, s.g_max, ((TICK[0], 1000.0), (TICK[2], 500.0)))
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert {"Tải Excel theo dõi", "Tải CSV vị thế"} <= {d.label for d in at.get("download_button")}
    assert len(at.session_state["mon_hist"]) == 1
    at.number_input(key="mon_gain").set_value(0.0001).run()
    assert not at.exception
    assert len(at.session_state["mon_hist"]) == 1

def test_demo_holdings_env_parsing(monkeypatch):
    from app.ui import common
    assert common.demo_holdings("fpt:1000, VCB:800") == (("FPT", 1000.0), ("VCB", 800.0))
    assert common.demo_holdings("") == () and common.demo_holdings("FPT:abc") == () and common.demo_holdings("FPT:0") == ()
    monkeypatch.delenv("DSS_DEMO_HOLDINGS", raising=False)
    assert common.demo_holdings() == ()


def test_page8_uses_demo_holdings_env(conn, offline, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DSS_DEMO_HOLDINGS", f"{TICK[0]}:1000,{TICK[2]}:500")
    at = page("8_Theo_doi.py")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["setup"].held == {TICK[0]: 1000.0, TICK[2]: 500.0}
    assert {"Tải Excel theo dõi"} <= {d.label for d in at.get("download_button")}
