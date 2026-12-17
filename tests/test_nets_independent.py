"""Kiểm ĐỘC LẬP B3 (LSTM NumPy) và B4 (Hypernetwork-LSTM): đối chiếu torch, nhân quả, 3 khúc, S_i/ω, độ nhạy, biên.

Không dùng lại phép kiểm của tests/test_nets.py (sai phân hữu hạn, đổi dữ liệu sau t bằng nhiễu): ở đây đối chiếu
torch autograd, liệt kê mẫu bằng vòng lặp thuần, đầu độc bằng NaN/1e12, tự tính lại S_i và ω từ dự báo của mạng tham chiếu.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from app.models import hypernet_lstm as hl
from app.models import views as v

L, H = 10, 5
KW = {"lookback": L, "horizon": H, "epochs": 12, "seed": 7}
B3 = {"hidden": 8, "lr": 0.01, "val_frac": 0.4, **KW}
B4 = {"hidden": 8, "emb_dim": 3, "hyper_hidden": 8, "lr": 0.005, "val_frac": 0.4, **KW}
MODELS = [(v.LSTMViews, B3), (hl.HypernetLSTMViews, B4)]


def gen(seed=0, signal=(0.006, 0.002), t=700, n=6, ar=0.97):
    """signal=(sd nhiễu, sd đổi mới của độ lệch AR); signal=None: nhiễu trắng sd 0,01."""
    rng = np.random.default_rng(seed)
    if signal is None:
        x = 0.01 * rng.standard_normal((t, n))
    else:
        m = np.zeros((t, n))
        for k in range(1, t):
            m[k] = ar * m[k - 1] + signal[1] * rng.standard_normal(n)
        x = signal[0] * rng.standard_normal((t, n)) + m
    return pd.DataFrame(x, index=pd.bdate_range("2018-01-01", periods=t), columns=[f"T{j:02d}" for j in range(n)])


def market_of(r):
    return pd.DataFrame({"VN30": 1000 * np.exp(np.cumsum(r.mean(axis=1).to_numpy()))}, index=r.index)


def fit_predict(cls, kw, r, as_of, mk):
    m = cls(**kw).fit(r, as_of, mk)
    return m, m.predict(r, as_of, mk)


def _torch_ref(P, X, y):
    """LSTM tham chiếu bằng torch.nn.LSTM (float64) với trọng số chép từ P; trả (yhat, loss, grads theo khoá của P)."""
    h = P["Wh"].shape[0]
    net = torch.nn.LSTM(1, h, batch_first=True).double()
    with torch.no_grad():
        net.weight_ih_l0.copy_(torch.as_tensor(P["Wx"]).reshape(4 * h, 1))
        net.weight_hh_l0.copy_(torch.as_tensor(P["Wh"].T))
        net.bias_ih_l0.copy_(torch.as_tensor(P["b"]))
        net.bias_hh_l0.zero_()
    Wo = torch.as_tensor(P["Wo"], dtype=torch.float64).clone().requires_grad_(True)
    bo = torch.as_tensor(P["bo"], dtype=torch.float64).clone().requires_grad_(True)
    _, (hn, _) = net(torch.as_tensor(X).unsqueeze(-1))
    yh = hn[-1] @ Wo + bo[0]
    loss = ((yh - torch.as_tensor(y)) ** 2).mean()
    loss.backward()
    g = {"Wx": net.weight_ih_l0.grad.reshape(-1), "Wh": net.weight_hh_l0.grad.T, "b": net.bias_ih_l0.grad,
         "Wo": Wo.grad, "bo": bo.grad}
    return yh.detach().numpy(), float(loss.detach()), {k: x.numpy() for k, x in g.items()}


@pytest.mark.parametrize("h,B,Ls,scale,seed", [(4, 5, 6, 0.5, 0), (16, 32, 20, 0.3, 1), (3, 1, 1, 1.0, 2),
                                               (8, 7, 60, 0.2, 3), (5, 9, 12, 1.5, 4)])
def test_lstm_forward_and_all_gradients_match_torch(h, B, Ls, scale, seed):
    """Forward < 1e-10, gradient mọi tham số < 1e-8 so với torch.nn.LSTM (thứ tự cổng i,f,g,o), nhiều cỡ và độ lớn trọng số."""
    rng = np.random.default_rng(seed)
    P = {k: a.astype(np.float64) + scale * rng.standard_normal(a.shape) for k, a in v.init_params(h, rng).items()}
    X, y = 2 * rng.standard_normal((B, Ls)), rng.standard_normal(B)
    yh_ref, loss_ref, g_ref = _torch_ref(P, X, y)
    yh, _ = v.lstm_forward(P, X)
    loss, G = v.mse_loss_grads(P, X, y)
    err_f = np.abs(yh - yh_ref).max()
    err_g = {k: np.abs(G[k] - g_ref[k]).max() for k in g_ref}
    print(f"h={h} B={B} L={Ls} forward err={err_f:.2e} loss err={abs(loss - loss_ref):.2e} grad err={err_g}")
    assert set(G) == set(g_ref)
    assert err_f < 1e-10 and abs(loss - loss_ref) < 1e-10
    for k, e in err_g.items():
        assert e < 1e-8, (k, e)


def test_forget_gate_bias_block_is_second_gate():
    """init_params đặt bias 1 cho khối cổng quên = khối thứ 2 (f) của thứ tự i,f,g,o: đối chiếu với torch cho thấy f ở khối 2."""
    P = v.init_params(4, np.random.default_rng(0))
    assert np.all(P["b"][4:8] == 1.0) and np.all(P["b"][:4] == 0) and np.all(P["b"][8:] == 0)
    P = {k: np.zeros_like(a) for k, a in P.items()} | {"b": P["b"], "bo": np.array([0.3])}
    yh, _ = v.lstm_forward(P, np.ones((2, 5)))
    yh_ref, _, _ = _torch_ref(P, np.ones((2, 5)), np.zeros(2))
    np.testing.assert_allclose(yh, yh_ref, atol=1e-12)


def test_adam_with_clipping_matches_torch_adam():
    """3 bước Adam toàn lô + cắt chuẩn gradient 1,0 của adam_train khớp torch.optim.Adam + clip_grad_norm_ (float64)."""
    rng = np.random.default_rng(5)
    h, n, Ls = 6, 40, 8
    P0 = {k: a + 0.4 * rng.standard_normal(a.shape) for k, a in v.init_params(h, rng).items()}
    X, y = 3 * rng.standard_normal((n, Ls)), 5 * rng.standard_normal(n)
    P = {k: a.copy() for k, a in P0.items()}
    v.adam_train(P, X, y, epochs=3, lr=0.01, rng=np.random.default_rng(0), batch=n)
    net = torch.nn.LSTM(1, h, batch_first=True).double()
    with torch.no_grad():
        net.weight_ih_l0.copy_(torch.as_tensor(P0["Wx"]).reshape(4 * h, 1))
        net.weight_hh_l0.copy_(torch.as_tensor(P0["Wh"].T))
        net.bias_ih_l0.copy_(torch.as_tensor(P0["b"]))
        net.bias_hh_l0.zero_()
    Wo = torch.nn.Parameter(torch.as_tensor(P0["Wo"]).clone())
    bo = torch.nn.Parameter(torch.as_tensor(P0["bo"]).clone())
    params = [net.weight_ih_l0, net.weight_hh_l0, net.bias_ih_l0, Wo, bo]
    opt = torch.optim.Adam(params, lr=0.01, betas=(0.9, 0.999), eps=1e-8)
    Xt, yt = torch.as_tensor(X).unsqueeze(-1), torch.as_tensor(y)
    for _ in range(3):
        _, (hn, _) = net(Xt)
        loss = ((hn[-1] @ Wo + bo[0] - yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ref = {"Wx": net.weight_ih_l0.detach().reshape(-1).numpy(), "Wh": net.weight_hh_l0.detach().T.numpy(),
           "b": net.bias_ih_l0.detach().numpy(), "Wo": Wo.detach().numpy(), "bo": bo.detach().numpy()}
    errs = {k: np.abs(P[k] - ref[k]).max() for k in ref}
    print("adam err:", errs)
    assert max(errs.values()) < 1e-9


def _brute_samples(R, p, L_, H_):
    """Mẫu được phép tại vị trí p: cửa sổ [s-L+1..s], nhãn R[s+1..s+H] có s+H + H < p (embargo), không NaN."""
    out = {}
    for s in range(L_ - 1, p):
        e = s + H_
        if e + H_ >= p:
            break
        for i in range(R.shape[1]):
            w, lab = R[s - L_ + 1:s + 1, i], R[s + 1:e + 1, i]
            if np.isfinite(w).all() and np.isfinite(lab).all():
                out[(s, i)] = (w, lab.sum())
    return out


@pytest.mark.parametrize("pos,offset", [(300, "0h"), (300, "13h"), (450, "0h"), (120, "0h")])
def test_sample_set_equals_hand_enumeration(pos, offset):
    """Tập mẫu mà `prepare` dùng = tập tính tay (nhãn cuối + H < t); kể cả as_of không rơi đúng 0h và dữ liệu có NaN."""
    r = gen(1, n=4, t=500)
    r.iloc[:60, 1] = np.nan
    r.iloc[200:210, 2] = np.nan
    as_of = r.index[pos] + pd.Timedelta(offset)
    P = v.prepare(r, as_of, L, H, 0.4)
    exp = _brute_samples(r.to_numpy(), pos, L, H)
    got = set(zip(P.s.tolist(), P.i.tolist()))
    assert got == set(exp), (len(got), len(exp))
    assert max(s + 2 * H for s, _ in got) < pos
    sc = P.scale
    for s, i, x, y in zip(P.s[:200], P.i[:200], P.X[:200], P.y[:200]):
        w, lab = exp[(s, i)]
        np.testing.assert_allclose(x, np.clip(w / sc[i], -10, 10), atol=1e-12)
        np.testing.assert_allclose(y, lab / (sc[i] * np.sqrt(H)), atol=1e-12)


@pytest.mark.parametrize("cls,kw", MODELS)
@pytest.mark.parametrize("poison", [np.nan, 1e12])
def test_poisoning_everything_after_as_of_changes_nothing(cls, kw, poison):
    """Đầu độc returns VÀ market sau t bằng NaN / 1e12: fit+predict (q, ω, S, kept) y hệt."""
    r = gen(2)
    mk = market_of(r)
    t = 520
    as_of = r.index[t]
    r2, mk2 = r.copy(), mk.copy()
    r2.iloc[t + 1:] = poison
    mk2.iloc[t + 1:] = poison
    a, va = fit_predict(cls, kw, r, as_of, mk)
    b, vb = fit_predict(cls, kw, r2, as_of, mk2)
    for f in ("q", "omega", "skill", "kept"):
        np.testing.assert_allclose(getattr(va, f), getattr(vb, f), atol=1e-12, rtol=0) if f != "kept" else \
            np.testing.assert_array_equal(va.kept, vb.kept)
    np.testing.assert_array_equal(a.scale_, b.scale_)
    assert va.kept.any()


@pytest.mark.parametrize("cls,kw", MODELS)
def test_poisoning_embargo_zone_labels_changes_nothing_in_fit(cls, kw):
    """Dòng trong (t-H-1, t] chỉ được là ĐẦU VÀO của predict, không thuộc nhãn huấn luyện: đầu độc bằng NaN không đổi fit."""
    r = gen(3)
    mk = market_of(r)
    t = 520
    as_of = r.index[t]
    cut = v.label_cutoff(r.index, as_of, H)
    assert cut + H < t
    r2 = r.copy()
    r2.iloc[cut + 1:t + 1] = np.nan
    a = cls(**kw).fit(r, as_of, mk)
    b = cls(**kw).fit(r2, as_of, mk)
    np.testing.assert_allclose(a.skill_, b.skill_, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.omega_, b.omega_, atol=1e-12, rtol=0)


@pytest.mark.parametrize("cls,kw", MODELS)
def test_one_more_label_row_inside_embargo_is_used_exactly_when_allowed(cls, kw):
    """Biên chính xác: đổi dòng cut+1 (= ngay sau nhãn cuối được phép) KHÔNG đổi fit; đổi dòng `cut` (nhãn cuối) PHẢI đổi fit."""
    r = gen(3)
    mk = market_of(r)
    t = 520
    as_of = r.index[t]
    cut = v.label_cutoff(r.index, as_of, H)
    base = cls(**kw).fit(r, as_of, mk)
    r1 = r.copy()
    r1.iloc[cut + 1] += 0.5
    same = cls(**kw).fit(r1, as_of, mk)
    np.testing.assert_allclose(base.omega_, same.omega_, atol=1e-12, rtol=0)
    r2 = r.copy()
    r2.iloc[cut] += 0.5
    diff = cls(**kw).fit(r2, as_of, mk)
    assert not np.allclose(base.omega_, diff.omega_, atol=1e-12, rtol=0)


def _state_by_hand(r, mk, t):
    """s_t tính tay chỉ từ dữ liệu ≤ t."""
    R = r.to_numpy()[:t + 1]
    P = mk["VN30"].to_numpy()[:t + 1]
    lp = np.log(P)
    vol = np.std(np.diff(lp)[-20:], ddof=1)
    full20 = np.isfinite(R[-20:]).all(0)
    breadth = (R[-20:].sum(0)[full20] > 0).mean()
    mom = lp[-1] - lp[-61]
    dd = P[-1] / P.max() - 1
    w = R[-60:]
    w = w[:, np.isfinite(w).all(0)]
    C = np.corrcoef(w.T)
    k = C.shape[0]
    return np.array([vol, breadth, mom, dd, (C.sum() - k) / (k * (k - 1))])


def test_market_state_matches_hand_computation_and_is_causal():
    r = gen(4, n=8, t=400)
    r.iloc[:150, 3] = np.nan
    mk = market_of(r)
    full = hl.market_state(r, mk)
    assert list(full.columns) == ["vol20", "breadth20", "mom60", "drawdown", "avg_corr60"]
    for t in (80, 200, 399):
        np.testing.assert_allclose(full.iloc[t].to_numpy(), _state_by_hand(r, mk, t), atol=1e-10)
        r2, mk2 = r.copy(), mk.copy()
        r2.iloc[t + 1:] = np.nan if t % 2 else 1e12
        mk2.iloc[t + 1:] = np.nan if t % 2 else 1e12
        np.testing.assert_allclose(hl.market_state(r2, mk2).iloc[t].to_numpy(), full.iloc[t].to_numpy(), atol=1e-12)
    assert full.iloc[:59].isna().any(axis=1).all()


def test_market_state_uses_only_past_when_market_has_extra_dates():
    """market có thêm ngày ngoài lưới của returns (cuối tuần, tương lai) -> s_t vẫn chỉ dùng giá ≤ ngày t (ffill)."""
    r = gen(5, n=5, t=300)
    mk = market_of(r)
    extra = pd.DataFrame({"VN30": [1e9] * 3}, index=pd.to_datetime(["2030-01-01", "2030-01-02", "2030-01-03"]))
    a = hl.market_state(r, mk)
    b = hl.market_state(r, pd.concat([mk, extra]))
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("vf", [0.25, 0.4])
@pytest.mark.parametrize("pos", [400, 600])
def test_three_chunks_disjoint_ordered_purged(vf, pos):
    r = gen(6, n=5, t=700)
    P = v.prepare(r, r.index[pos], L, H, vf)
    tr, es, va = P.tr, P.es, P.va
    assert not (tr & es).any() and not (tr & va).any() and not (es & va).any()
    s = P.s
    assert tr.sum() > 0 and es.sum() > 0 and va.sum() > 0
    assert s[tr].max() + H <= s[es].min() and s[es].max() + H <= s[va].min()
    frac = (es.sum() + va.sum()) / len(s)
    assert vf * 0.7 < frac < vf * 1.05, frac
    assert 0.3 < va.sum() / (es.sum() + va.sum()) < 0.65
    assert s[va].max() + H + H < pos


@pytest.mark.parametrize("cls,kw", MODELS)
def test_estimation_chunk_labels_do_not_affect_weights_scale_or_state_norm(cls, kw):
    """Đổi NHÃN của khúc ước lượng (NaN các dòng chỉ là nhãn va, giữ nguyên đầu vào es) -> trọng số, scale, chuẩn hoá s_t y hệt."""
    r = gen(7)
    mk = market_of(r)
    t = 560
    as_of = r.index[t]
    st = hl.market_state(r.iloc[:t + 1], mk).to_numpy() if cls is hl.HypernetLSTMViews else None
    P = v.prepare(r, as_of, L, H, kw["val_frac"], st)
    first_va = int(P.s[P.va].min())
    r2 = r.copy()
    r2.iloc[first_va + 1:] = 100.0 * np.random.default_rng(0).standard_normal(r2.iloc[first_va + 1:].shape)
    a, b = cls(**kw).fit(r, as_of, mk), cls(**kw).fit(r2, as_of, mk)
    np.testing.assert_array_equal(a.scale_, b.scale_)
    assert a.best_epoch_ == b.best_epoch_ and a.es_history_ == b.es_history_
    if cls is v.LSTMViews:
        for k in a.params_:
            np.testing.assert_array_equal(a.params_[k], b.params_[k])
    else:
        np.testing.assert_array_equal(a.s_mean_, b.s_mean_)
        np.testing.assert_array_equal(a.s_std_, b.s_std_)
        for k, x in a.net_.state_dict().items():
            np.testing.assert_array_equal(x.numpy(), b.net_.state_dict()[k].numpy())
    assert not np.allclose(a.omega_, b.omega_)


def test_scale_estimated_on_train_rows_only():
    """scale_i = std của dòng ≤ (cuối nhãn huấn luyện cuối), không phải std cả mẫu, không gồm khúc es/va."""
    r = gen(8, n=4, t=600)
    r.iloc[300:, 2] *= 5.0
    as_of = r.index[560]
    P = v.prepare(r, as_of, L, H, 0.4)
    last_row = P.s[P.tr].max() + H
    np.testing.assert_allclose(P.scale, r.to_numpy()[:last_row + 1].std(0, ddof=0), rtol=1e-12)
    assert last_row < P.s[P.es].min() + H
    full_std = r.to_numpy()[:561].std(0)
    assert abs(P.scale[2] / full_std[2] - 1) > 0.05


def _ref_predict_b3(m, P, r):
    """Dự báo chuẩn hoá cho mọi mẫu của P bằng torch.nn.LSTM với trọng số của m (không dùng lstm_predict)."""
    h = m.params_["Wh"].shape[0]
    net = torch.nn.LSTM(1, h, batch_first=True).double()
    with torch.no_grad():
        net.weight_ih_l0.copy_(torch.as_tensor(m.params_["Wx"]).reshape(4 * h, 1))
        net.weight_hh_l0.copy_(torch.as_tensor(m.params_["Wh"].T))
        net.bias_ih_l0.copy_(torch.as_tensor(m.params_["b"]))
        net.bias_hh_l0.zero_()
        _, (hn, _) = net(torch.as_tensor(P.X).unsqueeze(-1))
        return (hn[-1] @ torch.as_tensor(m.params_["Wo"]) + m.params_["bo"][0]).numpy()


def _skill_omega_by_hand(P, mu_std, r, base_mask=None):
    """S_i = 1 − MSE_mô_hình/MSE_base, ω_i = MSE sai số, trên khúc ước lượng, đơn vị lợi suất gốc; base = TB nhãn thô tập huấn luyện."""
    R = r.to_numpy()
    N = R.shape[1]
    sk, om = np.zeros(N), np.full(N, np.inf)
    raw = np.array([R[s + 1:s + H + 1, i].sum() for s, i in zip(P.s, P.i)])
    base_mask = P.tr if base_mask is None else base_mask
    for j in range(N):
        trj = base_mask & (P.i == j)
        vaj = P.va & (P.i == j)
        if vaj.sum() < 20 or trj.sum() == 0:
            continue
        base = raw[trj].mean()
        pred = mu_std[vaj] * P.scale[j] * np.sqrt(H)
        err = pred - raw[vaj]
        sk[j] = 1 - np.mean(err ** 2) / np.mean((raw[vaj] - base) ** 2)
        om[j] = max(np.mean(err ** 2), 1e-12)
    return sk, om


def test_b3_skill_omega_kept_by_hand_with_torch_reference():
    r = gen(9)
    as_of = r.index[600]
    m = v.LSTMViews(**{**B3, "epochs": 15}).fit(r, as_of)
    vs = m.predict(r, as_of)
    P = v.prepare(r, as_of, L, H, B3["val_frac"])
    mu = _ref_predict_b3(m, P, r)
    sk, om = _skill_omega_by_hand(P, mu, r)
    print("B3 skill hand:", np.round(sk, 4), "model:", np.round(m.skill_, 4))
    np.testing.assert_allclose(m.skill_, sk, atol=1e-9)
    np.testing.assert_allclose(vs.skill, sk, atol=1e-9)
    kept = sk > 0
    np.testing.assert_array_equal(vs.kept, kept)
    np.testing.assert_allclose(vs.omega[kept], om[kept], rtol=1e-9)
    assert np.isinf(vs.omega[~kept]).all() and (vs.q[~kept] == 0).all()
    assert kept.any()


def test_b3_q_equals_reference_forecast_in_log_return_units():
    """q (kỳ hạn H, lợi suất log) = LSTM(cửa sổ chuẩn hoá cuối) × σ_i × √H, với mã giữ view."""
    r = gen(9)
    as_of = r.index[600]
    m = v.LSTMViews(**{**B3, "epochs": 15}).fit(r, as_of)
    vs = m.predict(r, as_of)
    W = r.to_numpy()[600 - L + 1:601].T
    P = v.prepare(r, as_of, L, H, B3["val_frac"])

    class _P:
        X = np.clip(W / P.scale[:, None], -10, 10)
    q_ref = _ref_predict_b3(m, _P, r) * P.scale * np.sqrt(H)
    np.testing.assert_allclose(vs.q[vs.kept], q_ref[vs.kept], atol=1e-10)


def test_b4_skill_omega_kept_by_hand_with_model_forward():
    r = gen(9)
    mk = market_of(r)
    as_of = r.index[600]
    m = hl.HypernetLSTMViews(**{**B4, "epochs": 15}).fit(r, as_of, mk)
    vs = m.predict(r, as_of, mk)
    state = hl.market_state(r.iloc[:601], mk).to_numpy()
    P = v.prepare(r, as_of, L, H, B4["val_frac"], state)
    rows = np.unique(P.s[P.tr])
    np.testing.assert_allclose(m.s_mean_, state[rows].mean(0), atol=1e-12)
    np.testing.assert_allclose(m.s_std_, state[rows].std(0), atol=1e-12)
    S = ((state[P.s] - state[rows].mean(0)) / state[rows].std(0)).astype(np.float32)
    m.net_.eval()
    with torch.no_grad():
        mu, _ = m.net_(torch.as_tensor(P.X, dtype=torch.float32), torch.as_tensor(P.i), torch.as_tensor(S))
    raw = np.array([r.to_numpy()[s + 1:s + H + 1, i].sum() for s, i in zip(P.s, P.i)])
    sk, om = _skill_omega_by_hand(P, mu.numpy().astype(float), r, base_mask=P.tr)
    print("B4 skill hand (base on net train set):", np.round(sk, 4), "model:", np.round(m.skill_, 4))
    sk2 = np.zeros(r.shape[1])
    for j in range(r.shape[1]):
        vaj = P.va & (P.i == j)
        err = mu.numpy()[vaj] * P.scale[j] * np.sqrt(H) - raw[vaj]
        sk2[j] = 1 - np.mean(err ** 2) / np.mean((raw[vaj] - P.base[j]) ** 2)
    sig = m.skill_ > 0
    np.testing.assert_allclose(m.skill_[sig], sk2[sig], atol=1e-4)
    assert (m.skill_[~sig] == 0).all() and (sk2[sig] > 0).all()
    kept = vs.kept
    np.testing.assert_array_equal(kept, m.skill_ > 0)
    assert np.isinf(vs.omega[~kept]).all() and np.isinf(vs.sigma_hat[~kept]).all() and (vs.q[~kept] == 0).all()
    np.testing.assert_allclose(vs.omega[kept], m.omega_[kept], rtol=1e-12)
    np.testing.assert_allclose(m.omega_[kept], om[kept], rtol=1e-3)
    assert kept.any()


def test_b4_base_uses_same_training_set_as_network():
    """Base = TB nhãn thô trên CÙNG tập huấn luyện của mạng; mẫu thiếu s_t bị loại TRƯỚC khi tách khúc."""
    r = gen(9)
    mk = market_of(r)
    as_of = r.index[600]
    m = hl.HypernetLSTMViews(**{**B4, "epochs": 3}).fit(r, as_of, mk)
    state = hl.market_state(r.iloc[:601], mk).to_numpy()
    P = v.prepare(r, as_of, L, H, B4["val_frac"], state)
    assert np.isfinite(state[P.s]).all()
    unfiltered = v.prepare(r, as_of, L, H, B4["val_frac"])
    assert len(P.s) < len(unfiltered.s)
    assert P.s[P.tr].min() >= 59
    R = r.to_numpy()
    raw = np.array([R[s + 1:s + H + 1, i].sum() for s, i in zip(P.s, P.i)])
    for j in range(r.shape[1]):
        used = P.tr & (P.i == j)
        print(f"ticker {j}: n_tr_net={used.sum()} base={P.base[j]:.3e} hand={raw[used].mean():.3e}")
        np.testing.assert_allclose(P.base[j], raw[used].mean(), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(m.s_mean_, state[np.unique(P.s[P.tr])].mean(0), atol=1e-12)


@pytest.mark.parametrize("vf", [0.25, 0.4])
def test_strong_signal_learned_by_both_models_all_seeds(vf):
    """AR(1) mạnh (nhiễu 0,006, đổi mới 0,002, hệ số 0,97): trên mỗi seed (0,1,2), cả B3 và B4 có S_i>0 ở > nửa số mã."""
    rows = []
    for seed in (0, 1, 2):
        r = gen(seed)
        mk = market_of(r)
        as_of = r.index[600]
        for cls, kw in MODELS:
            m = cls(**{**kw, "epochs": 25, "val_frac": vf}).fit(r, as_of, mk)
            rows.append((cls.__name__, seed, int((m.skill_ > 0).sum()), np.round(m.skill_, 2)))
    for row in rows:
        print(f"vf={vf}", row)
    for name, seed, n_pos, _ in rows:
        assert n_pos > 3, (name, seed, vf, n_pos)


def _white_noise_runs(cls, kw, vf):
    kept, sk = [], []
    for seed in range(6):
        r = gen(100 + seed, signal=None)
        m = cls(**{**kw, "epochs": 25, "val_frac": vf}).fit(r, r.index[600], market_of(r))
        kept.append(int((m.skill_ > 0).sum()))
        sk.append(m.skill_)
    return kept, np.array(sk)


@pytest.mark.parametrize("vf", [0.25, 0.4])
@pytest.mark.parametrize("cls,kw", MODELS)
def test_white_noise_kept_fraction_not_above_chance(cls, kw, vf):
    """Nhiễu trắng: tỷ lệ mã được giữ view (S_i>0) gộp 6 seed x 6 mã không vượt 0,5 (mức tung đồng xu).
    CHƯA RÕ yêu cầu ngưỡng: yêu cầu nói 'không vượt mức ngẫu nhiên hợp lý'; chọn 0,5."""
    kept, sk = _white_noise_runs(cls, kw, vf)
    print(f"vf={vf} {cls.__name__} kept per seed={kept} frac={sum(kept) / 36:.2f} mean skill={sk.mean():.4f} max={sk.max():.3f}")
    assert sum(kept) / 36 <= 0.5, (cls.__name__, kept)


@pytest.mark.parametrize("vf", [0.25, 0.4])
@pytest.mark.parametrize("cls,kw", MODELS)
def test_white_noise_skill_is_small_not_illusory(cls, kw, vf):
    """Nhiễu trắng: S_i trung bình ≤ 0,05 và không mã nào > 0,25 (kỹ năng thật phải cỡ 0,5 như ở tín hiệu mạnh)."""
    _, sk = _white_noise_runs(cls, kw, vf)
    assert sk.mean() <= 0.05 and sk.max() <= 0.25, (sk.mean(), sk.max())


@pytest.mark.parametrize("cls,kw", MODELS)
def test_late_listed_and_delisted_tickers(cls, kw):
    r = gen(10, n=6)
    r.iloc[:300, 0] = np.nan
    r.iloc[570:, 1] = np.nan
    r.iloc[:575, 1] = np.nan
    r.iloc[480:, 2] = np.nan
    mk = market_of(gen(10, n=6))
    as_of = r.index[600]
    m = cls(**kw).fit(r, as_of, mk)
    vs = m.predict(r, as_of, mk)
    assert vs.kept[0] or vs.skill[0] <= 0
    assert np.isfinite(m.skill_).all() and np.isfinite(vs.q).all() and not np.isnan(vs.omega).any()
    for j in (1, 2):
        assert not vs.kept[j] and np.isinf(vs.omega[j]) and vs.q[j] == 0, j
    assert m.skill_[1] == 0 and np.isinf(m.omega_[1])
    np.testing.assert_array_equal(vs.kept, vs.kept & (vs.skill > 0))
    assert vs.kept.sum() >= 1


@pytest.mark.parametrize("cls,kw", MODELS)
def test_tiny_universe_three_tickers(cls, kw):
    r = gen(11, n=3, t=600)
    mk = market_of(r)
    vs = cls(**kw).fit(r, r.index[500], mk).predict(r, r.index[500], mk)
    assert len(vs.tickers) == 3 and vs.q.shape == (3,)
    assert np.isfinite(vs.q).all() and not np.isnan(vs.omega).any()
    assert (np.isinf(vs.omega) == ~vs.kept).all()


def test_two_tickers_b4_fails_loudly_or_works():
    """N=2: avg_corr60 cần ≥3 mã nên s_t luôn NaN. Yêu cầu không nói rõ N<3 -> chấp nhận ValueError rõ ràng, không lỗi khác."""
    r = gen(11, n=2, t=600)
    try:
        hl.HypernetLSTMViews(**B4).fit(r, r.index[500], market_of(r))
    except ValueError:
        pass


def test_minimum_data_threshold_b3_value_error_only_then_valid():
    """Giảm dần dữ liệu: mọi lỗi phải là ValueError (không IndexError/NaN ngầm); khi fit được, đầu ra hợp lệ và các khúc ≥ 20 mẫu."""
    r = gen(12, n=3, t=700)
    first_ok = None
    for pos in range(2 * H + L, 400, 7):
        try:
            m = v.LSTMViews(**{**B3, "epochs": 2}).fit(r, r.index[pos])
        except ValueError:
            assert first_ok is None, "fit từng được nhưng với nhiều dữ liệu hơn lại lỗi"
            continue
        first_ok = first_ok or pos
        vs = m.predict(r, r.index[pos])
        assert np.isfinite(vs.q).all() and not np.isnan(vs.omega).any()
        P = v.prepare(r, r.index[pos], L, H, B3["val_frac"])
        assert P.tr.sum() >= 100 and P.es.sum() >= 20 and P.va.sum() >= 20
    assert first_ok is not None and first_ok < 400
    print("dữ liệu nhỏ nhất fit được (N=3, vf 0.4): pos =", first_ok)


def _fitted(cls, kw):
    r = gen(13)
    mk = market_of(r)
    t = 500
    return r, mk, r.index[t], cls(**kw).fit(r, r.index[t], mk)


@pytest.mark.parametrize("cls,kw", MODELS)
def test_predict_with_reordered_columns_follows_predict_order(cls, kw):
    """Đảo cột: ViewSet.tickers = cột lúc predict; view của từng mã giữ nguyên (B3 chính xác, B4 s_t không phụ thuộc thứ tự)."""
    r, mk, as_of, m = _fitted(cls, kw)
    a = m.predict(r, as_of, mk)
    rev = r[r.columns[::-1]]
    b = m.predict(rev, as_of, mk)
    assert b.tickers == list(rev.columns)
    for f in ("q", "omega", "skill", "kept"):
        np.testing.assert_allclose(getattr(b, f)[::-1].astype(float), getattr(a, f).astype(float), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("cls,kw", MODELS)
def test_predict_with_new_ticker_leaves_known_views_unchanged(cls, kw):
    """Thêm mã chưa học (ở giữa và cuối): mã mới q=0, ω=inf, kept=False, skill=0 (B4 sigma_hat=inf); mã chung không đổi."""
    r, mk, as_of, m = _fitted(cls, kw)
    a = m.predict(r, as_of, mk)
    extra = gen(99, n=2).set_axis(["NEW1", "NEW2"], axis=1)
    r2 = pd.concat([r.iloc[:, :3], extra[["NEW1"]], r.iloc[:, 3:], extra[["NEW2"]]], axis=1)
    b = m.predict(r2, as_of, mk)
    assert b.tickers == list(r2.columns)
    new = np.array([c.startswith("NEW") for c in r2.columns])
    assert not b.kept[new].any() and (b.q[new] == 0).all() and np.isinf(b.omega[new]).all() and (b.skill[new] == 0).all()
    if hasattr(b, "sigma_hat") and b.sigma_hat is not None and cls is hl.HypernetLSTMViews:
        assert np.isinf(b.sigma_hat[new]).all()
    for f in ("q", "omega", "skill", "kept"):
        np.testing.assert_allclose(getattr(b, f)[~new].astype(float), getattr(a, f).astype(float), atol=1e-12, rtol=0)
    assert a.kept.any()


@pytest.mark.parametrize("cls,kw", MODELS)
def test_predict_with_missing_ticker_skips_it(cls, kw):
    """Bớt mã đã học: ViewSet chỉ gồm cột còn lại; B3 view mã còn lại y hệt; B4 chấp nhận đổi (s_t) nhưng phải hợp lệ."""
    r, mk, as_of, m = _fitted(cls, kw)
    a = m.predict(r, as_of, mk)
    sub = r[["T04", "T01", "T02"]]
    b = m.predict(sub, as_of, mk)
    assert b.tickers == ["T04", "T01", "T02"] and b.q.shape == (3,)
    assert (np.isinf(b.omega) == ~b.kept).all() and np.isfinite(b.q).all()
    pos = [4, 1, 2]
    np.testing.assert_allclose(b.skill, a.skill[pos], atol=1e-12)
    if cls is v.LSTMViews:
        np.testing.assert_allclose(b.q, a.q[pos], atol=1e-12)
        np.testing.assert_allclose(b.omega, a.omega[pos], atol=0)
        np.testing.assert_array_equal(b.kept, a.kept[pos])
    else:
        np.testing.assert_array_equal(b.kept, a.kept[pos])


@pytest.mark.parametrize("cls,kw", MODELS)
def test_predict_with_only_unknown_tickers_keeps_nothing(cls, kw):
    _r, mk, as_of, m = _fitted(cls, kw)
    other = gen(98, n=3).set_axis(["X1", "X2", "X3"], axis=1)
    b = m.predict(other, as_of, mk)
    assert b.tickers == ["X1", "X2", "X3"] and not b.kept.any() and (b.q == 0).all()
    assert np.isinf(b.omega).all() and (b.skill == 0).all()


@pytest.mark.parametrize("cls,kw", MODELS)
def test_predict_on_non_trading_day_uses_last_trading_day(cls, kw):
    r = gen(13)
    mk = market_of(r)
    k = 500 + (4 - r.index[500].weekday()) % 7
    m = cls(**kw).fit(r, r.index[k], mk)
    fri = r.index[k]
    sun = fri + pd.Timedelta(days=2)
    a, b = m.predict(r, fri, mk), m.predict(r, sun, mk)
    np.testing.assert_allclose(a.q, b.q, atol=1e-12)
    assert b.as_of == sun.date()


@pytest.mark.parametrize("cls,kw", MODELS)
def test_predict_window_shorter_than_lookback_keeps_nothing(cls, kw):
    r = gen(13)
    mk = market_of(r)
    m = cls(**kw).fit(r, r.index[500], mk)
    vs = m.predict(r, r.index[L - 2], mk)
    assert not vs.kept.any() and np.isinf(vs.omega).all() and (vs.q == 0).all()


@pytest.mark.parametrize("cls,kw", MODELS)
def test_fit_before_data_start_raises_value_error(cls, kw):
    r = gen(13)
    with pytest.raises(ValueError):
        cls(**kw).fit(r, r.index[0] - pd.Timedelta(days=5), market_of(r))
