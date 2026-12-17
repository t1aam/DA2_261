"""Ràng buộc khớp lệnh thực tế cho backtest — mặc định TẮT (`backtest.execution.enabled: false`: khớp đủ ở giá đóng cửa phiên t+1).

Khi bật, lệnh của mốc t vẫn khớp ở giá đóng cửa phiên i = t+1, nhưng:
1. Biên độ giá: nếu lợi suất (giá điều chỉnh) phiên i ≥ +`limit_trigger` thì coi mã đóng cửa tại giá trần → lệnh MUA không khớp;
   ≤ −`limit_trigger` → giá sàn → lệnh BÁN không khớp (HOSE ±7%; dùng giá điều chỉnh để ngày chia cổ tức/quyền không bị nhận là sàn).
2. Thanh khoản: số cổ phiếu mỗi lệnh ≤ `adv_cap` × khối lượng trung bình 20 phiên TRƯỚC phiên i (làm tròn xuống lô); ADV thiếu → không giới hạn.
3. Trượt giá: giá khớp mua p·(1+s), bán p·(1−s), s = `base_bps`/1e4 + σ20 · √(số cổ phiếu / ADV20), σ20 = độ lệch chuẩn lợi suất ngày
   20 phiên trước i (dạng căn bậc hai — GIẢ ĐỊNH, không hiệu chỉnh trên dữ liệu khớp lệnh thật).
Mọi đại lượng dùng dữ liệu ≤ i−1 trừ lợi suất phiên i (đã biết lúc khớp ở giá đóng cửa phiên i).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

DEFAULTS = {"enabled": False, "limit_trigger": 0.067, "adv_cap": 0.10, "base_bps": 5.0, "window": 20}


def config(settings):
    """Cấu hình khớp lệnh đã điền mặc định từ `settings["backtest"]["execution"]` (thiếu → tắt)."""
    return {**DEFAULTS, **((settings.get("backtest") or {}).get("execution") or {})}


@dataclass
class ExecModel:
    """Dữ liệu tính sẵn theo (ngày i, cột j): lợi suất phiên, ADV20 và σ20 của các phiên trước i."""
    ret: np.ndarray
    adv: np.ndarray
    sigma: np.ndarray
    cfg: dict
    stats: dict = field(default_factory=lambda: {"blocked_ceiling": 0, "blocked_floor": 0, "capped_adv": 0})

    @classmethod
    def build(cls, prices, volume, cfg):
        """`prices` (T×N giá điều chỉnh, NaN = không có giá), `volume` (T×N) cùng lịch/cột."""
        px = pd.DataFrame(prices)
        r = px.ffill().pct_change(fill_method=None)
        r[px.isna()] = np.nan
        w = int(cfg["window"])
        vol = pd.DataFrame(volume, dtype=float)
        adv = vol.rolling(w, min_periods=max(5, w // 2)).mean().shift(1)
        sig = r.rolling(w, min_periods=max(5, w // 2)).std().shift(1)
        return cls(r.to_numpy(), adv.to_numpy(), sig.to_numpy(), cfg)

    def constrain(self, orders, i, col_of, lot):
        """Lệnh sau khi bỏ lệnh chạm trần/sàn và cắt theo ADV (làm tròn xuống lô); cập nhật `stats`."""
        out = []
        trig = float(self.cfg["limit_trigger"])
        for o in orders:
            j = col_of[o.ticker]
            r = self.ret[i, j]
            if o.side == "BUY" and np.isfinite(r) and r >= trig:
                self.stats["blocked_ceiling"] += 1
                continue
            if o.side == "SELL" and np.isfinite(r) and r <= -trig:
                self.stats["blocked_floor"] += 1
                continue
            a = self.adv[i, j]
            if np.isfinite(a) and a > 0:
                cap = int(self.cfg["adv_cap"] * a // lot) * lot
                if o.shares > cap:
                    self.stats["capped_adv"] += 1
                    if cap <= 0:
                        continue
                    o = replace(o, shares=cap)
            out.append(o)
        return out

    def slip(self, j, shares, i):
        """Tỷ lệ trượt giá s ≥ 0 của lệnh `shares` cổ phiếu mã cột j tại phiên i."""
        s = float(self.cfg["base_bps"]) / 1e4
        a, sg = self.adv[i, j], self.sigma[i, j]
        if np.isfinite(a) and a > 0 and np.isfinite(sg):
            s += float(sg) * float(np.sqrt(shares / a))
        return s
