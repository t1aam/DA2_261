"""Mô hình đầu vào (pydantic) có cận chặt: số hữu hạn, vốn trong (0; 1e13], ≤ 30 mã, mã 3 chữ in hoa, chuỗi ≤ 500 ký tự, Monte Carlo ≤ 20000."""
from datetime import datetime
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.ui import basic
from app.ui import data as D

Ticker = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
Text = Annotated[str, StringConstraints(max_length=500)]
Fin = Annotated[float, Field(allow_inf_nan=False)]
NonNeg = Annotated[float, Field(ge=0, le=1e15, allow_inf_nan=False)]
RUN_PATTERN = r"^[A-Za-z0-9_.\-]{1,120}$"
RunId = Annotated[str, StringConstraints(pattern=RUN_PATTERN)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetupIn(Strict):
    """Thiết lập không trạng thái, đúng các trường của `data.Setup`; ý nghĩa và miền giá trị kiểm tiếp bằng `data.check_setup`."""
    capital: float = Field(gt=0, le=D.MAX_CAPITAL, allow_inf_nan=False)
    profile: Text
    risk_lambda: Fin
    w_max: Fin
    g_max: Fin
    holdings: Annotated[list[tuple[Ticker, NonNeg]], Field(max_length=30)] = []
    view_model: Literal["B4", "B3", "none"] = "B4"
    tau: Fin | None = None
    reject_cost: Fin | None = None
    cvar_limit: Fin | None = None
    dd_limit: Fin | None = None
    turnover_warn: Fin | None = None
    fee_rate: Fin | None = None

    def levers(self):
        """{tên: giá trị | None} của các tham số điều chỉnh."""
        return {k: getattr(self, k) for k in D.LEVERS}

    def holdings_frame(self):
        """DataFrame (ticker, shares) như bảng nhập ở trang Thiết lập."""
        return pd.DataFrame(list(self.holdings), columns=["ticker", "shares"])


class WithSetup(Strict):
    setup: SetupIn


class ProfileIn(Strict):
    answers: Annotated[list[int], Field(min_length=len(basic.QUESTIONS), max_length=len(basic.QUESTIONS))]


class AltIn(Strict):
    """Thông số thử của what-if: đổi hồ sơ, λ, trần mã, trần ngành và các tham số điều chỉnh.
    Tham số điều chỉnh: thiếu trường = giữ như thiết lập hiện tại; null = mặc định cấu hình."""
    profile: Text
    risk_lambda: Fin
    w_max: Fin
    g_max: Fin
    tau: Fin | None = None
    reject_cost: Fin | None = None
    cvar_limit: Fin | None = None
    dd_limit: Fin | None = None
    turnover_warn: Fin | None = None
    fee_rate: Fin | None = None


class ShockRow(Strict):
    kind: Literal["Mã", "Ngành", "VN30"]
    target: Text = ""
    shock_pct: Fin


class ManualView(Strict):
    ticker: Ticker
    q_pct: Fin


class MonteCarloIn(Strict):
    n: Annotated[int, Field(ge=100, le=20000)] = 10000
    dist: Literal["Chuẩn", "Student-t (đuôi dày)"] = "Chuẩn"
    df: Annotated[float, Field(ge=3, le=30, allow_inf_nan=False)] = 5.0
    names: Annotated[list[Text], Field(max_length=20)] | None = None


class ScenarioIn(Strict):
    setup: SetupIn
    simulate_at_data_date: bool = True
    shock_ix_pct: Annotated[float, Field(gt=-100, le=1000, allow_inf_nan=False)] = -10.0
    sector: Text | None = None
    shock_sec_pct: Annotated[float, Field(gt=-100, le=1000, allow_inf_nan=False)] = -15.0
    combined: Annotated[list[ShockRow], Field(max_length=30)] = []
    vol_mult: Annotated[float, Field(ge=0.1, le=5, allow_inf_nan=False)] = 1.0
    corr_pull: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0.0
    manual: Annotated[list[ManualView], Field(max_length=30)] = []
    hist_periods: Annotated[list[Text], Field(max_length=10)] | None = None
    mc: MonteCarloIn = MonteCarloIn()


class WhatIfIn(Strict):
    setup: SetupIn
    alt: AltIn
    simulate_at_data_date: bool = True


class ApprovalIn(Strict):
    decision: Literal["APPROVE", "SKIP"]


class RunRefIn(Strict):
    setup: SetupIn
    run_id: RunId


class HistPoint(Strict):
    time: datetime
    nav: Fin
    pnl: Fin


class MonitorIn(Strict):
    setup: SetupIn
    cost: Annotated[dict[Ticker, NonNeg], Field(max_length=30)] = {}
    loss_pct: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)] = 10.0
    gain_pct: Annotated[float, Field(ge=0, le=500, allow_inf_nan=False)] = 0.0
    run_id: RunId | None = None
    history: Annotated[list[HistPoint], Field(max_length=500)] = []
    live: bool = True


class ChatMsg(Strict):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(max_length=4000)]


class AssistantIn(Strict):
    setup: SetupIn
    question: Annotated[str, StringConstraints(max_length=1000)] | None = None
    quick: Literal["khuyen_nghi", "rui_ro", "du_lieu", "thi_truong", "backtest", "jev"] | None = None
    history: Annotated[list[ChatMsg], Field(max_length=20)] = []
    conversation_id: Annotated[str, StringConstraints(max_length=64)] | None = None
    known: Annotated[list[Annotated[str, StringConstraints(max_length=40000)]], Field(max_length=30)] = []
