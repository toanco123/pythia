"""Backtest chiến lược đơn giản: giữ tài sản khi prob_up > ngưỡng, ngược lại cầm tiền mặt."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity: pd.DataFrame   # cột: strategy, buy_hold, position
    metrics: dict          # "Chiến lược" / "Mua & giữ" -> {chỉ số: giá trị}


def _metrics(daily_ret: pd.Series, periods_per_year: int) -> dict:
    equity = (1 + daily_ret).cumprod()
    years = len(daily_ret) / periods_per_year
    total = equity.iloc[-1] - 1
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 and equity.iloc[-1] > 0 else np.nan
    std = daily_ret.std()
    sharpe = daily_ret.mean() / std * np.sqrt(periods_per_year) if std > 0 else np.nan
    max_dd = (equity / equity.cummax() - 1).min()
    return {"Tổng lợi nhuận": total, "CAGR": cagr, "Sharpe": sharpe, "Max drawdown": max_dd}


def run_backtest(
    close: pd.Series,
    prob_up: pd.Series,
    threshold: float = 0.55,
    fee_bps: float = 10.0,
    periods_per_year: int = 365,
) -> BacktestResult:
    """Tín hiệu tính tại giá đóng cửa ngày t được áp dụng cho lợi suất t -> t+1."""
    close = close.loc[prob_up.index[0]:]
    next_ret = close.pct_change().shift(-1)            # lợi suất ngày kế tiếp
    position = (prob_up.reindex(close.index) > threshold).astype(float)

    turnover = position.diff().abs().fillna(position.iloc[0])
    strat = position * next_ret - turnover * fee_bps / 10_000

    frame = pd.DataFrame({"strategy": strat, "buy_hold": next_ret, "position": position}).dropna()
    equity = pd.DataFrame(
        {
            "strategy": (1 + frame["strategy"]).cumprod(),
            "buy_hold": (1 + frame["buy_hold"]).cumprod(),
            "position": frame["position"],
        }
    )

    m_strat = _metrics(frame["strategy"], periods_per_year)
    m_strat["% thời gian nắm giữ"] = frame["position"].mean()
    m_strat["Số lần vào/ra lệnh"] = int(turnover.loc[frame.index].sum())
    m_bh = _metrics(frame["buy_hold"], periods_per_year)
    m_bh["% thời gian nắm giữ"] = 1.0
    m_bh["Số lần vào/ra lệnh"] = 1
    return BacktestResult(equity=equity, metrics={"Chiến lược": m_strat, "Mua & giữ": m_bh})


def run_position_backtest(
    close: pd.Series,
    positions: dict,
    fee_bps: float = 10.0,
    periods_per_year: int = 365,
) -> BacktestResult:
    """Backtest nhiều chuỗi tỉ trọng liên tục (0..1) cùng lúc, so với mua & giữ.

    Tỉ trọng tại ngày t áp dụng cho lợi suất t -> t+1; phí tính trên phần tỉ trọng thay đổi.
    """
    start = max(p.dropna().index[0] for p in positions.values())
    close = close.loc[start:]
    next_ret = close.pct_change().shift(-1)

    rets = {"Mua & giữ": next_ret}
    avg_pos = {"Mua & giữ": 1.0}
    for name, pos in positions.items():
        p = pos.reindex(close.index).ffill().clip(lower=0)
        turnover = p.diff().abs().fillna(p.iloc[0])
        rets[name] = p * next_ret - turnover * fee_bps / 10_000
        avg_pos[name] = float(p.mean())

    frame = pd.DataFrame(rets).dropna()
    equity = (1 + frame).cumprod()
    metrics = {}
    for name in frame:
        m = _metrics(frame[name], periods_per_year)
        m["Biến động thực tế (năm)"] = frame[name].std() * np.sqrt(periods_per_year)
        m["Tỉ trọng trung bình"] = avg_pos[name]
        metrics[name] = m
    return BacktestResult(equity=equity, metrics=metrics)
