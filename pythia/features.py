"""Tạo đặc trưng (features) và nhãn (target).

Nguyên tắc: mọi feature tại ngày t chỉ được dùng dữ liệu <= t (không nhìn trước tương lai).
Chỉ có cột target mới dùng giá tương lai.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _align(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Đưa chuỗi ngoài về lịch của tài sản. Chỉ forward-fill (lấy giá trị gần nhất trong quá khứ)."""
    s = series.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(index)).ffill().reindex(index)


def external_features(df: pd.DataFrame, extras: dict | None) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if not extras:
        return out
    asset_ret = df["close"].pct_change()

    dxy = extras.get("dxy")
    if dxy is not None and len(dxy):
        # Tính trên lịch riêng của DXY rồi mới căn chỉnh -> lợi suất không bị méo bởi ngày nghỉ
        for n in (1, 5, 20):
            out[f"dxy_ret_{n}d"] = _align(dxy.pct_change(n), df.index)
        out["dxy_dist_ma50"] = _align(dxy / dxy.rolling(50).mean() - 1, df.index)
        out["dxy_rsi_14"] = _align(rsi(dxy, 14), df.index)
        dxy_on_asset = _align(dxy, df.index)
        out["corr_dxy_60d"] = asset_ret.rolling(60).corr(dxy_on_asset.pct_change())

    funding = extras.get("funding")
    if funding is not None and len(funding):
        f = funding.sort_index()
        out["funding_1d"] = _align(f, df.index)
        out["funding_7d"] = _align(f.rolling(7).mean(), df.index)
        out["funding_30d"] = _align(f.rolling(30).mean(), df.index)
        out["funding_z90"] = _align((f - f.rolling(90).mean()) / f.rolling(90).std(), df.index)
        # Trước khi có hợp đồng perpetual: để NaN (mô hình xử lý được NaN), không ffill ngược
        out.loc[out.index < f.index.min(), [c for c in out if c.startswith("funding")]] = np.nan

    return out


def build_features(df: pd.DataFrame, extras: dict | None = None) -> pd.DataFrame:
    close, high, low = df["close"], df["high"], df["low"]
    out = pd.DataFrame(index=df.index)
    log_ret = np.log(close).diff()

    for n in (1, 3, 5, 10, 20, 60):
        out[f"ret_{n}d"] = close.pct_change(n)
    for n in (10, 20, 60):
        out[f"vol_{n}d"] = log_ret.rolling(n).std()
    out["vol_ratio"] = out["vol_10d"] / out["vol_60d"]

    for n in (20, 50, 200):
        out[f"dist_ma{n}"] = close / close.rolling(n).mean() - 1

    out["rsi_14"] = rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (macd - signal) / close

    ma20, sd20 = close.rolling(20).mean(), close.rolling(20).std()
    out["bb_pctb"] = (close - (ma20 - 2 * sd20)) / (4 * sd20)

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr_pct"] = tr.rolling(14).mean() / close

    out["hl_range"] = (high - low) / close
    out["pos_in_52w"] = (close - close.rolling(252, min_periods=60).min()) / (
        close.rolling(252, min_periods=60).max() - close.rolling(252, min_periods=60).min()
    )

    if "volume" in df and df["volume"].fillna(0).gt(0).mean() > 0.9:
        vol = df["volume"].replace(0, np.nan)
        out["volume_z"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()

    out["dow"] = df.index.dayofweek
    out = pd.concat([out, external_features(df, extras)], axis=1)
    return out.replace([np.inf, -np.inf], np.nan)


def add_target(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """future_ret = lợi suất từ close[t] đến close[t+horizon]; target = 1 nếu tăng."""
    out = pd.DataFrame(index=df.index)
    out["future_ret"] = df["close"].shift(-horizon) / df["close"] - 1
    out["target"] = (out["future_ret"] > 0).astype(float)
    out.loc[out["future_ret"].isna(), "target"] = np.nan
    return out
