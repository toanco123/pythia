"""Tải và cache dữ liệu: giá OHLCV theo ngày + dữ liệu bổ sung (DXY, funding rate)."""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class AssetConfig:
    ticker: str                     # mã Yahoo Finance
    periods_per_year: int           # số phiên / năm (để năm hóa Sharpe)
    extras: tuple = field(default_factory=tuple)   # dữ liệu bổ sung dùng cho tài sản này
    funding_symbol: str = ""        # mã hợp đồng perpetual trên Binance (nếu có "funding")


ASSETS: dict[str, AssetConfig] = {
    "Bitcoin (BTC)": AssetConfig("BTC-USD", 365, ("dxy", "funding"), funding_symbol="BTCUSDT"),
    "Vàng (Gold futures)": AssetConfig("GC=F", 252, ("dxy",)),
}

EXTRA_LABELS = {"dxy": "DXY (chỉ số đô la Mỹ)", "funding": "Funding rate (Binance perpetual)"}

DXY_TICKER = "DX-Y.NYB"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_TTL_SECONDS = 6 * 3600

COLUMNS = ["open", "high", "low", "close", "volume"]


def _fresh(path: Path) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < CACHE_TTL_SECONDS


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    # yfinance mới trả MultiIndex columns (Price, Ticker) kể cả khi chỉ 1 mã
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[[c for c in COLUMNS if c in df.columns]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["close"])


def load_prices(ticker: str, start: str = "2014-01-01", force: bool = False) -> pd.DataFrame:
    """Trả về DataFrame OHLCV, ưu tiên đọc cache nếu còn mới."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{ticker.replace('=', '_')}.csv"

    if not force and _fresh(cache):
        return pd.read_csv(cache, index_col="date", parse_dates=True)

    import yfinance as yf

    try:
        raw = yf.download(ticker, start=start, interval="1d", auto_adjust=True, progress=False)
    except Exception:
        raw = pd.DataFrame()

    if raw is None or raw.empty:
        if cache.exists():  # mất mạng -> dùng cache cũ
            return pd.read_csv(cache, index_col="date", parse_dates=True)
        raise RuntimeError(f"Không tải được dữ liệu cho {ticker}")

    df = _normalize(raw)
    df.to_csv(cache)
    return df


# ---------------------------------------------------------------- Funding rate
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&limit=1000&startTime={start}"
FUNDING_START_MS = 1567296000000  # 2019-09-01, trước khi Binance mở BTCUSDT perpetual


def _fetch_funding_raw(symbol: str) -> pd.DataFrame:
    rows, start = [], FUNDING_START_MS
    for _ in range(50):  # an toàn: tối đa 50 trang x 1000 dòng
        url = BINANCE_FUNDING_URL.format(symbol=symbol, start=start)
        with urllib.request.urlopen(url, timeout=20) as resp:
            page = json.loads(resp.read())
        if not page:
            break
        rows.extend(page)
        last = int(page[-1]["fundingTime"])
        if len(page) < 1000 or last <= start:
            break
        start = last + 1
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms")
    df["rate"] = df["fundingRate"].astype(float)
    return df[["time", "rate"]].drop_duplicates("time").sort_values("time")


def load_funding(symbol: str, force: bool = False) -> pd.Series:
    """Funding rate cộng dồn theo ngày UTC (thường 3 lần/ngày: 00h, 08h, 16h).

    Giá trị của ngày t là tổng các lần funding trong ngày t, đều đã biết trước khi
    nến ngày t (UTC) đóng cửa, nên dùng làm feature tại t không bị nhìn trước.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"funding_{symbol}.csv"
    if not force and _fresh(cache):
        return pd.read_csv(cache, index_col="date", parse_dates=True)["funding"]

    try:
        raw = _fetch_funding_raw(symbol)
    except Exception:
        if cache.exists():
            return pd.read_csv(cache, index_col="date", parse_dates=True)["funding"]
        raise

    daily = raw.groupby(raw["time"].dt.floor("D"))["rate"].sum()
    daily.index.name = "date"
    daily.name = "funding"
    daily.to_frame().to_csv(cache)
    return daily


def load_extras(cfg: AssetConfig, force: bool = False) -> dict:
    """Tải các nguồn bổ sung của tài sản. Nguồn nào lỗi thì bỏ qua, không làm sập app."""
    out, errors = {}, {}
    if "dxy" in cfg.extras:
        try:
            out["dxy"] = load_prices(DXY_TICKER, force=force)["close"]
        except Exception as e:  # noqa: BLE001
            errors["dxy"] = str(e)
    if "funding" in cfg.extras and cfg.funding_symbol:
        try:
            out["funding"] = load_funding(cfg.funding_symbol, force=force)
        except Exception as e:  # noqa: BLE001
            errors["funding"] = str(e)
    out["_errors"] = errors
    return out
