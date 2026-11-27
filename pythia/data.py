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
    currency: str = "USD"           # "USD" hoặc "VND", chỉ để hiển thị
    target_vol: float = 0.20        # biến động mục tiêu mặc định cho vol-targeting (năm hóa)
    news_query: str = ""            # truy vấn GDELT (lịch sử sắc thái tin tức), "" = không dùng
    headline_query: str = ""        # truy vấn Google News cho tiêu đề tin mới nhất
    headline_lang: str = "en"       # "en" hoặc "vi"
    fear_greed: bool = False        # dùng Crypto Fear & Greed Index


def _crypto(ticker: str, binance: str, target: float, name: str) -> AssetConfig:
    return AssetConfig(ticker, 365, ("dxy", "funding"), funding_symbol=binance, target_vol=target,
                       news_query=name, headline_query=name, fear_greed=True)


# GDELT có rất ít tin về từng mã Việt Nam (nhiều ngày không có bài nào), nên lịch sử tin tức
# dùng chung cho cả thị trường: tin chứng khoán từ các báo Việt Nam. Tiêu đề mới nhất thì theo từng mã.
VN_NEWS_QUERY = "sourcecountry:VM stock"


def _vn(ticker: str, target: float = 0.25, headline: str = "") -> AssetConfig:
    code = ticker.split(".")[0]
    return AssetConfig(ticker, 250, ("dxy",), currency="VND", target_vol=target, news_query=VN_NEWS_QUERY,
                       headline_query=headline or f"cổ phiếu {code}", headline_lang="vi")


ASSETS: dict[str, AssetConfig] = {
    # Crypto
    "Bitcoin (BTC)": _crypto("BTC-USD", "BTCUSDT", 0.45, "bitcoin"),
    "Ethereum (ETH)": _crypto("ETH-USD", "ETHUSDT", 0.60, "ethereum"),
    # Hàng hóa
    "Vàng (Gold futures)": AssetConfig("GC=F", 252, ("dxy",), target_vol=0.13,
                                         news_query='"gold price"', headline_query="gold price"),
    # Cổ phiếu Việt Nam (HOSE). Yahoo không có lịch sử VN-Index -> dùng ETF mô phỏng VN30
    "VN30 (ETF E1VFVN30)": _vn("E1VFVN30.VN", 0.18, headline="VN-Index chứng khoán"),
    "FPT": _vn("FPT.VN"),
    "Vietcombank (VCB)": _vn("VCB.VN"),
    "Hòa Phát (HPG)": _vn("HPG.VN", 0.30),
    "Vinamilk (VNM)": _vn("VNM.VN", 0.20),
    "Thế Giới Di Động (MWG)": _vn("MWG.VN", 0.30),
    "Techcombank (TCB)": _vn("TCB.VN", 0.30),
}


def custom_asset(ticker: str) -> AssetConfig:
    """Cấu hình đoán từ mã Yahoo bất kỳ: crypto (-USD) giao dịch 365 ngày, .VN là cổ phiếu Việt Nam."""
    t = ticker.strip().upper()
    if t.endswith("-USD"):
        return AssetConfig(t, 365, ("dxy",), target_vol=0.50, headline_query=f"{t[:-4]} crypto", fear_greed=True)
    if t.endswith(".VN"):
        return _vn(t)
    return AssetConfig(t, 252, ("dxy",), headline_query=f"{t} stock")


def get_asset(key: str) -> AssetConfig:
    """Tên trong ASSETS, hoặc một mã Yahoo bất kỳ."""
    if key in ASSETS:
        return ASSETS[key]
    for cfg in ASSETS.values():
        if cfg.ticker.upper() == key.strip().upper():
            return cfg
    return custom_asset(key)


def fmt_price(x: float, currency: str = "USD") -> str:
    if currency == "VND":
        return f"{x:,.0f} ₫".replace(",", ".")
    return f"${x:,.0f}" if abs(x) >= 1000 else f"${x:,.2f}"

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


def drop_no_trade(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ các dòng không có giao dịch thật: khối lượng 0 và giá đứng yên (high == low).

    Yahoo hay chèn những dòng như vậy vào ngày nghỉ lễ của sàn Việt Nam; giữ lại sẽ
    tạo lợi suất 0 giả và làm biến động bị đánh giá thấp.
    """
    if "volume" not in df:
        return df
    fake = (df["volume"].fillna(0) == 0) & (df["high"] == df["low"])
    return df[~fake]


# Biên độ dao động tối đa một phiên trên HOSE là ±7%. Biến động vượt xa mức này (ngưỡng 15%)
# chỉ có thể là chia tách / cổ tức bằng cổ phiếu Yahoo chưa điều chỉnh, hoặc dữ liệu lỗi.
VN_MAX_DAILY_MOVE = 0.15


def fix_unadjusted_jumps(df: pd.DataFrame, max_move: float) -> pd.DataFrame:
    """Điều chỉnh ngược giá trước mỗi cú nhảy bất thường để phiên đó có lợi suất 0
    (giống cách sàn điều chỉnh giá tham chiếu khi chia cổ tức bằng cổ phiếu)."""
    out = df.copy()
    price_cols = [c for c in ("open", "high", "low", "close") if c in out]
    ratio = out["close"] / out["close"].shift(1)
    for date in ratio.index[(ratio - 1).abs() > max_move]:
        r = out.loc[date, "close"] / out["close"].shift(1).loc[date]
        out.loc[out.index < date, price_cols] *= r
    return out


def _clean(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    df = drop_no_trade(df)
    if ticker.upper().endswith(".VN"):
        df = fix_unadjusted_jumps(df, VN_MAX_DAILY_MOVE)
    return df


def load_prices(ticker: str, start: str = "2014-01-01", force: bool = False) -> pd.DataFrame:
    """Trả về DataFrame OHLCV, ưu tiên đọc cache nếu còn mới."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{ticker.replace('=', '_').replace('^', '_')}.csv"

    if not force and _fresh(cache):
        return _clean(pd.read_csv(cache, index_col="date", parse_dates=True), ticker)

    import yfinance as yf

    try:
        raw = yf.download(ticker, start=start, interval="1d", auto_adjust=True, progress=False)
    except Exception:
        raw = pd.DataFrame()

    if raw is None or raw.empty:
        if cache.exists():  # mất mạng -> dùng cache cũ
            return _clean(pd.read_csv(cache, index_col="date", parse_dates=True), ticker)
        raise RuntimeError(f"Không tải được dữ liệu cho {ticker} (kiểm tra lại mã trên finance.yahoo.com)")

    df = _normalize(raw)
    df.to_csv(cache)  # cache lưu dữ liệu gốc, việc làm sạch luôn chạy khi đọc
    return _clean(df, ticker)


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
