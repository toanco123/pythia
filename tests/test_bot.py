import numpy as np
import pytest
import pandas as pd

from pythia.data import AssetConfig, custom_asset, drop_no_trade, fmt_price, get_asset
from pythia.report import format_report, summarize_asset
from pythia.telegram import split_message
from tests.test_volatility import garch_prices


def test_split_message_respects_limit_and_keeps_content():
    text = "\n\n".join(f"đoạn {i} " + "x" * 300 for i in range(40))
    parts = split_message(text, limit=1000)
    assert all(len(p) <= 1000 for p in parts)
    assert "".join(parts).replace("\n", "") == text.replace("\n", "")


def test_split_message_handles_single_huge_block():
    block = "\n".join("dòng " + "y" * 90 for i in range(100))
    parts = split_message(block, limit=1000)
    assert len(parts) > 1 and all(len(p) <= 1000 for p in parts)


def test_summary_and_report_on_synthetic_data():
    df = garch_prices(1200)
    df.iloc[-1, df.columns.get_loc("close")] = df["close"].iloc[-2] * 1.5   # phiên sốc +50%
    funding = pd.Series(0.002, index=df.index)                               # ~73%/năm: cực đoan
    cfg = AssetConfig("TEST-USD", 365, target_vol=0.45)
    s = summarize_asset("Test <coin>", df, {"funding": funding}, horizon=5, cfg=cfg, retrain_every=200)
    assert 0 < s.exposure <= 1 and s.vol_ann > 0
    assert any("Phiên gần nhất" in a for a in s.alerts)
    assert any("Funding cực đoan" in a for a in s.alerts)
    text = format_report([s], 5, errors=["Vàng: lỗi mạng"])
    assert "Test &lt;coin&gt;" in text          # tên được escape HTML
    assert "cảnh báo" in text and "Vàng: lỗi mạng" in text


def test_fmt_price_currency():
    assert fmt_price(44950, "VND") == "44.950 ₫"
    assert fmt_price(61381.4) == "$61,381"
    assert fmt_price(3.5) == "$3.50"


def test_get_asset_by_name_ticker_or_custom():
    assert get_asset("FPT").ticker == "FPT.VN"
    assert get_asset("fpt.vn").currency == "VND"            # khớp mã có sẵn, không phân biệt hoa thường
    assert get_asset("ETH-USD").funding_symbol == "ETHUSDT"
    vic = get_asset("vic.vn")
    assert (vic.ticker, vic.currency, vic.periods_per_year) == ("VIC.VN", "VND", 250)
    assert custom_asset("SOL-USD").periods_per_year == 365
    assert custom_asset("AAPL").currency == "USD"


def test_drop_no_trade_removes_fake_holiday_rows():
    idx = pd.date_range("2024-01-01", periods=4)
    df = pd.DataFrame({"open": [10, 11, 11, 12], "high": [10.5, 11.5, 11, 12.5], "low": [9.5, 10.5, 11, 11.5],
                       "close": [10, 11, 11, 12], "volume": [100, 200, 0, 300]}, index=idx)
    out = drop_no_trade(df)
    assert list(out.index) == [idx[0], idx[1], idx[3]]


def test_fix_unadjusted_jumps_back_adjusts_history():
    from pythia.data import fix_unadjusted_jumps

    idx = pd.date_range("2025-01-01", periods=5)
    close = [100.0, 102.0, 68.0, 69.0, 70.0]           # -33%: cổ tức cổ phiếu chưa điều chỉnh
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=idx)
    out = fix_unadjusted_jumps(df, 0.15)
    r = out["close"].pct_change()
    assert r.abs().max() < 0.05                        # không còn cú nhảy
    assert out["close"].iloc[-1] == 70.0               # giá gần nhất giữ nguyên
    assert r.iloc[1] == pytest.approx(0.02)            # lợi suất thật trước đó được bảo toàn
