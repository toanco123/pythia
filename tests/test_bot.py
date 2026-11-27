import numpy as np
import pandas as pd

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
    s = summarize_asset("Test <coin>", df, {"funding": funding}, horizon=5, periods_per_year=365)
    assert 0 < s.exposure <= 1 and s.vol_ann > 0
    assert any("Phiên gần nhất" in a for a in s.alerts)
    assert any("Funding cực đoan" in a for a in s.alerts)
    text = format_report([s], 5, errors=["Vàng: lỗi mạng"])
    assert "Test &lt;coin&gt;" in text          # tên được escape HTML
    assert "cảnh báo" in text and "Vàng: lỗi mạng" in text
