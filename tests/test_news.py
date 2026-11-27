import numpy as np
import pandas as pd

from pythia.news import fng_label, news_features, parse_rss, score_headline


def test_score_headline_vietnamese_keeps_diacritics():
    assert score_headline("VN-Index giảm sâu, sắc đỏ bao trùm") < 0
    assert score_headline("Lợi nhuận tăng trưởng kỷ lục, cổ phiếu bứt phá") > 0
    # "sắp" không được nhầm thành "sập", "do" không nhầm thành "đỏ"
    assert score_headline("Cổ phiếu FPT sắp chia cổ tức do kết quả kinh doanh") == 0
    # Cụm dài khớp trước: "giảm lỗ" là tin tốt
    assert score_headline("Doanh nghiệp giảm lỗ") > 0


def test_score_headline_english_word_boundaries():
    assert score_headline("Bitcoin plunges as liquidations mount") < 0
    assert score_headline("Gold rallies to record high") > 0
    assert score_headline("Bank of America raises target") == 0   # "ban" không khớp trong "bank"


RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Bitcoin rebounds as markets stabilize - CoinDesk</title><link>https://x/1</link>
<pubDate>Thu, 26 Nov 2026 10:00:00 GMT</pubDate><source url="https://coindesk.com">CoinDesk</source></item>
<item><title>Bitcoin slumps below support - Reuters</title><link>https://x/2</link>
<pubDate>Thu, 26 Nov 2026 12:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source></item>
</channel></rss>"""


def test_parse_rss_strips_source_and_scores():
    items = parse_rss(RSS)
    assert [h.title for h in items] == ["Bitcoin rebounds as markets stabilize", "Bitcoin slumps below support"]
    assert items[0].source == "CoinDesk" and items[0].score > 0 and items[1].score < 0
    assert items[1].published == pd.Timestamp("2026-11-26 12:00")


def test_news_features_use_only_previous_day():
    idx = pd.date_range("2020-01-01", periods=200, freq="D")
    rng = np.random.default_rng(0)
    news = pd.DataFrame({"tone": rng.normal(0, 1, 200), "attention": rng.uniform(0.5, 1.5, 200)}, index=idx)
    base = news_features(idx, news)
    # Một cú sốc tin tức vào ngày d chỉ được xuất hiện trong feature từ ngày d+1
    d = idx[150]
    shocked = news.copy()
    shocked.loc[d, "attention"] = 100.0
    shocked.loc[d, "tone"] = -10.0
    f = news_features(idx, shocked)
    pd.testing.assert_frame_equal(f.loc[:d], base.loc[:d])
    assert f.loc[idx[151], "news_attn_z90"] > base.loc[idx[151], "news_attn_z90"]


def test_fng_features_and_label():
    idx = pd.date_range("2021-01-01", periods=30, freq="D")
    fng = pd.Series(np.linspace(10, 90, 30), index=idx)
    f = news_features(idx, fng=fng)
    assert f["fng"].iloc[-1] == 90 and f["fng_extreme"].iloc[-1] == 40
    assert fng_label(10) == "Sợ hãi tột độ" and fng_label(50) == "Trung lập" and fng_label(90) == "Tham lam tột độ"


def test_report_news_line_and_top_headline():
    from pythia.news import HeadlineSentiment
    from pythia.report import news_line, top_headline

    items = parse_rss(RSS)  # 1 tốt (cũ hơn), 1 xấu (mới hơn)
    hs = HeadlineSentiment("bitcoin", sorted(items, key=lambda h: h.published, reverse=True), 0.0, 1, 1, 0)
    assert "1 tốt / 1 xấu / 2 tin" in news_line(hs)
    assert top_headline(hs).title == "Bitcoin rebounds as markets stabilize"  # hòa -> nghiêng tích cực
    hs.n_neg = 2
    assert top_headline(hs).title == "Bitcoin slumps below support"
