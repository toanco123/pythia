"""Cảm xúc thị trường từ tin tức.

Ba nguồn miễn phí, không cần API key:

1. GDELT (api.gdeltproject.org): sắc thái (tone) trung bình và mức độ được nhắc tới (attention)
   của tin tức toàn cầu theo ngày, có lịch sử từ 2017 -> dùng làm feature và kiểm định được.
2. Crypto Fear & Greed Index (alternative.me): chỉ số tâm lý crypto 0-100 theo ngày, từ 2018.
3. Google News RSS: tiêu đề tin mới nhất (có tiếng Việt), chấm điểm bằng từ điển cảm xúc.
   Không có lịch sử nên chỉ để hiển thị "hôm nay báo chí nói gì", không đưa vào mô hình.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd

from .data import CACHE_DIR

UA = {"User-Agent": "Mozilla/5.0 (pythia research tool)"}
NEWS_CACHE_TTL = 12 * 3600       # lịch sử tin tức đổi chậm, không cần tải lại thường xuyên
HEADLINE_CACHE_TTL = 30 * 60


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fresh(path, ttl: int) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < ttl


def _cached_series(name: str, ttl: int, fetch, force: bool = False) -> pd.DataFrame:
    """Đọc cache nếu còn mới; tải lỗi thì dùng cache cũ (nếu có)."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}.csv"
    if not force and _fresh(path, ttl):
        return pd.read_csv(path, index_col="date", parse_dates=True)
    try:
        df = fetch()
    except Exception:
        if path.exists():
            return pd.read_csv(path, index_col="date", parse_dates=True)
        raise
    df.index.name = "date"
    df.to_csv(path)
    return df


# ------------------------------------------------------------------ GDELT
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc?"
GDELT_START = "20170101000000"
GDELT_MIN_INTERVAL = 6.0   # GDELT yêu cầu tối đa 1 request / 5 giây
_last_gdelt_call = [0.0]


def _gdelt_timeline(query: str, mode: str) -> pd.Series:
    params = dict(query=query, mode=mode, format="json", startdatetime=GDELT_START,
                  enddatetime=pd.Timestamp.utcnow().strftime("%Y%m%d%H%M%S"))
    url = GDELT_URL + urllib.parse.urlencode(params)
    last_err = None
    for backoff in (0, 15, 30, 60):
        wait = max(backoff, GDELT_MIN_INTERVAL - (time.time() - _last_gdelt_call[0]))
        if wait > 0:
            time.sleep(wait)
        _last_gdelt_call[0] = time.time()
        try:
            data = json.loads(_get(url, timeout=90))
            points = data["timeline"][0]["data"]
            s = pd.Series({pd.Timestamp(p["date"][:8]): float(p["value"]) for p in points})
            return s.sort_index()
        except Exception as e:  # noqa: BLE001  429 / lỗi mạng -> thử lại
            last_err = e
    raise RuntimeError(f"GDELT lỗi với '{query}': {last_err}")


def _news_slug(query: str) -> str:
    return "news_" + re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")


def news_cached(query: str) -> bool:
    """Đã có lịch sử GDELT trong cache (kể cả cũ) chưa: app chỉ tự tải khi có sẵn, vì GDELT rất chậm."""
    return (CACHE_DIR / f"{_news_slug(query)}.csv").exists()


def load_news_history(query: str, force: bool = False, ttl: int = NEWS_CACHE_TTL) -> pd.DataFrame:
    """DataFrame theo ngày UTC: tone (sắc thái trung bình, âm = tiêu cực) và
    attention (tỉ lệ % tin tức toàn cầu nhắc tới chủ đề)."""

    def fetch():
        tone = _gdelt_timeline(query, "timelinetone")
        attn = _gdelt_timeline(query, "timelinevol")
        return pd.DataFrame({"tone": tone, "attention": attn})

    return _cached_series(_news_slug(query), ttl, fetch, force)


# ------------------------------------------------------------------ Fear & Greed
FNG_URL = "https://api.alternative.me/fng/?limit=0&format=json"


def load_fear_greed(force: bool = False) -> pd.Series:
    """Crypto Fear & Greed (0 = sợ hãi tột độ, 100 = tham lam tột độ).

    Giá trị gắn ngày d được công bố lúc 00:00 UTC ngày d (tính từ dữ liệu ngày d-1),
    nên đã biết trước khi nến ngày d đóng cửa."""
    def fetch():
        rows = json.loads(_get(FNG_URL, timeout=30))["data"]
        s = pd.Series({pd.to_datetime(int(r["timestamp"]), unit="s").normalize(): float(r["value"])
                       for r in rows})
        return s.sort_index().to_frame("fng")

    return _cached_series("fear_greed", NEWS_CACHE_TTL, fetch, force)["fng"]


def fng_label(v: float) -> str:
    if v < 25:
        return "Sợ hãi tột độ"
    if v < 45:
        return "Sợ hãi"
    if v <= 55:
        return "Trung lập"
    if v <= 75:
        return "Tham lam"
    return "Tham lam tột độ"


# ------------------------------------------------------------------ Tiêu đề tin & chấm điểm
def _norm(text: str) -> str:
    """Chữ thường, chuẩn hóa Unicode (NFC). Giữ nguyên dấu tiếng Việt: bỏ dấu thì
    "sắp" thành "sập", "do" thành "đỏ", "tầng" thành "tăng"... sai nghĩa hoàn toàn."""
    return unicodedata.normalize("NFC", text.lower())


# Từ điển nhỏ cho tiêu đề tài chính. Cụm nhiều từ được ưu tiên khớp trước.
POSITIVE = [
    # English
    "surge", "surges", "surged", "surging", "soar", "soars", "soared", "soaring", "rally",
    "rallies", "rallied", "rallying", "jump", "jumps", "jumped", "gain", "gains", "gained",
    "rise", "rises", "rose", "rising", "climb", "climbs", "climbed", "record high", "all-time high",
    "bull", "bullish", "beat", "beats", "upgrade", "upgraded", "inflow", "inflows", "rebound",
    "rebounds", "rebounded", "bounce", "bounces", "breakout", "outperform", "outperforms",
    "approval", "approved", "boost", "boosts", "optimism", "optimistic", "strong", "stronger",
    "recover", "recovers", "recovery", "higher", "adoption", "upbeat", "buying",
    # Tiếng Việt
    "tăng", "tăng mạnh", "tăng trần", "bùng nổ", "bứt phá", "lập đỉnh", "đỉnh mới", "kỷ lục",
    "khởi sắc", "hồi phục", "phục hồi", "sắc xanh", "lãi lớn", "lãi kỷ lục", "lợi nhuận tăng",
    "tích cực", "mua ròng", "vượt kế hoạch", "tăng trưởng", "lạc quan", "kéo lên", "đi lên",
    "nâng hạng", "giảm lỗ", "báo lãi", "hút tiền", "dòng tiền vào", "khả quan", "thăng hoa",
]
NEGATIVE = [
    # English
    "plunge", "plunges", "plunged", "crash", "crashes", "crashed", "tumble", "tumbles", "tumbled",
    "slump", "slumps", "slumped", "drop", "drops", "dropped", "fall", "falls", "fell", "falling",
    "sink", "sinks", "sank", "slide", "slides", "slid", "slip", "slips", "dip", "dips", "tank",
    "tanks", "bear", "bearish", "selloff", "sell-off", "outflow", "outflows", "miss", "misses",
    "downgrade", "downgraded", "fear", "fears", "lawsuit", "hack", "hacked", "ban", "fraud",
    "liquidation", "liquidations", "recession", "weak", "weaker", "weakens", "weakness", "lower",
    "loss", "losses", "concern", "concerns", "warning", "warns", "plummet", "plummets", "decline",
    "declines", "declined", "struggle", "struggles", "selling", "turmoil", "panic",
    # Tiếng Việt
    "giảm", "giảm mạnh", "giảm sâu", "giảm sàn", "lao dốc", "sập", "bốc hơi", "bán tháo",
    "đỏ lửa", "sắc đỏ", "thua lỗ", "lỗ", "tiêu cực", "bán ròng", "áp lực bán", "điều chỉnh",
    "lo ngại", "rủi ro", "khối ngoại bán", "tháo chạy", "suy giảm", "đi xuống", "mất mốc",
    "cảnh báo", "bị phạt", "điều tra", "khởi tố", "chìm", "lao đao", "mất điểm", "rơi",
]


def _compile(words: list[str]) -> re.Pattern:
    words = sorted({_norm(w) for w in words}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in words) + r")(?!\w)")


_POS_RE, _NEG_RE = _compile(POSITIVE), _compile(NEGATIVE)


def score_headline(title: str) -> float:
    """Điểm trong [-1, 1]: (số từ tích cực - tiêu cực) / tổng, 0 nếu không có từ nào.

    Cụm dài khớp trước nên "giảm mạnh" không bị đếm thêm "giảm"; từ đã khớp tích cực
    không bị khớp lại thành tiêu cực (VD "tăng" trong "lãi tăng")."""
    text = _norm(title)
    pos = _POS_RE.findall(text)
    text = _POS_RE.sub(" ", text)
    neg = _NEG_RE.findall(text)
    n = len(pos) + len(neg)
    return 0.0 if n == 0 else (len(pos) - len(neg)) / n


@dataclass
class Headline:
    title: str
    source: str
    link: str
    published: pd.Timestamp
    score: float
    relevant: bool = True


@dataclass
class HeadlineSentiment:
    query: str
    headlines: list = field(default_factory=list)
    score: float = float("nan")   # trung bình điểm các tin có cảm xúc rõ (khác 0)
    n_pos: int = 0
    n_neg: int = 0
    n_neutral: int = 0            # gồm cả tin không liên quan (khi chấm bằng Claude)
    method: str = "lexicon"       # "lexicon" (từ điển) hoặc "llm" (Claude)
    summary: str = ""             # tóm tắt 1-2 câu (chỉ khi chấm bằng Claude)
    llm_error: str = ""           # lý do không dùng được Claude, nếu có

    def aggregate(self) -> None:
        scored = [h.score for h in self.headlines if h.relevant and h.score != 0]
        self.n_pos = sum(x > 0 for x in scored)
        self.n_neg = sum(x < 0 for x in scored)
        self.n_neutral = len(self.headlines) - len(scored)
        self.score = float(np.mean(scored)) if scored else float("nan")

    @property
    def method_label(self) -> str:
        return "Claude" if self.method == "llm" else "từ điển"

    @property
    def label(self) -> str:
        if not self.headlines or np.isnan(self.score):
            return "Không rõ"
        if self.score > 0.15:
            return "Tích cực"
        if self.score < -0.15:
            return "Tiêu cực"
        return "Trung lập"


GNEWS_URL = "https://news.google.com/rss/search?"


def parse_rss(xml_bytes: bytes) -> list[Headline]:
    items = []
    for it in ET.fromstring(xml_bytes).iter("item"):
        title = (it.findtext("title") or "").strip()
        source = (it.findtext("source") or "").strip()
        # Google News nối " - Tên báo" vào cuối tiêu đề
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3]
        try:
            published = pd.Timestamp(parsedate_to_datetime(it.findtext("pubDate"))).tz_convert(None)
        except Exception:  # noqa: BLE001
            published = pd.NaT
        items.append(Headline(title, source, it.findtext("link") or "", published, score_headline(title)))
    return items


def fetch_headlines(query: str, lang: str = "en", days: int = 3, limit: int = 40,
                    force: bool = False, llm: bool = True, asset: str = "") -> HeadlineSentiment:
    """Tiêu đề tin mới nhất về `query` từ Google News, kèm điểm cảm xúc.

    llm=True: chấm bằng Claude nếu có API key (xem pythia/llm_sentiment.py),
    lỗi thì giữ điểm từ điển và ghi lý do vào `llm_error`."""
    CACHE_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^\w]+", "_", _norm(query)).strip("_")
    path = CACHE_DIR / f"headlines_{lang}_{slug}.xml"
    if force or not _fresh(path, HEADLINE_CACHE_TTL):
        loc = {"vi": ("vi", "VN", "VN:vi"), "en": ("en-US", "US", "US:en")}[lang]
        params = dict(q=f"{query} when:{days}d", hl=loc[0], gl=loc[1], ceid=loc[2])
        try:
            path.write_bytes(_get(GNEWS_URL + urllib.parse.urlencode(params), timeout=20))
        except Exception:
            if not path.exists():
                raise
    items = sorted(parse_rss(path.read_bytes()), key=lambda h: h.published, reverse=True)[:limit]
    out = HeadlineSentiment(query, items)
    if llm and items:
        apply_llm_scores(out, asset or query)
    out.aggregate()
    return out


def apply_llm_scores(hs: HeadlineSentiment, asset: str, client=None) -> bool:
    """Thay điểm từ điển bằng điểm của Claude. Trả về True nếu thành công."""
    from .llm_sentiment import describe_error, llm_enabled, score_with_claude

    if not llm_enabled():
        return False
    try:
        res = score_with_claude(asset, hs.headlines, client=client)
    except Exception as e:  # noqa: BLE001  thiếu key, mất mạng, hết hạn mức... -> dùng từ điển
        hs.llm_error = describe_error(e)
        return False
    for i, h in enumerate(hs.headlines):
        if i in res.scores:
            h.score = res.scores[i]
            h.relevant = res.relevant[i]
    hs.method, hs.summary = "llm", res.summary
    return True


# ------------------------------------------------------------------ Feature
def news_features(index: pd.DatetimeIndex, news: pd.DataFrame | None = None,
                  fng: pd.Series | None = None) -> pd.DataFrame:
    """Feature cảm xúc tin tức trên lịch của tài sản, không nhìn trước tương lai.

    GDELT của ngày d gồm cả tin đăng sau giờ đóng cửa (VD sàn Việt Nam đóng 15h), nên
    lùi 1 ngày cho chắc: tại ngày t chỉ dùng tin tức tới hết ngày t-1."""
    from .features import _align

    out = pd.DataFrame(index=index)
    if news is not None and len(news):
        n = news.sort_index().shift(1, freq="D")
        tone = n["tone"]
        attn = np.log(n["attention"].clip(lower=1e-4))
        out["news_tone_7d"] = _align(tone.rolling(7, min_periods=3).mean(), index)
        out["news_tone_z90"] = _align((tone.rolling(7, min_periods=3).mean() - tone.rolling(90, min_periods=30).mean())
                                      / tone.rolling(90, min_periods=30).std(), index)
        out["news_attn_z90"] = _align((attn.rolling(3, min_periods=1).mean() - attn.rolling(90, min_periods=30).mean())
                                      / attn.rolling(90, min_periods=30).std(), index)
        out.loc[out.index < n.index.min() + pd.Timedelta(days=30), list(out.columns)] = np.nan
    if fng is not None and len(fng):
        f = fng.sort_index()
        out["fng"] = _align(f, index)
        out["fng_chg_7d"] = _align(f.diff(7), index)
        out["fng_extreme"] = (out["fng"] - 50).abs()
        out.loc[out.index < f.index.min(), ["fng", "fng_chg_7d", "fng_extreme"]] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)
