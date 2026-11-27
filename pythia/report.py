"""Tạo báo cáo hằng ngày (HTML cho Telegram) từ các mô hình xu hướng & biến động."""
from __future__ import annotations

from dataclasses import dataclass, field
from html import escape

import numpy as np
import pandas as pd

from .data import ASSETS, AssetConfig, fmt_price, get_asset, load_extras, load_prices
from .model import forecast
from .news import HeadlineSentiment, fetch_headlines, fng_label, load_fear_greed
from .volatility import MODELS as VOL_MODELS
from .volatility import forecast_vol, regime_label

# Bot chạy trên máy yếu (GitHub Actions) với nhiều tài sản: huấn luyện lại thưa hơn app
REPORT_RETRAIN_EVERY = 60
FUNDING_EXTREME_ANN = 0.30   # |funding năm hóa| > 30% coi là cực đoan
SHOCK_SIGMA = 2.0            # phiên vừa rồi biến động > 2σ dự báo -> cảnh báo


@dataclass
class AssetSummary:
    name: str
    currency: str
    date: pd.Timestamp
    price: float
    change: float                 # % thay đổi phiên gần nhất
    vol_ann: float                # biến động dự báo, năm hóa
    vol_current_ann: float        # biến động 22 phiên qua, năm hóa
    vol_daily: float
    vol_model: str
    percentile: float
    regime: str
    regime_icon: str
    move: float                   # ±1σ trong horizon
    exposure: float               # tỉ trọng gợi ý vol-targeting
    prob_up: float
    trend_auc: float
    funding_ann: float | None = None
    news: HeadlineSentiment | None = None
    fng: float | None = None
    alerts: list = field(default_factory=list)


def attach_news(s: AssetSummary, cfg: AssetConfig) -> None:
    """Cảm xúc tin tức chỉ để tham khảo: kiểm định cho thấy nó không cải thiện mô hình
    (research/news_ablation.py), nên không sinh cảnh báo. Lỗi mạng thì bỏ qua."""
    if cfg.headline_query:
        try:
            s.news = fetch_headlines(cfg.headline_query, cfg.headline_lang, force=True,
                                     asset=f"{s.name} ({cfg.ticker})")
        except Exception:  # noqa: BLE001
            pass
    if cfg.fear_greed:
        try:
            s.fng = float(load_fear_greed().iloc[-1])
        except Exception:  # noqa: BLE001
            pass


def news_line(n: HeadlineSentiment) -> str:
    icon = {"Tích cực": "🟢", "Tiêu cực": "🔴", "Trung lập": "⚪"}.get(n.label, "⚪")
    return (f"📰 Tin tức 3 ngày: {icon} <b>{n.label}</b> "
            f"({n.n_pos} tốt / {n.n_neg} xấu / {len(n.headlines)} tin, chấm bởi {n.method_label})")


def top_headline(n: HeadlineSentiment):
    """Tin mới nhất trong số tin có cảm xúc rõ, nghiêng theo chiều chiếm đa số."""
    sign = 1 if n.n_pos >= n.n_neg else -1
    picks = [h for h in n.headlines if h.score * sign > 0]
    return picks[0] if picks else None


def summarize_asset(name: str, df: pd.DataFrame, extras: dict, horizon: int, cfg: AssetConfig,
                    retrain_every: int = REPORT_RETRAIN_EVERY) -> AssetSummary:
    periods_per_year = cfg.periods_per_year
    ann = np.sqrt(periods_per_year)
    vol = forecast_vol(df, horizon, periods_per_year, extras, retrain_every=retrain_every)
    vol_daily = vol.latest[vol.best]
    regime, icon = regime_label(vol.percentile)
    # Mô hình xu hướng chỉ dùng giá: trong kiểm định, thêm DXY/funding không giúp ích
    trend = forecast(df, horizon, retrain_every=retrain_every)

    price, prev = float(df["close"].iloc[-1]), float(df["close"].iloc[-2])
    change = price / prev - 1
    target = cfg.target_vol

    s = AssetSummary(
        name=name, currency=cfg.currency, date=df.index[-1], price=price, change=change,
        vol_ann=vol_daily * ann, vol_current_ann=vol.current_ann, vol_daily=vol_daily,
        vol_model=VOL_MODELS[vol.best].split(" (")[0], percentile=vol.percentile,
        regime=regime, regime_icon=icon, move=vol_daily * np.sqrt(horizon),
        exposure=min(1.0, target / (vol_daily * ann)),
        prob_up=trend.latest_prob, trend_auc=trend.auc,
    )

    funding = extras.get("funding")
    if funding is not None and len(funding):
        s.funding_ann = float(funding.iloc[-1] * 365)

    # ---- Cảnh báo (không cần lưu trạng thái giữa các lần chạy)
    # Chỉ cảnh báo mức "Rất cao" để tránh báo động mỗi ngày; mức "Cao" vẫn hiện bằng biểu tượng 🟠
    if regime == "Rất cao":
        s.alerts.append(f"Biến động mức <b>{regime}</b> (cao hơn {vol.percentile:.0%} lịch sử): cân nhắc giảm vị thế.")
    # So sánh phiên vừa rồi với biến động kỳ vọng *trước* phiên đó (dự báo 1 phiên từ biến động 22 phiên trước)
    r = np.log(df["close"]).diff()
    sigma_before = float(np.sqrt((r.iloc[-23:-1] ** 2).mean()))
    if sigma_before > 0 and abs(r.iloc[-1]) > SHOCK_SIGMA * sigma_before:
        s.alerts.append(f"Phiên gần nhất {change:+.1%}: mạnh gấp {abs(r.iloc[-1]) / sigma_before:.1f} lần dao động thường ngày.")
    if s.vol_ann > s.vol_current_ann * 1.25:
        s.alerts.append(f"Biến động dự báo tăng mạnh: {s.vol_current_ann:.0%} → {s.vol_ann:.0%}/năm.")
    if s.funding_ann is not None and abs(s.funding_ann) > FUNDING_EXTREME_ANN:
        side = "phe long quá hưng phấn" if s.funding_ann > 0 else "phe short áp đảo"
        s.alerts.append(f"Funding cực đoan {s.funding_ann:+.0%}/năm ({side}): rủi ro đảo chiều mạnh.")
    return s


def format_asset(s: AssetSummary, horizon: int) -> str:
    lo, hi = s.price * (1 - s.move), s.price * (1 + s.move)
    arrow = "🟢" if s.change >= 0 else "🔴"
    lines = [
        f"<b>{escape(s.name)}</b>  {fmt_price(s.price, s.currency)}  {arrow} {s.change:+.2%}",
        f"{s.regime_icon} Biến động {horizon} phiên tới: <b>{s.vol_ann:.0%}/năm</b> ({s.regime}, {s.vol_model})",
        f"📏 Vùng ±1σ: {fmt_price(lo, s.currency)} – {fmt_price(hi, s.currency)} (±{s.move:.1%})",
        f"🎯 Tỉ trọng gợi ý (vol-targeting): <b>{s.exposure:.0%}</b>",
    ]
    lines.append(f"🧭 P(tăng {horizon} phiên): {s.prob_up:.0%}{'*' if s.trend_auc < 0.52 else ''}")
    if s.funding_ann is not None:
        lines.append(f"💸 Funding: {s.funding_ann:+.1%}/năm")
    if s.fng is not None:
        lines.append(f"😨 Fear &amp; Greed: <b>{s.fng:.0f}</b> ({fng_label(s.fng)})")
    if s.news is not None and s.news.headlines:
        lines.append(news_line(s.news))
        if s.news.summary:
            lines.append(f"   💬 <i>{escape(s.news.summary)}</i>")
        h = top_headline(s.news)
        if h is not None:
            src = f" ({escape(h.source)})" if h.source else ""
            lines.append(f'   └ <a href="{escape(h.link, quote=True)}">{escape(h.title[:110])}</a>{src}')
    for a in s.alerts:
        lines.append(f"⚠️ {a}")
    return "\n".join(lines)


def format_report(summaries: list[AssetSummary], horizon: int, errors: list[str] | None = None) -> str:
    n_alerts = sum(len(s.alerts) for s in summaries)
    date = max(s.date for s in summaries) if summaries else pd.Timestamp.today()
    header = f"🔮 <b>Pythia</b> · báo cáo ngày {date:%d/%m/%Y}"
    header += f"\n🚨 <b>{n_alerts} cảnh báo</b>" if n_alerts else "\n✅ Không có cảnh báo"
    blocks = [header] + [format_asset(s, horizon) for s in summaries]
    for e in errors or []:
        blocks.append(f"❌ {escape(e)}")
    footer = []
    if any(s.trend_auc < 0.52 for s in summaries):
        footer.append("* Mô hình dự báo hướng chưa hơn đoán mò trong kiểm định: chỉ tham khảo. "
                      "Dự báo biến động đáng tin hơn nhiều.")
    if any(s.news is not None or s.fng is not None for s in summaries):
        footer.append("Tin tức &amp; Fear/Greed chỉ là bối cảnh: kiểm định chưa thấy chúng giúp dự báo tốt hơn.")
    llm_errors = {s.news.llm_error for s in summaries if s.news is not None and s.news.llm_error}
    if llm_errors:
        footer.append("Tin tức chấm bằng từ điển vì không dùng được Claude: " + escape("; ".join(sorted(llm_errors))) + ".")
    footer.append("Công cụ nghiên cứu, không phải khuyến nghị đầu tư.")
    blocks.append("<i>" + "\n".join(footer) + "</i>")
    return "\n\n".join(blocks)


def build_daily_report(horizon: int = 5, asset_keys: list[str] | None = None) -> tuple[str, int]:
    """Tải dữ liệu mới nhất, chạy mô hình, trả về (tin nhắn HTML, số cảnh báo).

    asset_keys: tên trong ASSETS hoặc mã Yahoo (VD "BTC-USD", "FPT.VN"); mặc định tất cả ASSETS.
    """
    summaries, errors = [], []
    for key in asset_keys or list(ASSETS):
        cfg = get_asset(key)
        name = next((n for n, c in ASSETS.items() if c == cfg), cfg.ticker)
        try:
            df = load_prices(cfg.ticker, force=True)
            extras = load_extras(cfg, force=True)
            summary = summarize_asset(name, df, extras, horizon, cfg)
            attach_news(summary, cfg)
            summaries.append(summary)
        except Exception as e:  # noqa: BLE001  một tài sản lỗi không làm hỏng cả báo cáo
            errors.append(f"{name}: {e}")
    return format_report(summaries, horizon, errors), sum(len(s.alerts) for s in summaries)
