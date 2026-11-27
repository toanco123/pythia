"""Pythia: demo dự báo xu hướng & biến động crypto, vàng, cổ phiếu VN.  Chạy:  streamlit run app.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from pythia.backtest import run_backtest, run_position_backtest
from pythia.env import load_dotenv
from pythia.data import ASSETS, EXTRA_LABELS, fmt_price, get_asset, load_extras, load_prices
from pythia.features import rsi
from pythia.model import forecast, score
from pythia.news import fetch_headlines, fng_label, load_fear_greed, load_news_history, news_cached
from pythia.volatility import MODELS as VOL_MODELS
from pythia.volatility import forecast_vol, regime_label, vol_target_position

st.set_page_config(page_title="Pythia", page_icon="🔮", layout="wide")
load_dotenv()  # ANTHROPIC_API_KEY (tùy chọn) để chấm cảm xúc tin bằng Claude


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_prices(ticker: str) -> pd.DataFrame:
    return load_prices(ticker)


# Các hàm cache nhận "asset_key": tên trong ASSETS hoặc một mã Yahoo bất kỳ
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_extras(asset_key: str) -> dict:
    return load_extras(get_asset(asset_key))


@st.cache_data(show_spinner=False)
def get_forecast(asset_key: str, horizon: int, last_date: str, use_extras: bool):
    # last_date nằm trong cache key: khi có dữ liệu mới thì tính lại
    cfg = get_asset(asset_key)
    extras = get_extras(asset_key) if use_extras else None
    return forecast(get_prices(cfg.ticker), horizon, extras)


@st.cache_data(show_spinner=False)
def get_vol(asset_key: str, horizon: int, last_date: str):
    cfg = get_asset(asset_key)
    return forecast_vol(get_prices(cfg.ticker), horizon, cfg.periods_per_year, get_extras(asset_key))


@st.cache_data(ttl=30 * 60, show_spinner=False)
def get_headlines(query: str, lang: str, asset: str):
    return fetch_headlines(query, lang, asset=asset)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_fng() -> pd.Series:
    return load_fear_greed()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_news_history(query: str) -> pd.DataFrame:
    # Chỉ để xem biểu đồ: cache cũ tới 3 ngày vẫn dùng được, tránh chờ GDELT mỗi lần mở app
    return load_news_history(query, ttl=3 * 24 * 3600)


MIN_HISTORY = 800  # walk-forward cần ~500 phiên train + vài trăm phiên kiểm định
CUSTOM = "➕ Mã khác (Yahoo Finance)…"


# ---------------- Sidebar ----------------
st.sidebar.title("🔮 Pythia")
choice = st.sidebar.selectbox("Tài sản", list(ASSETS) + [CUSTOM])
if choice == CUSTOM:
    custom = st.sidebar.text_input("Mã trên Yahoo Finance", placeholder="VD: SOL-USD, VIC.VN, AAPL, SI=F",
                                   help="Tra mã tại finance.yahoo.com. Cổ phiếu HOSE thêm đuôi .VN").strip().upper()
    if not custom:
        st.info("👈 Nhập một mã ở thanh bên để bắt đầu, ví dụ `SOL-USD`, `VIC.VN`, `AAPL`.")
        st.stop()
    asset_name = custom
else:
    asset_name = choice
cfg = get_asset(asset_name)
ticker, periods_per_year, currency = cfg.ticker, cfg.periods_per_year, cfg.currency
horizon = st.sidebar.select_slider("Dự báo cho bao nhiêu phiên tới", options=[1, 3, 5, 10, 20], value=5)
chart_range = st.sidebar.select_slider("Hiển thị biểu đồ", options=["3T", "6T", "1N", "2N", "5N", "Tất cả"], value="1N")

extra_names = ", ".join(EXTRA_LABELS[k].split(" (")[0] for k in cfg.extras)
use_extras = st.sidebar.toggle(f"Dùng dữ liệu bổ sung ({extra_names})", value=True,
                               help="Thêm các feature từ nguồn ngoài giá vào mô hình chính.")

st.sidebar.markdown("---")
st.sidebar.subheader("Backtest")
threshold = st.sidebar.slider("Xu hướng: mua khi P(tăng) >", 0.40, 0.70, 0.55, 0.01)
target_vol = st.sidebar.slider("Biến động: mục tiêu vol-targeting (%/năm)", 5, 100, int(round(cfg.target_vol * 100)), 1,
                               key=f"tv_{asset_name}",
                               help="Tỉ trọng nắm giữ = mục tiêu / biến động dự báo, tối đa 100% (không đòn bẩy).") / 100
fee_bps = st.sidebar.number_input("Phí mỗi lần giao dịch (bps, 10 = 0.1%)", 0.0, 100.0, 10.0, 1.0)

if st.sidebar.button("🔄 Tải lại dữ liệu"):
    load_prices(ticker, force=True)
    load_extras(cfg, force=True)
    st.cache_data.clear()

# ---------------- Data ----------------
try:
    with st.spinner(f"Đang tải dữ liệu {ticker}..."):
        df = get_prices(ticker)
        extras = get_extras(asset_name)
except Exception as e:  # noqa: BLE001
    st.error(f"Không tải được dữ liệu: {e}")
    st.stop()

if len(df) < MIN_HISTORY:
    st.error(f"{ticker} chỉ có {len(df)} phiên dữ liệu, cần ít nhất {MIN_HISTORY} để huấn luyện và kiểm định mô hình.")
    st.stop()

for src, err in extras.get("_errors", {}).items():
    st.warning(f"Không tải được {EXTRA_LABELS[src]}: {err}. Mô hình chạy tiếp mà không có nguồn này.")

last_date = str(df.index[-1].date())
with st.spinner("Đang huấn luyện các mô hình walk-forward (lần đầu ~1–2 phút)..."):
    res_price = get_forecast(asset_name, horizon, last_date, False)
    res_extra = get_forecast(asset_name, horizon, last_date, True)
    vol = get_vol(asset_name, horizon, last_date)
res = res_extra if use_extras else res_price

ann = np.sqrt(periods_per_year)
vol_daily = vol.latest[vol.best]                       # biến động ngày dự báo bởi mô hình tốt nhất
expected_move = vol_daily * np.sqrt(horizon)          # ±1σ cho cả horizon
regime, regime_icon = regime_label(vol.percentile)

bt = run_backtest(df["close"], res.oos["prob_up"], threshold, fee_bps, periods_per_year)

# ---------------- Header ----------------
last, prev = df["close"].iloc[-1], df["close"].iloc[-2]
st.title(f"{asset_name}  ·  {ticker}")
sources = "Yahoo Finance" + (" · Binance (funding)" if "funding" in extras else "")
st.caption(f"Dữ liệu đến ngày {df.index[-1]:%d/%m/%Y} · {len(df):,} phiên · nguồn {sources} · "
           f"mô hình: {'giá + ' + extra_names if use_extras else 'chỉ dữ liệu giá'} ({len(res.feature_names)} features)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Giá đóng cửa", fmt_price(last, currency), f"{last / prev - 1:+.2%}")
direction = "nghiêng TĂNG" if res.latest_prob >= 0.5 else "nghiêng GIẢM"
c2.metric(f"Xác suất tăng sau {horizon} phiên", f"{res.latest_prob:.0%}",
          f"{res.latest_prob - 0.5:+.0%} · {direction}")
edge = res.accuracy - max(res.base_rate, 1 - res.base_rate)
c3.metric(f"Biến động dự báo ({horizon} phiên tới)", f"{vol_daily * ann:.0%}/năm",
          f"{vol_daily * ann - vol.current_ann:+.0%} so với 22 phiên qua", delta_color="inverse")
c3.caption(f"{regime_icon} Mức **{regime}** · cao hơn {vol.percentile:.0%} lịch sử")
c4.metric(f"Biên độ dự kiến (±1σ, {horizon} phiên)", f"±{expected_move:.1%}")
price_range = f"{fmt_price(last * (1 - expected_move), currency)} – {fmt_price(last * (1 + expected_move), currency)}"
c4.caption("Vùng giá: " + price_range.replace("$", "\\$"))

tab_trend, tab_vol, tab_news = st.tabs(["📈 Xu hướng (lên/xuống)", "🌊 Biến động", "📰 Tin tức & tâm lý"])

with tab_trend:
    conf = abs(res.latest_prob - 0.5)
    if conf < 0.05:
        st.info("⚖️ Tín hiệu **trung tính**: mô hình không nghiêng rõ về phía nào.")
    elif res.latest_prob > 0.5:
        st.success(f"📈 Mô hình nghiêng về **tăng** trong {horizon} phiên tới (độ tin cậy {'cao' if conf > 0.12 else 'vừa'}).")
    else:
        st.warning(f"📉 Mô hình nghiêng về **giảm** trong {horizon} phiên tới (độ tin cậy {'cao' if conf > 0.12 else 'vừa'}).")
    if edge <= 0 or res.auc < 0.52:
        st.caption(
            f"⚠️ Lưu ý: trong kiểm định ngoài mẫu, mô hình **chưa hơn đoán mò** "
            f"(AUC {res.auc:.3f}, accuracy {res.accuracy:.1%} vs baseline {max(res.base_rate, 1 - res.base_rate):.1%}). "
            "Đừng coi con số xác suất ở trên là đáng tin."
        )

    # ---------------- Price chart ----------------
    offsets = {"3T": 90, "6T": 182, "1N": 365, "2N": 730, "5N": 1825}
    view = df if chart_range == "Tất cả" else df[df.index >= df.index[-1] - pd.Timedelta(days=offsets[chart_range])]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.6, 0.2, 0.2],
                        subplot_titles=("", "Xác suất tăng (ngoài mẫu)", "RSI 14"))
    fig.add_trace(go.Candlestick(x=view.index, open=view["open"], high=view["high"], low=view["low"],
                                 close=view["close"], name="Giá", showlegend=False), row=1, col=1)
    for n, color in ((20, "#f59e0b"), (50, "#3b82f6"), (200, "#a855f7")):
        fig.add_trace(go.Scatter(x=view.index, y=df["close"].rolling(n).mean().loc[view.index],
                                 name=f"MA{n}", line=dict(width=1, color=color)), row=1, col=1)

    # Vùng dự báo: hình nón ±1σ mở rộng theo căn bậc hai thời gian
    future = pd.date_range(df.index[-1], periods=horizon + 1, freq="D" if periods_per_year == 365 else "B")
    daily_sigma = vol_daily
    spread = daily_sigma * np.sqrt(np.arange(horizon + 1))
    fig.add_trace(go.Scatter(x=future, y=last * (1 + spread), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=future, y=last * (1 - spread), mode="lines", fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(16,185,129,0.2)" if res.latest_prob >= 0.5 else "rgba(239,68,68,0.2)",
                             name="Vùng ±1σ"), row=1, col=1)

    p = res.oos["prob_up"].loc[res.oos.index >= view.index[0]]
    fig.add_trace(go.Scatter(x=p.index, y=p, name="P(tăng)", line=dict(color="#10b981", width=1)), row=2, col=1)
    fig.add_hline(y=threshold, line_dash="dot", line_color="gray", row=2, col=1)

    r = rsi(df["close"]).loc[view.index]
    fig.add_trace(go.Scatter(x=r.index, y=r, name="RSI", line=dict(color="#6366f1", width=1)), row=3, col=1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line_dash="dot", line_color="gray", row=3, col=1)

    fig.update_layout(height=750, xaxis_rangeslider_visible=False, margin=dict(t=30, b=10, l=10, r=10),
                      legend=dict(orientation="h", y=1.04, x=0))
    st.plotly_chart(fig)

    # ---------------- Backtest ----------------
    st.subheader("📊 Backtest walk-forward")
    st.caption(
        f"Mô hình được huấn luyện lại mỗi 30 phiên, **chỉ dùng dữ liệu quá khứ**. "
        f"Chiến lược: nắm giữ khi P(tăng) > {threshold:.2f}, ngược lại cầm tiền mặt. Đã trừ phí {fee_bps:.0f} bps mỗi lần vào/ra."
    )

    left, right = st.columns([2, 1])
    with left:
        eq = go.Figure()
        eq.add_trace(go.Scatter(x=bt.equity.index, y=bt.equity["strategy"], name="Chiến lược", line=dict(color="#10b981")))
        eq.add_trace(go.Scatter(x=bt.equity.index, y=bt.equity["buy_hold"], name="Mua & giữ", line=dict(color="#94a3b8")))
        eq.update_layout(height=380, yaxis_type="log", yaxis_title="Giá trị (1 = vốn ban đầu, thang log)",
                         margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(eq)
    with right:
        fmt = {"Tổng lợi nhuận": "{:+.0%}", "CAGR": "{:+.1%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}",
               "% thời gian nắm giữ": "{:.0%}", "Số lần vào/ra lệnh": "{:,.0f}"}
        table = pd.DataFrame(bt.metrics)
        st.dataframe(
            pd.DataFrame({col: [fmt[k].format(v) for k, v in table[col].items()] for col in table}, index=table.index),
            width="stretch",
        )
        st.markdown(
            f"**Chất lượng dự báo**  \n"
            f"- AUC: **{res.auc:.3f}** (0.5 = đoán mò)  \n"
            f"- Accuracy: **{res.accuracy:.1%}**  \n"
            f"- Baseline (luôn đoán tăng): **{res.base_rate:.1%}**  \n"
            f"- Kiểm định trên **{res.oos['target'].notna().sum():,}** phiên"
        )

    # ---------------- Ablation: dữ liệu bổ sung có giúp không? ----------------
    st.subheader(f"🧪 Thêm {extra_names} có giúp mô hình tốt hơn không?")
    common = res_price.oos.index.intersection(res_extra.oos.index)
    rows = {}
    for label, r in (("Chỉ dữ liệu giá", res_price), (f"Giá + {extra_names}", res_extra)):
        o = r.oos.loc[common]
        auc, acc, base = score(o)
        m = run_backtest(df["close"], o["prob_up"], threshold, fee_bps, periods_per_year).metrics["Chiến lược"]
        rows[label] = {"Số features": len(r.feature_names), "AUC": f"{auc:.3f}", "Accuracy": f"{acc:.1%}",
                       "Sharpe": f"{m['Sharpe']:.2f}", "CAGR": f"{m['CAGR']:+.1%}",
                       f"P(tăng) hiện tại": f"{r.latest_prob:.0%}"}
    st.dataframe(pd.DataFrame(rows).T, width="stretch")
    a0, a1 = score(res_price.oos.loc[common])[0], score(res_extra.oos.loc[common])[0]
    if a1 - a0 > 0.01:
        st.success(f"Dữ liệu bổ sung cải thiện AUC thêm {a1 - a0:+.3f} trên cùng giai đoạn kiểm định.")
    elif a1 - a0 < -0.01:
        st.warning(f"Dữ liệu bổ sung làm AUC **giảm** {a1 - a0:+.3f}: tín hiệu quá yếu, thêm feature chỉ làm mô hình dễ overfit hơn.")
    else:
        st.info("Khác biệt không đáng kể (|ΔAUC| ≤ 0.01): dữ liệu bổ sung chưa mang lại lợi thế rõ ràng.")
    st.caption(f"So sánh trên cùng {len(common):,} phiên kiểm định ngoài mẫu, cùng ngưỡng và phí giao dịch.")

    tabs = st.tabs([EXTRA_LABELS[k] for k in cfg.extras if k in extras])
    for tab, key in zip(tabs, [k for k in cfg.extras if k in extras]):
        with tab:
            s = extras[key]
            s = s[s.index >= view.index[0]]
            f2 = make_subplots(specs=[[{"secondary_y": True}]])
            f2.add_trace(go.Scatter(x=view.index, y=view["close"], name=asset_name, line=dict(color="#94a3b8", width=1)),
                         secondary_y=False)
            if key == "dxy":
                f2.add_trace(go.Scatter(x=s.index, y=s, name="DXY", line=dict(color="#2563eb")), secondary_y=True)
                corr = df["close"].pct_change().corr(s.reindex(df.index).ffill().pct_change().loc[s.index[0]:])
                st.caption(f"Tương quan lợi suất ngày giữa {asset_name} và DXY trong khung đang xem: **{corr:+.2f}**. "
                           "DXY tăng (đô la mạnh) thường gây áp lực giảm lên vàng và BTC.")
            else:
                fund_ann = s * 365 * 100
                f2.add_trace(go.Bar(x=fund_ann.index, y=fund_ann, name="Funding (%/năm)",
                                    marker_color=np.where(fund_ann >= 0, "#10b981", "#ef4444")), secondary_y=True)
                st.caption(f"Funding hiện tại ≈ **{fund_ann.iloc[-1]:+.1f}%/năm**. Funding dương cao = phe long trả phí "
                           "cho phe short, thị trường đòn bẩy quá hưng phấn, thường đi trước các nhịp điều chỉnh.")
            f2.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.1))
            f2.update_yaxes(title_text="Giá", secondary_y=False)
            st.plotly_chart(f2)

with tab_vol:
    best_label = VOL_MODELS[vol.best]
    exposure_now = min(1.0, target_vol / (vol_daily * ann))
    msg = (f"{regime_icon} Biến động dự báo cho {horizon} phiên tới: **{vol_daily * ann:.0%}/năm** "
           f"(mô hình tốt nhất: {best_label}). Mức **{regime}**: cao hơn {vol.percentile:.0%} các giai đoạn trong lịch sử.")
    {"Rất cao": st.error, "Cao": st.warning, "Bình thường": st.success, "Thấp": st.info}[regime](msg)

    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Biến động 22 phiên qua", f"{vol.current_ann:.0%}/năm")
    v2.metric("Dự báo (mô hình tốt nhất)", f"{vol_daily * ann:.0%}/năm",
              f"{vol_daily * ann - vol.current_ann:+.0%}", delta_color="inverse")
    v3.metric(f"Dao động ngày điển hình", f"±{vol_daily:.1%}")
    v4.metric("Tỉ trọng gợi ý (vol-targeting)", f"{exposure_now:.0%}",
              help=f"= mục tiêu {target_vol:.0%} / dự báo {vol_daily * ann:.0%}, tối đa 100%")

    # ---- Dự báo vs thực tế
    oos_view = vol.oos[vol.oos.index >= view.index[0]]
    fv = go.Figure()
    fv.add_trace(go.Scatter(x=oos_view.index, y=oos_view["actual"] * ann, name=f"Thực tế ({horizon} phiên sau đó)",
                            line=dict(color="#94a3b8", width=1)))
    fv.add_trace(go.Scatter(x=oos_view.index, y=oos_view["naive"] * ann, name=VOL_MODELS["naive"],
                            line=dict(color="#f59e0b", width=1, dash="dot")))
    fv.add_trace(go.Scatter(x=oos_view.index, y=oos_view[vol.best] * ann, name=f"{best_label} (dự báo)",
                            line=dict(color="#2563eb", width=2)))
    fv.add_trace(go.Scatter(x=[df.index[-1]], y=[vol_daily * ann], mode="markers", name="Dự báo hiện tại",
                            marker=dict(size=12, color="#ef4444", symbol="star")))
    fv.update_layout(height=380, yaxis_tickformat=".0%", yaxis_title="Biến động năm hóa",
                     margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fv)
    st.caption("Mỗi điểm tại ngày t: đường xanh là dự báo *chỉ dùng dữ liệu đến t*, đường xám là biến động thực tế "
               f"của {horizon} phiên tiếp theo. Mô hình được huấn luyện lại mỗi 30 phiên (walk-forward).")

    # ---- So sánh mô hình
    st.subheader("🏁 So sánh các mô hình dự báo biến động")
    sc = vol.scores.copy()
    sc.insert(0, "Dự báo hiện tại", [vol.latest[k] * ann for k in VOL_MODELS])
    display = pd.DataFrame({
        "Dự báo hiện tại": sc["Dự báo hiện tại"].map("{:.0%}/năm".format).values,
        "QLIKE (thấp = tốt)": sc["QLIKE"].map("{:.3f}".format).values,
        "Tốt hơn naive": sc["Tốt hơn naive"].map("{:+.0%}".format).values,
        "Sai lệch điển hình": sc["Sai số điển hình"].map("±{:.0%}".format).values,
        "Tương quan": sc["Tương quan"].map("{:.2f}".format).values,
    }, index=[("⭐ " if k == vol.best else "") + lbl for k, lbl in VOL_MODELS.items()])
    st.dataframe(display, width="stretch")
    gain = vol.scores.loc[best_label, "Tốt hơn naive"]
    st.caption(
        f"Kiểm định trên {vol.oos['actual'].notna().sum():,} phiên ngoài mẫu. **QLIKE** là thước đo chuẩn cho dự báo biến động, "
        f"phạt nặng việc *đánh giá thấp* rủi ro. Mô hình tốt nhất giảm sai số **{gain:.0%}** so với naive. "
        "HAR chỉ là hồi quy tuyến tính trên biến động 1, 5, 22 phiên qua, nhưng thường khó bị đánh bại."
    )

    # ---- Vol-targeting backtest
    st.subheader("🎯 Ứng dụng: vol-targeting")
    st.caption(
        f"Mỗi ngày nắm giữ tỉ trọng = {target_vol:.0%} / biến động dự báo (tối đa 100%, phần còn lại cầm tiền mặt). "
        f"Biến động cao thì giảm vị thế, biến động thấp thì tăng lên. Đã trừ phí {fee_bps:.0f} bps trên phần tỉ trọng thay đổi."
    )
    positions = {f"VT {VOL_MODELS['naive'].split(' (')[0]}":
                 vol_target_position(vol.oos["naive"], target_vol, periods_per_year)}
    if vol.best != "naive":
        positions[f"VT {best_label.split(' (')[0]}"] = vol_target_position(vol.oos[vol.best], target_vol, periods_per_year)
    vbt = run_position_backtest(df["close"], positions, fee_bps, periods_per_year)

    lcol, rcol = st.columns([3, 2])
    with lcol:
        fe = go.Figure()
        colors = ["#94a3b8", "#f59e0b", "#2563eb"]
        for i, name in enumerate(vbt.equity.columns):
            fe.add_trace(go.Scatter(x=vbt.equity.index, y=vbt.equity[name], name=name,
                                    line=dict(color=colors[i % 3], width=2 if i == len(vbt.equity.columns) - 1 else 1)))
        fe.update_layout(height=380, yaxis_type="log", yaxis_title="Giá trị (thang log)",
                         margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fe)
    with rcol:
        vfmt = {"Tổng lợi nhuận": "{:+.0%}", "CAGR": "{:+.1%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}",
                "Biến động thực tế (năm)": "{:.0%}", "Tỉ trọng trung bình": "{:.0%}"}
        vt = pd.DataFrame(vbt.metrics)
        st.dataframe(pd.DataFrame({c: [vfmt[k].format(v) for k, v in vt[c].items()] for c in vt}, index=vt.index),
                     width="stretch")
        bh, best_vt = vbt.metrics["Mua & giữ"], vbt.metrics[list(positions)[-1]]
        st.markdown(
            f"So với mua & giữ, vol-targeting bằng {best_label.split(' (')[0]}:  \n"
            f"- Max drawdown: **{bh['Max drawdown']:.0%} → {best_vt['Max drawdown']:.0%}**  \n"
            f"- Biến động: **{bh['Biến động thực tế (năm)']:.0%} → {best_vt['Biến động thực tế (năm)']:.0%}**  \n"
            f"- Sharpe: **{bh['Sharpe']:.2f} → {best_vt['Sharpe']:.2f}**"
        )
    st.caption("Vol-targeting không giúp kiếm nhiều tiền hơn (vì không dùng đòn bẩy, trung bình nắm ít hơn 100%). "
               "Lợi ích chính là **giảm các cú sụt sâu** với lợi nhuận điều chỉnh rủi ro tương đương.")

    # ---- Phân phối lịch sử
    with st.expander("📊 Biến động hiện tại nằm ở đâu trong lịch sử?"):
        hist = go.Figure(go.Histogram(x=vol.history_ann, nbinsx=60, marker_color="#cbd5e1", name="Lịch sử"))
        hist.add_vline(x=vol_daily * ann, line_color="#ef4444", line_width=2,
                       annotation_text=f"Dự báo {vol_daily * ann:.0%}", annotation_position="top")
        hist.update_layout(height=280, xaxis_tickformat=".0%", xaxis_title=f"Biến động {horizon} phiên (năm hóa)",
                           margin=dict(t=30, b=10, l=10, r=10), showlegend=False)
        st.plotly_chart(hist)

with tab_news:
    st.info("Cảm xúc tin tức ở đây là **bối cảnh**, không đưa vào mô hình: kiểm định trên 6 tài sản cho thấy thêm "
            "feature tin tức không giúp dự báo biến động hay xu hướng tốt hơn (chi tiết cuối tab).")

    # ---- Tiêu đề tin mới nhất
    if cfg.headline_query:
        try:
            hs = get_headlines(cfg.headline_query, cfg.headline_lang, f"{asset_name} ({ticker})")
        except Exception as e:  # noqa: BLE001
            hs = None
            st.warning(f"Không tải được tin từ Google News: {e}")
        if hs is not None:
            st.subheader(f"🗞️ Báo chí 3 ngày qua nói gì về \"{cfg.headline_query}\"")
            n1, n2, n3, n4 = st.columns(4)
            icon = {"Tích cực": "🟢", "Tiêu cực": "🔴", "Trung lập": "⚪"}.get(hs.label, "⚪")
            n1.metric("Cảm xúc chung", f"{icon} {hs.label}",
                      f"{hs.score:+.2f}" if hs.score == hs.score else None, delta_color="off")
            n2.metric("Tin tích cực", hs.n_pos)
            n3.metric("Tin tiêu cực", hs.n_neg)
            n4.metric("Trung lập / không liên quan" if hs.method == "llm" else "Không rõ cảm xúc", hs.n_neutral)
            if hs.summary:
                st.info(f"💬 **Claude tóm tắt:** {hs.summary}")
            rows = [{"": "🟢" if h.score > 0 else "🔴" if h.score < 0 else ("➖" if not h.relevant else "⚪"),
                     "Thời gian": h.published.tz_localize("UTC").tz_convert("Asia/Ho_Chi_Minh").strftime("%d/%m %H:%M")
                     if pd.notna(h.published) else "",
                     "Tiêu đề": h.title, "Nguồn": h.source, "Link": h.link} for h in hs.headlines]
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=360,
                             column_config={"Link": st.column_config.LinkColumn("Link", display_text="Mở")})
            if hs.method == "llm":
                st.caption("Điểm cảm xúc do **Claude** chấm: đọc hiểu cả câu (phủ định, câu hỏi, \"giảm lỗ\" là tin tốt) và "
                           "loại tin không liên quan đến giá (➖). Kết quả được cache theo danh sách tin, mở lại không tốn thêm phí.")
            else:
                st.caption("Điểm cảm xúc chấm bằng **từ điển** từ khóa tài chính (tiếng Anh + tiếng Việt), ví dụ \"bứt phá\", "
                           "\"lao dốc\", \"rally\", \"plunge\". Nhanh, miễn phí nhưng không hiểu ngữ cảnh (câu hỏi, phủ định).")
                if hs.llm_error:
                    st.caption(f"Muốn chấm bằng Claude cho chính xác hơn: thêm `ANTHROPIC_API_KEY=...` vào file `.env` "
                               f"rồi khởi động lại app. (Hiện tại: {hs.llm_error})")

    # ---- Fear & Greed
    if cfg.fear_greed:
        try:
            fng = get_fng()
            st.subheader("😨 Crypto Fear & Greed Index")
            g1, g2 = st.columns([1, 3])
            g1.metric("Hôm nay", f"{fng.iloc[-1]:.0f} / 100", f"{fng.iloc[-1] - fng.iloc[-8]:+.0f} so với 7 ngày trước",
                      delta_color="off")
            g1.caption(f"**{fng_label(fng.iloc[-1])}**. 0 = sợ hãi tột độ, 100 = tham lam tột độ.")
            fv_ = fng[fng.index >= view.index[0]]
            ff = make_subplots(specs=[[{"secondary_y": True}]])
            ff.add_trace(go.Scatter(x=view.index, y=view["close"], name=asset_name, line=dict(color="#94a3b8", width=1)),
                         secondary_y=False)
            ff.add_trace(go.Scatter(x=fv_.index, y=fv_, name="Fear & Greed", line=dict(color="#8b5cf6", width=1.5)),
                         secondary_y=True)
            for y0, y1, c in [(0, 25, "rgba(239,68,68,0.08)"), (75, 100, "rgba(16,185,129,0.08)")]:
                ff.add_hrect(y0=y0, y1=y1, fillcolor=c, line_width=0, secondary_y=True)
            ff.update_yaxes(range=[0, 100], secondary_y=True)
            ff.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.1))
            with g2:
                st.plotly_chart(ff)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Không tải được Fear & Greed: {e}")

    # ---- Lịch sử sắc thái tin tức (GDELT)
    if cfg.news_query:
        st.subheader("📈 Sắc thái & độ nóng tin tức theo thời gian (GDELT)")
        if news_cached(cfg.news_query) or st.button("Tải lịch sử tin tức từ GDELT (~1–3 phút lần đầu)"):
            try:
                with st.spinner("Đang tải từ GDELT (giới hạn 1 request / 5 giây)..."):
                    nh = get_news_history(cfg.news_query)
                nv = nh[nh.index >= view.index[0]]
                fg = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.5, 0.5],
                                   specs=[[{"secondary_y": True}], [{}]])
                fg.add_trace(go.Scatter(x=view.index, y=view["close"], name=asset_name,
                                        line=dict(color="#94a3b8", width=1)), row=1, col=1)
                tone7 = nv["tone"].rolling(7, min_periods=3).mean()
                fg.add_trace(go.Scatter(x=tone7.index, y=tone7, name="Sắc thái (TB 7 ngày)",
                                        line=dict(color="#0ea5e9", width=1.5)), row=1, col=1, secondary_y=True)
                fg.add_trace(go.Bar(x=nv.index, y=nv["attention"], name="Độ nóng (% tin toàn cầu)",
                                    marker_color="#f59e0b"), row=2, col=1)
                fg.update_layout(height=420, margin=dict(t=10, b=10, l=10, r=10), legend=dict(orientation="h", y=1.08))
                st.plotly_chart(fg)
                scope = ("tin chứng khoán từ báo chí Việt Nam (dùng chung cho mọi mã VN vì GDELT có quá ít tin về từng mã)"
                         if cfg.currency == "VND" else f"truy vấn {cfg.news_query}")
                st.caption(f"Nguồn: GDELT, {scope}. **Sắc thái** > 0 là tích cực, < 0 là tiêu cực. **Độ nóng** là tỉ lệ "
                           "bài báo toàn cầu nhắc đến chủ đề; các đỉnh độ nóng thường trùng với giai đoạn biến động mạnh, "
                           "nhưng chủ yếu là *cùng lúc* hoặc *sau* biến động giá, không phải trước.")
            except Exception as e:  # noqa: BLE001
                st.warning(f"GDELT không phản hồi ({e}). Thử lại sau vài phút.")

    # ---- Kết quả kiểm định
    with st.expander("🔬 Tin tức có giúp dự báo không? (kiểm định walk-forward)"):
        st.markdown(
            """
Thêm feature tin tức (sắc thái GDELT trung bình 7 ngày, z-score sắc thái và độ nóng so với 90 ngày, Fear & Greed cho crypto)
vào mô hình, dùng dữ liệu đến hết ngày *hôm trước* để tránh nhìn trước, kiểm định ngoài mẫu từ 06/2019:

| Tài sản | Biến động 5 phiên: tốt nhất không tin → có tin | 20 phiên | AUC xu hướng 5 phiên: không tin → có tin |
|---|---|---|---|
| Bitcoin | +21% → +19% | +38% → +35% | 0.53 → 0.50 |
| Ethereum | +20% → +19% | +31% → +29% | 0.48 → 0.49 |
| Vàng | +4% → +4% | +20% → +20% | 0.49 → 0.50 |
| VN30 ETF | +38% → +38% | +61% → +61% | 0.45 → 0.42 |
| FPT | +21% → +21% | +39% → +39% | 0.50 → 0.48 |
| VCB | +22% → +22% | +45% → +44% | 0.50 → 0.49 |

*(% = giảm sai số QLIKE so với naive; mô hình tốt nhất gần như luôn là HAR)*

**Kết luận:** tin tức không cải thiện dự báo. Lý do hợp lý: thị trường phản ánh tin rất nhanh, nên khi tin đã
lên báo thì giá và biến động đã phản ứng, và thông tin đó đã nằm sẵn trong các feature biến động quá khứ.
Tương quan đáng chú ý duy nhất: độ nóng tin tức tăng đi trước biến động cao hơn dự kiến một chút với cổ phiếu VN
(ρ ≈ 0.1), quá yếu để cải thiện mô hình. Chạy lại: `python research/news_ablation.py`.
            """
        )

with st.expander("ℹ️ Cách đọc kết quả & giới hạn"):
    st.markdown(
        """
- **Xác suất tăng** là đầu ra của mô hình gradient boosting dựa trên ~20 chỉ báo kỹ thuật (lợi suất, biến động, MA, RSI, MACD, Bollinger, ATR...), cộng thêm DXY và funding rate nếu bật.
- **AUC gần 0.5** nghĩa là mô hình gần như không có lợi thế. Với dữ liệu tài chính, AUC 0.52–0.55 đã được coi là đáng chú ý.
- **Biên độ ±1σ** lấy từ mô hình dự báo biến động tốt nhất (tab Biến động): khoảng 68% khả năng giá nằm trong vùng này nếu phân phối gần chuẩn.
- **Dự báo biến động** đáng tin hơn dự báo hướng nhiều: biến động có tính "nhớ", hướng giá thì gần như ngẫu nhiên.
- Backtest chưa tính trượt giá, thuế, và giả định khớp lệnh ở giá đóng cửa.
- **VT** = vol-targeting: tỉ trọng nắm giữ điều chỉnh theo biến động dự báo.
- Kết quả quá khứ không đảm bảo tương lai. **Đây là công cụ nghiên cứu, không phải khuyến nghị đầu tư.**
        """
    )
