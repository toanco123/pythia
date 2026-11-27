# 🔮 Pythia

Demo dự báo **xu hướng** và **biến động** của **Bitcoin** và **Vàng**, có giao diện Streamlit.

- **📈 Xu hướng**: xác suất tăng sau N phiên (gradient boosting, chỉ báo kỹ thuật + DXY + funding rate).
  Kết quả kiểm định trung thực: gần như không hơn đoán mò, đúng như kỳ vọng với hướng giá.
- **🌊 Biến động**: dự báo biến động N phiên tới bằng Naive / EWMA / HAR / Gradient boosting.
  Có tín hiệu thật: HAR giảm sai số (QLIKE) 28–52% so với naive trên BTC. Ứng dụng vào
  vol-targeting giúp giảm max drawdown BTC từ -83% xuống -62% với Sharpe tương đương.

## Chạy

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py      # mở http://localhost:8501
.venv/bin/python -m pytest tests    # chạy test
```

## Cấu trúc

| File | Vai trò |
|---|---|
| `pythia/data.py` | Tải OHLCV (Yahoo Finance), DXY (`DX-Y.NYB`), funding rate (Binance API), cache vào `data/` (6 giờ). Thêm tài sản ở `ASSETS`. |
| `pythia/features.py` | ~20 chỉ báo kỹ thuật + feature từ DXY/funding + nhãn "tăng sau N phiên" |
| `pythia/model.py` | Gradient boosting, kiểm định walk-forward có purge (không rò rỉ tương lai) |
| `pythia/volatility.py` | Dự báo biến động: features HAR/Parkinson, walk-forward, hiệu chỉnh lệch (smearing), QLIKE, vol-targeting |
| `pythia/backtest.py` | Backtest theo ngưỡng xác suất và theo tỉ trọng liên tục, có phí giao dịch |
| `app.py` | Giao diện Streamlit |

## Thêm tài sản

Thêm một dòng vào `ASSETS` trong `pythia/data.py`, ví dụ:

```python
"Ethereum (ETH)": AssetConfig("ETH-USD", 365, ("dxy", "funding"), funding_symbol="ETHUSDT"),
"Apple": AssetConfig("AAPL", 252, ("dxy",)),
```

> Công cụ nghiên cứu, không phải khuyến nghị đầu tư.
