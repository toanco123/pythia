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

## 🤖 Bot Telegram báo cáo hằng ngày

Mỗi sáng 8h (giờ Việt Nam) bot gửi tóm tắt từng tài sản: giá, biến động dự báo + mức độ, vùng ±1σ,
tỉ trọng gợi ý (vol-targeting), xác suất tăng, funding, kèm **cảnh báo** khi:
biến động ở mức Cao/Rất cao · phiên vừa rồi dao động > 2 lần bình thường · biến động dự báo tăng > 25% · funding cực đoan (> ±30%/năm).

### 1. Tạo bot
1. Trên Telegram, nhắn `@BotFather` → `/newbot` → đặt tên → nhận **token**.
2. Nhắn `/start` cho bot vừa tạo (bot chỉ gửi được cho người đã nhắn nó trước).
3. Lấy chat id:
   ```bash
   cp .env.example .env        # điền TELEGRAM_BOT_TOKEN
   .venv/bin/python bot.py --find-chat-id
   ```
   Điền số in ra vào `TELEGRAM_CHAT_ID` trong `.env` (nhiều người nhận: cách nhau bằng dấu phẩy; nhóm: thêm bot vào nhóm rồi chạy lại lệnh).

### 2. Chạy thử trên máy
```bash
.venv/bin/python bot.py --dry-run   # chỉ in ra màn hình
.venv/bin/python bot.py             # gửi thật
.venv/bin/python bot.py --only-alerts   # chỉ gửi khi có cảnh báo
```

### 3. Chạy tự động mỗi ngày bằng GitHub Actions
Không cần bật máy. Thêm 2 secret vào repo:
```bash
gh secret set TELEGRAM_BOT_TOKEN
gh secret set TELEGRAM_CHAT_ID
```
Workflow ở `.github/workflows/daily-report.yml`. Thử ngay: tab **Actions** → *Báo cáo Telegram hằng ngày* → **Run workflow**
(hoặc `gh workflow run daily-report.yml`).

Lưu ý: server GitHub đặt tại Mỹ nên API Binance (funding) bị chặn: dòng funding sẽ không có trong báo cáo, các phần khác không ảnh hưởng.
GitHub tự tắt lịch chạy nếu repo không có commit nào trong 60 ngày; khi đó vào tab Actions bật lại.
