# 🔮 Pythia

Demo dự báo **xu hướng** và **biến động** cho crypto, vàng và cổ phiếu Việt Nam, có giao diện Streamlit và bot Telegram.

**Tài sản có sẵn:** Bitcoin, Ethereum, Vàng, VN30 (ETF E1VFVN30), FPT, VCB, HPG, VNM, MWG, TCB.
Ngoài ra nhập được **mã bất kỳ trên Yahoo Finance** ngay trên giao diện (VD `SOL-USD`, `VIC.VN`, `AAPL`, `SI=F`).

- **📈 Xu hướng**: xác suất tăng sau N phiên (gradient boosting, chỉ báo kỹ thuật + DXY + funding rate).
  Kết quả kiểm định trung thực: gần như không hơn đoán mò, đúng như kỳ vọng với hướng giá.
- **🌊 Biến động**: dự báo biến động N phiên tới bằng Naive / EWMA / HAR / Gradient boosting.
  Có tín hiệu thật: HAR giảm sai số (QLIKE) 28–52% so với naive trên BTC. Ứng dụng vào
  vol-targeting giúp giảm max drawdown BTC từ -83% xuống -62% với Sharpe tương đương.
- **📰 Tin tức & tâm lý**: tiêu đề tin 3 ngày qua (Google News, có tiếng Việt) chấm điểm cảm xúc,
  Crypto Fear & Greed Index, lịch sử sắc thái và độ nóng tin tức (GDELT, từ 2017).
  Kiểm định cho thấy tin tức **không** cải thiện dự báo (xem bên dưới), nên chỉ hiển thị làm bối cảnh.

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
| `pythia/news.py` | Tin tức: GDELT (sắc thái + độ nóng theo ngày), Fear & Greed, Google News RSS + chấm điểm bằng từ điển Anh/Việt |
| `pythia/llm_sentiment.py` | Chấm cảm xúc tiêu đề bằng Claude (hiểu ngữ cảnh, lọc tin không liên quan, tóm tắt tiếng Việt), cache theo danh sách tin |
| `research/news_ablation.py` | Thí nghiệm: thêm feature tin tức vào mô hình có giúp gì không (kết quả trong `news_ablation.csv`) |
| `app.py` | Giao diện Streamlit |

## Thêm tài sản

- **Tạm thời:** chọn *➕ Mã khác (Yahoo Finance)…* trên thanh bên và nhập mã. Cần ít nhất 800 phiên lịch sử.
- **Cố định trong danh sách:** thêm một dòng vào `ASSETS` trong `pythia/data.py`:

```python
"Vingroup (VIC)": _vn("VIC.VN", target=0.30),                 # cổ phiếu HOSE: đuôi .VN
"Solana (SOL)": _crypto("SOL-USD", "SOLUSDT", target=0.70),   # crypto có funding Binance
"Apple": AssetConfig("AAPL", 252, ("dxy",), target_vol=0.25),
```

### Lưu ý dữ liệu cổ phiếu Việt Nam
- Nguồn Yahoo Finance; Yahoo không có lịch sử VN-Index nên dùng ETF E1VFVN30 làm đại diện thị trường.
- Tự bỏ các dòng ngày nghỉ lễ mà Yahoo chèn vào (khối lượng 0, giá đứng yên).
- HOSE giới hạn ±7%/phiên: phiên nào biến động quá 15% được coi là chia tách / cổ tức cổ phiếu chưa điều chỉnh
  (VD VCB 03/03/2025 -33%) và giá trước đó được điều chỉnh ngược.

> Công cụ nghiên cứu, không phải khuyến nghị đầu tư.

## 📰 Tin tức có giúp dự báo không?

Thêm feature tin tức (sắc thái GDELT trung bình 7 ngày, z-score sắc thái và độ nóng so với 90 ngày,
Fear & Greed cho crypto; chỉ dùng tin đến hết *hôm trước*) rồi kiểm định walk-forward từ 06/2019:

| Tài sản | Biến động 5 phiên (tốt hơn naive): không tin → có tin | 20 phiên | AUC xu hướng 5 phiên |
|---|---|---|---|
| Bitcoin | +21% → +19% | +38% → +35% | 0.53 → 0.50 |
| Ethereum | +20% → +19% | +31% → +29% | 0.48 → 0.49 |
| Vàng | +4% → +4% | +20% → +20% | 0.49 → 0.50 |
| VN30 ETF | +38% → +38% | +61% → +61% | 0.45 → 0.42 |
| FPT | +21% → +21% | +39% → +39% | 0.50 → 0.48 |
| VCB | +22% → +22% | +45% → +44% | 0.50 → 0.49 |

Không cải thiện: khi tin đã lên báo thì giá đã phản ứng, và thông tin đó đã nằm trong biến động quá khứ.
Vì vậy tin tức chỉ hiển thị làm bối cảnh, không đưa vào mô hình và không sinh cảnh báo.

Giới hạn: GDELT có rất ít tin về từng mã Việt Nam nên lịch sử dùng chung tin chứng khoán của báo chí Việt Nam;
GDELT giới hạn 1 request / 5 giây nên lần tải đầu mất vài phút (app chỉ tải khi bấm nút, sau đó cache).

### Chấm cảm xúc bằng Claude (tùy chọn)

Mặc định tiêu đề được chấm bằng từ điển từ khóa: nhanh, miễn phí, nhưng không hiểu phủ định hay câu hỏi
("Vì sao giá giảm? Có nên mua?" bị tính là tin xấu). Có API key Anthropic thì Claude sẽ chấm thay:
hiểu cả câu, loại tin không liên quan đến giá, và viết 1-2 câu tóm tắt tiếng Việt cho mỗi tài sản.

1. Tạo key tại [console.anthropic.com](https://console.anthropic.com) → *API Keys*.
2. Thêm vào `.env`: `ANTHROPIC_API_KEY=sk-ant-...` (app và bot đều đọc file này).
3. Cho bot trên GitHub Actions: `gh secret set ANTHROPIC_API_KEY` (dán key khi được hỏi).

Mặc định dùng `claude-opus-5-5` với effort thấp, mỗi tài sản 1 request (~40 tiêu đề), kết quả cache
theo danh sách tin nên mở lại app không tốn thêm. Đổi model bằng `PYTHIA_LLM_MODEL`
(VD `claude-haiku-5-5` rẻ hơn nhiều), tắt bằng `PYTHIA_LLM=0`. Lỗi API hay hết hạn mức thì tự quay về từ điển.

## 🤖 Bot Telegram báo cáo hằng ngày

Mỗi sáng 8h (giờ Việt Nam) bot gửi tóm tắt từng tài sản (mặc định tất cả; chọn bớt bằng `PYTHIA_ASSETS=BTC-USD,FPT.VN` trong `.env` hoặc *Variables* của GitHub Actions): giá, biến động dự báo + mức độ, vùng ±1σ,
tỉ trọng gợi ý (vol-targeting), xác suất tăng, funding, Fear & Greed (crypto), cảm xúc tin tức 3 ngày + tiêu đề nổi bật, kèm **cảnh báo** khi:
biến động ở mức Rất cao (> 90% lịch sử) · phiên vừa rồi dao động > 2 lần bình thường · biến động dự báo tăng > 25% · funding cực đoan (> ±30%/năm).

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
