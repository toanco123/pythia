"""Bot Telegram gửi báo cáo Pythia hằng ngày.

Cách dùng:
    python bot.py --dry-run         # in báo cáo ra màn hình, không gửi
    python bot.py --find-chat-id    # tìm chat_id sau khi đã nhắn /start cho bot
    python bot.py                   # tạo báo cáo và gửi Telegram
    python bot.py --only-alerts     # chỉ gửi khi có cảnh báo

Cấu hình qua biến môi trường (hoặc file .env cùng thư mục):
    TELEGRAM_BOT_TOKEN=123456:ABC...
    TELEGRAM_CHAT_ID=123456789          # nhiều người nhận: cách nhau bằng dấu phẩy
    PYTHIA_HORIZON=5                    # tùy chọn, số phiên dự báo
    PYTHIA_ASSETS=BTC-USD,ETH-USD,FPT.VN  # tùy chọn, mặc định tất cả tài sản trong pythia/data.py
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> int:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    ap = argparse.ArgumentParser(description="Pythia Telegram bot")
    ap.add_argument("--dry-run", action="store_true", help="in báo cáo, không gửi")
    ap.add_argument("--find-chat-id", action="store_true", help="liệt kê chat_id đã nhắn cho bot")
    ap.add_argument("--only-alerts", action="store_true", help="chỉ gửi khi có cảnh báo")
    ap.add_argument("--horizon", type=int, default=int(os.environ.get("PYTHIA_HORIZON", 5)))
    ap.add_argument("--assets", default=os.environ.get("PYTHIA_ASSETS", ""),
                    help="danh sách mã Yahoo, cách nhau bằng dấu phẩy (mặc định: tất cả)")
    args = ap.parse_args()

    from pythia.telegram import find_chat_ids, send_message

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if args.find_chat_id:
        if not token:
            print("Thiếu TELEGRAM_BOT_TOKEN"); return 1
        chats = find_chat_ids(token)
        if not chats:
            print("Chưa thấy tin nhắn nào. Mở Telegram, nhắn /start cho bot rồi chạy lại.")
        for cid, name in chats:
            print(f"{cid}\t{name}")
        return 0

    from pythia.report import build_daily_report

    assets = [a.strip() for a in args.assets.split(",") if a.strip()] or None
    text, n_alerts = build_daily_report(args.horizon, assets)
    if args.dry_run:
        print(text)
        return 0

    chat_ids = [c.strip() for c in os.environ.get("TELEGRAM_CHAT_ID", "").split(",") if c.strip()]
    if not token or not chat_ids:
        print("Thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID (xem hướng dẫn đầu file bot.py)")
        return 1
    if args.only_alerts and n_alerts == 0:
        print("Không có cảnh báo, không gửi.")
        return 0
    send_message(token, chat_ids, text)
    print(f"Đã gửi tới {len(chat_ids)} chat ({n_alerts} cảnh báo).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
