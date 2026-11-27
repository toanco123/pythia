"""Gửi tin nhắn Telegram qua Bot API (chỉ dùng thư viện chuẩn)."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

API = "https://api.telegram.org/bot{token}/{method}"
MAX_LEN = 4096  # giới hạn độ dài một tin nhắn Telegram


def _call(token: str, method: str, params: dict | None = None) -> dict:
    data = urllib.parse.urlencode(params or {}).encode()
    req = urllib.request.Request(API.format(token=token, method=method), data=data)
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read())
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API lỗi: {payload}")
    return payload["result"]


def split_message(text: str, limit: int = MAX_LEN) -> list[str]:
    """Cắt theo đoạn (dòng trống) để không vượt giới hạn và không cắt giữa thẻ HTML."""
    parts, current = [], ""
    for block in text.split("\n\n"):
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            parts.append(current)
        while len(block) > limit:  # một đoạn quá dài: cắt theo dòng
            cut = block.rfind("\n", 0, limit)
            cut = cut if cut > 0 else limit
            parts.append(block[:cut])
            block = block[cut:].lstrip("\n")
        current = block
    if current:
        parts.append(current)
    return parts


def send_message(token: str, chat_ids: list[str], text: str) -> None:
    for chat_id in chat_ids:
        for part in split_message(text):
            _call(token, "sendMessage", {
                "chat_id": chat_id,
                "text": part,
                "parse_mode": "HTML",
                "disable_web_page_preview": "true",
            })


def find_chat_ids(token: str) -> list[tuple[str, str]]:
    """Liệt kê (chat_id, tên) của những ai vừa nhắn cho bot, để điền vào TELEGRAM_CHAT_ID."""
    seen = {}
    for upd in _call(token, "getUpdates"):
        msg = upd.get("message") or upd.get("channel_post") or upd.get("my_chat_member") or {}
        chat = msg.get("chat") or {}
        if "id" in chat:
            name = chat.get("title") or " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")]))
            seen[str(chat["id"])] = name or chat.get("username", "")
    return list(seen.items())
