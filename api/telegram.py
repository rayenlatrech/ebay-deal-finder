"""Telegram webhook (Vercel function at /api/telegram): the deal-check bot.

Telegram POSTs every message sent to the bot here. Requests are accepted only
with the secret token registered alongside the webhook, and only the owner's
chat (TELEGRAM_CHAT_ID) is ever answered.
"""

import hmac
import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler

# Vercel runs from the project root; make `src` importable regardless.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("telegram_webhook")


def _make_checker():
    from src.ai_analyzer import AIAnalyzer
    from src.db import Database
    from src.deal_check import DealChecker
    from src.ebay_client import EbayClient

    db = Database()
    return DealChecker(db, AIAnalyzer(db), EbayClient())


def _status() -> str:
    from src.db import Database
    from src.health import build_status

    return build_status(Database())


def _screenshots(message: dict, notifier) -> str | None:
    """Check a listing sent as screenshots; None if another album part answers."""
    from src.db import Database
    from src.screenshots import collect_album, screenshot_file_id, to_jpeg

    rows = collect_album(Database(), message, screenshot_file_id(message))
    if rows is None:
        return None
    images = [img for img in (to_jpeg(notifier.download_file(r["file_id"]) or b"") for r in rows) if img]
    if not images:
        return "Couldn't download those screenshots — try sending them again."
    note = " ".join(r.get("caption") or "" for r in rows).strip()
    return _make_checker().check_screenshots(images, note)


def _process(update: dict) -> None:
    from src.deal_check import handle_update
    from src.feedback import handle_feedback
    from src.telegram_notifier import TelegramNotifier

    notifier = TelegramNotifier()
    if update.get("callback_query"):
        def save(item_id: str, rating: str) -> bool:
            from src.db import Database

            return Database().save_feedback(item_id, rating)

        handle_feedback(update["callback_query"], save, notifier, notifier.chat_id)
        return

    message = update.get("message") or {}
    if str((message.get("chat") or {}).get("id", "")) == notifier.chat_id:
        notifier.send_chat_action("typing")
    handle_update(update, _make_checker, notifier._send_message, notifier.chat_id, status=_status,
                  screenshots=lambda message: _screenshots(message, notifier))


class handler(BaseHTTPRequestHandler):
    def _respond(self, status: int, body: bytes = b"") -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self) -> None:
        self._respond(200, b"deal-check bot is up")

    def do_POST(self) -> None:
        expected = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "")
        given = self.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not expected or not hmac.compare_digest(given, expected):
            self._respond(401)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            update = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._respond(200)
            return
        try:
            _process(update)
        except Exception as e:
            logger.exception("Webhook failed: %s", type(e).__name__)
        # Always 200: anything else makes Telegram re-deliver the update.
        self._respond(200)
