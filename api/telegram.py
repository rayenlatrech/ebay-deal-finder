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


# The host this request came in on, for calling ourselves back (see _screenshots).
_host = ""


def _check_rows(rows: list[dict], notifier) -> str:
    from src.screenshots import to_jpeg

    images = [img for img in (to_jpeg(notifier.download_file(r["file_id"]) or b"") for r in rows) if img]
    if not images:
        return "Couldn't download those screenshots — try sending them again."
    note = " ".join(r.get("caption") or "" for r in rows).strip()
    return _make_checker().check_screenshots(images, note)


def _call_back_later(part: dict) -> bool:
    """Ask this webhook to finish an album in a separate call. True if it was sent.

    Telegram sends an album's next part only once this call answers, so the
    waiting has to happen elsewhere. The request is sent without waiting for
    its answer: the other call carries on by itself.
    """
    import requests

    if not _host:
        return False
    try:
        requests.post(
            f"https://{_host}/api/telegram",
            json={"_album": part},
            headers={"X-Telegram-Bot-Api-Secret-Token": os.environ.get("TELEGRAM_WEBHOOK_SECRET", "")},
            timeout=(5, 1.5),
        )
    except requests.exceptions.ReadTimeout:
        return True           # sent, and still running: the expected outcome
    except requests.exceptions.RequestException as e:
        logger.warning("Album call-back failed: %s", type(e).__name__)
        return False
    return True


def _screenshots(message: dict, notifier) -> str | None:
    """Check a listing sent as screenshots; None if it's answered elsewhere."""
    from src.db import Database
    from src.screenshots import collect_album, screenshot_file_id, store_album_part

    db = Database()
    file_id = screenshot_file_id(message)
    if message.get("media_group_id") and store_album_part(db, message, file_id):
        if _call_back_later({"group": str(message["media_group_id"]), "message_id": message["message_id"]}):
            return None
    rows = collect_album(db, message, file_id)
    return _check_rows(rows, notifier) if rows else None


def _finish_album(part: dict, notifier) -> None:
    """The separate call: wait for the album's other parts, then the newest answers."""
    import time

    from src.db import Database
    from src.screenshots import ALBUM_WAIT_S, album_rows_if_last

    time.sleep(ALBUM_WAIT_S)
    rows = album_rows_if_last(Database(), part["group"], part["message_id"])
    if rows is None:
        return
    notifier.send_chat_action("typing")
    try:
        reply = _check_rows(rows, notifier)
    except Exception as e:  # never leave the user without an answer
        logger.exception("Album check failed: %s", type(e).__name__)
        reply = "Something went wrong while reading those screenshots — try again in a minute."
    notifier._send_message(reply)


def _process(update: dict) -> None:
    from src.deal_check import handle_update
    from src.feedback import handle_feedback
    from src.telegram_notifier import TelegramNotifier

    notifier = TelegramNotifier()
    if update.get("_album"):
        _finish_album(update["_album"], notifier)
        return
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
        global _host
        _host = self.headers.get("Host", "")
        try:
            _process(update)
        except Exception as e:
            logger.exception("Webhook failed: %s", type(e).__name__)
        # Always 200: anything else makes Telegram re-deliver the update.
        self._respond(200)
