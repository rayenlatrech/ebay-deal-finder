"""Deal checks from screenshots: a Subito, Marketplace or Vinted listing sent as 1-2 pictures.

The bot can't open those sites itself (their terms forbid automated access), but
the owner can screenshot a listing: usually one of the photo, title and price,
and one of the description. Gemini reads both in a single request, and the
result goes through the same market check as a typed deal.

Two screenshots sent together arrive as two separate updates, and Telegram only
sends the second once the bot has answered the first. So each part is stored and
answered at once with nothing, and a separate call made a few seconds later lets
the last part of the group answer for all of them.
"""

import logging
import re
import time
from io import BytesIO
from typing import Any, Callable, Optional

from PIL import Image

from src.deal_check import DealRequest

logger = logging.getLogger(__name__)

MAX_SCREENSHOTS = 3
# How long to wait for the rest of an album. Its parts arrive within a second
# or two of each other.
ALBUM_WAIT_S = 3.0
# Big enough to read a phone screenshot's small print, small enough to send fast.
MAX_SIDE_PX = 2000

CONDITION_BAND = {
    "new": "new",
    "like_new": "used",
    "used": "used",
    "refurbished": "refurb",
    "for_parts": "parts",
}

EXTRACT_PROMPT = """These {n} screenshot(s) show ONE second-hand listing from a marketplace app or site
(Subito, Facebook Marketplace, Vinted, eBay or similar). Typically one shows the photos,
title and price, and another the description. Read everything visible.
""" + "{date_rule}" + """
{note}
Return ONLY valid JSON:
{{
  "platform": "subito | facebook | vinted | ebay | other",
  "title": "the listing title as written",
  "device": "brand, model and storage in plain words, e.g. 'iPhone 15 Pro 256GB' or 'Galaxy S24 Ultra 512GB'; '' if unclear",
  "price_eur": number or null,
  "shipping_eur": number or null (only if a delivery price is shown),
  "condition": "new (sealed, never opened) | like_new (opened or tested but as new) | used | refurbished | for_parts | unknown",
  "location": "town shown, or null",
  "description_summary": "one or two sentences in English",
  "battery_health_pct": number or null,
  "photo_type": "real | stock | uncertain (are the listing's photos of the actual item?)",
  "visible_damage": ["damage visible in the listing's photos — [] if none"],
  "red_flags": ["warning signs in the text or photos: locks, swaps, 'no returns', missing parts, odd payment requests... [] if none"],
  "check_before_buying": ["3-5 short, model-specific checks to ask about or test in person"],
  "note": "one or two sentences on the condition and the seller: is it worth pursuing? Don't judge the price: it is compared with the market separately, and your idea of prices is out of date",
  "readable": true or false (false if the screenshots don't show a listing)
}}
Every model named in the listing is real and on sale: never doubt that a model exists or has
been released. Respond in English. Never invent a price or model that isn't shown."""

# Gemini still doubts recent models despite being told today's date (it called a
# Galaxy S26 "futuristic"), and such a doubt is always wrong: it's the listing's
# own model. So those remarks are dropped.
_EXISTENCE_DOUBT_RE = re.compile(
    r"\b(?:not\s+(?:yet\s+)?(?:exist|been\s+released|released|real|available)|does(?:n'?t|\s+not)\s+exist|"
    r"non-?existent|(?:has|have|is|was)(?:n'?t|\s+not)\s+(?:yet\s+)?(?:been\s+)?released|unreleased|futuristic|fictional|release\s+(?:date|timeline)s?|"
    r"(?:may|might)\s+not\s+exist|placeholder)",
    re.IGNORECASE,
)


def drop_existence_doubts(reading: dict) -> dict:
    """The reading without any claim that the listed model doesn't exist yet."""
    reading = dict(reading)
    if _EXISTENCE_DOUBT_RE.search(str(reading.get("note") or "")):
        reading["note"] = None
    for key in ("red_flags", "check_before_buying"):
        reading[key] = [x for x in reading.get(key) or [] if not _EXISTENCE_DOUBT_RE.search(str(x))]
    return reading


# ── Telegram messages ────────────────────────────────────────────────────

def screenshot_file_id(message: dict) -> Optional[str]:
    """The file to download for a photo message, or None if it carries no picture."""
    photos = message.get("photo") or []
    if photos:
        # Telegram sends several sizes; the last is the largest.
        return photos[-1].get("file_id")
    document = message.get("document") or {}
    if str(document.get("mime_type", "")).startswith("image/"):
        return document.get("file_id")
    return None


def message_row(message: dict, file_id: str) -> dict:
    return {"message_id": message["message_id"], "file_id": file_id,
            "caption": (message.get("caption") or "").strip()}


def store_album_part(db, message: dict, file_id: str) -> bool:
    """Store one part of an album. False if it couldn't be stored."""
    return db.save_inbox({**message_row(message, file_id), "media_group_id": str(message["media_group_id"])})


def album_rows_if_last(db, group: str, message_id: int) -> Optional[list[dict]]:
    """The album's screenshots in order if this part is its newest, else None.

    A part arriving after the group was already answered is the newest again,
    so it answers again with everything: nothing sent is ever left out.
    """
    rows = db.get_inbox_group(str(group))
    if not rows or message_id != max(r["message_id"] for r in rows):
        return None
    rows.sort(key=lambda r: r["message_id"])
    return rows[:MAX_SCREENSHOTS]


def collect_album(db, message: dict, file_id: str, wait_s: float = ALBUM_WAIT_S,
                  sleep: Callable[[float], None] = time.sleep) -> Optional[list[dict]]:
    """Answer within this update: the screenshots to check, or None if another part will.

    A lone screenshot answers for itself. This is also the fallback for an
    album when the separate call can't be made: it waits here, which delays
    Telegram's next part, so it may answer for fewer screenshots.
    """
    row = message_row(message, file_id)
    if not message.get("media_group_id"):
        return [row]
    if not store_album_part(db, message, file_id):
        return [row]          # can't coordinate: answer for this one alone
    sleep(wait_s)
    return album_rows_if_last(db, message["media_group_id"], message["message_id"]) or None


# ── Reading the screenshots ──────────────────────────────────────────────

def to_jpeg(data: bytes) -> Optional[bytes]:
    """A screenshot as JPEG bytes Gemini accepts, or None if it isn't an image."""
    try:
        img = Image.open(BytesIO(data))
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
        out = BytesIO()
        img.save(out, format="JPEG", quality=88)
        return out.getvalue()
    except Exception as e:
        logger.warning("Unreadable screenshot: %s", type(e).__name__)
        return None


def read_screenshots(ai, images: list[bytes], note: str = "") -> Optional[dict]:
    """What Gemini reads from the screenshots, or None if it couldn't be asked."""
    from src.ai_analyzer import DATE_RULE, _parse_ai_json, _today

    prompt = EXTRACT_PROMPT.format(
        n=len(images),
        date_rule=DATE_RULE.format(today=_today()),
        note=f'The user added: "{note[:300]}"' if note else "",
    )
    response = ai._call_gemini(prompt, images)
    if not response:
        return None
    reading = _parse_ai_json(response)
    return drop_existence_doubts(reading) if reading else None


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def request_from_reading(reading: dict) -> DealRequest:
    """A deal request from what was read; the price includes delivery when shown."""
    price = _number(reading.get("price_eur"))
    shipping = _number(reading.get("shipping_eur"))
    if price is not None and shipping is not None:
        price += shipping
    device = str(reading.get("device") or "").strip() or str(reading.get("title") or "").strip()
    band = CONDITION_BAND.get(str(reading.get("condition") or "").lower(), "used")
    return DealRequest(text=device, price=price, band=band)


PLATFORM_NAMES = {"subito": "Subito", "facebook": "Facebook Marketplace", "vinted": "Vinted", "ebay": "eBay"}


def source_lines(reading: dict, n_screenshots: int, esc: Callable[[Any], str]) -> list[str]:
    """What the bot read, so a misread is obvious before trusting the verdict."""
    platform = PLATFORM_NAMES.get(str(reading.get("platform") or "").lower(), "a listing")
    lines = [f"🖼️ Read from {n_screenshots} screenshot{'s' if n_screenshots != 1 else ''} ({platform}):"]
    title = str(reading.get("title") or "").strip()
    if title:
        lines.append(f"   {esc(title[:90])}")
    price = _number(reading.get("price_eur"))
    shipping = _number(reading.get("shipping_eur"))
    if price is not None:
        cost = f"€{price:.0f}" + (f" + €{shipping:.0f} delivery" if shipping else "")
        where = f" · {esc(reading['location'])}" if reading.get("location") else ""
        lines.append(f"   💶 {cost}{where}")
    if reading.get("battery_health_pct"):
        lines.append(f"   🔋 Battery {_number(reading['battery_health_pct']) or 0:.0f}%")
    if reading.get("description_summary"):
        lines.append(f"   📝 {esc(str(reading['description_summary'])[:300])}")
    return lines


def photo_lines(reading: dict, esc: Callable[[Any], str]) -> list[str]:
    """The listing's own photos, as seen in the screenshot."""
    damage = [d for d in reading.get("visible_damage") or [] if d]
    photo_type = reading.get("photo_type")
    if photo_type == "stock":
        out = ["📷 ⚠️ The listing seems to use stock/catalog photos — ask for real ones."]
    elif photo_type == "real":
        out = ["📸 The listing's photos look like the actual item."]
    else:
        out = ["📷 ❓ Couldn't tell from the screenshot if the photos are of the actual item."]
    if damage:
        out.append("   Visible: " + "; ".join(esc(d) for d in damage[:3]))
    return out
