"""Deal checks from screenshots of a listing on any site."""

import json
from io import BytesIO

import pytest
from PIL import Image

from src.deal_check import DealChecker, handle_update
from src.screenshots import (
    collect_album, read_screenshots, request_from_reading, screenshot_file_id, source_lines, to_jpeg,
)

esc = str


def _png(size=(1170, 2532)) -> bytes:
    out = BytesIO()
    Image.new("RGBA", size, (200, 200, 200, 255)).save(out, format="PNG")
    return out.getvalue()


# ── Which messages carry a screenshot ──────────────────────────────────

def test_largest_photo_size_is_used():
    message = {"photo": [{"file_id": "small"}, {"file_id": "big"}]}
    assert screenshot_file_id(message) == "big"


def test_image_sent_as_a_file_counts_but_other_files_do_not():
    assert screenshot_file_id({"document": {"file_id": "f", "mime_type": "image/png"}}) == "f"
    assert screenshot_file_id({"document": {"file_id": "f", "mime_type": "application/pdf"}}) is None
    assert screenshot_file_id({"text": "hi"}) is None


# ── Pairing an album ───────────────────────────────────────────────────

class InboxDb:
    def __init__(self, ok=True):
        self.rows, self.ok = [], ok

    def save_inbox(self, row):
        if self.ok:   # an upsert, like the real table
            self.rows = [r for r in self.rows if r["message_id"] != row["message_id"]] + [row]
        return self.ok

    def get_inbox_group(self, group):
        return [r for r in self.rows if r["media_group_id"] == group]


def _photo(message_id, group=None, caption=""):
    m = {"message_id": message_id, "photo": [{"file_id": f"f{message_id}"}], "caption": caption}
    if group:
        m["media_group_id"] = group
    return m


def test_lone_screenshot_answers_for_itself_without_waiting():
    waited = []
    rows = collect_album(InboxDb(), _photo(1), "f1", sleep=waited.append)
    assert [r["file_id"] for r in rows] == ["f1"] and waited == []


def test_last_part_of_an_album_answers_for_all_in_order():
    db = InboxDb()
    first, second = _photo(10, "g"), _photo(11, "g")
    db.save_inbox({"message_id": 11, "file_id": "f11", "caption": "", "media_group_id": "g"})
    # The first part waits, then sees a later part: that one answers.
    assert collect_album(db, first, "f10", sleep=lambda s: None) is None
    rows = collect_album(db, second, "f11", sleep=lambda s: None)
    assert [r["file_id"] for r in rows] == ["f10", "f11"]


def test_part_arriving_late_answers_again_with_everything():
    db = InboxDb()
    assert [r["file_id"] for r in collect_album(db, _photo(10, "g"), "f10", sleep=lambda s: None)] == ["f10"]
    assert [r["file_id"] for r in collect_album(db, _photo(11, "g"), "f11", sleep=lambda s: None)] == ["f10", "f11"]


def test_album_without_storage_still_gets_an_answer():
    rows = collect_album(InboxDb(ok=False), _photo(10, "g"), "f10", sleep=lambda s: None)
    assert [r["file_id"] for r in rows] == ["f10"]


# ── Reading ────────────────────────────────────────────────────────────

def test_screenshot_becomes_a_jpeg_of_readable_size():
    data = to_jpeg(_png((3000, 6000)))
    img = Image.open(BytesIO(data))
    assert img.format == "JPEG" and max(img.size) == 2000
    assert to_jpeg(b"not an image") is None


class FakeAi:
    def __init__(self, reply, keys=("k",)):
        self.reply, self.gemini_keys, self.calls = reply, list(keys), []

    def _call_gemini(self, prompt, images):
        self.calls.append((prompt, images))
        return self.reply


READING = {
    "platform": "subito", "title": "iPhone 15 Pro 256GB titanio", "device": "iPhone 15 Pro 256GB",
    "price_eur": 600, "shipping_eur": 9, "condition": "like_new", "location": "Milano",
    "description_summary": "Battery 91%, always in a case, box included.", "battery_health_pct": 91,
    "photo_type": "real", "visible_damage": [], "red_flags": ["Payment only by bank transfer"],
    "check_before_buying": ["Check iCloud is signed out"], "note": "Fair price if the battery holds up.",
    "readable": True,
}


def test_all_screenshots_go_in_one_request_with_the_users_note():
    ai = FakeAi(json.dumps(READING))
    assert read_screenshots(ai, [b"a", b"b"], note="is this good?") == READING
    prompt, images = ai.calls[0]
    assert images == [b"a", b"b"]
    assert "is this good?" in prompt and "2 screenshot" in prompt
    assert "Today's date is" in prompt


def test_unreadable_answer_is_none():
    assert read_screenshots(FakeAi(None), [b"a"]) is None
    assert read_screenshots(FakeAi("not json"), [b"a"]) is None


@pytest.mark.parametrize("condition,band", [
    ("like_new", "used"), ("used", "used"), ("new", "new"), ("for_parts", "parts"),
    ("refurbished", "refurb"), ("unknown", "used"), (None, "used"),
])
def test_condition_bands(condition, band):
    assert request_from_reading({**READING, "condition": condition}).band == band


def test_delivery_is_added_to_the_price_and_missing_values_are_none():
    assert request_from_reading(READING).price == 609
    assert request_from_reading({**READING, "shipping_eur": None}).price == 600
    assert request_from_reading({**READING, "price_eur": None}).price is None
    assert request_from_reading({**READING, "price_eur": "free"}).price is None
    assert request_from_reading({**READING, "device": ""}).text == "iPhone 15 Pro 256GB titanio"


def test_source_lines_show_what_was_read():
    text = "\n".join(source_lines(READING, 2, esc))
    assert "2 screenshots (Subito)" in text
    assert "€600 + €9 delivery · Milano" in text
    assert "Battery 91%" in text


# ── The whole check ────────────────────────────────────────────────────

class Window:
    """Stands in for MarketWindow: an iPhone 15 Pro 256GB used market at €700."""


@pytest.fixture
def checker(monkeypatch):
    from types import SimpleNamespace

    from src import deal_check
    from src.baseline import Baseline

    baseline = Baseline(700.0, "market", 20, None)
    view = deal_check.MarketView(baseline=baseline, n_home=20, low=650, mid=700, high=780, cheapest_live=[])
    monkeypatch.setattr(deal_check.MarketWindow, "load", classmethod(lambda cls, *a: SimpleNamespace(days=14)))
    monkeypatch.setattr(deal_check, "market_view", lambda *a, **k: view)
    return lambda ai: DealChecker(db=None, ai=ai)


def test_screenshots_get_a_verdict_with_what_was_read(checker):
    reply = checker(FakeAi(json.dumps(READING))).check_screenshots([b"a", b"b"])
    assert "iPhone 15 Pro 256GB" in reply
    assert "Read from 2 screenshots (Subito)" in reply
    assert "Payment only by bank transfer" in reply
    assert "Check iCloud is signed out" in reply
    assert "photos look like the actual item" in reply
    assert "13% under" in reply           # €609 against €700


def test_unrecognised_device_still_shows_what_was_read(checker):
    reading = {**READING, "device": "", "title": "Bellissimo telefono"}
    reply = checker(FakeAi(json.dumps(reading))).check_screenshots([b"a"])
    assert "couldn't recognise the model" in reply and "Bellissimo telefono" in reply


def test_not_a_listing_and_no_photo_ai(checker):
    reply = checker(FakeAi(json.dumps({"readable": False}))).check_screenshots([b"a"])
    assert "doesn't look like a listing" in reply
    reply = checker(FakeAi(json.dumps(READING), keys=())).check_screenshots([b"a"])
    assert "08:00 UTC" in reply and "Type the deal" in reply
    reply = checker(FakeAi(None)).check_screenshots([b"a"])
    assert "Couldn't read the screenshots" in reply


# ── Telegram routing ───────────────────────────────────────────────────

def _update(message):
    return {"message": {"chat": {"id": 42}, "date": 1000, **message}}


def test_photos_go_to_the_screenshot_check():
    sent = []
    send = lambda text: sent.append(text) or True   # noqa: E731
    checked = []
    handle_update(_update(_photo(1)), None, send, "42", now=1000,
                  screenshots=lambda m: checked.append(m["message_id"]) or "verdict")
    assert checked == [1] and sent == ["verdict"]


def test_waiting_album_part_sends_nothing():
    sent = []
    assert not handle_update(_update(_photo(1, "g")), None, lambda t: sent.append(t), "42", now=1000,
                             screenshots=lambda m: None)
    assert sent == []


def test_failed_screenshot_check_still_answers():
    sent = []

    def boom(message):
        raise RuntimeError("x")

    handle_update(_update(_photo(1)), None, lambda t: sent.append(t) or True, "42", now=1000, screenshots=boom)
    assert "Something went wrong" in sent[0]


def test_strangers_screenshots_are_ignored():
    called = []
    update = {"message": {"chat": {"id": 99}, "date": 1000, **_photo(1)}}
    handle_update(update, None, lambda t: True, "42", now=1000, screenshots=called.append)
    assert called == []


# ── Fixes from the first real album ────────────────────────────────────

def test_album_parts_answer_only_when_newest():
    from src.screenshots import album_rows_if_last, store_album_part

    db = InboxDb()
    assert store_album_part(db, _photo(3814, "g"), "a")
    assert album_rows_if_last(db, "g", 3814) == [{"message_id": 3814, "file_id": "a", "caption": "",
                                                  "media_group_id": "g"}]
    assert store_album_part(db, _photo(3815, "g"), "b")
    assert album_rows_if_last(db, "g", 3814) is None
    assert [r["file_id"] for r in album_rows_if_last(db, "g", 3815)] == ["a", "b"]
    assert album_rows_if_last(db, "missing", 1) is None


@pytest.mark.parametrize("text", [
    "Proceed with extreme caution as this lists a futuristic or unreleased model name",
    "Listing claims a phone model (Galaxy S26) that may not exist yet or be a scam, given current release timelines",
    "The iPhone 17 does not exist",
    "This model hasn't been released",
])
def test_doubts_that_the_model_exists_are_dropped(text):
    from src.screenshots import drop_existence_doubts

    reading = drop_existence_doubts({"note": text, "red_flags": [text, "Payment by bank transfer only"],
                                     "check_before_buying": ["Check IMEI"]})
    assert reading["note"] is None
    assert reading["red_flags"] == ["Payment by bank transfer only"]
    assert reading["check_before_buying"] == ["Check IMEI"]


def test_real_warnings_survive():
    from src.screenshots import drop_existence_doubts

    flags = ["Box opened", "Seller won't meet in person", "Price far below market, possible scam"]
    assert drop_existence_doubts({"note": "Fine.", "red_flags": flags})["red_flags"] == flags


def _window(prices):
    from types import SimpleNamespace

    from src.baseline import MarketPrice
    return SimpleNamespace(min_listings=8, prices={k: MarketPrice(v, n, n, 0) for k, (v, n) in prices.items()})


def test_model_without_storage_is_priced_as_its_smallest_well_priced_tier():
    from src.deal_check import base_tier_key

    window = _window({
        "galaxy_s26#new": (770, 1), "galaxy_s26_256gb#new": (746, 43), "galaxy_s26_512gb#new": (798, 11),
        "galaxy_s26_128gb#new": (700, 2),                  # too few to price
        "galaxy_s26_fe_128gb#new": (531, 42),              # a different model
    })
    assert base_tier_key(window, "galaxy_s26", "new") == "galaxy_s26_256gb"
    assert base_tier_key(window, "galaxy_s26", "used") == ""
    assert base_tier_key(window, "galaxy_s26_512gb", "new") == ""     # storage given
    assert base_tier_key(_window({"ps5_slim#used": (380, 40)}), "ps5_slim", "used") == ""


def test_reply_says_which_storage_it_assumed(checker, monkeypatch):
    from src import deal_check

    monkeypatch.setattr(deal_check, "base_tier_key", lambda window, key, band: "iphone_15_pro_256gb")
    reading = {**READING, "device": "iPhone 15 Pro", "title": "iPhone 15 Pro"}
    reply = checker(FakeAi(json.dumps(reading))).check_screenshots([b"a"])
    assert "Storage not stated: priced as the 256GB model" in reply
    assert "iPhone 15 Pro 256GB" in reply
