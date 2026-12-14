"""Tests for the pre-AI classification and baseline robustness layers.

These guard the integrity of the funnel: if grouping or outlier rejection
regresses, the market baseline silently corrupts and every downstream decision
(and AI token) is wasted on the wrong listings.
"""

import pytest

from src.price_tracker import (
    PriceTracker, is_for_parts, condition_band, baseline_key, PRICED_BANDS,
)


@pytest.fixture
def tracker():
    # generate_product_key / static helpers never touch the DB.
    return PriceTracker.__new__(PriceTracker)


# ── Classification: variant precedence ────────────────────────────────────

@pytest.mark.parametrize("title,expected_key", [
    ("Sony PS5 PlayStation Portal Remote Player", "ps5_portal"),
    ("PS5 Console 825GB", "ps5_console_825gb"),
    ("PlayStation 5 Console 825GB", "ps5_console_825gb"),   # same bucket as "PS5"
    ("PlayStation 5 Slim Digital 1TB", "ps5_slim_1tb"),
    ("iPhone 13 Pro Max 256GB", "iphone_13_pro_max_256gb"),
    ("iPhone 14 128GB ottimo stato", "iphone_14_128gb"),
    ("Samsung Galaxy S9 64GB", "galaxy_s9_64gb"),           # single-digit model
    ("MacBook Air M2 256GB", "macbook_air_m2_256gb"),
    ("AirPods Pro 2 originali", "airpods_pro_2"),
])
def test_device_classification(tracker, title, expected_key):
    key, confidence = tracker.generate_product_key(title)
    assert key == expected_key
    assert confidence >= PriceTracker.MIN_CONFIDENCE


# ── Classification: accessory / bundle disambiguation ─────────────────────

def test_bundled_charger_stays_a_device(tracker):
    # "with charger" => the charger is an included extra, not the product.
    key, confidence = tracker.generate_product_key("MacBook Pro M1 13 con caricatore incluso")
    assert key == "macbook_pro_m1_13"
    assert confidence >= PriceTracker.MIN_CONFIDENCE


@pytest.mark.parametrize("title", [
    "Caricatore per MacBook Pro USB-C 96W",   # "per" => part FOR a device
    "Cover iPhone 13 Pro silicone",           # accessory leads the title
    "iPhone 13 schermo display ricambio",     # spare part
    "Ricambio batteria per iPhone 12",
])
def test_accessories_are_demoted(tracker, title):
    key, confidence = tracker.generate_product_key(title)
    assert key.endswith("_part")
    assert confidence < PriceTracker.MIN_CONFIDENCE


@pytest.mark.parametrize("title,expected_key", [
    # Switch 2 must NOT collapse into the original Switch bucket.
    ("Nintendo Switch 2", "switch_2"),
    ("Nintendo Switch 2 256GB", "switch_2_256gb"),
    ("Nintendo Switch", "switch"),
    ("Nintendo Switch OLED", "switch_oled"),
    # iPhone Air (no number) unifies with "iPhone 17 Air"; both distinct from 17.
    ("iPhone Air 256GB", "iphone_air_256gb"),
    ("iPhone 17 Air 256GB", "iphone_air_256gb"),
    ("iPhone 17 256GB", "iphone_17_256gb"),
    # Budget "e" models split from the base.
    ("iPhone 17e 128GB", "iphone_17_e_128gb"),
    ("iPhone 16e", "iphone_16_e"),
    # Galaxy Edge is its own (pricier) model.
    ("Samsung Galaxy S25 Edge 256GB", "galaxy_s25_edge_256gb"),
    ("Samsung Galaxy S25 256GB", "galaxy_s25_256gb"),
    # MacBook/iPad: chip captured regardless of word order, plus screen size.
    ("MacBook Air 15 M4 256GB", "macbook_air_m4_15_256gb"),
    ("MacBook Air 13 M4 256GB", "macbook_air_m4_13_256gb"),
    ("MacBook Pro 16 M4 Pro", "macbook_pro_m4_pro_16"),
    ("iPad Pro 13 M4 256GB", "ipad_pro_m4_13_256gb"),
    ("iPad Pro 11 M4 256GB", "ipad_pro_m4_11_256gb"),
    ("iPad 11 128GB", "ipad_gen11_128gb"),
    # AirPods generations / ANC are different price tiers.
    ("AirPods Pro 3", "airpods_pro_3"),
    ("AirPods Pro 2", "airpods_pro_2"),
    ("AirPods 4 ANC", "airpods_4_anc"),
    ("AirPods 4", "airpods_4"),
    ("AirPods Max", "airpods_max"),
])
def test_variant_disambiguation(tracker, title, expected_key):
    key, confidence = tracker.generate_product_key(title)
    assert key == expected_key
    assert confidence >= PriceTracker.MIN_CONFIDENCE


@pytest.mark.parametrize("title,expected_key", [
    # RAM is listed before storage — the SSD must win, not the RAM.
    ('Apple MacBook Pro A2442 14,2" M1 PRO 16GB 512GB', "macbook_pro_m1_pro_14_512gb"),
    ("MacBook Air M2 8GB 256GB", "macbook_air_m2_256gb"),
    ("iPad Pro 11 M4 8GB 256GB", "ipad_pro_m4_11_256gb"),
    # TB beats GB even though its number is smaller.
    ("MacBook Pro 14 M1 Pro 16GB 1TB", "macbook_pro_m1_pro_14_1tb"),
    # Phones list RAM too.
    ("iPhone 14 6GB RAM 128GB", "iphone_14_128gb"),
    ("Samsung Galaxy S25 12GB 256GB", "galaxy_s25_256gb"),
])
def test_storage_prefers_largest_not_first(tracker, title, expected_key):
    assert tracker.generate_product_key(title)[0] == expected_key


def test_ram_only_computer_title_gets_no_storage_tier(tracker):
    # No SSD in the title: better to omit the tier than record 16GB of RAM as
    # storage, which would strand the listing in a bucket of its own.
    assert tracker.generate_product_key("MacBook Pro M1 Pro 16GB")[0] == "macbook_pro_m1_pro"


def test_ram_differences_do_not_fragment_a_bucket(tracker):
    a, _ = tracker.generate_product_key("MacBook Pro 14 M1 Pro 16GB 1TB")
    b, _ = tracker.generate_product_key("MacBook Pro 14 M1 Pro 32GB 1TB")
    assert a == b == "macbook_pro_m1_pro_14_1tb"


def test_macbook_chip_not_dropped_when_size_precedes_it(tracker):
    # The core bug: M-chip was silently lost when size came before it, so M1
    # and M4 collapsed into one bucket. They must now be distinct.
    air_m1, _ = tracker.generate_product_key("MacBook Air 13 M1 256GB")
    air_m4, _ = tracker.generate_product_key("MacBook Air 13 M4 256GB")
    assert air_m1 == "macbook_air_m1_13_256gb"
    assert air_m4 == "macbook_air_m4_13_256gb"
    assert air_m1 != air_m4


@pytest.mark.parametrize("title,is_multi", [
    ("Samsung Galaxy A27 256GB 8GB 5G A26 128GB", True),   # two A-models
    ("Samsung Galaxy S24 / S23 Ultra", True),
    ("iPhone 13 iPhone 14 iPhone 15 lotto", True),
    ("Samsung Galaxy S25 Ultra 256GB", False),
    ("iPhone 15 Pro Max 256GB", False),
])
def test_multi_model_listings_lose_confidence(tracker, title, is_multi):
    # The quoted price belongs to the cheapest model, so such a listing must
    # never be trusted as a single product.
    key, confidence = tracker.generate_product_key(title)
    assert (confidence < PriceTracker.MIN_CONFIDENCE) is is_multi
    assert key.endswith("_multi") is is_multi


@pytest.mark.parametrize("title,expected_key", [
    ("Samsung Galaxy Tab S11 Ultra 512GB", "galaxy_tab_s11_ultra_512gb"),
    ("Samsung Galaxy Tab S10 FE 128GB", "galaxy_tab_s10_fe_128gb"),
    ("Samsung Galaxy Tab S9 8GB 256GB", "galaxy_tab_s9_256gb"),   # RAM ignored
    ("Xiaomi Pad 7 Pro 256GB", "xiaomi_pad_7_pro_256gb"),
    ("Xiaomi Pad mini 256GB", "xiaomi_pad_mini_256gb"),
    ("Mi Pad 6 128GB", "xiaomi_pad_6_128gb"),
    ("Redmi Pad 2 Pro 256GB", "redmi_pad_2_pro_256gb"),
    ("Redmi Pad SE 128GB", "redmi_pad_se_128gb"),
])
def test_android_tablet_classification(tracker, title, expected_key):
    key, confidence = tracker.generate_product_key(title)
    assert key == expected_key
    assert confidence >= PriceTracker.MIN_CONFIDENCE


def test_tablet_never_collapses_into_its_phone_family(tracker):
    # "Galaxy Tab S9" contains "Galaxy" and "S9"; without the tablet anchor
    # taking precedence, a ~EUR250 tablet would poison the S9 handset baseline.
    tab, _ = tracker.generate_product_key("Samsung Galaxy Tab S9 256GB")
    phone, _ = tracker.generate_product_key("Samsung Galaxy S9 64GB")
    assert tab == "galaxy_tab_s9_256gb"
    assert phone == "galaxy_s9_64gb"
    assert tab != phone


def test_unparseable_falls_back_to_epid(tracker):
    assert tracker.generate_product_key("Strange unparseable thing") == ("", 0.0)
    assert tracker.generate_product_key("Strange unparseable thing", epid="123456") == ("epid_123456", 0.9)


# ── for-parts detection ───────────────────────────────────────────────────

@pytest.mark.parametrize("listing,expected_band", [
    ({"condition_id": "1000"}, "new"),
    ({"condition_id": "3000"}, "used"),
    ({"condition_id": "2000"}, "refurb"),
    ({"condition_id": "7000"}, "parts"),
    ({"condition": "Nuovo (altro)"}, "new"),
    ({"condition": "Ricondizionato"}, "refurb"),
    ({"condition": "Usato"}, "used"),
])
def test_condition_band(listing, expected_band):
    assert condition_band(listing) == expected_band


def test_refurb_is_excluded_from_priced_bands():
    # Sealed/new stays a tradeable band; refurb and parts never get a baseline.
    assert "new" in PRICED_BANDS and "used" in PRICED_BANDS
    assert "refurb" not in PRICED_BANDS
    assert "parts" not in PRICED_BANDS


def test_baseline_key_separates_new_from_used():
    assert baseline_key("iphone_15", "new") != baseline_key("iphone_15", "used")


@pytest.mark.parametrize("listing,expected", [
    ({"condition_id": "7000"}, True),
    ({"condition": "For parts or not working"}, True),
    ({"condition": "Usato - per ricambi"}, True),
    ({"condition": "Used"}, False),
    ({}, False),
])
def test_is_for_parts(listing, expected):
    assert is_for_parts(listing) is expected


# ── Statistical outlier rejection ─────────────────────────────────────────

def test_iqr_drops_part_and_bundle():
    # €150 part and €900 bundle around a cluster of ~€400 consoles.
    kept = PriceTracker._reject_outliers([150, 380, 390, 400, 410, 420, 900])
    assert 150 not in kept and 900 not in kept
    assert set(kept) == {380, 390, 400, 410, 420}


def test_iqr_noop_on_small_samples():
    assert PriceTracker._reject_outliers([100, 900]) == [100, 900]


def test_percentile_is_below_median_for_skewed_asking_prices():
    # Right-skewed asking prices: the 35th percentile must sit below the median,
    # pulling the baseline toward what you'd actually pay.
    prices = [400, 420, 430, 450, 600, 650]
    p35 = PriceTracker._percentile(prices, 35)
    median = PriceTracker._percentile(prices, 50)
    assert p35 < median
    assert PriceTracker._percentile([500], 35) == 500
    assert PriceTracker._percentile([], 35) is None


# ── ePID purity guard ─────────────────────────────────────────────────────

def test_epid_guard_drops_minority_catalog_product():
    # Four "console" ePIDs around €400, one Portal ePID at €190 mis-bucketed here.
    pairs = [
        (400, "ep_console"), (410, "ep_console"),
        (395, "ep_console"), (405, "ep_console"),
        (190, "ep_portal"),
    ]
    prices = PriceTracker._purge_minority_epids(pairs)
    assert 190 not in prices
    assert sorted(prices) == [395, 400, 405, 410]


def test_epid_guard_keeps_unidentified_listings():
    pairs = [
        (400, "ep_console"), (410, "ep_console"),
        (395, "ep_console"), (405, "ep_console"),
        (402, ""),  # no catalog id -> benefit of the doubt
    ]
    prices = PriceTracker._purge_minority_epids(pairs)
    assert 402 in prices


class _StubDB:
    """Minimal DB stand-in: no history, swallows writes."""
    def save_price_point(self, *args):
        pass

    def get_price_history(self, key):
        return []


def test_live_auction_bid_never_enters_the_baseline():
    # A current bid is not a market price until the auction closes.
    tracker = PriceTracker(_StubDB(), "EBAY_IT")
    listings = [
        {"title": "iPhone 15 128GB", "condition_id": "3000", "total_price": p}
        for p in (500, 510, 495)
    ]
    listings.append({
        "title": "iPhone 15 128GB", "condition_id": "3000",
        "total_price": 50, "is_auction": True,
    })
    baselines = tracker.update_market_prices(listings)
    assert all(value > 400 for value in baselines.values())


def test_marketplace_gap_reports_cheaper_foreign_market():
    tracker = PriceTracker(_StubDB(), "EBAY_IT")
    listings = []
    for price in (520, 530, 510, 540):
        listings.append({"title": "iPhone 15 128GB", "condition_id": "3000",
                         "total_price": price, "marketplace": "EBAY_IT"})
    for price in (430, 440, 425, 445):
        listings.append({"title": "iPhone 15 128GB", "condition_id": "3000",
                         "total_price": price, "marketplace": "EBAY_DE"})

    gaps = tracker.find_marketplace_gaps(listings)
    assert len(gaps) == 1
    assert gaps[0]["cheapest_market"] == "EBAY_DE"
    assert gaps[0]["gap_pct"] > 10


def test_marketplace_gap_ignores_single_market_products():
    tracker = PriceTracker(_StubDB(), "EBAY_IT")
    listings = [
        {"title": "iPhone 15 128GB", "condition_id": "3000",
         "total_price": p, "marketplace": "EBAY_IT"}
        for p in (500, 510, 495, 505)
    ]
    assert tracker.find_marketplace_gaps(listings) == []


def test_epid_guard_inactive_without_clear_majority():
    # No dominant catalog product => guard must not touch the data.
    pairs = [(400, "a"), (410, "b"), (395, "c"), (405, "d")]
    assert sorted(PriceTracker._purge_minority_epids(pairs)) == [395, 400, 405, 410]


# ── iPad generations and the 2024+ filter ──────────────────────────────

@pytest.mark.parametrize("title,expected_key", [
    ("Apple iPad Air 6. Generation 11 Zoll 128GB", "ipad_air_m2_11_128gb"),
    ("iPad Air 5 64GB WiFi", "ipad_air_m1_64gb"),
    ("iPad Air 11 M2 128GB", "ipad_air_m2_11_128gb"),
    ("iPad Air (2025) 13 256GB", "ipad_air_m3_13_256gb"),
    ("iPad Air 11 128GB", "ipad_air_11_128gb"),            # 11 is the size: generation unknown
    ("iPad Pro (2024) 11 256GB", "ipad_pro_m4_11_256gb"),
    ("iPad mini 7 128GB", "ipad_mini_gen7_128gb"),
    ("iPad mini A17 Pro 128GB", "ipad_mini_gen7_128gb"),
    ("iPad mini 6. Generazione 64GB", "ipad_mini_gen6_64gb"),
    ("iPad mini 64GB", "ipad_mini_64gb"),
    ("iPad A16 128GB", "ipad_gen11_128gb"),
    ("Apple iPad 10. Generation 64GB", "ipad_gen10_64gb"),
    ("iPad (2025) 128GB", "ipad_gen11_128gb"),
    ("Apple MacBook Neo 13\" 2026 A18 Pro/8/512GB", "macbook_neo_13_512gb"),
    ("iPad 64GB comprato nel 2025", "ipad_64gb"),          # a purchase year isn't the model's
])
def test_ipad_generation_keys(tracker, title, expected_key):
    assert tracker.generate_product_key(title)[0] == expected_key


def _excluded(key):
    import re

    import yaml
    with open("config/settings.yaml", encoding="utf-8") as f:
        patterns = yaml.safe_load(f)["scanning"]["excluded_product_patterns"]
    return any(re.search(p, key, re.IGNORECASE) for p in patterns)


@pytest.mark.parametrize("key", [
    "ipad_pro_m4_11_256gb", "ipad_pro_m5_13_512gb", "ipad_air_m2_11_128gb", "ipad_air_m3_13",
    "ipad_air_m4_11_256gb", "ipad_mini_gen7_128gb", "ipad_mini_gen8", "ipad_gen11_128gb",
    "macbook_air_m3_13_256gb", "macbook_air_m4_15_512gb", "macbook_air_m5", "macbook_pro_m4_pro_16",
    "macbook_pro_m5_14_1tb", "macbook_pro_m5_max_16", "macbook_neo_13_512gb",
])
def test_2024_and_later_pass(key):
    assert not _excluded(key)


@pytest.mark.parametrize("key", [
    "ipad_pro_m2_11_256gb", "ipad_pro_m1_13", "ipad_pro_11_256gb", "ipad_air_m1_64gb", "ipad_air_11_128gb",
    "ipad_air_a14_64gb", "ipad_mini_gen6_64gb", "ipad_mini_64gb", "ipad_gen10_64gb", "ipad_gen9", "ipad_64gb",
    "macbook_air_m2_256gb", "macbook_air_m1_13", "macbook_air_256gb", "macbook_pro_m3_pro_14",
    "macbook_pro_m1_pro_14_512gb", "macbook_pro_16", "macbook_256gb",
])
def test_older_or_undated_are_left_out(key):
    assert _excluded(key)


def test_other_products_are_untouched():
    assert not _excluded("iphone_15_pro_256gb")
    assert not _excluded("galaxy_tab_s10_256gb")


# ── Gaming laptops ─────────────────────────────────────────────────────

@pytest.mark.parametrize("title,expected_key", [
    # Real titles from eBay.it / .de / .fr
    ('Acer Nitro V 16 16" Ryzen 7 8845HS 16GB RTX 4060 Windows 11 Nero', "laptop_rtx4060_cpuok_ram16"),
    ("ASUS ROG STRIX G17 – Ryzen 9 – RTX 4060 – 32 GB RAM – 1 TB SSD – 17,3” FHD", "laptop_rtx4060_cpuok_ram32"),
    ('MSI Creator Z16 HX 16" Core i7-13700HX RTX 4060 32GB/2TB W11 Laptop (U) (W)', "laptop_rtx4060_cpuok_ram32"),
    ('Laptop Asus TUF Gaming F15 15.6" Core i7-13620H RTX 4060 16GB/1TB Win11', "laptop_rtx4060_cpuok_ram16"),
    ('MSI Katana 17 i7-13620H 32GB DDR5 1TB SSD RTX 4060 17,3" 144Hz Tastiera AZERTY', "laptop_rtx4060_cpuok_ram32"),
    ("Dell G15 5530 Gaming Laptop // i7-13650HX, RTX 4060, 16 GB RAM, 1 TB SSD", "laptop_rtx4060_cpuok_ram16"),
    ('MSI Thin A15 B7VF 15,6" Ryzen 7 7735HS 32GB RTX 4060 SSD 1TB Win 11', "laptop_rtx4060_cpuok_ram32"),
    ("HP VICTUS 16 pollici 144Hz RTX4060 8GB GAMING Bang Olufsen 13 GEN i5 NVMe Win", "laptop_rtx4060_cpuok"),
    ("Lenovo LOQ 15 Core 5 210H RTX 5050 16GB 512GB", "laptop_rtx5050_cpuok_ram16"),
    ("ASUS TUF A16 Ryzen AI 7 350 RTX 5060 32GB 1TB", "laptop_rtx5060_cpuok_ram32"),
    ("Lenovo Legion 5 Intel Core Ultra 7 155H RTX 4050 16GB", "laptop_rtx4050_cpuok_ram16"),
    ("MSI GF63 i7-10750H RTX 4050 16GB", "laptop_rtx4050_cpuold_ram16"),         # 10th gen
    ("ASUS TUF Ryzen 7 5800H RTX 4060 16GB", "laptop_rtx4060_cpuold_ram16"),     # Ryzen 5000
    ("Acer Aspire i3-1315U 8GB RAM RTX 2050", "laptop_rtx2050_cpuold_ram8"),
    ("MSI NVIDIA RTX 4060 Ti VENTUS 3X 16G OC 16GB PCI Express", "laptop_rtx4060ti_ram16"),
    ("Lenovo Legion RTX 4060 notebook", "laptop_rtx4060"),
])
def test_gaming_laptop_keys(tracker, title, expected_key):
    key, confidence = tracker.generate_product_key(title)
    assert key == expected_key
    assert confidence >= PriceTracker.MIN_CONFIDENCE


@pytest.mark.parametrize("title", [
    "CPU portatile GPU FAN per Gigabyte G6X (2024) G6X 9KG 9MG 2024 RTX4060 DC 5V 0.8A",
    "PC Desktop Dell G5 5000 i7 RTX 4060",
    "Gigabyte scheda video RTX 4060 Eagle",
])
def test_laptop_parts_and_desktops_are_not_laptops(tracker, title):
    assert tracker.generate_product_key(title)[0] == ""


@pytest.mark.parametrize("key,passes", [
    ("laptop_rtx4060_cpuok_ram16", True), ("laptop_rtx5060_cpuok_ram32", True),
    ("laptop_rtx4050_cpuok_ram16", True), ("laptop_rtx5050_cpuok_ram32", True),
    ("laptop_rtx4070_cpuok_ram16", False), ("laptop_rtx3060_cpuok_ram16", False),
    ("laptop_rtx4060ti_cpuok_ram16", False), ("laptop_rtx4060_cpuold_ram16", False),
    ("laptop_rtx4060_cpuok_ram8", False), ("laptop_rtx4060_cpuok", False), ("laptop_rtx4060_ram16", False),
])
def test_only_wanted_laptops_pass(key, passes):
    assert _excluded(key) is not passes
