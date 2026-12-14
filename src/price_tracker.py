"""Market price tracking — maintains robust baselines and classifies listings.

The market baseline is computed *before* any AI is involved, so the integrity of
the funnel depends entirely on this module:

    1. Classify each listing into a product bucket (epid → regex precedence).
    2. Drop "for parts / not working" units so junk can't poison the baseline.
    3. Reject statistical outliers (IQR) inside each bucket.
    4. Blend the current robust median with recent history for a stable baseline.
"""

import logging
import math
import re
import statistics
from collections import Counter
from typing import Optional, Tuple

from src.db import Database

logger = logging.getLogger(__name__)

# ── Family anchors (ordered; first hit wins) ─────────────────────────────
# Detection is split from key-building: each family applies its own variant /
# chip / screen-size logic in the dedicated _*_key builders below, because a
# single regex can't robustly handle e.g. "iPhone Air", "MacBook 15 M4", or
# "Switch 2" where the price-defining token sits anywhere in the title.
FAMILY_ANCHORS = [
    # A laptop's GPU is its price driver; it goes first so a "Galaxy Book" with
    # an RTX GPU isn't read as a Galaxy phone.
    ("laptop", re.compile(r"\brtx\s*-?\s*\d{4}\b", re.IGNORECASE)),
    ("iphone", re.compile(r"\biphone\b", re.IGNORECASE)),
    # Tablets must be anchored before their phone family, otherwise
    # "Galaxy Tab S9" matches the phone pattern and a €250 tablet lands in the
    # Galaxy S9 handset bucket.
    ("galaxy_tab", re.compile(r"\bgalaxy\s*tab\b", re.IGNORECASE)),
    ("redmi_pad", re.compile(r"\bredmi\s*pad\b", re.IGNORECASE)),
    ("xiaomi_pad", re.compile(r"\b(?:xiaomi|mi)\s*pad\b", re.IGNORECASE)),
    ("galaxy", re.compile(r"\bgalaxy\b", re.IGNORECASE)),
    ("macbook", re.compile(r"\bmacbook\b", re.IGNORECASE)),
    ("ipad", re.compile(r"\bipad\b", re.IGNORECASE)),
    ("ps5", re.compile(r"(?:\bps5\b|playstation\s*5)", re.IGNORECASE)),
    ("xbox", re.compile(r"xbox\s*series", re.IGNORECASE)),
    ("switch", re.compile(r"\bswitch\b", re.IGNORECASE)),
    ("airpods", re.compile(r"\bairpods\b", re.IGNORECASE)),
]

# Apple-silicon chip — the #1 MacBook/iPad price driver. Extracted globally
# from the whole title because sellers put it before OR after the screen size.
CHIP_PATTERN = re.compile(r"\bm([1-5])(?:\s*(pro|max|ultra))?\b", re.IGNORECASE)

# Screen sizes, normalised (Apple rebranded 10.9"->11", 12.9"->13"). The
# negative lookahead stops "16 GB" of RAM/storage being read as a 16" screen.
MAC_SIZE_PATTERN = re.compile(r"\b(13|14|15|16)\b(?!\s*(?:gb|tb))", re.IGNORECASE)
IPAD_SIZE_13 = re.compile(r"\b(?:12\.9|13)\b(?!\s*(?:gb|tb))", re.IGNORECASE)
# iPad titles often name a generation or year instead of the chip. These map
# them onto the key the chip would give, so "iPad Air 6" and "iPad Air M2" share
# a price bucket and the excluded_product_patterns can tell old from new.
IPAD_GEN_RE = re.compile(
    r"\b(\d{1,2})\s*(?:\.|ª|°|th|nd|rd|st|a|e)?\s*(?:gen\w*|génération)", re.IGNORECASE)
IPAD_AIR_GEN_CHIP = {4: "a14", 5: "m1", 6: "m2", 7: "m3", 8: "m4"}
IPAD_AIR_YEAR_GEN = {2020: 4, 2022: 5, 2024: 6, 2025: 7, 2026: 8}
IPAD_PRO_YEAR_CHIP = {2021: "m1", 2022: "m2", 2024: "m4", 2025: "m5"}
IPAD_MINI_CHIP_GEN = {"a15": 6, "a17": 7, "a20": 8}
IPAD_MINI_YEAR_GEN = {2019: 5, 2021: 6, 2024: 7}
IPAD_CHIP_GEN = {"a13": 9, "a14": 10, "a16": 11}
IPAD_YEAR_GEN = {2021: 9, 2022: 10, 2025: 11}
IPAD_SIZE_11 = re.compile(r"\b(?:10\.9|11)\b(?!\s*(?:gb|tb))", re.IGNORECASE)

# Gaming laptops. Titles carry the specs; eBay's own spec fields are mostly
# blank. Keys are laptop_rtx<gpu>_<cpu>_<ram>, priced by GPU and RAM: the CPU
# part only says whether it passes, so price groups fill up faster.
LAPTOP_GPU_RE = re.compile(r"\brtx\s*-?\s*(\d{4})(\s*(?:ti|super)\b)?", re.IGNORECASE)
# Parts and desktops that mention a laptop GPU.
LAPTOP_JUNK_RE = re.compile(
    r"\b(?:ventol\w*|fan|lüfter|cooler|dissipatore|scheda\s*madre|motherboard|mainboard|"
    r"scheda\s*video|grafikkarte|carte\s*graphique|graphics\s*card|desktop|tower|pc\s*fisso)\b",
    re.IGNORECASE,
)
# Intel Core Ultra and Core 5/7 (2024+), Intel Core i-series, AMD Ryzen.
LAPTOP_CPU_ULTRA_RE = re.compile(r"\bultra\s*([3579])\b", re.IGNORECASE)
LAPTOP_CPU_CORE_N_RE = re.compile(r"\bcore\s*([3579])\s*\d{3}h", re.IGNORECASE)
LAPTOP_CPU_INTEL_RE = re.compile(r"\bi([3579])(?:\s*-\s*|\s+)?(\d{4,5})?", re.IGNORECASE)
LAPTOP_CPU_RYZEN_RE = re.compile(
    r"\b(?:ryzen\s*(?:ai\s*)?|r)([3579])\b(?:[\s-]*(?:pro\s*)?(?:hx\s*)?(\d{3,4}))?", re.IGNORECASE)
LAPTOP_GEN_RE = re.compile(r"\b(\d{1,2})\s*(?:th|ª|°|a|\.)?\s*(?:gen\w*|génération)", re.IGNORECASE)
# RAM, not storage or the GPU's own memory (6-8 GB on these laptop GPUs, so a
# bigger figure right after the GPU is the laptop's RAM).
LAPTOP_RAM_EXPLICIT_RE = re.compile(r"\b(\d{1,2})\s*gb\s*(?:di\s*)?(?:ram|ddr\d?|memoria|arbeitsspeicher)",
                                    re.IGNORECASE)
LAPTOP_VRAM_RE = re.compile(
    r"rtx\s*-?\s*\d{4}\s*(?:ti|super)?\s*\(?\s*[468]\s*gb\)?|\b\d{1,2}\s*gb\s*(?:gddr\w*|vram)", re.IGNORECASE)
LAPTOP_RAM_SIZES = (8, 12, 16, 24, 32, 48, 64)

# Accessory / spare-part nouns. Presence alone is NOT enough — see
# _is_accessory_listing for the position/context logic that avoids nuking
# legitimate bundles like "MacBook Pro M1 with charger".
ACCESSORY_KEYWORDS = re.compile(
    r"(charger|caricabatterie|caricatore|alimentatore|cable|cavo|screen|schermo|"
    r"display|lcd|vetro|glass|battery|batteria|motherboard|scheda|case|cover|"
    r"box|scatola|empty|vuota|vuoto|parts|ricambi|ricambio|adapter|adattatore|"
    r"disc\s*drive|disk\s*drive|disc\s*reader|lettore\s*dischi|lettore\s*ottico)",
    re.IGNORECASE,
)

# A bundle word *before* the accessory noun => the accessory is an included
# extra, not the product itself ("MacBook ... with charger").
BUNDLE_CONTEXT = re.compile(r"(\bwith\b|\bcon\b|inclus|compres|completo\s+di|\+)", re.IGNORECASE)

# A "for / replacement" word => the listing is a part FOR a device, not the
# device ("ricambio per iPhone 13", "replacement screen for ...").
FOR_CONTEXT = re.compile(r"(ricambio|ricambi|replacement|compatibile|compatible|\bper\b|\bfor\b)", re.IGNORECASE)

# Storage size extraction. Titles routinely list RAM *before* storage
# ("MacBook Pro M1 Pro 16GB 512GB"), so every match is collected and the
# largest wins — RAM is always smaller than the SSD it ships with.
STORAGE_PATTERN = re.compile(r"(\d+)\s*(gb|tb)", re.IGNORECASE)

# Storage tiers devices are actually sold in (GB). Anything else in a title is
# RAM ("12 GB"), a typo ("265GB") or noise, and used to spawn phantom buckets
# like galaxy_s25_265gb with their own baselines. 8 GB is deliberately absent:
# on anything recent it is RAM.
STORAGE_TIERS_GB = (16, 32, 64, 128, 256, 512, 825, 1024, 2048, 4096, 8192)  # 825: PS5
# A typo this close to a real tier is snapped to it (126→128, 265→256,
# 1000→1 TB); further away, the figure is ignored.
STORAGE_SNAP_TOLERANCE = 0.05

# iPhone model numbers worth a bucket. Older handsets don't hold resale value
# worth tracking, and a stray figure must not become a model ("iPhone 5G").
IPHONE_MODEL_NUMBERS = range(6, 20)

# Smallest believable SSD on a Mac/iPad. A smaller figure in one of those
# titles is RAM, not storage, so it must not become the bucket's storage tier.
MIN_COMPUTER_STORAGE_GB = 64
# Families whose titles routinely quote RAM alongside storage.
COMPUTER_FAMILIES = ("macbook", "ipad", "galaxy_tab", "xiaomi_pad", "redmi_pad")

# eBay conditionId for "For parts or not working"
FOR_PARTS_CONDITION_ID = "7000"

# Condition bands we build baselines for. Sealed/new units are kept as their
# own tracked band (a sealed unit under retail is a genuine deal), but they are
# never mixed with used prices. Refurbished is excluded entirely — its pricing
# is a different market and it pollutes both bands.
PRICED_BANDS = ("new", "used")
EXCLUDED_BANDS = ("refurb", "parts")


def condition_band(listing: dict) -> str:
    """Collapse eBay's condition into a coarse band that drives resale value.

    Returns one of: 'new', 'refurb', 'used', 'parts'.
    """
    cid = str(listing.get("condition_id", "") or "")
    text = (listing.get("condition", "") or "").lower()

    by_id = {
        "1000": "new",
        "1500": "refurb", "2000": "refurb", "2010": "refurb",
        "2020": "refurb", "2030": "refurb", "2500": "refurb",
        "7000": "parts",
    }
    if cid in by_id:
        return by_id[cid]
    if any(s in text for s in ("rigenerat", "refurb", "ricondizionat", "open box")):
        return "refurb"
    if any(s in text for s in ("nuovo", "brand new", "sigillat", "new")):
        return "new"
    if any(s in text for s in ("ricambi", "parts", "non funzionante")):
        return "parts"
    return "used"


def baseline_key(product_key: str, band: str) -> str:
    """Composite bucket id so 'new' and 'used' never share a baseline."""
    return f"{product_key}#{band}"


def is_for_parts(listing: dict) -> bool:
    """True if eBay marks the listing as 'for parts / not working'.

    These units are real but priced like scrap, so they must never enter the
    market baseline nor be surfaced as deals.
    """
    if str(listing.get("condition_id", "") or "") == FOR_PARTS_CONDITION_ID:
        return True
    cond = (listing.get("condition", "") or "").lower()
    return any(s in cond for s in ("parts", "non funzionante", "ricambi", "not working"))


class PriceTracker:
    """Tracks market prices and classifies listings into product buckets."""

    # Confidence required for a listing to influence/consume a baseline.
    MIN_CONFIDENCE = 0.8
    # Robust current-run samples needed to trust a brand-new baseline.
    MIN_SAMPLES = 3
    # How many recent saved baselines to blend into the current one.
    HISTORY_WINDOW = 8
    # Asking prices are right-skewed (overpriced listings sit unsold), so the
    # median over-states the real market. A lower percentile approximates
    # "what you'd actually pay" much better. See the A57 reference-price note.
    BASELINE_PERCENTILE = 35

    def __init__(self, db: Database, marketplace_home: str = "EBAY_IT") -> None:
        """Initialize with database client and the home marketplace id."""
        self.db = db
        self.marketplace_home = marketplace_home

    # ── Baseline retrieval ────────────────────────────────────────────

    def get_market_price(self, product_key: str) -> Optional[float]:
        """Return the most recent stored median for a product, or None."""
        history = self.db.get_price_history(product_key)
        if not history:
            return None
        return float(history[0]["avg_price"])

    def calculate_discount(self, price: float, market_price: float) -> float:
        """Calculate discount percentage of price vs market baseline."""
        if market_price <= 0:
            return 0.0
        return round(((market_price - price) / market_price) * 100, 1)

    # ── Baseline computation ──────────────────────────────────────────

    @staticmethod
    def _reject_outliers(prices: list[float]) -> list[float]:
        """Drop prices outside the 1.5×IQR fence.

        This is the safety net that keeps the baseline honest even when title
        classification misfires: a single mis-bucketed €150 part or €900 bundle
        can no longer drag a €400 console median around.
        """
        if len(prices) < 4:
            return list(prices)
        ordered = sorted(prices)
        q1, _, q3 = statistics.quantiles(ordered, n=4)
        iqr = q3 - q1
        if iqr == 0:
            return ordered
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        kept = [p for p in ordered if low <= p <= high]
        return kept or ordered

    @staticmethod
    def _purge_minority_epids(pairs: list[tuple[float, str]]) -> list[float]:
        """Use eBay's catalog ePID to purge listings the regex mis-bucketed.

        ePID is eBay's own authoritative product identity, so it's the most
        reliable signal we have for free. Within a regex bucket, if the
        catalog-identified listings overwhelmingly point at one product, any
        listing carrying a *different* ePID is almost certainly a different
        product that the title regex grouped here by mistake (e.g. a Portal
        that slipped into the console bucket). We drop those.

        Listings without an ePID are kept — they get the benefit of the doubt
        and still have to survive the IQR filter downstream.
        """
        epids = [e for _, e in pairs if e]
        # Need a meaningful number of catalog-identified items to judge.
        if len(epids) < 4:
            return [p for p, _ in pairs]

        top_epid, top_count = Counter(epids).most_common(1)[0]
        # Only act when there is a clear dominant catalog product.
        if top_count / len(epids) < 0.5:
            return [p for p, _ in pairs]

        return [p for p, e in pairs if e == top_epid or not e]

    @staticmethod
    def _percentile(values: list[float], pct: float) -> Optional[float]:
        """Linear-interpolated percentile (pct in 0-100). None if empty."""
        if not values:
            return None
        s = sorted(values)
        if len(s) == 1:
            return float(s[0])
        rank = (len(s) - 1) * (pct / 100.0)
        lo, hi = math.floor(rank), math.ceil(rank)
        if lo == hi:
            return float(s[int(rank)])
        return float(s[lo] + (s[hi] - s[lo]) * (rank - lo))

    def update_market_prices(self, listings: list[dict]) -> dict[str, float]:
        """Compute and store robust baselines for the current scan, per condition.

        Buckets are keyed by ``product_key#band`` so sealed/new and used units
        never share a baseline (mixing them made used items look like deals and
        new items look overpriced). Refurbished is excluded outright.

        Pipeline per bucket: ePID purge → IQR outlier rejection → low percentile
        → persist → blend with recent history. Only buckets with enough support
        (current samples or prior history) are returned.
        """
        # bucket -> list of (price, epid)
        groups: dict[str, list[tuple[float, str]]] = {}

        for listing in listings:
            # An in-flight auction's current bid is not a market price — it only
            # becomes one at close — so auctions never shape the baseline.
            if listing.get("is_auction"):
                continue
            band = condition_band(listing)
            if band not in PRICED_BANDS:
                continue
            key, confidence = self.generate_product_key(
                listing.get("title", ""),
                listing.get("category", ""),
                listing.get("epid", ""),
                listing.get("condition_id", ""),
            )
            price = float(listing.get("total_price") or listing.get("price") or 0)
            if key and confidence >= self.MIN_CONFIDENCE and price > 0:
                epid = str(listing.get("epid", "") or "")
                groups.setdefault(baseline_key(key, band), []).append((price, epid))

        baselines: dict[str, float] = {}
        for key, pairs in groups.items():
            # Layer 1 (structured): purge catalog-confirmed wrong products.
            prices = self._purge_minority_epids(pairs)
            # Layer 2 (statistical): trim price outliers.
            robust = self._reject_outliers(prices)
            # Layer 3: lower percentile, not median, to counter asking-price skew.
            current_value = self._percentile(robust, self.BASELINE_PERCENTILE) if robust else None

            if current_value is not None:
                self.db.save_price_point(key, round(current_value, 2), len(robust))

            # Blend across recent runs (history already includes the point we
            # just saved) to smooth out thin, noisy single-scan samples.
            history = self.db.get_price_history(key)
            hist_points = [
                float(h["avg_price"]) for h in history[: self.HISTORY_WINDOW]
                if h.get("avg_price") is not None
            ]
            pool = hist_points or ([current_value] if current_value is not None else [])
            if not pool:
                continue
            baseline = statistics.median(pool)

            enough_now = len(robust) >= self.MIN_SAMPLES
            enough_history = len(hist_points) >= 2
            if enough_now or enough_history:
                baselines[key] = round(baseline, 2)
            else:
                logger.debug(
                    "Skipping %s baseline: thin support (n=%d, history=%d)",
                    key, len(robust), len(hist_points),
                )

        logger.info("Computed robust baselines for %d products", len(baselines))
        return baselines

    def find_marketplace_gaps(
        self, listings: list[dict], min_samples: int = 3, min_gap_pct: float = 10.0
    ) -> list[dict]:
        """Find products that are systematically cheaper on another eBay site.

        A single cheap listing is a deal; a whole marketplace pricing a product
        lower is a standing arbitrage route, which is far more durable. Only
        buckets with real sample counts on both sides are compared, and prices
        are totals so cross-border shipping is already accounted for.
        """
        home = self.marketplace_home
        # (product_key, band, marketplace) -> prices
        groups: dict[tuple[str, str, str], list[float]] = {}
        for it in listings:
            if it.get("is_auction"):
                continue
            band = condition_band(it)
            if band not in PRICED_BANDS:
                continue
            key, conf = self.generate_product_key(
                it.get("title", ""), it.get("category", ""),
                it.get("epid", ""), it.get("condition_id", ""),
            )
            price = float(it.get("total_price") or it.get("price") or 0)
            if not key or conf < self.MIN_CONFIDENCE or price <= 0:
                continue
            groups.setdefault((key, band, it.get("marketplace") or home), []).append(price)

        # Collapse to a robust price per (product, band, marketplace).
        priced: dict[tuple[str, str], dict[str, float]] = {}
        for (key, band, market), prices in groups.items():
            if len(prices) < min_samples:
                continue
            value = self._percentile(self._reject_outliers(prices), self.BASELINE_PERCENTILE)
            if value:
                priced.setdefault((key, band), {})[market] = round(value, 2)

        gaps = []
        for (key, band), by_market in priced.items():
            if home not in by_market or len(by_market) < 2:
                continue
            home_price = by_market[home]
            cheapest_market = min(by_market, key=by_market.get)
            cheapest = by_market[cheapest_market]
            if cheapest_market == home or cheapest <= 0:
                continue
            gap_pct = (home_price - cheapest) / home_price * 100
            if gap_pct >= min_gap_pct:
                gaps.append({
                    "product_key": key,
                    "condition_band": band,
                    "home_price": home_price,
                    "cheapest_market": cheapest_market,
                    "cheapest_price": cheapest,
                    "gap_pct": round(gap_pct, 1),
                })

        gaps.sort(key=lambda g: g["gap_pct"], reverse=True)
        return gaps

    # ── Classification ────────────────────────────────────────────────

    def _is_accessory_listing(
        self, title_lower: str, fam_start: int, variant_suffix: str
    ) -> Tuple[bool, bool]:
        """Decide whether a listing is really a part/accessory, not the device.

        Returns (is_part, is_recognized_variant).

        Rules (in order):
            • Recognized accessory *variants* (ps5_controller, ps5_portal) are
              legitimate, well-defined product buckets — keep them.
            • Accessory noun that LEADS the title → it's the product ("Cover iPhone 13").
            • "ricambio per / replacement for" context → spare part.
            • Accessory noun introduced by a bundle word ("...with charger") →
              an included extra, the device is still the product.
            • Otherwise an accessory noun trailing the device with no bundle
              word ("iPhone 13 schermo") → spare part.
        """
        acc = ACCESSORY_KEYWORDS.search(title_lower)
        if not acc:
            return False, False

        if variant_suffix in ("_controller", "_portal"):
            return False, True

        acc_pos = acc.start()
        if acc_pos < fam_start:
            return True, False
        if FOR_CONTEXT.search(title_lower):
            return True, False
        if BUNDLE_CONTEXT.search(title_lower[:acc_pos]):
            return False, False
        return True, False

    def generate_product_key(
        self,
        title: str,
        category: str = "",
        epid: str = "",
        condition_id: str = "",
    ) -> Tuple[str, float]:
        """Classify a listing into a product bucket with a confidence score.

        Grouping precedence:
            1. eBay regex family + variant + storage (human-readable, stable).
            2. eBay catalog ePID as a fallback when the title can't be parsed —
               it's eBay's own authoritative classification and is free.

        Returns (product_key, confidence 0.0-1.0).
        """
        t = title.lower().strip()

        family, fam_start = self._detect_family(t)
        if not family:
            if epid:
                return (f"epid_{epid}", 0.9)
            return ("", 0.0)

        core_key, variant_suffix = self._build_key(family, t)
        if not core_key:
            # Recognized the family but couldn't pin the model (e.g. "iPhone"
            # with no number). Fall back to eBay's catalog id if present.
            if epid:
                return (f"epid_{epid}", 0.9)
            return ("", 0.0)

        final_key = re.sub(r"_+", "_", core_key).strip("_")

        # ── Accessory / part disambiguation (position + context aware) ──
        is_part, recognized_variant = self._is_accessory_listing(
            t, fam_start, variant_suffix
        )
        # Laptop titles list "Display", "Schermo" and the like as specs, and
        # their parts are already screened out by _laptop_key.
        if family == "laptop":
            is_part = False
        # A title advertising several models can't be priced as one product.
        if self._is_multi_model(family, t):
            return final_key + "_multi", 0.3

        if recognized_variant:
            confidence = 0.97
        elif is_part:
            # Isolate spare parts in their own low-trust bucket so they neither
            # pollute the baseline nor get surfaced as "deals".
            final_key += "_part"
            confidence = 0.4
        else:
            confidence = 0.95

        return final_key, confidence

    # ── Family detection & key building ──────────────────────────────

    # Model tokens per family, used to spot titles advertising several models
    # at once ("Galaxy A27 256GB 8GB 5G A26 128GB"). The quoted price belongs to
    # the cheapest variant, so the listing must not be trusted as one product.
    MULTI_MODEL_PATTERNS = {
        "galaxy": re.compile(r"\b(s\d{1,2}|a\d{1,2}|note\s*\d{1,2})\b", re.IGNORECASE),
        "iphone": re.compile(r"\biphone\s*(\d{1,2})", re.IGNORECASE),
    }

    @classmethod
    def _is_multi_model(cls, family: str, t: str) -> bool:
        """True if the title names two or more distinct models of one family."""
        pattern = cls.MULTI_MODEL_PATTERNS.get(family)
        if not pattern:
            return False
        found = {
            re.sub(r"\s+", "", m).lower()
            for m in pattern.findall(t)
        }
        return len(found) > 1

    @staticmethod
    def _detect_family(t: str) -> Tuple[Optional[str], int]:
        for family, anchor in FAMILY_ANCHORS:
            m = anchor.search(t)
            if m:
                return family, m.start()
        return None, len(t)

    @staticmethod
    def _storage_suffix(t: str, family: Optional[str] = None) -> str:
        """Largest GB/TB figure in the title, normalised into a key suffix.

        Picking the largest (rather than the first) is what stops "16GB 512GB"
        being read as a 16 GB machine, which used to split one laptop across
        two buckets and halve each one's baseline sample count.
        """
        best: Optional[int] = None  # tier in GB
        for size, unit in STORAGE_PATTERN.findall(t):
            try:
                value = int(size)
            except ValueError:
                continue
            in_gb = value * 1024 if unit.lower() == "tb" else value
            tier = PriceTracker._snap_storage(in_gb)
            if tier is not None and (best is None or tier > best):
                best = tier

        if best is None:
            return ""
        # On a computer, a figure this small is RAM — better no storage tier
        # than a wrong one.
        if family in COMPUTER_FAMILIES and best < MIN_COMPUTER_STORAGE_GB:
            return ""
        return f"_{best // 1024}tb" if best >= 1024 else f"_{best}gb"

    @staticmethod
    def _snap_storage(in_gb: int) -> Optional[int]:
        """The real storage tier a title figure denotes, or None if it isn't one."""
        if in_gb <= 0:
            return None
        nearest = min(STORAGE_TIERS_GB, key=lambda tier: abs(tier - in_gb))
        if abs(nearest - in_gb) / nearest <= STORAGE_SNAP_TOLERANCE:
            return nearest
        return None

    @staticmethod
    def _chip_suffix(t: str) -> str:
        m = CHIP_PATTERN.search(t)
        if not m:
            return ""
        tier = m.group(2)
        return f"_m{m.group(1)}" + (f"_{tier.lower()}" if tier else "")

    def _build_key(self, family: str, t: str) -> Tuple[str, str]:
        """Return (core_key, recognized_variant).

        recognized_variant is only set to '_controller'/'_portal' so the
        accessory check treats those as legitimate product buckets; '' otherwise.
        """
        if family == "ps5":
            return self._ps5_key(t)
        if family == "switch":
            return self._switch_key(t)
        builders = {
            "laptop": self._laptop_key,
            "iphone": self._iphone_key,
            "galaxy": self._galaxy_key,
            "galaxy_tab": self._galaxy_tab_key,
            "xiaomi_pad": self._xiaomi_pad_key,
            "redmi_pad": self._redmi_pad_key,
            "macbook": self._mac_key,
            "ipad": self._ipad_key,
            "xbox": self._xbox_key,
            "airpods": self._airpods_key,
        }
        builder = builders.get(family)
        return (builder(t) if builder else ""), ""

    def _iphone_key(self, t: str) -> str:
        # "iPhone Air" is its own model (no number); unify "iPhone 17 Air" with it.
        if re.search(r"\bair\b", t):
            return "iphone_air" + self._storage_suffix(t)
        # The number must stand alone: "iPhone 256 GB" used to become model 25
        # and "iPhone 1TB" model 1.
        m = re.search(r"iphone\s*(\d{1,2})(?!\d)(?!\s*(?:gb|tb|go)\b)", t)
        if not m or int(m.group(1)) not in IPHONE_MODEL_NUMBERS:
            return ""
        num = m.group(1)
        base = f"iphone_{num}"
        if re.search(r"pro\s*max", t):
            base += "_pro_max"
        elif re.search(r"\bpro\b", t):
            base += "_pro"
        # "+" only means Plus right after the model number: in "6+128GB" it's
        # the RAM+storage spec.
        elif re.search(rf"\bplus\b|iphone\s*{num}\s*\+", t):
            base += "_plus"
        elif re.search(r"\bmini\b", t):
            base += "_mini"
        elif re.search(rf"\b{num}e\b", t):  # 16e / 17e budget models (attached 'e')
            base += "_e"
        return base + self._storage_suffix(t)

    def _galaxy_key(self, t: str) -> str:
        m = re.search(
            r"galaxy\s*(s\d{1,2}|a\d{1,2}|note\s*\d{1,2}|z\s*(?:fold|flip)\s*\d?)", t
        )
        if not m:
            return ""
        base = "galaxy_" + re.sub(r"\s+", "_", m.group(1).strip())
        if re.search(r"\bedge\b", t):
            base += "_edge"
        elif re.search(r"ultra", t):
            base += "_ultra"
        # "+" only means Plus right after the model ("S26+"); in "8+512GB" it's
        # the RAM+storage spec, which turned an S26 FE into an S26+.
        elif re.search(r"plus", t) or re.search(re.escape(m.group(1)) + r"\s*\+", t):
            base += "_plus"
        elif re.search(r"\bfe\b", t):
            base += "_fe"
        return base + self._storage_suffix(t)

    def _galaxy_tab_key(self, t: str) -> str:
        m = re.search(r"tab\s*(s\d{1,2}|a\d{1,2})", t)
        if not m:
            return ""
        base = "galaxy_tab_" + re.sub(r"\s+", "", m.group(1))
        if re.search(r"ultra", t):
            base += "_ultra"
        elif re.search(r"\bfe\b", t):
            base += "_fe"
        elif re.search(r"plus|\+", t):
            base += "_plus"
        elif re.search(r"lite", t):
            base += "_lite"
        return base + self._storage_suffix(t, "galaxy_tab")

    def _xiaomi_pad_key(self, t: str) -> str:
        if re.search(r"\bmini\b", t):
            return "xiaomi_pad_mini" + self._storage_suffix(t, "xiaomi_pad")
        m = re.search(r"pad\s*(\d{1,2})", t)
        if not m:
            return ""
        base = f"xiaomi_pad_{m.group(1)}"
        if re.search(r"\bpro\b", t):
            base += "_pro"
        elif re.search(r"\bmax\b", t):
            base += "_max"
        return base + self._storage_suffix(t, "xiaomi_pad")

    def _redmi_pad_key(self, t: str) -> str:
        m = re.search(r"redmi\s*pad\s*(\d{1,2})?", t)
        generation = m.group(1) if (m and m.group(1)) else ""
        base = "redmi_pad" + (f"_{generation}" if generation else "")
        if re.search(r"\bpro\b", t):
            base += "_pro"
        elif re.search(r"\bse\b", t):
            base += "_se"
        return base + self._storage_suffix(t, "redmi_pad")

    @staticmethod
    def _laptop_cpu(t: str) -> str:
        """'cpuok' for a good gaming CPU, 'cpuold' for a weak or old one, '' if unstated.

        Good: Intel Core i5/i7/i9 from the 12th generation, Core Ultra or Core
        5/7/9, AMD Ryzen 5/7/9 from the 6000 series. A CPU named without its
        generation passes: a laptop with an RTX 40/50 GPU has a recent one.
        """
        m = LAPTOP_CPU_ULTRA_RE.search(t) or LAPTOP_CPU_CORE_N_RE.search(t)
        if m:
            return "cpuold" if m.group(1) == "3" else "cpuok"
        m = LAPTOP_CPU_INTEL_RE.search(t)
        if m:
            if m.group(1) == "3":
                return "cpuold"
            number = m.group(2) or ""
            if len(number) == 5 or (len(number) == 4 and number.startswith("1")):
                gen = int(number[:2])
            elif len(number) == 4:
                gen = int(number[0])
            else:
                g = LAPTOP_GEN_RE.search(t)
                gen = int(g.group(1)) if g else None
            return "cpuold" if gen is not None and gen < 12 else "cpuok"
        m = LAPTOP_CPU_RYZEN_RE.search(t)
        if m:
            if m.group(1) == "3":
                return "cpuold"
            number = m.group(2) or ""
            # Four digits: the series (5800H is a 5000). Three: Ryzen AI 300, new.
            return "cpuold" if len(number) == 4 and int(number) < 6000 else "cpuok"
        return ""

    @staticmethod
    def _laptop_ram(t: str) -> str:
        """'ram16', 'ram32' (24 GB and up) or 'ram8' (under 16), '' if unstated."""
        m = LAPTOP_RAM_EXPLICIT_RE.search(t)
        sizes = [int(m.group(1))] if m else []
        if not sizes:
            rest = LAPTOP_VRAM_RE.sub(" ", t)
            sizes = [int(n) for n in re.findall(r"\b(\d{1,2})\s*gb\b", rest) if int(n) in LAPTOP_RAM_SIZES]
        if not sizes:
            return ""
        ram = max(sizes)
        return "ram32" if ram >= 24 else "ram16" if ram >= 16 else "ram8"

    def _laptop_key(self, t: str) -> str:
        if LAPTOP_JUNK_RE.search(t):
            return ""
        m = LAPTOP_GPU_RE.search(t)
        gpu = f"rtx{m.group(1)}" + ("ti" if m.group(2) else "")
        parts = [gpu, self._laptop_cpu(t), self._laptop_ram(t)]
        return "laptop_" + "_".join(p for p in parts if p)

    def _mac_key(self, t: str) -> str:
        # "Neo" is the 2026 entry MacBook (A18 Pro chip).
        m = re.search(r"macbook\s*(pro|air|neo)?", t)
        line = m.group(1) if (m and m.group(1)) else ""
        base = "macbook" + (f"_{line}" if line else "")
        size = MAC_SIZE_PATTERN.search(t)
        size_suffix = f"_{size.group(1)}" if size else ""
        return base + self._chip_suffix(t) + size_suffix + self._storage_suffix(t, "macbook")

    @staticmethod
    def _ipad_generation(t: str, line: str, years: dict[int, int]) -> Optional[int]:
        """A generation stated in an iPad title: "6. Generation", "Air 6", "(2024)"."""
        m = IPAD_GEN_RE.search(t)
        if m:
            return int(m.group(1))
        # A digit straight after the line name, not a screen size ("Air 11").
        m = re.search(rf"ipad\s*{line}\s*\(?([1-9])(?!\d|[.,]\d)", t) if line else None
        if m:
            return int(m.group(1))
        # A year only counts right after the name: elsewhere it can be when it was bought.
        m = re.search(rf"ipad\s*{line}\s*\(?(20\d\d)\)?", t)
        return years.get(int(m.group(1))) if m else None

    def _ipad_key(self, t: str) -> str:
        m = re.search(r"ipad\s*(pro|air|mini)?", t)
        line = m.group(1) if (m and m.group(1)) else ""
        extra = self._chip_suffix(t)
        if line == "air" and not extra:
            chip = IPAD_AIR_GEN_CHIP.get(self._ipad_generation(t, "air", IPAD_AIR_YEAR_GEN) or 0)
            extra = f"_{chip}" if chip else ""
        elif line == "pro" and not extra:
            y = re.search(r"ipad\s*pro\s*\(?(20\d\d)\)?", t)
            chip = IPAD_PRO_YEAR_CHIP.get(int(y.group(1))) if y else None
            extra = f"_{chip}" if chip else ""
        if line in ("pro", "air"):
            if IPAD_SIZE_13.search(t):
                extra += "_13"
            elif IPAD_SIZE_11.search(t):
                extra += "_11"
        elif line == "mini":
            chip = re.search(r"\b(a1[57]|a20)\b", t)
            gen = IPAD_MINI_CHIP_GEN[chip.group(1)] if chip else self._ipad_generation(t, "mini", IPAD_MINI_YEAR_GEN)
            if gen:
                extra += f"_gen{gen}"
        else:
            # Bare iPad: the generation number is the price differentiator.
            chip = re.search(r"\b(a1[346])\b", t)
            gm = re.search(r"ipad\s*(\d{1,2})(?!\d)", t)
            gen = (IPAD_CHIP_GEN[chip.group(1)] if chip
                   else int(gm.group(1)) if gm and int(gm.group(1)) < 20
                   else self._ipad_generation(t, "", IPAD_YEAR_GEN))
            if gen:
                extra += f"_gen{gen}"
        base = "ipad" + (f"_{line}" if line else "")
        return base + extra + self._storage_suffix(t, "ipad")

    def _ps5_key(self, t: str) -> Tuple[str, str]:
        if re.search(r"portal", t):
            variant, recognized = "_portal", "_portal"
        elif re.search(r"controller|dualsense", t):
            variant, recognized = "_controller", "_controller"
        elif re.search(r"\bpro\b", t):
            variant, recognized = "_pro", ""
        elif re.search(r"slim|digital", t):
            variant, recognized = "_slim", ""
        else:
            variant, recognized = "_console", ""
        return "ps5" + variant + self._storage_suffix(t), recognized

    def _xbox_key(self, t: str) -> str:
        m = re.search(r"xbox\s*series\s*(x|s)", t)
        if not m:
            return ""
        base = f"xbox_{m.group(1)}"
        if re.search(r"\bdigital\b", t):
            base += "_digital"
        return base + self._storage_suffix(t)

    def _switch_key(self, t: str) -> Tuple[str, str]:
        recognized = ""
        if re.search(r"switch\s*2\b", t):
            variant = "_2"
        elif re.search(r"oled", t):
            variant = "_oled"
        elif re.search(r"lite", t):
            variant = "_lite"
        elif re.search(r"joy-?con|controller", t):
            variant, recognized = "_controller", "_controller"
        else:
            variant = ""
        return "switch" + variant + self._storage_suffix(t), recognized

    def _airpods_key(self, t: str) -> str:
        if re.search(r"\bmax\b", t):
            return "airpods_max"
        if re.search(r"pro\s*3", t):
            return "airpods_pro_3"
        if re.search(r"pro\s*2", t):
            return "airpods_pro_2"
        if re.search(r"\bpro\b", t):
            return "airpods_pro"
        if re.search(r"\b4\b", t):
            anc = "_anc" if re.search(r"anc|noise|cancellaz|cancelling|riduzione", t) else ""
            return "airpods_4" + anc
        if re.search(r"\b3\b", t):
            return "airpods_3"
        if re.search(r"\b2\b", t):
            return "airpods_2"
        return "airpods"

    # ── Price trend (now backed by persisted history) ─────────────────

    def get_price_trend(self, product_key: str, days: int = 30) -> str:
        """Analyze price trend over recent history.

        Returns: 'rising', 'falling', 'stable', or 'unknown'
        """
        history = self.db.get_price_history(product_key)

        if len(history) < 3:
            return "unknown"

        recent = [float(h["avg_price"]) for h in history[:3]]
        older = [float(h["avg_price"]) for h in history[3:6]]

        if not older:
            return "unknown"

        recent_avg = sum(recent) / len(recent)
        older_avg = sum(older) / len(older)
        change_pct = ((recent_avg - older_avg) / older_avg) * 100

        if change_pct > 5:
            return "rising"
        elif change_pct < -5:
            return "falling"
        else:
            return "stable"
