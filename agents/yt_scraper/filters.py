"""Rule filters for the scraper's prefilter step: brand channels and videos that aren't about men only.

Edit the lists below to change what is skipped.
"""
import re

# Official grooming / razor brand channels: their uploads are ads or product promos.
BRANDS = [
    "gillette", "king c. gillette", "venus", "schick", "wilkinson sword", "bic", "harry's", "dollar shave club",
    "philips", "norelco", "braun", "remington", "panasonic", "wahl", "andis", "babyliss", "manscaped",
    "bombay shaving company", "beardo", "ustraa", "the man company", "park avenue", "nivea", "veet",
    "edgewell", "procter & gamble", "p&g", "merkur", "feather", "astra", "bevel", "beardbrand", "cremo",
    "dickies", "dickiesworkwear", "every man jack", "art of shaving",
    # company-style channel names
    "company", "official", "inc", "ltd", "llc", "pvt", "corp",
]
# Words that mean the video is about women or female grooming. Checked in the title.
FEMALE_TITLE_TERMS = [
    "women", "woman", "womens", "women's", "girl", "girls", "ladies", "lady", "female", "her", "she",
    "legs", "leg shave", "bikini", "armpit", "underarm", "full body", "body hair", "venus", "dermaplaning", "brides?",
]
# Descriptions are longer and mention people in passing, so only unambiguous words count there.
FEMALE_DESC_TERMS = ["women", "woman", "ladies", "girls", "female", "legs", "bikini", "armpit", "underarm"]


def _words(terms: list[str]) -> re.Pattern:
    return re.compile(r"(?<!\w)(?:" + "|".join(t if t.endswith("?") else re.escape(t) for t in terms) + r")(?!\w)",
                      re.IGNORECASE)


_BRAND_RE = _words(BRANDS)
_FEMALE_TITLE_RE = _words(FEMALE_TITLE_TERMS)
_FEMALE_DESC_RE = _words(FEMALE_DESC_TERMS)


def reject_reason(video: dict) -> str | None:
    """Why this video fails the brand / men-only rules, or None if it passes."""
    if m := _BRAND_RE.search(video.get("channel") or ""):
        return f"brand channel '{m.group(0)}'"
    if m := _FEMALE_TITLE_RE.search(video.get("title") or "") or _FEMALE_DESC_RE.search(
            (video.get("description") or "")[:300]):
        return f"not men only: '{m.group(0)}'"
    return None
