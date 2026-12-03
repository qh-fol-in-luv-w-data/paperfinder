"""Evidence checks: is a quoted span really in the paper text? (used for the judge's criterion quotes)."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "‐": "-", "‑": "-", " ": " "})


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").translate(_TRANS).lower()
    return re.sub(r"\s+", " ", t).strip()


def quote_in_text(quote: str, text: str, threshold: float = 92.0) -> bool:
    """True if `quote` appears (near-)verbatim in `text`. Tolerates whitespace, case,
    typographic quotes/dashes and tiny OCR-like differences, but not paraphrases."""
    q, t = normalize(quote), normalize(text)
    if len(q) < 12 or not t:
        return False
    if q in t:
        return True
    return fuzz.partial_ratio(q, t) >= threshold
