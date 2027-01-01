"""Deterministic English / Hinglish review filter (zero external dependencies).

Preserves:
- Standard English reviews (including emojis, currency symbols, smart quotes)
- Hinglish reviews written in Latin script (e.g., "Bahut accha product hai",
  "Paisa vasool shampoo", "Iska fragrance kaafi mild hai")

Rejects:
- Non-Latin script reviews (Arabic, Hindi Devanagari, Bengali, Gurmukhi,
  Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam, Sinhala, Cyrillic,
  Greek, Hebrew, Thai, CJK, Hangul, etc.)
- Obvious non-English Latin-script reviews (Spanish, French, Portuguese,
  German, Italian, Indonesian/Malay, Turkish)
"""

from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z]+")

# Unmistakable high-frequency function words for common non-English Latin languages.
_FOREIGN_LATIN_MARKERS = frozenset(
    {
        # Spanish / Portuguese
        "muy", "pero", "este", "esta", "producto", "bueno", "buena", "excelente",
        "gusta", "porque", "para", "con", "una", "uno", "los", "las", "del",
        "muito", "bom", "boa", "nao", "não", "com", "uma", "isso", "esse", "essa",
        "mas", "meu", "minha", "você", "voce", "pela", "pelo", "tudo", "mais",
        # French
        "très", "tres", "avec", "pour", "dans", "mais", "cest", "sont", "cette",
        "produit", "bien", "merci", "beaucoup", "suis", "pas", "une", "des", "les",
        # German
        "nicht", "sehr", "aber", "auch", "noch", "sind", "eine", "einen", "einem",
        "dieses", "produkt", "wirklich", "gute", "guter", "und", "für", "mit", "ist",
        # Italian
        "molto", "questo", "questa", "prodotto", "sono", "anche", "bene", "ottimo",
        "non", "per", "con", "che", "della", "dello", "degli",
        # Indonesian / Malay
        "sangat", "bagus", "tidak", "dengan", "yang", "untuk", "sudah", "bisa",
        "sekali", "produk", "ini", "dan", "saya", "juga", "banget", "kurang",
        # Turkish
        "çok", "cok", "güzel", "guzel", "ürün", "urun", "değil", "degil", "harika",
    }
)

# Anchors proving English or Hinglish usage.
_ENGLISH_HINGLISH_ANCHORS = frozenset(
    {
        # English core
        "the", "is", "are", "was", "were", "and", "but", "for", "with", "this",
        "that", "have", "has", "had", "not", "very", "good", "great", "best",
        "nice", "love", "loved", "like", "liked", "works", "work", "worked",
        "product", "quality", "price", "value", "money", "skin", "hair", "face",
        "using", "used", "use", "after", "days", "week", "weeks", "month",
        "it", "my", "you", "your", "from", "just", "really", "worth", "bad",
        "worst", "buy", "bought", "ordered", "received", "delivery", "packaging",
        "smell", "fragrance", "texture", "soft", "smooth", "dry", "oily",
        # Hinglish core
        "hai", "hain", "bahut", "bahot", "bohot", "accha", "acha", "achha",
        "nahi", "nahin", "karta", "karti", "karte", "mera", "meri", "mere",
        "iska", "iski", "iske", "kaafi", "kafi", "thoda", "thodi", "mast",
        "badiya", "badhiya", "bekar", "kharab", "paisa", "vasool", "lagta",
        "lagti", "wala", "wali", "wale", "mein", "aur", "bhi", "toh", "yeh",
        "woh", "raha", "rahi", "gaya", "gayi", "bilkul", "ekdum", "shandaar",
        "behtareen", "sabse", "pehle", "lekin", "matlab", "zyada", "jyada",
        "kam", "baal", "chehra", "lagaya", "use", "karna", "karne", "karo",
    }
)


def _is_latin_letter(ch: str) -> bool:
    code = ord(ch)
    if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
        return True
    if 0x00C0 <= code <= 0x024F:
        return True
    return False


def is_english_or_hinglish(text: str | None) -> bool:
    """Return True iff text is readable English or Hinglish (Latin script)."""
    if not text:
        return False

    cleaned = _URL_RE.sub(" ", str(text)).strip()
    if not cleaned:
        return False

    latin_letters = 0
    non_latin_letters = 0

    for ch in cleaned:
        cat = unicodedata.category(ch)
        if not cat.startswith("L"):
            # Ignores digits, punctuation, spaces, currency symbols, emojis
            continue
        if _is_latin_letter(ch):
            latin_letters += 1
        else:
            non_latin_letters += 1

    total_letters = latin_letters + non_latin_letters
    if latin_letters == 0 or total_letters == 0:
        return False

    # Reject Arabic, Devanagari, Tamil, Telugu, Malayalam, Kannada, Bengali,
    # Gujarati, Gurmukhi, Odia, Cyrillic, CJK, Hangul, Thai, Hebrew, etc.
    if non_latin_letters >= 2:
        return False
    if (non_latin_letters / total_letters) > 0.10:
        return False

    # Reject clearly foreign Latin-script reviews (e.g., Spanish/French/German/Indonesian)
    tokens = _TOKEN_RE.findall(cleaned.lower())
    if len(tokens) >= 4:
        foreign_hits = sum(1 for tok in tokens if tok in _FOREIGN_LATIN_MARKERS)
        anchor_hits = sum(1 for tok in tokens if tok in _ENGLISH_HINGLISH_ANCHORS)
        if foreign_hits >= 3 and foreign_hits > anchor_hits * 2:
            return False

    return True
