import hashlib
import html as html_lib
import json
import os
import re
import unicodedata

from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from app.preprocessing.language import is_english_or_hinglish
from app.services.product_image_service import (
    is_marketplace_source,
    select_best_product_image,
    validate_image_url,
)


REVIEW_FIELDS = [
    "review_id",
    "brand",
    "product_name",
    "variant",
    "quantity",
    "source",
    "rating",
    "review_title",
    "review_text",
    "review_date",
    "verified_purchase",
    "source_url",
    "review_images",
]

# Zero-width / invisible / bidi / control characters that corrupt display.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\ufeff]")
_UI_NOISE_TAIL_RE = re.compile(
    r"\s*(?:\bread\s+more\b|\bread\s+less\b|\breport\s+abuse\b|\bwas\s+this\s+review\s+helpful\??)\s*$",
    re.IGNORECASE,
)


def extract_review_images(raw_urls, base_url=""):
    """Normalize, validate, and deduplicate customer-uploaded review photo URLs."""
    if not raw_urls:
        return []
    if isinstance(raw_urls, str):
        items = [raw_urls]
    else:
        items = list(raw_urls)

    cleaned = []
    seen = set()
    for item in items:
        if isinstance(item, dict):
            candidate = (
                item.get("original")
                or item.get("huge")
                or item.get("url")
                or item.get("imageUrl")
                or item.get("src")
                or item.get("compact")
                or ""
            )
        else:
            candidate = item
        url = validate_image_url(
            candidate,
            base_url=base_url,
            allow_review_photo=True,
        )
        if url and url not in seen:
            seen.add(url)
            cleaned.append(url)
    return cleaned


async def get_product_image(page, product_name="", source_type=None):
    """Extract the best validated product image from a live product page.

    Priority order:
    1. Shopify `/products/<handle>.js` JSON (official D2C stores)
    2. Product JSON-LD structured data (`Product` / `IndividualProduct`)
    3. Product hero/gallery DOM image selectors
    4. Open Graph / Twitter Card metadata (last resort, avoids site logos/banners)
    """
    page_url = page.url or ""
    host = (urlparse(page_url).hostname or "").lower().removeprefix("www.")
    resolved_source_type = source_type or (
        "marketplace" if is_marketplace_source(host) else "official"
    )
    candidates = []

    def add_candidate(raw_url, origin, alt=""):
        resolved = validate_image_url(raw_url, base_url=page_url)
        if resolved:
            candidates.append(
                {
                    "url": resolved,
                    "source": host,
                    "source_type": resolved_source_type,
                    "origin": origin,
                    "alt": alt,
                }
            )

    # 1. Shopify product JSON API for official `/products/<handle>` pages
    parsed = urlparse(page_url)
    if resolved_source_type == "official" and re.search(r"/products/[^/?#]+", parsed.path):
        json_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}.js"
        try:
            resp = await page.request.get(json_url, timeout=8000)
            if resp.ok:
                data = await resp.json()
                title = str(data.get("title") or "")
                images = data.get("images") or []
                if isinstance(images, list):
                    for img in images[:6]:
                        img_url = img.get("src") if isinstance(img, dict) else img
                        add_candidate(img_url, "shopify_json", alt=title)
        except Exception:
            pass

    # 2. Product JSON-LD
    try:
        scripts = page.locator('script[type="application/ld+json"]')
        script_count = min(await scripts.count(), 12)
        for index in range(script_count):
            raw_json = await scripts.nth(index).text_content()
            if not raw_json:
                continue
            try:
                metadata = json.loads(raw_json)
            except (TypeError, json.JSONDecodeError):
                continue

            pending = [metadata]
            while pending:
                value = pending.pop()
                if isinstance(value, dict):
                    if str(value.get("@type", "")).lower() in (
                        "product",
                        "individualproduct",
                    ):
                        node_name = str(value.get("name") or "")
                        image_value = value.get("image")
                        if isinstance(image_value, list):
                            img_candidates = image_value
                        elif isinstance(image_value, dict):
                            img_candidates = [
                                image_value.get("url"),
                                image_value.get("contentUrl"),
                            ]
                        else:
                            img_candidates = [image_value]
                        for img in img_candidates[:6]:
                            if isinstance(img, dict):
                                img = img.get("url") or img.get("contentUrl")
                            add_candidate(img, "json_ld", alt=node_name)
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
    except Exception:
        pass

    # 3. Product hero & gallery selectors
    for selector in (
        "#landingImage",
        "#imgBlkFront",
        ".product__media img",
        ".product-gallery img",
        "[data-product-image]",
        "[data-zoom-image]",
        'img[src*="m.media-amazon"]',
        'img[src*="rukminim"]',
        'img[src*="nyka"]',
        'img[src*="purplle"]',
        'img[src*="myntra"]',
    ):
        try:
            locator = page.locator(selector)
            count = min(await locator.count(), 4)
            for idx in range(count):
                element = locator.nth(idx)
                alt = (await element.get_attribute("alt") or "").strip()
                for attr in ("data-old-hires", "data-zoom-image", "src", "data-src"):
                    val = (await element.get_attribute(attr) or "").strip()
                    if val:
                        add_candidate(val, "product_gallery", alt=alt)
                        break
        except Exception:
            continue

    # 4. Open Graph & Twitter card fallbacks
    for selector, origin in (
        ('meta[property="og:image:secure_url"]', "open_graph"),
        ('meta[property="og:image"]', "open_graph"),
        ('meta[name="twitter:image"]', "twitter_card"),
    ):
        try:
            element = page.locator(selector).first
            if await element.count():
                image_url = (await element.get_attribute("content") or "").strip()
                add_candidate(image_url, origin)
        except Exception:
            continue

    best = select_best_product_image(candidates, product_name=product_name)
    return best.get("image_url")


def _try_repair_mojibake(text):
    """Repair common UTF-8-decoded-as-cp1252/Latin-1 mojibake while preserving real Hindi/Unicode."""
    if not text:
        return ""
    if not any(marker in text for marker in ("Ã", "â€", "Â ", "ðŸ")):
        return text
    for encoding in ("cp1252", "latin-1"):
        try:
            return text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def is_corrupted_review_text(text):
    """Return True only for genuinely unreadable/corrupted text, never valid Hinglish/Hindi."""
    if not text:
        return True
    cleaned = str(text).strip()
    if not cleaned:
        return True
    replacement_count = cleaned.count("\ufffd")
    if replacement_count >= 2 and (replacement_count / max(len(cleaned), 1)) > 0.08:
        return True
    # Must contain at least one letter or Unicode word character (handles Devanagari, etc.)
    if not any(ch.isalpha() for ch in cleaned):
        return True
    return False


def clean_text(value):
    if value is None:
        return ""

    text = str(value)
    text = html_lib.unescape(text)
    text = _try_repair_mojibake(text)
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\xa0", " ")
    text = " ".join(text.split())
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = _UI_NOISE_TAIL_RE.sub("", text).strip()
    return text


def clean_html(value):
    if not value:
        return ""

    soup = BeautifulSoup(str(value), "html.parser")
    for tag in soup.select("script, style, noscript"):
        tag.decompose()
    return clean_text(soup.get_text(" ", strip=True))


def extract_rating(value):
    if value is None:
        return None

    if isinstance(value, (int, float)):
        rating = float(value)
        return rating if 1 <= rating <= 5 else None

    match = re.search(
        r"(?<![\d.])([1-5](?:\.\d+)?)(?![\d.])",
        str(value),
    )

    if not match:
        return None

    rating = float(match.group(1))
    return rating if 1 <= rating <= 5 else None


def extract_variant(value):
    if not value:
        return None

    value = str(value).lower()

    # Convert URL-style percentages
    value = re.sub(
        r"(\d+(?:\.\d+)?)[-\s]*(?:percentage|percent)",
        r"\1%",
        value,
    )

    # Example: minimalist-16-vitamin-c
    value = re.sub(
        r"(\d+(?:\.\d+)?)-vitamin-c",
        r"\1%",
        value,
    )

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*%",
        value,
    )

    if match:
        return f"{float(match.group(1)):g}%"

    return None


def extract_product_attributes(value):
    """Extract normalized variant cues: concentration, spf, quantity, parenthesized shade/flavor."""
    if not value:
        return {"concentration": None, "spf": None, "quantity": None, "shade_or_flavor": None}

    text = str(value)
    lowered = text.lower()
    spf_match = re.search(r"\bspf\s*[-:]?\s*(\d{2,3})\b", lowered)
    shade_match = re.search(r"\(([^()]{2,32})\)", text)
    shade = None
    if shade_match:
        cand = shade_match.group(1).strip().lower()
        # Ignore pure quantity/pack info in parentheses like (30 ml) or (pack of 2)
        if not re.fullmatch(r"\d+(?:\.\d+)?\s*(?:ml|g|gm|kg|l|pack.*|pcs?)", cand):
            shade = cand

    return {
        "concentration": extract_variant(text),
        "spf": f"spf{spf_match.group(1)}" if spf_match else None,
        "quantity": extract_quantity(text),
        "shade_or_flavor": shade,
    }


def extract_quantity(value):
    if not value:
        return None

    value = str(value)

    match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*[-]?\s*"
        r"(ml|gm|g|kg|litre|liter)\b",
        value,
        re.I,
    )

    if not match:
        return None

    return (
        f"{match.group(1)} "
        f"{match.group(2).lower()}"
    )


def make_review(
    source,
    source_url,
    brand,
    product_name,
    text=None,
    title=None,
    rating=None,
    date=None,
    verified=None,
    review_id=None,
    quantity_value=None,
    variant_value=None,
    review_images=None,
):
    title = clean_text(title)
    text = clean_html(text)
    date = clean_text(date)

    # Drop completely empty or severely corrupted reviews
    if is_corrupted_review_text(text) and is_corrupted_review_text(title):
        return None
    if text and is_corrupted_review_text(text):
        text = ""

    # Strictly keep English or Hinglish (Latin script) reviews only.
    combined_for_lang = f"{title} {text}".strip()
    if not is_english_or_hinglish(combined_for_lang):
        return None

    if not review_id:
        raw = "|".join(
            [
                str(source),
                str(source_url),
                title,
                text,
                date,
            ]
        )
        review_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    if not isinstance(verified, bool):
        verified = None

    validated_images = extract_review_images(review_images, base_url=source_url)

    return {
        "review_id": str(review_id),
        "brand": brand,
        "product_name": product_name,
        "variant": extract_variant(variant_value),
        "quantity": extract_quantity(quantity_value),
        "source": source,
        "rating": extract_rating(rating),
        "review_title": title,
        "review_text": text,
        "review_date": date,
        "verified_purchase": verified,
        "source_url": source_url,
        "review_images": validated_images,
    }


async def launch(playwright):
    headless = os.getenv(
        "PLAYWRIGHT_HEADLESS",
        "true",
    ).strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }

    browser = await playwright.chromium.launch(
        headless=headless,
        args=["--disable-http2"],
    )

    context = await browser.new_context(
        locale="en-IN",
        viewport={
            "width": 1366,
            "height": 768,
        },
    )

    page = await context.new_page()

    return browser, context, page
