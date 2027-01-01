"""Dynamic official product image validation, ranking, caching, and fallback resolution.

Never hardcodes product image URLs or generates synthetic images.
Prefers exact official product page images (JSON-LD / Shopify product JSON /
product gallery / Open Graph) over exact matching marketplace listings.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)

IMAGE_CACHE_PATH = (
    Path(__file__).resolve().parents[2]
    / ".dashboard_cache"
    / "product_images.json"
)

_IMAGE_CACHE_LOCK = threading.Lock()
_IMAGE_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days

_BLOCKED_IMAGE_MARKERS = (
    "logo",
    "placeholder",
    "sprite",
    "icon",
    "favicon",
    "banner",
    "badge",
    "payment",
    "trust-badge",
    "ssl",
    "avatar",
    "profile",
    "pixel",
    "tracking",
    "spacer",
    "blank.gif",
    "loading",
    "spinner",
    "default-image",
    "no-image",
    "no_image",
    "og-default",
    "site-share",
    "social-share",
    "promo",
    "advertisement",
    "watermark",
)

_BLOCKED_EXTENSIONS = (".svg", ".ico", ".bmp")
_TINY_DIMENSION_RE = re.compile(
    r"(?:[_-](?:[1-7]?\d)x(?:[1-7]?\d)(?:[_.-]|$)|"
    r"_s[xy](?:[1-7]?\d)_|"
    r"[?&](?:w|width|h|height)=(?:[1-7]?\d)(?:&|$))",
    re.IGNORECASE,
)

_KNOWN_MARKETPLACE_DOMAINS = (
    "amazon.in",
    "amazon.com",
    "flipkart.com",
    "nykaa.com",
    "purplle.com",
    "myntra.com",
)


def is_marketplace_source(source_or_url: str) -> bool:
    text = str(source_or_url or "").strip().lower()
    if not text:
        return False
    if "://" in text:
        host = (urlparse(text).hostname or "").lower()
    else:
        host = text
    host = host.removeprefix("www.")
    known_names = {"amazon", "flipkart", "nykaa", "purplle", "myntra"}
    if host in known_names:
        return True
    return any(
        host == domain or host.endswith("." + domain)
        for domain in _KNOWN_MARKETPLACE_DOMAINS
    )


def validate_image_url(
    candidate: Any,
    base_url: str = "",
    allow_review_photo: bool = False,
) -> str | None:
    """Resolve and validate a public product or customer-review image URL.

    Returns the resolved http(s) URL string, or None if invalid/blocked/tiny.
    """
    raw = str(candidate or "").strip()
    if not raw:
        return None
    if raw.lower().startswith(("data:", "javascript:", "blob:")):
        return None

    # Handle protocol-relative and relative paths safely
    if raw.startswith("//"):
        raw = f"https:{raw}"
    elif raw.startswith("/") or (not raw.lower().startswith(("http://", "https://")) and base_url):
        if not base_url:
            return None
        raw = urljoin(base_url, raw)

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    lower_url = raw.lower()
    lower_path = parsed.path.lower()

    if any(lower_path.endswith(ext) for ext in _BLOCKED_EXTENSIONS):
        return None

    blocked_markers = _BLOCKED_IMAGE_MARKERS
    if allow_review_photo:
        # Customer review images may live under paths containing "avatar" check only strict markers
        blocked_markers = (
            "logo",
            "placeholder",
            "sprite",
            "icon",
            "favicon",
            "badge",
            "pixel",
            "tracking",
            "spacer",
            "blank.gif",
            "spinner",
            "default-image",
            "no-image",
            "no_image",
        )

    if any(marker in lower_url for marker in blocked_markers):
        return None

    if not allow_review_photo and _TINY_DIMENSION_RE.search(lower_url):
        return None

    return raw


def _image_quality_score(candidate: dict[str, Any], product_name: str = "") -> tuple[int, int, int, int]:
    """Higher tuple is better: (is_official, source_priority, variant_token_hits, url_length_pref)."""
    url = str(candidate.get("url") or "")
    source = str(candidate.get("source") or "")
    origin = str(candidate.get("origin") or "")
    is_official = 1 if (candidate.get("source_type") == "official" or (source and not is_marketplace_source(source))) else 0

    origin_rank_map = {
        "shopify_json": 5,
        "json_ld": 4,
        "product_gallery": 3,
        "open_graph": 2,
        "twitter_card": 1,
        "marketplace": 1,
    }
    origin_rank = origin_rank_map.get(origin, 0)

    # Slight preference when filename/alt hints match requested product tokens (e.g., shade/variant)
    tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", str(product_name or "").lower())
        if len(tok) >= 3
    ]
    haystack = f"{url} {candidate.get('alt') or ''}".lower()
    token_hits = sum(1 for tok in set(tokens) if tok in haystack)

    # Mild preference against super-small dimension tokens like _100x
    dim_penalty = 0 if not _TINY_DIMENSION_RE.search(url) else -1
    # Penalize combo/kit images when the requested product isn't a combo/kit
    wants_combo = bool(re.search(r"\b(combo|kit|pack of|set of|bundle|duo|trio)\b", str(product_name or "").lower()))
    looks_combo = bool(re.search(r"(?:combo|combo-kit|bundle)", url.lower()))
    combo_penalty = -1 if (looks_combo and not wants_combo) else 0
    return (is_official, origin_rank, combo_penalty, token_hits, dim_penalty)


def select_best_product_image(
    candidates: Iterable[dict[str, Any]],
    product_name: str = "",
) -> dict[str, Any]:
    """Pick the highest-quality validated product image preferring official sources."""
    valid: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for item in candidates:
        url = validate_image_url(item.get("url"), base_url=item.get("page_url") or "")
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        valid.append({**item, "url": url})

    if not valid:
        return {
            "image_url": None,
            "image_source": None,
            "image_status": "unavailable",
        }

    valid.sort(
        key=lambda c: _image_quality_score(c, product_name=product_name),
        reverse=True,
    )
    best = valid[0]
    return {
        "image_url": best["url"],
        "image_source": best.get("source") or ("official" if best.get("source_type") == "official" else "marketplace"),
        "image_status": "available",
        "image_origin": best.get("origin") or "unknown",
    }


def _cache_key(brand: str, product_name: str) -> str:
    def norm(value: str) -> str:
        return " ".join(str(value or "").strip().casefold().split())
    return f"{norm(brand)}|{norm(product_name)}"


def _load_image_cache() -> dict[str, Any]:
    if not IMAGE_CACHE_PATH.exists():
        return {}
    try:
        with IMAGE_CACHE_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_image_cache(data: dict[str, Any]) -> None:
    temp_path = None
    try:
        IMAGE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=IMAGE_CACHE_PATH.parent,
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(temp_path, IMAGE_CACHE_PATH)
    except (OSError, TypeError, ValueError):
        logger.warning("Could not persist product image cache", exc_info=True)
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def get_cached_product_image(brand: str, product_name: str) -> dict[str, Any] | None:
    key = _cache_key(brand, product_name)
    with _IMAGE_CACHE_LOCK:
        cache = _load_image_cache()
        entry = cache.get(key)
        if not isinstance(entry, dict):
            return None
        ts = float(entry.get("updated_at") or 0)
        if time.time() - ts > _IMAGE_CACHE_TTL_SECONDS:
            return None
        url = validate_image_url(entry.get("image_url"))
        if not url:
            return None
        return {
            "image_url": url,
            "image_source": entry.get("image_source"),
            "image_status": "available",
        }


def save_cached_product_image(
    brand: str,
    product_name: str,
    image_url: str | None,
    image_source: str | None = None,
) -> None:
    validated = validate_image_url(image_url)
    if not validated:
        return
    key = _cache_key(brand, product_name)
    with _IMAGE_CACHE_LOCK:
        cache = _load_image_cache()
        cache[key] = {
            "image_url": validated,
            "image_source": image_source,
            "updated_at": time.time(),
        }
        _save_image_cache(cache)


def _extract_images_from_html(html: str, page_url: str, product_name: str = "") -> list[dict[str, Any]]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    source_host = (urlparse(page_url).hostname or "").lower().removeprefix("www.")
    source_type = "marketplace" if is_marketplace_source(source_host) else "official"
    candidates: list[dict[str, Any]] = []

    # 1. Product JSON-LD (preferred)
    for script in soup.select('script[type="application/ld+json"]'):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            continue
        pending = [data]
        while pending:
            node = pending.pop()
            if isinstance(node, list):
                pending.extend(node)
                continue
            if not isinstance(node, dict):
                continue
            node_type = str(node.get("@type") or "").lower()
            if node_type in {"product", "individualproduct"}:
                img_field = node.get("image")
                raw_imgs: list[Any] = []
                if isinstance(img_field, list):
                    raw_imgs = img_field
                elif isinstance(img_field, dict):
                    raw_imgs = [img_field.get("url"), img_field.get("contentUrl")]
                elif img_field:
                    raw_imgs = [img_field]
                for img in raw_imgs:
                    if isinstance(img, dict):
                        img = img.get("url") or img.get("contentUrl")
                    resolved = validate_image_url(img, base_url=page_url)
                    if resolved:
                        candidates.append(
                            {
                                "url": resolved,
                                "source": source_host,
                                "source_type": source_type,
                                "origin": "json_ld",
                                "alt": str(node.get("name") or ""),
                            }
                        )
            pending.extend(node.values())

    # 2. Common product gallery / hero selectors
    for sel in (
        "#landingImage",
        "#imgBlkFront",
        ".product__media img",
        ".product-gallery img",
        "[data-zoom-image]",
        "[data-product-image]",
        'img[src*="m.media-amazon"]',
        'img[src*="rukminim"]',
        'img[src*="nykaa"]',
        'img[src*="purplle"]',
        'img[src*="myntra"]',
    ):
        for el in soup.select(sel)[:4]:
            for attr in ("data-zoom-image", "data-old-hires", "src", "data-src"):
                val = el.get(attr)
                resolved = validate_image_url(val, base_url=page_url)
                if resolved:
                    candidates.append(
                        {
                            "url": resolved,
                            "source": source_host,
                            "source_type": source_type,
                            "origin": "product_gallery",
                            "alt": str(el.get("alt") or ""),
                        }
                    )
                    break

    # 3. Open Graph & Twitter card fallbacks
    for sel, origin in (
        ('meta[property="og:image"]', "open_graph"),
        ('meta[property="og:image:secure_url"]', "open_graph"),
        ('meta[name="twitter:image"]', "twitter_card"),
    ):
        tag = soup.select_one(sel)
        if tag and tag.get("content"):
            resolved = validate_image_url(tag.get("content"), base_url=page_url)
            if resolved:
                candidates.append(
                    {
                        "url": resolved,
                        "source": source_host,
                        "source_type": source_type,
                        "origin": origin,
                    }
                )

    return candidates


def resolve_product_image_from_urls(
    brand: str,
    product_name: str,
    source_urls: Iterable[str],
    timeout_seconds: float = 8.0,
) -> dict[str, Any]:
    """Best-effort HTTP fallback to extract a real product image from stored product URLs.

    Prefers official brand URLs before marketplace URLs. Caches validated result.
    Never invents or hardcodes an image URL.
    """
    import requests

    unique_urls: list[str] = []
    seen: set[str] = set()
    for raw in source_urls:
        url = str(raw or "").strip()
        if not url or not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        unique_urls.append(url)

    if not unique_urls:
        return {"image_url": None, "image_source": None, "image_status": "unavailable"}

    # Sort official URLs ahead of marketplace URLs
    unique_urls.sort(key=lambda u: (1 if is_marketplace_source(u) else 0, u))

    candidates: list[dict[str, Any]] = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ReviewRoomBot/1.0)"}

    for url in unique_urls[:4]:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        source_type = "marketplace" if is_marketplace_source(host) else "official"

        # Fast Shopify JSON probe for official `/products/<handle>` pages
        if source_type == "official" and re.search(r"/products/[^/?#]+", parsed.path):
            json_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}.js"
            try:
                resp = requests.get(json_url, headers=headers, timeout=timeout_seconds)
                if resp.ok and "json" in (resp.headers.get("content-type") or "").lower():
                    data = resp.json()
                    images = data.get("images") or []
                    if isinstance(images, list):
                        for img in images[:4]:
                            img_url = img.get("src") if isinstance(img, dict) else img
                            resolved = validate_image_url(img_url, base_url=url)
                            if resolved:
                                candidates.append(
                                    {
                                        "url": resolved,
                                        "source": host,
                                        "source_type": "official",
                                        "origin": "shopify_json",
                                        "alt": str(data.get("title") or ""),
                                    }
                                )
            except Exception:
                pass

        try:
            resp = requests.get(url, headers=headers, timeout=timeout_seconds)
            if resp.ok and resp.text:
                candidates.extend(
                    _extract_images_from_html(resp.text, page_url=resp.url, product_name=product_name)
                )
        except Exception as exc:
            logger.debug("Image fallback fetch failed for %s: %s", url, exc)

        # Short-circuit as soon as we have a high-confidence official image
        best_so_far = select_best_product_image(candidates, product_name=product_name)
        if best_so_far["image_status"] == "available" and not is_marketplace_source(best_so_far["image_source"] or ""):
            save_cached_product_image(
                brand, product_name, best_so_far["image_url"], best_so_far["image_source"]
            )
            return best_so_far

    best = select_best_product_image(candidates, product_name=product_name)
    if best["image_status"] == "available":
        save_cached_product_image(
            brand, product_name, best["image_url"], best["image_source"]
        )
    return best
