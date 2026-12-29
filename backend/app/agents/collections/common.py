import re
import hashlib

from bs4 import BeautifulSoup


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
]


async def get_product_image(page):
    for selector in (
        'meta[property="og:image"]',
        'meta[name="twitter:image"]',
    ):
        try:
            element = page.locator(selector).first

            if await element.count():
                image_url = (
                    await element.get_attribute("content")
                    or ""
                ).strip()

                if image_url:
                    return image_url
        except Exception:
            continue

    for selector in (
        "#landingImage",
        "#imgBlkFront",
        'img[src*="rukminim"]',
        'img[src*="m.media-amazon"]',
        'img[src*="nyka"]',
        'img[src*="purplle"]',
        'img[src*="myntra"]',
    ):
        try:
            element = page.locator(selector).first

            if await element.count():
                image_url = (
                    await element.get_attribute("src")
                    or await element.get_attribute(
                        "data-src"
                    )
                    or ""
                ).strip()

                if image_url:
                    return image_url
        except Exception:
            continue

    return None


def clean_text(value):
    if value is None:
        return ""

    return " ".join(str(value).split())


def clean_html(value):
    if not value:
        return ""

    return clean_text(
        BeautifulSoup(
            str(value),
            "html.parser",
        ).get_text(" ", strip=True)
    )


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
):
    title = clean_text(title)
    text = clean_html(text)
    date = clean_text(date)

    if not title and not text:
        return None

    if not review_id:
        raw = "|".join(
            [
                source,
                source_url,
                title,
                text,
                date,
            ]
        )

        review_id = hashlib.sha256(
            raw.encode("utf-8")
        ).hexdigest()

    if not isinstance(verified, bool):
        verified = None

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
    }


async def launch(playwright):
    browser = await playwright.chromium.launch(
        headless=False,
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