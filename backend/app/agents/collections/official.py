import json
import re
import hashlib

from urllib.parse import urlparse

from playwright.async_api import (
    async_playwright,
)

from app.agents.collections.provider_detector import (
    detect_review_provider,
)

from app.agents.collections.judgeme import (
    collect_judgeme,
)

from app.agents.collections.llm_extractor import (
    collect_with_llm,
)

from app.preprocessing.language import is_english_or_hinglish
from app.agents.collections.common import (
    clean_html,
    clean_text,
    extract_review_images,
    get_product_image,
    is_corrupted_review_text,
    launch,
)


async def collect_json_ld_reviews(page, product_url):
    """Extract embedded schema.org Review objects without any LLM call."""
    reviews = []
    seen = set()
    try:
        scripts = page.locator('script[type="application/ld+json"]')
        count = min(await scripts.count(), 15)
        for idx in range(count):
            raw_json = await scripts.nth(idx).text_content()
            if not raw_json:
                continue
            try:
                payload = json.loads(raw_json)
            except (TypeError, json.JSONDecodeError):
                continue

            pending = [payload]
            while pending:
                node = pending.pop()
                if isinstance(node, list):
                    pending.extend(node)
                    continue
                if not isinstance(node, dict):
                    continue
                node_type = str(node.get("@type") or "").lower()
                if node_type == "review":
                    body = clean_html(node.get("reviewBody") or node.get("description") or "")
                    title = clean_text(node.get("name") or node.get("headline") or "")
                    if is_corrupted_review_text(body) and is_corrupted_review_text(title):
                        continue
                    rating_obj = node.get("reviewRating")
                    rating = (
                        rating_obj.get("ratingValue")
                        if isinstance(rating_obj, dict)
                        else rating_obj
                    )
                    date_val = node.get("datePublished") or node.get("dateCreated")
                    img_val = node.get("image")
                    review_images = extract_review_images(img_val, base_url=product_url)
                    identity = (title, body, str(date_val or ""))
                    if identity in seen:
                        continue
                    seen.add(identity)
                    reviews.append(
                        {
                            "review_id": None,
                            "rating": rating,
                            "review_title": title,
                            "review_text": body,
                            "review_date": date_val,
                            "verified_purchase": None,
                            "review_images": review_images,
                        }
                    )
                pending.extend(node.values())
    except Exception as error:
        print(f"[Official] JSON-LD review extraction failed: {error}")

    return reviews


def extract_variant(product_name):

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*"
        r"(?:%|percent|percentage)",
        product_name,
        re.I,
    )

    if match:

        return f"{match.group(1)}%"

    return None


def extract_quantity(product_name):

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*"
        r"(ml|g|gm|kg|l)\b",
        product_name,
        re.I,
    )

    if match:

        return (
            f"{match.group(1)} "
            f"{match.group(2).lower()}"
        )

    return None


def normalize_rating(value):

    try:

        rating = float(value)

        if 1 <= rating <= 5:

            return rating

    except (TypeError, ValueError):

        pass

    return None


def normalize_reviews(
    brand,
    product_name,
    product_url,
    raw_reviews,
):

    website = (
        urlparse(product_url)
        .netloc
        .lower()
        .removeprefix("www.")
    )

    variant = extract_variant(
        product_name
    )

    quantity = extract_quantity(
        product_name
    )

    reviews = []

    seen_ids = set()

    for raw in raw_reviews:

        review_title = clean_text(raw.get("review_title"))

        review_text = clean_html(raw.get("review_text"))

        if is_corrupted_review_text(review_text) and is_corrupted_review_text(review_title):
            continue

        if review_text and is_corrupted_review_text(review_text):
            review_text = ""

        if not is_english_or_hinglish(f"{review_title} {review_text}".strip()):
            continue

        review_id = raw.get(
            "review_id"
        )

        if not review_id:

            identity = (
                f"{website}|"
                f"{review_title}|"
                f"{review_text}|"
                f"{raw.get('review_date')}"
            )

            review_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()

        review_id = str(review_id)

        if review_id in seen_ids:

            continue

        seen_ids.add(review_id)

        review_images = extract_review_images(
            raw.get("review_images"),
            base_url=product_url,
        )

        reviews.append(
            {
                "review_id": review_id,
                "brand": brand,
                "product_name": product_name,
                "variant": variant,
                "quantity": quantity,
                "source": website,
                "rating": normalize_rating(
                    raw.get("rating")
                ),
                "review_title": review_title,
                "review_text": review_text,
                "review_date": clean_text(raw.get("review_date")),
                "verified_purchase": raw.get(
                    "verified_purchase"
                ),
                "source_url": product_url,
                "review_images": review_images,
            }
        )

    return reviews


async def collect_official(
    brand,
    product_name,
    product_url,
    max_pages=3,
):

    print("\n========== OFFICIAL WEBSITE ==========")

    print(
        f"[Official] "
        f"Product URL: {product_url}"
    )

    async with async_playwright() as playwright:

        browser, context, page = await launch(
            playwright
        )

        try:

            await page.goto(
                product_url,
                wait_until="domcontentloaded",
                timeout=20000,
            )

            await page.wait_for_timeout(
                1500
            )

            product_image = await get_product_image(
                page,
                product_name=product_name,
                source_type="official",
            )
            website = (
                urlparse(product_url)
                .netloc
                .lower()
                .removeprefix("www.")
            )

            provider = (
                await detect_review_provider(
                    page
                )
            )

            raw_reviews = []

            if provider == "judgeme":

                raw_reviews = (
                    await collect_judgeme(
                        page=page,
                        product_url=product_url,
                        max_pages=max_pages,
                    )
                )

            if not raw_reviews:
                json_ld_reviews = await collect_json_ld_reviews(
                    page=page,
                    product_url=product_url,
                )
                if json_ld_reviews:
                    print(
                        f"[Official] JSON-LD reviews extracted: {len(json_ld_reviews)}"
                    )
                    raw_reviews = json_ld_reviews

            if not raw_reviews:

                print(
                    "[Official] "
                    "Trying LLM fallback..."
                )

                raw_reviews = (
                    await collect_with_llm(
                        page=page,
                        max_pages=max_pages,
                    )
                )

            reviews = normalize_reviews(
                brand=brand,
                product_name=product_name,
                product_url=product_url,
                raw_reviews=raw_reviews,
            )

            if product_image:
                for review in reviews:
                    review["product_image"] = product_image
                    review["product_image_source"] = website

            print(
                f"[Official] "
                f"Accepted reviews: "
                f"{len(reviews)} (provider={provider}, image={'yes' if product_image else 'no'})"
            )

            return reviews

        finally:

            await browser.close()