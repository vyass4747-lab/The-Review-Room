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

from app.agents.collections.common import get_product_image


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

        review_title = raw.get(
            "review_title"
        )

        review_text = raw.get(
            "review_text"
        )

        if not review_text:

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
                "review_date": raw.get(
                    "review_date"
                ),
                "verified_purchase": raw.get(
                    "verified_purchase"
                ),
                "source_url": product_url,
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

        browser = await playwright.chromium.launch(
            headless=False,
            args=[
                "--disable-http2",
            ],
        )

        context = await browser.new_context()

        page = await context.new_page()

        try:

            await page.goto(
                product_url,
                wait_until="domcontentloaded",
                timeout=60000,
            )

            await page.wait_for_timeout(
                4000
            )

            product_image = await get_product_image(page)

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

            print(
                f"[Official] "
                f"Accepted reviews: "
                f"{len(reviews)}"
            )

            return reviews

        finally:

            await browser.close()