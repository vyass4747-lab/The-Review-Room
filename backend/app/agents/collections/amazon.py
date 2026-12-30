import re

from playwright.async_api import async_playwright

from .common import (
    get_product_image,
    launch,
    make_review,
    extract_variant,
    extract_quantity,
)


async def get_text(parent, selector):
    locator = parent.locator(selector)

    if await locator.count() == 0:
        return ""

    return (
        await locator.first.text_content() or ""
    ).strip()


async def collect_reviews(
    product_url,
    brand,
    product_name,
    max_pages=1,
):
    match = re.search(
        r"/(?:dp|gp/product)/([A-Z0-9]{10})",
        product_url,
        re.I,
    )

    if not match:
        raise ValueError("Amazon ASIN not found")

    asin = match.group(1)

    url = f"https://www.amazon.in/dp/{asin}"

    async with async_playwright() as playwright:

        browser, context, page = await launch(
            playwright
        )

        try:
            await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=20000,
            )

            await page.wait_for_timeout(1500)

            product_title = await get_text(
                page,
                "#productTitle",
            )

            product_variant = extract_variant(
                product_title
            )

            product_quantity = extract_quantity(
                product_title
            )

            product_image = await get_product_image(page)

            print(f"Amazon ASIN: {asin}")
            print(
                f"Amazon product: {product_title}"
            )
            print(
                f"Amazon variant: {product_variant}"
            )

            cards = page.locator(
                '[data-hook="review"]'
            )

            if await cards.count() == 0:
                raise RuntimeError(
                    "No Amazon review cards found"
                )

            reviews = []
            seen_ids = set()

            for index in range(
                await cards.count()
            ):

                card = cards.nth(index)

                rating = await get_text(
                    card,
                    '[data-hook="review-star-rating"] '
                    '.a-icon-alt, '
                    '[data-hook="cmps-review-star-rating"] '
                    '.a-icon-alt',
                )

                title = await get_text(
                    card,
                    '[data-hook="reviewTitle"]',
                )

                text = await get_text(
                    card,
                    '[data-hook="reviewRichContentContainer"]',
                )

                date = await get_text(
                    card,
                    '[data-hook="review-date"]',
                )

                review_format = await get_text(
                    card,
                    '[data-hook="format-strip"]',
                )

                review_variant = (
                    extract_variant(review_format)
                )

                # Do not mix explicit different variants
                if (
                    product_variant
                    and review_variant
                    and product_variant != review_variant
                ):
                    continue

                review_variant = (
                    review_variant
                    or product_variant
                )

                review_quantity = (
                    extract_quantity(review_format)
                    or product_quantity
                )

                verified = await card.locator(
                    '[data-hook="avp-badge"]'
                ).count() > 0

                review = make_review(
                    source="Amazon",
                    source_url=url,
                    brand=brand,
                    product_name=product_name,
                    review_id=await card.get_attribute(
                        "id"
                    ),
                    title=title,
                    text=text,
                    rating=rating,
                    date=date,
                    verified=verified,
                    variant_value=review_variant,
                    quantity_value=review_quantity,
                )

                if not review:
                    continue

                if product_image:
                    review["product_image"] = product_image

                if review["review_id"] in seen_ids:
                    continue

                seen_ids.add(review["review_id"])

                reviews.append(review)

            print(
                f"Amazon reviews: {len(reviews)}"
            )

            return reviews

        finally:
            await browser.close()