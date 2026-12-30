from playwright.async_api import async_playwright

from .common import (
    get_product_image,
    launch,
    make_review,
    extract_variant,
    extract_quantity,
)


async def collect_reviews(
    product_url,
    brand,
    product_name,
    max_pages=1,
):
    review_url = (
        product_url.rstrip("/")
        + "/reviews"
    )

    product_variant = extract_variant(
        product_url
    )

    product_quantity = extract_quantity(
        product_url
    )

    print(
        f"Purplle variant: {product_variant}"
    )

    async with async_playwright() as playwright:

        browser, context, page = await launch(
            playwright
        )

        try:
            await page.goto(
                review_url,
                wait_until="domcontentloaded",
                timeout=20000,
            )

            product_image = await get_product_image(page)

            await page.wait_for_timeout(1500)

            cards = page.locator(
                "div.review-box"
            )

            count = await cards.count()

            print(
                f"Purplle review cards: {count}"
            )

            if count == 0:
                raise RuntimeError(
                    "No Purplle review cards found"
                )

            reviews = []
            seen_ids = set()

            for index in range(count):

                card = cards.nth(index)

                header = card.locator(
                    "div.review-header"
                )

                header_text = ""

                if await header.count():
                    header_text = (
                        await header.first.inner_text()
                    )

                card_text = (
                    await card.inner_text()
                )

                body = card.locator(
                    ".review-body, "
                    ".review-content, "
                    ".review-description"
                )

                if await body.count():
                    review_text = (
                        await body.first.inner_text()
                    )

                else:
                    review_text = card_text

                rating = None

                rating_locator = card.locator(
                    "[title], [aria-label], "
                    ".rating, .stars"
                )

                for i in range(
                    await rating_locator.count()
                ):

                    element = rating_locator.nth(i)

                    value = (
                        await element.get_attribute(
                            "title"
                        )
                        or await element.get_attribute(
                            "aria-label"
                        )
                    )

                    if value:
                        from .common import (
                            extract_rating,
                        )

                        rating = extract_rating(
                            value
                        )

                        if rating:
                            break

                if rating is None:
                    rating = await card.locator(
                        ".fa-star:not(.fa-star-o), "
                        ".icon-star-filled, "
                        ".star-filled"
                    ).count() or None

                review = make_review(
                    source="Purplle",
                    source_url=product_url,
                    brand=brand,
                    product_name=product_name,
                    text=review_text,
                    rating=rating,
                    verified=(
                        True
                        if "verified buyer"
                        in card_text.lower()
                        else None
                    ),
                    variant_value=product_variant,
                    quantity_value=product_quantity,
                )

                if not review:
                    continue

                if product_image:
                    review["product_image"] = product_image

                if review["review_id"] in seen_ids:
                    continue

                seen_ids.add(review["review_id"])

                reviews.append(review)

            return reviews

        finally:
            await browser.close()