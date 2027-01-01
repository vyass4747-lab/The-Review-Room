from playwright.async_api import async_playwright

from .common import (
    extract_rating,
    extract_review_images,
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
    max_pages=4,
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

            product_image = await get_product_image(
                page,
                product_name=product_name,
                source_type="marketplace",
            )

            await page.wait_for_timeout(1500)

            reviews = []
            seen_ids = set()

            for page_no in range(1, max(1, max_pages) + 1):
                cards = page.locator("div.review-box")
                count = await cards.count()
                print(f"Purplle page {page_no} review cards: {count}")

                if count == 0:
                    if page_no == 1:
                        raise RuntimeError("No Purplle review cards found")
                    break

                new_count = 0
                for index in range(count):
                    card = cards.nth(index)
                    card_text = await card.inner_text()

                    body = card.locator(
                        ".review-body, .review-content, .review-description"
                    )
                    if await body.count():
                        review_text = await body.first.inner_text()
                    else:
                        review_text = card_text

                    rating = None
                    rating_locator = card.locator(
                        "[title], [aria-label], .rating, .stars"
                    )
                    for i in range(await rating_locator.count()):
                        element = rating_locator.nth(i)
                        value = (
                            await element.get_attribute("title")
                            or await element.get_attribute("aria-label")
                        )
                        if value:
                            rating = extract_rating(value)
                            if rating:
                                break

                    if rating is None:
                        rating = await card.locator(
                            ".fa-star:not(.fa-star-o), .icon-star-filled, .star-filled"
                        ).count() or None

                    raw_imgs = []
                    try:
                        img_els = card.locator(
                            "img[src*='review'], .review-images img, .review-image img, .user-img img"
                        )
                        for i in range(min(await img_els.count(), 6)):
                            el = img_els.nth(i)
                            src = (
                                await el.get_attribute("src")
                                or await el.get_attribute("data-src")
                                or ""
                            ).strip()
                            if src:
                                raw_imgs.append(src)
                    except Exception:
                        pass
                    review_images = extract_review_images(raw_imgs, base_url=page.url)

                    review = make_review(
                        source="Purplle",
                        source_url=product_url,
                        brand=brand,
                        product_name=product_name,
                        text=review_text,
                        rating=rating,
                        verified=(
                            True
                            if "verified buyer" in card_text.lower()
                            else None
                        ),
                        variant_value=product_variant,
                        quantity_value=product_quantity,
                        review_images=review_images,
                    )

                    if not review:
                        continue

                    if product_image:
                        review["product_image"] = product_image
                        review["product_image_source"] = "purplle.com"

                    if review["review_id"] in seen_ids:
                        continue

                    seen_ids.add(review["review_id"])
                    reviews.append(review)
                    new_count += 1

                if new_count == 0 or page_no >= max_pages:
                    break

                # Try clicking Load More / Next page button when publicly available
                try:
                    next_btn = page.locator(
                        "a[rel='next'], button:has-text('Load More'), button:has-text('Show More'), .pagination .next a"
                    ).first
                    if await next_btn.count() == 0 or not await next_btn.is_visible():
                        break
                    await next_btn.click(timeout=5000)
                    await page.wait_for_timeout(1500)
                except Exception:
                    break

            return reviews

        finally:
            await browser.close()