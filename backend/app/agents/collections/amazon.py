import re

from urllib.parse import urljoin

from playwright.async_api import async_playwright

from .common import (
    extract_review_images,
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


async def extract_amazon_review_images(card, page_url):
    """Extract customer-uploaded review photo URLs from an Amazon review card."""
    selectors = (
        '[data-hook="review-image-tile"]',
        '.review-image-tile',
        '.review-image-tile-section img',
    )
    raw_urls = []
    for selector in selectors:
        try:
            imgs = card.locator(selector)
            count = min(await imgs.count(), 6)
            for idx in range(count):
                img = imgs.nth(idx)
                src = (
                    await img.get_attribute("src")
                    or await img.get_attribute("data-src")
                    or ""
                ).strip()
                if src:
                    # Upgrade Amazon review thumbnail (`._SY88.`) to crisp preview size
                    src = re.sub(r"\._S[XY]\d+_\.", "._SL800_.", src)
                    raw_urls.append(src)
        except Exception:
            continue
    return extract_review_images(raw_urls, base_url=page_url)


async def _parse_amazon_cards(page, url, brand, product_name, product_variant, product_quantity, product_image, seen_ids):
    cards = page.locator('[data-hook="review"]')
    count = await cards.count()
    parsed = []

    for index in range(count):
        card = cards.nth(index)

        rating = await get_text(
            card,
            '[data-hook="review-star-rating"] .a-icon-alt, '
            '[data-hook="cmps-review-star-rating"] .a-icon-alt',
        )

        title = await get_text(card, '[data-hook="reviewTitle"]')
        # Strip leading "5.0 out of 5 stars" text embedded in Amazon review titles
        title = re.sub(r"^\d(?:\.\d)?\s+out of\s+5\s+stars\s*", "", title, flags=re.I).strip()

        text = await get_text(
            card,
            '[data-hook="reviewRichContentContainer"], [data-hook="review-body"]',
        )

        date = await get_text(card, '[data-hook="review-date"]')

        review_format = await get_text(card, '[data-hook="format-strip"]')
        review_variant = extract_variant(review_format)

        # Do not mix explicit different variants
        if (
            product_variant
            and review_variant
            and product_variant != review_variant
        ):
            continue

        review_variant = review_variant or product_variant
        review_quantity = extract_quantity(review_format) or product_quantity

        verified = await card.locator('[data-hook="avp-badge"]').count() > 0
        review_images = await extract_amazon_review_images(card, url)

        review = make_review(
            source="Amazon",
            source_url=url,
            brand=brand,
            product_name=product_name,
            review_id=await card.get_attribute("id"),
            title=title,
            text=text,
            rating=rating,
            date=date,
            verified=verified,
            variant_value=review_variant,
            quantity_value=review_quantity,
            review_images=review_images,
        )

        if not review:
            continue

        if product_image:
            review["product_image"] = product_image
            review["product_image_source"] = "amazon.in"

        if review["review_id"] in seen_ids:
            continue

        seen_ids.add(review["review_id"])
        parsed.append(review)

    return parsed


async def collect_reviews(
    product_url,
    brand,
    product_name,
    max_pages=4,
):
    match = re.search(
        r"/(?:dp|gp/product|product-reviews)/([A-Z0-9]{10})",
        product_url,
        re.I,
    )

    if not match:
        raise ValueError("Amazon ASIN not found")

    asin = match.group(1)

    url = f"https://www.amazon.in/dp/{asin}"

    async with async_playwright() as playwright:

        browser, context, page = await launch(playwright)

        try:
            await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=25000,
            )

            await page.wait_for_timeout(1500)

            product_title = await get_text(page, "#productTitle")
            product_variant = extract_variant(product_title)
            product_quantity = extract_quantity(product_title)
            product_image = await get_product_image(
                page,
                product_name=product_name,
                source_type="marketplace",
            )

            print(f"Amazon ASIN: {asin}")
            print(f"Amazon product: {product_title}")
            print(f"Amazon variant: {product_variant}")

            reviews = []
            seen_ids = set()

            # Collect reviews visible on the product page first
            initial_reviews = await _parse_amazon_cards(
                page, url, brand, product_name, product_variant, product_quantity, product_image, seen_ids
            )
            reviews.extend(initial_reviews)

            # Follow "See more reviews" / paginated review pages when publicly accessible
            if max_pages > 1:
                see_all_href = None
                try:
                    see_all = page.locator('[data-hook="see-all-reviews-link-foot"]').first
                    if await see_all.count():
                        see_all_href = await see_all.get_attribute("href")
                except Exception:
                    pass

                for page_no in range(1, max_pages + 1):
                    target_url = (
                        urljoin(url, see_all_href)
                        if (page_no == 1 and see_all_href)
                        else f"https://www.amazon.in/product-reviews/{asin}/?reviewerType=all_reviews&pageNumber={page_no}"
                    )
                    if page_no > 1 and "pageNumber=" not in target_url:
                        sep = "&" if "?" in target_url else "?"
                        target_url = f"{target_url}{sep}pageNumber={page_no}"

                    try:
                        resp = await page.goto(
                            target_url,
                            wait_until="domcontentloaded",
                            timeout=20000,
                        )
                        await page.wait_for_timeout(1200)
                        current_url = page.url.lower()
                        # Stop politely if Amazon redirects to sign-in or bot-check page
                        if any(marker in current_url for marker in ("/ap/signin", "validatecaptcha", "errors/validate")):
                            print(f"Amazon pagination halted at page {page_no}: access gated ({page.url})")
                            break
                        if resp and resp.status >= 400:
                            break
                        page_reviews = await _parse_amazon_cards(
                            page, url, brand, product_name, product_variant, product_quantity, product_image, seen_ids
                        )
                        print(f"Amazon review page {page_no}: {len(page_reviews)} new reviews")
                        if not page_reviews:
                            break
                        reviews.extend(page_reviews)
                    except Exception as error:
                        print(f"Amazon pagination stopped at page {page_no}: {error}")
                        break

            if not reviews:
                raise RuntimeError("No Amazon review cards found")

            print(f"Amazon reviews: {len(reviews)}")
            return reviews

        finally:
            await browser.close()