import re

from urllib.parse import (
    urlparse,
    parse_qs,
)

from playwright.async_api import async_playwright

from .common import (
    get_product_image,
    launch,
    make_review,
    extract_variant,
    extract_quantity,
)


def get_product_ids(product_url):
    parsed = urlparse(product_url)

    match = re.search(
        r"/p/(\d+)",
        parsed.path,
    )

    if not match:
        raise ValueError(
            "Nykaa product ID not found"
        )

    parent_id = match.group(1)

    params = parse_qs(parsed.query)

    sku_id = params.get(
        "skuId",
        [None],
    )[0]

    return parent_id, sku_id


def extract_review_list(data):
    review_data = data.get(
        "reviewData"
    )

    if isinstance(review_data, list):
        return review_data

    if isinstance(review_data, dict):

        for key in (
            "reviews",
            "reviewData",
            "data",
        ):

            value = review_data.get(key)

            if isinstance(value, list):
                return value

    return []


async def collect_reviews(
    product_url,
    brand,
    product_name,
    max_pages=3,
):
    parent_id, sku_id = get_product_ids(
        product_url
    )

    product_id = sku_id or parent_id

    product_variant = extract_variant(
        product_url
    )

    product_quantity = extract_quantity(
        product_url
    )

    print(f"Nykaa parent ID: {parent_id}")
    print(f"Nykaa SKU ID: {sku_id}")
    print(
        f"Nykaa selected ID: {product_id}"
    )
    print(
        f"Nykaa variant: {product_variant}"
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

            product_image = await get_product_image(page)

            reviews = []
            seen_ids = set()

            for page_no in range(
                1,
                max_pages + 1,
            ):

                api_url = (
                    "https://www.nykaa.com/"
                    "gateway-api/products/"
                    f"{product_id}/reviews"
                )

                response = await context.request.get(
                    api_url,
                    params={
                        "pageNo": page_no,
                        "filters": "DEFAULT",
                        "domain": "nykaa",
                    },
                    headers={
                        "referer": product_url,
                        "accept": "application/json",
                    },
                    timeout=20000,
                )

                if not response.ok:
                    print(
                        "Nykaa API status:",
                        response.status,
                    )
                    break

                data = await response.json()

                items = extract_review_list(
                    data
                )

                print(
                    f"Nykaa page {page_no}: "
                    f"{len(items)} reviews"
                )

                if not items:
                    break

                new_count = 0

                for item in items:

                    review = make_review(
                        source="Nykaa",
                        source_url=product_url,
                        brand=brand,
                        product_name=product_name,
                        review_id=item.get("id"),
                        title=item.get("title"),
                        text=item.get(
                            "description"
                        ),
                        rating=item.get("rating"),
                        date=item.get("createdOn"),
                        verified=item.get("isBuyer"),
                        variant_value=product_variant,
                        quantity_value=product_quantity,
                    )

                    if not review:
                        continue

                    if product_image:
                        review["product_image"] = product_image

                    if (
                        review["review_id"]
                        in seen_ids
                    ):
                        continue

                    seen_ids.add(
                        review["review_id"]
                    )

                    reviews.append(review)

                    new_count += 1

                if new_count == 0:
                    break

            return reviews

        finally:
            await browser.close()