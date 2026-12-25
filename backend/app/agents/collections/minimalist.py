import re
import json

from urllib.parse import urlparse

from playwright.async_api import async_playwright

from .common import (
    launch,
    make_review,
    extract_variant,
    extract_quantity,
)


def find_product_id(data):
    if isinstance(data, dict):

        for key in (
            "product_id",
            "productId",
        ):

            value = data.get(key)

            if value and str(value).isdigit():
                return str(value)

        for value in data.values():

            result = find_product_id(
                value
            )

            if result:
                return result

    elif isinstance(data, list):

        for value in data:

            result = find_product_id(
                value
            )

            if result:
                return result

    return None


async def get_product_metadata(
    context,
    product_url,
):
    parsed = urlparse(product_url)

    handle = parsed.path.rstrip(
        "/"
    ).split("/")[-1]

    json_url = (
        f"{parsed.scheme}://"
        f"{parsed.netloc}/products/"
        f"{handle}.js"
    )

    response = await context.request.get(
        json_url,
        timeout=30000,
    )

    if not response.ok:
        return None, "", ""

    data = await response.json()

    product_id = data.get("id")

    title = data.get(
        "title",
        "",
    )

    variant_titles = " ".join(
        str(item.get("title", ""))
        for item in data.get(
            "variants",
            [],
        )
    )

    return (
        str(product_id)
        if product_id
        else None,
        title,
        variant_titles,
    )


async def collect_reviews(
    product_url,
    brand,
    product_name,
    max_pages=3,
):
    async with async_playwright() as playwright:

        browser, context, page = await launch(
            playwright
        )

        try:
            product_id = None

            try:
                (
                    product_id,
                    product_title,
                    variant_titles,
                ) = await get_product_metadata(
                    context,
                    product_url,
                )

            except Exception:
                product_title = ""
                variant_titles = ""

            if not product_id:
                await page.goto(
                    product_url,
                    wait_until="domcontentloaded",
                    timeout=60000,
                )

                html = await page.content()

                match = re.search(
                    r'["\']product_id["\']'
                    r'\s*:\s*["\']?(\d+)',
                    html,
                )

                if match:
                    product_id = match.group(1)

            if not product_id:
                raise ValueError(
                    "Minimalist product ID not found"
                )

            product_variant = extract_variant(
                product_title
            ) or extract_variant(
                product_url
            )

            product_quantity = extract_quantity(
                product_title
            ) or extract_quantity(
                variant_titles
            )

            print(
                f"Minimalist product ID: "
                f"{product_id}"
            )

            print(
                f"Minimalist variant: "
                f"{product_variant}"
            )

            api_url = (
                "https://cdn.judge.me/"
                "reviews/reviews_for_widget"
            )

            reviews = []
            seen_ids = set()

            for page_no in range(
                1,
                max_pages + 1,
            ):

                response = await context.request.get(
                    api_url,
                    params={
                        "product_id": product_id,
                        "page": page_no,
                        "sort_by": "most_relevant",
                        "skip_other_languages": "true",
                        "widget_theme": "align",
                        "shop_domain": (
                            "minimalistinc.myshopify.com"
                        ),
                        "platform": "shopify",
                    },
                    timeout=30000,
                )

                if not response.ok:
                    print(
                        "Judge.me API status:",
                        response.status,
                    )
                    break

                data = await response.json()

                items = data.get(
                    "reviews",
                    [],
                )

                if isinstance(items, dict):
                    items = items.get(
                        "reviews",
                        [],
                    )

                print(
                    f"Minimalist page {page_no}: "
                    f"{len(items)} reviews"
                )

                if not items:
                    break

                new_count = 0

                for item in items:

                    review = make_review(
                        source="Minimalist",
                        source_url=product_url,
                        brand=brand,
                        product_name=product_name,
                        review_id=item.get("id"),
                        title=item.get("title"),
                        text=item.get("body"),
                        rating=item.get("rating"),
                        date=(
                            item.get("created_at")
                            or item.get("createdAt")
                        ),
                        verified=item.get(
                            "verified"
                        ),
                        variant_value=product_variant,
                        quantity_value=product_quantity,
                    )

                    if not review:
                        continue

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