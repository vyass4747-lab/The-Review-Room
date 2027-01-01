import json
import re

from urllib.parse import (
    urlparse,
    parse_qs,
    urlencode,
)

from playwright.async_api import async_playwright

from .common import (
    extract_review_images,
    get_product_image,
    launch,
    make_review,
    extract_variant,
)


def extract_flipkart_review_images(item, source_url):
    """Extract customer-uploaded review photo URLs from Flipkart ProductReviewValue JSON."""
    raw_images = item.get("images") or []
    urls = []
    if isinstance(raw_images, list):
        for img in raw_images:
            raw_url = None
            if isinstance(img, dict):
                raw_url = img.get("imageURL") or img.get("imageUrl") or img.get("url")
            elif isinstance(img, str):
                raw_url = img
            if raw_url:
                # Flipkart CDN template tokens like `{@width}`, `{@height}`, `{@quality}`
                raw_url = (
                    str(raw_url)
                    .replace("{@width}", "600")
                    .replace("{@height}", "600")
                    .replace("{@quality}", "70")
                )
                urls.append(raw_url)
    return extract_review_images(urls, base_url=source_url)


def walk(value):
    if isinstance(value, dict):

        if value.get("type") == "ProductReviewValue":
            yield value

        for item in value.values():
            yield from walk(item)

    elif isinstance(value, list):

        for item in value:
            yield from walk(item)


def extract_pid_from_html(html):
    patterns = [
        r'"productId"\s*:\s*"([A-Z0-9]{16})"',
        r'"pid"\s*:\s*"([A-Z0-9]{16})"',
        r'[?&]pid=([A-Z0-9]{16})',
    ]

    for pattern in patterns:
        match = re.search(pattern, html, re.I)

        if match:
            return match.group(1)

    return None


def extract_quantity_from_review(item):
    for attribute in item.get(
        "productAttributeList",
        [],
    ):

        if attribute.get("name", "").lower() in (
            "quantity",
            "size",
            "volume",
        ):

            return attribute.get("value")

    return None


async def resolve_product(page, product_url):
    parsed = urlparse(product_url)

    params = parse_qs(parsed.query)

    pid = params.get("pid", [None])[0]

    if pid:
        return product_url, pid

    print("Flipkart PID missing in URL.")
    print(
        "Opening product page to extract PID..."
    )

    await page.goto(
        product_url,
        wait_until="domcontentloaded",
        timeout=20000,
    )

    final_url = page.url

    pid = parse_qs(
        urlparse(final_url).query
    ).get("pid", [None])[0]

    if not pid:
        html = await page.content()

        pid = extract_pid_from_html(html)

    if not pid:
        raise ValueError(
            "Could not extract Flipkart PID"
        )

    print(f"Flipkart extracted PID: {pid}")

    return final_url, pid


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
            resolved_url, pid = await resolve_product(
                page,
                product_url,
            )

            product_image = await get_product_image(
                page,
                product_name=product_name,
                source_type="marketplace",
            )

            parsed = urlparse(resolved_url)

            params = parse_qs(parsed.query)

            query = {
                key: params[key][0]
                for key in (
                    "pid",
                    "lid",
                    "marketplace",
                )
                if key in params
            }

            query["pid"] = pid

            product_variant = extract_variant(
                resolved_url
            )

            review_path = parsed.path.replace(
                "/p/",
                "/product-reviews/",
            )

            if review_path == parsed.path:
                raise ValueError(
                    "Invalid Flipkart product URL"
                )

            base_url = (
                f"{parsed.scheme}://"
                f"{parsed.netloc}"
                f"{review_path}"
            )

            print(f"Flipkart PID: {pid}")
            print(
                f"Flipkart variant: {product_variant}"
            )

            reviews = []
            seen_ids = set()

            for page_no in range(
                1,
                max_pages + 1,
            ):

                query["page"] = page_no

                url = (
                    f"{base_url}?"
                    f"{urlencode(query)}"
                )

                print(
                    f"Flipkart review page {page_no}"
                )

                response = await page.goto(
                    url,
                    wait_until="commit",
                    timeout=20000,
                )

                if not response:
                    break

                html = await response.text()

                match = re.search(
                    r"window\.__INITIAL_STATE__"
                    r"\s*=\s*(\{.*?\})\s*;",
                    html,
                    re.S,
                )

                if not match:
                    break

                data = json.loads(
                    match.group(1)
                )

                items = list(walk(data))

                print(
                    f"Flipkart page {page_no}: "
                    f"{len(items)} review objects"
                )

                if not items:
                    break

                new_count = 0

                for item in items:

                    review = make_review(
                        source="Flipkart",
                        source_url=resolved_url,
                        brand=brand,
                        product_name=product_name,
                        review_id=item.get("id"),
                        title=item.get("title"),
                        text=item.get("text"),
                        rating=item.get("rating"),
                        date=item.get("created"),
                        verified=item.get(
                            "certifiedBuyer"
                        ),
                        quantity_value=(
                            extract_quantity_from_review(
                                item
                            )
                        ),
                        variant_value=product_variant,
                        review_images=extract_flipkart_review_images(item, resolved_url),
                    )

                    if not review:
                        continue

                    if product_image:
                        review["product_image"] = product_image
                        review["product_image_source"] = "flipkart.com"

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