import re

from urllib.parse import urlsplit, urlunsplit

from .common import clean_html as _common_clean_html, extract_review_images


def clean_html(value):
    cleaned = _common_clean_html(value)
    return cleaned or None


async def get_product_id(page, product_url):

    parts = urlsplit(product_url)

    product_path = parts.path.rstrip("/")

    if not product_path.endswith(".js"):

        product_path = f"{product_path}.js"

    json_url = urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            product_path,
            "",
            "",
        )
    )

    try:

        response = await page.request.get(
            json_url
        )

        if response.ok:

            data = await response.json()

            product_id = data.get("id")

            if product_id:

                return str(product_id)

    except Exception as error:

        print(
            f"[Judge.me] "
            f"Product JSON error: {error}"
        )

    html = await page.content()

    patterns = [
        r'"product_id"\s*:\s*"?(\d+)',
        r'"productId"\s*:\s*"?(\d+)',
        r'data-product-id=["\'](\d+)',
        r'data-id=["\'](\d+)',
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            html
        )

        if match:

            return match.group(1)

    return None


async def get_shop_domain(page):

    try:

        shop_domain = await page.evaluate(
            """
            () => {
                return window.Shopify?.shop || null;
            }
            """
        )

        if shop_domain:

            return shop_domain

    except Exception:
        pass

    html = await page.content()

    patterns = [
        r'([a-zA-Z0-9-]+\.myshopify\.com)',
        r'"shop_domain"\s*:\s*"([^"]+)"',
        r'data-shop-domain=["\']([^"\']+)',
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            html
        )

        if match:

            return match.group(1)

    return None


async def collect_judgeme(
    page,
    product_url,
    max_pages=3,
):

    print(
        "\n[Judge.me] "
        "Starting review collection..."
    )

    product_id = await get_product_id(
        page,
        product_url,
    )

    shop_domain = await get_shop_domain(
        page
    )

    print(
        f"[Judge.me] "
        f"Product ID: {product_id}"
    )

    print(
        f"[Judge.me] "
        f"Shop Domain: {shop_domain}"
    )

    if not product_id or not shop_domain:

        print(
            "[Judge.me] Could not detect "
            "required product information"
        )

        return []

    api_url = (
        "https://cdn.judge.me/"
        "reviews/reviews_for_widget"
    )

    reviews = []

    seen_ids = set()

    for page_no in range(
        1,
        max_pages + 1
    ):

        print(
            f"[Judge.me] "
            f"Fetching page {page_no}"
        )

        params = {
            "product_id": product_id,
            "page": page_no,
            "sort_by": "most_relevant",
            # Only keep English / Hinglish (skip other script languages).
            "skip_other_languages": "true",
            "widget_theme": "align",
            "shop_domain": shop_domain,
            "platform": "shopify",
        }

        try:

            response = await page.request.get(
                api_url,
                params=params,
            )

            if not response.ok:

                print(
                    f"[Judge.me] "
                    f"HTTP {response.status}"
                )

                break

            data = await response.json()

        except Exception as error:

            print(
                f"[Judge.me] "
                f"API error: {error}"
            )

            break

        review_list = data.get(
            "reviews",
            []
        )

        if not isinstance(
            review_list,
            list
        ):

            print(
                "[Judge.me] "
                "Unexpected API response"
            )

            break

        print(
            f"[Judge.me] "
            f"Found {len(review_list)} reviews"
        )

        if not review_list:

            break

        new_reviews = 0

        for review in review_list:

            review_id = review.get("id")

            if (
                review_id
                and str(review_id) in seen_ids
            ):

                continue

            if review_id:

                seen_ids.add(
                    str(review_id)
                )

            verified = review.get(
                "verified_buyer"
            )

            if not isinstance(
                verified,
                bool
            ):

                verified = None

            raw_pictures = (
                review.get("pictures")
                or review.get("photos")
                or review.get("images")
                or []
            )
            picture_urls = []
            if isinstance(raw_pictures, list):
                for pic in raw_pictures:
                    if isinstance(pic, dict):
                        urls_obj = pic.get("urls") if isinstance(pic.get("urls"), dict) else pic
                        picture_urls.append(
                            urls_obj.get("original")
                            or urls_obj.get("huge")
                            or urls_obj.get("compact")
                            or urls_obj.get("small")
                            or pic.get("url")
                        )
                    elif isinstance(pic, str):
                        picture_urls.append(pic)

            review_images = extract_review_images(
                picture_urls,
                base_url=product_url,
            )

            reviews.append(
                {
                    "review_id": review_id,
                    "rating": review.get("rating"),
                    "review_title": clean_html(
                        review.get("title")
                    ),
                    "review_text": clean_html(
                        review.get("body")
                    ),
                    "review_date": (
                        review.get("created_at")
                        or review.get("review_date")
                    ),
                    "verified_purchase": verified,
                    "review_images": review_images,
                }
            )

            new_reviews += 1

        if new_reviews == 0:

            break

    print(
        f"[Judge.me] "
        f"Total reviews collected: "
        f"{len(reviews)}"
    )

    return reviews