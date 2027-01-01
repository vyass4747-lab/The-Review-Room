import re
import hashlib
from urllib.parse import urlparse, urljoin

from playwright.async_api import async_playwright

from app.preprocessing.language import is_english_or_hinglish
from app.agents.collections.common import (
    clean_html,
    clean_text,
    extract_review_images,
    get_product_image,
    is_corrupted_review_text,
)


def extract_product_id(url):
    """
    Extract numeric product ID from Myntra URL.
    """

    path = urlparse(url).path

    # Example:
    # /shirts/brand/product-name/12345678/buy
    match = re.search(r"/(\d+)(?:/buy)?/?$", path)

    if match:
        return match.group(1)

    # Example:
    # /reviews/12345678
    match = re.search(r"/reviews/(\d+)", path)

    if match:
        return match.group(1)

    return None


def extract_variant(text):
    """
    Extract percentage-based product variant.
    Example: Vitamin C 10% Serum
    """

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent|percentage)",
        text,
        re.IGNORECASE
    )

    if match:
        return f"{match.group(1)}%"

    return None


def extract_quantity(text):
    """
    Extract quantity from product or review text.
    """

    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(ml|gm|g|kg|l)\b",
        text,
        re.IGNORECASE
    )

    if match:
        return f"{match.group(1)} {match.group(2)}"

    return None


def extract_rating(text):
    """
    Extract rating from text like:
    '5 out of 5 stars'
    """

    if not text:
        return None

    match = re.search(
        r"([1-5](?:\.\d+)?)\s*(?:out of|/)\s*5",
        text,
        re.IGNORECASE
    )

    if match:
        return float(match.group(1))

    return None


def generate_review_id(product_id, review_text, review_date):
    """
    Generate stable ID when review ID is unavailable.
    """

    raw_value = f"{product_id}|{review_text}|{review_date}"

    return hashlib.sha256(
        raw_value.encode("utf-8")
    ).hexdigest()


async def get_text(element, selectors):
    """
    Try multiple selectors and return first available text.
    """

    for selector in selectors:
        try:
            child = await element.query_selector(selector)

            if child:
                text = await child.inner_text()

                if text and text.strip():
                    return text.strip()

        except Exception:
            continue

    return None


async def get_rating(card):
    """
    Extract rating from review card.
    """

    selectors = [
        "[aria-label*='star']",
        "[title*='star']",
        "[data-testid*='rating']",
        ".review-rating",
        ".rating"
    ]

    for selector in selectors:
        try:
            elements = await card.query_selector_all(selector)

            for element in elements:
                for attribute in ["aria-label", "title"]:
                    value = await element.get_attribute(attribute)

                    rating = extract_rating(value)

                    if rating is not None:
                        return rating

                text = await element.inner_text()

                rating = extract_rating(text)

                if rating is not None:
                    return rating

        except Exception:
            continue

    return None


async def find_review_cards(page):
    """
    Detect possible review containers.
    These selectors need validation against live Myntra DOM.
    """

    selectors = [
        "[data-testid='review-card']",
        "[data-testid*='reviewCard']",
        "[class*='review-card']",
        "[class*='reviewCard']",
        "[class*='user-review']",
        "[class*='userReview']",
        "[class*='review-item']"
    ]

    for selector in selectors:
        cards = await page.query_selector_all(selector)

        if cards:
            print(
                f"[Myntra] Found {len(cards)} cards "
                f"using selector: {selector}"
            )

            return cards

    return []


async def collect_myntra(
    product_url,
    brand,
    product_name,
    max_pages=3
):
    """
    Collect product reviews from Myntra.

    Args:
        brand: Product brand
        product_name: Requested product name
        product_url: Dynamically discovered Myntra URL
        max_pages: Maximum review pages to process

    Returns:
        List of standardized review dictionaries
    """

    print("\n========== MYNTRA ==========")

    product_id = extract_product_id(product_url)

    if not product_id:
        print("[Myntra] Product ID not found in URL")
        return []

    review_url = (
        f"https://www.myntra.com/reviews/{product_id}"
    )

    print(f"Product ID: {product_id}")
    print(f"Product URL: {product_url}")
    print(f"Review URL: {review_url}")

    product_variant = extract_variant(
        f"{product_name} {product_url}"
    )

    product_quantity = extract_quantity(
        f"{product_name} {product_url}"
    )

    all_reviews = []
    seen_ids = set()

    async with async_playwright() as playwright:

        browser = await playwright.chromium.launch(
            headless=True
        )

        try:
            context = await browser.new_context(
                viewport={
                    "width": 1366,
                    "height": 768
                }
            )

            page = await context.new_page()

            response = await page.goto(
                review_url,
                wait_until="domcontentloaded",
                timeout=20000
            )

            if response:
                print(
                    f"[Myntra] HTTP status: "
                    f"{response.status}"
                )

            product_image = await get_product_image(
                page,
                product_name=product_name,
                source_type="marketplace",
            )

            if response and response.status >= 400:
                print("[Myntra] Review page unavailable")
                return []

            await page.wait_for_timeout(1500)

            print(f"[Myntra] Final URL: {page.url}")
            print(f"[Myntra] Page title: {await page.title()}")

            for page_number in range(1, max_pages + 1):

                print(
                    f"\n[Myntra] Processing page "
                    f"{page_number}"
                )

                cards = await find_review_cards(page)

                if not cards:
                    print("[Myntra] No review cards found")
                    print(
                        "[Myntra] Inspect live DOM selectors "
                        "or check whether the product has reviews"
                    )
                    break

                page_reviews = 0

                for card in cards:

                    review_text = await get_text(
                        card,
                        [
                            "[data-testid*='review-text']",
                            "[class*='review-text']",
                            "[class*='reviewText']",
                            "[class*='review-description']",
                            "[class*='reviewDescription']",
                            "[class*='review-content']",
                            "[class*='reviewContent']"
                        ]
                    )

                    review_title = await get_text(
                        card,
                        [
                            "[data-testid*='review-title']",
                            "[class*='review-title']",
                            "[class*='reviewTitle']"
                        ]
                    )

                    rating = await get_rating(card)

                    review_date = await get_text(
                        card,
                        [
                            "time",
                            "[class*='review-date']",
                            "[class*='reviewDate']",
                            "[class*='review-time']"
                        ]
                    )

                    review_text = clean_html(review_text)
                    review_title = clean_text(review_title)
                    review_date = clean_text(review_date)

                    # Sentiment model ke liye review text important hai.
                    if is_corrupted_review_text(review_text):
                        continue
                    if not is_english_or_hinglish(f"{review_title} {review_text}".strip()):
                        continue

                    raw_review_imgs = []
                    try:
                        img_els = await card.query_selector_all(
                            "img[class*='image'], img[class*='photo'], img[class*='media'], [class*='review-image'] img, [class*='user-review'] img"
                        )
                        for img_el in img_els[:6]:
                            src = (
                                await img_el.get_attribute("src")
                                or await img_el.get_attribute("data-src")
                                or ""
                            ).strip()
                            if src:
                                raw_review_imgs.append(src)
                    except Exception:
                        pass
                    review_images = extract_review_images(raw_review_imgs, base_url=page.url)

                    review_id = (
                        await card.get_attribute("data-review-id")
                        or await card.get_attribute("data-id")
                    )

                    if not review_id:
                        review_id = generate_review_id(
                            product_id,
                            review_text,
                            review_date
                        )

                    if review_id in seen_ids:
                        continue

                    seen_ids.add(review_id)

                    review = {
                        "review_id": review_id,
                        "brand": brand,
                        "product_name": product_name,
                        "variant": product_variant,
                        "quantity": product_quantity,
                        "source": "Myntra",
                        "rating": rating,
                        "review_title": review_title,
                        "review_text": review_text,
                        "review_date": review_date,
                        "verified_purchase": None,
                        "source_url": product_url,
                        "review_images": review_images,
                    }

                    if product_image:
                        review["product_image"] = product_image
                        review["product_image_source"] = "myntra.com"

                    all_reviews.append(review)
                    page_reviews += 1

                print(
                    f"[Myntra] Reviews extracted "
                    f"from this page: {page_reviews}"
                )

                if page_number >= max_pages:
                    break

                # Only follow an actual next-page link.
                next_button = await page.query_selector(
                    "a[rel='next']"
                )

                if not next_button:
                    print(
                        "[Myntra] Next-page link not found"
                    )
                    break

                next_url = await next_button.get_attribute("href")

                if not next_url:
                    break

                next_url = urljoin(page.url, next_url)

                await page.goto(
                    next_url,
                    wait_until="domcontentloaded",
                    timeout=20000
                )

                await page.wait_for_timeout(1500)

        except Exception as error:
            print(f"[Myntra] Collection error: {error}")

        finally:
            await browser.close()

    print(
        f"\n[Myntra] Total collected reviews: "
        f"{len(all_reviews)}"
    )

    return all_reviews