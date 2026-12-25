import asyncio
import csv
import re

from pathlib import Path
from urllib.parse import (
    urlparse,
    urlunparse,
    parse_qsl,
    urlencode,
)

from app.agents.discovery_agent import (
    discovery_agent,
)

from app.agents.collections.common import (
    REVIEW_FIELDS,
    extract_variant,
)

from app.agents.collections.amazon import (
    collect_reviews as amazon_reviews,
)

from app.agents.collections.flipkart import (
    collect_reviews as flipkart_reviews,
)

from app.agents.collections.nykaa import (
    collect_reviews as nykaa_reviews,
)

from app.agents.collections.purple import (
    collect_reviews as purple_reviews,
)

from app.agents.collections.minimalist import (
    collect_reviews as minimalist_reviews,
)


COLLECTORS = {
    "amazon.in": amazon_reviews,
    "flipkart.com": flipkart_reviews,
    "nykaa.com": nykaa_reviews,
    "purplle.com": purple_reviews,
    "beminimalist.co": minimalist_reviews,
}


OUTPUT_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "raw"
    / "collected_reviews.csv"
)


def identify_website(url):
    host = urlparse(
        url
    ).netloc.lower()

    for domain in COLLECTORS:

        if (
            host == domain
            or host.endswith("." + domain)
        ):
            return domain

    return None


def looks_like_product(url, website):
    path = urlparse(url).path.lower()

    patterns = {
        "amazon.in": r"/(?:dp|gp/product)/[a-z0-9]{10}",
        "flipkart.com": r"/p/",
        "nykaa.com": r"/p/\d+",
        "purplle.com": r"/product/",
        "beminimalist.co": r"/products/",
    }

    return bool(
        re.search(
            patterns[website],
            path,
        )
    )


def normalize_url(url):
    parsed = urlparse(url)

    # Preserve product-identifying parameters
    important_keys = {
        "pid",
        "skuId",
    }

    query = [
        (key, value)
        for key, value in parse_qsl(
            parsed.query
        )
        if key in important_keys
    ]

    return urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path.rstrip("/"),
            "",
            urlencode(sorted(query)),
            "",
        )
    )


def matches_requested_variant(
    requested_variant,
    discovered_product,
):
    if not requested_variant:
        return True

    discovered_variant = extract_variant(
        discovered_product["url"]
    ) or extract_variant(
        discovered_product.get(
            "title",
            "",
        )
    )

    if not discovered_variant:
        return True

    return (
        discovered_variant
        == requested_variant
    )


def remove_duplicates(reviews):
    unique = {}

    for review in reviews:

        key = (
            review["source"],
            review["review_id"],
        )

        unique[key] = review

    return list(unique.values())


def save_reviews(reviews):
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_reviews = []

    if OUTPUT_PATH.exists():

        with open(
            OUTPUT_PATH,
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            existing_reviews = list(
                csv.DictReader(file)
            )

    combined = remove_duplicates(
        existing_reviews + reviews
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=REVIEW_FIELDS,
        )

        writer.writeheader()

        writer.writerows(combined)

    return OUTPUT_PATH


async def collection_agent(
    brand,
    product_name,
    discovered_products,
):
    all_reviews = []
    failed_urls = []
    seen_urls = set()

    requested_variant = extract_variant(
        product_name
    )

    print(
        f"\nRequested variant: "
        f"{requested_variant}"
    )

    for product in discovered_products:

        url = product["url"]

        website = identify_website(
            url
        )

        if not website:
            print(
                f"Skipping unsupported: {url}"
            )
            continue

        if not looks_like_product(
            url,
            website,
        ):

            print(
                f"Skipping non-product: {url}"
            )

            continue

        if not matches_requested_variant(
            requested_variant,
            product,
        ):

            print(
                f"Skipping variant mismatch: {url}"
            )

            continue

        normalized = normalize_url(
            url
        )

        if normalized in seen_urls:
            continue

        seen_urls.add(normalized)

        collector = COLLECTORS[
            website
        ]

        print(
            f"\nCollecting from {website}"
        )

        try:
            reviews = await collector(
                product_url=url,
                brand=brand,
                product_name=product_name,
            )

            accepted = []

            for review in reviews:

                review_variant = review.get(
                    "variant"
                )

                if (
                    requested_variant
                    and review_variant
                    and review_variant
                    != requested_variant
                ):
                    continue

                accepted.append(review)

            all_reviews.extend(
                accepted
            )

            print(
                f"Accepted reviews: "
                f"{len(accepted)}"
            )

        except Exception as error:

            print(
                f"Failed {website}: {error}"
            )

            failed_urls.append(
                {
                    "url": url,
                    "error": str(error),
                }
            )

    all_reviews = remove_duplicates(
        all_reviews
    )

    output_path = save_reviews(
        all_reviews
    )

    print("\n========== FINAL RESULT ==========")

    print(
        f"Total reviews: {len(all_reviews)}"
    )

    print(
        f"Failed URLs: {len(failed_urls)}"
    )

    print(
        f"CSV saved at: {output_path}"
    )

    for website in COLLECTORS:

        count = sum(
            review["source"].lower()
            == website.split(".")[0]
            for review in all_reviews
        )

        if count:
            print(
                f"{website}: {count}"
            )

    return {
        "reviews": all_reviews,
        "failed_urls": failed_urls,
        "output_path": str(output_path),
    }


async def run_collection(
    brand,
    product_name,
):
    discovered_products = (
        await asyncio.to_thread(
            discovery_agent,
            brand,
            product_name,
        )
    )

    print(
        f"Discovered URLs: "
        f"{len(discovered_products)}"
    )

    return await collection_agent(
        brand=brand,
        product_name=product_name,
        discovered_products=(
            discovered_products
        ),
    )


if __name__ == "__main__":

    brand = input(
        "Enter brand: "
    ).strip()

    product_name = input(
        "Enter product name: "
    ).strip()

    asyncio.run(
        run_collection(
            brand,
            product_name,
        )
    )