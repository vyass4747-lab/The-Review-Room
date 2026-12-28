import asyncio
import json
import os
import re

from collections import Counter

from urllib.parse import (
    urlparse,
    urlunparse,
    parse_qsl,
    urlencode,
    urljoin,
)

from dotenv import load_dotenv

from groq import AsyncGroq

from playwright.async_api import async_playwright


# -----------------------------
# DATABASE IMPORTS
# -----------------------------

from app.database.connection import init_db

from app.database.repository import save_reviews_to_db


# -----------------------------
# EXISTING AGENT IMPORTS
# -----------------------------

from app.agents.discovery_agent import (
    discovery_agent,
)

from app.agents.collections.common import (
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

from app.agents.collections.myntra import (
    collect_myntra as myntra_reviews,
)

from app.agents.collections.official import (
    collect_official,
)


load_dotenv()


# -----------------------------
# MARKETPLACE COLLECTORS
# -----------------------------

COLLECTORS = {

    "amazon.in": amazon_reviews,

    "flipkart.com": flipkart_reviews,

    "nykaa.com": nykaa_reviews,

    "purplle.com": purple_reviews,

    "myntra.com": myntra_reviews,

}


# -----------------------------
# IDENTIFY WEBSITE
# -----------------------------

def identify_website(url):

    host = (
        urlparse(url).hostname or ""
    ).lower()

    for domain in COLLECTORS:

        if (
            host == domain
            or host.endswith("." + domain)
        ):

            return domain

    return None


# -----------------------------
# CHECK PRODUCT URL
# -----------------------------

def looks_like_product(
    url,
    website,
):

    path = urlparse(url).path.lower()

    patterns = {

        "amazon.in":
            r"/(?:dp|gp/product)/[a-z0-9]{10}",

        "flipkart.com":
            r"/p/",

        "nykaa.com":
            r"/p/\d+",

        "purplle.com":
            r"/product/",

        "myntra.com":
            r"/\d+(?:/buy)?/?$",

        "official":
            r"/products?/[^/]+",

    }

    pattern = patterns.get(website)

    if not pattern:
        return False

    return bool(
        re.search(pattern, path)
    )


# -----------------------------
# NORMALIZE URL
# -----------------------------

def normalize_url(url):

    parsed = urlparse(url)

    important_keys = {

        "pid",
        "skuid",
        "variant",

    }

    query = [

        (key, value)

        for key, value in parse_qsl(
            parsed.query
        )

        if key.lower() in important_keys

    ]

    return urlunparse(
        (
            parsed.scheme.lower(),

            parsed.netloc.lower(),

            parsed.path.rstrip("/"),

            "",

            urlencode(sorted(query)),

            "",
        )
    )


# -----------------------------
# MATCH PRODUCT VARIANT
# -----------------------------

def matches_requested_variant(
    requested_variant,
    discovered_product,
):

    if not requested_variant:
        return True

    discovered_variant = (

        extract_variant(
            discovered_product["url"]
        )

        or

        extract_variant(
            discovered_product.get(
                "title",
                "",
            )
        )

    )

    # Unknown variant is allowed.

    if not discovered_variant:
        return True

    return (
        discovered_variant
        == requested_variant
    )


# -----------------------------
# REMOVE CURRENT RUN DUPLICATES
# -----------------------------

def remove_duplicates(reviews):

    unique = {}

    for review in reviews:

        key = (

            review["source"],

            review["review_id"],

        )

        unique[key] = review

    return list(unique.values())


# -----------------------------
# EXTRACT OFFICIAL PRODUCT LINKS
# -----------------------------

async def extract_official_product_links(
    collection_url,
):

    product_links = []

    seen = set()

    official_domain = (
        urlparse(collection_url).hostname or ""
    ).lower()

    async with async_playwright() as playwright:

        browser = await playwright.chromium.launch(

            headless=True,

            args=[
                "--disable-http2",
            ],

        )

        try:

            page = await browser.new_page()

            await page.goto(

                collection_url,

                wait_until="domcontentloaded",

                timeout=60000,

            )

            await page.wait_for_timeout(3000)

            links = await page.locator(
                "a[href*='/products/']"
            ).evaluate_all(
                """
                elements => elements.map(element => ({
                    href: element.href,
                    title: element.innerText.trim()
                }))
                """
            )

            for link in links:

                href = link.get("href")

                if not href:
                    continue

                full_url = urljoin(
                    collection_url,
                    href,
                ).split("?")[0]

                product_domain = (
                    urlparse(full_url).hostname or ""
                ).lower()

                if product_domain != official_domain:
                    continue

                if not looks_like_product(
                    full_url,
                    "official",
                ):

                    continue

                if full_url in seen:
                    continue

                seen.add(full_url)

                product_links.append({

                    "url": full_url,

                    "title": link.get(
                        "title",
                        "",
                    ),

                })

        finally:

            await browser.close()

    return product_links


# -----------------------------
# GROQ PRODUCT MATCHING
# -----------------------------

async def select_official_products(
    brand,
    product_name,
    product_links,
):

    if not product_links:
        return []

    if not os.getenv("GROQ_API_KEY"):

        print(
            "GROQ_API_KEY missing"
        )

        return []

    client = AsyncGroq(

        api_key=os.getenv(
            "GROQ_API_KEY"
        )

    )

    prompt = f"""
    Brand: {brand}

    Requested product: {product_name}

    Select only product URLs matching
    the requested product.

    Product candidates:

    {json.dumps(product_links, ensure_ascii=False)}

    Reject unrelated products.

    Match requested product type,
    ingredients, concentration and quantity
    whenever explicitly specified.

    Return only exact URLs from the candidates.

    Do not invent URLs.

    Return JSON:

    {{
        "matching_urls": [
            "https://example.com/products/product"
        ]
    }}
    """

    response = await client.chat.completions.create(

        model=os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile",
        ),

        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],

        response_format={
            "type": "json_object"
        },

        temperature=0,

    )

    result = json.loads(

        response.choices[0].message.content

    )

    allowed_urls = {

        item["url"]

        for item in product_links

    }

    return [

        url

        for url in result.get(
            "matching_urls",
            [],
        )

        if url in allowed_urls

    ]


# -----------------------------
# RESOLVE OFFICIAL PRODUCT URLS
# -----------------------------

async def resolve_official_urls(
    brand,
    product_name,
    url,
):

    if looks_like_product(
        url,
        "official",
    ):

        return [url]

    path = urlparse(url).path.lower()

    if "/collections/" not in path:

        print(
            f"Unsupported official page: {url}"
        )

        return []

    print(
        "Extracting official product links..."
    )

    product_links = (

        await extract_official_product_links(
            url
        )

    )

    print(
        f"Official product candidates: "
        f"{len(product_links)}"
    )

    matching_urls = (

        await select_official_products(

            brand,

            product_name,

            product_links,

        )

    )

    print(
        f"Matching official products: "
        f"{len(matching_urls)}"
    )

    return matching_urls


# -----------------------------
# COLLECTION AGENT
# -----------------------------

async def collection_agent(
    brand,
    product_name,
    discovered_products,
):

    all_reviews = []

    failed_urls = []

    empty_urls = []

    seen_urls = set()

    requested_variant = extract_variant(
        product_name
    )

    print(
        "\n========== COLLECTION AGENT =========="
    )

    print(
        f"Requested variant: "
        f"{requested_variant}"
    )

    for product in discovered_products:

        url = product.get("url")

        if not url:
            continue

        if (
            product.get("source_type")
            == "official"
        ):

            website = "official"

        else:

            website = identify_website(url)

        if not website:

            print(
                f"Skipping unsupported: {url}"
            )

            continue

        try:

            # -----------------------------
            # OFFICIAL WEBSITE ROUTING
            # -----------------------------

            if website == "official":

                product_urls = (

                    await resolve_official_urls(

                        brand,

                        product_name,

                        url,

                    )

                )

                if not product_urls:

                    empty_urls.append({

                        "website": website,

                        "url": url,

                    })

                    print(
                        f"No matching official "
                        f"product found: {url}"
                    )

                    continue

            # -----------------------------
            # MARKETPLACE ROUTING
            # -----------------------------

            else:

                if not looks_like_product(
                    url,
                    website,
                ):

                    print(
                        f"Skipping non-product: {url}"
                    )

                    continue

                product_urls = [url]

            # -----------------------------
            # PROCESS PRODUCT URLS
            # -----------------------------

            for product_url in product_urls:

                discovered_product = {

                    **product,

                    "url": product_url,

                }

                if not matches_requested_variant(

                    requested_variant,

                    discovered_product,

                ):

                    print(
                        f"Skipping variant mismatch: "
                        f"{product_url}"
                    )

                    continue

                normalized = normalize_url(
                    product_url
                )

                if normalized in seen_urls:

                    print(
                        f"Skipping duplicate URL: "
                        f"{product_url}"
                    )

                    continue

                seen_urls.add(normalized)

                print(
                    f"\nCollecting from {website}"
                )

                print(
                    f"Product URL: {product_url}"
                )

                try:

                    # -----------------------------
                    # OFFICIAL COLLECTOR
                    # -----------------------------

                    if website == "official":

                        reviews = await collect_official(

                            brand=brand,

                            product_name=product_name,

                            product_url=product_url,

                            max_pages=5,

                        )

                    # -----------------------------
                    # MARKETPLACE COLLECTOR
                    # -----------------------------

                    else:

                        collector = COLLECTORS[
                            website
                        ]

                        reviews = await collector(

                            product_url=product_url,

                            brand=brand,

                            product_name=product_name,

                        )

                    if not reviews:

                        empty_urls.append({

                            "website": website,

                            "url": product_url,

                        })

                        print(
                            "No reviews collected"
                        )

                        continue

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

                    failed_urls.append({

                        "website": website,

                        "url": product_url,

                        "error": str(error),

                    })

        except Exception as error:

            print(
                f"Failed {website}: {error}"
            )

            failed_urls.append({

                "website": website,

                "url": url,

                "error": str(error),

            })

    # -----------------------------
    # REMOVE CURRENT RUN DUPLICATES
    # -----------------------------

    all_reviews = remove_duplicates(
        all_reviews
    )

    # -----------------------------
    # SAVE TO POSTGRESQL
    # -----------------------------

    db_result = save_reviews_to_db(
        all_reviews
    )

    # -----------------------------
    # FINAL RESULT
    # -----------------------------

    print(
        "\n========== FINAL RESULT =========="
    )

    print(
        f"Total reviews: {len(all_reviews)}"
    )

    print(
        f"Failed URLs: {len(failed_urls)}"
    )

    print(
        f"Empty URLs: {len(empty_urls)}"
    )

    print(
        f"Database inserted: "
        f"{db_result['inserted']}"
    )

    print(
        f"Database duplicates: "
        f"{db_result['duplicates']}"
    )

    print(
        f"Database skipped: "
        f"{db_result['skipped']}"
    )

    # -----------------------------
    # SOURCE-WISE COUNT
    # -----------------------------

    source_counts = Counter(

        review["source"].lower()

        for review in all_reviews

    )

    for source, count in source_counts.items():

        print(
            f"{source}: {count}"
        )

    # -----------------------------
    # FAILED URLS
    # -----------------------------

    if failed_urls:

        print(
            "\n========== FAILED URLS =========="
        )

        for failure in failed_urls:

            print(
                f"Website: {failure['website']}"
            )

            print(
                f"URL: {failure['url']}"
            )

            print(
                f"Error: {failure['error']}"
            )

            print("-" * 50)

    # -----------------------------
    # EMPTY URLS
    # -----------------------------

    if empty_urls:

        print(
            "\n========== EMPTY URLS =========="
        )

        for item in empty_urls:

            print(

                f"{item['website']}: "

                f"{item['url']}"

            )

    return {

        "reviews": all_reviews,

        "failed_urls": failed_urls,

        "empty_urls": empty_urls,

        "database_result": db_result,

    }


# -----------------------------
# RUN COLLECTION
# -----------------------------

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
        f"\nDiscovered URLs: "
        f"{len(discovered_products)}"
    )

    return await collection_agent(

        brand=brand,

        product_name=product_name,

        discovered_products=discovered_products,

    )


# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":

    # Initialize PostgreSQL tables

    init_db()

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