import asyncio
import json
import os
import re
import time
import traceback
from difflib import SequenceMatcher

from collections import Counter, defaultdict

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

from app.database.connection import init_db
from app.database.repository import save_reviews_to_db

from app.agents.discovery_agent import discovery_agent

from app.agents.collections.common import (
    extract_product_attributes,
    extract_quantity,
    extract_variant,
    launch,
)
from app.services.product_image_service import (
    is_marketplace_source,
    save_cached_product_image,
    select_best_product_image,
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


COLLECTORS = {
    "amazon.in": amazon_reviews,
    "flipkart.com": flipkart_reviews,
    "nykaa.com": nykaa_reviews,
    "purplle.com": purple_reviews,
    "myntra.com": myntra_reviews,
}


MAX_PARALLEL_SITES = int(
    os.getenv("COLLECTION_WORKERS", "6")
)

MAX_URLS_PER_SITE = int(
    os.getenv("COLLECTION_MAX_URLS_PER_SITE", "2")
)

MAX_REVIEW_PAGES = int(
    os.getenv("COLLECTION_MAX_PAGES", "8")
)

IDENTITY_STOP_WORDS = {
    "buy",
    "india",
    "original",
    "online",
    "product",
    "review",
    "reviews",
    "shop",
}


def normalize_identity_text(value):
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value or "").casefold(),
    ).strip()


def identity_tokens(value):
    return {
        token
        for token in normalize_identity_text(value).split()
        if token not in IDENTITY_STOP_WORDS
    }


def deterministic_candidate_identity(
    brand,
    product_name,
    candidate,
):
    title = str(candidate.get("title") or "")
    description = str(candidate.get("description") or "")
    url = str(candidate.get("url") or "")
    candidate_text = " ".join(
        [title, description, url]
    )

    normalized_brand = normalize_identity_text(brand)
    normalized_candidate = normalize_identity_text(candidate_text)
    brand_compact = normalized_brand.replace(" ", "")
    candidate_compact = normalized_candidate.replace(" ", "")

    if candidate.get("user_provided") is True:
        return True, 1.0, "user-provided exact product URL"

    brand_match = (
        candidate.get("source_type") == "official"
        or normalized_brand in normalized_candidate
        or brand_compact in candidate_compact
        or bool(
            identity_tokens(brand)
            and identity_tokens(brand).issubset(
                identity_tokens(candidate_text)
            )
        )
    )

    # Check authoritative title/URL (NOT noisy search snippet description which
    # often mentions "also try SPF 30" or related shades/sizes).
    req_attrs = extract_product_attributes(product_name)
    cand_attrs = extract_product_attributes(f"{title} {url}")

    if req_attrs["spf"] and cand_attrs["spf"] and req_attrs["spf"] != cand_attrs["spf"]:
        return False, 0.0, "spf mismatch"

    if (
        req_attrs["shade_or_flavor"]
        and cand_attrs["shade_or_flavor"]
        and req_attrs["shade_or_flavor"] != cand_attrs["shade_or_flavor"]
    ):
        return False, 0.0, "shade/flavor mismatch"

    requested_variant = extract_variant(product_name)
    candidate_variant = (
        extract_variant(title)
        or extract_variant(description)
        or extract_variant(url)
    )

    if (
        requested_variant
        and candidate_variant
        and requested_variant != candidate_variant
    ):
        return False, 0.0, "concentration mismatch"

    requested_quantity = extract_quantity(product_name)
    candidate_quantity = (
        extract_quantity(title)
        or extract_quantity(description)
        or extract_quantity(url)
    )

    if (
        requested_quantity
        and candidate_quantity
        and requested_quantity != candidate_quantity
    ):
        return False, 0.0, "quantity mismatch"

    requested_tokens = identity_tokens(product_name)
    candidate_tokens = identity_tokens(candidate_text)
    url_tokens = identity_tokens(
        urlparse(url).path
    )

    if not requested_tokens:
        return False, 0.0, "empty product identity"

    overlap = len(
        requested_tokens.intersection(candidate_tokens)
    ) / len(requested_tokens)

    normalized_name = normalize_identity_text(product_name)
    normalized_title = normalize_identity_text(title)
    sequence_score = SequenceMatcher(
        None,
        normalized_name,
        normalized_title,
    ).ratio()

    score = (overlap * 0.75) + (sequence_score * 0.25)

    if not brand_match:
        return False, score, "brand mismatch"

    # Only enforce URL-slug token overlap when the URL actually contains a
    # descriptive slug (skip ID-only paths like Amazon `/dp/B0...` or Flipkart `/p/itm...`).
    parsed_path = urlparse(url).path.lower()
    is_id_only_marketplace_url = bool(
        re.search(r"^/(?:dp|gp/product)/[a-z0-9]{10}/?$", parsed_path)
        or re.search(r"^/(?:reviews|p)/\d+/?$", parsed_path)
        or re.search(r"/p/itm[a-z0-9]+/?$", parsed_path)
    )

    if (
        candidate.get("source_type") == "marketplace"
        and not is_id_only_marketplace_url
        and url_tokens
        and requested_tokens
    ):
        url_overlap = len(
            requested_tokens.intersection(url_tokens)
        ) / len(requested_tokens)

        if url_overlap < 0.34:
            return (
                False,
                score,
                "marketplace title/URL identity mismatch",
            )

    if score >= 0.72 and overlap >= 0.55:
        return True, score, "deterministic identity match"

    if overlap >= 0.35:
        return None, score, "ambiguous identity"

    return False, score, "insufficient product identity"


# -----------------------------
# WEBSITE IDENTIFICATION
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
# PRODUCT URL VALIDATION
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
            r"/(?:products?|p|pd|item)/[^/]+",

    }

    pattern = patterns.get(website)

    if not pattern:
        return False

    return bool(
        re.search(pattern, path)
    )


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
                ""
            )
        )

    )

    # Unknown variant is allowed only after
    # product candidate selection.

    if not discovered_variant:
        return True

    return (
        str(discovered_variant).strip().lower()
        ==
        str(requested_variant).strip().lower()
    )


# -----------------------------
# REVIEW DEDUPLICATION
# -----------------------------

def remove_duplicates(reviews):
    """Deduplicate by (source, review_id) and normalized (source, title, text)."""
    unique = []
    seen_ids = set()
    seen_content = set()

    for review in reviews:

        review_id = review.get("review_id")

        source = review.get("source")

        if not review_id or not source:
            continue

        norm_source = str(source).strip().lower()
        id_key = (norm_source, str(review_id).strip())
        if id_key in seen_ids:
            continue

        norm_title = " ".join(str(review.get("review_title") or "").casefold().split())
        norm_text = " ".join(str(review.get("review_text") or "").casefold().split())
        content_key = (norm_source, norm_title, norm_text) if (norm_title or norm_text) else None
        if content_key and content_key in seen_content:
            continue

        seen_ids.add(id_key)
        if content_key:
            seen_content.add(content_key)

        unique.append(review)

    return unique


# -----------------------------
# GROQ CANDIDATE SELECTION
# -----------------------------

async def select_product_candidates(
    brand,
    product_name,
    candidates,
):

    if not candidates:
        return []

    deterministic_matches = []
    ambiguous_candidates = []

    for index, candidate in enumerate(candidates):
        accepted, score, reason = deterministic_candidate_identity(
            brand,
            product_name,
            candidate,
        )

        print(
            f"[Candidate] {candidate.get('url')} — "
            f"{reason} (score={score:.2f})"
        )

        if accepted is True:
            deterministic_matches.append(candidate)
        elif accepted is None:
            ambiguous_candidates.append((index, candidate))

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:

        print(
            "[Groq] GROQ_API_KEY missing. "
            "Using deterministic candidate matches only."
        )

        return deterministic_matches

    if not ambiguous_candidates:
        print(
            "[Candidate] No ambiguous candidates; "
            "Groq confirmation skipped."
        )
        return deterministic_matches

    client = AsyncGroq(
        api_key=api_key,
        timeout=float(
            os.getenv("CANDIDATE_MATCH_TIMEOUT_SECONDS", "20")
        ),
        max_retries=1,
    )

    payload = []
    payload_indexes = []

    for index, item in ambiguous_candidates:
        payload_indexes.append(index)

        payload.append(

            {
                "id": index,

                "website": item.get(
                    "website",
                    ""
                ),

                "title": item.get(
                    "title",
                    ""
                ),

                "url": item["url"],

                "description": item.get(
                    "description",
                    ""
                )[:700],

                "source_type": item.get(
                    "source_type",
                    "marketplace"
                ),
            }

        )

    system_prompt = """
You are an ecommerce product identity matching assistant.

Select candidates that refer to the product requested by the user.

Rules:
- Match the brand and product type.
- Match important ingredients or active components.
- Match concentration and quantity when explicitly requested.
- Allow capitalization, spelling and word-order differences.
- Reject unrelated products, bundles and combos.
- Reject different concentrations when concentration is specified.
- Reject different product types.
- Do not invent candidates.
- Return only supplied numeric IDs.
- If no product can be confidently matched, return an empty list.

Official collection pages:
- A relevant official collection page may be selected
  because its individual product links will be checked later.

Return only valid JSON:

{
    "matching_ids": [0, 1]
}
"""

    user_prompt = f"""
Requested brand: {brand}

Requested product: {product_name}

Candidates:
{json.dumps(payload, ensure_ascii=False)}
"""

    try:

        print(
            "\n[Groq] Matching discovered "
            "product candidates..."
        )

        response = await client.chat.completions.create(

            model=os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b",
            ),

            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],

            response_format={
                "type": "json_object"
            },

            temperature=0,

            max_completion_tokens=1500,
        )

        result = json.loads(
            response.choices[0].message.content
        )

        matching_ids = result.get(
            "matching_ids",
            []
        )

        if not isinstance(matching_ids, list):
            raise ValueError(
                "Invalid matching_ids"
            )

        selected = []

        seen_ids = set()

        selected = list(deterministic_matches)
        selected_ids = {
            id(candidate)
            for candidate in selected
        }

        for value in matching_ids:

            if isinstance(value, bool):
                continue

            try:
                index = int(value)

            except (TypeError, ValueError):
                continue

            if not 0 <= index < len(payload_indexes):
                continue

            original_index = payload_indexes[index]

            if original_index in seen_ids:
                continue

            seen_ids.add(original_index)

            candidate = candidates[original_index]

            if id(candidate) not in selected_ids:
                selected.append(candidate)
                selected_ids.add(id(candidate))

        print(
            f"[Groq] Ambiguous candidates confirmed: "
            f"{len(seen_ids)}"
        )

        print(
            f"[Candidate] Final verified candidates: "
            f"{len(selected)}"
        )

        return selected

    except Exception as error:

        print(
            f"[Groq] Candidate matching failed: "
            f"{error}. Using deterministic matches only."
        )

        return deterministic_matches


# -----------------------------
# OFFICIAL COLLECTION PAGE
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

        browser, context, page = await launch(
            playwright
        )

        try:

            await page.goto(

                collection_url,

                wait_until="domcontentloaded",

                timeout=30000,
            )

            try:

                await page.locator(
                    "a[href*='/products/']"
                ).first.wait_for(
                    timeout=10000
                )

            except Exception:

                pass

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

                normalized = normalize_url(
                    full_url
                )

                if normalized in seen:
                    continue

                seen.add(normalized)

                product_links.append(

                    {
                        "website": official_domain,

                        "url": full_url,

                        "title": link.get(
                            "title",
                            ""
                        ),

                        "description": "",

                        "source_type": "official",
                    }

                )

                if len(product_links) >= 40:
                    break

        finally:

            await browser.close()

    return product_links


async def select_official_products(
    brand,
    product_name,
    product_links,
):

    selected = await select_product_candidates(

        brand,

        product_name,

        product_links,
    )

    return [
        item["url"]
        for item in selected
    ]


async def resolve_official_urls(
    brand,
    product_name,
    url,
    user_provided=False,
):

    if user_provided or looks_like_product(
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
        "[Official] Extracting product links..."
    )

    product_links = (

        await extract_official_product_links(
            url
        )

    )

    print(
        f"[Official] Product candidates: "
        f"{len(product_links)}"
    )

    matching_urls = await select_official_products(

        brand,

        product_name,

        product_links,
    )

    print(
        f"[Official] Matching products: "
        f"{len(matching_urls)}"
    )

    return matching_urls[:MAX_URLS_PER_SITE]


# -----------------------------
# COLLECT ONE WEBSITE
# -----------------------------

async def collect_from_website(
    website,
    candidates,
    brand,
    product_name,
    semaphore,
):

    site_reviews = []

    failed_urls = []

    empty_urls = []

    requested_variant = extract_variant(
        product_name
    )

    # Keep a maximum number of product pages
    # per website to control demo latency.

    candidates = candidates[:MAX_URLS_PER_SITE]

    async with semaphore:

        for product in candidates:

            url = product["url"]

            try:

                if website == "official":

                    product_urls = await resolve_official_urls(

                        brand,

                        product_name,

                        url,

                        user_provided=bool(product.get("user_provided")),
                    )

                else:

                    product_urls = [url]

                if not product_urls:

                    empty_urls.append(

                        {
                            "website": website,
                            "url": url,
                            "reason": "No matching product page",
                        }

                    )

                    continue

                for product_url in product_urls:

                    discovered_product = {

                        **product,

                        "url": product_url,
                    }

                    if (
                        not product.get("user_provided")
                        and not matches_requested_variant(
                            requested_variant,
                            discovered_product,
                        )
                    ):

                        print(
                            f"[{website}] Variant mismatch: "
                            f"{product_url}"
                        )

                        continue

                    print(
                        f"\n[{website}] Collecting: "
                        f"{product_url}"
                    )

                    try:

                        if website == "official":

                            reviews = await collect_official(

                                brand=brand,

                                product_name=product_name,

                                product_url=product_url,

                                max_pages=MAX_REVIEW_PAGES,
                            )

                        else:

                            collector = COLLECTORS[
                                website
                            ]

                            reviews = await collector(

                                product_url=product_url,

                                brand=brand,

                                product_name=product_name,

                                max_pages=MAX_REVIEW_PAGES,
                            )

                        if not reviews:

                            empty_urls.append(

                                {
                                    "website": website,
                                    "url": product_url,
                                    "reason": "Collector returned no reviews",
                                }

                            )

                            print(
                                f"[{website}] No reviews collected"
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
                                and str(review_variant).strip().lower()
                                != str(requested_variant).strip().lower()
                            ):

                                continue

                            accepted.append(review)

                        site_reviews.extend(
                            accepted
                        )

                        print(
                            f"[{website}] Accepted reviews: "
                            f"{len(accepted)}"
                        )

                    except Exception as error:

                        traceback.print_exc()

                        failed_urls.append(

                            {
                                "website": website,

                                "url": product_url,

                                "error": str(error),
                            }

                        )

                        print(
                            f"[{website}] Collection failed: "
                            f"{error}"
                        )

            except Exception as error:

                traceback.print_exc()

                failed_urls.append(

                    {
                        "website": website,

                        "url": url,

                        "error": str(error),
                    }

                )

                print(
                    f"[{website}] Failed: {error}"
                )

    return {

        "website": website,

        "reviews": site_reviews,

        "failed_urls": failed_urls,

        "empty_urls": empty_urls,
    }


# -----------------------------
# MAIN COLLECTION AGENT
# -----------------------------

async def collection_agent(
    brand,
    product_name,
    discovered_products,
):

    print(
        "\n========== COLLECTION AGENT =========="
    )

    print(
        f"Brand: {brand}"
    )

    print(
        f"Product: {product_name}"
    )

    print(
        f"Requested variant: "
        f"{extract_variant(product_name)}"
    )

    # -----------------------------
    # VALIDATE DISCOVERED URLS
    # -----------------------------

    candidates = []

    seen_urls = set()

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

        if website != "official" and not product.get("user_provided"):

            if not looks_like_product(
                url,
                website,
            ):

                print(
                    f"Skipping non-product: {url}"
                )

                continue

        normalized = normalize_url(url)

        if normalized in seen_urls:
            continue

        seen_urls.add(normalized)

        candidates.append(

            {
                **product,

                "website": website,
            }

        )

    print(
        f"Valid candidate URLs: {len(candidates)}"
    )

    # -----------------------------
    # PRODUCT IDENTITY FILTER
    # -----------------------------

    matched_candidates = (

        await select_product_candidates(

            brand,

            product_name,

            candidates,
        )

    )

    # -----------------------------
    # GROUP BY WEBSITE
    # -----------------------------

    grouped_candidates = defaultdict(list)

    for candidate in matched_candidates:

        website = candidate["website"]

        grouped_candidates[website].append(
            candidate
        )

    # -----------------------------
    # CONTROLLED PARALLEL COLLECTION
    # -----------------------------

    semaphore = asyncio.Semaphore(
        max(1, MAX_PARALLEL_SITES)
    )

    tasks = []

    for website, items in grouped_candidates.items():

        tasks.append(

            collect_from_website(

                website=website,

                candidates=items,

                brand=brand,

                product_name=product_name,

                semaphore=semaphore,
            )

        )

    site_results = []

    if tasks:

        site_results = await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

    all_reviews = []

    failed_urls = []

    empty_urls = []

    for website, result in zip(grouped_candidates, site_results):

        if isinstance(result, Exception):

            traceback.print_exception(type(result), result, result.__traceback__)

            failed_urls.append(

                {
                    "website": website,

                    "url": "",

                    "error": str(result),
                }

            )

            continue

        all_reviews.extend(
            result["reviews"]
        )

        failed_urls.extend(
            result["failed_urls"]
        )

        empty_urls.extend(
            result["empty_urls"]
        )

    # -----------------------------
    # REMOVE DUPLICATES & COUNT BEFORE/AFTER
    # -----------------------------

    before_dedup_counts = Counter(
        str(review.get("source") or "unknown").lower()
        for review in all_reviews
    )

    all_reviews = remove_duplicates(
        all_reviews
    )

    after_dedup_counts = Counter(
        str(review.get("source") or "unknown").lower()
        for review in all_reviews
    )

    review_image_counts = Counter()
    for review in all_reviews:
        imgs = review.get("review_images") or []
        if imgs:
            review_image_counts[str(review.get("source") or "unknown").lower()] += len(imgs)

    # Prefer official product image over marketplace image using ranked validator.
    image_candidates = []
    seen_img_urls = set()
    for review in all_reviews:
        img_url = review.get("product_image")
        if not img_url or img_url in seen_img_urls:
            continue
        seen_img_urls.add(img_url)
        img_source = str(review.get("product_image_source") or review.get("source") or "")
        image_candidates.append(
            {
                "url": img_url,
                "source": img_source,
                "source_type": "marketplace" if is_marketplace_source(img_source) else "official",
                "origin": "marketplace" if is_marketplace_source(img_source) else "product_gallery",
                "page_url": review.get("source_url") or "",
            }
        )

    best_image = select_best_product_image(
        image_candidates,
        product_name=product_name,
    )
    product_image = best_image.get("image_url")
    product_image_source = best_image.get("image_source")
    product_image_status = best_image.get("image_status", "unavailable")

    if product_image:
        save_cached_product_image(
            brand,
            product_name,
            product_image,
            product_image_source,
        )

    source_diagnostics = {}
    all_sources = sorted(
        set(before_dedup_counts.keys())
        | set(after_dedup_counts.keys())
        | {str(item.get("website") or "").lower() for item in empty_urls if item.get("website")}
        | {str(item.get("website") or "").lower() for item in failed_urls if item.get("website")}
    )
    for src in all_sources:
        src_empty = [item for item in empty_urls if str(item.get("website") or "").lower() == src]
        src_failed = [item for item in failed_urls if str(item.get("website") or "").lower() == src]
        count_after = int(after_dedup_counts.get(src, 0))
        if count_after > 0:
            status = "collected"
        elif src_failed:
            status = "failed"
        elif src_empty:
            status = "no_reviews_exposed"
        else:
            status = "not_found"
        source_diagnostics[src] = {
            "status": status,
            "before_dedup": int(before_dedup_counts.get(src, 0)),
            "after_dedup": count_after,
            "review_images": int(review_image_counts.get(src, 0)),
            "empty_reasons": [item.get("reason", "") for item in src_empty],
            "errors": [item.get("error", "") for item in src_failed],
        }

    # -----------------------------
    # SAVE TO POSTGRESQL
    # -----------------------------

    if all_reviews:

        db_result = await asyncio.to_thread(

            save_reviews_to_db,

            all_reviews,
        )

    else:

        db_result = {

            "inserted": 0,

            "duplicates": 0,

            "skipped": 0,
        }

    # -----------------------------
    # FINAL SUMMARY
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

    print(
        "\n========== SOURCE-WISE REVIEWS (BEFORE -> AFTER DEDUP) =========="
    )

    for source, info in source_diagnostics.items():

        print(
            f"{source}: {info['before_dedup']} -> {info['after_dedup']} "
            f"(status={info['status']}, review_images={info['review_images']})"
        )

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

            print("-" * 40)

    if empty_urls:

        print(
            "\n========== EMPTY URLS =========="
        )

        for item in empty_urls:

            print(
                f"{item['website']}: "
                f"{item['url']} — "
                f"{item.get('reason', '')}"
            )

    return {

        "reviews": all_reviews,

        "product_image": product_image,

        "product_image_source": product_image_source,

        "product_image_status": product_image_status,

        "source_diagnostics": source_diagnostics,

        "failed_urls": failed_urls,

        "empty_urls": empty_urls,

        "database_result": db_result,

        "discovered_count": len(discovered_products),

        "candidate_count": len(candidates),

        "matched_count": len(matched_candidates),
    }


# -----------------------------
# RUN COLLECTION
# -----------------------------

async def run_collection(
    brand,
    product_name,
    product_url="",
):

    discovery_started = time.perf_counter()

    discovered_products = await asyncio.to_thread(

        discovery_agent,

        brand,

        product_name,
    )

    if product_url:
        discovered_products.insert(
            0,
            {
                "website": urlparse(product_url).hostname or "",
                "title": f"{brand} {product_name}",
                "url": product_url,
                "description": "User-provided product URL",
                "user_provided": True,
                "source_type": (
                    "marketplace"
                    if any(
                        host == domain
                        or host.endswith("." + domain)
                        for domain in COLLECTORS
                        for host in [
                            (urlparse(product_url).hostname or "").lower()
                        ]
                    )
                    else "official"
                ),
            },
        )

    print(
        f"[Discovery] Duration: "
        f"{round(time.perf_counter() - discovery_started, 2)}s"
    )

    print(
        f"\nDiscovered URLs: "
        f"{len(discovered_products)}"
    )

    collection_started = time.perf_counter()

    result = await collection_agent(

        brand=brand,

        product_name=product_name,

        discovered_products=discovered_products,
    )

    print(
        f"[Collection] Duration: "
        f"{round(time.perf_counter() - collection_started, 2)}s"
    )

    return result


# -----------------------------
# STANDALONE TEST
# -----------------------------

if __name__ == "__main__":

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