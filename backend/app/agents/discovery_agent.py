import hashlib
import os
import json
import re
import time

from concurrent.futures import ThreadPoolExecutor, wait, ALL_COMPLETED
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient
from groq import Groq


load_dotenv()


tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


SUPPORTED_WEBSITES = {
    "amazon.in": "Amazon",
    "flipkart.com": "Flipkart",
    "nykaa.com": "Nykaa",
    "purplle.com": "Purplle",
    "myntra.com": "Myntra",
}

DISCOVERY_TIMEOUT_SECONDS = float(
    os.getenv("DISCOVERY_TIMEOUT_SECONDS", "25")
)


def extract_domain(url):

    try:

        domain = urlparse(url).hostname or ""

        domain = domain.lower()

        if domain.startswith("www."):
            domain = domain[4:]

        return domain

    except Exception:

        return ""


def is_marketplace(domain):

    return any(
        domain == supported
        or domain.endswith("." + supported)
        for supported in SUPPORTED_WEBSITES
    )


SOCIAL_DOMAINS = {
    "instagram.com": "Instagram",
    "m.instagram.com": "Instagram",
    "youtube.com": "YouTube",
    "m.youtube.com": "YouTube",
    "youtu.be": "YouTube",
    "x.com": "X (Twitter)",
    "twitter.com": "X (Twitter)",
}


def _social_platform(url):
    domain = extract_domain(url)
    return SOCIAL_DOMAINS.get(domain)


def _is_direct_social_content_url(url):
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = parsed.path.lower()
    if host in {"instagram.com", "m.instagram.com"}:
        return bool(re.search(r"/(?:p|reel)/[^/]+", path))
    if host in {"youtube.com", "m.youtube.com"}:
        return "/watch" in path or "/shorts/" in path or "/live/" in path
    if host == "youtu.be":
        return bool(path.strip("/"))
    if host in {"x.com", "twitter.com"}:
        return bool(re.search(r"/[^/]+/status/\d+", path))
    return False


def _social_relevance_score(brand, product_name, result):
    brand_tokens = {
        token for token in re.findall(r"[a-z0-9]+", str(brand).casefold())
        if len(token) >= 3
    }
    product_tokens = {
        token for token in re.findall(r"[a-z0-9]+", str(product_name).casefold())
        if len(token) >= 3
    }
    searchable = " ".join(
        [
            str(result.get("title") or ""),
            str(result.get("content") or ""),
            str(result.get("url") or ""),
        ]
    ).casefold()
    searchable_tokens = set(re.findall(r"[a-z0-9]+", searchable))
    brand_match = not brand_tokens or bool(brand_tokens.intersection(searchable_tokens))
    overlap = (
        len(product_tokens.intersection(searchable_tokens)) / len(product_tokens)
        if product_tokens
        else 0.0
    )
    if not brand_match:
        return 0.0
    return overlap


def discover_social_content(brand, product_name, max_results=5):
    """Discover publicly searchable social posts without scraping restricted pages."""
    platform_queries = (
        ("Instagram", f'"{brand}" "{product_name}" Instagram post reel review'),
        ("YouTube", f'"{brand}" "{product_name}" YouTube review video'),
        ("X (Twitter)", f'"{brand}" "{product_name}" X post discussion'),
    )
    raw_results = []
    for platform_name, query in platform_queries:
        platform_results = search_tavily(query, max_results=max_results)
        for result in platform_results:
            result["_requested_platform"] = platform_name
        raw_results.extend(platform_results)

    discovered = []
    seen = set()

    for result in raw_results:
        url = str(result.get("url") or "").strip()
        platform = _social_platform(url)
        if not platform:
            platform = result.get("_requested_platform")
        if not platform or not _is_direct_social_content_url(url) or url in seen:
            continue
        score = _social_relevance_score(brand, product_name, result)
        if score < 0.15:
            continue
        seen.add(url)
        discovered.append(
            {
                "platform": platform,
                "post_url": url,
                "external_post_id": hashlib.sha256(url.encode("utf-8")).hexdigest(),
                "title": str(result.get("title") or "").strip(),
                "content": str(result.get("content") or "").strip(),
                "creator_name": None,
                "publication_date": None,
                "engagement_metrics": {},
                "source_type": "unclear",
                "product_match_confidence": round(score, 3),
                "comments": [],
                "collection_status": "discovered_only",
            }
        )

    return discovered


def search_tavily(
    query,
    max_results=3,
    include_domains=None,
):

    try:

        kwargs = {
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
        }

        if include_domains:

            kwargs["include_domains"] = include_domains

        response = tavily.search(**kwargs)

        return response.get("results", [])

    except Exception as error:

        print(
            f"[Discovery] Search failed: {error}"
        )

        return []


NON_OFFICIAL_DOMAINS = (
    "reddit.com", "youtube.com", "youtu.be", "instagram.com", "facebook.com",
    "twitter.com", "x.com", "linkedin.com", "pinterest.com", "tiktok.com",
    "quora.com", "medium.com", "wikipedia.org", "blogspot.com", "wordpress.com",
    "incidecoder.com", "skinsort.com", "stylecraze.com", "healthline.com",
    "medicalnewstoday.com", "byrdie.com", "allure.com", "vogue.in", "elle.in",
    "cosmopolitan.in", "nykaabeautyblog", "amazon.com", "sephora.com", "ulta.com",
    "bigbasket.com", "blinkit.com", "zepto.com", "swiggy.com", "jiomart.com",
    "1mg.com", "pharmeasy.in", "apollopharmacy.in", "netmeds.com", "meesho.com",
    "ajio.com", "tatacliq.com", "snapdeal.com", "firstcry.com", "tira.com",
    "tirabeauty.com", "smytten.com", "foxy.in", "maccaron.in", "sublime",
)

BLOG_OR_ARTICLE_PATHS = (
    "/blog/", "/blogs/", "/article/", "/articles/", "/news/", "/journal/",
    "/magazine/", "/guide/", "/guides/", "/press/", "/about", "/contact",
    "/faq", "/privacy", "/terms", "/careers", "/login", "/account", "/cart",
    "/ingredients/", "/glossary/",
)


def is_non_official_domain(domain):
    d = str(domain or "").lower().removeprefix("www.")
    if not d:
        return True
    return any(
        blocked in d or d == blocked or d.endswith("." + blocked)
        for blocked in NON_OFFICIAL_DOMAINS
    )


def _is_blog_or_info_url(url):
    path = urlparse(url).path.lower()
    return any(marker in path for marker in BLOG_OR_ARTICLE_PATHS)


def _official_url_priority(candidate):
    """Lower tuple is higher priority: product page > collection > homepage > other."""
    url = candidate.get("url") or ""
    path = urlparse(url).path.lower()
    if re.search(r"/(?:products?|p|pd|item)/[^/]+", path):
        return (0, len(path))
    if "/collections/" in path:
        return (1, len(path))
    if path in ("", "/"):
        return (3, 0)
    return (2, len(path))


def deterministic_official_domains(
    brand,
    candidates,
):
    brand_compact = re.sub(
        r"[^a-z0-9]+",
        "",
        str(brand).casefold(),
    )
    brand_tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", str(brand).casefold())
        if len(tok) >= 3 and tok not in {"the", "and", "india", "beauty", "skin", "care", "official"}
    ]

    if not brand_compact:
        return set()

    verified = set()

    for candidate in candidates:
        domain = extract_domain(candidate["url"])
        if not domain or is_non_official_domain(domain) or is_marketplace(domain):
            continue

        # Strip TLD and common prefixes like shop./store./get./be.
        host_label = domain.split(".")[0]
        host_compact = re.sub(r"[^a-z0-9]+", "", host_label)
        domain_compact = re.sub(r"[^a-z0-9]+", "", domain)

        # Exact/prefix/brand-prefix matches (handles e.g. beminimalist.co, getwishcare.com, shop.<brand>.in)
        if (
            host_compact == brand_compact
            or domain_compact.startswith(brand_compact)
            or host_compact in {f"be{brand_compact}", f"get{brand_compact}", f"try{brand_compact}", f"shop{brand_compact}", f"my{brand_compact}", f"the{brand_compact}"}
            or (brand_compact in host_compact and len(brand_compact) >= 5)
            or (len(brand_tokens) >= 2 and all(tok in domain_compact for tok in brand_tokens))
        ):
            verified.add(domain)

    return verified


def verify_official_websites(
    brand,
    product_name,
    candidates,
):

    if not candidates:
        return set()

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:

        print("[Groq] GROQ_API_KEY not found")

        return set()

    client = Groq(
        api_key=api_key,
        timeout=float(
            os.getenv("OFFICIAL_VERIFY_TIMEOUT_SECONDS", "20")
        ),
        max_retries=1,
    )

    candidate_data = [
        {
            "domain": extract_domain(
                candidate["url"]
            ),
            "title": candidate.get("title", ""),
            "url": candidate["url"],
            "description": candidate.get(
                "description",
                ""
            )[:1000],
        }
        for candidate in candidates
    ]

    system_prompt = """
You are an ecommerce website verification assistant.

Identify the genuine official website of the requested brand.

Rules:
- Select only websites owned or operated by the brand.
- Reject marketplaces, retailers, news, blogs and social media.
- Reject unrelated brands.
- Use only the supplied search evidence.
- Do not invent domains.
- Return an empty list if uncertain.

Return only valid JSON:

{
    "official_domains": []
}
"""

    user_prompt = f"""
Brand: {brand}

Product: {product_name}

Candidates:
{json.dumps(candidate_data, ensure_ascii=False)}
"""

    try:

        print("[Groq] Verifying official websites...")

        response = client.chat.completions.create(

            model=os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b"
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

        )

        result = json.loads(
            response.choices[0].message.content
        )

        returned_domains = result.get(
            "official_domains",
            []
        )

        if not isinstance(returned_domains, list):
            return set()

        candidate_domains = {
            extract_domain(candidate["url"])
            for candidate in candidates
        }

        verified_domains = set()

        for domain in returned_domains:

            if not isinstance(domain, str):
                continue

            domain = domain.lower().strip()

            if domain.startswith("www."):
                domain = domain[4:]

            if domain not in candidate_domains:
                continue

            if is_marketplace(domain):
                continue

            verified_domains.add(domain)

        print(
            f"[Groq] Verified official domains: "
            f"{verified_domains}"
        )

        return verified_domains

    except Exception as error:

        print(
            f"[Groq] Official verification failed: "
            f"{error}"
        )

        return set()


def discovery_agent(
    brand,
    product_name,
):

    discovered_products = []

    official_candidates = []

    seen_urls = set()

    print("\n========== DISCOVERY ==========")

    print(f"Brand: {brand}")

    print(f"Product: {product_name}")

    # -----------------------------
    # PREPARE SEARCH TASKS
    # -----------------------------

    search_tasks = {}

    for domain, website_name in SUPPORTED_WEBSITES.items():

        query = (
            f"{brand} {product_name} "
            f"{website_name} India buy product"
        )

        search_tasks[domain] = {
            "query": query,
            "max_results": 3,
            "include_domains": [domain],
        }

    search_tasks["official"] = {

        "query": (
            f"{brand} {product_name} "
            f"official website product buy India"
        ),

        "max_results": 8,

        "include_domains": None,
    }

    search_tasks["official_product"] = {

        "query": (
            f'"{brand}" "{product_name}" inurl:products'
        ),

        "max_results": 5,

        "include_domains": None,
    }

    # -----------------------------
    # PARALLEL TAVILY DISCOVERY
    # -----------------------------

    search_results = {}

    print(
        "\nSearching marketplaces and official "
        "website in parallel..."
    )

    executor = ThreadPoolExecutor(
        max_workers=7
    )

    futures = {

        executor.submit(
            search_tavily,
            task["query"],
            task["max_results"],
            task["include_domains"],
        ): source

        for source, task in search_tasks.items()
    }

    done, pending = wait(
        futures,
        timeout=DISCOVERY_TIMEOUT_SECONDS,
        return_when=ALL_COMPLETED,
    )

    for future in done:
        source = futures[future]

        try:

            search_results[source] = future.result()

            print(
                f"[Discovery] {source}: "
                f"{len(search_results[source])} results"
            )

        except Exception as error:

            print(
                f"[Discovery] {source} failed: "
                f"{error}"
            )

            search_results[source] = []

    for future in pending:
        source = futures[future]
        print(
            f"[Discovery] {source} timed out "
            f"after {DISCOVERY_TIMEOUT_SECONDS}s"
        )
        search_results[source] = []

    executor.shutdown(
        wait=False,
        cancel_futures=True,
    )

    # -----------------------------
    # MARKETPLACE RESULTS
    # -----------------------------

    for domain in SUPPORTED_WEBSITES:

        for result in search_results.get(
            domain,
            []
        ):

            url = result.get("url")

            if not url:
                continue

            if url in seen_urls:
                continue

            seen_urls.add(url)

            discovered_products.append(

                {
                    "website": domain,

                    "title": result.get(
                        "title",
                        ""
                    ),

                    "url": url,

                    "description": result.get(
                        "content",
                        ""
                    ),

                    "source_type": "marketplace",
                }

            )

    # -----------------------------
    # OFFICIAL WEBSITE CANDIDATES
    # -----------------------------

    raw_official_results = (
        list(search_results.get("official_product", []))
        + list(search_results.get("official", []))
    )

    for result in raw_official_results:

        url = result.get("url")

        if not url:
            continue

        if url in seen_urls:
            continue

        domain = extract_domain(url)

        if not domain:
            continue

        if is_marketplace(domain) or is_non_official_domain(domain):
            continue

        if _is_blog_or_info_url(url):
            print(f"Skipping official blog/info URL: {url}")
            continue

        seen_urls.add(url)

        official_candidates.append(

            {
                "website": domain,

                "title": result.get(
                    "title",
                    ""
                ),

                "url": url,

                "description": result.get(
                    "content",
                    ""
                ),
            }

        )

        print(
            f"Official candidate: {domain} ({url})"
        )

    # Prefer direct product pages ahead of collection pages and homepages.
    official_candidates.sort(key=_official_url_priority)

    deterministic_domains = deterministic_official_domains(
        brand,
        official_candidates,
    )

    if deterministic_domains:
        verified_domains = deterministic_domains
        print(
            f"[Discovery] Deterministic official "
            f"domains: {verified_domains}"
        )
    else:
        verified_domains = verify_official_websites(

            brand=brand,

            product_name=product_name,

            candidates=official_candidates,
        )

    for candidate in official_candidates:

        domain = extract_domain(
            candidate["url"]
        )

        if domain not in verified_domains:
            continue

        discovered_products.append(

            {
                **candidate,

                "source_type": "official",
            }

        )

        print(
            f"[Discovery] Official website "
            f"confirmed: {domain}"
        )

    # -----------------------------
    # FINAL RESULTS
    # -----------------------------

    print(
        "\n========== DISCOVERED PRODUCTS =========="
    )

    for product in discovered_products:

        print(
            f"\nWebsite: {product['website']}"
        )

        print(
            f"Type: {product['source_type']}"
        )

        print(
            f"Title: {product['title']}"
        )

        print(
            f"URL: {product['url']}"
        )

    print(
        f"\nTotal discovered URLs: "
        f"{len(discovered_products)}"
    )

    return discovered_products


if __name__ == "__main__":

    brand = input(
        "Enter brand: "
    ).strip()

    product_name = input(
        "Enter product name: "
    ).strip()

    discovery_agent(
        brand,
        product_name,
    )