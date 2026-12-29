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


def deterministic_official_domains(
    brand,
    candidates,
):
    brand_compact = re.sub(
        r"[^a-z0-9]+",
        "",
        str(brand).casefold(),
    )

    if not brand_compact:
        return set()

    verified = set()

    for candidate in candidates:
        domain = extract_domain(candidate["url"])
        domain_compact = re.sub(
            r"[^a-z0-9]+",
            "",
            domain,
        )

        if domain_compact.startswith(brand_compact):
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
            f"official brand website India "
            f"buy original product"
        ),

        "max_results": 6,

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
        max_workers=6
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

    for result in search_results.get(
        "official",
        []
    ):

        url = result.get("url")

        if not url:
            continue

        if url in seen_urls:
            continue

        domain = extract_domain(url)

        if not domain:
            continue

        if is_marketplace(domain):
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
            f"Official candidate: {domain}"
        )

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