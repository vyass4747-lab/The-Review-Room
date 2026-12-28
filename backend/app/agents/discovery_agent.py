import os
import json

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


def extract_domain(url):

    try:

        domain = urlparse(url).hostname or ""

        domain = domain.lower()

        if domain.startswith("www."):
            domain = domain[4:]

        return domain

    except Exception:

        return ""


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
        api_key=api_key
    )

    candidate_data = [

        {

            "domain": extract_domain(
                candidate["url"]
            ),

            "title": candidate.get(
                "title", ""
            ),

            "url": candidate["url"],

            "description": candidate.get(
                "description", ""
            ),

        }

        for candidate in candidates

    ]

    prompt = f"""
You are an ecommerce website verification assistant.

Brand: {brand}

Product: {product_name}

Analyze the supplied search results.

Identify the genuine official website of the brand.

Rules:

- The website must be owned or operated by the brand.
- Reject third-party ecommerce marketplaces.
- Reject news websites.
- Reject blogs.
- Reject social media websites.
- Reject coupon and affiliate websites.
- Reject unrelated brands.
- Use the domain, title, URL and description as evidence.
- Do not guess an official website without evidence.
- Do not invent domains.
- Return an empty list if the official website is uncertain.
- Return domains only from the supplied candidates.

Return ONLY a valid JSON object:

{{
    "official_domains": []
}}
"""

    try:

        print("\n[Groq] Verifying official websites...")

        response = client.chat.completions.create(

            model=os.getenv(
                "GROQ_MODEL",
                "llama-3.3-70b-versatile"
            ),

            messages=[

                {

                    "role": "system",

                    "content": prompt,

                },

                {

                    "role": "user",

                    "content": json.dumps(
                        candidate_data,
                        ensure_ascii=False
                    ),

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
            "official_domains", []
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

            # Accept only domains that were
            # actually returned by Tavily.

            if domain not in candidate_domains:

                continue

            if domain in SUPPORTED_WEBSITES:

                continue

            verified_domains.add(domain)

        print(
            f"[Groq] Verified official domains: "
            f"{verified_domains}"
        )

        return verified_domains

    except Exception as error:

        print(
            f"[Groq] Official website "
            f"verification failed: {error}"
        )

        return set()


def discovery_agent(brand, product_name):

    discovered_products = []

    official_candidates = []

    seen_urls = set()

    print("\n========== DISCOVERY ==========")

    # --------------------------------
    # MARKETPLACE DISCOVERY
    # --------------------------------

    for domain, website_name in SUPPORTED_WEBSITES.items():

        query = (

            f"{brand} {product_name} "

            f"{website_name} India product page"

        )

        print(f"\nSearching {website_name}...")

        try:

            response = tavily.search(

                query=query,

                search_depth="advanced",

                max_results=5,

                include_domains=[domain],

            )

            results = response.get(
                "results", []
            )

            for result in results:

                url = result.get("url")

                if not url or url in seen_urls:

                    continue

                seen_urls.add(url)

                discovered_products.append(

                    {

                        "website": domain,

                        "title": result.get(
                            "title", ""
                        ),

                        "url": url,

                        "description": result.get(
                            "content", ""
                        ),

                        "source_type": "marketplace",

                    }

                )

        except Exception as error:

            print(

                f"Discovery failed for "

                f"{website_name}: {error}"

            )

    # --------------------------------
    # DYNAMIC OFFICIAL WEBSITE
    # DISCOVERY
    # --------------------------------

    official_query = (

        f"{brand} {product_name} "

        f"official brand website "

        f"India original product buy online"

    )

    print("\nSearching official brand website...")

    try:

        response = tavily.search(

            query=official_query,

            search_depth="advanced",

            max_results=8,

        )

        results = response.get(
            "results", []
        )

        for result in results:

            url = result.get("url")

            if not url or url in seen_urls:

                continue

            domain = extract_domain(url)

            if not domain:

                continue

            # Marketplaces are handled separately.

            if domain in SUPPORTED_WEBSITES:

                continue

            seen_urls.add(url)

            official_candidates.append(

                {

                    "website": domain,

                    "title": result.get(
                        "title", ""
                    ),

                    "url": url,

                    "description": result.get(
                        "content", ""
                    ),

                }

            )

            print(
                f"Official candidate: {domain}"
            )

            print(f"URL: {url}")

    except Exception as error:

        print(

            f"Official website discovery "

            f"failed: {error}"

        )

    # --------------------------------
    # GROQ OFFICIAL WEBSITE
    # VERIFICATION
    # --------------------------------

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

                "website": domain,

                "title": candidate["title"],

                "url": candidate["url"],

                "description": candidate[
                    "description"
                ],

                "source_type": "official",

            }

        )

        print(
            f"\nOfficial website confirmed: "
            f"{domain}"
        )

        print(
            f"URL: {candidate['url']}"
        )

    # --------------------------------
    # FINAL RESULTS
    # --------------------------------

    print(

        "\n========== DISCOVERED PRODUCTS =========="

    )

    for product in discovered_products:

        print(

            f"\nWebsite: {product['website']}"

        )

        print(

            f"Source Type: {product['source_type']}"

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
    )

    product_name = input(
        "Enter product name: "
    )

    discovery_agent(

        brand,

        product_name,

    )