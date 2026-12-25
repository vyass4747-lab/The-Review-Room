import os

from dotenv import load_dotenv
from tavily import TavilyClient
from urllib.parse import urlparse


load_dotenv()


def discovery_agent(brand, product_name):
    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY not found in .env"
        )

    client = TavilyClient(
        api_key=api_key
    )

    query = (
        f"Buy {brand} {product_name} "
        "online in India. "
        "Find exact ecommerce product listings "
        "with product variants and prices."
    )

    response = client.search(
        query=query,
        search_depth="advanced",
        max_results=15,
        auto_parameters=False,
    )

    products = []

    for result in response.get("results", []):
        url = result.get("url")

        if not url:
            continue

        website = (
            urlparse(url)
            .netloc
            .lower()
            .removeprefix("www.")
        )

        products.append(
            {
                "website": website,
                "title": result.get("title", ""),
                "url": url,
                "description": result.get(
                    "content",
                    "",
                ),
            }
        )

    return products