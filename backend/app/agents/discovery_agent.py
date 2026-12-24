from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv()
from urllib.parse import urlparse

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

tavily_client = TavilyClient(api_key = TAVILY_API_KEY)

def discovery_agent(brand: str, product_name: str):

    query = (
        f"Buy {brand} {product_name} online in India. "
        f"Find ecommerce product listings with prices."
    )

    response = tavily_client.search(
        query=query,
        search_depth="advanced",
        max_results=20,
        auto_parameters=False
    )

    products = []

    for result in response["results"]:

        url = result["url"]
        website = urlparse(url).netloc.removeprefix("www.")

        products.append({
            "website": website,
            "title": result["title"],
            "url": url,
            "description": result["content"]
        })

    return products

if __name__ == '__main__':
    result = discovery_agent('minimalist','vitamic C serum')

    for product in result:

        print("Website:", product["website"])
        print("Title:", product["title"])
        print("URL:", product["url"])
        print("-" * 80)


    
