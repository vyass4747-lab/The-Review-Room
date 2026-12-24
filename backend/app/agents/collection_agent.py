import httpx
import pandas as pd

from bs4 import BeautifulSoup
from pathlib import Path


REVIEW_URL = (
    "https://www.flipkart.com/"
    "minimalist-16-vitamin-c-serum-e-ferulic-acid-brightening/"
    "product-reviews/itm2b0784083148e"
    "?pid=KMTHKATRHGAQTH8Z&lid&marketplace=FLIPKART"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9"
}


def fetch_review_page(url: str) -> BeautifulSoup:

    response = httpx.get(
        url,
        headers=HEADERS,
        follow_redirects=True,
        timeout=20
    )

    print("Status Code:", response.status_code)

    response.raise_for_status()

    return BeautifulSoup(
        response.text,
        "html.parser"
    )


def extract_rating(header):

    # Rating may be stored as an accessibility attribute.
    for element in [header] + header.find_all(True):

        for attribute in ["aria-label", "title"]:

            value = element.get(attribute, "")

            if value and value[0] in "12345":
                return int(value[0])

    # Fallback: inspect short text nodes.
    for text in header.stripped_strings:

        if text in {"1", "2", "3", "4", "5"}:
            return int(text)

    return None


def extract_reviews(soup: BeautifulSoup) -> list[dict]:

    reviews = []

    quantity_elements = soup.find_all(
        "div",
        class_="r-1btoxpd"
    )

    print("Quantity elements:", len(quantity_elements))

    for quantity_element in quantity_elements:

        quantity_text = quantity_element.get_text(
            " ",
            strip=True
        )

        if not quantity_text.startswith(
            "Review for: Quantity"
        ):
            continue

        review_card = quantity_element.parent

        children = review_card.find_all(
            recursive=False
        )

        if len(children) != 4:
            continue

        header = children[0]
        review_body = children[2]
        footer = children[3]

        title_element = header.find(
            "div",
            class_="css-146c3p1"
        )

        if not title_element:
            continue

        review_title = title_element.get_text(
            " ",
            strip=True
        )

        review_text = review_body.get_text(
            " ",
            strip=True
        )

        footer_text = footer.get_text(
            " ",
            strip=True
        )

        quantity = quantity_text.replace(
            "Review for: Quantity",
            ""
        ).strip()

        review_date = None

        if "·" in footer_text:
            review_date = footer_text.rsplit(
                "·",
                1
            )[-1].strip()

        rating = extract_rating(header)

        reviews.append({
            "brand": "Minimalist",
            "product_name": "Vitamin C Serum",
            "variant": "16%",
            "quantity": quantity,
            "source": "Flipkart",
            "rating": rating,
            "review_title": review_title,
            "review_text": review_text,
            "review_date": review_date,
            "verified_purchase": (
                "Verified Purchase" in footer_text
            ),
            "source_url": REVIEW_URL
        })

    return reviews


def save_dataset(reviews: list[dict]):

    if not reviews:
        print("No reviews extracted.")
        return

    df = pd.DataFrame(reviews)

    df = df.drop_duplicates(
        subset=["review_title", "review_text"]
    )

    project_root = Path(__file__).resolve().parents[3]

    output_dir = project_root / "data" / "raw"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir
        / "flipkart_minimalist_16_reviews.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDataset generated successfully!")

    print("Total reviews:", len(df))

    print("Missing ratings:", df["rating"].isna().sum())

    print("Missing dates:", df["review_date"].isna().sum())

    print("File location:", output_file)

    print("\nSample dataset:\n")

    print(df.head().to_string())


if __name__ == "__main__":

    soup = fetch_review_page(REVIEW_URL)

    reviews = extract_reviews(soup)

    save_dataset(reviews)