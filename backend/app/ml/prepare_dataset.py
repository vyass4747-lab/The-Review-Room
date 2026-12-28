import re

import pandas as pd

from pathlib import Path

from sqlalchemy import text

from app.database.connection import engine


def normalize_key(value):

    return " ".join(
        str(value).strip().casefold().split()
    )


def fetch_reviews(brand, product_name):

    query = text("""
        SELECT
            r.id,
            p.id AS product_id,
            p.brand,
            p.product_name,
            r.review_title,
            r.review_text,
            r.rating,
            r.source

        FROM reviews AS r

        JOIN products AS p
            ON r.product_id = p.id

        WHERE p.brand_key = :brand_key
        AND p.product_key = :product_key

        ORDER BY r.id
    """)

    with engine.connect() as connection:

        df = pd.read_sql(
            query,
            connection,
            params={
                "brand_key": normalize_key(brand),
                "product_key": normalize_key(
                    product_name
                ),
            },
        )

    print(
        f"\nReviews fetched from database: {len(df)}"
    )

    return df


def clean_text(value):

    if pd.isna(value):

        return ""

    value = str(value).lower()

    value = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        value,
    )

    value = re.sub(r"\s+", " ", value)

    return value.strip()


def save_dataset(df):

    # Quant_Nexa project root
    project_root = Path(
        __file__
    ).resolve().parents[3]

    # E:/Quant_Nexa/data/processed
    output_dir = (
        project_root
        / "data"
        / "processed"
    )

    # Create folders automatically
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # CSV file path
    csv_path = (
        output_dir
        / "product_reviews.csv"
    )

    # Save DataFrame into CSV
    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== CSV SAVED ==========")

    print(f"Location: {csv_path}")

    print(f"Rows: {len(df)}")

    print(f"Columns: {len(df.columns)}")

    return csv_path


def prepare_dataset(brand, product_name):

    df = fetch_reviews(
        brand,
        product_name,
    )

    if df.empty:

        print(
            "No reviews found for this "
            "brand and product."
        )

        print(
            "Check the product name "
            "stored in the database."
        )

        return df

    # Combine review title and review text
    df["combined_text"] = (

        df["review_title"]
        .fillna("")
        .astype(str)

        + " "

        + df["review_text"]
        .fillna("")
        .astype(str)

    )

    # Clean review text
    df["cleaned_text"] = (
        df["combined_text"]
        .apply(clean_text)
    )

    # Remove empty reviews
    df = df[
        df["cleaned_text"] != ""
    ].copy()

    # Remove duplicate reviews
    df = df.drop_duplicates(
        subset=["cleaned_text"]
    ).copy()

    # Sentiment will be generated later
    df["sentiment"] = "unlabeled"

    df = df.reset_index(drop=True)

    print("\n========== DATASET SUMMARY ==========")

    print(f"Brand: {brand}")

    print(f"Product: {product_name}")

    print(f"Valid reviews: {len(df)}")

    print(
        f"Reviews with rating: "
        f"{df['rating'].notna().sum()}"
    )

    print(
        f"Reviews without rating: "
        f"{df['rating'].isna().sum()}"
    )

    print("\nReviews by platform:")

    print(
        df["source"].value_counts()
    )

    # Save processed reviews to CSV
    save_dataset(df)

    print("\nSample reviews:")

    print(
        df[
            [
                "cleaned_text",
                "rating",
                "sentiment",
            ]
        ].head(5).to_string(index=False)
    )

    return df


if __name__ == "__main__":

    brand = input(
        "Enter brand: "
    ).strip()

    product_name = input(
        "Enter product name: "
    ).strip()

    prepare_dataset(
        brand,
        product_name,
    )