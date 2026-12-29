"""Database queries kept separate from routes and ML code."""
from datetime import (
    date,
    datetime,
)

from sqlalchemy import select, tuple_
from sqlalchemy.dialects.postgresql import insert

from app.database.connection import SessionLocal

from app.database.models import (
    Product,
    Review,
)


# -----------------------------
# NORMALIZE PRODUCT IDENTITY
# -----------------------------

def normalize_key(value):

    return " ".join(
        str(value)
        .strip()
        .casefold()
        .split()
    )


# -----------------------------
# CLEAN TEXT
# -----------------------------

def clean_value(value):

    if value is None:
        return None

    value = str(value).strip()

    return value if value else None


# -----------------------------
# DATE PARSER
# -----------------------------

def parse_date(value):

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    value = clean_value(value)

    if not value:
        return None

    formats = [
        "%Y-%m-%d",
        "%d %B %Y",
        "%B %d, %Y",
        "%d %b %Y",
        "%b %d, %Y",
        "%d/%m/%Y",
        "%d-%m-%Y",
    ]

    for fmt in formats:

        try:
            return datetime.strptime(
                value,
                fmt,
            ).date()

        except ValueError:
            continue

    try:

        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        ).date()

    except ValueError:

        return None


# -----------------------------
# BOOLEAN PARSER
# -----------------------------

def parse_boolean(value):

    if isinstance(value, bool):
        return value

    value = normalize_key(
        value or ""
    )

    if value in {"true", "1", "yes"}:
        return True

    if value in {"false", "0", "no"}:
        return False

    return None


# -----------------------------
# RATING PARSER
# -----------------------------

def parse_rating(value):

    try:

        rating = float(value)

        if 1 <= rating <= 5:
            return rating

    except (TypeError, ValueError):
        pass

    return None


# -----------------------------
# SAVE REVIEWS TO POSTGRESQL
# -----------------------------

def save_reviews_to_db(reviews):

    if not reviews:

        return {
            "inserted": 0,
            "duplicates": 0,
            "skipped": 0,
        }

    counts = {
        "inserted": 0,
        "duplicates": 0,
        "skipped": 0,
        "saved_review_ids": [],
    }

    review_keys = []

    with SessionLocal.begin() as session:

        for review in reviews:

            brand = clean_value(
                review.get("brand")
            )

            product_name = clean_value(
                review.get("product_name")
            )

            source = normalize_key(
                review.get("source") or ""
            )

            review_id = clean_value(
                review.get("review_id")
            )

            # Mandatory identity fields

            if not all([
                brand,
                product_name,
                source,
                review_id,
            ]):

                counts["skipped"] += 1

                continue

            review_keys.append(
                (
                    source,
                    review_id,
                )
            )

            brand_key = normalize_key(
                brand
            )

            product_key = normalize_key(
                product_name
            )

            # -----------------------------
            # UPSERT PRODUCT
            # -----------------------------

            product_statement = (
                insert(Product)
                .values(
                    brand=brand,
                    product_name=product_name,
                    brand_key=brand_key,
                    product_key=product_key,
                )
                .on_conflict_do_update(
                    constraint="uq_product_identity",
                    set_={
                        "brand_key": brand_key,
                    },
                )
                .returning(Product.id)
            )

            product_id = session.execute(
                product_statement
            ).scalar_one()

            # -----------------------------
            # INSERT REVIEW
            # -----------------------------

            review_statement = (
                insert(Review)
                .values(
                    product_id=product_id,

                    source=source,

                    external_review_id=review_id,

                    variant=clean_value(
                        review.get("variant")
                    ),

                    quantity=clean_value(
                        review.get("quantity")
                    ),

                    rating=parse_rating(
                        review.get("rating")
                    ),

                    review_title=clean_value(
                        review.get("review_title")
                    ),

                    review_text=clean_value(
                        review.get("review_text")
                    ),

                    review_date=parse_date(
                        review.get("review_date")
                    ),

                    verified_purchase=parse_boolean(
                        review.get("verified_purchase")
                    ),

                    source_url=clean_value(
                        review.get("source_url")
                    ),
                )
                .on_conflict_do_nothing(
                    constraint="uq_source_review"
                )
                .returning(Review.id)
            )

            inserted_id = session.execute(
                review_statement
            ).scalar_one_or_none()

            if inserted_id is None:

                counts["duplicates"] += 1

            else:

                counts["inserted"] += 1

        if review_keys:
            saved_ids = []

            for start in range(
                0,
                len(review_keys),
                200,
            ):
                chunk = review_keys[
                    start:start + 200
                ]

                statement = select(
                    Review.id
                ).where(
                    tuple_(
                        Review.source,
                        Review.external_review_id,
                    ).in_(chunk)
                )

                saved_ids.extend(
                    session.execute(
                        statement
                    ).scalars().all()
                )

            counts["saved_review_ids"] = saved_ids

    # SessionLocal.begin()
    # automatically commits successful operations
    # and rolls back if an exception occurs.

    return counts