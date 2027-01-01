"""Database queries kept separate from routes and ML code."""
from datetime import (
    date,
    datetime,
)

from sqlalchemy import select, tuple_, inspect
from sqlalchemy.dialects.postgresql import insert

from app.database.connection import SessionLocal

from app.database.models import (
    Product,
    Review,
)
from app.services.product_image_service import (
    is_marketplace_source,
    validate_image_url,
)


def _clean_image_list(value, base_url=""):
    if not value:
        return None
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, list):
        raw_items = value
    else:
        return None

    cleaned = []
    seen = set()
    for item in raw_items:
        url = validate_image_url(
            item,
            base_url=base_url,
            allow_review_photo=True,
        )
        if url and url not in seen:
            seen.add(url)
            cleaned.append(url)
    return cleaned or None


_SCHEMA_WARNED = False


def _table_has_columns(session, table_name, column_names):
    try:
        cols = {
            col["name"]
            for col in inspect(session.connection()).get_columns(table_name)
        }
        return all(name in cols for name in column_names)
    except Exception:
        return False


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

        global _SCHEMA_WARNED
        has_product_image_cols = _table_has_columns(
            session,
            "products",
            ("image_url", "image_source", "image_status"),
        )
        has_review_image_col = _table_has_columns(
            session,
            "reviews",
            ("review_images",),
        )
        if (not has_product_image_cols or not has_review_image_col) and not _SCHEMA_WARNED:
            _SCHEMA_WARNED = True
            print(
                "[Database] WARNING: Missing optional image columns "
                f"(products.image_*={has_product_image_cols}, reviews.review_images={has_review_image_col}). "
                "Persistent image storage is DISABLED until you run "
                "backend/sql/001_add_product_and_review_images.sql."
            )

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

            product_values = {
                "brand": brand,
                "product_name": product_name,
                "brand_key": brand_key,
                "product_key": product_key,
            }
            product_update_set = {
                "brand_key": brand_key,
            }

            validated_product_image = validate_image_url(
                review.get("product_image"),
                base_url=clean_value(review.get("source_url")) or "",
            )
            image_source = (
                clean_value(review.get("product_image_source"))
                or source
            )
            if has_product_image_cols and validated_product_image:
                product_values["image_url"] = validated_product_image
                product_values["image_source"] = image_source
                product_values["image_status"] = "available"
                # Prefer official image over marketplace fallback
                if not is_marketplace_source(image_source):
                    product_update_set["image_url"] = validated_product_image
                    product_update_set["image_source"] = image_source
                    product_update_set["image_status"] = "available"

            product_statement = (
                insert(Product)
                .values(**product_values)
                .on_conflict_do_update(
                    constraint="uq_product_identity",
                    set_=product_update_set,
                )
                .returning(Product.id)
            )

            product_id = session.execute(
                product_statement
            ).scalar_one()

            # Fill missing product image if existing row had NULL
            if has_product_image_cols and validated_product_image:
                session.execute(
                    Product.__table__.update()
                    .where(
                        Product.id == product_id,
                        Product.image_url.is_(None),
                    )
                    .values(
                        image_url=validated_product_image,
                        image_source=image_source,
                        image_status="available",
                    )
                )

            # -----------------------------
            # INSERT REVIEW
            # -----------------------------

            review_images = _clean_image_list(
                review.get("review_images"),
                base_url=clean_value(review.get("source_url")) or "",
            )

            review_values = {
                "product_id": product_id,
                "source": source,
                "external_review_id": review_id,
                "variant": clean_value(review.get("variant")),
                "quantity": clean_value(review.get("quantity")),
                "rating": parse_rating(review.get("rating")),
                "review_title": clean_value(review.get("review_title")),
                "review_text": clean_value(review.get("review_text")),
                "review_date": parse_date(review.get("review_date")),
                "verified_purchase": parse_boolean(review.get("verified_purchase")),
                "source_url": clean_value(review.get("source_url")),
            }
            if has_review_image_col:
                review_values["review_images"] = review_images

            review_statement = (
                insert(Review)
                .values(**review_values)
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

                # Backfill review_images on existing duplicate row if previously NULL
                if has_review_image_col and review_images:
                    session.execute(
                        Review.__table__.update()
                        .where(
                            Review.source == source,
                            Review.external_review_id == review_id,
                            Review.review_images.is_(None),
                        )
                        .values(review_images=review_images)
                    )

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