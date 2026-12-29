import re

from difflib import SequenceMatcher

from sqlalchemy import (
    select,
    or_,
    func,
    tuple_,
)

from sqlalchemy.orm import sessionmaker

from app.database.connection import engine

from app.database.models import Product, Review

from app.agents.collections.common import extract_variant
from app.agents.collections.common import extract_quantity

from app.services.groq_client import ask_groq_json


SessionLocal = sessionmaker(

    bind=engine,

    autoflush=False,

    expire_on_commit=False,
)


# -----------------------------
# NORMALIZATION
# -----------------------------

def normalize_key(value):

    if not value:
        return ""

    return " ".join(

        str(value).strip().casefold().split()
    )


def normalize_brand(value):

    value = normalize_key(value)

    value = value.replace("&", "and")

    return re.sub(

        r"[^a-z0-9]+",

        "",

        value,
    )


def get_tokens(value):

    return re.findall(

        r"[a-z0-9]+",

        normalize_key(value),
    )


def similarity_score(
    requested_name,
    candidate_name,
):

    requested_tokens = get_tokens(
        requested_name
    )

    candidate_tokens = get_tokens(
        candidate_name
    )

    if not requested_tokens:
        return 0

    if not candidate_tokens:
        return 0

    requested_sorted = " ".join(

        sorted(requested_tokens)
    )

    candidate_sorted = " ".join(

        sorted(candidate_tokens)
    )

    sequence_score = SequenceMatcher(

        None,

        requested_sorted,

        candidate_sorted,
    ).ratio()

    requested_set = set(requested_tokens)

    candidate_set = set(candidate_tokens)

    overlap_score = len(

        requested_set.intersection(
            candidate_set
        )

    ) / len(

        requested_set.union(
            candidate_set
        )
    )

    return (

        sequence_score * 0.65

    ) + (

        overlap_score * 0.35
    )


# -----------------------------
# BRAND CANDIDATES
# -----------------------------

def get_brand_candidates(brand):

    brand_key = normalize_key(brand)

    compact_brand = normalize_brand(brand)

    normalized_db_brand = func.regexp_replace(

        func.replace(

            func.lower(

                func.trim(Product.brand)

            ),

            "&",

            "and",
        ),

        "[^a-z0-9]+",

        "",

        "g",
    )

    with SessionLocal() as db:

        statement = select(

            Product.id,

            Product.brand,

            Product.product_name,

            Product.product_key,

        ).where(

            or_(

                Product.brand_key == brand_key,

                func.lower(
                    func.trim(Product.brand)
                ) == brand_key,

                normalized_db_brand == compact_brand,
            )
        )

        rows = db.execute(
            statement
        ).all()

    return [

        {

            "id": row.id,

            "brand": row.brand,

            "name": row.product_name,

            "key": normalize_key(

                row.product_key
                or row.product_name
            ),
        }

        for row in rows
    ]


# -----------------------------
# SHORTLIST PRODUCTS
# -----------------------------

def shortlist_candidates(
    product_name,
    candidates,
):

    for candidate in candidates:

        candidate["score"] = similarity_score(

            product_name,

            candidate["name"],
        )

    candidates.sort(

        key=lambda item: item["score"],

        reverse=True,
    )

    return candidates[:30]


def deterministic_product_matches(
    product_name,
    candidates,
):
    requested_variant = extract_variant(product_name)
    requested_quantity = extract_quantity(product_name)
    matches = []

    for candidate in candidates:
        candidate_name = candidate.get("name", "")
        candidate_variant = extract_variant(candidate_name)
        candidate_quantity = extract_quantity(candidate_name)

        if (
            requested_variant
            and candidate_variant
            and requested_variant != candidate_variant
        ):
            continue

        if (
            requested_quantity
            and candidate_quantity
            and requested_quantity != candidate_quantity
        ):
            continue

        score = similarity_score(
            product_name,
            candidate_name,
        )

        if score >= 0.72:
            matches.append(
                {
                    **candidate,
                    "score": score,
                }
            )

    return matches


# -----------------------------
# PRODUCT RESOLUTION
# -----------------------------

def resolve_product(
    brand,
    product_name,
):

    candidates = get_brand_candidates(
        brand
    )

    if not candidates:

        return {

            "canonical_name": product_name,

            "matched_product_ids": [],

            "matched_products": [],

            "reason": (
                "No products found for this "
                "brand in the database."
            ),
        }

    candidates = shortlist_candidates(

        product_name,

        candidates,
    )

    requested_key = normalize_key(
        product_name
    )

    exact_ids = [

        item["id"]

        for item in candidates

        if item["key"] == requested_key
    ]

    deterministic_matches = deterministic_product_matches(
        product_name,
        candidates,
    )

    deterministic_ids = {
        item["id"]
        for item in deterministic_matches
    }

    if exact_ids:
        deterministic_ids.update(exact_ids)

    if deterministic_ids and len(deterministic_ids) == 1:
        matched = [
            item
            for item in candidates
            if item["id"] in deterministic_ids
        ]

        return {
            "canonical_name": matched[0]["name"],
            "matched_product_ids": [
                matched[0]["id"]
            ],
            "matched_products": [
                {
                    "id": matched[0]["id"],
                    "name": matched[0]["name"],
                }
            ],
            "reason": (
                "Safe deterministic product identity match."
            ),
        }

    # Fast path when only one database product
    # exists for the brand and it is exact.

    if len(candidates) == 1 and exact_ids:

        return {

            "canonical_name": candidates[0]["name"],

            "matched_product_ids": exact_ids,

            "matched_products": [

                {

                    "id": candidates[0]["id"],

                    "name": candidates[0]["name"],
                }
            ],

            "reason": "Exact normalized product match.",
        }

    candidate_payload = [

        {

            "id": item["id"],

            "brand": item["brand"],

            "product_name": item["name"],
        }

        for item in candidates
    ]

    system_prompt = """
You are a product identity matching assistant.

Identify database product names referring to the
same commercial product requested by the user.

Allow:
- Spelling mistakes
- Capitalization differences
- Word-order differences
- Minor punctuation differences

Do not merge products with different:
- Brands
- Concentrations
- Quantities or sizes
- Formulations
- Product types
- Variants

Do not invent product IDs.

Select only IDs from the supplied candidate list.

If no product can be confidently matched,
return an empty list.

Return only valid JSON:

{
    "canonical_product": "",
    "matched_product_ids": [],
    "rejected_product_ids": [],
    "reason": ""
}
"""

    user_prompt = f"""
Requested brand: {brand}

Requested product: {product_name}

Candidate products:
{candidate_payload}
"""

    # -----------------------------
    # GROQ PRODUCT MATCHING
    # -----------------------------

    try:

        response = ask_groq_json(

            system_prompt,

            user_prompt,

            max_tokens=3000,
        )

    except Exception as error:

        print(

            f"[Resolver] Groq matching failed: "
            f"{error}"
        )

        # If an exact product exists, retain it.

        if exact_ids:

            matched = [

                item

                for item in candidates

                if item["id"] in exact_ids
            ]

            return {

                "canonical_name": matched[0]["name"],

                "matched_product_ids": exact_ids,

                "matched_products": [

                    {

                        "id": item["id"],

                        "name": item["name"],
                    }

                    for item in matched
                ],

                "reason": (
                    "Exact database match. "
                    "Groq alias matching unavailable."
                ),
            }

        return {

            "canonical_name": product_name,

            "matched_product_ids": [],

            "matched_products": [],

            "reason": (
                "Product identity could not "
                "be verified."
            ),
        }

    raw_ids = response.get(

        "matched_product_ids",

        [],
    )

    if not isinstance(raw_ids, list):

        raise RuntimeError(

            "Invalid product matching "
            "response from Groq"
        )

    allowed_ids = {

        item["id"]

        for item in candidates
    }

    selected_ids = set(
        exact_ids
    )

    for value in raw_ids:

        if isinstance(value, bool):
            continue

        try:

            product_id = int(value)

        except (TypeError, ValueError):

            raise RuntimeError(

                "Groq returned an invalid "
                "product ID"
            )

        if product_id not in allowed_ids:

            raise RuntimeError(

                "Groq returned an ID outside "
                "the candidate list"
            )

        selected_ids.add(
            product_id
        )

    matched = [

        item

        for item in candidates

        if item["id"] in selected_ids
    ]

    if not matched:

        return {

            "canonical_name": product_name,

            "matched_product_ids": [],

            "matched_products": [],

            "reason": response.get(

                "reason",

                "No matching product found.",
            ),
        }

    canonical = next(

        (

            item

            for item in matched

            if item["id"] in exact_ids
        ),

        matched[0],
    )

    return {

        "canonical_name": canonical["name"],

        "matched_product_ids": [

            item["id"]

            for item in matched
        ],

        "matched_products": [

            {

                "id": item["id"],

                "name": item["name"],
            }

            for item in matched
        ],

        "reason": response.get(

            "reason",

            "Product identity verified.",
        ),
    }


# -----------------------------
# REVIEW TEXT
# -----------------------------

def combine_review_text(
    title,
    body,
):

    parts = []

    for value in (
        title,
        body,
    ):

        if value and str(value).strip():

            text = str(value).strip()

            if text not in parts:

                parts.append(text)

    return "\n".join(parts)


# -----------------------------
# SERIALIZE DATABASE REVIEWS
# -----------------------------

def serialize_review(
    review,
    product,
):

    return {

        "id": f"R{review.id}",

        "database_id": review.id,

        "product_id": product.id,

        "product_name": product.product_name,

        "source": review.source or "unknown",

        "rating": review.rating,

        "title": review.review_title or "",

        "body": review.review_text or "",

        "text": combine_review_text(

            review.review_title,

            review.review_text,
        ),

        "verified_purchase": (
            review.verified_purchase
        ),

        "source_url": review.source_url,
    }


# -----------------------------
# FETCH EXISTING REVIEWS
# -----------------------------

def fetch_reviews(product_ids):

    if not product_ids:
        return []

    with SessionLocal() as db:

        statement = (

            select(
                Review,
                Product,
            )

            .join(

                Product,

                Review.product_id == Product.id,
            )

            .where(

                Product.id.in_(product_ids)
            )

            .order_by(
                Review.id
            )
        )

        rows = db.execute(
            statement
        ).all()

        return [

            serialize_review(
                review,
                product,
            )

            for review, product in rows
        ]


# -----------------------------
# FETCH FRESHLY COLLECTED REVIEWS
# -----------------------------

def fetch_collected_reviews(

    brand,

    product_name,

    collection_result,
):

    collected_reviews = collection_result.get(

        "reviews",

        [],
    )

    database_result = collection_result.get(
        "database_result",
        {},
    )

    saved_review_ids = database_result.get(
        "saved_review_ids",
        [],
    )

    if not collected_reviews:

        return {

            "canonical_name": product_name,

            "matched_product_ids": [],

            "matched_products": [],

            "reason": "Collection returned no reviews.",

        }, []

    review_keys = []

    seen_keys = set()

    for item in collected_reviews:

        source = item.get("source")

        review_id = item.get("review_id")

        if not source or not review_id:
            continue

        key = (

            str(source).strip().casefold(),

            str(review_id).strip(),
        )

        if key in seen_keys:
            continue

        seen_keys.add(key)

        review_keys.append(key)

    if not review_keys:

        return {

            "canonical_name": product_name,

            "matched_product_ids": [],

            "matched_products": [],

            "reason": "No valid collected review IDs.",

        }, []

    requested_brand = normalize_brand(
        brand
    )

    requested_variant = extract_variant(
        product_name
    )

    reviews = []

    matched_products = {}

    seen_review_ids = set()

    with SessionLocal() as db:

        if saved_review_ids:
            ids = [
                int(review_id)
                for review_id in saved_review_ids
                if str(review_id).isdigit()
            ]

            if ids:
                statement = (
                    select(
                        Review,
                        Product,
                    )
                    .join(
                        Product,
                        Review.product_id == Product.id,
                    )
                    .where(
                        Review.id.in_(ids)
                    )
                    .order_by(
                        Review.id
                    )
                )

                rows = db.execute(statement).all()

                for review, product in rows:
                    if normalize_brand(
                        product.brand
                    ) != requested_brand:
                        continue

                    if (
                        requested_variant
                        and review.variant
                        and extract_variant(review.variant)
                        != requested_variant
                    ):
                        continue

                    if review.id in seen_review_ids:
                        continue

                    seen_review_ids.add(review.id)

                    matched_products[product.id] = {
                        "id": product.id,
                        "name": product.product_name,
                    }

                    reviews.append(
                        serialize_review(
                            review,
                            product,
                        )
                    )

        # Backward-compatible fallback using verified
        # source/external-review keys.
        for start in range(
            0,
            len(review_keys),
            200,
        ):

            chunk = review_keys[
                start:start + 200
            ]

            statement = (

                select(
                    Review,
                    Product,
                )

                .join(

                    Product,

                    Review.product_id
                    == Product.id,
                )

                .where(

                    tuple_(

                        Review.source,

                        Review.external_review_id,

                    ).in_(chunk)
                )

                .order_by(
                    Review.id
                )
            )

            rows = db.execute(
                statement
            ).all()

            for review, product in rows:

                if normalize_brand(
                    product.brand
                ) != requested_brand:

                    continue

                if (
                    requested_variant
                    and review.variant
                    and extract_variant(review.variant)
                    != requested_variant
                ):
                    continue

                if review.id in seen_review_ids:
                    continue

                seen_review_ids.add(
                    review.id
                )

                matched_products[product.id] = (

                    {
                        "id": product.id,

                        "name": product.product_name,
                    }
                )

                reviews.append(

                    serialize_review(
                        review,
                        product,
                    )
                )

    reviews.sort(

        key=lambda item: item["database_id"]
    )

    resolution = {

        "canonical_name": product_name,

        "matched_product_ids": list(
            matched_products.keys()
        ),

        "matched_products": list(
            matched_products.values()
        ),

        "reason": (
            "Freshly collected reviews "
            "retrieved directly from PostgreSQL."
        ),
    }

    print(

        f"[Resolver] Fresh database reviews: "
        f"{len(reviews)}"
    )

    return resolution, reviews


# -----------------------------
# EXISTING DATABASE FLOW
# -----------------------------

def resolve_and_fetch(
    brand,
    product_name,
):

    resolution = resolve_product(

        brand,

        product_name,
    )

    reviews = fetch_reviews(

        resolution["matched_product_ids"]
    )

    print(

        f"[Resolver] Database reviews: "
        f"{len(reviews)}"
    )

    return resolution, reviews