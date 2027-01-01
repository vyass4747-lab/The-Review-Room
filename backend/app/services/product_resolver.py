import re

from difflib import SequenceMatcher
from urllib.parse import urlparse

from sqlalchemy import (
    select,
    or_,
    func,
    tuple_,
    inspect,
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


def _has_compatible_alias_tokens(requested_name, candidate_name):
    """Return True when candidate shares the same core product identity allowing minor typos."""
    requested_tokens = [
        tok for tok in get_tokens(requested_name)
        if tok not in {"for", "and", "the", "with", "of", "in", "to"}
    ]
    candidate_tokens = [
        tok for tok in get_tokens(candidate_name)
        if tok not in {"for", "and", "the", "with", "of", "in", "to"}
    ]
    if not requested_tokens or not candidate_tokens:
        return False

    matched_req = 0
    for r_tok in requested_tokens:
        if r_tok in candidate_tokens:
            matched_req += 1
            continue
        # Tolerate minor spelling typos (e.g. "vitamic" vs "vitamin" -> ratio 0.857)
        if len(r_tok) >= 4 and any(
            len(c_tok) >= 4 and SequenceMatcher(None, r_tok, c_tok).ratio() >= 0.80
            for c_tok in candidate_tokens
        ):
            matched_req += 1

    coverage = matched_req / len(requested_tokens)
    reverse_matched = 0
    for c_tok in candidate_tokens:
        if c_tok in requested_tokens:
            reverse_matched += 1
            continue
        if len(c_tok) >= 4 and any(
            len(r_tok) >= 4 and SequenceMatcher(None, c_tok, r_tok).ratio() >= 0.80
            for r_tok in requested_tokens
        ):
            reverse_matched += 1
    reverse_coverage = reverse_matched / len(candidate_tokens)

    return coverage >= 0.75 and reverse_coverage >= 0.75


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

        # Accept strong overall similarity OR high typo-tolerant token coverage
        # (fixes Minimalist "10% vitamin c serum" + typo alias "vitamic C serum 10%").
        if score >= 0.72 or _has_compatible_alias_tokens(product_name, candidate_name):
            matches.append(
                {
                    **candidate,
                    "score": score,
                }
            )

    return matches


def _has_ambiguous_sibling_candidates(product_name, candidates, selected_ids):
    """Detect other same-brand candidates that could be legitimate aliases/typos."""
    requested_variant = extract_variant(product_name)
    requested_quantity = extract_quantity(product_name)
    req_tokens = {
        tok for tok in get_tokens(product_name)
        if tok not in {"for", "and", "the", "with", "of", "in", "to"}
    }
    if not req_tokens:
        return False

    for candidate in candidates:
        if candidate["id"] in selected_ids:
            continue
        candidate_name = candidate.get("name", "")
        cand_variant = extract_variant(candidate_name)
        cand_quantity = extract_quantity(candidate_name)
        if requested_variant and cand_variant and requested_variant != cand_variant:
            continue
        if requested_quantity and cand_quantity and requested_quantity != cand_quantity:
            continue
        cand_tokens = {
            tok for tok in get_tokens(candidate_name)
            if tok not in {"for", "and", "the", "with", "of", "in", "to"}
        }
        if not cand_tokens:
            continue
        overlap = len(req_tokens & cand_tokens) / max(len(req_tokens), 1)
        if overlap >= 0.50:
            return True
    return False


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

    if deterministic_ids and not _has_ambiguous_sibling_candidates(
        product_name,
        candidates,
        deterministic_ids,
    ):
        matched = [
            item
            for item in candidates
            if item["id"] in deterministic_ids
        ]
        canonical = next(
            (item for item in matched if item["id"] in exact_ids),
            matched[0],
        )

        return {
            "canonical_name": canonical["name"],
            "matched_product_ids": [
                item["id"] for item in matched
            ],
            "matched_products": [
                {
                    "id": item["id"],
                    "name": item["name"],
                }
                for item in matched
            ],
            "reason": (
                "Safe deterministic product identity match "
                "(including compatible typo/word-order aliases)."
                if len(matched) > 1
                else "Safe deterministic product identity match."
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

        # Fallback to deterministic matches + exact IDs when Groq is unavailable.
        fallback_ids = set(exact_ids) | {item["id"] for item in deterministic_matches}
        if fallback_ids:

            matched = [

                item

                for item in candidates

                if item["id"] in fallback_ids
            ]
            canonical = next(
                (item for item in matched if item["id"] in exact_ids),
                matched[0],
            )

            return {

                "canonical_name": canonical["name"],

                "matched_product_ids": [item["id"] for item in matched],

                "matched_products": [

                    {

                        "id": item["id"],

                        "name": item["name"],
                    }

                    for item in matched
                ],

                "reason": (
                    "Deterministic database match (including compatible aliases). "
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
    raw_images = getattr(review, "review_images", None)
    review_images = (
        [str(url).strip() for url in raw_images if str(url or "").strip()]
        if isinstance(raw_images, list)
        else []
    )

    return {

        "id": f"R{review.id}",

        "database_id": review.id,

        "product_id": product.id,

        "product_name": product.product_name,

        "product_image_url": getattr(product, "image_url", None),

        "product_image_source": getattr(product, "image_source", None),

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

        "review_images": review_images,
    }


_SCHEMA_WARNING_LOGGED = False


def _safe_fetch_review_rows(db, where_clause):
    """Query reviews & products safely even if optional image columns aren't migrated yet."""
    global _SCHEMA_WARNING_LOGGED
    try:
        conn = db.connection()
        insp = inspect(conn)
        p_cols = {c["name"] for c in insp.get_columns("products")}
        r_cols = {c["name"] for c in insp.get_columns("reviews")}
        if {"image_url", "image_source", "image_status"}.issubset(p_cols) and "review_images" in r_cols:
            stmt = (
                select(Review, Product)
                .join(Product, Review.product_id == Product.id)
                .where(where_clause)
                .order_by(Review.id)
            )
            return db.execute(stmt).all()
        if not _SCHEMA_WARNING_LOGGED:
            _SCHEMA_WARNING_LOGGED = True
            print(
                "[Database] WARNING: Optional image columns (products.image_url, reviews.review_images) "
                "are NOT present yet. Run backend/sql/001_add_product_and_review_images.sql to enable "
                "persistent official & customer-uploaded images."
            )
    except Exception:
        pass

    # Fallback selecting only baseline pre-migration columns
    stmt = (
        select(
            Review.id,
            Review.product_id,
            Review.source,
            Review.variant,
            Review.rating,
            Review.review_title,
            Review.review_text,
            Review.verified_purchase,
            Review.source_url,
            Product.id.label("p_id"),
            Product.brand.label("p_brand"),
            Product.product_name.label("p_name"),
        )
        .join(Product, Review.product_id == Product.id)
        .where(where_clause)
        .order_by(Review.id)
    )
    from types import SimpleNamespace
    rows = []
    for row in db.execute(stmt).all():
        r_obj = SimpleNamespace(
            id=row.id,
            product_id=row.product_id,
            source=row.source,
            variant=row.variant,
            rating=row.rating,
            review_title=row.review_title,
            review_text=row.review_text,
            verified_purchase=row.verified_purchase,
            source_url=row.source_url,
            review_images=[],
        )
        p_obj = SimpleNamespace(
            id=row.p_id,
            brand=row.p_brand,
            product_name=row.p_name,
            image_url=None,
            image_source=None,
        )
        rows.append((r_obj, p_obj))
    return rows


# -----------------------------
# FETCH EXISTING REVIEWS
# -----------------------------

def fetch_reviews(product_ids):

    if not product_ids:
        return []

    with SessionLocal() as db:

        rows = _safe_fetch_review_rows(
            db,
            Product.id.in_(product_ids),
        )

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
                rows = _safe_fetch_review_rows(
                    db,
                    Review.id.in_(ids),
                )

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

            rows = _safe_fetch_review_rows(
                db,
                tuple_(
                    Review.source,
                    Review.external_review_id,
                ).in_(chunk),
            )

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


def resolve_url_from_database(product_url):
    """Resolve a user-provided product URL from baseline DB columns only.

    CRITICAL: Never uses `db.query(Product)` directly because unmigrated DBs
    would fail with UndefinedColumn on optional image_url/image_source columns.
    """
    normalized = str(product_url or "").strip().casefold()

    if not normalized:
        return None

    from app.services.product_url import extract_platform_product_id, normalize_product_url

    try:
        canonical_url = normalize_product_url(product_url)
    except Exception:
        canonical_url = product_url

    platform, identifier = extract_platform_product_id(canonical_url)

    if not identifier:
        identifier = urlparse(canonical_url).path.rstrip("/").split("/")[-1]

    row = None
    try:
        with SessionLocal() as db:
            exact_stmt = (
                select(
                    Product.id,
                    Product.brand,
                    Product.product_name,
                )
                .join(Review, Review.product_id == Product.id)
                .where(Review.source_url.ilike(normalized))
                .limit(1)
            )
            row = db.execute(exact_stmt).first()

            if row is None and canonical_url.casefold() != normalized:
                canon_stmt = (
                    select(
                        Product.id,
                        Product.brand,
                        Product.product_name,
                    )
                    .join(Review, Review.product_id == Product.id)
                    .where(Review.source_url.ilike(f"%{canonical_url.casefold().rstrip('/')}%"))
                    .limit(1)
                )
                row = db.execute(canon_stmt).first()

            if row is None and identifier and len(identifier) >= 4:
                id_stmt = (
                    select(
                        Product.id,
                        Product.brand,
                        Product.product_name,
                    )
                    .join(Review, Review.product_id == Product.id)
                    .where(Review.source_url.ilike(f"%{identifier}%"))
                    .limit(1)
                )
                row = db.execute(id_stmt).first()
    except Exception as exc:
        print(f"[Resolver] URL database lookup failed (non-fatal): {type(exc).__name__}: {exc}")
        return None

    if not row:
        return None

    return {
        "brand": row.brand,
        "product_name": row.product_name,
        "normalized_url": canonical_url,
        "source_domain": urlparse(canonical_url).hostname or "",
        "platform": platform,
        "platform_product_id": identifier,
    }