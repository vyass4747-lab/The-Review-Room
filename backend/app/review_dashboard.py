import hashlib
import asyncio
import json
import logging
import os
import tempfile
import time
import uuid

from collections import Counter, defaultdict

from pathlib import Path

from fastapi import APIRouter, HTTPException

from pydantic import BaseModel, model_validator

from starlette.concurrency import run_in_threadpool


# -----------------------------
# EXISTING SERVICES
# -----------------------------

from app.services.product_resolver import (
    resolve_and_fetch,
    fetch_collected_reviews,
    resolve_url_from_database,
)

from app.services.review_intelligence import (
    analyze_reviews,
    get_intelligence_mode,
    SENTIMENTS,
)

from app.services.product_url import (
    expand_product_url,
    extract_identity_from_url,
    normalize_product_url,
    resolve_product_from_url,
    validate_product_url,
)

from app.services.product_image_service import (
    get_cached_product_image,
    is_marketplace_source,
    resolve_product_image_from_urls,
    save_cached_product_image,
    select_best_product_image,
    validate_image_url,
)

from app.agents.discovery_agent import discover_social_content
from app.agents.social_collector import extract_public_social_content
from app.database.social_repository import save_social_posts
from app.preprocessing.language import is_english_or_hinglish
from app.services.sentiment_service import predict_sentiments


# -----------------------------
# ROUTER
# -----------------------------

logger = logging.getLogger(__name__)

router = APIRouter(

    prefix="/api/dashboard",

    tags=["Review Dashboard"],
)


class SocialRequest(BaseModel):
    brand: str = ""
    product_name: str = ""


@router.post("/social")
async def analyze_social_content(request: SocialRequest):
    brand = request.brand.strip()
    product_name = request.product_name.strip()

    if not brand or not product_name:
        raise HTTPException(
            status_code=422,
            detail="Brand and product name are required.",
        )

    posts = await run_in_threadpool(
        discover_social_content,
        brand,
        product_name,
    )

    collected_posts = await run_in_threadpool(
        lambda: [extract_public_social_content(post) for post in posts]
    )
    posts = collected_posts

    for post in posts:
        text = " ".join(
            [
                post.get("title") or "",
                post.get("content") or "",
            ]
        ).strip()
        if not text or not is_english_or_hinglish(text):
            post["sentiment"] = None
            post["sentiment_confidence"] = None
            post["sentiment_status"] = "unsupported_or_empty_language"
            continue
        prediction = predict_sentiments(
            [
                {
                    "id": post["external_post_id"],
                    "source": post["platform"],
                    "text": text,
                }
            ]
        )[0]
        post["sentiment"] = prediction.get("sentiment")
        post["sentiment_confidence"] = prediction.get("confidence")
        post["sentiment_status"] = prediction.get("status")

    try:
        saved_count = await run_in_threadpool(
            save_social_posts,
            brand,
            product_name,
            posts,
        )
        storage_status = "saved"
    except Exception as exc:
        logger.warning("Social post persistence failed: %s", exc)
        saved_count = 0
        storage_status = "unavailable"

    platforms = ["Instagram", "YouTube", "X (Twitter)"]
    platform_diagnostics = {}
    for platform in platforms:
        platform_posts = [
            post for post in posts if post["platform"] == platform
        ]
        collected = sum(
            1 for post in platform_posts
            if post.get("collection_status") == "content_collected"
        )
        inaccessible = sum(
            1 for post in platform_posts
            if post.get("collection_status") != "content_collected"
        )
        platform_diagnostics[platform] = {
            "discovered": len(platform_posts),
            "collected": collected,
            "inaccessible": inaccessible,
            "accessible_comments": sum(
                int(post.get("comment_count") or 0)
                for post in platform_posts
            ),
            "reason": (
                "No relevant public content discovered."
                if not platform_posts
                else (
                    "Public metadata/content was collected."
                    if collected
                    else "Content discovered but public metadata could not be accessed."
                )
            ),
        }

    return {
        "status": "success",
        "product": {
            "brand": brand,
            "name": product_name,
        },
        "storage_status": storage_status,
        "saved_post_count": saved_count,
        "post_count": len(posts),
        "collected_post_count": sum(
            1 for post in posts
            if post.get("collection_status") == "content_collected"
        ),
        "accessible_comment_count": sum(
            int(post.get("comment_count") or 0)
            for post in posts
        ),
        "collected_post_count": sum(
            1 for post in posts
            if post.get("collection_status") == "content_collected"
        ),
        "accessible_comment_count": sum(
            int(post.get("comment_count") or 0)
            for post in posts
        ),
        "platform_counts": {
            platform: sum(
                1 for post in posts if post["platform"] == platform
            )
            for platform in platforms
        },
        "platform_diagnostics": platform_diagnostics,
        "posts": posts,
        "limitations": [
            "Only publicly searchable social URLs are discovered.",
            "Comments are not invented or counted unless an authorized/public comment source is available.",
            "Instagram and X reply/comment access depends on platform API permissions.",
        ],
    }


# -----------------------------
# DASHBOARD CACHE
# -----------------------------

CACHE_DIR = (

    Path(__file__).resolve().parents[1]

    / ".dashboard_cache"
)


# Version 7 enforces strict English/Hinglish-only review filtering, expands short
# product URLs reliably, and runs URL resolution off the FastAPI event loop.

CACHE_VERSION = 7

CACHE_TTL = 24 * 60 * 60

IN_FLIGHT_LOCKS = {}

IN_FLIGHT_LOCKS_GUARD = asyncio.Lock()


async def get_inflight_lock(key):
    async with IN_FLIGHT_LOCKS_GUARD:
        lock = IN_FLIGHT_LOCKS.get(key)

        if lock is None:
            lock = asyncio.Lock()
            IN_FLIGHT_LOCKS[key] = lock

        return lock


class DashboardRequest(BaseModel):

    brand: str = ""

    product_name: str = ""

    product_url: str = ""

    force_refresh: bool = False

    @model_validator(mode="after")
    def validate_identity(self):
        brand = self.brand.strip()
        product_name = self.product_name.strip()
        product_url = self.product_url.strip()

        if product_url:
            try:
                # Normalize shape here; DNS/SSRF validation runs off the event loop in the handler
                self.product_url = normalize_product_url(product_url)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            return self

        if not brand or not product_name:
            raise ValueError(
                "Brand and product name are required when product URL is not provided."
            )

        return self


def cache_path(
    brand,
    product_name,
    product_url="",
    intelligence_mode=None,
):

    mode = get_intelligence_mode(intelligence_mode)

    identity = product_url or "|".join(

        " ".join(value.casefold().split())

        for value in (
            brand,
            product_name,
        )
    )

    normalized = f"mode={mode}|{identity}"

    key = hashlib.sha256(

        normalized.encode("utf-8")

    ).hexdigest()
    

    return CACHE_DIR / (

        f"v{CACHE_VERSION}_{mode}_{key}.json"
    )

def read_cache(path):

    try:

        if not path.exists():

            return None

        cache_age = (

            time.time()

            - path.stat().st_mtime
        )

        if cache_age > CACHE_TTL:

            return None

        with path.open(

            encoding="utf-8"

        ) as file:

            return json.load(file)

    except (OSError, ValueError):

        logger.warning(

            "Could not read dashboard cache",

            exc_info=True,
        )

        return None


# -----------------------------
# WRITE CACHE
# -----------------------------

def write_cache(
    path,
    data,
):

    temp_path = None

    try:

        CACHE_DIR.mkdir(

            parents=True,

            exist_ok=True,
        )

        with tempfile.NamedTemporaryFile(

            mode="w",

            encoding="utf-8",

            dir=CACHE_DIR,

            suffix=".tmp",

            delete=False,

        ) as file:

            temp_path = Path(file.name)

            json.dump(

                data,

                file,

                ensure_ascii=False,

                default=str,
            )

        # Atomic replacement prevents
        # partially written cache files.

        os.replace(

            temp_path,

            path,
        )

    except (OSError, TypeError, ValueError):

        logger.warning(

            "Could not save dashboard cache",

            exc_info=True,
        )

    finally:

        if temp_path and temp_path.exists():

            try:

                temp_path.unlink()

            except OSError:

                pass


# -----------------------------
# OVERVIEW STATISTICS
# -----------------------------

def calculate_overview(
    reviews,
    results,
):

    rated = [

        review

        for review in reviews

        if review["rating"] is not None
    ]

    counts = Counter(

        result["sentiment"]

        for result in results
    )

    return {

        "total_reviews": len(reviews),

        "written_reviews": sum(

            bool(

                (review.get("text") or "").strip()
            )

            for review in reviews
        ),

        "analyzed_reviews": len(results),

        "rated_reviews": len(rated),

        "average_rating": (

            round(

                sum(

                    review["rating"]

                    for review in rated
                )

                / len(rated),

                2,
            )

            if rated

            else None
        ),

        "verified_purchases": sum(

            review.get("verified_purchase") is True

            for review in reviews
        ),

        "sentiments": {

            sentiment: counts[sentiment]

            for sentiment in SENTIMENTS
        },
    }


# -----------------------------
# PLATFORM STATISTICS
# -----------------------------

def calculate_platforms(
    reviews,
    results,
):

    platforms = defaultdict(

        lambda: {

            "total_reviews": 0,

            "rated_reviews": 0,

            "rating_sum": 0,

            "analyzed_reviews": 0,

            "sentiments": {

                sentiment: 0

                for sentiment in SENTIMENTS
            },
        }
    )

    for review in reviews:

        values = platforms[review["source"]]

        values["total_reviews"] += 1

        if review["rating"] is not None:

            values["rated_reviews"] += 1

            values["rating_sum"] += review["rating"]

    for result in results:

        values = platforms[result["source"]]

        values["analyzed_reviews"] += 1

        values["sentiments"][

            result["sentiment"]

        ] += 1

    output = []

    for source, values in platforms.items():

        rated_count = values["rated_reviews"]

        output.append(

            {

                "source": source,

                "total_reviews": values[
                    "total_reviews"
                ],

                "rated_reviews": rated_count,

                "average_rating": (

                    round(

                        values["rating_sum"]

                        / rated_count,

                        2,
                    )

                    if rated_count

                    else None
                ),

                "analyzed_reviews": values[
                    "analyzed_reviews"
                ],

                "sentiments": values[
                    "sentiments"
                ],
            }
        )

    return sorted(

        output,

        key=lambda item: item["total_reviews"],

        reverse=True,
    )


# -----------------------------
# EMPTY PRODUCT ERROR
# -----------------------------

def no_reviews_error(
    collection_result=None,
):

    detail = (

        "No reviews were found for this product "

        "in the database or through fresh collection."
    )

    if collection_result:

        failed_urls = collection_result.get(

            "failed_urls",

            [],
        )

        empty_urls = collection_result.get(

            "empty_urls",

            [],
        )

        collected_reviews = collection_result.get(

            "reviews",

            [],
        )

        detail += (

            f" Collection returned "

            f"{len(collected_reviews)} reviews, "

            f"{len(empty_urls)} empty URLs and "

            f"{len(failed_urls)} failed URLs."
        )

    return HTTPException(

        status_code=404,

        detail=detail,
    )


# -----------------------------
# HEALTH CHECK
# -----------------------------

@router.get("/health")

def dashboard_health():

    return {

        "status": "healthy",

        "service": "review-dashboard",
    }


# -----------------------------
# MAIN DASHBOARD API
# -----------------------------

@router.post("/analyze")

async def analyze_product_dashboard(

    request: DashboardRequest,
):

    started = time.perf_counter()
    request_id = uuid.uuid4().hex[:12]

    brand = request.brand.strip()

    product_name = request.product_name.strip()

    product_url = request.product_url.strip()

    if product_url:
        # Expand short links (e.g. amzn.in/d/..., fkrt.it/...) safely off the event loop
        product_url = await run_in_threadpool(expand_product_url, product_url)
        try:
            product_url = await run_in_threadpool(validate_product_url, product_url)
        except ValueError as exc:
            # Allow known DB URLs even on transient DNS hiccup; otherwise block private/local URLs
            if "Private or local" in str(exc) or "Credentials" in str(exc) or "http or https" in str(exc):
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        database_identity = await run_in_threadpool(
            resolve_url_from_database,
            product_url,
        )

        if database_identity is not None:
            brand = brand or database_identity["brand"]
            product_name = (
                product_name
                or database_identity["product_name"]
            )
            product_url = database_identity["normalized_url"]

    if product_url and not (brand and product_name):
        try:
            resolved_url = await run_in_threadpool(
                resolve_product_from_url,
                product_url,
            )
            brand = brand or resolved_url["brand"]
            product_name = (
                product_name
                or resolved_url["product_name"]
            )
            product_url = resolved_url["normalized_url"]
        except Exception as exc:
            print(f"[Dashboard] URL metadata fetch failed ({type(exc).__name__}: {exc}); using DB/slug fallback...")
            database_identity = await run_in_threadpool(
                resolve_url_from_database,
                product_url,
            )

            if database_identity is not None:
                brand = brand or database_identity["brand"]
                product_name = (
                    product_name
                    or database_identity["product_name"]
                )
                product_url = database_identity["normalized_url"]
            else:
                try:
                    fallback = extract_identity_from_url(product_url)
                    brand = brand or fallback["brand"]
                    product_name = product_name or fallback["product_name"]
                    product_url = fallback["normalized_url"]
                    print(f"[Dashboard] Using URL slug fallback identity: brand={brand!r} product_name={product_name!r}")
                except Exception:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Could not resolve product URL: {exc}",
                    ) from exc

    path = cache_path(

        brand,

        product_name,
        product_url,
    )

    request_lock = None

    print(

        "\n========== DASHBOARD REQUEST =========="
    )

    print(f"Request ID: {request_id}")

    print(f"Brand: {brand}")

    print(f"Product: {product_name}")

    print(f"URL: {product_url or 'not provided'}")

    try:

        # --------------------------------
        # STEP 1: CHECK DASHBOARD CACHE
        # --------------------------------

        if not request.force_refresh:

            cached = await run_in_threadpool(

                read_cache,

                path,
            )

            if cached is not None:

                elapsed = round(

                    time.perf_counter() - started,

                    2,
                )

                print(

                    f"[Cache] HIT — {elapsed}s"
                )

                return {

                    **cached,

                    "cache_hit": True,

                    "response_time_seconds": elapsed,
                }

        print("[Cache] MISS")

        request_lock = await get_inflight_lock(
            str(path)
        )

        await request_lock.acquire()

        # A second identical request may have reached
        # the lock after the first request populated cache.

        if not request.force_refresh:
            cached = await run_in_threadpool(
                read_cache,
                path,
            )

            if cached is not None:
                elapsed = round(
                    time.perf_counter() - started,
                    2,
                )

                print(
                    f"[Cache] HIT AFTER IN-FLIGHT WAIT — "
                    f"{elapsed}s"
                )

                request_lock.release()
                request_lock = None

                return {
                    **cached,
                    "cache_hit": True,
                    "response_time_seconds": elapsed,
                }

        # --------------------------------
        # STEP 2: EXISTING DATABASE REVIEWS
        # --------------------------------

        db_started = time.perf_counter()

        resolution, reviews = (

            await run_in_threadpool(

                resolve_and_fetch,

                brand,

                product_name,
            )
        )

        print(

            f"[Database] Existing reviews: "

            f"{len(reviews)}"
        )

        print(

            f"[Database] Time: "

            f"{round(time.perf_counter() - db_started, 2)}s"
        )

        collection_attempted = False

        collection_result = None

        # --------------------------------
        # STEP 3: COLLECT NEW PRODUCT
        # --------------------------------

        if not reviews:

            collection_attempted = True

            print(

                "\n[Dashboard] No existing reviews."

                "\n[Dashboard] Starting fresh collection..."
            )

            from app.agents.collection_agent import (

                run_collection,
            )

            collection_started = time.perf_counter()

            collection_result = await run_collection(

                brand,

                product_name,
                product_url,
            )

            print(

                f"[Collection] Time: "

                f"{round(time.perf_counter() - collection_started, 2)}s"
            )

            # --------------------------------
            # STEP 4: DIRECT FRESH REVIEW FETCH
            # --------------------------------

            resolution, reviews = (

                await run_in_threadpool(

                    fetch_collected_reviews,

                    brand,

                    product_name,

                    collection_result,
                )
            )

            print(

                f"[Dashboard] Fresh database reviews: "

                f"{len(reviews)}"
            )

            # Fallback for reviews that were already
            # stored under a matching product alias.

            if not reviews:

                print(

                    "[Dashboard] Checking existing "

                    "product aliases..."
                )

                resolution, reviews = (

                    await run_in_threadpool(

                        resolve_and_fetch,

                        brand,

                        product_name,
                    )
                )

        # --------------------------------
        # STEP 5: VERIFY REVIEW AVAILABILITY
        # --------------------------------

        if not reviews:

            print(

                "[Dashboard] No reviews available."
            )

            raise no_reviews_error(

                collection_result
            )

        # --------------------------------
        # STEP 6: LOCAL-FIRST REVIEW INTELLIGENCE
        # --------------------------------

        print(

            "\n[Dashboard] Starting review intelligence pipeline..."

            f"\nReviews: {len(reviews)}"
        )

        analysis_started = time.perf_counter()

        intelligence = await run_in_threadpool(

            analyze_reviews,

            reviews,
        )

        print(

            f"[Intelligence] Analysis completed in "

            f"{round(time.perf_counter() - analysis_started, 2)}s "
            f"(method={intelligence.get('analysis_method')})"
        )

        # --------------------------------
        # STEP 7: ATTACH ORIGINAL REVIEW DATA
        # --------------------------------

        lookup_by_key = {
            (
                str(review.get("source") or "").strip().casefold(),
                str(review.get("id") or "").strip(),
            ): review
            for review in reviews
        }

        lookup = {

            review["id"]: review

            for review in reviews
        }

        enriched = []

        for result in intelligence["results"]:

            result_key = (
                str(result.get("source") or "").strip().casefold(),
                str(result.get("review_id") or "").strip(),
            )

            review = lookup_by_key.get(result_key) or lookup[

                result["review_id"]
            ]

            enriched.append(

                {

                    **result,

                    "source": review["source"],

                    "rating": review["rating"],

                    "review_text": (

                        review.get("text")

                        or ""
                    ),

                    "review_title": (

                        review.get("review_title")

                        or review.get("title")

                        or ""
                    ),

                    "verified_purchase": review.get(

                        "verified_purchase"
                    ),

                    "source_url": review.get(

                        "source_url"
                    ),

                    "review_images": (
                        review.get("review_images")
                        if isinstance(review.get("review_images"), list)
                        else []
                    ),
                }
            )

        # --------------------------------
        # STEP 7B: RESOLVE OFFICIAL PRODUCT IMAGE
        # --------------------------------

        image_started = time.perf_counter()
        canonical_name = resolution["canonical_name"]
        resolved_image = {
            "image_url": None,
            "image_source": None,
            "image_status": "unavailable",
        }
        try:
            image_candidates = []

            coll_img = (collection_result or {}).get("product_image")
            coll_img_source = (collection_result or {}).get("product_image_source")
            if coll_img:
                image_candidates.append(
                    {
                        "url": coll_img,
                        "source": coll_img_source or "collection",
                        "source_type": (
                            "marketplace"
                            if is_marketplace_source(coll_img_source or "")
                            else "official"
                        ),
                        "origin": (
                            "marketplace"
                            if is_marketplace_source(coll_img_source or "")
                            else "product_gallery"
                        ),
                    }
                )

            for rev in reviews:
                db_img = rev.get("product_image_url")
                db_img_src = rev.get("product_image_source") or rev.get("source") or ""
                if db_img:
                    image_candidates.append(
                        {
                            "url": db_img,
                            "source": db_img_src,
                            "source_type": (
                                "marketplace"
                                if is_marketplace_source(db_img_src)
                                else "official"
                            ),
                            "origin": (
                                "marketplace"
                                if is_marketplace_source(db_img_src)
                                else "json_ld"
                            ),
                        }
                    )

            resolved_image = select_best_product_image(
                image_candidates,
                product_name=canonical_name,
            )

            if resolved_image["image_status"] != "available":
                cached_image = await run_in_threadpool(
                    get_cached_product_image,
                    brand,
                    canonical_name,
                )
                if cached_image is not None:
                    resolved_image = cached_image

            if resolved_image["image_status"] != "available":
                source_urls = [
                    rev.get("source_url")
                    for rev in reviews
                    if rev.get("source_url")
                ]
                if product_url:
                    source_urls.insert(0, product_url)
                resolved_image = await run_in_threadpool(
                    resolve_product_image_from_urls,
                    brand,
                    canonical_name,
                    source_urls,
                )
            elif resolved_image.get("image_url"):
                await run_in_threadpool(
                    save_cached_product_image,
                    brand,
                    canonical_name,
                    resolved_image["image_url"],
                    resolved_image.get("image_source"),
                )
        except Exception as img_exc:
            # Optional image extraction must NEVER break review analysis.
            logger.warning(
                "Product image resolution failed (non-fatal): %s: %s",
                type(img_exc).__name__,
                img_exc,
            )
            resolved_image = {
                "image_url": None,
                "image_source": None,
                "image_status": "error",
            }

        print(
            f"[Image] status={resolved_image['image_status']} "
            f"source={resolved_image.get('image_source')} "
            f"time={round(time.perf_counter() - image_started, 2)}s"
        )

        # Build honest per-source diagnostics (preserving official & marketplace visibility).
        if collection_result and collection_result.get("source_diagnostics"):
            source_diagnostics = collection_result["source_diagnostics"]
        else:
            source_counts = Counter(
                str(rev.get("source") or "unknown").lower() for rev in reviews
            )
            source_img_counts = Counter()
            for rev in reviews:
                imgs = rev.get("review_images") or []
                if isinstance(imgs, list) and imgs:
                    source_img_counts[str(rev.get("source") or "unknown").lower()] += len(imgs)
            source_diagnostics = {
                src: {
                    "status": "database",
                    "before_dedup": int(cnt),
                    "after_dedup": int(cnt),
                    "review_images": int(source_img_counts.get(src, 0)),
                    "empty_reasons": [],
                    "errors": [],
                }
                for src, cnt in sorted(source_counts.items())
            }

        # --------------------------------
        # STEP 8: BUILD COMPLETE RESPONSE
        # --------------------------------

        response = {

            "status": "success",

            "product": {

                "brand": brand,

                "requested_name": product_name,

                "image_url": resolved_image.get("image_url"),

                "product_image_url": resolved_image.get("image_url"),

                "product_image_source": resolved_image.get("image_source"),

                "image_status": resolved_image.get("image_status", "unavailable"),

                "canonical_name": canonical_name,

                "matched_product_ids": resolution[
                    "matched_product_ids"
                ],

                "matched_products": resolution[
                    "matched_products"
                ],

                "matching_reason": resolution[
                    "reason"
                ],
            },

            "collection_attempted": (
                collection_attempted
            ),

            "source_diagnostics": source_diagnostics,

            "overview": calculate_overview(

                reviews,

                enriched,
            ),

            "platforms": calculate_platforms(

                reviews,

                enriched,
            ),

            "features": intelligence[
                "features"
            ],

            "top_pros": intelligence[
                "top_pros"
            ],

            "top_cons": intelligence[
                "top_cons"
            ],

            "customer_voice": intelligence[
                "customer_voice"
            ],

            "summary": intelligence[
                "summary"
            ],

            "analysis_method": intelligence.get(
                "analysis_method",
                "local_ml_intelligence",
            ),

            "keywords": intelligence.get(
                "keywords",
                [],
            ),

            "common_complaints": intelligence.get(
                "common_complaints",
                [],
            ),

            "isolated_concerns": intelligence.get(
                "isolated_concerns",
                [],
            ),

            "analysis_metadata": intelligence.get(
                "analysis_metadata",
                {},
            ),

            "review_insights": enriched,
        }

        # --------------------------------
        # STEP 9: SAVE DASHBOARD CACHE
        # --------------------------------

        await run_in_threadpool(

            write_cache,

            path,

            response,
        )

        elapsed = round(

            time.perf_counter() - started,

            2,
        )

        print(

            "\n========== DASHBOARD SUCCESS =========="
        )

        print(f"Product: {product_name}")

        print(f"Reviews: {len(reviews)}")

        print(f"Total time: {elapsed}s")

        print("Cache: SAVED")

        return {

            **response,

            "cache_hit": False,

            "response_time_seconds": elapsed,
        }

    # --------------------------------
    # ERROR HANDLING
    # --------------------------------

    except HTTPException:

        raise

    except RuntimeError as exc:

        logger.exception(

            "Dashboard analysis failed"
        )

        raise HTTPException(

            status_code=502,

            detail=str(exc),

        ) from exc

    except Exception as exc:

        logger.exception(

            "Unexpected dashboard error"
        )

        raise HTTPException(

            status_code=500,

            detail=(

                "Dashboard processing failed. "

                "Check the backend terminal."
            ),

        ) from exc

    finally:
        if request_lock is not None:
            request_lock.release()