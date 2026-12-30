import hashlib
import asyncio
import json
import logging
import os
import tempfile
import time

from collections import Counter, defaultdict

from pathlib import Path

from fastapi import APIRouter, HTTPException

from pydantic import BaseModel

from starlette.concurrency import run_in_threadpool


# -----------------------------
# EXISTING SERVICES
# -----------------------------

from app.services.product_resolver import (
    resolve_and_fetch,
    fetch_collected_reviews,
)

from app.services.review_intelligence import (
    analyze_reviews,
    SENTIMENTS,
)


# -----------------------------
# ROUTER
# -----------------------------

logger = logging.getLogger(__name__)

router = APIRouter(

    prefix="/api/dashboard",

    tags=["Review Dashboard"],
)


# -----------------------------
# DASHBOARD CACHE
# -----------------------------

CACHE_DIR = (

    Path(__file__).resolve().parents[1]

    / ".dashboard_cache"
)


# Version 3 prevents using old dashboard
# responses after the latest integration changes.

CACHE_VERSION = 3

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

    brand: str

    product_name: str

    force_refresh: bool = False


def cache_path(
    brand,
    product_name,
):

    normalized = "|".join(

        " ".join(value.casefold().split())

        for value in (
            brand,
            product_name,
        )
    )

    key = hashlib.sha256(

        normalized.encode("utf-8")

    ).hexdigest()

    return CACHE_DIR / (

        f"v{CACHE_VERSION}_{key}.json"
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

    brand = request.brand.strip()

    product_name = request.product_name.strip()

    if not brand or not product_name:

        raise HTTPException(

            status_code=400,

            detail=(

                "Brand and product name "

                "are required."
            ),
        )

    path = cache_path(

        brand,

        product_name,
    )

    request_lock = None

    print(

        "\n========== DASHBOARD REQUEST =========="
    )

    print(f"Brand: {brand}")

    print(f"Product: {product_name}")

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
        # STEP 6: GROQ REVIEW INTELLIGENCE
        # --------------------------------

        print(

            "\n[Dashboard] Starting Groq analysis..."

            f"\nReviews: {len(reviews)}"
        )

        analysis_started = time.perf_counter()

        intelligence = await run_in_threadpool(

            analyze_reviews,

            reviews,
        )

        print(

            f"[Groq] Analysis completed in "

            f"{round(time.perf_counter() - analysis_started, 2)}s"
        )

        # --------------------------------
        # STEP 7: ATTACH ORIGINAL REVIEW DATA
        # --------------------------------

        lookup = {

            review["id"]: review

            for review in reviews
        }

        enriched = []

        for result in intelligence["results"]:

            review = lookup[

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
                }
            )

        # --------------------------------
        # STEP 8: BUILD COMPLETE RESPONSE
        # --------------------------------

        response = {

            "status": "success",

            "product": {

                "brand": brand,

                "requested_name": product_name,

                "image_url": (
                    (collection_result or {}).get(
                        "product_image"
                    )
                    or None
                ),

                "product_image_url": (
                    (collection_result or {}).get(
                        "product_image"
                    )
                    or None
                ),

                "canonical_name": resolution[
                    "canonical_name"
                ],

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
                "groq",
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