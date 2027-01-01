"""Active product review intelligence pipeline (local-first, low-LLM).

Pipeline stages in `analyze_reviews()`:
1. Review validation and deduplication (preserving rating-only counts separately)
2. Training-compatible preprocessing + local Logistic Regression sentiment prediction
3. Dynamic per-product keyword extraction (separate TF-IDF pipeline)
4. Multi-category aspect extraction and clause-level sentiment analysis
5. Deterministic common complaint clustering (recurring >= 2 vs isolated == 1)
6. Evidence-aware pros and cons generation
7. Balanced, informative customer voice selection (verbatim customer quotes)
8. Deterministic evidence-based local verdict
9. Optional single-call Groq summary ONLY when REVIEW_INTELLIGENCE_MODE=hybrid

Legacy Groq per-batch functions (`analyze_batch`, `aggregate_features`,
`analyze_reviews_with_groq`) and `local_review_analysis` are retained solely
for backward compatibility and are NOT called by the active pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from app.preprocessing.language import is_english_or_hinglish
from app.services.aspect_service import analyze_aspects
from app.services.complaint_service import extract_complaints
from app.services.groq_client import ask_groq_json
from app.services.keyword_service import extract_keywords
from app.services.sentiment_service import (
    MODEL_VERSION,
    SENTIMENT_ENGINE,
    SentimentModelError,
    combine_review_fields,
    predict_sentiments,
)
from app.services.verdict_service import generate_local_verdict

logger = logging.getLogger(__name__)

SENTIMENTS = (
    "positive",
    "negative",
    "neutral",
    "mixed",
)

ALLOWED_INTELLIGENCE_MODES = frozenset({"local", "hybrid"})
DEFAULT_INTELLIGENCE_MODE = "local"
DEFAULT_FALLBACK_POLICY = "fail"


def get_intelligence_mode(override: str | None = None) -> str:
    """Resolve active intelligence mode (`local` default, or `hybrid`)."""
    raw = (
        override
        if override is not None
        else os.getenv("REVIEW_INTELLIGENCE_MODE", DEFAULT_INTELLIGENCE_MODE)
    )
    mode = str(raw or DEFAULT_INTELLIGENCE_MODE).strip().lower()
    if mode not in ALLOWED_INTELLIGENCE_MODES:
        logger.warning(
            "Invalid REVIEW_INTELLIGENCE_MODE=%r; defaulting to %r.",
            raw,
            DEFAULT_INTELLIGENCE_MODE,
        )
        return DEFAULT_INTELLIGENCE_MODE
    return mode


def get_sentiment_fallback_policy() -> str:
    """Return sentiment failure policy: 'fail' (default) or 'keyword_fallback'."""
    raw = os.getenv("SENTIMENT_FALLBACK_POLICY", DEFAULT_FALLBACK_POLICY)
    policy = str(raw or DEFAULT_FALLBACK_POLICY).strip().lower()
    if policy not in {"fail", "keyword_fallback"}:
        return DEFAULT_FALLBACK_POLICY
    return policy


# ---------------------------------------------------------------------------
# LEGACY KEYWORD LISTS & FUNCTIONS (retained for compatibility, NOT active)
# ---------------------------------------------------------------------------

POSITIVE_WORDS = {
    "amazing",
    "best",
    "effective",
    "excellent",
    "good",
    "great",
    "love",
    "lovely",
    "nice",
    "pleasant",
    "smooth",
    "soft",
    "works",
    "worth",
}

NEGATIVE_WORDS = {
    "bad",
    "burn",
    "burning",
    "damaged",
    "dry",
    "dull",
    "greasy",
    "itch",
    "itching",
    "irritation",
    "poor",
    "sticky",
    "terrible",
    "worse",
    "worst",
}

FEATURE_KEYWORDS = {
    "effectiveness": (
        "effective",
        "works",
        "result",
        "improvement",
        "reduced",
    ),
    "hair fall": (
        "hair fall",
        "fall control",
        "hair loss",
    ),
    "dandruff": (
        "dandruff",
        "flakes",
        "flaking",
    ),
    "irritation": (
        "itch",
        "itching",
        "irritat",
        "burn",
        "scalp",
    ),
    "fragrance": (
        "fragrance",
        "smell",
        "scent",
    ),
    "texture": (
        "texture",
        "sticky",
        "greasy",
        "smooth",
        "lightweight",
    ),
    "price": (
        "price",
        "cost",
        "value",
        "expensive",
    ),
    "packaging": (
        "packaging",
        "bottle",
        "leak",
    ),
}


def _short_summary(text: str, limit: int = 220) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "..."


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return singular if count == 1 else (plural or f"{singular}s")


def _describe_aspect_feedback(
    name: str,
    count: int,
    polarity: str,
    evidence: Sequence[str] = (),
) -> str:
    """Produce natural, evidence-grounded wording that never frames absence of a problem as a problem."""
    reviewer_word = _plural(count, "reviewer")
    review_word = _plural(count, "review")
    joined_evidence = " ".join(str(e or "") for e in evidence).lower()

    if name == "irritation":
        if polarity == "positive":
            return f"{count} {reviewer_word} reported no irritation."
        if polarity == "negative":
            return f"{count} {reviewer_word} reported irritation."
        return f"Neutral mentions of irritation appeared in {count} {review_word}."

    if name == "hair fall":
        if polarity == "positive":
            return f"{count} {reviewer_word} reported reduced or no hair fall."
        if polarity == "negative":
            return f"{count} {reviewer_word} reported hair fall concerns."
        return f"Neutral mentions of hair fall appeared in {count} {review_word}."

    if name == "dandruff":
        if polarity == "positive":
            return f"{count} {reviewer_word} reported reduced or no dandruff."
        if polarity == "negative":
            return f"{count} {reviewer_word} reported dandruff concerns."
        return f"Neutral mentions of dandruff appeared in {count} {review_word}."

    if name == "packaging":
        if polarity == "positive":
            return f"Positive feedback about packaging was reported in {count} {review_word}."
        if polarity == "negative":
            if re.search(r"\b(leak|leaks|leaked|leaking|leakage|spill|spilled)\b", joined_evidence):
                return f"{count} {reviewer_word} reported packaging leakage."
            if re.search(r"\b(broken|damaged|cracked|tampered)\b", joined_evidence):
                return f"{count} {reviewer_word} reported damaged packaging."
            return f"Complaints about packaging were reported in {count} {review_word}."
        return f"Neutral mentions of packaging appeared in {count} {review_word}."

    if polarity == "positive":
        return f"Positive feedback about {name} was reported in {count} {review_word}."
    if polarity == "negative":
        return (
            f"Negative feedback about {name} was reported in {count} {review_word}."
            if count >= 2
            else f"An isolated negative report about {name} appeared in 1 review."
        )
    return f"Neutral mentions of {name} appeared in {count} {review_word}."


def _concise_bullet_label(
    name: str,
    polarity: str,
    evidence: Sequence[str] = (),
) -> str:
    """Derive a concise, evidence-grounded bullet point for What Customers Love / Where It Falls Short."""
    joined = " ".join(str(e or "") for e in evidence).lower()

    if polarity == "positive":
        if name == "irritation":
            return "No irritation reported"
        if name == "hair fall":
            return "Reduced hair fall"
        if name == "dandruff":
            return "Helps reduce dandruff"
        if name == "texture":
            if "lightweight" in joined or "light weight" in joined:
                return "Lightweight texture"
            if "non sticky" in joined or "non-sticky" in joined:
                return "Non-sticky feel"
            if "non greasy" in joined or "non-greasy" in joined:
                return "Non-greasy texture"
            if "smooth" in joined:
                return "Smooth texture"
            return "Pleasant texture"
        if name == "fragrance":
            if "fragrance free" in joined or "fragrance-free" in joined or "no smell" in joined:
                return "Fragrance-free / mild"
            return "Pleasant fragrance"
        if name == "price/value":
            if "affordable" in joined:
                return "Affordable price"
            if "value for money" in joined or "worth" in joined:
                return "Good value for money"
            return "Fair pricing"
        if name == "absorption":
            return "Fast absorption"
        if name == "hydration":
            return "Hydrating feel"
        if name == "effectiveness":
            if "glow" in joined or "brighten" in joined:
                return "Visible glow / brightening"
            return "Effective results"
        if name == "packaging":
            return "Good packaging"
        if name == "usability":
            if "easy to use" in joined:
                return "Easy to use"
            return "Easy application"
        if name == "delivery":
            return "Fast delivery"
        if name == "quality":
            return "Good product quality"
        if name == "durability":
            return "Long-lasting durability"
        if name == "quantity":
            return "Generous quantity"
        if name == "customer service":
            return "Helpful customer service"
        return f"Positive {name}"

    # Negative polarity (concise complaint bullets)
    if name == "irritation":
        if re.search(r"\b(acne|pimple|pimples|breakout|breakouts)\b", joined):
            return "Causes breakouts"
        if re.search(r"\b(burn|burned|burning|sting|stinging)\b", joined):
            return "Burning or stinging sensation"
        if re.search(r"\b(redness|rash|rashes)\b", joined):
            return "Causes redness or rash"
        return "Causes irritation"
    if name == "hair fall":
        return "Hair fall concerns"
    if name == "dandruff":
        return "Dandruff or flaking"
    if name == "texture":
        if "sticky" in joined or "tacky" in joined:
            return "Product feels sticky"
        if "greasy" in joined or "oily" in joined:
            return "Feels greasy or oily"
        if "heavy" in joined:
            return "Feels heavy"
        return "Texture concerns"
    if name == "fragrance":
        if "strong" in joined or "overpowering" in joined:
            return "Strong fragrance"
        return "Unpleasant fragrance"
    if name == "packaging":
        if re.search(r"\b(leak|leaks|leaked|leaking|leakage|spill|spilled)\b", joined):
            return "Packaging leakage"
        if re.search(r"\b(broken|damaged|cracked|tampered)\b", joined):
            return "Damaged packaging"
        if re.search(r"\b(dropper|pump|cap|lid)\b", joined):
            return "Dispenser / dropper issues"
        return "Packaging issues"
    if name == "price/value":
        if "expensive" in joined or "overpriced" in joined or "pricey" in joined:
            return "Expensive for the price"
        return "Poor value for money"
    if name == "absorption":
        if "white cast" in joined:
            return "Leaves white cast"
        return "Slow absorption / residue"
    if name == "hydration":
        return "Feels drying"
    if name == "effectiveness":
        return "Limited or no results"
    if name == "delivery":
        if "late" in joined or "delay" in joined or "slow" in joined:
            return "Delayed delivery"
        return "Delivery issues"
    if name == "durability":
        if "oxidiz" in joined or "yellow" in joined:
            return "Product oxidation"
        return "Durability issues"
    if name == "quantity":
        return "Less quantity than expected"
    if name == "usability":
        return "Hard to use / apply"
    if name == "quality":
        return "Quality concerns"
    if name == "customer service":
        return "Customer service issues"
    return f"{name.capitalize()} issues"


def _build_pros_and_cons(
    features: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate concise, evidence-aware pros and cons strictly from aspect polarity counts.

    - Pros require positive aspect mentions > 0 (never generic filler).
    - Cons require negative aspect mentions > 0 (neutral mentions are NOT cons).
    - Avoids contradictory bullets when an aspect is overwhelmingly one-sided
      (e.g., 5 positive vs 0 negative never creates a con; 1 positive noise beside
      strong negative consensus is excluded unless genuinely mixed).
    """
    pros: list[dict[str, Any]] = []
    cons: list[dict[str, Any]] = []

    for item in features:
        name = item["name"]
        pos_count = int(item.get("positive", 0))
        neg_count = int(item.get("negative", 0))
        evidence = item.get("evidence", [])
        pos_ids = set(item.get("positive_review_ids", []))
        neg_ids = set(item.get("negative_review_ids", []))

        # Avoid noisy single-review contradiction against a dominant opposite consensus (>=3x & >=3 reviews)
        include_pro = pos_count > 0 and not (neg_count >= 3 and pos_count == 1 and neg_count >= pos_count * 3)
        include_con = neg_count > 0 and not (pos_count >= 3 and neg_count == 1 and pos_count >= neg_count * 3)

        if include_pro:
            label = _concise_bullet_label(name, "positive", evidence)
            pros.append(
                {
                    **item,
                    "display_label": (
                        "No irritation"
                        if name == "irritation"
                        else "Reduced hair fall"
                        if name == "hair fall"
                        else "Reduced dandruff"
                        if name == "dandruff"
                        else label
                    ),
                    "bullet": label,
                    "summary": _describe_aspect_feedback(name, pos_count, "positive", evidence),
                    "supporting_reviews": pos_count,
                    "sample_evidence": evidence[:2],
                    "supporting_review_ids": sorted(pos_ids)[:10],
                }
            )

        if include_con:
            label = _concise_bullet_label(name, "negative", evidence)
            cons.append(
                {
                    **item,
                    "display_label": (
                        "Reports of irritation"
                        if name == "irritation"
                        else "Hair fall concerns"
                        if name == "hair fall"
                        else "Dandruff concerns"
                        if name == "dandruff"
                        else label
                    ),
                    "bullet": label,
                    "summary": _describe_aspect_feedback(name, neg_count, "negative", evidence),
                    "supporting_reviews": neg_count,
                    "sample_evidence": evidence[:2],
                    "supporting_review_ids": sorted(neg_ids)[:10],
                }
            )

    pros.sort(key=lambda item: (-item["positive"], -item["mentions"], item["name"]))
    cons.sort(key=lambda item: (-item["negative"], -item["mentions"], item["name"]))
    return pros[:6], cons[:6]


def _keyword_fallback_predictions(
    reviews: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Explicitly labeled legacy keyword fallback (only used if policy permits)."""
    preds: list[dict[str, Any]] = []
    for review in reviews:
        text = combine_review_fields(review)
        if not text:
            preds.append(
                {
                    "review_id": review.get("id") or review.get("review_id"),
                    "source": review.get("source"),
                    "sentiment": None,
                    "confidence": None,
                    "status": "skipped_empty_text",
                    "cleaned_text": "",
                }
            )
            continue

        words = set(re.findall(r"[a-z]+", text.casefold()))
        positive = bool(words & POSITIVE_WORDS)
        negative = bool(words & NEGATIVE_WORDS)
        if positive and negative:
            sentiment = "mixed"
        elif positive:
            sentiment = "positive"
        elif negative:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        preds.append(
            {
                "review_id": review.get("id") or review.get("review_id"),
                "source": review.get("source"),
                "sentiment": sentiment,
                "confidence": None,
                "status": "fallback_keyword",
                "cleaned_text": text.casefold(),
            }
        )
    return preds


def create_customer_voice(reviews, results):
    """Select balanced, informative, verbatim customer reviews without duplicates.

    Preserves review_id, source, rating, sentiment, and original text meaning.
    """
    review_lookup_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    review_lookup_by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: set[str] = set()

    for review in reviews:
        rid = str(review.get("id") or review.get("review_id") or "").strip()
        src = str(review.get("source") or "").strip().casefold()
        if not rid:
            continue
        review_lookup_by_key[(src, rid)] = review
        if rid in review_lookup_by_id:
            duplicate_ids.add(rid)
        else:
            review_lookup_by_id[rid] = review

    grouped: dict[str, list[tuple[int, int, str, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for idx, result in enumerate(results):
        rid = str(result.get("review_id") or "").strip()
        src = str(result.get("source") or "").strip().casefold()
        review = review_lookup_by_key.get((src, rid))
        if review is None and rid not in duplicate_ids:
            review = review_lookup_by_id.get(rid)
        if review is None:
            continue

        raw_text = str(
            review.get("text")
            or review.get("review_text")
            or review.get("body")
            or ""
        ).strip()
        if not raw_text:
            continue

        # Prefer informative reviews (35-350 chars) and reviews with genuine customer photos.
        raw_images = review.get("review_images") or []
        has_images = 0 if (isinstance(raw_images, list) and len(raw_images) > 0) else 1
        length = len(raw_text)
        if 35 <= length <= 350:
            priority = 0
        elif length > 350:
            priority = 1
        elif length >= 15:
            priority = 2
        else:
            priority = 3

        sentiment = str(result.get("sentiment") or "").strip().lower()
        grouped[sentiment].append((has_images, priority, -min(length, 240), rid, result, review))

    for sentiment in grouped:
        grouped[sentiment].sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    voice: list[dict[str, Any]] = []
    seen_review_keys: set[tuple[str, str]] = set()
    seen_texts: set[str] = set()

    # Balanced selection: up to 3 representative reviews per available sentiment class (up to 6 total).
    preferred_order = ("positive", "negative", "neutral", "mixed")
    extra_sentiments = sorted(set(grouped) - set(preferred_order))
    for sentiment in (*preferred_order, *extra_sentiments):
        picked = 0
        for _, _, _, rid, result, review in grouped.get(sentiment, []):
            if picked >= 2:
                break
            src = str(review.get("source") or "").strip().casefold()
            review_key = (src, rid)
            if review_key in seen_review_keys:
                continue

            raw_text = str(
                review.get("text")
                or review.get("review_text")
                or review.get("body")
                or ""
            ).strip()
            norm_text = " ".join(raw_text.casefold().split())
            if norm_text in seen_texts:
                continue

            quote = raw_text
            if len(quote) > 350:
                quote = quote[:350].rstrip() + "..."

            review_images = review.get("review_images")
            if not isinstance(review_images, list):
                review_images = []
            review_images = [
                str(url).strip() for url in review_images if str(url or "").strip()
            ][:4]

            voice.append(
                {
                    "review_id": review.get("id") or review.get("review_id"),
                    "source": review.get("source"),
                    "rating": review.get("rating"),
                    "sentiment": sentiment,
                    "quote": quote,
                    "review_images": review_images,
                    "verified_purchase": review.get("verified_purchase"),
                }
            )
            seen_review_keys.add(review_key)
            seen_texts.add(norm_text)
            picked += 1

    return voice


def _compute_rating_stats(reviews: Sequence[dict[str, Any]]) -> tuple[float | None, int]:
    rated = [
        float(review["rating"])
        for review in reviews
        if review.get("rating") is not None
    ]
    if not rated:
        return None, 0
    return round(sum(rated) / len(rated), 2), len(rated)


def _deduplicate_reviews(
    reviews: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate by (source, id). Returns (unique_reviews, duplicate_id_count)."""
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    seen_ids_by_source: dict[str, set[str]] = defaultdict(set)

    for review in reviews:
        source = str(review.get("source") or "").strip().casefold()
        rid = str(review.get("id") or review.get("review_id") or "").strip()
        if not source or not rid:
            continue
        review_key = (source, rid)
        if review_key in unique:
            continue
        unique[review_key] = review
        seen_ids_by_source[rid].add(source)

    colliding_ids = sum(1 for sources in seen_ids_by_source.values() if len(sources) > 1)
    return list(unique.values()), colliding_ids


def _validate_groq_summary_response(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise RuntimeError("Groq summary response is not a JSON object.")

    required_fields = (
        "executive_summary",
        "verdict",
        "recommendation",
        "buying_considerations",
    )
    missing = [field for field in required_fields if field not in response]
    if missing:
        raise RuntimeError(f"Incomplete summary from Groq; missing: {missing}")

    if not isinstance(response["buying_considerations"], list):
        raise RuntimeError("Invalid buying_considerations from Groq; expected list.")

    executive_summary = str(response["executive_summary"] or "").strip()
    verdict = str(response["verdict"] or "").strip()
    recommendation = str(response["recommendation"] or "").strip()
    considerations = [
        str(item).strip()
        for item in response["buying_considerations"]
        if str(item).strip()
    ]

    if not executive_summary or not verdict or not recommendation:
        raise RuntimeError("Groq summary returned empty required text fields.")

    return {
        "executive_summary": executive_summary,
        "verdict": verdict,
        "recommendation": recommendation,
        "buying_considerations": considerations[:10],
    }


def _generate_hybrid_summary(
    *,
    total_reviews: int,
    written_reviews: int,
    sentiment_counts: dict[str, int],
    average_rating: float | None,
    rated_reviews: int,
    features: Sequence[dict[str, Any]],
    keywords: Sequence[dict[str, Any]],
    common_complaints: Sequence[dict[str, Any]],
    top_pros: Sequence[dict[str, Any]],
    top_cons: Sequence[dict[str, Any]],
    customer_voice: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Optional SINGLE Groq call sending ONLY aggregated evidence (never all raw reviews)."""
    payload = {
        "total_database_reviews": total_reviews,
        "classified_written_reviews": written_reviews,
        "sentiment_distribution": sentiment_counts,
        "average_star_rating": average_rating,
        "rated_reviews": rated_reviews,
        "top_keywords": [
            {"keyword": item["keyword"], "mentions": item["mentions"]}
            for item in keywords[:15]
        ],
        "feature_statistics": [
            {
                "name": item["name"],
                "mentions": item["mentions"],
                "positive": item["positive"],
                "negative": item["negative"],
                "neutral": item["neutral"],
                "mixed": item["mixed"],
                "unknown": item.get("unknown", 0),
            }
            for item in features[:20]
        ],
        "top_pros": [
            {"name": item["name"], "positive_reviews": item["positive"]}
            for item in top_pros[:6]
        ],
        "top_cons": [
            {"name": item["name"], "negative_reviews": item["negative"]}
            for item in top_cons[:6]
        ],
        "common_complaints": [
            {
                "theme": item["theme"],
                "unique_reviews": item["mentions"],
                "percentage": item["percentage"],
                "representative_text": item["representative_text"][:200],
            }
            for item in common_complaints[:8]
        ],
        "representative_quotes": [
            {
                "sentiment": item["sentiment"],
                "source": item["source"],
                "quote": item["quote"][:220],
            }
            for item in customer_voice[:6]
        ],
    }

    system_prompt = """
You are a conservative product intelligence analyst summarizing pre-computed local ML evidence.

Use ONLY the supplied aggregated statistics and representative quotes.
Do NOT invent numbers, ratings, features, complaints, or percentages.
Do NOT override or contradict the supplied sentiment counts.
Clearly distinguish star ratings from text sentiment and note small sample sizes.
Do NOT claim scientific confidence or universal product quality.

Return ONLY valid JSON:
{
    "executive_summary": "",
    "verdict": "",
    "recommendation": "",
    "buying_considerations": [""]
}
"""

    response = ask_groq_json(
        system_prompt,
        json.dumps(payload, ensure_ascii=False),
        max_tokens=1500,
    )
    return _validate_groq_summary_response(response)


def analyze_reviews(
    reviews: Sequence[dict[str, Any]],
    mode: str | None = None,
) -> dict[str, Any]:
    """Run the active local-first product review intelligence pipeline.

    Args:
        reviews: Review dictionaries (typically from `product_resolver.serialize_review`).
        mode: Optional override for `REVIEW_INTELLIGENCE_MODE` (`"local"` or `"hybrid"`).
    """
    pipeline_started = time.perf_counter()
    timings_ms: dict[str, float] = {}
    intelligence_mode = get_intelligence_mode(mode)
    fallback_policy = get_sentiment_fallback_policy()

    # 1. Validation & deduplication
    stage_started = time.perf_counter()
    unique_reviews, colliding_id_count = _deduplicate_reviews(reviews)
    if colliding_id_count:
        logger.warning(
            "Detected %d review ID(s) shared across multiple sources; preserving (source, id) separation.",
            colliding_id_count,
        )

    average_rating, rated_reviews = _compute_rating_stats(unique_reviews)
    raw_written_reviews = [
        review
        for review in unique_reviews
        if combine_review_fields(review)
    ]
    # Strictly keep English or Hinglish reviews only (filters out Arabic,
    # Devanagari, Tamil, Telugu, Spanish, etc. even if already stored in DB).
    written_reviews = [
        review
        for review in raw_written_reviews
        if is_english_or_hinglish(combine_review_fields(review))
    ]
    filtered_language_count = len(raw_written_reviews) - len(written_reviews)
    if filtered_language_count:
        logger.info(
            "Filtered out %d non-English/non-Hinglish written review(s).",
            filtered_language_count,
        )
    rating_only_count = len(unique_reviews) - len(raw_written_reviews)
    timings_ms["validation_dedup"] = round((time.perf_counter() - stage_started) * 1000.0, 2)

    if not written_reviews:
        local_summary = generate_local_verdict(
            total_reviews=len(unique_reviews),
            written_reviews=0,
            sentiment_counts={s: 0 for s in SENTIMENTS},
            average_rating=average_rating,
            rated_reviews=rated_reviews,
            top_pros=[],
            top_cons=[],
            common_complaints=[],
            isolated_concerns=[],
            sentiment_engine=SENTIMENT_ENGINE,
        )
        timings_ms["total"] = round((time.perf_counter() - pipeline_started) * 1000.0, 2)
        return {
            "results": [],
            "features": [],
            "top_pros": [],
            "top_cons": [],
            "customer_voice": [],
            "keywords": [],
            "common_complaints": [],
            "isolated_concerns": [],
            "summary": local_summary,
            "analysis_method": "local_ml_insufficient_text",
            "analysis_metadata": {
                "analysis_method": "local_ml_insufficient_text",
                "sentiment_engine": SENTIMENT_ENGINE,
                "model_version": MODEL_VERSION,
                "intelligence_mode": intelligence_mode,
                "summary_source": "deterministic",
                "llm_calls_used": 0,
                "fallback_used": False,
                "aspect_method": "not_run_no_text",
                "sample_counts": {
                    "input_reviews": len(reviews),
                    "unique_reviews": len(unique_reviews),
                    "written_reviews": 0,
                    "classified_reviews": 0,
                    "rating_only_reviews": rating_only_count,
                    "skipped_empty_text": rating_only_count,
                    "filtered_non_english_hinglish": filtered_language_count,
                },
                "timings_ms": timings_ms,
                "limitations": [
                    "No valid written review text was available for sentiment classification.",
                ],
            },
        }

    # 2. Local ML sentiment inference (authoritative for overall sentiment)
    stage_started = time.perf_counter()
    sentiment_engine = SENTIMENT_ENGINE
    fallback_used = False
    model_version: str | None = MODEL_VERSION

    try:
        predictions = predict_sentiments(written_reviews)
    except SentimentModelError as exc:
        if fallback_policy != "keyword_fallback":
            logger.error("Local ML sentiment inference failed: %s", exc)
            raise
        logger.warning(
            "Local ML inference failed (%s); SENTIMENT_FALLBACK_POLICY=keyword_fallback active.",
            exc,
        )
        predictions = _keyword_fallback_predictions(written_reviews)
        sentiment_engine = "keyword_rule_fallback"
        fallback_used = True
        model_version = None

    timings_ms["sentiment_inference"] = round((time.perf_counter() - stage_started) * 1000.0, 2)

    # Filter strictly to classified reviews (never invent labels for empty/invalid text).
    classified_reviews: list[dict[str, Any]] = []
    classified_preds: list[dict[str, Any]] = []
    skipped_empty_count = 0

    for review, pred in zip(written_reviews, predictions):
        if pred.get("sentiment") is None:
            skipped_empty_count += 1
            continue
        classified_reviews.append(review)
        classified_preds.append(pred)

    # 3. Dynamic keyword extraction (separate TF-IDF vectorizer)
    stage_started = time.perf_counter()
    keyword_output = extract_keywords(classified_reviews, top_n=20)
    keywords = keyword_output["keywords"]
    timings_ms["keyword_extraction"] = round((time.perf_counter() - stage_started) * 1000.0, 2)

    # 4. Aspect extraction & clause-level sentiment analysis
    stage_started = time.perf_counter()
    aspect_output = analyze_aspects(
        classified_reviews,
        use_ml_spans=not fallback_used,
    )
    features = aspect_output["features"]
    per_review_features = aspect_output["per_review_features"]
    negative_evidence = aspect_output["negative_evidence"]
    timings_ms["aspect_analysis"] = round((time.perf_counter() - stage_started) * 1000.0, 2)

    # Build aligned per-review result records preserving original review IDs & source.
    results: list[dict[str, Any]] = []
    low_confidence_count = 0
    conflict_count = 0

    for review, pred in zip(classified_reviews, classified_preds):
        source_key = str(review.get("source") or "").strip().casefold()
        rid = str(review.get("id") or review.get("review_id") or "").strip()
        raw_text = combine_review_fields(review)
        rev_features = per_review_features.get((source_key, rid), [])

        feat_sentiments = {
            f.get("sentiment")
            for f in rev_features
            if f.get("sentiment") in {"positive", "negative", "neutral", "mixed"}
        }
        ml_sentiment = pred["sentiment"]
        evidence_conflict = (
            (ml_sentiment == "negative" and feat_sentiments == {"positive"})
            or (ml_sentiment == "positive" and feat_sentiments == {"negative"})
        )
        low_conf = bool(pred.get("low_confidence", False))
        if low_conf:
            low_confidence_count += 1
        if evidence_conflict:
            conflict_count += 1

        results.append(
            {
                "review_id": review.get("id") or review.get("review_id"),
                "source": review.get("source"),
                "sentiment": ml_sentiment,
                "sentiment_confidence": pred.get("confidence"),
                "low_confidence": low_conf,
                "sentiment_evidence_conflict": evidence_conflict,
                "summary": _short_summary(raw_text),
                "features": rev_features,
            }
        )

    sentiment_counts_raw = Counter(item["sentiment"] for item in results)
    sentiment_counts = {
        sentiment: int(sentiment_counts_raw.get(sentiment, 0))
        for sentiment in SENTIMENTS
    }

    # 5. Common complaint clustering (recurring >= 2, isolated == 1)
    stage_started = time.perf_counter()
    complaint_output = extract_complaints(
        reviews=classified_reviews,
        overall_results=results,
        negative_evidence=negative_evidence,
    )
    common_complaints = complaint_output["complaints"]
    isolated_concerns = complaint_output["isolated_concerns"]
    timings_ms["complaint_clustering"] = round((time.perf_counter() - stage_started) * 1000.0, 2)

    # 6. Evidence-aware pros & cons
    top_pros, top_cons = _build_pros_and_cons(features)

    # 7. Customer voice (real verbatim quotes)
    customer_voice = create_customer_voice(classified_reviews, results)

    # 8. Deterministic evidence-based local verdict
    stage_started = time.perf_counter()
    summary = generate_local_verdict(
        total_reviews=len(unique_reviews),
        written_reviews=len(classified_reviews),
        sentiment_counts=sentiment_counts,
        average_rating=average_rating,
        rated_reviews=rated_reviews,
        top_pros=top_pros,
        top_cons=top_cons,
        common_complaints=common_complaints,
        isolated_concerns=isolated_concerns,
        sentiment_engine=sentiment_engine,
    )
    summary_source = "deterministic"
    llm_calls_used = 0
    timings_ms["verdict_generation"] = round((time.perf_counter() - stage_started) * 1000.0, 2)

    # 9. Optional ONE-CALL Groq summary ONLY in hybrid mode
    groq_error_note: str | None = None
    if intelligence_mode == "hybrid":
        stage_started = time.perf_counter()
        try:
            llm_calls_used = 1
            summary = _generate_hybrid_summary(
                total_reviews=len(unique_reviews),
                written_reviews=len(classified_reviews),
                sentiment_counts=sentiment_counts,
                average_rating=average_rating,
                rated_reviews=rated_reviews,
                features=features,
                keywords=keywords,
                common_complaints=common_complaints,
                top_pros=top_pros,
                top_cons=top_cons,
                customer_voice=customer_voice,
            )
            summary_source = "groq_hybrid"
        except Exception as error:
            groq_error_note = f"{type(error).__name__}: {error}"
            logger.warning(
                "Hybrid Groq summary unavailable (%s); preserving deterministic local summary.",
                groq_error_note,
            )
            summary_source = "deterministic_fallback"
        timings_ms["groq_summary"] = round((time.perf_counter() - stage_started) * 1000.0, 2)
    else:
        timings_ms["groq_summary"] = 0.0

    # Honest method labeling
    if fallback_used:
        analysis_method = (
            "keyword_fallback_with_groq_summary"
            if summary_source == "groq_hybrid"
            else "keyword_rule_fallback"
        )
    elif intelligence_mode == "hybrid" and summary_source == "groq_hybrid":
        analysis_method = "local_ml_hybrid_groq_summary"
    else:
        analysis_method = "local_ml_intelligence"

    timings_ms["total"] = round((time.perf_counter() - pipeline_started) * 1000.0, 2)

    logger.info(
        "Review intelligence complete: mode=%s method=%s engine=%s summary=%s llm_calls=%d reviews=%d/%d timings_ms=%s",
        intelligence_mode,
        analysis_method,
        sentiment_engine,
        summary_source,
        llm_calls_used,
        len(classified_reviews),
        len(unique_reviews),
        timings_ms,
    )

    limitations = [
        "The saved Logistic Regression classifier was trained on a small balanced dataset (195 reviews: 65 real rating-derived + 130 synthetic); held-out notebook metrics do not guarantee production accuracy on arbitrary product categories.",
        "Overall review sentiment is predicted as positive, negative, or neutral (3-class); mixed sentiment is reserved for aspect-level conflicts within a review.",
        "Aspect-level sentiment uses clause-level taxonomy and negation rules assisted by the full-review ML model, not a separately trained aspect-based sentiment model.",
        "Model predictions are automated estimates, not human-verified ground-truth labels.",
    ]
    if groq_error_note:
        limitations.append(
            f"Optional Groq summary call failed and fell back to the deterministic local summary ({groq_error_note})."
        )

    analysis_metadata = {
        "analysis_method": analysis_method,
        "sentiment_engine": sentiment_engine,
        "model_version": model_version,
        "intelligence_mode": intelligence_mode,
        "summary_source": summary_source,
        "llm_calls_used": llm_calls_used,
        "fallback_used": fallback_used,
        "aspect_method": aspect_output["aspect_method"],
        "sample_counts": {
            "input_reviews": len(reviews),
            "unique_reviews": len(unique_reviews),
            "written_reviews": len(written_reviews),
            "classified_reviews": len(classified_reviews),
            "rating_only_reviews": rating_only_count,
            "skipped_empty_text": skipped_empty_count,
            "filtered_non_english_hinglish": filtered_language_count,
            "colliding_ids_across_sources": colliding_id_count,
            "low_confidence_reviews": low_confidence_count,
            "sentiment_evidence_conflicts": conflict_count,
        },
        "timings_ms": timings_ms,
        "limitations": limitations,
    }

    return {
        "results": results,
        "features": features,
        "top_pros": top_pros,
        "top_cons": top_cons,
        "customer_voice": customer_voice,
        "keywords": keywords,
        "common_complaints": common_complaints,
        "isolated_concerns": isolated_concerns,
        "summary": summary,
        "analysis_method": analysis_method,
        "analysis_metadata": analysis_metadata,
    }


# ---------------------------------------------------------------------------
# LEGACY / INACTIVE FUNCTIONS (preserved for reference & import safety only)
# ---------------------------------------------------------------------------

def local_review_analysis(reviews):
    """DEPRECATED legacy rule-based fallback. Not used by active analyze_reviews()."""
    results = []
    all_feature_data = defaultdict(
        lambda: {
            "mentions": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "mixed": 0,
        }
    )

    for review in reviews:
        text = str(review.get("text") or "").strip()
        lowered = text.casefold()
        words = set(re.findall(r"[a-z]+", lowered))

        positive = bool(words & POSITIVE_WORDS)
        negative = bool(words & NEGATIVE_WORDS)

        if positive and negative:
            sentiment = "mixed"
        elif positive:
            sentiment = "positive"
        elif negative:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        features = []
        for feature_name, keywords in FEATURE_KEYWORDS.items():
            if not any(keyword in lowered for keyword in keywords):
                continue

            feature_sentiment = sentiment
            features.append(
                {
                    "name": feature_name,
                    "sentiment": feature_sentiment,
                    "reason": "Derived directly from review text.",
                }
            )
            all_feature_data[feature_name]["mentions"] += 1
            all_feature_data[feature_name][feature_sentiment] += 1

        results.append(
            {
                "review_id": review["id"],
                "sentiment": sentiment,
                "summary": _short_summary(text),
                "features": features,
            }
        )

    feature_list = [
        {"name": name, **values}
        for name, values in all_feature_data.items()
    ]
    feature_list.sort(key=lambda item: item["mentions"], reverse=True)

    return {
        "results": results,
        "features": feature_list,
        "top_pros": [item for item in feature_list if item["positive"] > 0][:8],
        "top_cons": [item for item in feature_list if item["negative"] > 0][:8],
        "customer_voice": create_customer_voice(reviews, results),
        "summary": {
            "executive_summary": (
                f"Legacy deterministic review-text assessment of {len(results)} reviews."
            ),
            "verdict": "Legacy deterministic fallback output.",
            "recommendation": "Review individual customer feedback below.",
            "buying_considerations": [],
        },
        "analysis_method": "deterministic_review_text_fallback",
    }


def create_batches(reviews):
    """LEGACY unused helper retained for backward compatibility."""
    batch = []
    total_chars = 0
    for review in reviews:
        text_size = len(review["text"])
        if batch and (len(batch) >= 12 or total_chars + text_size > 14000):
            yield batch
            batch = []
            total_chars = 0
        batch.append(review)
        total_chars += text_size
    if batch:
        yield batch


def normalize_feature_name(value):
    """LEGACY unused helper retained for backward compatibility."""
    return re.sub(r"\s+", " ", str(value).strip().casefold())


def analyze_batch(batch):
    """LEGACY unused Groq per-batch analyzer. Do NOT call from active pipeline."""
    payload = [
        {
            "review_id": review["id"],
            "source": review["source"],
            "rating": review["rating"],
            "review": review["text"][:8000],
        }
        for review in batch
    ]
    system_prompt = """
You are a product review intelligence analyst.
Return only valid JSON: {"results": [{"review_id": "R1", "sentiment": "positive", "summary": "", "features": []}]}
"""
    response = ask_groq_json(
        system_prompt,
        json.dumps(payload, ensure_ascii=False),
        max_tokens=6500,
    )
    return response.get("results", [])


def aggregate_features(results):
    """LEGACY unused feature aggregator retained for backward compatibility."""
    feature_data = defaultdict(
        lambda: {
            "mentions": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "mixed": 0,
        }
    )
    for result in results:
        review_features = {}
        for feature in result["features"]:
            name = feature["name"]
            sentiment = feature["sentiment"]
            if name not in review_features:
                review_features[name] = sentiment
            elif review_features[name] != sentiment:
                review_features[name] = "mixed"
        for name, sentiment in review_features.items():
            feature_data[name]["mentions"] += 1
            feature_data[name][sentiment] += 1
    features = [{"name": name, **values} for name, values in feature_data.items()]
    features.sort(key=lambda item: item["mentions"], reverse=True)
    return features


def generate_final_summary(total_reviews, results, features):
    """LEGACY Groq final summary wrapper retained for backward compatibility."""
    sentiment_counts = Counter(item["sentiment"] for item in results)
    return _generate_hybrid_summary(
        total_reviews=total_reviews,
        written_reviews=len(results),
        sentiment_counts={s: int(sentiment_counts.get(s, 0)) for s in SENTIMENTS},
        average_rating=None,
        rated_reviews=0,
        features=features,
        keywords=[],
        common_complaints=[],
        top_pros=[f for f in features if f.get("positive", 0) > 0][:6],
        top_cons=[f for f in features if f.get("negative", 0) > 0][:6],
        customer_voice=[],
    )


def analyze_reviews_with_groq(written_reviews, reviews):
    """LEGACY unused full-Groq pipeline retained for reference only."""
    results = []
    batches = list(create_batches(written_reviews))
    workers = max(1, min(2, int(os.getenv("REVIEW_ANALYSIS_WORKERS", "2"))))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch_results in executor.map(analyze_batch, batches):
            results.extend(batch_results)
    features = aggregate_features(results)
    top_pros = sorted(
        [item for item in features if item["positive"] > 0],
        key=lambda item: item["positive"],
        reverse=True,
    )[:8]
    top_cons = sorted(
        [item for item in features if item["negative"] > 0],
        key=lambda item: item["negative"],
        reverse=True,
    )[:8]
    customer_voice = create_customer_voice(written_reviews, results)
    summary = generate_final_summary(
        total_reviews=len(reviews),
        results=results,
        features=features,
    )
    return {
        "results": results,
        "features": features,
        "top_pros": top_pros,
        "top_cons": top_cons,
        "customer_voice": customer_voice,
        "summary": summary,
        "analysis_method": "groq",
    }
