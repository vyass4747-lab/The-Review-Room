import json
import re
import os

from concurrent.futures import ThreadPoolExecutor

from collections import Counter, defaultdict

from app.services.groq_client import ask_groq_json


SENTIMENTS = (
    "positive",
    "negative",
    "neutral",
    "mixed",
)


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


def local_review_analysis(reviews):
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
            if not any(
                keyword in lowered
                for keyword in keywords
            ):
                continue

            feature_sentiment = sentiment
            features.append(
                {
                    "name": feature_name,
                    "sentiment": feature_sentiment,
                    "reason": (
                        "Derived directly from review text."
                    ),
                }
            )

            all_feature_data[feature_name]["mentions"] += 1
            all_feature_data[feature_name][feature_sentiment] += 1

        summary = text[:220].rstrip()

        if len(text) > len(summary):
            summary += "..."

        results.append(
            {
                "review_id": review["id"],
                "sentiment": sentiment,
                "summary": summary,
                "features": features,
            }
        )

    feature_list = [
        {
            "name": name,
            **values,
        }
        for name, values in all_feature_data.items()
    ]

    feature_list.sort(
        key=lambda item: item["mentions"],
        reverse=True,
    )

    strongest_features = [
        item["name"]
        for item in feature_list
        if item["positive"] > item["negative"]
    ][:4]

    complaint_features = [
        item["name"]
        for item in feature_list
        if item["negative"] > 0
    ][:4]

    representative_quotes = [
        str(review.get("text") or "").strip()
        for review in reviews
        if str(review.get("text") or "").strip()
    ][:3]

    if strongest_features:
        strengths_text = (
            "Customers most often described positive experiences with "
            + ", ".join(strongest_features)
            + "."
        )
    else:
        strengths_text = (
            "The written reviews do not show a recurring positive "
            "feature pattern."
        )

    if complaint_features:
        complaints_text = (
            "Recurring concerns in the written reviews include "
            + ", ".join(complaint_features)
            + "."
        )
    else:
        complaints_text = (
            "No recurring complaint feature was identified in the "
            "available written reviews."
        )

    sentiment_counts = Counter(
        item["sentiment"]
        for item in results
    )

    positive_count = sentiment_counts["positive"]
    negative_count = sentiment_counts["negative"]

    if positive_count > negative_count:
        verdict = (
            "The reviewed sample is predominantly positive."
        )
    elif negative_count > positive_count:
        verdict = (
            "The reviewed sample contains more negative feedback."
        )
    else:
        verdict = (
            "The reviewed sample contains mixed customer feedback."
        )

    return {
        "results": results,
        "features": feature_list,
        "top_pros": [
            item
            for item in feature_list
            if item["positive"] > 0
        ][:8],
        "top_cons": [
            item
            for item in feature_list
            if item["negative"] > 0
        ][:8],
        "customer_voice": create_customer_voice(
            reviews,
            results,
        ),
        "summary": {
            "executive_summary": (
                f"Deterministic review-text assessment of "
                f"{len(results)} collected reviews. "
                f"{strengths_text} {complaints_text}"
            ),
            "verdict": verdict,
            "recommendation": (
                "Review the actual customer feedback and feature "
                "mentions below before making a purchase decision."
            ),
            "buying_considerations": [
                strengths_text,
                complaints_text,
                "This is a deterministic fallback based only on "
                "the supplied customer review text.",
                *[
                    f"Customer feedback: {quote[:180]}"
                    for quote in representative_quotes
                ],
            ],
        },
        "analysis_method": "deterministic_review_text_fallback",
    }


def create_batches(reviews):

    batch = []
    total_chars = 0

    for review in reviews:

        text_size = len(review["text"])

        if batch and (
            len(batch) >= 12
            or total_chars + text_size > 14000
        ):

            yield batch

            batch = []
            total_chars = 0

        batch.append(review)
        total_chars += text_size

    if batch:
        yield batch


def normalize_feature_name(value):

    return re.sub(
        r"\s+",
        " ",
        str(value).strip().casefold(),
    )


def analyze_batch(batch):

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

Analyze every review independently.

Determine sentiment from the written review.
The rating is supporting context only.
Never assign sentiment based only on the rating.

Allowed sentiment values:
- positive
- negative
- neutral
- mixed

Use mixed when a customer expresses meaningful positive
and negative experiences in the same review.

Extract important product features discussed in the review.

Examples of feature names:
effectiveness, price, packaging, fragrance, absorption,
irritation, hydration, delivery, quality, usability.

Use short and consistent feature names.

Do not invent features or customer experiences.

Return exactly one result for every supplied review ID.

Return only valid JSON:

{
    "results": [
        {
            "review_id": "R1",
            "sentiment": "positive",
            "summary": "Short factual summary",
            "features": [
                {
                    "name": "effectiveness",
                    "sentiment": "positive",
                    "reason": "Customer reported improvement"
                }
            ]
        }
    ]
}
"""

    response = ask_groq_json(
        system_prompt,
        json.dumps(
            payload,
            ensure_ascii=False,
        ),
        max_tokens=6500,
    )

    raw_results = response.get("results")

    if not isinstance(raw_results, list):

        raise RuntimeError(
            "Groq review response does not contain results"
        )

    expected_ids = {
        review["id"]
        for review in batch
    }

    parsed_results = {}

    for item in raw_results:

        if not isinstance(item, dict):

            raise RuntimeError(
                "Invalid review analysis item"
            )

        review_id = str(
            item.get("review_id", "")
        ).strip()

        if review_id not in expected_ids:

            raise RuntimeError(
                f"Unexpected review ID returned: {review_id}"
            )

        if review_id in parsed_results:

            raise RuntimeError(
                f"Duplicate review analysis: {review_id}"
            )

        sentiment = str(
            item.get("sentiment", "")
        ).strip().lower()

        if sentiment not in SENTIMENTS:

            raise RuntimeError(
                f"Invalid sentiment for {review_id}"
            )

        raw_features = item.get(
            "features",
            [],
        )

        if not isinstance(raw_features, list):

            raise RuntimeError(
                f"Invalid features for {review_id}"
            )

        features = []

        for feature in raw_features:

            if not isinstance(feature, dict):

                raise RuntimeError(
                    f"Invalid feature for {review_id}"
                )

            name = normalize_feature_name(
                feature.get("name", "")
            )

            feature_sentiment = str(
                feature.get("sentiment", "")
            ).strip().lower()

            if (
                not name
                or feature_sentiment not in SENTIMENTS
            ):

                raise RuntimeError(
                    f"Invalid feature sentiment for {review_id}"
                )

            features.append(
                {
                    "name": name,

                    "sentiment": feature_sentiment,

                    "reason": str(
                        feature.get("reason", "")
                    ).strip(),
                }
            )

        parsed_results[review_id] = {

            "review_id": review_id,

            "sentiment": sentiment,

            "summary": str(
                item.get("summary", "")
            ).strip(),

            "features": features,
        }

    if set(parsed_results) != expected_ids:

        missing = expected_ids - set(parsed_results)

        raise RuntimeError(
            f"Groq did not analyze all reviews. Missing: {missing}"
        )

    return [
        parsed_results[review["id"]]
        for review in batch
    ]


def aggregate_features(results):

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

    features = []

    for name, values in feature_data.items():

        features.append(
            {
                "name": name,
                **values,
            }
        )

    features.sort(
        key=lambda item: item["mentions"],
        reverse=True,
    )

    return features


def create_customer_voice(reviews, results):

    review_lookup = {
        review["id"]: review
        for review in reviews
    }

    voice = []

    sentiment_counts = Counter()

    for result in results:

        sentiment = result["sentiment"]

        if sentiment_counts[sentiment] >= 2:
            continue

        review = review_lookup[
            result["review_id"]
        ]

        text = review["text"]

        if len(text) > 350:

            text = text[:350].rstrip() + "..."

        voice.append(
            {
                "review_id": review["id"],

                "source": review["source"],

                "rating": review["rating"],

                "sentiment": sentiment,

                "quote": text,
            }
        )

        sentiment_counts[sentiment] += 1

    return voice


def generate_final_summary(
    total_reviews,
    results,
    features,
):

    sentiment_counts = Counter(
        item["sentiment"]
        for item in results
    )

    representative = []

    selected_counts = Counter()

    for result in results:

        sentiment = result["sentiment"]

        if selected_counts[sentiment] >= 5:
            continue

        representative.append(
            {
                "sentiment": sentiment,

                "summary": result["summary"],
            }
        )

        selected_counts[sentiment] += 1

    payload = {

        "total_database_reviews": total_reviews,

        "analyzed_written_reviews": len(results),

        "sentiment_distribution": {
            sentiment: sentiment_counts[sentiment]
            for sentiment in SENTIMENTS
        },

        "feature_statistics": features[:30],

        "representative_review_summaries": representative,
    }

    system_prompt = """
You are a senior product intelligence analyst.

Create a concise, evidence-based product assessment using
the supplied sentiment statistics and feature findings.

Do not invent statistics, features, complaints or benefits.

Do not claim that the product is universally good or bad.

Consider:
- Overall customer satisfaction
- Major strengths
- Major weaknesses
- Repeated complaints
- Mixed customer experiences
- Whether the sample size is limited

Return only valid JSON:

{
    "executive_summary": "",
    "verdict": "",
    "recommendation": "",
    "buying_considerations": [""]
}
"""

    response = ask_groq_json(
        system_prompt,
        json.dumps(
            payload,
            ensure_ascii=False,
        ),
        max_tokens=2500,
    )

    required_fields = (
        "executive_summary",
        "verdict",
        "recommendation",
        "buying_considerations",
    )

    if any(
        field not in response
        for field in required_fields
    ):

        raise RuntimeError(
            "Incomplete final summary from Groq"
        )

    if not isinstance(
        response["buying_considerations"],
        list,
    ):

        raise RuntimeError(
            "Invalid buying considerations from Groq"
        )

    return {

        "executive_summary": str(
            response["executive_summary"]
        ),

        "verdict": str(
            response["verdict"]
        ),

        "recommendation": str(
            response["recommendation"]
        ),

        "buying_considerations": [
            str(item)
            for item in response["buying_considerations"]
        ],
    }


def analyze_reviews(reviews):

    unique_reviews = {}

    for review in reviews:
        review_key = (
            str(review.get("source") or "").strip().casefold(),
            str(review.get("id") or "").strip(),
        )

        if not review_key[0] or not review_key[1]:
            continue

        unique_reviews.setdefault(
            review_key,
            review,
        )

    written_reviews = [
        review
        for review in unique_reviews.values()
        if str(review.get("text") or "").strip()
    ]

    if not written_reviews:

        return {

            "results": [],

            "features": [],

            "top_pros": [],

            "top_cons": [],

            "customer_voice": [],

            "summary": {

                "executive_summary": (
                    "No written customer reviews are available."
                ),

                "verdict": (
                    "Insufficient written review data."
                ),

                "recommendation": (
                    "Collect more written reviews before "
                    "drawing a conclusion."
                ),

                "buying_considerations": [],
            },
        }

    local = local_review_analysis(written_reviews)

    try:
        summary = generate_final_summary(
            total_reviews=len(reviews),
            results=local["results"],
            features=local["features"],
        )

        local["summary"] = summary
        local["analysis_method"] = (
            "groq_summary_with_deterministic_sentiment"
        )

        return local

    except Exception as error:
        print(
            f"[Review Intelligence] Groq unavailable "
            f"({type(error).__name__}: {error}); "
            f"using deterministic review-text fallback."
        )

        return local


def analyze_reviews_with_groq(written_reviews, reviews):

    results = []

    batches = list(
        create_batches(written_reviews)
    )

    workers = max(
        1,
        min(
            2,
            int(
                os.getenv(
                    "REVIEW_ANALYSIS_WORKERS",
                    "2",
                )
            ),
        ),
    )

    # Process batches in parallel.

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        for batch_results in executor.map(
            analyze_batch,
            batches,
        ):

            results.extend(batch_results)

    features = aggregate_features(results)

    top_pros = sorted(
        [
            item
            for item in features
            if item["positive"] > 0
        ],
        key=lambda item: item["positive"],
        reverse=True,
    )[:8]

    top_cons = sorted(
        [
            item
            for item in features
            if item["negative"] > 0
        ],
        key=lambda item: item["negative"],
        reverse=True,
    )[:8]

    customer_voice = create_customer_voice(
        written_reviews,
        results,
    )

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