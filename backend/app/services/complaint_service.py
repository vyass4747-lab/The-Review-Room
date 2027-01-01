"""Deterministic local complaint clustering service.

Identifies recurring complaint themes from negative aspect evidence and negative
review sentences/clauses without KMeans arbitrary cluster counts or LLM calls.

Strictly differentiates:
- Common complaints (`complaints`): >= 2 unique supporting reviews
- Isolated concerns (`isolated_concerns`): exactly 1 unique supporting review
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from typing import Any, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.aspect_service import evaluate_clause_polarity, split_into_clauses

logger = logging.getLogger(__name__)

# Interpretable human-readable labels for aspect-based complaint groups.
_ASPECT_COMPLAINT_LABELS: dict[str, str] = {
    "effectiveness": "Weak or no effectiveness",
    "quality": "Quality concerns",
    "price/value": "Price / value concerns",
    "packaging": "Packaging issues",
    "fragrance": "Unpleasant or strong fragrance",
    "texture": "Unfavorable texture or consistency",
    "absorption": "Poor absorption or residue",
    "hydration": "Insufficient hydration or dryness",
    "irritation": "Skin irritation or sensitivity",
    "hair fall": "Hair fall concerns",
    "dandruff": "Dandruff or flaking concerns",
    "usability": "Usability or application issues",
    "durability": "Durability or shelf-life issues",
    "delivery": "Delivery or shipping issues",
    "quantity": "Quantity or fill-level concerns",
    "customer service": "Customer service issues",
}

_STOP_FOR_LABEL = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "has",
        "had", "was", "were", "are", "but", "not", "very", "too", "just",
        "really", "product", "item", "got", "also", "after", "using", "used",
        "use", "days", "week", "month", "been", "into", "when", "what", "will",
        "would", "could", "should", "they", "them", "their", "its", "it's",
        "don't", "didn't", "doesn't", "can't", "my", "our", "your", "his",
        "her", "she", "him", "all", "any", "out", "off", "one", "two",
        # Exclude positive/generic words so meaningless labels like
        # "Concerns about affordable / good" are never produced.
        "affordable", "amazing", "awesome", "best", "comfortable", "decent",
        "effective", "excellent", "fine", "gentle", "good", "great", "helpful",
        "like", "liked", "love", "loved", "lovely", "money", "nice", "okay",
        "pleasant", "positive", "price", "quality", "recommend", "recommended",
        "safe", "satisfied", "smooth", "soft", "super", "value", "well",
        "wonderful", "worth",
    }
)


def _refine_aspect_theme(aspect: str, evidence_texts: Sequence[str]) -> str:
    """Produce a more specific human-readable theme when evidence strongly supports it."""
    joined = " ".join(evidence_texts).lower()

    if aspect == "packaging":
        if re.search(r"\b(leak|leaks|leaked|leaking|leakage|spill|spilled)\b", joined):
            return "Packaging leakage"
        if re.search(r"\b(broken|damaged|cracked|tampered)\b", joined):
            return "Damaged packaging"
        if re.search(r"\b(dropper|pump|cap|lid)\b", joined):
            return "Packaging dispenser issues"

    if aspect == "irritation":
        if re.search(r"\b(acne|pimple|pimples|breakout|breakouts)\b", joined):
            return "Breakouts or acne"
        if re.search(r"\b(burn|burned|burning|sting|stinging)\b", joined):
            return "Burning or stinging sensation"
        if re.search(r"\b(itch|itched|itching|itchy)\b", joined):
            return "Itching or irritation"
        if re.search(r"\b(redness|rash|rashes)\b", joined):
            return "Redness or rash"

    if aspect == "delivery":
        if re.search(r"\b(late|delay|delayed|delays|slow)\b", joined):
            return "Delayed delivery"
        if re.search(r"\b(wrong|missing|damaged)\b", joined):
            return "Fulfillment or transit issues"

    if aspect == "texture":
        if re.search(r"\b(sticky|stickiness|tacky)\b", joined):
            return "Sticky texture"
        if re.search(r"\b(greasy|oily|heavy)\b", joined):
            return "Greasy or heavy feel"

    if aspect == "durability":
        if re.search(r"\b(oxidiz|yellow|color changed)\b", joined):
            return "Product oxidation or color change"
        if re.search(r"\b(broke|broken|snapped|stopped working)\b", joined):
            return "Product breakage or failure"

    if aspect == "price/value":
        if re.search(r"\b(expensive|overpriced|pricey|costly)\b", joined):
            return "High price / overpriced"
        if re.search(r"\b(waste of money|not worth)\b", joined):
            return "Poor value for money"

    return _ASPECT_COMPLAINT_LABELS.get(
        aspect,
        f"{aspect.capitalize()} concerns",
    )


def _select_representative_text(texts: Sequence[str]) -> str:
    """Pick the clearest, most informative verbatim customer complaint sentence."""
    unique: list[str] = []
    seen: set[str] = set()
    for text in texts:
        cleaned = str(text or "").strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)

    if not unique:
        return ""

    # Prefer sentences in the sweet spot of 25-200 characters (informative, concise).
    def _rank(sentence: str) -> tuple[int, int, str]:
        length = len(sentence)
        if 25 <= length <= 200:
            return (0, abs(length - 90), sentence)
        if length > 200:
            return (1, length, sentence)
        return (2, -length, sentence)

    chosen = min(unique, key=_rank)
    if len(chosen) > 280:
        chosen = chosen[:280].rstrip() + "..."
    return chosen


def _label_similarity_group(texts: Sequence[str]) -> str | None:
    """Generate a human-readable theme label from meaningful complaint terms.

    Returns None when no meaningful complaint tokens exist (preferring no label
    over meaningless output like 'Concerns about affordable / good').
    """
    words: dict[str, int] = defaultdict(int)
    for text in texts:
        tokens = re.findall(r"[a-z]{3,}", text.lower())
        seen_in_doc: set[str] = set()
        for tok in tokens:
            if tok in _STOP_FOR_LABEL or tok in seen_in_doc:
                continue
            seen_in_doc.add(tok)
            words[tok] += 1

    if not words:
        return None

    top = sorted(words.items(), key=lambda item: (-item[1], item[0]))[:2]
    phrase = " / ".join(word for word, _ in top)
    return f"Concerns about {phrase}"


def _cluster_uncategorized_clauses(
    items: Sequence[dict[str, Any]],
    similarity_threshold: float = 0.28,
) -> list[dict[str, Any]]:
    """Lightweight deterministic greedy TF-IDF + cosine similarity grouping."""
    if not items:
        return []

    texts = [item["text"] for item in items]
    if len(items) == 1:
        return [
            {
                "texts": [items[0]["text"]],
                "review_ids": {items[0]["review_id"]},
            }
        ]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return [
            {
                "texts": texts,
                "review_ids": {item["review_id"] for item in items},
            }
        ]

    sim_matrix = cosine_similarity(matrix)
    groups: list[dict[str, Any]] = []
    group_indices: list[list[int]] = []

    for idx, item in enumerate(items):
        best_group = -1
        best_sim = similarity_threshold
        for g_idx, member_idxs in enumerate(group_indices):
            avg_sim = float(sim_matrix[idx, member_idxs].mean())
            if avg_sim >= best_sim:
                best_sim = avg_sim
                best_group = g_idx

        if best_group >= 0:
            group_indices[best_group].append(idx)
            groups[best_group]["texts"].append(item["text"])
            groups[best_group]["review_ids"].add(item["review_id"])
        else:
            group_indices.append([idx])
            groups.append(
                {
                    "texts": [item["text"]],
                    "review_ids": {item["review_id"]},
                }
            )

    return groups


def extract_complaints(
    *,
    reviews: Sequence[dict[str, Any]],
    overall_results: Sequence[dict[str, Any]],
    negative_evidence: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Identify recurring complaint themes (`>=2` unique reviews) and isolated concerns (`==1`).

    Args:
        reviews: Validated, deduplicated written reviews.
        overall_results: Per-review sentiment predictions from ML classifier.
        negative_evidence: Negative clause-level aspect evidence from `aspect_service`.
    """
    started = time.perf_counter()

    analyzed_count = len(overall_results)
    if analyzed_count == 0:
        return {"complaints": [], "isolated_concerns": []}

    # 1. Group actual negative aspect evidence by canonical aspect name.
    #    Defense-in-depth: re-verify that negated-problem or positive clauses never enter.
    aspect_groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"review_ids": set(), "texts": []}
    )
    covered_negative_reviews: set[str] = set()

    for ev in negative_evidence:
        aspect = str(ev.get("aspect") or "").strip().lower()
        review_id = str(ev.get("review_id") or "").strip()
        text = str(ev.get("text") or "").strip()
        if not aspect or not review_id or not text:
            continue
        recheck_polarity, _ = evaluate_clause_polarity(text, aspect_name=aspect)
        if recheck_polarity in {"positive", "neutral"}:
            continue
        aspect_groups[aspect]["review_ids"].add(review_id)
        aspect_groups[aspect]["texts"].append(text)
        covered_negative_reviews.add(review_id)

    # 2. Collect ONLY genuinely negative clauses from ML-classified negative reviews
    #    that are NOT already represented in an aspect complaint group.
    #    Positive, neutral, and unknown clauses are NEVER turned into complaints,
    #    even when the overall ML sentiment is negative.
    review_text_lookup = {
        str(r.get("id") or r.get("review_id") or "").strip(): str(
            r.get("text") or r.get("review_text") or r.get("body") or ""
        ).strip()
        for r in reviews
    }

    uncategorized_items: list[dict[str, Any]] = []
    for res in overall_results:
        if res.get("sentiment") != "negative":
            continue
        rid = str(res.get("review_id") or "").strip()
        if not rid or rid in covered_negative_reviews:
            continue
        full_text = review_text_lookup.get(rid, "")
        if not full_text:
            continue
        clauses = split_into_clauses(full_text) or [full_text]
        negative_clauses = [
            clause
            for clause in clauses
            if evaluate_clause_polarity(clause)[0] == "negative"
        ]
        if not negative_clauses:
            # Conflict between overall ML sentiment and clause evidence:
            # preserve ML label in results, but do NOT fabricate complaints.
            continue
        chosen = _select_representative_text(negative_clauses)
        if chosen:
            uncategorized_items.append({"review_id": rid, "text": chosen})

    # Build normalized theme entries.
    raw_themes: list[dict[str, Any]] = []

    for aspect, data in aspect_groups.items():
        review_ids = sorted(data["review_ids"])
        mentions = len(review_ids)
        theme = _refine_aspect_theme(aspect, data["texts"])
        representative = _select_representative_text(data["texts"])
        raw_themes.append(
            {
                "theme": theme,
                "aspect": aspect,
                "mentions": mentions,
                "percentage": round((mentions / analyzed_count) * 100.0, 1),
                "representative_text": representative,
                "review_ids": review_ids,
                "grouping_method": "aspect_evidence",
            }
        )

    for group in _cluster_uncategorized_clauses(uncategorized_items):
        review_ids = sorted(group["review_ids"])
        mentions = len(review_ids)
        theme = _label_similarity_group(group["texts"])
        if not theme:
            continue
        representative = _select_representative_text(group["texts"])
        raw_themes.append(
            {
                "theme": theme,
                "aspect": None,
                "mentions": mentions,
                "percentage": round((mentions / analyzed_count) * 100.0, 1),
                "representative_text": representative,
                "review_ids": review_ids,
                "grouping_method": "tfidf_similarity",
            }
        )

    # Sort deterministically: mentions desc, percentage desc, theme asc.
    raw_themes.sort(
        key=lambda item: (-item["mentions"], -item["percentage"], item["theme"])
    )

    complaints = [item for item in raw_themes if item["mentions"] >= 2]
    isolated_concerns = [item for item in raw_themes if item["mentions"] == 1]

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    logger.info(
        "Complaint clustering complete: %d recurring theme(s), %d isolated concern(s) in %.2f ms",
        len(complaints),
        len(isolated_concerns),
        elapsed_ms,
    )

    return {
        "complaints": complaints,
        "isolated_concerns": isolated_concerns,
    }
