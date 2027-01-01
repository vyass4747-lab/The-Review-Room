"""Aspect/feature extraction and clause-level sentiment analysis service.

Upgrades the legacy fixed-substring FEATURE_KEYWORDS logic with:
- Maintainable multi-category aspect taxonomy (not limited to skincare)
- Alias normalization to canonical aspect names
- Boundary-aware regex matching
- Sentence and contrast-clause splitting ("but", "however", "although", etc.)
- Negation-aware clause polarity combined with the existing full-review ML
  classifier when confidence is sufficient (NOT a separately trained ABSA model)
- At-most-once counting per aspect per review (multiple opposing mentions in one
  review are aggregated as "mixed")
- Internally consistent counts: positive + negative + neutral + mixed + unknown == mentions
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from typing import Any, Sequence

from app.services.sentiment_service import predict_text_spans

logger = logging.getLogger(__name__)

# Maintainable aspect taxonomy covering cosmetics, personal care, electronics,
# home goods, apparel, and general e-commerce products.
ASPECT_TAXONOMY: dict[str, tuple[str, ...]] = {
    "effectiveness": (
        "effectiveness", "effective", "ineffective", "works", "worked", "working",
        "work", "result", "results", "improvement", "improved", "improves",
        "reduced", "reduces", "difference", "glow", "glowing", "brightening",
        "brightened", "faded", "performance", "performs", "performed", "useful",
        "useless", "no effect",
    ),
    "quality": (
        "quality", "build quality", "material", "materials", "finish",
        "authentic", "fake", "counterfeit", "original", "genuine", "defective",
        "defect", "flimsy", "sturdy", "cheap quality", "premium", "craftsmanship",
        "formula", "formulation", "ingredients", "ingredient",
    ),
    "price/value": (
        "price", "pricing", "cost", "costly", "expensive", "overpriced",
        "affordable", "budget", "cheap", "value", "value for money", "worth",
        "worth the money", "worth buying", "waste of money", "money", "deal",
        "discount", "pricey",
    ),
    "packaging": (
        "packaging", "package", "packaged", "pack", "bottle", "bottles",
        "jar", "tube", "box", "cap", "lid", "pump", "dropper", "seal", "sealed",
        "leak", "leaks", "leaked", "leaking", "leakage", "spill", "spilled",
        "spilling", "broken bottle", "damaged bottle", "damaged box",
        "damaged packaging", "cracked", "tampered",
    ),
    "fragrance": (
        "fragrance", "fragrances", "smell", "smells", "smelled", "smelling",
        "scent", "scents", "scented", "unscented", "fragrance free",
        "fragrance-free", "odor", "odour", "aroma", "perfume", "perfumed",
        "stinks", "stinky",
    ),
    "texture": (
        "texture", "consistency", "sticky", "stickiness", "greasy", "greasiness",
        "oily", "heavy", "thick", "watery", "runny", "smooth", "silky", "soft",
        "lightweight", "light weight", "non sticky", "non-sticky", "non greasy",
        "non-greasy", "tacky", "rough", "grainy", "creamy", "gel",
    ),
    "absorption": (
        "absorption", "absorb", "absorbs", "absorbed", "absorbing",
        "fast absorbing", "quick absorbing", "sinks in", "sink in",
        "residue", "white cast", "layer", "sits on skin",
    ),
    "hydration": (
        "hydration", "hydrate", "hydrates", "hydrated", "hydrating",
        "moisture", "moisturize", "moisturises", "moisturizer", "moisturizing",
        "moisturising", "dry", "dryness", "drying", "dehydrated", "supple",
        "plump", "nourishing", "nourish", "nourishes", "flaky",
    ),
    "irritation": (
        "irritation", "irritate", "irritates", "irritated", "irritating",
        "itch", "itches", "itched", "itching", "itchy", "burn", "burns",
        "burned", "burning", "sting", "stings", "stinging", "rash", "rashes",
        "redness", "allergy", "allergic", "breakout", "breakouts", "acne",
        "pimples", "pimple", "purging", "sensitive", "sensitivity",
        "tingling", "reaction",
    ),
    "hair fall": (
        "hair fall", "hairfall", "hair loss", "fall control", "shedding",
        "hair thinning", "breakage", "hair breakage", "bald",
    ),
    "dandruff": (
        "dandruff", "flakes", "flaking", "scalp flakes", "itchy scalp",
    ),
    "usability": (
        "usability", "usable", "easy to use", "hard to use", "difficult to use",
        "application", "apply", "applying", "convenient", "inconvenient",
        "messy", "user friendly", "ergonomic", "intuitive", "comfortable",
        "uncomfortable", "setup", "instructions", "manual", "fit", "fits",
        "fitting", "size", "sizing",
    ),
    "durability": (
        "durability", "durable", "lasts", "lasted", "lasting", "long lasting",
        "long-lasting", "broke", "broken", "snapped", "wear and tear",
        "stopped working", "dead", "peeling", "fading", "cracking",
        "battery life", "battery", "shelf life", "oxidize", "oxidized",
        "oxidizes", "oxidation", "yellowed", "color changed",
    ),
    "delivery": (
        "delivery", "delivered", "deliver", "shipping", "shipped", "ship",
        "dispatch", "dispatched", "late delivery", "delayed delivery",
        "delayed", "delay", "delays", "courier", "transit", "arrived late",
        "arrived damaged", "on time", "fast delivery", "quick delivery",
        "slow delivery", "missing item", "wrong product", "wrong item",
    ),
    "quantity": (
        "quantity", "volume", "amount", "small bottle", "tiny", "less quantity",
        "half empty", "half-empty", "underfilled", "fill level", "size",
        "generous", "lasts long", "ml", "grams", "net weight", "pack size",
    ),
    "customer service": (
        "customer service", "customer support", "support", "service",
        "refund", "refunded", "return", "returned", "returns", "replacement",
        "replace", "replaced", "warranty", "seller", "response", "unresponsive",
        "helpful", "rude", "complaint", "exchange",
    ),
}

# Precompile boundary-aware regex patterns for every alias (longest alias first).
_COMPILED_ASPECT_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {}
for _aspect_name, _aliases in ASPECT_TAXONOMY.items():
    sorted_aliases = sorted(set(_aliases), key=len, reverse=True)
    _COMPILED_ASPECT_PATTERNS[_aspect_name] = [
        (
            alias,
            re.compile(
                rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                re.IGNORECASE,
            ),
        )
        for alias in sorted_aliases
    ]

# Split reviews into sentences, then contrast clauses.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+|\n+")
_CONTRAST_SPLIT_RE = re.compile(
    r"\s*(?:,?\s+\b(?:but|however|although|though|yet|except|whereas|while|unfortunately|despite)\b\s*)",
    re.IGNORECASE,
)

_NEGATION_TOKENS = frozenset(
    {
        "no", "not", "never", "nor", "neither", "none", "hardly", "barely",
        "without", "don't", "dont", "doesn't", "doesnt", "didn't", "didnt",
        "won't", "wont", "wouldn't", "wouldnt", "shouldn't", "shouldnt",
        "couldn't", "couldnt", "can't", "cant", "cannot", "isn't", "isnt",
        "aren't", "arent", "wasn't", "wasnt", "weren't", "werent",
    }
)

# Careful polarity lexicon for clause-level evidence (aspect sentiment only;
# NEVER used to override full-review ML predictions).
_POSITIVE_CLAUSE_TERMS = (
    "amazing", "awesome", "best", "brighten", "brightened", "brightens",
    "clear", "cleared", "comfortable", "control", "controlled", "controls",
    "convenient", "decent value", "durable", "easy to use", "effective",
    "excellent", "fade", "faded", "fades", "fast", "fast delivery", "fix",
    "fixed", "gentle", "genuine", "glow", "glowing", "good", "great", "help",
    "helped", "helpful", "helps", "high quality", "hydrate", "hydrated",
    "hydrates", "hydrating", "improve", "improved", "improvement", "improves",
    "intact", "lightweight", "light weight", "like", "liked", "long lasting",
    "love", "loved", "lovely", "mild", "moisturize", "moisturizes",
    "moisturizing", "moisturising", "nice", "no irritation", "no leak",
    "no leaks", "no smell", "non greasy", "non-greasy", "non sticky",
    "non-sticky", "on time", "original", "pleasant", "premium", "prevent",
    "prevents", "prompt", "quick", "quick delivery", "quickly", "radiant",
    "recommend", "recommended", "reduce", "reduced", "reduces", "refreshed",
    "reliable", "safe", "satisfied", "seamless", "silky", "smooth", "soft",
    "soothing", "stop", "stopped", "stops", "sturdy", "subtle", "suitable",
    "suited", "super", "superb", "value for money", "well packaged",
    "well packed", "wonderful", "wonderfully", "work", "works", "works great",
    "works well", "worked", "worked well", "worth", "worth it",
    "worth the money", "worth buying", "zero irritation", "affordable",
)

_NEGATIVE_CLAUSE_TERMS = (
    "allergic", "allergy", "awful", "bad", "barely", "breakout", "breakouts",
    "broke", "broken", "burn", "burned", "burning", "cheap quality",
    "counterfeit", "cracked", "damage", "damaged", "defect", "defective",
    "delay", "delayed", "dirty", "disappoint", "disappointed", "disappointing",
    "disappointment", "dry", "drying", "dryness", "dull", "expensive", "fake",
    "flaky", "flimsy", "greasy", "half empty", "half-empty", "hard to use",
    "harsh", "hate", "hated", "heavy", "horrible", "inconvenient", "ineffective",
    "inadequate", "irritate", "irritated", "irritating", "irritation", "itch",
    "itched", "itching", "itchy", "late", "late delivery", "leak", "leaked",
    "leaking", "leakage", "leaks", "less quantity", "messy", "missing",
    "no difference", "no effect", "no result", "no results", "not good",
    "not worth", "not effective", "not working", "odor", "odour", "oily",
    "overpriced", "oxidize", "oxidized", "oxidizes", "peeling", "pimple",
    "pimples", "poor", "pricey", "rash", "rashes", "redness", "returned",
    "rough", "rude", "runny", "scam", "sensitive", "shedding", "slow",
    "slow delivery", "small", "spill", "spilled", "spilling", "stale",
    "sticky", "sting", "stings", "stinging", "stinks", "stinky",
    "stopped working", "strong smell", "tacky", "tampered", "terrible",
    "tiny", "uncomfortable", "underfilled", "unpleasant", "unresponsive",
    "useless", "waste", "waste of money", "weak", "worse", "worst",
    "wrong item", "wrong product", "yellowed",
)

# Multi-word phrases that already encode their own polarity (don't flip them).
_INTRINSIC_NEGATED_POSITIVE = (
    "no irritation", "zero irritation", "without irritation",
    "free from irritation", "free of irritation",
    "did not cause irritation", "didn't cause irritation",
    "does not cause irritation", "doesn't cause irritation",
    "never caused irritation", "did not experience irritation",
    "didn't experience irritation", "no side effect", "no side effects",
    "no leak", "no leaks", "no leakage", "without leakage",
    "no smell", "no strong smell", "fragrance free", "fragrance-free",
    "non sticky", "non-sticky", "non greasy", "non-greasy",
    "no breakout", "no breakouts", "no redness",
    "no itching", "zero itching", "no itch",
    "did not cause itching", "didn't cause itching",
    "does not cause itching", "doesn't cause itching",
    "no white cast", "doesn't leak", "doesnt leak",
    "did not leak", "didn't leak", "never leaked", "not sticky",
    "not greasy", "not oily", "not irritating", "not harsh",
    "no hair fall", "reduced hair fall", "stopped hair fall",
    "controls hair fall", "controlled hair fall", "less hair fall",
    "reduced dandruff", "controls dandruff", "cleared dandruff",
    "no dandruff", "no dryness", "not dry", "not drying",
    "not heavy", "not overpowering",
)

_NEUTRAL_CLAUSE_TERMS = (
    "average", "decent", "fine", "just ok", "just okay", "moderate",
    "normal", "nothing special", "ok", "okay", "ordinary", "so so",
    "so-so", "standard",
)

# Precompile cue regexes
def _compile_terms(terms: Sequence[str]) -> list[tuple[str, re.Pattern[str]]]:
    return [
        (t, re.compile(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", re.IGNORECASE))
        for t in sorted(set(terms), key=len, reverse=True)
    ]

_POS_PATTERNS = _compile_terms(_POSITIVE_CLAUSE_TERMS)
_NEG_PATTERNS = _compile_terms(_NEGATIVE_CLAUSE_TERMS)
_NEU_PATTERNS = _compile_terms(_NEUTRAL_CLAUSE_TERMS)
_INTRINSIC_POS_PATTERNS = _compile_terms(_INTRINSIC_NEGATED_POSITIVE)

_ASPECT_ML_CONFIDENCE_THRESHOLD = 0.55


def split_into_clauses(text: str) -> list[str]:
    """Split a review into sentence/contrast clauses preserving readable evidence."""
    if not text or not str(text).strip():
        return []

    clauses: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(str(text).strip()):
        cleaned = sentence.strip()
        if not cleaned:
            continue
        sub_clauses = _CONTRAST_SPLIT_RE.split(cleaned)
        for sub in sub_clauses:
            sub_clean = sub.strip(" ,;:-")
            if sub_clean:
                clauses.append(sub_clean)
    return clauses


def _has_preceding_negation(clause_lower: str, match_start: int, window_words: int = 3) -> bool:
    prefix = clause_lower[:match_start].strip()
    if not prefix:
        return False
    tokens = re.findall(r"[a-z']+", prefix)
    return any(tok in _NEGATION_TOKENS for tok in tokens[-window_words:])


def _detect_aspects_in_clause(clause: str) -> list[tuple[str, str]]:
    """Return list of (canonical_aspect, matched_alias) present in clause."""
    found: list[tuple[str, str]] = []
    for aspect_name, patterns in _COMPILED_ASPECT_PATTERNS.items():
        for alias, pattern in patterns:
            if pattern.search(clause):
                found.append((aspect_name, alias))
                break
    return found


def _clause_cue_polarity(clause: str, aspect_name: str = "") -> tuple[str | None, str]:
    """Score local clause polarity with negation awareness.

    Returns (polarity_or_None, reason_text).
    """
    lowered = clause.lower().replace("’", "'")

    # Handle explicit positive negated-negative phrases first ("no irritation", "non-sticky").
    pos_score = 0
    neg_score = 0
    neu_score = 0
    consumed_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in consumed_spans)

    for phrase, pat in _INTRINSIC_POS_PATTERNS:
        m = pat.search(lowered)
        if m and not _overlaps(m.start(), m.end()):
            pos_score += 2
            consumed_spans.append((m.start(), m.end()))

    # Domain-safe cue for hair fall / dandruff: mentioning "hair fall" / "dandruff"
    # without reduction/absence verbs usually reports a concern.
    hair_fall_concern_re = re.compile(
        r"\b(caused|causes|causing|more|increased|increases|increasing|lot of|heavy|severe|worse|still)\b.*\b(hair fall|hairfall|hair loss|dandruff|flakes|shedding)\b"
        r"|\b(hair fall|hairfall|hair loss|dandruff|flakes|shedding)\b.*\b(increased|worse|started|bad|heavy|severe|too much|issue|problem)\b"
    )
    if aspect_name in {"hair fall", "dandruff"} and hair_fall_concern_re.search(lowered):
        neg_score += 2

    # Check negative phrases (respecting negation like "not bad", "did not cause irritation").
    for term, pat in _NEG_PATTERNS:
        m = pat.search(lowered)
        if not m or _overlaps(m.start(), m.end()):
            continue
        if term in {"not good", "not worth", "not effective", "not working", "no difference", "no effect", "no result", "no results"}:
            neg_score += 2
            consumed_spans.append((m.start(), m.end()))
            continue
        if _has_preceding_negation(lowered, m.start(), window_words=3):
            pos_score += 1
        else:
            neg_score += 1
        consumed_spans.append((m.start(), m.end()))

    # Check positive phrases (flip if directly negated, e.g., "not good", "does not reduce").
    for term, pat in _POS_PATTERNS:
        m = pat.search(lowered)
        if not m or _overlaps(m.start(), m.end()):
            continue
        if _has_preceding_negation(lowered, m.start(), window_words=3):
            neg_score += 1
        else:
            pos_score += 1
        consumed_spans.append((m.start(), m.end()))

    # Check neutral cues.
    for term, pat in _NEU_PATTERNS:
        m = pat.search(lowered)
        if m and not _overlaps(m.start(), m.end()):
            neu_score += 1
            consumed_spans.append((m.start(), m.end()))

    if pos_score > 0 and neg_score > 0:
        return "mixed", "Clause contains both positive and negative cues."
    if pos_score > 0:
        return "positive", "Clause-level positive evidence with negation handling."
    if neg_score > 0:
        return "negative", "Clause-level negative evidence with negation handling."
    if neu_score > 0:
        return "neutral", "Clause-level neutral cue."

    # Bare aspect problem words without other polarity words (e.g., "experienced irritation")
    if aspect_name == "irritation":
        m_irr = re.search(
            r"\b(irritation|itch|itching|itchy|burn|burning|rash|rashes|redness|breakout|breakouts|acne|allergic|allergy|sting|stinging)\b",
            lowered,
        )
        if m_irr:
            if _has_preceding_negation(lowered, m_irr.start(), window_words=3):
                return "positive", "Clause reports absence of irritation."
            return "negative", "Reported irritation/adverse reaction in clause."

    if aspect_name == "packaging":
        m_pkg = re.search(
            r"\b(leak|leaks|leaked|leaking|leakage|spill|spilled|broken|damaged|cracked|tampered)\b",
            lowered,
        )
        if m_pkg:
            if _has_preceding_negation(lowered, m_pkg.start(), window_words=3):
                return "positive", "Clause reports absence of packaging damage or leakage."
            return "negative", "Reported packaging damage or leakage in clause."

    return None, ""


def evaluate_clause_polarity(clause: str, aspect_name: str = "") -> tuple[str | None, str]:
    """Public helper returning (polarity_or_None, reason) for a single clause."""
    return _clause_cue_polarity(clause, aspect_name=aspect_name)


def analyze_aspects(
    reviews: Sequence[dict[str, Any]],
    overall_results_by_key: dict[tuple[str, str], dict[str, Any]] | None = None,
    use_ml_spans: bool = True,
) -> dict[str, Any]:
    """Extract aspects and determine clause-level aspect sentiment for each review.

    Args:
        reviews: Validated, deduplicated written reviews.
        overall_results_by_key: Optional mapping (not used to blindly overwrite
            aspect sentiment; reserved for metadata if needed).
        use_ml_spans: When True, consult the existing full-review ML classifier on
            clauses that lack explicit lexical/negation cues, accepting its label
            only when confidence >= threshold. Otherwise marks polarity "unknown".

    Returns dict with:
        - `per_review_features`: dict keyed by (source_lower, review_id) -> list of feature dicts
        - `features`: aggregated aspect summary list compatible with dashboard UI
        - `negative_evidence`: list of negative aspect evidence spans for complaint clustering
        - `aspect_method`: honest description of the clause-level strategy
    """
    started = time.perf_counter()

    # Step 1: Extract clauses and matched aspects for all reviews.
    pending_clauses: list[tuple[tuple[str, str], str, str, str, str]] = []
    # Tuple: (review_key, review_id, aspect_name, matched_alias, clause_text)
    clauses_needing_ml: list[tuple[int, str]] = []
    clause_polarities: list[tuple[str, str]] = []

    for review in reviews:
        source_key = str(review.get("source") or "").strip().casefold()
        review_id = str(review.get("id") or review.get("review_id") or "").strip()
        review_key = (source_key, review_id)
        text = str(
            review.get("text")
            or review.get("review_text")
            or review.get("body")
            or ""
        ).strip()
        if not text:
            continue

        clauses = split_into_clauses(text)
        for clause in clauses:
            aspects = _detect_aspects_in_clause(clause)
            for aspect_name, alias in aspects:
                polarity, reason = _clause_cue_polarity(clause, aspect_name=aspect_name)
                idx = len(pending_clauses)
                pending_clauses.append((review_key, review_id, aspect_name, alias, clause))
                if polarity is not None:
                    clause_polarities.append((polarity, reason))
                else:
                    clause_polarities.append(("unknown", "Insufficient reliable polarity signal in clause."))
                    if use_ml_spans:
                        clauses_needing_ml.append((idx, clause))

    # Step 2: Optional secondary signal from existing full-review ML model for
    # clauses without explicit negation/lexical cues.
    if use_ml_spans and clauses_needing_ml:
        span_texts = [text for _, text in clauses_needing_ml]
        try:
            ml_preds = predict_text_spans(span_texts)
            for (idx, _), pred in zip(clauses_needing_ml, ml_preds):
                sentiment = pred.get("sentiment")
                conf = pred.get("confidence")
                if (
                    pred.get("valid")
                    and sentiment in {"positive", "negative", "neutral"}
                    and conf is not None
                    and conf >= _ASPECT_ML_CONFIDENCE_THRESHOLD
                ):
                    clause_polarities[idx] = (
                        sentiment,
                        f"Estimated by full-review ML model on clause (conf={conf:.2f}; not an aspect-specific model).",
                    )
        except Exception as exc:
            logger.warning(
                "Aspect ML span scoring skipped due to error: %s: %s",
                type(exc).__name__,
                exc,
            )

    # Step 3: Aggregate per review (at most one count per aspect per review!).
    per_review_raw: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    negative_evidence: list[dict[str, Any]] = []

    for (review_key, review_id, aspect_name, alias, clause), (polarity, reason) in zip(
        pending_clauses, clause_polarities
    ):
        if polarity == "negative":
            negative_evidence.append(
                {
                    "review_id": review_id,
                    "source": review_key[0],
                    "aspect": aspect_name,
                    "alias": alias,
                    "text": clause[:280],
                }
            )

        existing = per_review_raw[review_key].get(aspect_name)
        if existing is None:
            per_review_raw[review_key][aspect_name] = {
                "name": aspect_name,
                "sentiment": polarity,
                "reason": reason,
                "evidence": clause[:240],
                "_seen_polarities": {polarity},
            }
        else:
            seen = existing["_seen_polarities"]
            seen.add(polarity)
            non_unknown = seen - {"unknown"}
            if "mixed" in non_unknown or (
                "positive" in non_unknown and "negative" in non_unknown
            ):
                existing["sentiment"] = "mixed"
                existing["reason"] = "Review contains both positive and negative evidence for this aspect."
            elif len(non_unknown) == 1:
                existing["sentiment"] = next(iter(non_unknown))
            elif existing["sentiment"] == "unknown" and polarity != "unknown":
                existing["sentiment"] = polarity
                existing["reason"] = reason
                existing["evidence"] = clause[:240]

    # Build clean per-review list & global aggregation.
    per_review_features: dict[tuple[str, str], list[dict[str, Any]]] = {}
    agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "mentions": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "mixed": 0,
            "unknown": 0,
            "review_ids": [],
            "evidence": [],
            "positive_review_ids": [],
            "negative_review_ids": [],
        }
    )

    for review_key, aspect_map in per_review_raw.items():
        review_id = review_key[1]
        feature_list: list[dict[str, Any]] = []
        for aspect_name, item in aspect_map.items():
            sentiment = item["sentiment"]
            evidence_text = item["evidence"]
            feature_list.append(
                {
                    "name": aspect_name,
                    "sentiment": sentiment,
                    "reason": item["reason"],
                    "evidence": evidence_text,
                }
            )

            bucket = agg[aspect_name]
            bucket["mentions"] += 1
            bucket[sentiment] += 1
            bucket["review_ids"].append(review_id)
            if len(bucket["evidence"]) < 3 and evidence_text not in bucket["evidence"]:
                bucket["evidence"].append(evidence_text)
            if sentiment == "positive":
                bucket["positive_review_ids"].append(review_id)
            elif sentiment == "negative":
                bucket["negative_review_ids"].append(review_id)

        feature_list.sort(key=lambda f: f["name"])
        per_review_features[review_key] = feature_list

    aggregated_features: list[dict[str, Any]] = []
    for name, bucket in agg.items():
        # Sanity invariant check
        total = (
            bucket["positive"]
            + bucket["negative"]
            + bucket["neutral"]
            + bucket["mixed"]
            + bucket["unknown"]
        )
        if total != bucket["mentions"]:
            raise RuntimeError(
                f"Aspect count inconsistency for {name!r}: sum={total} != mentions={bucket['mentions']}"
            )
        aggregated_features.append(
            {
                "name": name,
                "mentions": bucket["mentions"],
                "positive": bucket["positive"],
                "negative": bucket["negative"],
                "neutral": bucket["neutral"],
                "mixed": bucket["mixed"],
                "unknown": bucket["unknown"],
                "review_ids": bucket["review_ids"][:15],
                "evidence": bucket["evidence"],
                "positive_review_ids": bucket["positive_review_ids"][:10],
                "negative_review_ids": bucket["negative_review_ids"][:10],
            }
        )

    aggregated_features.sort(
        key=lambda item: (-item["mentions"], -item["positive"], item["name"])
    )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    logger.info(
        "Aspect analysis complete: %d aspects across %d reviews in %.2f ms",
        len(aggregated_features),
        len(reviews),
        elapsed_ms,
    )

    return {
        "per_review_features": per_review_features,
        "features": aggregated_features,
        "negative_evidence": negative_evidence,
        "aspect_method": "clause_level_taxonomy_negation_with_ml_fallback",
    }
