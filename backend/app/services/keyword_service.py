"""Dynamic per-product keyword extraction service.

Uses a dedicated TF-IDF vectorizer fitted strictly on the current product's
review corpus (completely separate from the saved sentiment classification
vectorizer). Runs locally with zero network calls or LLM usage.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

# Negation tokens are deliberately EXCLUDED from stopwords so bigrams like
# "not good", "no effect", "never received", "not worth" are preserved.
GENERIC_STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also",
        "am", "an", "and", "any", "are", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "could", "day", "days", "did", "do", "does", "doing", "down", "during",
        "each", "even", "ever", "few", "first", "for", "from", "further",
        "get", "getting", "give", "given", "go", "going", "got", "had", "has",
        "have", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
        "itself", "just", "keep", "know", "like", "lot", "made", "make", "many",
        "may", "me", "might", "month", "months", "more", "most", "much", "must",
        "my", "myself", "need", "now", "of", "off", "on", "once", "one", "only",
        "or", "other", "our", "ours", "ourselves", "out", "over", "own",
        "please", "really", "same", "saw", "say", "see", "she", "should",
        "since", "so", "some", "still", "such", "take", "than", "that", "the",
        "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "thing", "things", "this", "those", "through", "time", "to",
        "too", "tried", "try", "trying", "two", "under", "until", "up", "use",
        "used", "using", "very", "want", "was", "way", "we", "week", "weeks",
        "well", "were", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "would", "year", "years", "you", "your",
        "yours", "yourself", "yourselves",
        # E-commerce / review boilerplate
        "amazon", "bought", "buy", "buying", "flipkart", "item", "items",
        "myntra", "nykaa", "order", "ordered", "product", "products", "purchase",
        "purchased", "purplle", "received", "review", "reviews", "seller",
        "star", "stars", "website",
    }
)

NEGATION_WORDS = frozenset(
    {
        "no", "not", "never", "nor", "neither", "cannot", "cant", "don't",
        "dont", "doesn't", "doesnt", "didn't", "didnt", "won't", "wont",
        "wouldn't", "wouldnt", "shouldn't", "shouldnt", "couldn't", "couldnt",
        "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "weren't",
        "werent", "hardly", "barely", "without",
    }
)

# Standalone unigrams that are too generic/noisy on their own but may still be
# useful inside bigrams (e.g., "not good", "worth buying", "great value").
NOISY_UNIGRAMS = frozenset(
    {
        "awesome", "bad", "best", "definitely", "feel", "feels", "felt",
        "fine", "good", "great", "little", "long", "looking", "love", "loved",
        "makes", "nice", "ok", "okay", "overall", "pretty", "quite", "super",
        "totally", "worth", "worst",
    }
) | NEGATION_WORDS

_URL_RE = re.compile(r"http\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z][a-z']{1,}")
_WS_RE = re.compile(r"\s+")


def _normalize_for_keywords(text: Any) -> str:
    if text is None:
        return ""
    value = str(text).lower()
    value = _URL_RE.sub(" ", value)
    value = _HTML_RE.sub(" ", value)
    value = value.replace("’", "'")
    # Preserve words and apostrophes while removing punctuation noise.
    value = re.sub(r"[^a-z0-9'\s-]+", " ", value)
    value = value.replace("-", " ")
    return _WS_RE.sub(" ", value).strip()


def _tokenize_preserving_negation(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    cleaned: list[str] = []
    for tok in tokens:
        tok = tok.strip("'")
        if len(tok) < 2:
            continue
        if tok in GENERIC_STOPWORDS and tok not in NEGATION_WORDS:
            continue
        cleaned.append(tok)
    return cleaned


def _is_informative_term(term: str) -> bool:
    parts = term.split()
    if not parts:
        return False
    if len(parts) == 1:
        word = parts[0]
        if word in NOISY_UNIGRAMS or word in GENERIC_STOPWORDS:
            return False
        if len(word) < 3:
            return False
        return True

    # Bigram rules
    first, second = parts[0], parts[1]
    if first == second:
        return False
    if first in NEGATION_WORDS and second in NEGATION_WORDS:
        return False
    # Reject bigrams made purely of generic stopwords (negation is allowed).
    if first in GENERIC_STOPWORDS and second in GENERIC_STOPWORDS:
        return False
    if all(len(part) < 3 and part not in NEGATION_WORDS for part in parts):
        return False
    return True


def _format_bigram_hit_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])")


def _extract_display_keywords(
    raw_texts: Sequence[str],
    review_ids: Sequence[str],
    top_n: int = 20,
) -> list[dict[str, Any]]:
    normalized_docs = [_normalize_for_keywords(text) for text in raw_texts]
    # Keep normalized docs that actually yield at least one token.
    non_empty_indices = [
        idx
        for idx, doc in enumerate(normalized_docs)
        if _tokenize_preserving_negation(doc)
    ]

    if not non_empty_indices:
        return []

    filtered_docs = [normalized_docs[idx] for idx in non_empty_indices]
    filtered_ids = [review_ids[idx] for idx in non_empty_indices]
    # Also build token-joined representations so bigrams survive removed fillers
    # like "value [for] money" -> "value money" won't falsely duplicate real text;
    # keep original normalized doc for accurate mention counting!
    n_docs = len(filtered_docs)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        tokenizer=_tokenize_preserving_negation,
        token_pattern=None,
        lowercase=False,
        min_df=1,
        max_features=1500,
        sublinear_tf=True,
    )

    try:
        matrix = vectorizer.fit_transform(filtered_docs)
    except ValueError:
        # Empty vocabulary (e.g., all punctuation, numbers, or stopwords).
        return []

    feature_names = vectorizer.get_feature_names_out()
    if len(feature_names) == 0:
        return []

    # Mean TF-IDF score across the corpus (deterministic).
    scores = matrix.mean(axis=0).A1

    # Also check raw bigram presence for common multi-word expressions with
    # stopword glue such as "value for money" -> map display label cleanly.
    glue_phrases = (
        ("value money", "value for money"),
        ("waste money", "waste of money"),
        ("easy use", "easy to use"),
        ("hard use", "hard to use"),
        ("value price", "value for price"),
    )
    glue_map = dict(glue_phrases)

    candidates: list[dict[str, Any]] = []
    seen_terms: set[str] = set()

    # Precompute token-joined doc strings for accurate matching of tokenizer output.
    joined_docs = [
        " ".join(_tokenize_preserving_negation(doc))
        for doc in filtered_docs
    ]

    for col_idx, raw_term in enumerate(feature_names):
        term = str(raw_term).strip()
        if not _is_informative_term(term):
            continue

        score = float(scores[col_idx])
        if score <= 0.0:
            continue

        pattern = _format_bigram_hit_pattern(term)
        display_term = term
        if term in glue_map:
            glue_label = glue_map[term]
            if any(glue_label in doc for doc in filtered_docs):
                display_term = glue_label

        if display_term in seen_terms:
            continue
        seen_terms.add(display_term)

        matching_ids: list[str] = []
        for doc_idx, (orig_doc, tok_doc) in enumerate(
            zip(filtered_docs, joined_docs)
        ):
            if pattern.search(orig_doc) or (
                display_term != term and display_term in orig_doc
            ) or pattern.search(tok_doc):
                matching_ids.append(filtered_ids[doc_idx])

        mentions = len(matching_ids)
        if mentions == 0:
            continue

        # Slight deterministic preference for informative bigrams that recur.
        rank_score = score * (1.15 if " " in display_term and mentions >= 2 else 1.0)

        candidates.append(
            {
                "keyword": display_term,
                "score": round(rank_score, 4),
                "mentions": mentions,
                "review_ids": matching_ids[:10],
            }
        )

    # Sort deterministically: score desc, mentions desc, keyword asc.
    candidates.sort(
        key=lambda item: (-item["score"], -item["mentions"], item["keyword"])
    )

    # Suppress redundant unigrams when a top-ranked bigram already dominates the
    # exact same reviews (keeps output crisp and product-specific).
    selected: list[dict[str, Any]] = []
    bigram_sets: list[tuple[set[str], set[str]]] = []

    for item in candidates:
        term = item["keyword"]
        if " " in term:
            selected.append(item)
            bigram_sets.append((set(term.split()), set(item["review_ids"])))
        else:
            dominated = any(
                term in tokens
                and item["mentions"] <= max(len(ids), 1)
                for tokens, ids in bigram_sets
            )
            if not dominated:
                selected.append(item)

        if len(selected) >= top_n:
            break

    return selected


def extract_keywords(
    reviews: Sequence[dict[str, Any]],
    top_n: int = 20,
) -> dict[str, Any]:
    """Extract dynamic unigram/bigram keywords for a product's review corpus.

    Returns:
        {"keywords": [{"keyword": str, "score": float, "mentions": int, "review_ids": list[str]}, ...]}
    """
    started = time.perf_counter()

    if not reviews:
        return {"keywords": []}

    raw_texts: list[str] = []
    review_ids: list[str] = []
    for review in reviews:
        text = str(
            review.get("text")
            or review.get("review_text")
            or review.get("body")
            or ""
        ).strip()
        rid = str(review.get("id") or review.get("review_id") or "").strip()
        if text:
            raw_texts.append(text)
            review_ids.append(rid)

    if not raw_texts:
        return {"keywords": []}

    keywords = _extract_display_keywords(raw_texts, review_ids, top_n=top_n)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    logger.info(
        "Extracted %d keywords from %d reviews in %.2f ms",
        len(keywords),
        len(raw_texts),
        elapsed_ms,
    )
    return {"keywords": keywords}
