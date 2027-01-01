"""Local ML sentiment prediction service using the saved TF-IDF + Logistic Regression artifacts.

Preserves exact training-time preprocessing from notebook/sentiment_analysis.ipynb:
- Combine review title and body (without duplicating when `text` is already combined)
- Lowercase
- Remove URLs
- Remove HTML tags
- Normalize whitespace
- Strip leading/trailing whitespace

Does NOT apply stemming, lemmatization, stopword removal, punctuation removal,
custom tokenization, or refitting.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib

logger = logging.getLogger(__name__)

ML_DIR = Path(__file__).resolve().parents[1] / "ml"
MODEL_FILENAME = "sentiment_model.pkl"
VECTORIZER_FILENAME = "tfidf_vectorizer.pkl"

MODEL_VERSION = "tfidf_logreg_v1"
SENTIMENT_ENGINE = "logistic_regression_tfidf"
VALID_SENTIMENTS = frozenset({"positive", "negative", "neutral"})
LOW_CONFIDENCE_THRESHOLD = 0.45

_URL_PATTERN = re.compile(r"http\S+|www\.\S+")
_HTML_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")

_LOAD_LOCK = threading.Lock()
_CACHED_BUNDLE: SentimentModelBundle | None = None


class SentimentModelError(RuntimeError):
    """Raised when sentiment model artifacts cannot be loaded or produce invalid output."""


@dataclass(frozen=True)
class SentimentModelBundle:
    model: Any
    vectorizer: Any
    model_path: Path
    vectorizer_path: Path
    load_time_ms: float
    model_version: str = MODEL_VERSION


def _clean_field(value: Any) -> str:
    """Convert None / NaN / non-string field values to stripped strings."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() == "nan" and isinstance(value, (float, int)):
        return ""
    return text


def combine_review_fields(review: dict[str, Any]) -> str:
    """Extract combined title + body text from a review dict without duplicating the title.

    Handles both resolver-serialized reviews (`title`, `body`, `text`) and raw DB/CSV
    dicts (`review_title`, `review_text`, `text`).
    """
    title = _clean_field(
        review.get("title")
        if review.get("title") is not None
        else review.get("review_title")
    )
    body = _clean_field(
        review.get("body")
        if review.get("body") is not None
        else review.get("review_text")
    )

    if title or body:
        if title and body:
            if title == body:
                return title
            return f"{title} {body}".strip()
        return title or body

    return _clean_field(review.get("text"))


def clean_review_text(text: Any) -> str:
    """Exact training-time preprocessing from notebook/sentiment_analysis.ipynb."""
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""

    value = str(text).lower()
    value = _URL_PATTERN.sub("", value)
    value = _HTML_PATTERN.sub("", value)
    value = _WHITESPACE_PATTERN.sub(" ", value)
    return value.strip()


def _validate_bundle(
    model: Any,
    vectorizer: Any,
    model_path: Path,
    vectorizer_path: Path,
) -> None:
    if not hasattr(model, "predict"):
        raise SentimentModelError(
            f"Loaded model at {model_path} does not implement predict()."
        )
    if not hasattr(vectorizer, "transform"):
        raise SentimentModelError(
            f"Loaded vectorizer at {vectorizer_path} does not implement transform()."
        )

    probe = vectorizer.transform(["product"])
    vec_features = probe.shape[1]
    model_features = getattr(model, "n_features_in_", None)

    if model_features is not None and int(model_features) != int(vec_features):
        raise SentimentModelError(
            f"Incompatible artifact dimensions: model expects {model_features} "
            f"features but vectorizer produces {vec_features}."
        )

    classes = getattr(model, "classes_", None)
    if classes is None:
        raise SentimentModelError(
            f"Loaded model at {model_path} is missing classes_ attribute."
        )

    normalized_classes = {str(label).strip().lower() for label in classes}
    invalid_classes = normalized_classes - VALID_SENTIMENTS
    if invalid_classes:
        raise SentimentModelError(
            f"Model defines unsupported sentiment labels: {sorted(invalid_classes)}. "
            f"Expected subset of {sorted(VALID_SENTIMENTS)}."
        )
    if not normalized_classes:
        raise SentimentModelError("Loaded model has an empty classes_ list.")


def load_sentiment_artifacts(
    model_dir: Path | None = None,
    force_reload: bool = False,
) -> SentimentModelBundle:
    """Load sentiment model and TF-IDF vectorizer once per process (thread-safe)."""
    global _CACHED_BUNDLE

    if (
        not force_reload
        and model_dir is None
        and _CACHED_BUNDLE is not None
    ):
        return _CACHED_BUNDLE

    with _LOAD_LOCK:
        if (
            not force_reload
            and model_dir is None
            and _CACHED_BUNDLE is not None
        ):
            return _CACHED_BUNDLE

        base_dir = Path(model_dir) if model_dir is not None else ML_DIR
        model_path = base_dir / MODEL_FILENAME
        vectorizer_path = base_dir / VECTORIZER_FILENAME

        if not model_path.is_file():
            raise SentimentModelError(
                f"Sentiment model artifact not found at: {model_path}"
            )
        if not vectorizer_path.is_file():
            raise SentimentModelError(
                f"TF-IDF vectorizer artifact not found at: {vectorizer_path}"
            )

        started = time.perf_counter()
        try:
            model = joblib.load(model_path)
            vectorizer = joblib.load(vectorizer_path)
        except Exception as exc:
            raise SentimentModelError(
                f"Failed to load sentiment artifacts from {base_dir}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        _validate_bundle(model, vectorizer, model_path, vectorizer_path)
        load_ms = round((time.perf_counter() - started) * 1000.0, 2)

        logger.info(
            "Loaded sentiment artifacts from %s in %.2f ms (version=%s, classes=%s, n_features=%s)",
            base_dir,
            load_ms,
            MODEL_VERSION,
            list(model.classes_),
            getattr(model, "n_features_in_", "unknown"),
        )

        bundle = SentimentModelBundle(
            model=model,
            vectorizer=vectorizer,
            model_path=model_path,
            vectorizer_path=vectorizer_path,
            load_time_ms=load_ms,
            model_version=MODEL_VERSION,
        )

        if model_dir is None:
            _CACHED_BUNDLE = bundle

        return bundle


def reset_sentiment_cache() -> None:
    """Clear the cached artifact bundle (intended for unit tests)."""
    global _CACHED_BUNDLE
    with _LOAD_LOCK:
        _CACHED_BUNDLE = None


def _validate_label(raw_label: Any) -> str:
    label = str(raw_label).strip().lower()
    if label not in VALID_SENTIMENTS:
        raise SentimentModelError(
            f"Model returned invalid sentiment label {raw_label!r}. "
            f"Allowed labels: {sorted(VALID_SENTIMENTS)}."
        )
    return label


def predict_text_spans(
    texts: Sequence[str],
    model_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run batch sentiment inference on arbitrary text spans.

    NOTE: The underlying Logistic Regression model was trained on full product
    reviews (195 reviews: 65 real + 130 synthetic), not an aspect-specific dataset.
    Use span predictions with appropriate caution and document this limitation.
    """
    if not texts:
        return []

    cleaned = [clean_review_text(text) for text in texts]
    valid_indices = [idx for idx, text in enumerate(cleaned) if text]

    output: list[dict[str, Any]] = [
        {
            "sentiment": None,
            "confidence": None,
            "cleaned_text": cleaned[idx],
            "valid": False,
        }
        for idx in range(len(texts))
    ]

    if not valid_indices:
        return output

    bundle = load_sentiment_artifacts(model_dir=model_dir)
    valid_texts = [cleaned[idx] for idx in valid_indices]

    started = time.perf_counter()
    try:
        matrix = bundle.vectorizer.transform(valid_texts)
        predictions = bundle.model.predict(matrix)
        probabilities = (
            bundle.model.predict_proba(matrix)
            if hasattr(bundle.model, "predict_proba")
            else None
        )
    except Exception as exc:
        raise SentimentModelError(
            f"Sentiment span inference failed: {type(exc).__name__}: {exc}"
        ) from exc

    if len(predictions) != len(valid_indices):
        raise SentimentModelError(
            f"Prediction count mismatch: expected {len(valid_indices)}, "
            f"got {len(predictions)}."
        )

    classes = [str(label).strip().lower() for label in bundle.model.classes_]

    for pos, orig_idx in enumerate(valid_indices):
        label = _validate_label(predictions[pos])
        confidence = None
        if probabilities is not None:
            try:
                class_idx = classes.index(label)
                confidence = round(float(probabilities[pos][class_idx]), 4)
            except (ValueError, IndexError, TypeError):
                confidence = None

        output[orig_idx] = {
            "sentiment": label,
            "confidence": confidence,
            "cleaned_text": cleaned[orig_idx],
            "valid": True,
        }

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    logger.debug(
        "Predicted sentiment for %d/%d text spans in %.2f ms",
        len(valid_indices),
        len(texts),
        elapsed_ms,
    )
    return output


def predict_sentiments(
    reviews: Iterable[dict[str, Any]],
    model_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Batch-predict sentiments for a sequence of review dicts.

    Preserves input order and review IDs. Invalid, None, NaN, or empty review
    text is NOT classified as positive, negative, or neutral (`sentiment=None`).
    """
    review_list = list(reviews)
    if not review_list:
        return []

    preprocess_started = time.perf_counter()
    combined_texts = [combine_review_fields(review) for review in review_list]
    cleaned_texts = [clean_review_text(text) for text in combined_texts]
    preprocess_ms = round((time.perf_counter() - preprocess_started) * 1000.0, 2)

    valid_indices = [
        idx for idx, cleaned in enumerate(cleaned_texts) if cleaned
    ]

    results: list[dict[str, Any]] = [
        {
            "review_id": review.get("id") or review.get("review_id"),
            "source": review.get("source"),
            "sentiment": None,
            "confidence": None,
            "low_confidence": False,
            "status": "skipped_empty_text",
            "cleaned_text": cleaned_texts[idx],
        }
        for idx, review in enumerate(review_list)
    ]

    if not valid_indices:
        logger.info(
            "No valid review text found across %d reviews (preprocess=%.2f ms).",
            len(review_list),
            preprocess_ms,
        )
        return results

    bundle = load_sentiment_artifacts(model_dir=model_dir)
    valid_texts = [cleaned_texts[idx] for idx in valid_indices]

    infer_started = time.perf_counter()
    try:
        matrix = bundle.vectorizer.transform(valid_texts)
        predictions = bundle.model.predict(matrix)
        probabilities = (
            bundle.model.predict_proba(matrix)
            if hasattr(bundle.model, "predict_proba")
            else None
        )
    except Exception as exc:
        raise SentimentModelError(
            f"Sentiment inference failed: {type(exc).__name__}: {exc}"
        ) from exc

    if len(predictions) != len(valid_indices):
        raise SentimentModelError(
            f"Prediction count mismatch: expected {len(valid_indices)}, "
            f"got {len(predictions)}."
        )

    classes = [str(label).strip().lower() for label in bundle.model.classes_]
    for pos, orig_idx in enumerate(valid_indices):
        label = _validate_label(predictions[pos])
        confidence = None
        if probabilities is not None:
            try:
                class_idx = classes.index(label)
                confidence = round(float(probabilities[pos][class_idx]), 4)
            except (ValueError, IndexError, TypeError):
                confidence = None

        results[orig_idx]["sentiment"] = label
        results[orig_idx]["confidence"] = confidence
        results[orig_idx]["low_confidence"] = (
            confidence is not None and confidence < LOW_CONFIDENCE_THRESHOLD
        )
        results[orig_idx]["status"] = "predicted"

    infer_ms = round((time.perf_counter() - infer_started) * 1000.0, 2)
    logger.info(
        "Sentiment inference complete: %d/%d classified (preprocess=%.2f ms, infer=%.2f ms, version=%s)",
        len(valid_indices),
        len(review_list),
        preprocess_ms,
        infer_ms,
        bundle.model_version,
    )
    return results
