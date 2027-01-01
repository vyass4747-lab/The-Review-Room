"""Deterministic, evidence-based local verdict engine.

Works completely offline with zero LLM calls. Produces conservative, grounded
assessments based solely on actual observed sentiment counts, ratings, aspect
pros/cons, recurring complaints, and sample-size limitations.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _format_pct(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round((count / total) * 100.0, 1)


def generate_local_verdict(
    *,
    total_reviews: int,
    written_reviews: int,
    sentiment_counts: Mapping[str, int],
    average_rating: float | None,
    rated_reviews: int,
    top_pros: Sequence[dict[str, Any]],
    top_cons: Sequence[dict[str, Any]],
    common_complaints: Sequence[dict[str, Any]],
    isolated_concerns: Sequence[dict[str, Any]],
    sentiment_engine: str = "logistic_regression_tfidf",
) -> dict[str, Any]:
    """Generate a conservative deterministic product assessment from local evidence."""
    positive = int(sentiment_counts.get("positive", 0))
    negative = int(sentiment_counts.get("negative", 0))
    neutral = int(sentiment_counts.get("neutral", 0))
    mixed = int(sentiment_counts.get("mixed", 0))

    analyzed = positive + negative + neutral + mixed
    rating_only = max(0, total_reviews - written_reviews)

    if analyzed == 0:
        return {
            "executive_summary": (
                f"No classifiable written reviews were available across "
                f"{total_reviews} stored review record(s)."
            ),
            "verdict": "Insufficient written review data",
            "recommendation": (
                "Collect more written customer reviews before drawing a conclusion."
            ),
            "buying_considerations": [
                (
                    f"Star rating average: {average_rating:.2f}/5 across {rated_reviews} rated review(s)."
                    if average_rating is not None and rated_reviews > 0
                    else "No numerical star ratings are available."
                ),
                "Sentiment classification requires valid written review text; rating-only reviews are not classified.",
            ],
        }

    pos_pct = _format_pct(positive, analyzed)
    neg_pct = _format_pct(negative, analyzed)
    neu_pct = _format_pct(neutral, analyzed)

    has_recurring_complaints = len(common_complaints) > 0
    top_complaint_themes = [c["theme"] for c in common_complaints[:3]]
    top_pro_names = [
        str(p.get("display_label") or p["name"]).lower()
        for p in top_pros[:3]
    ]

    # Sample-size caveat
    if analyzed < 5:
        sample_note = (
            f"Sample size is very small ({analyzed} written review(s)), "
            f"so these observations are preliminary and inconclusive."
        )
    elif analyzed < 15:
        sample_note = (
            f"Sample size is modest ({analyzed} written reviews); "
            f"individual reviews strongly influence the percentages."
        )
    else:
        sample_note = (
            f"Based on {analyzed} classified written reviews "
            f"({total_reviews} total database records"
            + (f", including {rating_only} rating-only" if rating_only else "")
            + ")."
        )

    # Conservative verdict selection
    if analyzed < 3:
        verdict = "Insufficient written review data"
        recommendation = (
            "Treat this result as directional only and review the individual "
            "comments below before deciding."
        )
    elif pos_pct >= 65.0 and neg_pct <= 20.0 and not has_recurring_complaints:
        verdict = "Predominantly positive feedback"
        recommendation = (
            "Observed written feedback leans positive in this sample. Check "
            "individual reviews for suitability to your specific needs."
        )
    elif pos_pct >= 55.0 and pos_pct > neg_pct:
        if has_recurring_complaints:
            verdict = "Generally positive with recurring concerns"
            recommendation = (
                "Most classified reviews are positive, but weigh the recurring "
                f"concerns ({', '.join(top_complaint_themes)}) before purchasing."
            )
        else:
            verdict = "Predominantly positive feedback"
            recommendation = (
                "Observed written feedback is mostly positive. Review minor "
                "concerns and product details to confirm fit."
            )
    elif neg_pct >= 60.0 and neg_pct > pos_pct:
        verdict = "Predominantly negative feedback"
        recommendation = (
            "Exercise caution: negative reviews outnumber positive reviews in "
            "this sample. Inspect recurring complaints closely before buying."
        )
    elif neg_pct > pos_pct and (neg_pct - pos_pct) >= 15.0:
        verdict = "Predominantly negative feedback"
        recommendation = (
            "Negative sentiment outweighs positive sentiment in this sample. "
            "Review the reported issues before considering a purchase."
        )
    else:
        verdict = "Mixed customer feedback"
        recommendation = (
            "Customer opinions are divided or largely neutral in this sample. "
            "Read both positive and negative reviews carefully before deciding."
        )

    # Build grounded executive summary
    sentiment_line = (
        f"Across {analyzed} classified written review(s), "
        f"{positive} ({pos_pct}%) are positive, "
        f"{negative} ({neg_pct}%) are negative, and "
        f"{neutral} ({neu_pct}%) are neutral"
        + (f", with {mixed} mixed" if mixed else "")
        + "."
    )

    if average_rating is not None and rated_reviews > 0:
        rating_line = (
            f" Reported star ratings average {average_rating:.2f}/5 across "
            f"{rated_reviews} rated review(s) (tracked separately from text sentiment)."
        )
    else:
        rating_line = " Numerical star ratings are not available for this sample."

    if top_pro_names:
        pros_line = (
            " Positive feedback most frequently covered: "
            + ", ".join(top_pro_names)
            + "."
        )
    else:
        pros_line = " No recurring positive aspect pattern was identified."

    if top_complaint_themes:
        cons_line = (
            " Recurring complaint themes (2+ unique reviews): "
            + ", ".join(top_complaint_themes)
            + "."
        )
    elif isolated_concerns:
        cons_line = (
            " No recurring complaint theme (2+ unique reviews) was found, "
            f"though {len(isolated_concerns)} isolated concern(s) appeared in single reviews."
        )
    else:
        cons_line = " No recurring complaint theme was identified in this sample."

    executive_summary = f"{sentiment_line}{rating_line}{pros_line}{cons_line}"

    considerations: list[str] = [sample_note]

    if average_rating is not None and rated_reviews > 0:
        considerations.append(
            f"Star rating context: {average_rating:.2f}/5 across {rated_reviews} rated review(s)."
        )

    for pro in top_pros[:3]:
        summary_text = pro.get("summary") or (
            f"Positive {pro['name']} feedback was reported in {pro['positive']} review(s)."
        )
        considerations.append(summary_text)

    for complaint in common_complaints[:3]:
        considerations.append(
            f"Recurring concern: {complaint['theme']} "
            f"({complaint['mentions']} unique reviews, {complaint['percentage']}% of classified reviews)."
        )

    if not common_complaints and isolated_concerns:
        considerations.append(
            f"Isolated concern noted in 1 review: {isolated_concerns[0]['theme']} (not yet a recurring pattern)."
        )

    considerations.append(
        f"Overall review sentiment was produced by local classifier ({sentiment_engine}); "
        "model predictions are automated estimates, not human-verified labels."
    )

    return {
        "executive_summary": executive_summary,
        "verdict": verdict,
        "recommendation": recommendation,
        "buying_considerations": considerations,
    }
