"""Comprehensive tests for the local-first review intelligence pipeline.

Uses Python stdlib `unittest` so it runs cleanly without extra test dependencies.
Run from repo root:
    python -m unittest backend/tests/test_intelligence_pipeline.py -v
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services import review_intelligence
from app.services.aspect_service import analyze_aspects
from app.services.complaint_service import extract_complaints
from app.services.keyword_service import extract_keywords
from app.services.sentiment_service import (
    SentimentModelError,
    clean_review_text,
    combine_review_fields,
    load_sentiment_artifacts,
    predict_sentiments,
)
from app.services.verdict_service import generate_local_verdict
from app import review_dashboard


class TestSentimentModelAndPreprocessing(unittest.TestCase):
    """Tests 1, 2, 3, and 4."""

    def test_01_artifact_loading_and_caching(self):
        bundle1 = load_sentiment_artifacts()
        bundle2 = load_sentiment_artifacts()

        self.assertIs(bundle1, bundle2, "Artifacts should be cached and reused.")
        self.assertTrue(hasattr(bundle1.model, "predict"))
        self.assertTrue(hasattr(bundle1.vectorizer, "transform"))

        vec_dim = bundle1.vectorizer.transform(["test review"]).shape[1]
        self.assertEqual(int(bundle1.model.n_features_in_), int(vec_dim))
        self.assertTrue(
            set(bundle1.model.classes_).issubset({"positive", "negative", "neutral"})
        )

    def test_01b_missing_artifact_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SentimentModelError) as ctx:
                load_sentiment_artifacts(model_dir=Path(tmp))
            self.assertIn("not found", str(ctx.exception).lower())

    def test_02_preprocessing_matches_notebook(self):
        # Exact notebook logic: lowercase, remove URLs, remove HTML tags, normalize whitespace, strip.
        raw = "  <b>Great</b> Serum!! Check https://example.com/item   www.test.in\n\tWorked well.  "
        self.assertEqual(clean_review_text(raw), "great serum!! check worked well.")

        # None / NaN / empty
        self.assertEqual(clean_review_text(None), "")
        self.assertEqual(clean_review_text(float("nan")), "")
        self.assertEqual(clean_review_text("   \n  "), "")

        # Title + body without duplicating title when `text` already combines them
        serialized = {
            "id": "R1",
            "title": "Amazing glow",
            "body": "Works well on my skin.",
            "text": "Amazing glow\nWorks well on my skin.",
        }
        self.assertEqual(
            combine_review_fields(serialized),
            "Amazing glow Works well on my skin.",
        )

        identical_title_body = {
            "id": "R2",
            "title": "Nice",
            "body": "Nice",
            "text": "Nice",
        }
        self.assertEqual(combine_review_fields(identical_title_body), "Nice")

        only_text = {"id": "R3", "text": "Fallback body text."}
        self.assertEqual(combine_review_fields(only_text), "Fallback body text.")

        nan_fields = {"id": "R4", "title": float("nan"), "body": float("nan"), "text": ""}
        self.assertEqual(combine_review_fields(nan_fields), "")

    def test_03_sentiment_inference_batch(self):
        reviews = [
            {"id": "R1", "source": "amazon", "title": "Great", "body": "This product is amazing and works really well"},
            {"id": "R2", "source": "flipkart", "title": "Terrible", "body": "Worst product, completely waste of money"},
            {"id": "R3", "source": "nykaa", "title": "Average", "body": "It is an average product, nothing special"},
            {"id": "R4", "source": "amazon", "title": "", "body": ""},
            {"id": "R5", "source": "amazon", "title": "Nice", "body": None},
            {"id": "R6", "source": "amazon", "title": float("nan"), "body": float("nan")},
        ]
        preds = predict_sentiments(reviews)
        self.assertEqual(len(preds), len(reviews))
        self.assertEqual([p["review_id"] for p in preds], [r["id"] for r in reviews])

        # Clear cases
        self.assertEqual(preds[0]["sentiment"], "positive")
        self.assertEqual(preds[1]["sentiment"], "negative")
        self.assertEqual(preds[2]["sentiment"], "neutral")
        # Empty / NaN must NOT be classified
        self.assertIsNone(preds[3]["sentiment"])
        self.assertEqual(preds[3]["status"], "skipped_empty_text")
        self.assertIsNone(preds[5]["sentiment"])
        self.assertEqual(preds[5]["status"], "skipped_empty_text")
        # Title-only valid text IS classified
        self.assertIn(preds[4]["sentiment"], {"positive", "negative", "neutral"})
        # Never invents mixed
        for p in preds:
            if p["sentiment"] is not None:
                self.assertNotEqual(p["sentiment"], "mixed")

        # Repeated calls deterministic
        preds2 = predict_sentiments(reviews)
        self.assertEqual(
            [p["sentiment"] for p in preds],
            [p["sentiment"] for p in preds2],
        )

    def test_04_negation_and_contrast_model_behavior(self):
        # Documents actual model outputs without fabricating expectations.
        cases = [
            {"id": "N1", "source": "test", "body": "This product is not good."},
            {"id": "N2", "source": "test", "body": "The serum works well but packaging is terrible."},
            {"id": "N3", "source": "test", "body": "I liked the texture but experienced irritation."},
        ]
        preds = predict_sentiments(cases)
        for p in preds:
            self.assertIn(p["sentiment"], {"positive", "negative", "neutral"})
            self.assertIsNotNone(p["confidence"])
        # Confirm exact output labels are valid 3-class labels (not 'mixed').
        self.assertTrue(all(p["sentiment"] != "mixed" for p in preds))

    def test_04b_ten_negation_and_mixed_examples_clause_level(self):
        from app.services.aspect_service import evaluate_clause_polarity

        cases = [
            ("This product is not good.", {}, "negative"),
            ("This product is not bad.", {}, "positive"),
            ("The packaging is not good.", {"packaging": "negative"}, "negative"),
            ("No irritation at all.", {"irritation": "positive"}, "positive"),
            ("The serum did not cause irritation.", {"irritation": "positive"}, "positive"),
            (
                "The serum works well but the packaging is terrible.",
                {"effectiveness": "positive", "packaging": "negative"},
                None,
            ),
            (
                "I liked the texture but experienced irritation.",
                {"texture": "positive", "irritation": "negative"},
                None,
            ),
            (
                "The bottle leaks but the product itself is excellent.",
                {"packaging": "negative"},
                None,
            ),
            ("It does not reduce hair fall.", {"hair fall": "negative"}, "negative"),
            ("It is not worth the money.", {"price/value": "negative"}, "negative"),
        ]

        for idx, (text, expected_aspects, expected_single_polarity) in enumerate(cases, 1):
            review = {"id": f"EX{idx}", "source": "test", "text": text}
            ml_pred = predict_sentiments([review])[0]
            self.assertIn(ml_pred["sentiment"], {"positive", "negative", "neutral"})
            self.assertIn("low_confidence", ml_pred)
            self.assertIsInstance(ml_pred["low_confidence"], bool)

            asp = analyze_aspects([review], use_ml_spans=False)
            got_aspects = {
                f["name"]: f["sentiment"]
                for f in asp["per_review_features"].get(("test", f"EX{idx}"), [])
            }
            for aspect_name, expected_sent in expected_aspects.items():
                self.assertEqual(
                    got_aspects.get(aspect_name),
                    expected_sent,
                    f"Mismatch on example {idx}: {text!r} -> {got_aspects}",
                )

            if expected_single_polarity is not None:
                got_pol, _ = evaluate_clause_polarity(text)
                self.assertEqual(
                    got_pol,
                    expected_single_polarity,
                    f"Clause polarity mismatch on example {idx}: {text!r}",
                )

    def test_04c_false_complaint_prevented_and_conflict_flagged(self):
        # Exact review that previously generated "Concerns about affordable / good"
        reviews = [
            {
                "id": "FC1",
                "source": "nykaa",
                "rating": 5.0,
                "title": "Good value",
                "body": "Affordable price and good value for money. No irritation at all.",
                "text": "Affordable price and good value for money. No irritation at all.",
            },
            {
                "id": "FC2",
                "source": "amazon",
                "rating": 5.0,
                "title": "Gentle",
                "body": "Did not experience irritation and doesn't cause itching.",
                "text": "Did not experience irritation and doesn't cause itching.",
            },
        ]
        out = review_intelligence.analyze_reviews(reviews, mode="local")

        # Overall ML prediction is preserved (never silently overridden!)
        self.assertEqual(out["results"][0]["sentiment"], "negative")
        self.assertTrue(out["results"][0]["sentiment_evidence_conflict"])
        self.assertIn("low_confidence", out["results"][0])
        self.assertEqual(out["analysis_metadata"]["sample_counts"]["sentiment_evidence_conflicts"], 2)

        # Positive / negated-problem clauses MUST NOT enter complaints or isolated concerns
        self.assertEqual(out["common_complaints"], [])
        self.assertEqual(out["isolated_concerns"], [])

        # Natural wording: never "Positive irritation feedback"
        pro_summaries = {p["name"]: p["summary"] for p in out["top_pros"]}
        self.assertEqual(pro_summaries["irritation"], "2 reviewers reported no irritation.")
        self.assertNotIn("Positive irritation", " ".join(pro_summaries.values()))
        self.assertIn("no irritation", out["summary"]["executive_summary"].lower())
        self.assertNotIn("positive aspects: irritation", out["summary"]["executive_summary"].lower())

    def test_04d_positive_and_neutral_clauses_never_become_complaints(self):
        reviews = [
            {"id": "PN1", "source": "test", "text": "Great smooth finish and lovely feel."},
            {"id": "PN2", "source": "test", "text": "It is an average product, nothing special."},
            {"id": "PN3", "source": "test", "text": "Did not experience irritation. Completely gentle."},
        ]
        overall_results = [
            {"review_id": "PN1", "source": "test", "sentiment": "negative"},
            {"review_id": "PN2", "source": "test", "sentiment": "negative"},
            {"review_id": "PN3", "source": "test", "sentiment": "negative"},
        ]
        clustered = extract_complaints(
            reviews=reviews,
            overall_results=overall_results,
            negative_evidence=[],
        )
        self.assertEqual(clustered["complaints"], [])
        self.assertEqual(clustered["isolated_concerns"], [])

    def test_04e_natural_wording_distinguishes_absence_vs_report(self):
        features = [
            {
                "name": "irritation",
                "mentions": 3,
                "positive": 2,
                "negative": 1,
                "neutral": 0,
                "mixed": 0,
                "unknown": 0,
                "evidence": ["No irritation at all.", "Experienced irritation."],
            },
            {
                "name": "packaging",
                "mentions": 4,
                "positive": 2,
                "negative": 2,
                "neutral": 0,
                "mixed": 0,
                "unknown": 0,
                "evidence": ["Sturdy box.", "Bottle leaked in transit."],
            },
        ]
        pros, cons = review_intelligence._build_pros_and_cons(features)
        pro_map = {p["name"]: p["summary"] for p in pros}
        con_map = {c["name"]: c["summary"] for c in cons}

        self.assertEqual(pro_map["irritation"], "2 reviewers reported no irritation.")
        self.assertEqual(con_map["irritation"], "1 reviewer reported irritation.")
        self.assertEqual(
            pro_map["packaging"],
            "Positive feedback about packaging was reported in 2 reviews.",
        )
        self.assertEqual(
            con_map["packaging"],
            "2 reviewers reported packaging leakage.",
        )


class TestKeywordAspectComplaintVerdict(unittest.TestCase):
    """Tests 5, 6, 7, and 8."""

    def test_05_keyword_extraction(self):
        # Empty & single-review safety
        self.assertEqual(extract_keywords([])["keywords"], [])
        self.assertEqual(extract_keywords([{"id": "R1", "text": "... !!! 123"}])["keywords"], [])

        single = extract_keywords([{"id": "R1", "text": "Great lightweight texture and no skin irritation."}])
        self.assertTrue(len(single["keywords"]) > 0)

        # Multi-review corpus with arbitrary product terms (e.g., hair oil / electronics)
        corpus = [
            {"id": "R1", "text": "Reduced hair fall within weeks. Good value for money."},
            {"id": "R2", "text": "Hair fall stopped quickly and lightweight texture feels clean."},
            {"id": "R3", "text": "Product leakage during delayed delivery. Not good packaging."},
            {"id": "R4", "text": "Lightweight texture and good value for money."},
        ]
        res1 = extract_keywords(corpus, top_n=15)
        res2 = extract_keywords(corpus, top_n=15)
        self.assertEqual(res1, res2, "Keyword ranking must be deterministic.")
        kw_names = [item["keyword"] for item in res1["keywords"]]
        self.assertTrue(any(" " in k for k in kw_names), f"Expected bigrams in {kw_names}")
        for item in res1["keywords"]:
            self.assertIn("keyword", item)
            self.assertIn("score", item)
            self.assertIn("mentions", item)
            self.assertGreaterEqual(item["mentions"], 1)

    def test_06_aspect_intelligence_and_consistency(self):
        reviews = [
            {
                "id": "A1",
                "source": "amazon",
                "text": "The serum works wonderfully but the bottle leaks.",
            },
            {
                "id": "A2",
                "source": "nykaa",
                "text": "I liked the texture but experienced irritation. The smell is pleasant and scent lasts long.",
            },
            {
                "id": "A3",
                "source": "flipkart",
                "text": "Good affordable price and fast shipping.",
            },
            {
                "id": "A4",
                "source": "amazon",
                "text": "Packaging was great at first, packaging started leaking later.",
            },
            {
                "id": "A5",
                "source": "amazon",
                "text": "Completely fine overall.",
            },
        ]
        output = analyze_aspects(reviews, use_ml_spans=False)
        by_review = output["per_review_features"]

        a1 = {f["name"]: f["sentiment"] for f in by_review[("amazon", "A1")]}
        self.assertEqual(a1.get("effectiveness"), "positive")
        self.assertEqual(a1.get("packaging"), "negative")

        a2 = {f["name"]: f["sentiment"] for f in by_review[("nykaa", "A2")]}
        self.assertEqual(a2.get("texture"), "positive")
        self.assertEqual(a2.get("irritation"), "negative")
        # Alias normalization: smell / scent -> fragrance, counted ONCE per review
        self.assertIn("fragrance", a2)

        a3 = {f["name"]: f["sentiment"] for f in by_review[("flipkart", "A3")]}
        self.assertEqual(a3.get("price/value"), "positive")
        self.assertEqual(a3.get("delivery"), "positive")

        # Repeated opposing mentions of same aspect within one review -> mixed, mentions counted once
        a4 = {f["name"]: f["sentiment"] for f in by_review[("amazon", "A4")]}
        self.assertEqual(a4.get("packaging"), "mixed")

        # Internal count consistency across every aspect
        for feat in output["features"]:
            total = (
                feat["positive"]
                + feat["negative"]
                + feat["neutral"]
                + feat["mixed"]
                + feat["unknown"]
            )
            self.assertEqual(total, feat["mentions"], f"Inconsistent counts for {feat}")

        # Missing aspect data returns empty list for A5
        self.assertEqual(by_review.get(("amazon", "A5"), []), [])

    def test_07_complaint_clustering_recurring_vs_isolated(self):
        reviews = [
            {"id": "C1", "source": "amazon", "text": "The bottle leaked all over the box."},
            {"id": "C2", "source": "flipkart", "text": "Damaged bottle and leakage during transit."},
            {"id": "C3", "source": "nykaa", "text": "Caused severe itching on my face."},
            {"id": "C4", "source": "amazon", "text": "Works wonderfully and very gentle."},
        ]
        aspects = analyze_aspects(reviews, use_ml_spans=False)
        overall_results = [
            {"review_id": "C1", "source": "amazon", "sentiment": "negative"},
            {"review_id": "C2", "source": "flipkart", "sentiment": "negative"},
            {"review_id": "C3", "source": "nykaa", "sentiment": "negative"},
            {"review_id": "C4", "source": "amazon", "sentiment": "positive"},
        ]
        clustered = extract_complaints(
            reviews=reviews,
            overall_results=overall_results,
            negative_evidence=aspects["negative_evidence"],
        )

        # Packaging leakage has 2 unique reviews -> recurring complaint
        self.assertEqual(len(clustered["complaints"]), 1)
        self.assertEqual(clustered["complaints"][0]["theme"], "Packaging leakage")
        self.assertEqual(clustered["complaints"][0]["mentions"], 2)
        self.assertEqual(clustered["complaints"][0]["review_ids"], ["C1", "C2"])

        # Irritation (C3) has only 1 review -> isolated concern, NOT recurring
        # (C2 also mentions "transit" alongside "damaged", so delivery may appear as isolated too)
        isolated_by_aspect = {
            item["aspect"]: item for item in clustered["isolated_concerns"]
        }
        self.assertIn("irritation", isolated_by_aspect)
        self.assertEqual(isolated_by_aspect["irritation"]["mentions"], 1)
        self.assertEqual(isolated_by_aspect["irritation"]["review_ids"], ["C3"])
        self.assertTrue(
            all(item["mentions"] == 1 for item in clustered["isolated_concerns"])
        )

    def test_08_local_verdict_scenarios(self):
        # Empty written reviews
        v_empty = generate_local_verdict(
            total_reviews=3,
            written_reviews=0,
            sentiment_counts={"positive": 0, "negative": 0, "neutral": 0, "mixed": 0},
            average_rating=4.0,
            rated_reviews=3,
            top_pros=[],
            top_cons=[],
            common_complaints=[],
            isolated_concerns=[],
        )
        self.assertEqual(v_empty["verdict"], "Insufficient written review data")

        # Tiny sample (< 3)
        v_tiny = generate_local_verdict(
            total_reviews=2,
            written_reviews=2,
            sentiment_counts={"positive": 2, "negative": 0, "neutral": 0, "mixed": 0},
            average_rating=5.0,
            rated_reviews=2,
            top_pros=[],
            top_cons=[],
            common_complaints=[],
            isolated_concerns=[],
        )
        self.assertEqual(v_tiny["verdict"], "Insufficient written review data")

        # Predominantly positive without recurring complaints
        v_pos = generate_local_verdict(
            total_reviews=20,
            written_reviews=20,
            sentiment_counts={"positive": 16, "negative": 2, "neutral": 2, "mixed": 0},
            average_rating=4.4,
            rated_reviews=20,
            top_pros=[{"name": "effectiveness", "positive": 10, "summary": "Positive effectiveness feedback was reported in 10 reviews."}],
            top_cons=[],
            common_complaints=[],
            isolated_concerns=[],
        )
        self.assertEqual(v_pos["verdict"], "Predominantly positive feedback")

        # Generally positive WITH recurring concerns
        v_pos_warn = generate_local_verdict(
            total_reviews=20,
            written_reviews=20,
            sentiment_counts={"positive": 12, "negative": 5, "neutral": 3, "mixed": 0},
            average_rating=4.0,
            rated_reviews=20,
            top_pros=[{"name": "effectiveness", "positive": 9}],
            top_cons=[{"name": "packaging", "negative": 4}],
            common_complaints=[{"theme": "Packaging leakage", "mentions": 4, "percentage": 20.0}],
            isolated_concerns=[],
        )
        self.assertEqual(v_pos_warn["verdict"], "Generally positive with recurring concerns")

        # Predominantly negative
        v_neg = generate_local_verdict(
            total_reviews=15,
            written_reviews=15,
            sentiment_counts={"positive": 2, "negative": 11, "neutral": 2, "mixed": 0},
            average_rating=2.1,
            rated_reviews=15,
            top_pros=[],
            top_cons=[{"name": "irritation", "negative": 6}],
            common_complaints=[{"theme": "Itching or irritation", "mentions": 6, "percentage": 40.0}],
            isolated_concerns=[],
        )
        self.assertEqual(v_neg["verdict"], "Predominantly negative feedback")

        # Balanced / mixed
        v_mix = generate_local_verdict(
            total_reviews=20,
            written_reviews=20,
            sentiment_counts={"positive": 8, "negative": 7, "neutral": 5, "mixed": 0},
            average_rating=3.2,
            rated_reviews=20,
            top_pros=[],
            top_cons=[],
            common_complaints=[],
            isolated_concerns=[],
        )
        self.assertEqual(v_mix["verdict"], "Mixed customer feedback")

        # Neutral
        v_neu = generate_local_verdict(
            total_reviews=10,
            written_reviews=10,
            sentiment_counts={"positive": 1, "negative": 1, "neutral": 8, "mixed": 0},
            average_rating=3.0,
            rated_reviews=10,
            top_pros=[],
            top_cons=[],
            common_complaints=[],
            isolated_concerns=[],
        )
        self.assertEqual(v_neu["verdict"], "Mixed customer feedback")


class TestIntegrationAndLLMUsage(unittest.TestCase):
    """Tests 9 and 10 (plus cache versioning)."""

    def _sample_reviews(self):
        return [
            {
                "id": "R101",
                "database_id": 101,
                "source": "amazon",
                "rating": 5.0,
                "title": "Amazing product",
                "body": "Works wonderfully and gives great results. Lightweight texture.",
                "text": "Amazing product\nWorks wonderfully and gives great results. Lightweight texture.",
                "verified_purchase": True,
                "source_url": "https://example.com/1",
            },
            {
                "id": "R102",
                "database_id": 102,
                "source": "flipkart",
                "rating": None,
                "title": "Bottle leaked",
                "body": "Worst experience, the bottle leaked and packaging was damaged.",
                "text": "Bottle leaked\nWorst experience, the bottle leaked and packaging was damaged.",
                "verified_purchase": False,
                "source_url": None,
            },
            {
                "id": "R103",
                "database_id": 103,
                "source": "nykaa",
                "rating": 2.0,
                "title": "Packaging issue",
                "body": "The serum bottle leaks badly and feels sticky.",
                "text": "Packaging issue\nThe serum bottle leaks badly and feels sticky.",
                "verified_purchase": True,
                "source_url": None,
            },
            {
                "id": "R104",
                "database_id": 104,
                "source": "amazon",
                "rating": 3.0,
                "title": "Average",
                "body": "It is an average product, nothing special.",
                "text": "Average\nIt is an average product, nothing special.",
                "verified_purchase": None,
                "source_url": None,
            },
            {
                # Rating-only review (must count in total_reviews & rated_reviews, NOT classified)
                "id": "R105",
                "database_id": 105,
                "source": "flipkart",
                "rating": 4.0,
                "title": "",
                "body": "",
                "text": "",
                "verified_purchase": True,
                "source_url": None,
            },
        ]

    def test_09_dashboard_response_compatibility_and_counts(self):
        reviews = self._sample_reviews()
        mock_resolution = {
            "canonical_name": "Sample Serum",
            "matched_product_ids": [1],
            "matched_products": [{"id": 1, "name": "Sample Serum"}],
            "reason": "Unit test match",
        }
        req = review_dashboard.DashboardRequest(
            brand="TestBrand",
            product_name="Sample Serum",
            force_refresh=True,
        )

        with tempfile.TemporaryDirectory() as tmp_cache:
            with (
                patch.object(review_dashboard, "CACHE_DIR", Path(tmp_cache)),
                patch.object(
                    review_dashboard,
                    "resolve_and_fetch",
                    return_value=(mock_resolution, reviews),
                ),
                patch.object(
                    review_intelligence,
                    "ask_groq_json",
                    side_effect=AssertionError("Groq must NOT be called in local mode"),
                ),
                patch.dict(os.environ, {"REVIEW_INTELLIGENCE_MODE": "local"}),
            ):
                resp = asyncio.run(review_dashboard.analyze_product_dashboard(req))

                # Second request hits cache
                req_cached = review_dashboard.DashboardRequest(
                    brand="TestBrand",
                    product_name="Sample Serum",
                    force_refresh=False,
                )
                resp_cached = asyncio.run(
                    review_dashboard.analyze_product_dashboard(req_cached)
                )

        # Preserve existing fields + new fields
        expected_keys = {
            "status",
            "product",
            "collection_attempted",
            "overview",
            "platforms",
            "features",
            "top_pros",
            "top_cons",
            "customer_voice",
            "summary",
            "analysis_method",
            "review_insights",
            "keywords",
            "common_complaints",
            "isolated_concerns",
            "analysis_metadata",
        }
        self.assertTrue(expected_keys.issubset(resp.keys()))
        self.assertEqual(resp["status"], "success")
        self.assertFalse(resp["cache_hit"])
        self.assertTrue(resp_cached["cache_hit"])

        # Overview counts: 5 total, 4 written/classified, 4 rated (R102 has None rating)
        ov = resp["overview"]
        self.assertEqual(ov["total_reviews"], 5)
        self.assertEqual(ov["written_reviews"], 4)
        self.assertEqual(ov["analyzed_reviews"], 4)
        self.assertEqual(ov["rated_reviews"], 4)
        self.assertEqual(ov["sentiments"]["mixed"], 0)
        self.assertEqual(sum(ov["sentiments"].values()), 4)

        # Platform sentiment totals match overview totals
        self.assertEqual(
            sum(p["analyzed_reviews"] for p in resp["platforms"]),
            ov["analyzed_reviews"],
        )
        self.assertEqual(
            sum(p["total_reviews"] for p in resp["platforms"]),
            ov["total_reviews"],
        )

        # Review IDs match classified written reviews only
        self.assertEqual(
            [r["review_id"] for r in resp["review_insights"]],
            ["R101", "R102", "R103", "R104"],
        )

        # Metadata guarantees
        meta = resp["analysis_metadata"]
        self.assertEqual(meta["intelligence_mode"], "local")
        self.assertEqual(meta["summary_source"], "deterministic")
        self.assertEqual(meta["llm_calls_used"], 0)
        self.assertEqual(meta["sentiment_engine"], "logistic_regression_tfidf")

        # Recurring complaint detected for packaging leakage (R102 + R103)
        self.assertTrue(
            any(c["theme"] == "Packaging leakage" and c["mentions"] == 2 for c in resp["common_complaints"])
        )

    def test_10_llm_usage_local_vs_hybrid_and_fallback(self):
        reviews = self._sample_reviews()

        # LOCAL mode: zero Groq calls
        with patch.object(
            review_intelligence,
            "ask_groq_json",
            side_effect=AssertionError("Groq should not be called in LOCAL mode"),
        ):
            local_out = review_intelligence.analyze_reviews(reviews, mode="local")
        self.assertEqual(local_out["analysis_metadata"]["llm_calls_used"], 0)
        self.assertEqual(local_out["analysis_metadata"]["summary_source"], "deterministic")

        # HYBRID mode success: exactly 1 Groq call, sentiments unchanged
        fake_summary = {
            "executive_summary": "Polished hybrid summary grounded in local metrics.",
            "verdict": "Mixed customer feedback",
            "recommendation": "Check packaging complaints before purchasing.",
            "buying_considerations": ["Sample size is small (4 reviews)."],
        }
        with patch.object(
            review_intelligence,
            "ask_groq_json",
            return_value=fake_summary,
        ) as mock_groq:
            hybrid_out = review_intelligence.analyze_reviews(reviews, mode="hybrid")

        self.assertEqual(mock_groq.call_count, 1)
        self.assertEqual(hybrid_out["analysis_metadata"]["llm_calls_used"], 1)
        self.assertEqual(hybrid_out["analysis_metadata"]["summary_source"], "groq_hybrid")
        self.assertEqual(hybrid_out["summary"]["executive_summary"], fake_summary["executive_summary"])
        # ML sentiments MUST be identical to local mode
        self.assertEqual(
            [r["sentiment"] for r in local_out["results"]],
            [r["sentiment"] for r in hybrid_out["results"]],
        )

        # HYBRID mode failure: max 1 call, preserves deterministic local summary
        with patch.object(
            review_intelligence,
            "ask_groq_json",
            side_effect=RuntimeError("Groq rate limit"),
        ) as mock_groq_fail:
            fallback_out = review_intelligence.analyze_reviews(reviews, mode="hybrid")

        self.assertEqual(mock_groq_fail.call_count, 1)
        self.assertEqual(fallback_out["analysis_metadata"]["llm_calls_used"], 1)
        self.assertEqual(fallback_out["analysis_metadata"]["summary_source"], "deterministic_fallback")
        self.assertEqual(
            fallback_out["summary"]["verdict"],
            local_out["summary"]["verdict"],
        )

    def test_10b_cache_version_and_mode_separation(self):
        self.assertGreaterEqual(review_dashboard.CACHE_VERSION, 5)
        p_local = review_dashboard.cache_path("Minimalist", "10% Vitamin C Serum", intelligence_mode="local")
        p_hybrid = review_dashboard.cache_path("Minimalist", "10% Vitamin C Serum", intelligence_mode="hybrid")
        self.assertNotEqual(p_local, p_hybrid)
        self.assertTrue(p_local.name.startswith(f"v{review_dashboard.CACHE_VERSION}_local_"))
        self.assertTrue(p_hybrid.name.startswith(f"v{review_dashboard.CACHE_VERSION}_hybrid_"))


class TestDiscoveryImagesAndCollectionQuality(unittest.TestCase):
    """Tests for Tasks 1–6 & 9."""

    def test_11_official_domain_matching_and_blog_filtering(self):
        from app.agents.discovery_agent import (
            _is_blog_or_info_url,
            _official_url_priority,
            deterministic_official_domains,
            is_non_official_domain,
        )

        candidates = [
            {"url": "https://beminimalist.co/products/vitamin-c-10"},
            {"url": "https://getwishcare.com/products/tinted-ceramide-lip-balm-spf-50"},
            {"url": "https://www.reddit.com/r/IndianSkincareAddicts/comments/abc"},
            {"url": "https://incidecoder.com/products/minimalist-vitamin-c"},
        ]
        self.assertIn("beminimalist.co", deterministic_official_domains("Minimalist", candidates))
        self.assertIn("getwishcare.com", deterministic_official_domains("WishCare", candidates))
        self.assertTrue(is_non_official_domain("reddit.com"))
        self.assertTrue(is_non_official_domain("incidecoder.com"))
        self.assertTrue(_is_blog_or_info_url("https://beminimalist.co/blogs/skin-care/vitamin-c-guide"))
        self.assertFalse(_is_blog_or_info_url("https://beminimalist.co/products/vitamin-c-10"))

        ordered = sorted(
            [
                {"url": "https://brand.com/"},
                {"url": "https://brand.com/collections/serums"},
                {"url": "https://brand.com/products/vitamin-c"},
            ],
            key=_official_url_priority,
        )
        self.assertEqual(ordered[0]["url"], "https://brand.com/products/vitamin-c")

    def test_12_product_image_validation_and_ranking(self):
        from app.services.product_image_service import (
            select_best_product_image,
            validate_image_url,
        )

        self.assertIsNone(validate_image_url("https://example.com/site-logo.png"))
        self.assertIsNone(validate_image_url("https://example.com/banner-promo.jpg"))
        self.assertIsNone(validate_image_url("https://example.com/icon_32x32.png"))
        self.assertIsNone(validate_image_url("data:image/png;base64,abc"))
        self.assertEqual(
            validate_image_url("/media/serum.jpg", base_url="https://beminimalist.co/products/vit-c"),
            "https://beminimalist.co/media/serum.jpg",
        )
        self.assertEqual(
            validate_image_url("//cdn.shopify.com/serum.jpg"),
            "https://cdn.shopify.com/serum.jpg",
        )

        # Prefers official JSON-LD over marketplace image
        selected = select_best_product_image(
            [
                {
                    "url": "https://m.media-amazon.com/images/I/abc123.jpg",
                    "source": "amazon.in",
                    "source_type": "marketplace",
                    "origin": "marketplace",
                },
                {
                    "url": "https://beminimalist.co/cdn/shop/files/vitamin-c-10.jpg",
                    "source": "beminimalist.co",
                    "source_type": "official",
                    "origin": "json_ld",
                },
            ],
            product_name="10% Vitamin C Serum",
        )
        self.assertEqual(selected["image_status"], "available")
        self.assertEqual(selected["image_source"], "beminimalist.co")

        # Empty valid candidates -> unavailable
        none_res = select_best_product_image([{"url": "https://x.com/placeholder.png"}])
        self.assertEqual(none_res["image_status"], "unavailable")
        self.assertIsNone(none_res["image_url"])

    def test_13_review_text_quality_and_multilingual_preservation(self):
        from app.agents.collections.common import (
            clean_html,
            clean_text,
            extract_product_attributes,
            is_corrupted_review_text,
            make_review,
        )

        # HTML stripping & mojibake repair
        self.assertEqual(clean_html("<p>Great&nbsp;<b>serum</b>!</p><script>x()</script>"), "Great serum!")
        self.assertEqual(clean_text("Itâ€™s amazing"), "It’s amazing")

        # Preserve genuine Hinglish and Hindi reviews
        self.assertFalse(is_corrupted_review_text("Bahut accha product hai, skin glow karta hai"))
        self.assertFalse(is_corrupted_review_text("बहुत अच्छा सीरम है, हल्का और असरदार"))
        # Reject genuinely corrupted/empty strings
        self.assertTrue(is_corrupted_review_text("  "))
        self.assertTrue(is_corrupted_review_text("12345 !!!"))

        # Variant/attribute extraction (SPF + flavor/shade + quantity)
        attrs = extract_product_attributes("WishCare Tinted Ceramide SPF 50 Lip Balm (Watermelon) 5g")
        self.assertEqual(attrs["spf"], "spf50")
        self.assertEqual(attrs["shade_or_flavor"], "watermelon")
        self.assertEqual(attrs["quantity"], "5 g")

        # Customer review photos preserved & deduplicated in make_review
        rev = make_review(
            source="Amazon",
            source_url="https://www.amazon.in/dp/B000000001",
            brand="Test",
            product_name="Serum",
            text="Actual photo attached, great texture.",
            rating=5,
            review_images=[
                "https://m.media-amazon.com/images/I/photo1.jpg",
                "https://m.media-amazon.com/images/I/photo1.jpg",
                "https://m.media-amazon.com/images/I/logo.png",
                "/images/photo2.jpg",
            ],
        )
        self.assertEqual(
            rev["review_images"],
            [
                "https://m.media-amazon.com/images/I/photo1.jpg",
                "https://www.amazon.in/images/photo2.jpg",
            ],
        )

    def test_14_flipkart_nykaa_review_images_and_dedup(self):
        from app.agents.collections.flipkart import extract_flipkart_review_images
        from app.agents.collections.nykaa import extract_nykaa_review_images
        from app.agents.collection_agent import remove_duplicates

        fk_imgs = extract_flipkart_review_images(
            {
                "images": [
                    {"imageURL": "https://rukminim1.flixcart.com/blobio/{@width}/{@height}/rev1.jpg?q={@quality}"},
                ]
            },
            "https://www.flipkart.com/x/p/y",
        )
        self.assertEqual(fk_imgs, ["https://rukminim1.flixcart.com/blobio/600/600/rev1.jpg?q=70"])

        ny_imgs = extract_nykaa_review_images(
            {"images": [{"url": "https://images-static.nykaa.com/review/photoA.jpg"}]},
            "https://www.nykaa.com/x/p/123",
        )
        self.assertEqual(ny_imgs, ["https://images-static.nykaa.com/review/photoA.jpg"])

        # Deduplicates both by ID and normalized text content
        deduped = remove_duplicates(
            [
                {"source": "Amazon", "review_id": "1", "review_title": "Good", "review_text": "Nice product"},
                {"source": "Amazon", "review_id": "1", "review_title": "Good", "review_text": "Nice product"},
                {"source": "Amazon", "review_id": "2", "review_title": "good", "review_text": "nice   product"},
                {"source": "Nykaa", "review_id": "2", "review_title": "good", "review_text": "nice product"},
            ]
        )
        self.assertEqual(len(deduped), 2)

    def test_15_concise_pros_cons_and_customer_voice_photos(self):
        reviews = [
            {
                "id": "V1",
                "source": "amazon",
                "rating": 5.0,
                "title": "Lightweight",
                "body": "Lightweight texture and good value for money. No irritation at all.",
                "text": "Lightweight texture and good value for money. No irritation at all.",
                "review_images": ["https://m.media-amazon.com/images/I/cust1.jpg"],
            },
            {
                "id": "V2",
                "source": "flipkart",
                "rating": 2.0,
                "title": "Leaky",
                "body": "The bottle leaks during delivery and feels sticky.",
                "text": "The bottle leaks during delivery and feels sticky.",
                "review_images": [],
            },
        ]
        out = review_intelligence.analyze_reviews(reviews, mode="local")
        self.assertTrue(all("bullet" in item and len(item["bullet"]) <= 45 for item in out["top_pros"]))
        self.assertTrue(all("bullet" in item and len(item["bullet"]) <= 45 for item in out["top_cons"]))
        # Customer voice preserves customer-uploaded photos
        voice_by_id = {v["review_id"]: v for v in out["customer_voice"]}
        self.assertEqual(
            voice_by_id["V1"]["review_images"],
            ["https://m.media-amazon.com/images/I/cust1.jpg"],
        )
        self.assertEqual(voice_by_id["V2"]["review_images"], [])

    def test_16_minimalist_typo_alias_regression_restored(self):
        from app.services import product_resolver

        fake_candidates = [
            {"id": 88, "brand": "minimalist", "name": "10% vitamin c serum", "key": "10% vitamin c serum"},
            {"id": 1, "brand": "minimalist", "name": "vitamic C serum 10%", "key": "vitamic c serum 10%"},
            {"id": 99, "brand": "minimalist", "name": "16% vitamin c serum", "key": "16% vitamin c serum"},
            {"id": 100, "brand": "minimalist", "name": "2% salicylic acid serum", "key": "2% salicylic acid serum"},
        ]
        with (
            patch.object(product_resolver, "get_brand_candidates", return_value=fake_candidates),
            patch.object(
                product_resolver,
                "ask_groq_json",
                side_effect=AssertionError("Should resolve deterministically without losing alias 1"),
            ),
        ):
            res = product_resolver.resolve_product("minimalist", "10% vitamin c serum")

        self.assertEqual(sorted(res["matched_product_ids"]), [1, 88])
        self.assertNotIn(99, res["matched_product_ids"])
        self.assertNotIn(100, res["matched_product_ids"])

    def test_17_user_url_never_dropped_and_no_description_false_reject(self):
        from app.agents.collection_agent import deterministic_candidate_identity

        # Exact user-provided official URL (non-Shopify path)
        ok, score, _ = deterministic_candidate_identity(
            "SomeBrand",
            "Some Product",
            {
                "url": "https://somebrand.in/shop/custom-item-xyz",
                "title": "Buy Online",
                "description": "",
                "source_type": "official",
                "user_provided": True,
            },
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

        # ID-only Amazon URL (`/dp/B09V5M832Q`) must NOT fail url_overlap
        ok_amz, _, reason_amz = deterministic_candidate_identity(
            "Minimalist",
            "10% Vitamin C Serum",
            {
                "url": "https://www.amazon.in/dp/B09V5M832Q",
                "title": "Minimalist 10% Vitamin C Face Serum",
                "description": "",
                "source_type": "marketplace",
            },
        )
        self.assertTrue(ok_amz, f"Unexpectedly rejected ID-only Amazon URL: {reason_amz}")

        # Noisy description mentioning another SPF must NOT reject the real SPF 50 product
        ok_spf, _, reason_spf = deterministic_candidate_identity(
            "WishCare",
            "SPF 50 Niacinamide Sunscreen",
            {
                "url": "https://www.nykaa.com/wishcare-spf-50-niacinamide-sunscreen/p/12345",
                "title": "WishCare Niacinamide Fluid Sunscreen SPF 50",
                "description": "Customers also viewed our SPF 30 lotion and tinted lip balm.",
                "source_type": "marketplace",
            },
        )
        self.assertTrue(ok_spf, f"Unexpectedly rejected SPF 50 product: {reason_spf}")

    def test_18_resolve_url_from_database_uses_baseline_columns(self):
        from app.services import product_resolver
        import ast
        import inspect as py_inspect

        src = py_inspect.getsource(product_resolver.resolve_url_from_database)
        tree = ast.parse(src)
        # Ensure no ORM `db.query(Product)` call exists in executable code
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotEqual(node.func.attr, "query", "Must not use db.query(Product) on unmigrated DBs")
        self.assertIn("Product.id", src)
        self.assertIn("Product.brand", src)
        self.assertIn("Product.product_name", src)

    def test_19_image_resolution_error_never_breaks_dashboard(self):
        mock_resolution = {
            "canonical_name": "Sample Serum",
            "matched_product_ids": [1],
            "matched_products": [{"id": 1, "name": "Sample Serum"}],
            "reason": "Unit test match",
        }
        reviews = [
            {
                "id": "R201",
                "database_id": 201,
                "source": "amazon",
                "rating": 5.0,
                "title": "Nice",
                "body": "Lightweight texture and good value for money.",
                "text": "Lightweight texture and good value for money.",
                "verified_purchase": True,
                "source_url": "https://www.amazon.in/dp/B000000001",
                "review_images": ["https://m.media-amazon.com/images/I/photo.jpg"],
            }
        ]
        req = review_dashboard.DashboardRequest(
            brand="TestBrand",
            product_name="Sample Serum",
            force_refresh=True,
        )
        with tempfile.TemporaryDirectory() as tmp_cache:
            with (
                patch.object(review_dashboard, "CACHE_DIR", Path(tmp_cache)),
                patch.object(review_dashboard, "resolve_and_fetch", return_value=(mock_resolution, reviews)),
                patch.object(review_dashboard, "get_cached_product_image", return_value=None),
                patch.object(review_dashboard, "resolve_product_image_from_urls", side_effect=RuntimeError("boom")),
                patch.dict(os.environ, {"REVIEW_INTELLIGENCE_MODE": "local"}),
            ):
                resp = asyncio.run(review_dashboard.analyze_product_dashboard(req))

        self.assertEqual(resp["status"], "success")
        self.assertEqual(resp["product"]["image_status"], "error")
        self.assertIsNone(resp["product"]["image_url"])
        self.assertEqual(resp["overview"]["total_reviews"], 1)
        self.assertEqual(
            resp["customer_voice"][0]["review_images"],
            ["https://m.media-amazon.com/images/I/photo.jpg"],
        )

    def test_20_english_hinglish_only_filter(self):
        from app.preprocessing.language import is_english_or_hinglish

        # Allowed: English & Hinglish (including emojis & smart punctuation)
        self.assertTrue(is_english_or_hinglish("Amazing product, works really well!"))
        self.assertTrue(is_english_or_hinglish("I recently ordered it! 💯 Sabse pehle to iska fragrance kaafi mild hai"))
        self.assertTrue(is_english_or_hinglish("Bahut accha shampoo hai, paisa vasool ❤️"))
        self.assertTrue(is_english_or_hinglish("good product ❤️❤️❤️"))

        # Rejected: Arabic (actual Mamaearth R412 case), Hindi Devanagari, Tamil, Telugu, Spanish, Chinese
        self.assertFalse(
            is_english_or_hinglish("جودته ورائحته وقوته في علاج فروة الراس الحساسه شامبورائع يعطي الشعر نعومه")
        )
        self.assertFalse(is_english_or_hinglish("बहुत अच्छा सीरम है, हल्का और असरदार"))
        self.assertFalse(is_english_or_hinglish("மிகவும் நல்ல தயாரிப்பு"))
        self.assertFalse(is_english_or_hinglish("చాలా మంచి ప్రొడక్ట్"))
        self.assertFalse(is_english_or_hinglish("很好用的产品"))
        self.assertFalse(is_english_or_hinglish("Muy bueno este producto pero el olor no me gusta para nada"))

        # Pipeline filters out Arabic R412 even if already stored in DB
        mixed_db_reviews = [
            {"id": "R1", "source": "amazon", "rating": 5.0, "text": "Great shampoo, reduces hair fall."},
            {"id": "R2", "source": "myntra", "rating": 5.0, "text": "Bahut accha hai, kaafi mild fragrance."},
            {"id": "R412", "source": "amazon", "rating": 5.0, "text": "جودته ورائحته وقوته في علاج فروة الراس الحساسه"},
            {"id": "R413", "source": "flipkart", "rating": 4.0, "text": "बहुत अच्छा शैंपू है"},
        ]
        out = review_intelligence.analyze_reviews(mixed_db_reviews, mode="local")
        kept_ids = [r["review_id"] for r in out["results"]]
        self.assertEqual(kept_ids, ["R1", "R2"])
        self.assertEqual(out["analysis_metadata"]["sample_counts"]["filtered_non_english_hinglish"], 2)

    def test_21_url_slug_identity_and_non_blocking_url_flow(self):
        from app.services.product_url import (
            extract_identity_from_url,
            extract_platform_product_id,
        )

        # Marketplace URL slug pulls real brand & product name (NOT brand="Flipkart")
        fk_id = extract_identity_from_url(
            "https://www.flipkart.com/minimalist-10-vitamin-c-serum/p/itm1234567890abc?pid=ABC1234567890123"
        )
        self.assertEqual(fk_id["brand"], "Minimalist")
        self.assertIn("vitamin c serum", fk_id["product_name"].lower())

        # Amazon /product-reviews/ URL also extracts ASIN
        platform, asin = extract_platform_product_id(
            "https://www.amazon.in/product-reviews/B09V5M832Q/ref=cm_cr_arp_d_paging_btm_next_2"
        )
        self.assertEqual((platform, asin), ("amazon", "B09V5M832Q"))

        # URL-only dashboard request succeeds even when external requests.get fails (falls back to slug + Playwright)
        req = review_dashboard.DashboardRequest(
            product_url="https://www.flipkart.com/minimalist-10-vitamin-c-serum/p/itm1234567890abc?pid=ABC1234567890123",
            force_refresh=True,
        )
        mock_res = {
            "canonical_name": "10 vitamin c serum",
            "matched_product_ids": [1, 88],
            "matched_products": [{"id": 1, "name": "vitamic C serum 10%"}, {"id": 88, "name": "10% vitamin c serum"}],
            "reason": "Matched",
        }
        mock_reviews = [
            {
                "id": "R10",
                "database_id": 10,
                "source": "flipkart",
                "rating": 5.0,
                "title": "Good",
                "body": "Good serum, works well on skin.",
                "text": "Good\nGood serum, works well on skin.",
                "verified_purchase": True,
                "source_url": "https://www.flipkart.com/minimalist-10-vitamin-c-serum/p/itm1234567890abc?pid=ABC1234567890123",
                "review_images": [],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_cache:
            with (
                patch.object(review_dashboard, "CACHE_DIR", Path(tmp_cache)),
                patch.object(review_dashboard, "expand_product_url", side_effect=lambda u: u),
                patch.object(review_dashboard, "validate_product_url", side_effect=lambda u: u),
                patch.object(review_dashboard, "resolve_url_from_database", return_value=None),
                patch.object(review_dashboard, "resolve_product_from_url", side_effect=RuntimeError("403 blocked")),
                patch.object(review_dashboard, "resolve_and_fetch", return_value=(mock_res, mock_reviews)),
                patch.object(review_dashboard, "get_cached_product_image", return_value=None),
                patch.object(review_dashboard, "resolve_product_image_from_urls", return_value={"image_url": None, "image_source": None, "image_status": "unavailable"}),
            ):
                resp = asyncio.run(review_dashboard.analyze_product_dashboard(req))
        self.assertEqual(resp["status"], "success")
        self.assertEqual(resp["product"]["brand"], "Minimalist")
        self.assertEqual(resp["overview"]["analyzed_reviews"], 1)


if __name__ == "__main__":
    unittest.main()
