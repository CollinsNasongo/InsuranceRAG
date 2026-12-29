import unittest
from unittest.mock import patch
from typing import Any

from chromadb.api.types import Where

from rag.query_pipeline.product_resolver import product_where, resolve_products
from rag.query_pipeline.prompt import _format_chunk
from rag.query_pipeline.query import (
    ask,
    expand_table_context,
    filter_relevant,
    retrieve,
)
from rag.settings.rag_properties import TOP_K


class FakeVectorDB:
    def __init__(self, documents: list[dict[str, Any]]):
        self.documents = documents
        self.last_where = None
        self.last_top_k = None
        self.search_calls = 0
        self.page_chunks = []

    def search(
        self,
        embedding: list[float],
        top_k: int = TOP_K,
        where: Where | None = None,
    ) -> list[dict[str, Any]]:
        self.last_where = where
        self.last_top_k = top_k
        self.search_calls += 1
        candidates = self.documents
        if where:
            selected = where.get("document")
            if isinstance(selected, dict):
                selected = selected.get("$in", [])
            else:
                selected = [selected]
            candidates = [row for row in candidates if row["document"] in selected]
        return candidates[:top_k]

    def get_page_chunks(
        self, document: str, page: int, section: str | None
    ) -> list[dict[str, Any]]:
        return [
            chunk for chunk in self.page_chunks
            if chunk["document"] == document
            and chunk["page"] == page
            and chunk.get("section") == section
        ]


class ProductResolverTests(unittest.TestCase):
    def test_exact_product_name(self):
        result = resolve_products("What does J-Care Johari cover?")
        self.assertEqual(result.resolved_product, "J-Care Johari")
        self.assertEqual(result.documents, ("j_care_johari_brochure",))

    def test_case_spacing_and_hyphen_variations(self):
        for question in ("j-care johari", "J Care Johari", "JCareJohari"):
            with self.subTest(question=question):
                self.assertEqual(resolve_products(question).resolved_product, "J-Care Johari")

    def test_recognised_alias(self):
        self.assertEqual(resolve_products("What are Johari's limits?").resolved_product, "J-Care Johari")

    def test_no_product_is_general(self):
        result = resolve_products("What is a waiting period?")
        self.assertFalse(result.identified)
        self.assertFalse(result.ambiguous)
        self.assertEqual(result.status, "general")

        db = FakeVectorDB([{"document": "cover_bora_brochure"}])
        with patch("rag.query_pipeline.query.get_embedding", return_value=[0.0]):
            retrieve(db, "What is a waiting period?")
        self.assertIsNone(db.last_where)

    def test_generic_jcare_family_reference_is_ambiguous(self):
        result = resolve_products("What are the J-Care product options?")
        self.assertTrue(result.ambiguous)
        self.assertEqual(result.status, "ambiguous")

        db = FakeVectorDB([{"document": "j_care_brochure"}])
        with patch("rag.query_pipeline.query.get_embedding") as embed:
            response = ask(db, "What are the J-Care product options?")
        self.assertEqual(response["product_resolution_status"], "ambiguous")
        self.assertEqual(response["retrieval_status"], "not_run")
        self.assertEqual(db.search_calls, 0)
        embed.assert_not_called()

    def test_two_products_in_comparison(self):
        result = resolve_products("Compare J-Care Junior with J-Senior.")
        self.assertEqual(result.resolved_product, "J-Care Junior; J-Senior")
        self.assertEqual(
            product_where(result),
            {"document": {"$in": ["j_care_junior_brochure", "j_senior_brochure"]}},
        )

    def test_multi_product_retrieval_expands_candidate_count(self):
        db = FakeVectorDB([
            {"document": "j_care_junior_brochure"},
            {"document": "j_senior_brochure"},
        ])
        with patch("rag.query_pipeline.query.get_embedding", return_value=[0.0]):
            retrieve(db, "Compare J-Care Junior and J-Senior.", top_k=5)

        self.assertEqual(db.last_top_k, 20)

    def test_single_product_retrieval_expands_candidate_count(self):
        db = FakeVectorDB([{"document": "j_care_junior_brochure"}])
        with patch("rag.query_pipeline.query.get_embedding", return_value=[0.0]):
            retrieve(db, "What are J-Care Junior cancer limits?", top_k=5)
        self.assertEqual(db.last_top_k, 10)

    def test_distance_filter_allows_close_direct_topic_match_only(self):
        chunks = [
            {"distance": 0.507, "text": "| Hospice care | 100,000 |"},
            {"distance": 0.54, "text": "The cancer treatment limit is shown here."},
            {"distance": 0.54, "text": "Dental benefit options are listed here."},
        ]

        selected = filter_relevant(chunks, max_distance=0.5, question="What are hospice care limits?")

        self.assertEqual(selected, [chunks[0]])

    def test_distance_filter_allows_direct_inpatient_table_match(self):
        chunk = {"distance": 0.537, "text": "Overall inpatient limits per family per annum"}
        selected = filter_relevant(
            [chunk],
            max_distance=0.5,
            question="Compare the overall annual inpatient limits for J-Care Junior and J-Senior.",
        )
        self.assertEqual(selected, [chunk])

    def test_table_retrieval_adds_same_page_header_neighbor(self):
        seed = {
            "id": "row", "document": "j_senior_brochure", "page": 4,
            "section": "Value Additions", "chunk_type": "text",
            "text": "| Hospice care for terminally ill | 100,000 |", "distance": 0.507,
        }
        header = {
            "id": "header", "document": "j_senior_brochure", "page": 4,
            "section": "Value Additions", "chunk_type": "text",
            "text": "| Benefit | COPPER | BRONZE | SILVER | GOLD | DIAMOND |",
        }
        db = FakeVectorDB([seed])
        db.page_chunks = [seed, header]

        context = expand_table_context(db, [seed])

        self.assertEqual([chunk["id"] for chunk in context], ["row", "header"])
        self.assertTrue(context[1]["context_neighbor"])

    def test_prompt_labels_chunks_with_resolved_product_name(self):
        formatted = _format_chunk(1, {
            "provider": "jubilee", "policy_type": "health_insurance_plans",
            "document": "j_care_junior_brochure", "page": 6,
            "section": "Plan Summary", "chunk_type": "text", "text": "Plan limits",
        })

        self.assertIn("Product: J-Care Junior", formatted)

    def test_explicit_selection_overrides_question_detection(self):
        result = resolve_products(
            "Compare CoverBora with J-Senior.", explicit_selection="J-Care Junior"
        )
        self.assertEqual(result.resolved_product, "J-Care Junior")

    def test_retrieval_returns_only_selected_product(self):
        db = FakeVectorDB([
            {"document": "cover_bora_brochure"},
            {"document": "j_care_junior_brochure"},
        ])
        with patch("rag.query_pipeline.query.get_embedding", return_value=[0.0]):
            chunks = retrieve(db, "What does CoverBora cover?", product_selection="J-Care Junior")

        self.assertEqual([chunk["document"] for chunk in chunks], ["j_care_junior_brochure"])
        self.assertEqual(db.last_where, {"document": "j_care_junior_brochure"})

    def test_selected_product_with_no_chunks_returns_empty(self):
        db = FakeVectorDB([{"document": "cover_bora_brochure"}])
        with patch("rag.query_pipeline.query.get_embedding", return_value=[0.0]):
            chunks = retrieve(db, "Tell me about J-Senior.")

        self.assertEqual(chunks, [])
        self.assertEqual(db.last_where, {"document": "j_senior_brochure"})

    def test_unrecognised_explicit_selection_does_not_search_globally(self):
        db = FakeVectorDB([{"document": "cover_bora_brochure"}])
        with patch("rag.query_pipeline.query.get_embedding", return_value=[0.0]) as embed:
            chunks = retrieve(db, "What does CoverBora cover?", product_selection="Unknown Plan")

        self.assertEqual(chunks, [])
        self.assertIsNone(db.last_where)
        embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
