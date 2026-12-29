import unittest

from rag.query_pipeline.retrieval_metrics import calculate_retrieval_metrics


class RetrievalMetricsTests(unittest.TestCase):
    def test_page_level_metrics_use_expected_document_and_page(self):
        chunks = [
            {"document": "other.pdf", "page": 2},
            {"document": "brochure.pdf", "page": 1},
            {"document": "brochure.pdf", "page": 2},
            {"document": "brochure.pdf", "page": 3},
            {"document": "brochure.pdf", "page": 3},
        ]
        expected = {
            "expected_source_document": "brochure.pdf",
            "expected_source_page": '["2", "3"]',
        }

        result = calculate_retrieval_metrics(chunks, expected)

        self.assertEqual(result["ground_truth_status"], "page_level")
        self.assertEqual(result["hit_at_5"], 1)
        self.assertEqual(result["precision_at_5"], 0.6)
        self.assertEqual(result["recall_at_5"], 1.0)
        self.assertAlmostEqual(result["mrr"], 1 / 3)

    def test_document_level_reference_matches_any_page(self):
        chunks = [
            {"document": "other.pdf", "page": 1},
            {"document": "brochure.pdf", "page": 8},
        ]

        result = calculate_retrieval_metrics(chunks, {"expected_document": "brochure.pdf"})

        self.assertEqual(result["ground_truth_status"], "document_level")
        self.assertEqual(result["hit_at_5"], 1)
        self.assertEqual(result["precision_at_5"], 0.2)
        self.assertEqual(result["recall_at_5"], 1.0)
        self.assertEqual(result["mrr"], 0.5)

    def test_missing_ground_truth_is_explicit_and_metrics_are_blank(self):
        result = calculate_retrieval_metrics(
            [{"document": "brochure.pdf", "page": 1}],
            None,
            ground_truth_file_available=False,
        )

        self.assertEqual(result["ground_truth_status"], "missing_ground_truth_file")
        self.assertEqual(result["hit_at_5"], "")
        self.assertEqual(result["precision_at_5"], "")
        self.assertEqual(result["recall_at_5"], "")
        self.assertEqual(result["mrr"], "")

    def test_page_only_ground_truth_is_marked_incomplete(self):
        result = calculate_retrieval_metrics(
            [{"document": "brochure.pdf", "page": 2}],
            {"expected_page": "2"},
        )
        self.assertEqual(result["ground_truth_status"], "incomplete_source_references")
        self.assertEqual(result["hit_at_5"], "")


if __name__ == "__main__":
    unittest.main()
