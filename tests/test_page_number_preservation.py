import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.ingestion_pipeline import vectordb as vectordb_module
from rag.ingestion_pipeline.chunker import chunk_document
from rag.ingestion_pipeline.vectordb import VectorDB


def _write_page_handoff(tmp_path, pages, total_pages=None):
    source_dir = tmp_path / "raw_extracts" / "category" / "provider" / "policy" / "plan"
    source_dir.mkdir(parents=True)
    markdown_path = source_dir / "brochure_paddleocr_vl_docling.md"
    markdown_path.write_text("Inspection copy", encoding="utf-8")
    page_path = source_dir / "brochure_pages.json"
    page_path.write_text(
        json.dumps({"document": "brochure", "total_pages": total_pages or len(pages), "pages": pages}),
        encoding="utf-8",
    )
    return markdown_path


class PageNumberPreservationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_multi_page_handoff_preserves_original_pages_and_total(self):
        pages = [
            {"page": 1, "text": "# Coverage\nPage one details."},
            {"page": 2, "text": "Page two details continue."},
            {"page": 3, "text": "Page three details."},
            {"page": 4, "text": "Page four details."},
            {"page": 5, "text": "Page five details."},
        ]
        path = _write_page_handoff(self.tmp_path, pages, total_pages=5)

        chunks = chunk_document(path, method="recursive", chunk_size=100, chunk_overlap=0)

        self.assertEqual({chunk["page"] for chunk in chunks}, {1, 2, 3, 4, 5})
        self.assertTrue(all(chunk["total_pages"] == 5 for chunk in chunks))
        self.assertEqual(len({chunk["document_hash"] for chunk in chunks}), 1)
        self.assertTrue(all(chunk["section"] == "Coverage" for chunk in chunks))

    def test_table_chunks_keep_their_source_page(self):
        pages = [
            {"page": 1, "text": "Intro"},
            {
                "page": 2, "content_type": "table", "table_title": "Limits on page two",
                "headers": ["Benefit", "Limit"], "rows": [["Hospital", "100"]],
            },
            {"page": 3, "text": "More details"},
            {
                "page": 4, "content_type": "table", "table_title": "Limits on page four",
                "headers": ["Benefit", "Limit"], "rows": [["Dental", "25"]],
            },
            {"page": 5, "text": "Closing details"},
        ]

        chunks = chunk_document(pages, method="recursive", chunk_size=100, chunk_overlap=0)
        table_chunks = [chunk for chunk in chunks if chunk["chunk_type"] == "table"]

        self.assertEqual({chunk["page"] for chunk in table_chunks}, {2, 4})
        self.assertTrue(all(chunk["total_pages"] == 5 for chunk in table_chunks))

    def test_section_carries_across_page_boundary(self):
        pages = [
            {"page": 1, "text": "# Exclusions\nNot covered: item A."},
            {"page": 2, "text": "Not covered: item B."},
        ]

        chunks = chunk_document(pages, method="recursive", chunk_size=100, chunk_overlap=0)

        self.assertEqual({chunk["section"] for chunk in chunks}, {"Exclusions"})
        self.assertEqual({chunk["page"] for chunk in chunks}, {1, 2})

    def test_chroma_round_trip_preserves_page_metadata(self):
        pages = [{"page": 1, "text": "Page one."}, {"page": 2, "text": "Page two."}]
        chunks = chunk_document(pages, method="recursive", chunk_size=100, chunk_overlap=0)

        with (
            patch.object(vectordb_module, "CHROMA_DIR", str(self.tmp_path / "chroma")),
            patch.object(
                vectordb_module.chromadb,
                "PersistentClient",
                side_effect=lambda **kwargs: vectordb_module.chromadb.EphemeralClient(
                    settings=kwargs.get("settings")
                ),
            ),
        ):
            db = VectorDB()
            db.add_chunks(chunks, [[0.1, 0.2] for _ in chunks])
            retrieved = db.search_by_document(chunks[0]["document"], limit=10)
            filtered = db.search(
                embedding=[0.1, 0.2],
                top_k=10,
                where={"document": {"$in": [chunks[0]["document"]]}},
            )
            page_chunks = db.get_page_chunks(
                document=chunks[0]["document"],
                page=chunks[0]["page"],
                section=chunks[0]["section"],
            )
            db.client.clear_system_cache()

        self.assertEqual({item["page"] for item in retrieved}, {1, 2})
        self.assertEqual({item["page"] for item in filtered}, {1, 2})
        self.assertTrue(all(item["total_pages"] == 2 for item in retrieved))
        self.assertEqual({item["page"] for item in page_chunks}, {1, 2})

    def test_markdown_without_page_handoff_fails_clearly(self):
        markdown_path = self.tmp_path / "brochure_paddleocr_vl_docling.md"
        markdown_path.write_text("# This heading is not a page boundary", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Cannot recover original PDF page numbers"):
            chunk_document(markdown_path, method="recursive", chunk_size=100, chunk_overlap=0)


if __name__ == "__main__":
    unittest.main()
