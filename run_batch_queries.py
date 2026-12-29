"""Run Jubilee retrieval questions and record answers, retrievals, and metrics.

Document/page matching is an approximation of chunk-level relevance because
the expected-answer file labels source pages, not individual relevant chunks.
"""

import csv
import json
from pathlib import Path

import rag.query_pipeline.query as query_pipeline
from rag.ingestion_pipeline.vectordb import VectorDB
from rag.query_pipeline.product_resolver import resolve_products


project_root = Path(__file__).resolve().parent
questions_path = project_root / "docs" / "questions" / "jubilee_retrieval_test_questions.csv"
expected_path = project_root / "docs" / "questions" / "jubilee_retrieval_expected_answers.csv"
output_path = project_root / "docs" / "questions" / "jubilee_retrieval_test_questions_with_responses.csv"
query_pipeline.DEBUG_LLM_CONTEXT = False

with questions_path.open("r", encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source)
    fieldnames = list(reader.fieldnames or [])
    if not {"test_id", "product", "question", "test_category"}.issubset(fieldnames):
        raise ValueError("Input CSV must contain test_id, product, question, and test_category columns.")
    rows = list(reader)

expected_by_id = {}
if expected_path.exists():
    with expected_path.open("r", encoding="utf-8-sig", newline="") as source:
        expected_reader = csv.DictReader(source)
        expected_by_id = {row.get("test_id", "").strip(): row for row in expected_reader}
else:
    print(f"Expected-answer file not found: {expected_path}. Relevance metrics will be blank.")

extra_columns = [
    "resolved_product",
    "product_resolution_status",
    "retrieval_status",
    "query_status",
    "response",
    "retrieved_documents",
    "retrieved_pages",
    "retrieved_chunk_ids",
    "retrieved_distances",
    "retrieval_count",
    "relevant_documents",
    "relevant_pages",
    "relevant_chunk_ids",
    "relevant_distances",
    "relevant_count",
    "retrieval_latency_ms",
    "generation_latency_ms",
    "total_latency_ms",
    "hit_at_5",
    "precision_at_5",
    "recall_at_5",
    "mrr",
]
for column in extra_columns:
    if column not in fieldnames:
        fieldnames.append(column)

db = VectorDB()
if db.count() == 0:
    raise RuntimeError("The vector database is empty. Run run_ingestion.py before batch queries.")

with output_path.open("w", encoding="utf-8", newline="") as destination:
    writer = csv.DictWriter(destination, fieldnames=fieldnames)
    writer.writeheader()
    for index, row in enumerate(rows, start=1):
        print(f"Query {index}/{len(rows)}: {row['test_id']} - {row['product']}", flush=True)
        product_selection = row["product"].strip()
        if product_selection.casefold() == "cross-document":
            product_selection = None
        resolution = resolve_products(row["question"], explicit_selection=product_selection)
        row["resolved_product"] = resolution.resolved_product
        row["product_resolution_status"] = resolution.status
        try:
            result = query_pipeline.ask(
                db,
                row["question"],
                product_selection=product_selection,
            )
            chunks = result["chunks"]
            relevant_chunks = result["relevant_chunks"]
            row["response"] = result["answer"] or "No relevant information found."
            row["resolved_product"] = result["resolved_product"]
            row["product_resolution_status"] = result["product_resolution_status"]
            row["retrieval_status"] = result["retrieval_status"]
            if result["product_resolution_status"] in {"ambiguous", "unresolved"}:
                row["query_status"] = "product_resolution_failed"
            elif result["retrieval_status"] == "no_chunks":
                row["query_status"] = "retrieval_no_matches"
            elif result["retrieval_status"] == "no_relevant_chunks":
                row["query_status"] = "retrieval_no_relevant_chunks"
            elif result["generation_status"] == "completed":
                row["query_status"] = "answered"
            else:
                row["query_status"] = result["retrieval_status"]
            row["retrieved_documents"] = json.dumps([chunk.get("document") for chunk in chunks], ensure_ascii=False)
            row["retrieved_pages"] = json.dumps([chunk.get("page") for chunk in chunks], ensure_ascii=False)
            row["retrieved_chunk_ids"] = json.dumps([chunk.get("id") for chunk in chunks], ensure_ascii=False)
            row["retrieved_distances"] = json.dumps([chunk.get("distance") for chunk in chunks], ensure_ascii=False)
            row["retrieval_count"] = len(chunks)
            row["relevant_documents"] = json.dumps([chunk.get("document") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_pages"] = json.dumps([chunk.get("page") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_chunk_ids"] = json.dumps([chunk.get("id") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_distances"] = json.dumps([chunk.get("distance") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_count"] = len(relevant_chunks)
            row["retrieval_latency_ms"] = result["retrieval_latency_ms"]
            row["generation_latency_ms"] = result["generation_latency_ms"]
            row["total_latency_ms"] = result["total_latency_ms"]

            expected = expected_by_id.get(row["test_id"], {})
            document_column = next((name for name in ("expected_document", "expected_source_document", "source_document") if expected.get(name)), None)
            page_column = next((name for name in ("expected_page", "expected_source_page", "source_page") if expected.get(name)), None)
            raw_documents = expected.get(document_column, "") if document_column else ""
            raw_pages = expected.get(page_column, "") if page_column else ""

            expected_documents = []
            expected_pages = []
            for raw_value, destination_values in ((raw_documents, expected_documents), (raw_pages, expected_pages)):
                value = (raw_value or "").strip()
                if not value:
                    continue
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        destination_values.extend(parsed)
                        continue
                except json.JSONDecodeError:
                    pass
                destination_values.extend(part.strip() for part in value.replace("|", ";").split(";") if part.strip())
            expected_pairs = set()
            if expected_documents and expected_pages:
                if len(expected_documents) == len(expected_pages):
                    expected_pairs = {(doc, page) for doc, page in zip(expected_documents, expected_pages)}
                elif len(expected_documents) == 1:
                    expected_pairs = {(expected_documents[0], page) for page in expected_pages}
                elif len(expected_pages) == 1:
                    expected_pairs = {(doc, expected_pages[0]) for doc in expected_documents}

            if expected_pairs:
                expected_normalized = {
                    (
                        Path(str(document).replace("\\", "/")).stem.casefold(),
                        str(page).strip().casefold().removeprefix("page ").strip(),
                    )
                    for document, page in expected_pairs
                }
                top_five = chunks[:5]
                matching_ranks = [
                    rank for rank, chunk in enumerate(top_five, start=1)
                    if (
                        Path(str(chunk.get("document", "")).replace("\\", "/")).stem.casefold(),
                        str(chunk.get("page", "")).strip().casefold().removeprefix("page ").strip(),
                    )
                    in expected_normalized
                ]
                matched_references = {
                    (
                        Path(str(chunk.get("document", "")).replace("\\", "/")).stem.casefold(),
                        str(chunk.get("page", "")).strip().casefold().removeprefix("page ").strip(),
                    )
                    for chunk in top_five
                    if (
                        Path(str(chunk.get("document", "")).replace("\\", "/")).stem.casefold(),
                        str(chunk.get("page", "")).strip().casefold().removeprefix("page ").strip(),
                    )
                    in expected_normalized
                }
                row["hit_at_5"] = int(bool(matching_ranks))
                row["precision_at_5"] = len(matching_ranks) / 5
                row["recall_at_5"] = len(matched_references) / len(expected_normalized)
                row["mrr"] = 1 / matching_ranks[0] if matching_ranks else 0
            else:
                for metric in ("hit_at_5", "precision_at_5", "recall_at_5", "mrr"):
                    row[metric] = ""
        except Exception as exc:
            row["response"] = f"ERROR: {exc}"
            row["retrieval_status"] = "error"
            row["query_status"] = "query_error"
            for column in extra_columns[1:]:
                if column in {"resolved_product", "product_resolution_status", "retrieval_status", "query_status"}:
                    continue
                row[column] = ""

        writer.writerow(row)
        destination.flush()

print(f"Saved {len(rows)} responses to {output_path}")
