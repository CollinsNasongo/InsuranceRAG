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
from rag.query_pipeline.retrieval_metrics import calculate_retrieval_metrics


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
        if "test_id" not in (expected_reader.fieldnames or []):
            raise ValueError(f"Ground-truth CSV must contain a test_id column: {expected_path}")
        expected_by_id = {
            row.get("test_id", "").strip().casefold(): row
            for row in expected_reader
            if row.get("test_id", "").strip()
        }
else:
    print(
        "EVALUATION INCOMPLETE: expected-answer ground truth is missing at "
        f"{expected_path}. Retrieval metrics will be blank; add the CSV and rerun."
    )

extra_columns = [
    "resolved_product",
    "product_resolution_status",
    "retrieval_status",
    "query_status",
    "ground_truth_status",
    "evaluation_status",
    "answer_review_status",
    "response",
    "retrieved_documents",
    "retrieved_pages",
    "retrieved_chunk_ids",
    "retrieved_distances",
    "retrieval_count",
    "context_documents",
    "context_pages",
    "context_chunk_ids",
    "context_count",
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

try:
    destination_file = output_path.open("w", encoding="utf-8", newline="")
except PermissionError:
    output_path = output_path.with_name(f"{output_path.stem}_latest{output_path.suffix}")
    destination_file = output_path.open("w", encoding="utf-8", newline="")
    print(f"Primary output is locked; saving to {output_path}")

with destination_file as destination:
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
        row["ground_truth_status"] = calculate_retrieval_metrics(
            [],
            expected_by_id.get(row["test_id"].strip().casefold()),
            ground_truth_file_available=expected_path.is_file(),
        )["ground_truth_status"]
        row["evaluation_status"] = (
            "complete"
            if row["ground_truth_status"] in {"page_level", "document_level"}
            else f"incomplete_{row['ground_truth_status']}"
        )
        try:
            result = query_pipeline.ask(
                db,
                row["question"],
                product_selection=product_selection,
            )
            chunks = result["chunks"]
            relevant_chunks = result["relevant_chunks"]
            context_chunks = result.get("context_chunks", relevant_chunks)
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
            row["context_documents"] = json.dumps([chunk.get("document") for chunk in context_chunks], ensure_ascii=False)
            row["context_pages"] = json.dumps([chunk.get("page") for chunk in context_chunks], ensure_ascii=False)
            row["context_chunk_ids"] = json.dumps([chunk.get("id") for chunk in context_chunks], ensure_ascii=False)
            row["context_count"] = len(context_chunks)
            row["relevant_documents"] = json.dumps([chunk.get("document") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_pages"] = json.dumps([chunk.get("page") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_chunk_ids"] = json.dumps([chunk.get("id") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_distances"] = json.dumps([chunk.get("distance") for chunk in relevant_chunks], ensure_ascii=False)
            row["relevant_count"] = len(relevant_chunks)
            row["retrieval_latency_ms"] = result["retrieval_latency_ms"]
            row["generation_latency_ms"] = result["generation_latency_ms"]
            row["total_latency_ms"] = result["total_latency_ms"]

            row.update(calculate_retrieval_metrics(
                chunks,
                expected_by_id.get(row["test_id"].strip().casefold()),
                ground_truth_file_available=expected_path.is_file(),
            ))
        except Exception as exc:
            row["response"] = f"ERROR: {exc}"
            row["retrieval_status"] = "error"
            row["query_status"] = "query_error"
            for column in extra_columns[1:]:
                if column in {
                    "resolved_product", "product_resolution_status", "retrieval_status",
                    "query_status", "ground_truth_status",
                }:
                    continue
                row[column] = ""

        writer.writerow(row)
        destination.flush()

print(f"Saved {len(rows)} responses to {output_path}")
