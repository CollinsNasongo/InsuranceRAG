"""Run every question in the Jubilee retrieval CSV and save its response."""

import csv
from pathlib import Path

import rag.query_pipeline.query as query_pipeline
from rag.ingestion_pipeline.vectordb import VectorDB


project_root = Path(__file__).resolve().parent
input_path = project_root / "docs" / "questions" / "jubilee_retrieval_test_questions.csv"
output_path = input_path.with_name("jubilee_retrieval_test_questions_with_responses.csv")
query_pipeline.DEBUG_LLM_CONTEXT = False

with input_path.open("r", encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source)
    fieldnames = list(reader.fieldnames or [])
    if not {"test_id", "product", "question", "test_category"}.issubset(fieldnames):
        raise ValueError("Input CSV must contain test_id, product, question, and test_category columns.")
    rows = list(reader)

if "response" not in fieldnames:
    fieldnames.append("response")

db = VectorDB()
if db.count() == 0:
    raise RuntimeError("The vector database is empty. Run run_ingestion.py before batch queries.")

with output_path.open("w", encoding="utf-8", newline="") as destination:
    writer = csv.DictWriter(destination, fieldnames=fieldnames)
    writer.writeheader()
    for index, row in enumerate(rows, start=1):
        print(f"Query {index}/{len(rows)}: {row['test_id']} - {row['product']}", flush=True)
        try:
            result = query_pipeline.ask(db, row["question"])
            row["response"] = result["answer"] or "No relevant information found."
        except Exception as exc:
            row["response"] = f"ERROR: {exc}"
        writer.writerow(row)
        destination.flush()

print(f"Saved {len(rows)} responses to {output_path}")
