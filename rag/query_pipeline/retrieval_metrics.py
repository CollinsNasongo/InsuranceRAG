"""Ground-truth retrieval metrics for document/page-labelled evaluations."""

from __future__ import annotations

import json
from pathlib import Path


METRIC_COLUMNS = ("hit_at_5", "precision_at_5", "recall_at_5", "mrr")
DOCUMENT_COLUMNS = (
    "expected_document",
    "expected_source_document",
    "expected_documents",
    "expected_source_documents",
    "source_document",
    "source_documents",
)
PAGE_COLUMNS = (
    "expected_page",
    "expected_source_page",
    "expected_pages",
    "expected_source_pages",
    "source_page",
    "source_pages",
)


def _split_values(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    value = str(value).strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass
    return [part.strip() for part in value.replace("|", ";").split(";") if part.strip()]


def _first_values(row: dict, columns: tuple[str, ...]) -> list[str]:
    for column in columns:
        values = _split_values(row.get(column))
        if values:
            return values
    return []


def _normalize_document(value: str) -> str:
    return Path(value.replace("\\", "/")).stem.casefold()


def _normalize_page(value: str) -> str:
    return str(value).strip().casefold().removeprefix("page ").strip()


def _expected_references(expected_row: dict | None) -> tuple[set[tuple[str, str | None]], str]:
    if expected_row is None:
        return set(), "missing_expected_row"
    documents = [_normalize_document(value) for value in _first_values(expected_row, DOCUMENT_COLUMNS)]
    pages = [_normalize_page(value) for value in _first_values(expected_row, PAGE_COLUMNS)]
    if not documents and not pages:
        return set(), "missing_source_references"
    if not documents:
        return set(), "incomplete_source_references"
    if not pages:
        return {(document, None) for document in documents}, "document_level"
    if len(documents) == len(pages):
        pairs: set[tuple[str, str | None]] = set(zip(documents, pages))
    else:
        # A single document can list many relevant pages, and vice versa.
        pairs = {
            (document, page)
            for document in documents
            for page in pages
        }
    return pairs, "page_level"


def calculate_retrieval_metrics(
    retrieved_chunks: list[dict],
    expected_row: dict | None,
    *,
    ground_truth_file_available: bool = True,
) -> dict:
    """Calculate @5 metrics using expected document/page references.

    Page-labelled references match chunks from that exact source page. A
    document-only reference matches any page from that source document.
    Precision@5 counts relevant chunks in the first five positions and always
    divides by five. Recall@5 counts unique expected references represented in
    the first five positions; MRR uses the first relevant chunk's rank.
    """
    if not ground_truth_file_available:
        status = "missing_ground_truth_file"
        references = set()
    else:
        references, status = _expected_references(expected_row)
    if not references:
        return {"ground_truth_status": status, **{column: "" for column in METRIC_COLUMNS}}

    top_five = retrieved_chunks[:5]
    relevance = []
    matched_references = set()
    for chunk in top_five:
        document = _normalize_document(str(chunk.get("document", "")))
        page = _normalize_page(str(chunk.get("page", "")))
        matched = {
            reference
            for reference in references
            if reference[0] == document and (reference[1] is None or reference[1] == page)
        }
        relevance.append(bool(matched))
        matched_references.update(matched)

    first_relevant_rank = next((index for index, is_relevant in enumerate(relevance, start=1) if is_relevant), None)
    return {
        "ground_truth_status": status,
        "hit_at_5": int(first_relevant_rank is not None),
        "precision_at_5": sum(relevance) / 5,
        "recall_at_5": len(matched_references) / len(references),
        "mrr": 1 / first_relevant_rank if first_relevant_rank is not None else 0.0,
    }
