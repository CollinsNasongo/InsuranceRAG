"""Query pipeline for the Insurance RAG application."""

import time
from typing import Any, Protocol

from chromadb.api.types import Where

from rag.utils.embeddings import get_embedding
from rag.query_pipeline.llm import generate_answer
from rag.query_pipeline.prompt import build_prompt
from rag.query_pipeline.product_resolver import ProductResolution, product_where, resolve_products
from rag.settings.rag_properties import MAX_RELEVANT_DISTANCE, TOP_K

# Print the full context sent to the LLM before each call.
DEBUG_LLM_CONTEXT = True


class SearchableVectorDB(Protocol):
    """Minimal database interface required by the query pipeline."""

    def search(
        self,
        embedding: list[float],
        top_k: int = TOP_K,
        where: Where | None = None,
    ) -> list[dict[str, Any]]: ...

    def get_page_chunks(
        self, document: str, page: int, section: str | None
    ) -> list[dict[str, Any]]: ...


def _print_llm_context(chunks: list[dict]) -> None:
    """Print every chunk passed to the LLM: source file, page and full text."""
    print(f"\n===== LLM CONTEXT ({len(chunks)} chunks) =====")
    for i, chunk in enumerate(chunks, start=1):
        print(f"\n--- [{i}] {chunk['document']} | page {chunk['page']} ---")
        print(chunk["text"])
    print("\n===== END LLM CONTEXT =====\n")


def retrieve(
    db: SearchableVectorDB,
    question: str,
    top_k: int = TOP_K,
    product_selection: str | list[str] | tuple[str, ...] | None = None,
    resolution: ProductResolution | None = None,
) -> list[dict]:
    """Embed a question and retrieve chunks within its resolved product scope."""
    resolution = resolution or resolve_products(question, explicit_selection=product_selection)
    if resolution.ambiguous or resolution.unresolved:
        return []
    query_embedding = get_embedding(question)
    # Relevant rows may rank below introductory chunks inside one product;
    # comparison queries can also crowd one product out of a global `$in` top-k.
    # Reserve two candidate windows per explicitly selected product. General
    # questions retain the configured global top-k.
    if len(resolution.products) > 1:
        search_top_k = top_k * len(resolution.products) * 2
    elif resolution.products:
        search_top_k = top_k * 2
    else:
        search_top_k = top_k
    return db.search(
        embedding=query_embedding,
        top_k=search_top_k,
        where=product_where(resolution),
    )


def filter_relevant(
    chunks: list[dict],
    max_distance: float = MAX_RELEVANT_DISTANCE,
    question: str | None = None,
) -> list[dict]:
    """Keep in-threshold chunks plus close, direct matches for table topics.

    The configured threshold remains unchanged. A small, query-topic-specific
    allowance applies only when a chunk directly mentions the requested subject
    (maternity, hospice, cancer, chronic conditions, optical/dental benefits,
    or waiting periods). This handles table/text rows whose vector distances
    sit just beyond the global cutoff without broadening unrelated retrieval.
    """
    return [
        chunk for chunk in chunks
        if chunk.get("distance") is not None
        and (
            chunk["distance"] <= max_distance
            or (
                question is not None
                and chunk["distance"] <= max_distance + 0.1
                and _has_direct_table_topic_match(chunk, question)
            )
        )
    ]


_DIRECT_TOPICS = (
    "maternity",
    "hospice",
    "cancer",
    "chronic",
    "optical",
    "dental",
    "waiting period",
    "inpatient",
)


def _has_direct_table_topic_match(chunk: dict, question: str) -> bool:
    content = str(chunk.get("text", "")).casefold()
    question_text = question.casefold()
    return any(
        topic in question_text and topic in content
        for topic in _DIRECT_TOPICS
    )


def expand_table_context(db: SearchableVectorDB, chunks: list[dict]) -> list[dict]:
    """Add same-section chunks on the table page and adjacent page breaks."""
    expanded = list(chunks)
    seen = {chunk.get("id") for chunk in expanded}
    visited_pages = set()
    for chunk in chunks:
        content = str(chunk.get("text", ""))
        is_table = chunk.get("chunk_type") == "table" or any(
            line.lstrip().startswith("|") for line in content.splitlines()
        )
        if not is_table:
            continue
        page_key = (chunk["document"], chunk["page"], chunk.get("section"))
        if page_key in visited_pages:
            continue
        visited_pages.add(page_key)
        neighbors = db.get_page_chunks(
            document=chunk["document"],
            page=chunk["page"],
            section=chunk.get("section"),
        )
        for neighbor in neighbors:
            if neighbor.get("id") not in seen:
                neighbor["context_neighbor"] = True
                expanded.append(neighbor)
                seen.add(neighbor.get("id"))
    return expanded


def ask(
    db: SearchableVectorDB,
    question: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_RELEVANT_DISTANCE,
    product_selection: str | list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Run the full query pipeline and return the answer with its sources.

    Returns a dict with:
        answer (str | None): The generated answer, or None if no
            relevant chunks were found.
        chunks (list[dict]): All retrieved chunks, unfiltered.
        relevant_chunks (list[dict]): Chunks that passed the distance filter.
        context_chunks (list[dict]): Relevant chunks plus table neighbors.
    """
    total_started = time.perf_counter()
    resolution = resolve_products(question, explicit_selection=product_selection)
    if resolution.ambiguous or resolution.unresolved:
        answer = resolution.clarification or (
            "I couldn't identify that product. Please select J-Care Johari, "
            "J-Care Junior, J-Senior, CoverBora, or J-Care."
        )
        return {
            "answer": answer,
            "chunks": [],
            "relevant_chunks": [],
            "context_chunks": [],
            "resolved_product": resolution.resolved_product,
            "product_resolution_status": resolution.status,
            "retrieval_status": "not_run",
            "generation_status": "not_run",
            "retrieval_latency_ms": 0.0,
            "generation_latency_ms": 0.0,
            "total_latency_ms": (time.perf_counter() - total_started) * 1000,
        }

    retrieval_started = time.perf_counter()
    chunks = retrieve(db, question, top_k=top_k, resolution=resolution)
    retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000
    relevant_chunks = filter_relevant(chunks, max_distance=max_distance, question=question)

    if not relevant_chunks:
        return {
            "answer": None,
            "chunks": chunks,
            "relevant_chunks": [],
            "context_chunks": [],
            "resolved_product": resolution.resolved_product,
            "product_resolution_status": resolution.status,
            "retrieval_status": "no_chunks" if not chunks else "no_relevant_chunks",
            "generation_status": "not_run",
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": 0.0,
            "total_latency_ms": (time.perf_counter() - total_started) * 1000,
        }

    context_chunks = expand_table_context(db, relevant_chunks)
    prompt_started = time.perf_counter()
    prompt = build_prompt(question=question, chunks=context_chunks)
    prompt_latency = time.perf_counter() - prompt_started
    if DEBUG_LLM_CONTEXT:
        _print_llm_context(context_chunks)
    answer_started = time.perf_counter()
    answer = generate_answer(prompt)
    generation_latency_ms = (prompt_latency + time.perf_counter() - answer_started) * 1000

    return {
        "answer": answer,
        "chunks": chunks,
        "relevant_chunks": relevant_chunks,
        "context_chunks": context_chunks,
        "resolved_product": resolution.resolved_product,
        "product_resolution_status": resolution.status,
        "retrieval_status": "retrieved",
        "generation_status": "completed",
        "retrieval_latency_ms": retrieval_latency_ms,
        "generation_latency_ms": generation_latency_ms,
        "total_latency_ms": (time.perf_counter() - total_started) * 1000,
    }
