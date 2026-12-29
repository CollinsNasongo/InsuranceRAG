"""Query pipeline for the Insurance RAG application."""

import time
from typing import Protocol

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
        where: dict | None = None,
    ) -> list[dict]: ...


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
    # A global top-k can be filled by the nearest chunks from only one side of
    # a comparison. Expand candidates for multi-product filters so each source
    # has a better chance to contribute context to the answer.
    search_top_k = top_k * len(resolution.products) if len(resolution.products) > 1 else top_k
    return db.search(
        embedding=query_embedding,
        top_k=search_top_k,
        where=product_where(resolution),
    )


def filter_relevant(chunks: list[dict], max_distance: float = MAX_RELEVANT_DISTANCE) -> list[dict]:
    """Keep only chunks within max_distance."""
    return [chunk for chunk in chunks if chunk["distance"] <= max_distance]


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
    relevant_chunks = filter_relevant(chunks, max_distance=max_distance)

    if not relevant_chunks:
        return {
            "answer": None,
            "chunks": chunks,
            "relevant_chunks": [],
            "resolved_product": resolution.resolved_product,
            "product_resolution_status": resolution.status,
            "retrieval_status": "no_chunks" if not chunks else "no_relevant_chunks",
            "generation_status": "not_run",
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": 0.0,
            "total_latency_ms": (time.perf_counter() - total_started) * 1000,
        }

    prompt_started = time.perf_counter()
    prompt = build_prompt(question=question, chunks=relevant_chunks)
    prompt_latency = time.perf_counter() - prompt_started
    if DEBUG_LLM_CONTEXT:
        _print_llm_context(relevant_chunks)
    answer_started = time.perf_counter()
    answer = generate_answer(prompt)
    generation_latency_ms = (prompt_latency + time.perf_counter() - answer_started) * 1000

    return {
        "answer": answer,
        "chunks": chunks,
        "relevant_chunks": relevant_chunks,
        "resolved_product": resolution.resolved_product,
        "product_resolution_status": resolution.status,
        "retrieval_status": "retrieved",
        "generation_status": "completed",
        "retrieval_latency_ms": retrieval_latency_ms,
        "generation_latency_ms": generation_latency_ms,
        "total_latency_ms": (time.perf_counter() - total_started) * 1000,
    }
