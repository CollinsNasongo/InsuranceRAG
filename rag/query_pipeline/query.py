"""Query pipeline for the Insurance RAG application."""

import time

from rag.utils.embeddings import get_embedding
from rag.query_pipeline.llm import generate_answer
from rag.query_pipeline.prompt import build_prompt
from rag.ingestion_pipeline.vectordb import VectorDB
from rag.settings.rag_properties import MAX_RELEVANT_DISTANCE, TOP_K

# Print the full context sent to the LLM before each call.
DEBUG_LLM_CONTEXT = True


def _print_llm_context(chunks: list[dict]) -> None:
    """Print every chunk passed to the LLM: source file, page and full text."""
    print(f"\n===== LLM CONTEXT ({len(chunks)} chunks) =====")
    for i, chunk in enumerate(chunks, start=1):
        print(f"\n--- [{i}] {chunk['document']} | page {chunk['page']} ---")
        print(chunk["text"])
    print("\n===== END LLM CONTEXT =====\n")


def retrieve(db: VectorDB, question: str, top_k: int = TOP_K) -> list[dict]:
    """Embed a question and return its top_k retrieved chunks, unfiltered."""
    query_embedding = get_embedding(question)
    return db.search(embedding=query_embedding, top_k=top_k)


def filter_relevant(chunks: list[dict], max_distance: float = MAX_RELEVANT_DISTANCE) -> list[dict]:
    """Keep only chunks within max_distance."""
    return [chunk for chunk in chunks if chunk["distance"] <= max_distance]


def ask(db: VectorDB, question: str, top_k: int = TOP_K, max_distance: float = MAX_RELEVANT_DISTANCE) -> dict:
    """Run the full query pipeline and return the answer with its sources.

    Returns a dict with:
        answer (str | None): The generated answer, or None if no
            relevant chunks were found.
        chunks (list[dict]): All retrieved chunks, unfiltered.
        relevant_chunks (list[dict]): Chunks that passed the distance filter.
    """
    total_started = time.perf_counter()
    retrieval_started = time.perf_counter()
    chunks = retrieve(db, question, top_k=top_k)
    retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000
    relevant_chunks = filter_relevant(chunks, max_distance=max_distance)

    if not relevant_chunks:
        return {
            "answer": None,
            "chunks": chunks,
            "relevant_chunks": [],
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
        "retrieval_latency_ms": retrieval_latency_ms,
        "generation_latency_ms": generation_latency_ms,
        "total_latency_ms": (time.perf_counter() - total_started) * 1000,
    }
