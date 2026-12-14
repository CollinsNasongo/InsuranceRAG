"""Query pipeline for the Insurance RAG application."""

from rag.embeddings import get_embedding
from rag.llm import generate_answer
from rag.prompt import build_prompt
from rag.vectordb import VectorDB

MAX_RELEVANT_DISTANCE = 0.75


def retrieve(db: VectorDB, question: str, top_k: int = 5) -> list[dict]:
    """Embed a question and return its top_k retrieved chunks, unfiltered."""
    query_embedding = get_embedding(question)
    return db.search(embedding=query_embedding, top_k=top_k)


def filter_relevant(chunks: list[dict], max_distance: float = MAX_RELEVANT_DISTANCE) -> list[dict]:
    """Keep only chunks within max_distance."""
    return [chunk for chunk in chunks if chunk["distance"] <= max_distance]


def ask(db: VectorDB, question: str, top_k: int = 5, max_distance: float = MAX_RELEVANT_DISTANCE) -> dict:
    """Run the full query pipeline and return the answer with its sources.

    Returns a dict with:
        answer (str | None): The generated answer, or None if no
            relevant chunks were found.
        chunks (list[dict]): All retrieved chunks, unfiltered.
        relevant_chunks (list[dict]): Chunks that passed the distance filter.
    """
    chunks = retrieve(db, question, top_k=top_k)
    relevant_chunks = filter_relevant(chunks, max_distance=max_distance)

    if not relevant_chunks:
        return {"answer": None, "chunks": chunks, "relevant_chunks": []}

    prompt = build_prompt(question=question, chunks=relevant_chunks)
    answer = generate_answer(prompt)

    return {"answer": answer, "chunks": chunks, "relevant_chunks": relevant_chunks}