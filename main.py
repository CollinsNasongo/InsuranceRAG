"""Main entry point for the Insurance RAG application."""

from rag.query_pipeline.query import ask
from rag.ingestion_pipeline.vectordb import VectorDB
from rag.settings.rag_properties import MAX_RELEVANT_DISTANCE

DEBUG_DISTANCES = True


def _print_debug(chunks: list[dict], relevant_count: int):
    """Print raw retrieval distances before/after filtering."""
    print("\n[debug] Raw retrieval results (before filtering):")
    print("-" * 60)
    for c in chunks:
        preview = c["text"][:70].replace("\n", " ")
        print(
            f"  distance={c['distance']:.4f} | "
            f"{c['document']} p{c['page']} ({c['chunk_type']}) | "
            f"{preview!r}"
        )
    print("-" * 60)
    print(f"[debug] {relevant_count}/{len(chunks)} chunk(s) "
          f"passed the MAX_RELEVANT_DISTANCE={MAX_RELEVANT_DISTANCE} filter\n")


def _print_sources(chunks: list[dict]):
    """Print deduplicated document/page sources with distance."""
    print("\nSources")
    print("-" * 60)
    seen = set()
    for chunk in chunks:
        source = (chunk["document"], chunk["page"])
        if source in seen:
            continue
        seen.add(source)
        print(f"- {chunk['document']} (Page {chunk['page']}, distance {chunk['distance']:.3f})")


def main():
    """Interactive command-line interface for querying insurance policies."""
    db = VectorDB()

    if db.count() == 0:
        print("The vector database is empty.")
        print("Run the ingestion pipeline before querying.")
        return

    print("=" * 60)
    print("Insurance Policy RAG")
    print("Type 'exit' or 'quit' to end the session.")
    print("=" * 60)

    while True:

        try:
            question = input("\nAsk a question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSession terminated.")
            break

        if question.lower() in {"exit", "quit"}:
            print("\nGoodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            result = ask(db, question)

            if DEBUG_DISTANCES:
                _print_debug(result["chunks"], len(result["relevant_chunks"]))

            if result["answer"] is None:
                print("No relevant information found in the policy documents.")
                continue

            print("\nAnswer")
            print("-" * 60)
            print(result["answer"])

            _print_sources(result["relevant_chunks"])

        except KeyboardInterrupt:
            print("\nSession terminated.")
            break
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()