"""
Main entry point for the Insurance RAG application.
"""

from rag.embeddings import get_embedding
from rag.llm import generate_answer
from rag.prompt import build_prompt
from rag.vectordb import VectorDB


# Chroma's distance is typically cosine distance (0 = identical, higher = less similar)
# IF the collection was created with metadata={"hnsw:space": "cosine"}.
# Otherwise Chroma defaults to squared L2 distance, which is NOT bounded to 0-1
# and needs a much higher threshold. Use the debug output below to calibrate this.
MAX_RELEVANT_DISTANCE = 0.65

# Set to True to print raw distances for every retrieved chunk before filtering.
# Use this to figure out what MAX_RELEVANT_DISTANCE should actually be.
DEBUG_DISTANCES = True


def main():
    """
    Interactive command-line interface for querying insurance policies.
    """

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
            # Generate query embedding
            query_embedding = get_embedding(question)

            # Retrieve relevant chunks
            chunks = db.search(
                embedding=query_embedding,
                top_k=5
            )

            if DEBUG_DISTANCES:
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

            # Filter out chunks too dissimilar to be genuinely relevant
            relevant_chunks = [
                chunk for chunk in chunks
                if chunk["distance"] <= MAX_RELEVANT_DISTANCE
            ]

            if DEBUG_DISTANCES:
                print(
                    f"[debug] {len(relevant_chunks)}/{len(chunks)} chunk(s) "
                    f"passed the MAX_RELEVANT_DISTANCE={MAX_RELEVANT_DISTANCE} filter\n"
                )

            if not relevant_chunks:
                print("No relevant information found in the policy documents.")
                continue

            # Build prompt
            prompt = build_prompt(
                question=question,
                chunks=relevant_chunks
            )

            # Generate answer
            answer = generate_answer(prompt)

            print("\nAnswer")
            print("-" * 60)
            print(answer)

            print("\nSources")
            print("-" * 60)
            seen = set()
            for chunk in relevant_chunks:
                source = (chunk["document"], chunk["page"])
                if source in seen:
                    continue
                seen.add(source)
                print(
                    f"- {chunk['document']} "
                    f"(Page {chunk['page']}, "
                    f"distance {chunk['distance']:.3f})"
                )

        except KeyboardInterrupt:
            print("\nSession terminated.")
            break
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()