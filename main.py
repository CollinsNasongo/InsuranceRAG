"""
Main entry point for the Insurance RAG application.
"""

from rag.embeddings import get_embedding
from rag.llm import generate_answer
from rag.prompt import build_prompt
from rag.vectordb import VectorDB


# Chroma's distance is typically cosine distance (0 = identical, higher = less similar).
# Chunks beyond this threshold are treated as too irrelevant to include.
MAX_RELEVANT_DISTANCE = 0.5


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

            # Filter out chunks too dissimilar to be genuinely relevant
            relevant_chunks = [
                chunk for chunk in chunks
                if chunk["distance"] <= MAX_RELEVANT_DISTANCE
            ]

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