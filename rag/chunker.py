"""
Main entry point for the Insurance RAG application.
"""

from rag.embeddings import get_embedding
from rag.llm import generate_answer
from rag.prompt import build_prompt
from rag.vectordb import VectorDB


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

        question = input("\nAsk a question: ").strip()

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

            if not chunks:
                print("No relevant information found.")
                continue

            # Build prompt
            prompt = build_prompt(
                question=question,
                chunks=chunks
            )

            # Generate answer
            answer = generate_answer(prompt)

            print("\nAnswer")
            print("-" * 60)
            print(answer)

            print("\nSources")
            print("-" * 60)

            seen = set()

            for chunk in chunks:

                source = (
                    chunk["document"],
                    chunk["page"]
                )

                if source in seen:
                    continue

                seen.add(source)

                print(
                    f"- {chunk['document']} "
                    f"(Page {chunk['page']})"
                )

        except KeyboardInterrupt:
            print("\nSession terminated.")
            break

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()