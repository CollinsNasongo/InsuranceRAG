"""
Document ingestion pipeline.
Discovers insurance policy PDFs, extracts text, chunks the content,
generates embeddings, and stores everything in the vector database.
"""

from rag.config import DOCS_DIR
from rag.parser import discover_pdfs, extract_text
from rag.chunker import chunk_document
from rag.embeddings import get_embeddings
from rag.vectordb import VectorDB


def ingest(reset_db: bool = False):
    """
    Build or update the vector database.

    Args:
        reset_db (bool):
            If True, clears the existing collection before ingesting.
    """

    db = VectorDB()

    if reset_db:
        print("Resetting vector database...")
        db.reset()

    pdfs = discover_pdfs(DOCS_DIR)

    if not pdfs:
        print(f"No PDF documents found under '{DOCS_DIR}'.")
        return

    print(f"Found {len(pdfs)} document(s).\n")

    total_chunks = 0
    succeeded = 0
    failed = 0

    for pdf in pdfs:

        print(f"Ingesting: {pdf['document']}")
        stage = "extract"

        try:
            # ---------------------------------------
            # Extract text
            # ---------------------------------------
            pages = extract_text(pdf)

            if not pages:
                print("  No text extracted. Skipping.\n")
                failed += 1
                continue

            # ---------------------------------------
            # Chunk document
            # ---------------------------------------
            stage = "chunk"
            chunks = chunk_document(pages)

            if not chunks:
                print("  No chunks created. Skipping.\n")
                failed += 1
                continue

            # ---------------------------------------
            # Generate embeddings
            # ---------------------------------------
            stage = "embed"
            texts = [chunk["content"] for chunk in chunks]
            embeddings = get_embeddings(texts)

            # ---------------------------------------
            # Store in vector database
            # ---------------------------------------
            stage = "store"
            db.add_chunks(chunks, embeddings)

            total_chunks += len(chunks)
            succeeded += 1

            print(
                f"  Indexed {len(chunks)} chunk(s) "
                f"from {len(pages)} page(s).\n"
            )

        except Exception as e:
            failed += 1
            print(f"  Failed at [{stage}] stage: {e}\n")

    print("-" * 50)
    print("Ingestion complete.")
    print(f"Documents found      : {len(pdfs)}")
    print(f"Documents indexed    : {succeeded}")
    print(f"Documents failed     : {failed}")
    print(f"Chunks added this run: {total_chunks}")
    print(f"Total chunks in DB   : {db.count()}")

if __name__ == "__main__":
    ingest(reset_db=True)