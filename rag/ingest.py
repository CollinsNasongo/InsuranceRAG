"""
Document ingestion pipeline.
Discovers insurance policy PDFs, extracts text, chunks the content,
generates embeddings, and stores everything in the vector database.
"""

from rag.config import DOCS_DIR
from rag.parser import discover_pdfs, extract_text
from rag.chunker import chunk_document, METHOD_RECURSIVE
from rag.embeddings import get_embeddings
from rag.vectordb import VectorDB


def _existing_hash_for(db: VectorDB, document: str) -> str | None:
    """
    Look up the document_hash currently stored for a given document
    filename, if any chunks from it already exist in the DB.

    Used to skip re-processing a PDF that hasn't changed since the
    last ingestion run.

    Args:
        db (VectorDB): Active vector database instance.
        document (str): Document filename (chunk["document"] value).

    Returns:
        str | None: The stored hash, or None if the document isn't
                     present yet.
    """

    existing = db.search_by_document(document, limit=1)
    if not existing:
        return None

    return existing[0].get("document_hash") or None


def ingest(reset_db: bool = False, method: str = METHOD_RECURSIVE, skip_unchanged: bool = True):
    """
    Build or update the vector database.

    Args:
        reset_db (bool):
            If True, clears the existing collection before ingesting.
        method (str):
            Prose chunking strategy passed to chunk_document -- either
            "recursive" or "semantic". Table chunking is unaffected.
        skip_unchanged (bool):
            If True, skips re-processing a document whose file hash
            already matches what's stored in the DB. Ignored when
            reset_db=True, since a reset empties the DB first.
    """

    db = VectorDB()

    if reset_db:
        print("Resetting vector database...")
        db.reset()
        skip_unchanged = False  # nothing to compare against post-reset

    pdfs = discover_pdfs(DOCS_DIR)

    if not pdfs:
        print(f"No PDF documents found under '{DOCS_DIR}'.")
        return

    print(f"Found {len(pdfs)} document(s). Chunking method: {method}\n")

    total_chunks = 0
    succeeded = 0
    skipped = 0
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
            # Skip unchanged documents
            # ---------------------------------------
            if skip_unchanged:
                current_hash = pages[0].get("document_hash")
                stored_hash = _existing_hash_for(db, pdf["document"])

                if current_hash and stored_hash and current_hash == stored_hash:
                    print("  Unchanged since last ingestion. Skipping.\n")
                    skipped += 1
                    continue

            # ---------------------------------------
            # Chunk document
            # ---------------------------------------
            stage = "chunk"
            chunks = chunk_document(pages, method=method)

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

            # If re-ingesting a changed document, drop its old chunks first --
            # a document that shrinks (fewer chunks than before) would
            # otherwise leave stale entries behind, since upsert only
            # touches IDs present in the new chunk set.
            db.delete_by_document(pdf["document"])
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
    print(f"Documents skipped    : {skipped}")
    print(f"Documents failed     : {failed}")
    print(f"Chunks added this run: {total_chunks}")
    print(f"Total chunks in DB   : {db.count()}")


if __name__ == "__main__":
    ingest(reset_db=False)