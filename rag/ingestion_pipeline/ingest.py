"""Document ingestion pipeline."""

from rag.settings.config import DOCS_DIR
from rag.settings.rag_properties import CHUNKING_METHOD
from rag.ingestion_pipeline.parser import discover_pdfs, extract_text
from rag.ingestion_pipeline.chunker import chunk_document
from rag.ingestion_pipeline.embeddings import get_embeddings
from rag.ingestion_pipeline.vectordb import VectorDB


def _existing_hash_for(db: VectorDB, document: str) -> str | None:
    """Return the stored document_hash for a document, if it exists in the DB."""
    existing = db.search_by_document(document, limit=1)
    if not existing:
        return None

    return existing[0].get("document_hash") or None


def ingest(reset_db: bool = False, method: str = CHUNKING_METHOD, skip_unchanged: bool = True):
    """Discover, extract, chunk, embed, and store PDFs in the vector database."""
    db = VectorDB()

    if reset_db:
        print("Resetting vector database...")
        db.reset()
        skip_unchanged = False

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
            pages = extract_text(pdf)

            if not pages:
                print("  No text extracted. Skipping.\n")
                failed += 1
                continue

            if skip_unchanged:
                current_hash = pages[0].get("document_hash")
                stored_hash = _existing_hash_for(db, pdf["document"])

                if current_hash and stored_hash and current_hash == stored_hash:
                    print("  Unchanged since last ingestion. Skipping.\n")
                    skipped += 1
                    continue

            stage = "chunk"
            chunks = chunk_document(pages, method=method)

            if not chunks:
                print("  No chunks created. Skipping.\n")
                failed += 1
                continue

            stage = "embed"
            texts = [chunk["content"] for chunk in chunks]
            embeddings = get_embeddings(texts)

            stage = "store"
            db.delete_by_document(pdf["document"])
            db.add_chunks(chunks, embeddings)

            total_chunks += len(chunks)
            succeeded += 1

            print(f"  Indexed {len(chunks)} chunk(s) from {len(pages)} page(s).\n")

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