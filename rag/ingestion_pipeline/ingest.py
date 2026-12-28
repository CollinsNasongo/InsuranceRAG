"""Chunk extracted Markdown, create embeddings, and store them."""

from pathlib import Path
from rag.settings.rag_properties import CHUNKING_METHOD
from rag.ingestion_pipeline.chunker import chunk_document
from rag.utils.embeddings import get_embeddings
from rag.ingestion_pipeline.vectordb import VectorDB


def _existing_hash_for(db: VectorDB, document: str) -> str | None:
    """Return the stored document_hash for a document, if it exists in the DB."""
    existing = db.search_by_document(document, limit=1)
    if not existing:
        return None

    return existing[0].get("document_hash") or None


def ingest(reset_db: bool = False, method: str = CHUNKING_METHOD, skip_unchanged: bool = True):
    """Read extracted Markdown, chunk it, embed the chunks, and store them."""
    db = VectorDB()

    if reset_db:
        print("Resetting vector database...")
        db.reset()
        skip_unchanged = False

    project_root = Path(__file__).resolve().parents[2]
    extracts_dir = project_root / "data" / "raw_extracts"
    markdown_files = sorted(extracts_dir.glob("**/paddleocr_vl_docling/*.md"))

    if not markdown_files:
        print(f"No extracted Markdown files found under '{extracts_dir}'.")
        return

    print(f"Found {len(markdown_files)} Markdown document(s). Chunking method: {method}\n")

    total_chunks = 0
    succeeded = 0
    skipped = 0
    failed = 0

    for markdown_path in markdown_files:
        print(f"Ingesting Markdown: {markdown_path.name}")
        stage = "chunk"

        try:
            chunks = chunk_document(markdown_path, method=method)

            if skip_unchanged:
                current_hash = chunks[0].get("document_hash") if chunks else None
                document = chunks[0].get("document") if chunks else markdown_path.stem
                stored_hash = _existing_hash_for(db, document)

                if current_hash and stored_hash and current_hash == stored_hash:
                    print("  Unchanged since last ingestion. Skipping.\n")
                    skipped += 1
                    continue

            if not chunks:
                print("  No chunks created. Skipping.\n")
                failed += 1
                continue

            stage = "embed"
            texts = [chunk["content"] for chunk in chunks]
            embeddings = get_embeddings(texts)

            stage = "store"
            db.delete_by_document(chunks[0]["document"])
            db.add_chunks(chunks, embeddings)

            total_chunks += len(chunks)
            succeeded += 1

            print(f"  Indexed {len(chunks)} chunk(s) from Markdown.\n")

        except Exception as e:
            failed += 1
            print(f"  Failed at [{stage}] stage: {e}\n")

    print("-" * 50)
    print("Ingestion complete.")
    print(f"Documents found      : {len(markdown_files)}")
    print(f"Documents indexed    : {succeeded}")
    print(f"Documents skipped    : {skipped}")
    print(f"Documents failed     : {failed}")
    print(f"Chunks added this run: {total_chunks}")
    print(f"Total chunks in DB   : {db.count()}")
