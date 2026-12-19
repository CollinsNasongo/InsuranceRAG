"""Vector database module."""

import chromadb
from chromadb.config import Settings
import json

from rag.settings.config import CHROMA_DIR
from rag.settings.rag_properties import TOP_K

EMPTY_SECTION_PLACEHOLDER = ""


class VectorDB:
    """Wrapper around a persistent ChromaDB collection."""

    COLLECTION_NAME = "insurance_policies"

    COLLECTION_METADATA = {
        "description": "Insurance Policy Embeddings",
        "hnsw:space": "cosine",
    }

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """Fetch or create the collection using the shared metadata config."""
        return self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata=self.COLLECTION_METADATA,
        )

    def reset(self):
        """Delete and recreate the collection."""
        try:
            self.client.delete_collection(self.COLLECTION_NAME)
        except Exception as e:
            print(f"Note: could not delete existing collection "
                  f"'{self.COLLECTION_NAME}' (it may not exist yet): {e}")

        self.collection = self._get_or_create_collection()

    def count(self) -> int:
        """Return the number of stored chunks."""
        return self.collection.count()

    def _build_metadata(self, chunk: dict) -> dict:
        """Build a Chroma-safe metadata dict from a chunk record."""
        return {
            "provider": chunk["provider"],
            "policy_type": chunk["policy_type"],
            "document": chunk["document"],
            "document_hash": chunk["document_hash"] or "",
            "page": chunk["page"],
            "total_pages": chunk["total_pages"],
            "chunk_type": chunk["chunk_type"],
            "content_type": chunk.get("content_type", "narrative"),
            "section": chunk.get("section") or EMPTY_SECTION_PLACEHOLDER,
            "table_title": chunk.get("table_title") or "",
            "table_index": chunk.get("table_index") or 0,
            "table_headers": json.dumps(chunk.get("headers", []), ensure_ascii=False),
            "extracted_at": chunk["extracted_at"],
        }

    def _normalize_result(
        self,
        doc_id: str,
        text: str,
        metadata: dict,
        distance: float | None = None,
    ) -> dict:
        """Build a normalized result dict from a single Chroma record."""
        result = {
            "id": doc_id,
            "text": text,
            "provider": metadata["provider"],
            "policy_type": metadata["policy_type"],
            "document": metadata["document"],
            "document_hash": metadata.get("document_hash"),
            "page": metadata["page"],
            "total_pages": metadata.get("total_pages"),
            "chunk_type": metadata.get("chunk_type"),
            "content_type": metadata.get("content_type", "narrative"),
            "section": metadata.get("section") or None,
            "table_title": metadata.get("table_title") or None,
            "table_index": metadata.get("table_index") or None,
            "table_headers": metadata.get("table_headers") or "[]",
        }

        if distance is not None:
            result["distance"] = distance

        return result

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]):
        """Store chunks and embeddings, upserting by deterministic chunk_id."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have the same length.")

        if not chunks:
            return

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            ids.append(chunk["chunk_id"])
            documents.append(chunk["content"])
            metadatas.append(self._build_metadata(chunk))

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(
        self,
        embedding: list[float],
        top_k: int = TOP_K,
        where: dict | None = None,
    ) -> list[dict]:
        """Run a similarity search and return normalized results."""
        query_kwargs = {"query_embeddings": [embedding], "n_results": top_k}

        if where:
            query_kwargs["where"] = where

        response = self.collection.query(**query_kwargs)

        ids = response["ids"][0]
        docs = response["documents"][0]
        metadata = response["metadatas"][0]
        distances = response["distances"][0]

        return [
            self._normalize_result(ids[i], docs[i], metadata[i], distances[i])
            for i in range(len(ids))
        ]

    def peek(self, limit: int = 5) -> list[dict]:
        """Return a few stored chunks for debugging."""
        response = self.collection.peek(limit=limit)

        ids = response["ids"]
        docs = response["documents"]
        metadata = response["metadatas"]

        return [
            self._normalize_result(ids[i], docs[i], metadata[i])
            for i in range(len(ids))
        ]

    def search_by_document(self, document: str, limit: int = 1) -> list[dict]:
        """Return up to `limit` stored chunks for a source document (no similarity ranking)."""
        response = self.collection.get(where={"document": document}, limit=limit)

        ids = response["ids"]
        docs = response["documents"] or []
        metadata = response["metadatas"] or []

        return [
            self._normalize_result(ids[i], docs[i], metadata[i])
            for i in range(len(ids))
        ]

    def delete(self, ids: list[str]):
        """Delete chunks by ID."""
        self.collection.delete(ids=ids)

    def delete_by_document(self, document: str):
        """Delete all chunks belonging to a specific source document."""
        self.collection.delete(where={"document": document})
