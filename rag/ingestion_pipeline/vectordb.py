"""Vector database module."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.api.types import Metadata, PyEmbedding, Where
from chromadb.config import Settings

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

    def __init__(self) -> None:
        self.client: ClientAPI = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection: Collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Collection:
        """Fetch or create the collection using the shared metadata config."""
        return self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata=self.COLLECTION_METADATA,
        )

    def reset(self) -> None:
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

    def _build_metadata(self, chunk: Mapping[str, Any]) -> Metadata:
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
        metadata: Metadata,
        distance: float | None = None,
    ) -> dict[str, Any]:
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

    def add_chunks(
        self,
        chunks: Sequence[Mapping[str, Any]],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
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

        chroma_embeddings: list[PyEmbedding] = []
        chroma_embeddings.extend(embeddings)
        self.collection.upsert(
            ids=ids,
            embeddings=chroma_embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(
        self,
        embedding: list[float],
        top_k: int = TOP_K,
        where: Where | None = None,
    ) -> list[dict[str, Any]]:
        """Run a similarity search and return normalized results."""
        response = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where,
        )
        ids = response["ids"]
        documents = response["documents"]
        metadatas = response["metadatas"]
        distances = response["distances"]
        if not ids or documents is None or metadatas is None or distances is None:
            return []

        result = []
        for doc_id, text, metadata, distance in zip(
            ids[0], documents[0], metadatas[0], distances[0]
        ):
            if text is None or metadata is None:
                continue
            result.append(self._normalize_result(doc_id, text, metadata, distance))
        return result

    def peek(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return a few stored chunks for debugging."""
        response = self.collection.peek(limit=limit)

        ids = response["ids"]
        documents = response["documents"]
        metadatas = response["metadatas"]
        if documents is None or metadatas is None:
            return []
        return [
            self._normalize_result(doc_id, text, metadata)
            for doc_id, text, metadata in zip(ids, documents, metadatas)
            if text is not None and metadata is not None
        ]

    def search_by_document(self, document: str, limit: int = 1) -> list[dict[str, Any]]:
        """Return up to `limit` stored chunks for a source document (no similarity ranking)."""
        response = self.collection.get(where={"document": document}, limit=limit)

        ids = response["ids"]
        documents = response["documents"]
        metadatas = response["metadatas"]
        if documents is None or metadatas is None:
            return []
        return [
            self._normalize_result(doc_id, text, metadata)
            for doc_id, text, metadata in zip(ids, documents, metadatas)
            if text is not None and metadata is not None
        ]

    def get_page_chunks(
        self,
        document: str,
        page: int,
        section: str | None,
    ) -> list[dict[str, Any]]:
        """Return chunks from the page and adjacent pages in the same section.

        Extracted tables can split their column headings and data rows across a
        page break. Keeping the expansion to the same document, section, and a
        one-page window supplies those headings without pulling an entire
        section into the prompt.
        """
        response = self.collection.get(
            where={
                "$and": [
                    {"document": document},
                    {"section": section or EMPTY_SECTION_PLACEHOLDER},
                ]
            },
            include=["documents", "metadatas"],
        )
        ids = response["ids"]
        documents = response["documents"]
        metadatas = response["metadatas"]
        if documents is None or metadatas is None:
            return []
        neighbors = []
        for doc_id, text, metadata in zip(ids, documents, metadatas):
            if text is None or metadata is None:
                continue
            page_value = metadata.get("page")
            if not isinstance(page_value, int):
                continue
            if abs(page_value - page) <= 1:
                neighbors.append(self._normalize_result(doc_id, text, metadata))
        return sorted(neighbors, key=lambda chunk: (chunk["page"], chunk["id"]))

    def delete(self, ids: list[str]) -> None:
        """Delete chunks by ID."""
        self.collection.delete(ids=ids)

    def delete_by_document(self, document: str) -> None:
        """Delete all chunks belonging to a specific source document."""
        self.collection.delete(where={"document": document})
