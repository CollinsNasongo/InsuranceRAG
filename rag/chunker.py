"""
Chunking module for extracted insurance policy pages.

Input:
    list[dict] returned by extractor.extract_text()

Output:
    list[dict] where each dictionary represents one chunk ready for
    embedding and indexing.

Chunking method:
    Prose text can be chunked using either:
      - "recursive": RecursiveCharacterTextSplitter (character-count based,
        fast, no extra API calls).
      - "semantic":  LangChain's SemanticChunker (splits at points where
        embedding similarity between adjacent sentences drops, requires
        an embedding call per page during chunking).

    Table chunking is unaffected by this choice -- tables are always
    split row-by-row via split_large_table, since semantic/character
    splitting on markdown table syntax would break table structure.

    Requires: langchain-experimental (see requirements.txt)
"""

import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

from rag.embeddings import get_embedding, get_embeddings


# ---------------------------------------------------------------------
# Chunking method constants
# ---------------------------------------------------------------------


METHOD_RECURSIVE = "recursive"
METHOD_SEMANTIC = "semantic"

VALID_METHODS = {METHOD_RECURSIVE, METHOD_SEMANTIC}


# ---------------------------------------------------------------------
# Embeddings adapter (for semantic chunking)
# ---------------------------------------------------------------------


class _EmbeddingsAdapter:
    """
    Adapts rag.embeddings functions to the interface LangChain's
    SemanticChunker expects (embed_documents / embed_query), so we
    reuse the existing OpenAI wrapper -- including its batching and
    retry logic -- instead of adding a separate embeddings dependency.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return get_embeddings(texts)

    def embed_query(self, text: str) -> list[float]:
        return get_embedding(text)


# ---------------------------------------------------------------------
# Splitter factory
# ---------------------------------------------------------------------


def build_splitter(
    method=METHOD_RECURSIVE,
    chunk_size=1200,
    chunk_overlap=150,
    breakpoint_threshold_type="percentile",
):
    """
    Build a text splitter for prose chunking.

    Note: chunk_size / chunk_overlap are measured in characters, not
    tokens (~400 chars is roughly 100-150 tokens depending on content
    density). These only apply to the "recursive" method -- semantic
    chunking has no fixed size and instead splits at embedding
    similarity breakpoints.

    Args:
        method (str): "recursive" or "semantic".
        chunk_size (int): Max chunk size in characters (recursive only).
        chunk_overlap (int): Overlap in characters (recursive only).
        breakpoint_threshold_type (str): Passed to SemanticChunker
            (semantic only). One of "percentile", "standard_deviation",
            "interquartile", "gradient". See langchain_experimental docs.

    Returns:
        An object exposing .split_text(text) -> list[str], regardless
        of method, so callers don't need to know which was built.
    """

    if method not in VALID_METHODS:
        raise ValueError(
            f"Unknown chunking method '{method}'. "
            f"Expected one of {sorted(VALID_METHODS)}."
        )

    if method == METHOD_RECURSIVE:
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    return SemanticChunker(
        embeddings=_EmbeddingsAdapter(),
        breakpoint_threshold_type=breakpoint_threshold_type,
    )


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------


SECTION_EXCLUSIONS = {
    "q .",
    "a .",
}


def detect_section(text):
    """
    Attempt to identify the section heading from page text.

    Assumes the first meaningful line after page numbers is the title.
    Expects already-cleaned text (see clean_text) so digit-only lines,
    stray whitespace, etc. have already been normalized.

    Args:
        text (str)

    Returns:
        str | None
    """

    if not text:
        return None

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        # skip page numbers
        if line.isdigit():
            continue

        if line.lower() in SECTION_EXCLUSIONS:
            continue

        return line

    return None


def clean_text(text):
    """
    Normalize extracted text.

    Args:
        text (str)

    Returns:
        str
    """

    if not text:
        return ""

    text = text.replace("\xa0", " ")

    lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove isolated page numbers
        if re.fullmatch(r"\d+", line):
            continue

        line = re.sub(r"\s+", " ", line)

        lines.append(line)

    return "\n".join(lines)


def clean_markdown(markdown):
    """
    Normalize markdown tables.

    Args:
        markdown (str)

    Returns:
        str
    """

    markdown = markdown.replace("<br>", " ")
    markdown = markdown.replace("\xa0", " ")

    return markdown.strip()


def make_chunk_id(document_hash, page, chunk_type, index):
    """
    Generate deterministic chunk ID.

    Args:
        document_hash (str | None): MD5 hash of source PDF bytes.
        page (int)
        chunk_type (str): "text" or "table"
        index (int)

    Returns:
        str
    """

    if document_hash is None:
        print(
            f"Warning: document_hash is None for page={page}, "
            f"chunk_type={chunk_type}, index={index}. "
            f"Chunk ID will be based on the literal string 'None' — "
            f"duplicate detection across re-ingestion runs may not work "
            f"correctly for this document."
        )

    value = f"{document_hash}:{page}:{chunk_type}:{index}"

    return hashlib.sha256(value.encode()).hexdigest()


def split_large_table(table_md, max_chars):
    """
    Split an oversized markdown table into multiple row-aligned chunks,
    repeating the header and separator row in each piece so every
    chunk remains a valid, independently readable markdown table.

    Note: table splitting is always row-based regardless of the prose
    chunking method (recursive vs semantic) -- semantic/character
    splitting on markdown table syntax would break table structure.

    Args:
        table_md (str): A full markdown table (header, separator, rows).
        max_chars (int): Maximum characters per chunk.

    Returns:
        list[str]: One or more markdown table strings.
    """

    if not table_md:
        return []

    lines = table_md.splitlines()

    # Not enough lines to be a real table (needs header + separator + >=1 row),
    # or already small enough — return as a single chunk.
    if len(lines) < 3 or len(table_md) <= max_chars:
        return [table_md]

    header, separator, *rows = lines

    prefix_len = len(header) + len(separator) + 2  # +2 for the two newlines

    chunks = []
    current_rows = []
    current_len = prefix_len

    for row in rows:

        row_len = len(row) + 1

        if current_rows and (current_len + row_len > max_chars):
            chunks.append("\n".join([header, separator, *current_rows]))
            current_rows = []
            current_len = prefix_len

        current_rows.append(row)
        current_len += row_len

    if current_rows:
        chunks.append("\n".join([header, separator, *current_rows]))

    return chunks if chunks else [table_md]


# ---------------------------------------------------------------------
# Chunk builders
# ---------------------------------------------------------------------


def chunk_text(page, splitter, section):
    """
    Chunk page prose using whichever splitter was built by
    build_splitter() (recursive or semantic).

    Args:
        page (dict)
        splitter: Object with .split_text(text) -> list[str], as
                  returned by build_splitter().
        section (str | None): Section heading shared with chunk_tables
                               for this same page.

    Returns:
        list[dict]
    """

    text = clean_text(page["text"])

    if not text:
        return []

    pieces = splitter.split_text(text)

    chunks = []

    for idx, piece in enumerate(pieces, start=1):

        piece = piece.strip()

        if not piece:
            continue

        chunks.append({
            "chunk_id": make_chunk_id(
                page["document_hash"],
                page["page"],
                "text",
                idx
            ),
            "chunk_type": "text",
            "content": piece,
            "section": section,

            "provider": page["provider"],
            "policy_type": page["policy_type"],
            "document": page["document"],
            "document_hash": page["document_hash"],

            "page": page["page"],
            "total_pages": page["total_pages"],
            "extracted_at": page["extracted_at"],
        })

    return chunks


def chunk_tables(page, section, max_chars=1200):
    """
    Convert markdown tables into standalone chunks, splitting any
    table that exceeds max_chars into multiple row-aligned pieces.

    Always row-based -- unaffected by prose chunking method.

    Args:
        page (dict)
        section (str | None): Section heading shared with chunk_text
                               for this same page.
        max_chars (int): Maximum characters per table chunk.

    Returns:
        list[dict]
    """

    tables = page.get("tables_markdown", [])

    if not tables:
        return []

    chunks = []
    chunk_idx = 1

    for table in tables:

        table = clean_markdown(table)

        for piece in split_large_table(table, max_chars=max_chars):

            chunks.append({
                "chunk_id": make_chunk_id(
                    page["document_hash"],
                    page["page"],
                    "table",
                    chunk_idx
                ),
                "chunk_type": "table",
                "content": piece,
                "section": section,

                "provider": page["provider"],
                "policy_type": page["policy_type"],
                "document": page["document"],
                "document_hash": page["document_hash"],

                "page": page["page"],
                "total_pages": page["total_pages"],
                "extracted_at": page["extracted_at"],
            })

            chunk_idx += 1

    return chunks


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------


def chunk_document(
    pages,
    method=METHOD_RECURSIVE,
    chunk_size=1200,
    chunk_overlap=150,
    breakpoint_threshold_type="percentile",
):
    """
    Chunk one extracted document.

    Args:
        pages (list[dict]): Output from extractor.extract_text()
        method (str): "recursive" or "semantic" -- controls prose
                      chunking only; table chunking is always row-based.
        chunk_size (int): Recursive method only.
        chunk_overlap (int): Recursive method only.
        breakpoint_threshold_type (str): Semantic method only.

    Returns:
        list[dict]
    """

    splitter = build_splitter(
        method=method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        breakpoint_threshold_type=breakpoint_threshold_type,
    )

    chunks = []

    for page in pages:

        section = detect_section(clean_text(page["text"]))

        chunks.extend(chunk_text(page, splitter, section))
        chunks.extend(chunk_tables(page, section, max_chars=chunk_size))

    return chunks


def chunk_documents(
    documents,
    method=METHOD_RECURSIVE,
    chunk_size=1200,
    chunk_overlap=150,
    breakpoint_threshold_type="percentile",
):
    """
    Chunk multiple extracted documents.

    Args:
        documents (list[list[dict]])
        method (str): "recursive" or "semantic".
        chunk_size (int): Recursive method only.
        chunk_overlap (int): Recursive method only.
        breakpoint_threshold_type (str): Semantic method only.

    Returns:
        list[dict]
    """

    all_chunks = []

    for pages in documents:

        all_chunks.extend(
            chunk_document(
                pages,
                method=method,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                breakpoint_threshold_type=breakpoint_threshold_type,
            )
        )

    return all_chunks