"""
Chunking module for extracted insurance policy pages.

Input:
    list[dict] returned by extractor.extract_text()

Output:
    list[dict] where each dictionary represents one chunk ready for
    embedding and indexing.
"""

import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------
# Splitter
# ---------------------------------------------------------------------


def build_splitter(
    chunk_size=1200,
    chunk_overlap=150,
):
    """
    Build a RecursiveCharacterTextSplitter.

    Note: chunk_size / chunk_overlap are measured in characters, not
    tokens (~400 chars is roughly 100-150 tokens depending on content
    density). Adjust with your embedding model's token limits in mind.

    Args:
        chunk_size (int): Maximum chunk size, in characters.
        chunk_overlap (int): Overlap between adjacent chunks, in characters.

    Returns:
        RecursiveCharacterTextSplitter
    """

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
    Chunk page prose.

    Args:
        page (dict)
        splitter (RecursiveCharacterTextSplitter)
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


def chunk_document(
    pages,
    chunk_size=1200,
    chunk_overlap=150,
):
    """
    Chunk one extracted document.

    Args:
        pages (list[dict]): Output from extractor.extract_text()
        chunk_size (int)
        chunk_overlap (int)

    Returns:
        list[dict]
    """

    splitter = build_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = []

    for page in pages:

        section = detect_section(clean_text(page["text"]))

        chunks.extend(chunk_text(page, splitter, section))
        chunks.extend(chunk_tables(page, section, max_chars=chunk_size))

    return chunks


def chunk_documents(
    documents,
    chunk_size=1200,
    chunk_overlap=150,
):
    """
    Chunk multiple extracted documents.

    Args:
        documents (list[list[dict]])

    Returns:
        list[dict]
    """

    all_chunks = []

    for pages in documents:

        all_chunks.extend(
            chunk_document(
                pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    return all_chunks