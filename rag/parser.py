"""
PDF discovery and extraction module for insurance policy documents.

Expected folder structure:

    docs/
        insurance_policies/
            provider/
                policy_type/
                    *.pdf

Extraction uses pymupdf4llm with PyMuPDF Layout (enabled by default),
which provides layout-aware reading order -- correctly resolving
multi-column pages that plain page.get_text() would scramble -- and
automatic header/footer stripping via header=False, footer=False.

Tables, links, lists, and headings are included in the output markdown
automatically; there's no separate on/off flag for any of them. This
module does not attempt to separate tables from prose -- each page's
full blended markdown (prose + inline tables) is stored as a single
`text` field. All content, including tables, flows through
chunk_text's prose splitter (chunker.py's chunk_tables() defaults
tables_markdown to an empty list via page.get(...), so omitting the
key from each page record here is safe).

Dependencies (see requirements.txt): PyMuPDF, pymupdf4llm
"""

import fitz
import hashlib
import pymupdf4llm
from pathlib import Path
from datetime import datetime, timezone


def discover_pdfs(root_folder):
    """
    Recursively discover PDFs under docs and extract metadata.

    Expected structure:

    docs (root)/
        insurance_policies/
            provider/
                policy_type/
                    *.pdf

    Args:
        root_folder (str): Root folder to search.

    Returns:
        list[dict]: One record per discovered PDF.
    """

    pdfs = []
    root = Path(root_folder)

    all_pdfs = [p for p in root.rglob("*") if p.suffix.lower() == ".pdf"]

    for pdf in all_pdfs:

        relative = pdf.relative_to(root)
        parts = relative.parts

        if len(parts) != 4:
            print(f"Skipping (expected depth 4, got {len(parts)}): {relative}")
            continue

        pdfs.append({
            "path": str(pdf),
            "category": parts[0],
            "provider": parts[1],
            "policy_type": parts[2],
            "document": pdf.name
        })

    return pdfs


def compute_file_hash(path, chunk_size=65536):
    """
    Compute the MD5 hash of a file by streaming it in fixed-size chunks,
    avoiding loading the entire file into memory at once.

    Args:
        path (str | Path): Path to the file to hash.
        chunk_size (int): Bytes read per iteration.

    Returns:
        str | None: Hex digest of the file's MD5 hash, or None if the
                    file could not be read.
    """

    hasher = hashlib.md5()

    try:
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
    except OSError as e:
        print(f"Failed to hash {path}: {e}")
        return None

    return hasher.hexdigest()


def extract_text(pdf_info):
    """
    Extract text from a PDF, preserving document metadata.

    Uses pymupdf4llm with layout mode (default) for correct
    multi-column reading order and automatic header/footer removal.
    Each page's full markdown -- prose and tables together, in
    original reading order -- is stored as-is in `text`. No attempt
    is made to separate tables into their own field.

    Args:
        pdf_info (dict): Dictionary returned by discover_pdfs()

    Returns:
        list[dict]: One record per non-empty page, containing the
                    page's markdown text and metadata.
    """

    path = pdf_info["path"]

    try:
        document = fitz.open(path)
    except Exception as e:
        print(f"Failed to open {path}: {e}")
        return []

    file_hash = compute_file_hash(path)
    extracted_at = datetime.now(timezone.utc).isoformat()
    total_pages = document.page_count

    try:
        page_chunks = pymupdf4llm.to_markdown(
            document,
            page_chunks=True,
            header=False,
            footer=False,
        )
    except Exception as e:
        print(f"pymupdf4llm extraction failed for {pdf_info['document']}: {e}")
        document.close()
        return []

    pages = []

    for chunk in page_chunks:

        page_number = chunk.get("metadata", {}).get("page_number")
        text = (chunk.get("text") or "").strip()

        if not text:
            continue

        pages.append({
            "provider": pdf_info["provider"],
            "policy_type": pdf_info["policy_type"],
            "document": pdf_info["document"],
            "document_hash": file_hash,
            "total_pages": total_pages,
            "extracted_at": extracted_at,
            "page": page_number,
            "text": text,
        })

    document.close()

    return pages