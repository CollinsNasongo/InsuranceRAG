"""PDF discovery and extraction for insurance policy documents.

Expected structure: docs/insurance_policies/provider/policy_type/*.pdf
"""

import hashlib
from datetime import datetime, timezone
from pathlib import Path
import fitz
import pymupdf4llm

def discover_pdfs(root_folder):
    """Recursively find PDFs and extract metadata from their path.

    Args:
        root_folder: Root folder to search.

    Returns:
        List of dicts, one per discovered PDF.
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
            "document": pdf.name,
        })

    return pdfs


def compute_file_hash(path, chunk_size=65536):
    """Stream-hash a file with MD5.

    Args:
        path: Path to the file to hash.
        chunk_size: Bytes read per iteration.

    Returns:
        Hex digest string, or None if the file could not be read.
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
    """Extract per-page markdown text using pymupdf4llm layout mode.

    Args:
        pdf_info: Dict returned by discover_pdfs().

    Returns:
        List of dicts, one per non-empty page.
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
        # page_chunks=True yields one dict per page; the library's type hints say str
        if not isinstance(chunk, dict):
            continue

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