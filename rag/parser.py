"""
PDF discovery and extraction module for insurance policy documents.

Expected folder structure:

    docs/
        insurance_policies/
            provider/
                policy_type/
                    *.pdf

Dependencies (see requirements.txt): PyMuPDF
"""

import fitz
import hashlib
from pathlib import Path
from collections import Counter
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


def extract_text(pdf_info):
    """
    Extract text and tables from a PDF, preserving document metadata.

    Tables are detected first; prose text extraction then excludes any
    blocks that fall within detected table regions, avoiding duplicate
    content between `text` and `tables_markdown`.

    Args:
        pdf_info (dict): Dictionary returned by discover_pdfs()

    Returns:
        list[dict]: One record per non-empty page, containing prose text,
                    markdown-formatted tables (if any), and metadata.
    """

    path = pdf_info["path"]

    try:
        document = fitz.open(path)
    except Exception as e:
        print(f"Failed to open {path}: {e}")
        return []

    try:
        file_hash = compute_file_hash(path)
    except Exception as e:
        print(f"Failed to hash {path}: {e}")
        file_hash = None

    extracted_at = datetime.now(timezone.utc).isoformat()
    total_pages = document.page_count
    pages = []

    for page_number, page in enumerate(document, start=1):

        # Detect tables first
        tables_md = []
        table_bboxes = []
        try:
            found = page.find_tables()
            for tbl in found.tables:
                md = tbl.to_markdown()
                if md and md.strip():
                    tables_md.append(md.strip())
                    table_bboxes.append(tuple(tbl.bbox))
        except Exception as e:
            print(f"Table extraction failed on page {page_number} of {pdf_info['document']}: {e}")

        # Extract prose, excluding table regions to avoid duplication
        try:
            if table_bboxes:
                text = _extract_prose_excluding_tables(page, table_bboxes)
            else:
                text = page.get_text("text").strip()
        except Exception as e:
            print(f"Text extraction failed on page {page_number} of {pdf_info['document']}: {e}")
            text = ""

        has_tables = bool(tables_md)

        if not text and not tables_md:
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
            "tables_markdown": tables_md,
            "has_tables": has_tables,
        })

    document.close()

    pages = strip_repeated_boilerplate(pages)

    return pages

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

def _box_overlap_ratio(text_box, table_box):
    """
    Compute what fraction of block_bbox's area is covered by table_bbox.

    Args:
        text_box (tuple): (x0, y0, x1, y1) of a text block.
        table_box (tuple): (x0, y0, x1, y1) of a detected table.

    Returns:
        float: Overlap ratio between 0.0 (no overlap) and 1.0 (fully inside).
    """

    txtx0, txty0, txtx1, txty1 = text_box
    tblx0, tbly0, tblx1, tbly1 = table_box

    ix0 = max(txtx0, tblx0)
    iy0 = max(txty0, tbly0)
    ix1 = min(txtx1, tblx1)
    iy1 = min(txty1, tbly1)

    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0

    intersection_area = (ix1 - ix0) * (iy1 - iy0)
    block_area = (txtx1 - txtx0) * (txty1 - txty0)

    if block_area <= 0:
        return 0.0

    return intersection_area / block_area

def _extract_prose_excluding_tables(page, table_bboxes, overlap_threshold=0.6):
    """
    Extract page text while excluding blocks that overlap detected tables.

    This prevents table content from being duplicated in both the prose
    `text` field and the separate `tables_markdown` field.

    Args:
        page (fitz.Page): The page to extract from.
        table_bboxes (list[tuple]): Bounding boxes of tables on this page.
        overlap_threshold (float): Minimum overlap ratio for a text block
                                    to be considered "part of a table" and
                                    excluded from prose.

    Returns:
        str: Prose text with table-region blocks removed.
    """

    blocks = page.get_text("blocks")

    kept_lines = []

    for block in blocks:
        block_box = block[:4]
        block_text = block[4].strip()

        if not block_text:
            continue

        # Check overlap against every detected table on the page
        max_overlap = 0.0
        for table_box in table_bboxes:
            ratio = _box_overlap_ratio(block_box, table_box)
            max_overlap = max(max_overlap, ratio)

        if max_overlap >= overlap_threshold:
            continue  # this block belongs to a table, skip it from prose

        kept_lines.append(block_text)

    return "\n".join(kept_lines).strip()





def strip_repeated_boilerplate(pages, threshold=0.5):
    """
    Detect and strip running headers/footers that repeat across a
    document's pages.

    Args:
        pages (list[dict]): Page records from extract_text(), all
                             belonging to the same document.
        threshold (float): Fraction of pages a line must appear on
                            (as a first/last line) to be considered
                            boilerplate.

    Returns:
        list[dict]: The same page records with boilerplate lines removed.
    """

    if not pages:
        return pages

    line_counts = Counter()

    for p in pages:
        lines = p["text"].splitlines()
        if lines:
            line_counts[lines[0].strip()] += 1
            line_counts[lines[-1].strip()] += 1

    n = len(pages)
    boilerplate = {
        line for line, count in line_counts.items()
        if line and count / n > threshold
    }

    if not boilerplate:
        return pages

    for p in pages:
        lines = [l for l in p["text"].splitlines() if l.strip() not in boilerplate]
        p["text"] = "\n".join(lines).strip()

    return pages