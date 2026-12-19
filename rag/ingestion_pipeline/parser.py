"""Hybrid PDF discovery and extraction for insurance policy documents."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")
_OCR_ENGINE = None


def discover_pdfs(root_folder):
    """Recursively find PDFs and extract metadata from their path.

    Expected structure: ``docs/category/provider/policy_type/file.pdf``.
    """
    pdfs = []
    root = Path(root_folder)
    all_pdfs = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".pdf")

    for pdf in all_pdfs:
        relative = pdf.relative_to(root)
        parts = relative.parts
        if len(parts) != 4:
            logger.warning("Skipping PDF with unexpected folder depth %s: %s", len(parts), relative)
            continue
        pdfs.append({
            "path": str(pdf), "category": parts[0], "provider": parts[1],
            "policy_type": parts[2], "document": pdf.name,
        })
    return pdfs


def compute_file_hash(path, chunk_size=65536):
    """Stream-hash a file with MD5, returning None when it cannot be read."""
    hasher = hashlib.md5()
    try:
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
    except OSError:
        logger.exception("Failed to hash %s", path)
        return None
    return hasher.hexdigest()


def _normalize_cell(value):
    """Normalize layout whitespace while retaining empty cells and values."""
    if value is None:
        return ""
    return _WHITESPACE.sub(" ", str(value).replace("\u00a0", " ")).strip()


def _normalize_table(raw_rows, plan_labels=None):
    """Return a rectangular table, preserving blank cells and column positions."""
    rows = [[_normalize_cell(cell) for cell in (row or [])] for row in (raw_rows or [])]
    # Brochures sometimes express the benefit table's plan headings as a
    # merged "PLANS" row, while a nearby rates table carries A/B/C explicitly.
    plan_row = next((i for i, row in enumerate(rows)
                     if row and row[0].strip().casefold() == "plans"), None)
    if plan_row is not None and plan_labels:
        rows.pop(plan_row)
        rows.insert(0, ["Benefit", *[f"Plan {label}" for label in plan_labels]])
    while rows and not any(rows[0]):
        rows.pop(0)
    while rows and not any(rows[-1]):
        rows.pop()
    if not rows:
        return [], []
    width = max(map(len, rows))
    rows = [row + [""] * (width - len(row)) for row in rows]
    # A table's first non-empty row is the best available header candidate.
    headers = rows.pop(0)
    return headers, rows


def _markdown_table(headers, rows):
    """Render a traceable Markdown view without modifying structured cells."""
    if not headers:
        return ""
    esc = lambda value: _normalize_cell(value).replace("|", r"\|").replace("\n", "<br>")
    lines = ["| " + " | ".join(map(esc, headers)) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(esc, row)) + " |" for row in rows)
    return "\n".join(lines)


def _strip_markdown_table_lines(text):
    """Keep pipe-delimited tables out of the separately stored narrative."""
    return "\n".join(line for line in text.splitlines()
                     if not line.lstrip().startswith("|")).strip()


def _page_markdown(document, page_index):
    """Extract one page's narrative and headings with pymupdf4llm."""
    import pymupdf4llm

    result = pymupdf4llm.to_markdown(
        document, pages=[page_index], page_chunks=False, header=False, footer=False,
    )
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, list):
        return "\n".join(str(item) for item in result if item).strip()
    return ""


def _table_title(page, table_bbox):
    """Best-effort title from the closest short text line immediately above a table."""
    if not table_bbox:
        return None
    x0, top, _, _ = table_bbox
    candidates = []
    for word in page.extract_words() or []:
        if word.get("bottom", 0) <= top and word.get("x1", 0) >= x0 - 20:
            candidates.append(word)
    if not candidates:
        return None
    nearest_top = max(word["bottom"] for word in candidates)
    near = [word for word in candidates if nearest_top - word["bottom"] < 3]
    near.sort(key=lambda word: word.get("x0", 0))
    title = _WHITESPACE.sub(" ", " ".join(word["text"] for word in near)).strip(" :-")
    if not title or len(title) > 100:
        return None
    return title


def _extract_tables(page, page_number):
    """Extract positioned tables as structured records; report malformed tables."""
    records = []
    try:
        tables = page.find_tables()
    except Exception:
        logger.exception("Table detection failed on page %s", page_number)
        return records

    detected_tables = list(getattr(tables, "tables", tables))
    extracted = []
    plan_labels = []
    for table in detected_tables:
        try:
            raw = table.extract() or []
            for row in raw:
                cells = [_normalize_cell(cell) for cell in (row or [])]
                labels = [cell.upper() for cell in cells[1:] if cell]
                if labels and labels == ["A", "B", "C"]:
                    plan_labels = labels
            extracted.append((table, raw))
        except Exception:
            logger.exception("Table row extraction failed on page %s", page_number)
            extracted.append((table, []))

    for table_index, (table, raw_rows) in enumerate(extracted, start=1):
        try:
            row_widths_before_normalization = [len(row or []) for row in raw_rows if row]
            if len(set(row_widths_before_normalization)) > 1:
                logger.warning("Inconsistent column counts on page %s table %s: %s",
                               page_number, table_index, row_widths_before_normalization)
            title_row = None
            if raw_rows:
                first_row = [_normalize_cell(cell) for cell in (raw_rows[0] or [])]
                if first_row and first_row[0] and len(first_row[0]) > 35 and not any(first_row[1:]):
                    title_row = first_row[0]
                    raw_rows = raw_rows[1:]
            headers, rows = _normalize_table(raw_rows, plan_labels=plan_labels)
            width = len(headers)
            row_widths = [len(row) for row in rows]
            malformed = (
                not headers or not rows or any(n != width for n in row_widths)
                or len(set(row_widths_before_normalization)) > 1
            )
            if malformed:
                logger.warning(
                    "Malformed/empty table on page %s table %s (header columns=%s, row widths=%s)",
                    page_number, table_index, width, row_widths_before_normalization or row_widths,
                )
            markdown = _markdown_table(headers, rows)
            if not markdown:
                logger.warning("Empty table on page %s table %s", page_number, table_index)
                continue
            title = title_row or _table_title(page, getattr(table, "bbox", None))
            records.append({
                "content_type": "table", "table_index": table_index, "table_title": title,
                "headers": headers, "rows": rows,
                "text": markdown, "table_text": markdown,
            })
            logger.info("Page %s table %s: %s rows x %s columns", page_number,
                        table_index, len(rows), width)
        except Exception:
            logger.exception("Table extraction failed on page %s table %s", page_number, table_index)
    return records


def _ocr_text(page, page_number):
    """Run optional PaddleOCR on a scanned page and return detected text."""
    global _OCR_ENGINE
    if os.getenv("RAG_OCR_ENABLED", "true").strip().lower() not in {"1", "true", "yes", "on"}:
        return ""
    try:
        import pymupdf as fitz
        from paddleocr import PaddleOCR
        import numpy as np
        from PIL import Image

        if _OCR_ENGINE is None:
            language = os.getenv("RAG_OCR_LANGUAGE", "en")
            try:
                _OCR_ENGINE = PaddleOCR(use_textline_orientation=True, lang=language)
            except TypeError:
                # PaddleOCR 2.x compatibility.
                _OCR_ENGINE = PaddleOCR(use_angle_cls=True, lang=language)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        words = []
        if hasattr(_OCR_ENGINE, "predict"):
            result = _OCR_ENGINE.predict(np.asarray(image))
            for page_result in result or []:
                if isinstance(page_result, dict):
                    words.extend(str(word) for word in page_result.get("rec_texts", []) if word)
                elif hasattr(page_result, "get"):
                    words.extend(str(word) for word in page_result.get("rec_texts", []) if word)
        else:
            result = _OCR_ENGINE.ocr(np.asarray(image), cls=True)
            for line in result or []:
                for item in line or []:
                    if len(item) > 1 and item[1]:
                        words.append(str(item[1][0]))
        text = "\n".join(words).strip()
        logger.info("Page %s: PaddleOCR returned %s characters", page_number, len(text))
        return text
    except ImportError:
        logger.error("Page %s requires OCR but PaddleOCR dependencies are not installed", page_number)
    except Exception:
        logger.exception("PaddleOCR failed on page %s", page_number)
    return ""


def extract_text(pdf_info):
    """Extract page-level narrative and structured tables from a PDF.

    Returns records sharing the historical page metadata and ``text`` fields.
    A page can yield one narrative record and multiple table records. Table
    records additionally include ``table_title``, ``headers``, ``rows`` and
    ``table_text``. OCR is attempted only below ``RAG_OCR_MIN_CHARS`` (default 40).
    """
    path = pdf_info["path"]
    try:
        import pymupdf as fitz
        document = fitz.open(path)
    except Exception:
        logger.exception("Failed to open PDF %s", path)
        return []

    file_hash = compute_file_hash(path)
    extracted_at = datetime.now(timezone.utc).isoformat()
    total_pages = document.page_count
    base = {
        "provider": pdf_info["provider"], "policy_type": pdf_info["policy_type"],
        "document": pdf_info["document"], "document_hash": file_hash,
        "total_pages": total_pages, "extracted_at": extracted_at,
    }
    pages = []
    min_chars = max(0, int(os.getenv("RAG_OCR_MIN_CHARS", "40")))

    try:
        import pdfplumber
        plumber_doc = pdfplumber.open(path)
    except Exception:
        logger.exception("Could not initialize pdfplumber for %s; tables unavailable", path)
        plumber_doc = None

    try:
        for page_index in range(total_pages):
            page_number = page_index + 1
            method = "pymupdf4llm"
            try:
                text = _page_markdown(document, page_index)
            except Exception:
                logger.exception("Narrative extraction failed on page %s", page_number)
                text = ""
                method = "pymupdf4llm-error"

            table_records = []
            if plumber_doc is not None:
                try:
                    table_records = _extract_tables(plumber_doc.pages[page_index], page_number)
                except Exception:
                    logger.exception("Table extraction failed on page %s", page_number)

            if table_records:
                text = _strip_markdown_table_lines(text)
            elif any(line.lstrip().startswith("|") for line in text.splitlines()):
                logger.warning("Page %s contains Markdown table rows but pdfplumber found no table; retaining them inline",
                               page_number)

            ocr_used = False
            digital_chars = len(text.strip()) + sum(len(record["text"]) for record in table_records)
            extracted_chars = digital_chars
            if digital_chars < min_chars:
                logger.warning("Page %s has suspiciously little digital text (%s chars)",
                               page_number, digital_chars)
                ocr = _ocr_text(document[page_index], page_number)
                if ocr:
                    text = ocr if not text else f"{text}\n\n{ocr}"
                    extracted_chars += len(ocr)
                    method += "+paddleocr"
                    ocr_used = True
                else:
                    logger.warning("Page %s requires OCR or has no extractable text", page_number)

            logger.info("Page %s: method=%s chars=%s tables=%s OCR=%s",
                        page_number, method, extracted_chars, len(table_records), ocr_used)
            # Return even empty pages so extraction failures remain visible in logs/output.
            pages.append({**base, "page": page_number, "content_type": "narrative", "text": text})
            for table_record in table_records:
                pages.append({**base, "page": page_number, **table_record})
    finally:
        if plumber_doc is not None:
            plumber_doc.close()
        document.close()
    return pages
