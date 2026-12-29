"""PDF discovery and file hashing helpers."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def discover_pdfs(root_folder):
    """Recursively find PDFs and extract metadata from their path.

    Expected structure: ``docs/category/provider/policy_type/plan/file.pdf``.
    """
    pdfs = []
    root = Path(root_folder)
    all_pdfs = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".pdf")

    for pdf in all_pdfs:
        relative = pdf.relative_to(root)
        parts = relative.parts
        if len(parts) < 4:
            logger.warning("Skipping PDF with unexpected folder depth %s: %s", len(parts), relative)
            continue
        metadata = {
            "path": str(pdf), "category": parts[0], "provider": parts[1],
            "policy_type": "/".join(parts[2:-2]) if len(parts) > 4 else parts[2],
            "document": pdf.name,
        }
        if len(parts) > 4:
            metadata["plan"] = parts[-2]
        pdfs.append(metadata)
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


def extract_and_save(pdf_info, output_root=None):
    """Extract a PDF with PaddleOCR-VL and Docling, saving mirrored JSON/Markdown outputs.

    JSON contains the raw PaddleOCR-VL result for each page. Markdown contains
    the corresponding Docling-adapted page output. The output directory mirrors
    the source PDF's path beneath the ``docs`` directory.
    """
    from docling.utils.paddleocr_vl_utils import parse_paddleocr_vl_result
    from paddleocr import PaddleOCRVL

    pdf_path = Path(pdf_info["path"]).resolve()
    if output_root is None:
        output_root = Path(__file__).resolve().parents[2] / "data" / "raw_extracts"
    path_parts = pdf_path.parts
    try:
        docs_index = max(i for i, part in enumerate(path_parts) if part.casefold() == "docs")
    except ValueError as exc:
        raise ValueError(f"PDF path must be inside a docs directory: {pdf_path}") from exc

    plan_dir = Path(output_root) / Path(*path_parts[docs_index + 1:-1])
    json_dir = plan_dir / "paddleocr_vl"
    markdown_dir = plan_dir / "paddleocr_vl_docling"
    json_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_dir / f"{pdf_path.stem}.json"
    markdown_path = markdown_dir / f"{pdf_path.stem}.md"
    page_records_path = markdown_dir / f"{pdf_path.stem}_pages.json"

    ocr_vl = PaddleOCRVL(pipeline_version="v1.6", device="gpu:0", use_queues=False)
    raw_pages = []
    markdown_pages = []
    page_records = []
    import tempfile

    with tempfile.TemporaryDirectory() as temporary_dir:
        for page_number, page_result in enumerate(
            ocr_vl.predict_iter(str(pdf_path), max_pixels=700_000), start=1
        ):
            temporary_json = Path(temporary_dir) / f"page_{page_number}.json"
            page_result.save_to_json(temporary_json)
            raw_pages.append({"page": page_number, "result": json.loads(temporary_json.read_text(encoding="utf-8"))})
            document = parse_paddleocr_vl_result(
                temporary_json.read_text(encoding="utf-8"),
                filename=pdf_path.name,
                page_no=page_number,
            )
            page_text = document.export_to_markdown()
            markdown_pages.append(f"## Page {page_number}\n\n{page_text}")
            page_records.append({"page": page_number, "text": page_text})

    json_path.write_text(json.dumps(raw_pages, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text("\n\n".join(markdown_pages), encoding="utf-8")
    page_records_path.write_text(
        json.dumps({
            "document": pdf_path.stem,
            "total_pages": len(page_records),
            "pages": page_records,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Saved extracted JSON, Markdown, and page records: %s, %s, %s",
        json_path, markdown_path, page_records_path,
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "page_records_path": str(page_records_path),
        "pages": raw_pages,
    }
