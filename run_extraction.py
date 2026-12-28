"""Run the selected OCR extraction approach and save mirrored raw extracts."""

from pathlib import Path

from rag.extraction_pipeline.parser import discover_pdfs, extract_and_save


project_root = Path(__file__).resolve().parent
pdfs = discover_pdfs(project_root / "docs")
if not pdfs:
    raise FileNotFoundError("No PDFs found under docs/")

for pdf_info in pdfs:
    saved = extract_and_save(pdf_info)
    print(f"Saved JSON: {saved['json_path']}")
    print(f"Saved Markdown: {saved['markdown_path']}")
