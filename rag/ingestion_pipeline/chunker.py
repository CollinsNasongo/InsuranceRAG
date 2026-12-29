"""Chunking module for extracted insurance policy pages."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import BreakpointThresholdType, SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.utils.embeddings import get_embedding, get_embeddings
from rag.settings.rag_properties import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKING_METHOD,
    SEMANTIC_BREAKPOINT_TYPE,
)

# precompilation to make regex faster for massive documents
NUMBERS_ONLY = re.compile(r"\d+")
MULTIPLE_SPACES = re.compile(r"\s+")
METHOD_RECURSIVE = "recursive"
METHOD_SEMANTIC = "semantic"
VALID_METHODS = {METHOD_RECURSIVE, METHOD_SEMANTIC}

DEFAULT_SECTION = "Introduction / Unclassified"
# Label for a table that opens a page with no heading of its own (and does not
# continue a table from the previous page): brochures put benefit-limit
# tables on pages like this, and inheriting the last heading mislabels them.
HEADLESS_TABLE_SECTION = "Benefits table"

# Headings: parser.py outputs markdown, so headings arrive as "# Title" ... "###### Title".
MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+)$")
# Plain-text fallback for formal policy wordings: "Section 4 ...", "Part A - Coverage".
# Numbered lines ("1. ...", "2.1 ...") are NOT treated as headings: in these
# documents they are almost always list items (conditions, exclusions).
KEYWORD_HEADING = re.compile(
    r"^(section|part|article|schedule|chapter)\s+([\dIVXLC]+|[A-Z])\b.*$",
    re.IGNORECASE,
)

# Markdown/HTML noise removed from heading text.
HTML_TAG = re.compile(r"<[^>]+>")
# "**Plan Summar** **y**" -> "**Plan Summary**" (a word split across bold runs).
SPLIT_BOLD_WORD = re.compile(r"\*\*\s+\*\*(?=[a-z]{1,2}\*\*)")
# "P R E M I U M" -> "PREMIUM" (letter-spaced display text).
SPACED_LETTERS = re.compile(r"\b(?:[A-Za-z] ){2,}[A-Za-z]\b")
EMPHASIS_UNDERSCORE = re.compile(r"(?<!\w)_+|_+(?!\w)")

MAX_HEADING_LENGTH = 120
MIN_HEADING_LETTERS = 3

class _EmbeddingsAdapter(Embeddings):
    """Adapts rag.embeddings to LangChain's Embeddings interface."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return get_embeddings(texts)

    def embed_query(self, text: str) -> list[float]:
        return get_embedding(text)


def build_splitter(
    method=CHUNKING_METHOD,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    breakpoint_threshold_type: BreakpointThresholdType = SEMANTIC_BREAKPOINT_TYPE,
):
    """Build a text splitter exposing .split_text(text)."""
    if method not in VALID_METHODS:
        raise ValueError(
            f"Unknown chunking method '{method}'. Expected one of {sorted(VALID_METHODS)}."
        )

    if method == METHOD_RECURSIVE:
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    return SemanticChunker(
        embeddings=_EmbeddingsAdapter(),
        breakpoint_threshold_type=breakpoint_threshold_type,
    )

def clean_text(text):
    """Normalize whitespace and strip page-number lines."""
    if not text:
        return ""

    text = text.replace("\xa0", " ")
    lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line or NUMBERS_ONLY.fullmatch(line):
            continue

        lines.append(MULTIPLE_SPACES.sub(" ", line))

    return "\n".join(lines)

def clean_heading(text):
    """Strip markdown/HTML formatting from heading text, leaving a readable label."""
    text = text.replace("<br>", " ")
    text = HTML_TAG.sub("", text)
    text = SPLIT_BOLD_WORD.sub("", text)
    text = text.replace("*", "")
    text = EMPHASIS_UNDERSCORE.sub("", text)
    text = SPACED_LETTERS.sub(lambda m: m.group().replace(" ", ""), text)
    text = MULTIPLE_SPACES.sub(" ", text)
    return text.strip(" :.-–")


def detect_section(line):
    """Return the cleaned section title if `line` is a heading, otherwise None.

    A heading is a markdown heading ("## **Exclusions**") or a plain line that
    starts with Section/Part/Article/Schedule/Chapter. Headings that are really
    notes or too short/long to be a title are rejected.
    """
    line = line.strip()

    match = MARKDOWN_HEADING.match(line)
    if match:
        raw = match.group(1)
    elif KEYWORD_HEADING.match(line):
        raw = line
    else:
        return None

    title = clean_heading(raw)

    # "(These are some of the exclusions...)" is a note under a heading, not a heading.
    if title.startswith("("):
        return None
    if len(title) > MAX_HEADING_LENGTH:
        return None
    if sum(ch.isalpha() for ch in title) < MIN_HEADING_LETTERS:
        return None

    return title


def _heading_level(line):
    """Markdown heading depth: "#" -> 1 ... "######" -> 6; plain-text headings -> 1."""
    stripped = line.lstrip()
    level = len(stripped) - len(stripped.lstrip("#"))
    return level or 1


def _is_table_line(line):
    """True for a markdown table row ("|a|b|")."""
    return line.lstrip().startswith("|")


def split_into_sections(text, active_section, previous_page_ended_in_table=False):
    """Split page text at headings into (section, text) segments.

    `active_section` is the section in force at the top of the page (carried
    over from the previous page). Each heading line starts a new segment and
    stays in it, so the chunk text still shows the heading. Consecutive
    headings with no text between them are merged into one segment, labelled
    with the last heading.

    If a heading is directly followed by a deeper one ("### What you get" then
    "##### Welcome Pack"), the label keeps both: "What you get > Welcome Pack".

    If the page opens with a table and the previous page did not end in one,
    the table is new and has no heading: it is labelled HEADLESS_TABLE_SECTION
    instead of inheriting an unrelated heading from the previous page.

    Returns (segments, section_at_end_of_page, page_ends_in_table).
    """
    lines_in = text.splitlines()

    if lines_in and _is_table_line(lines_in[0]) and not previous_page_ended_in_table:
        active_section = HEADLESS_TABLE_SECTION

    segments = []
    lines = []
    has_body = False
    previous_level = None  # level of the last heading in the current run of headings

    for line in lines_in:
        heading = detect_section(line)

        if heading is not None:
            level = _heading_level(line)

            if has_body:
                segments.append((active_section, "\n".join(lines)))
                lines = []
                has_body = False
                previous_level = None

            if previous_level is not None and level > previous_level:
                active_section = f"{active_section} > {heading}"
            else:
                active_section = heading

            previous_level = level
            lines.append(line)
            continue

        lines.append(line)
        has_body = True

    if lines:
        segments.append((active_section, "\n".join(lines)))

    ends_in_table = bool(lines_in) and _is_table_line(lines_in[-1])

    return segments, active_section, ends_in_table


def make_chunk_id(document_hash, page, chunk_type, index):
    """Generate a deterministic chunk ID."""
    if document_hash is None:
        print(f"Warning: document_hash is None for page={page}, index={index}.")

    value = f"{document_hash}:{page}:{chunk_type}:{index}"
    return hashlib.sha256(value.encode()).hexdigest()


def chunk_page(page, splitter, active_section, previous_page_ended_in_table=False,
               chunk_size=CHUNK_SIZE):
    """Chunk one page, labelling each chunk with the section it falls under.

    Returns (chunks, section_at_end_of_page, page_ends_in_table) so the
    caller can carry that state over to the next page.
    """
    if page.get("content_type", "narrative") == "table":
        pieces = _chunk_table(page, chunk_size)
        section = page.get("table_title") or HEADLESS_TABLE_SECTION
        chunks = [_make_chunk(page, piece, section, idx)
                  for idx, piece in enumerate(pieces, start=1) if piece.strip()]
        return chunks, active_section, previous_page_ended_in_table

    text = clean_text(page["text"])

    if not text:
        return [], active_section, previous_page_ended_in_table

    segments, active_section, ends_in_table = split_into_sections(
        text, active_section, previous_page_ended_in_table
    )

    chunks = []
    idx = 0  # numbered across the whole page so chunk IDs stay unique

    for section, segment_text in segments:
        for piece in splitter.split_text(segment_text):
            piece = piece.strip()

            if not piece:
                continue

            idx += 1
            chunks.append(_make_chunk(page, piece, section, idx))

    return chunks, active_section, ends_in_table


def _make_chunk(page, piece, section, idx):
    """Build a chunk record from a page record and one piece of its text."""
    content_type = page.get("content_type", "narrative")
    id_type = f"table-{page.get('table_index', 1)}" if content_type == "table" else "text"
    return {
        "chunk_id": make_chunk_id(page["document_hash"], page["page"], id_type, idx),
        "chunk_type": "table" if content_type == "table" else "text",
        "content_type": content_type,
        "content": piece,
        "section": section,
        "provider": page["provider"],
        "policy_type": page["policy_type"],
        "document": page["document"],
        "document_hash": page["document_hash"],
        "page": page["page"],
        "total_pages": page["total_pages"],
        "extracted_at": page["extracted_at"],
        "table_title": page.get("table_title"),
        "table_index": page.get("table_index"),
        "headers": page.get("headers", []),
    }


def _table_markdown(headers, rows):
    """Render a table chunk, repeating its headings for each row group."""
    def cell(value):
        return str(value or "").replace("|", r"\|").replace("\n", "<br>").strip()

    lines = ["| " + " | ".join(cell(value) for value in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _chunk_table(page, chunk_size):
    """Keep tables intact when possible; split oversized tables at row boundaries."""
    headers = page.get("headers") or []
    rows = page.get("rows") or []
    if not headers:
        text = page.get("table_text") or page.get("text") or ""
        return [text] if text.strip() else []

    title = page.get("table_title")
    prefix = f"Table: {title}\n" if title else ""
    groups = []
    current = []
    for row in rows:
        candidate = _table_markdown(headers, current + [row])
        if current and len(prefix + candidate) > chunk_size:
            groups.append(current)
            current = [row]
        else:
            current.append(row)
    if current or not groups:
        groups.append(current)
    return [prefix + _table_markdown(headers, group) for group in groups]


def _load_page_records(markdown_path):
    """Load original page records from the extraction handoff, never from text splits."""
    source_stem = markdown_path.stem.removesuffix("_paddleocr_vl_docling")
    records_path = markdown_path.with_name(f"{source_stem}_pages.json")

    if records_path.exists():
        payload = json.loads(records_path.read_text(encoding="utf-8"))
        pages = payload.get("pages") if isinstance(payload, dict) else None
        total_pages = payload.get("total_pages") if isinstance(payload, dict) else None
        if not isinstance(pages, list) or not pages:
            raise ValueError(f"Page records are missing or empty: {records_path}")
        if not isinstance(total_pages, int) or total_pages < 1:
            raise ValueError(f"Invalid total_pages in page records: {records_path}")
        return pages, total_pages

    # Older extraction runs saved one DoclingDocument JSON per original PDF page.
    # These records contain page provenance and remain a reliable source of boundaries.
    page_files = []
    pattern = re.compile(
        rf"^{re.escape(source_stem)}_paddleocr_vl_page_(\d+)\.docling\.json$"
    )
    for candidate in markdown_path.parent.glob(f"{source_stem}_paddleocr_vl_page_*.docling.json"):
        match = pattern.match(candidate.name)
        if match:
            page_files.append((int(match.group(1)), candidate))
    page_files.sort(key=lambda item: item[0])
    if page_files:
        page_numbers = [page for page, _ in page_files]
        expected = list(range(1, len(page_files) + 1))
        if page_numbers != expected:
            raise ValueError(
                f"Per-page extraction records are incomplete for {markdown_path}: "
                f"found pages {page_numbers}"
            )
        try:
            from docling_core.types.doc import DoclingDocument
        except ImportError as exc:
            raise RuntimeError(
                "docling-core is required to read the existing per-page extraction JSON"
            ) from exc
        pages = []
        for page_number, page_file in page_files:
            document = DoclingDocument.model_validate_json(
                page_file.read_text(encoding="utf-8")
            )
            pages.append({"page": page_number, "text": document.export_to_markdown()})
        return pages, len(pages)

    raise ValueError(
        f"Cannot recover original PDF page numbers for {markdown_path}: "
        "no page-level extraction records were found. Re-extract this PDF before ingestion."
    )


def _prepare_page_records(pages, total_pages=None, document_hash=None):
    """Validate page-level input and assign one stable hash to the whole document."""
    if not isinstance(pages, list) or not pages:
        return []
    if any(not isinstance(page, dict) or not isinstance(page.get("page"), int) for page in pages):
        raise ValueError("Page-level records must each include an integer original 'page' number.")

    page_numbers = [page["page"] for page in pages]
    if len(set(page_numbers)) != len(page_numbers) or any(page < 1 for page in page_numbers):
        raise ValueError(f"Invalid or duplicate original page numbers: {page_numbers}")
    inferred_total = max(page_numbers)
    total_pages = total_pages or next(
        (page.get("total_pages") for page in pages if page.get("total_pages")),
        inferred_total,
    )
    if not isinstance(total_pages, int) or total_pages < inferred_total:
        raise ValueError(f"Invalid total page count {total_pages} for pages {page_numbers}.")
    if sorted(page_numbers) != list(range(1, total_pages + 1)):
        raise ValueError(
            f"Page records do not cover all original pages 1 through {total_pages}: {page_numbers}"
        )

    pages = sorted(pages, key=lambda page: page["page"])
    if not document_hash:
        content = json.dumps(
            [
                {
                    key: page.get(key)
                    for key in (
                        "page", "text", "content_type", "table_title", "table_text",
                        "headers", "rows",
                    )
                }
                for page in pages
            ],
            sort_keys=True,
            ensure_ascii=False,
        )
        document_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc).isoformat()
    for page in pages:
        page["document_hash"] = document_hash
        page["total_pages"] = total_pages
        page.setdefault("provider", "")
        page.setdefault("policy_type", "")
        page.setdefault("document", "")
        page.setdefault("extracted_at", now)
    return pages


def chunk_document(
    pages,
    method=CHUNKING_METHOD,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    breakpoint_threshold_type: BreakpointThresholdType = SEMANTIC_BREAKPOINT_TYPE,
):
    total_pages = None
    document_hash = None
    if isinstance(pages, (str, Path)):
        markdown_path = Path(pages)
        pages, total_pages = _load_page_records(markdown_path)
        parts = markdown_path.parts
        try:
            extracts_index = max(i for i, part in enumerate(parts) if part.casefold() == "raw_extracts")
            hierarchy = parts[extracts_index + 1:-2]
        except (ValueError, IndexError):
            hierarchy = []
        category = hierarchy[0] if len(hierarchy) > 0 else ""
        provider = hierarchy[1] if len(hierarchy) > 1 else ""
        policy_parts = hierarchy[2:-1] if len(hierarchy) > 3 else hierarchy[2:]
        policy_type = "/".join(policy_parts)
        document = markdown_path.stem.removesuffix("_paddleocr_vl_docling")
        extracted_at = datetime.fromtimestamp(
            markdown_path.stat().st_mtime, tz=timezone.utc
        ).isoformat()
        for page in pages:
            page.update({
                "provider": provider,
                "policy_type": policy_type,
                "document": document,
                "extracted_at": extracted_at,
            })

    pages = _prepare_page_records(pages, total_pages=total_pages, document_hash=document_hash)

    splitter = build_splitter(
        method=method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        breakpoint_threshold_type=breakpoint_threshold_type,
    )
    chunks = []

    # The section carries across pages: a page that does not start with a
    # heading continues the section the previous page ended in.
    active_section = DEFAULT_SECTION
    in_table = False

    for page in pages:
        page_chunks, active_section, in_table = chunk_page(
            page, splitter, active_section, in_table, chunk_size=chunk_size
        )
        chunks.extend(page_chunks)

    return chunks


def chunk_documents(
    documents,
    method=CHUNKING_METHOD,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    breakpoint_threshold_type: BreakpointThresholdType = SEMANTIC_BREAKPOINT_TYPE,
):
    """Chunk multiple documents."""
    all_chunks = []
# 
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
