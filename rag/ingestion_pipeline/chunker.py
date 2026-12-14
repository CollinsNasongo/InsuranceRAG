"""Chunking module for extracted insurance policy pages."""

import hashlib
import re
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import BreakpointThresholdType, SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.ingestion_pipeline.embeddings import get_embedding, get_embeddings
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

SECTION_EXCLUSIONS = {
    "q .", "a .","table of contents","page","continued","index"
    }
# regex to catch typical policy headers: "1.1.2 Benefit","Section IV" "Part A - Coverage"
POLICY_HEADER_PATTERN = re.compile(
    r"^("
    r"\d+(\.\d+)*"                      # Match 1, 1.1, 1.1.1
    r"|[A-Z\d]+\."                      # Match A., B., 1.
    r"|section\s+[a-z\d]+"              # Match Section 4, Section IV
    r"|part\s+[a-z\d]+"                 # Match Part A, Part 2
    r"|article\s+[a-z\d]+"              # Match Article 1
    r")\b.*", 
    re.IGNORECASE
)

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

def detect_section(text,current_active_section=None):
    """Updated section heading detector optimized for insurance policies."""
    if not text:
        return current_active_section

    for line in text.splitlines():
        line = line.strip()

        # skip the initial defined sections excluded
        if not line or line.isdigit() or line.lower() in SECTION_EXCLUSIONS:
            continue

        # skip obvious bullet points or list body items
        if line.startswith(('-', '•', '*', '■', '–')):
            continue
        # length and case constraints : section titles are rarely ultra-long sentences
        if len(line) > 80:
            continue

        # pattern matching for explicit policy headers
        is_pattern_match = bool(POLICY_HEADER_PATTERN.match(line))

        # case verification
        is_upper_or_title = line.isupper() or line[0].isupper()

        # if it passes structural rules and looks like a header, return it
        if is_upper_or_title and (is_pattern_match or len(line)<50):
            return line

        break

     
    return current_active_section



def make_chunk_id(document_hash, page, chunk_type, index):
    """Generate a deterministic chunk ID."""
    if document_hash is None:
        print(f"Warning: document_hash is None for page={page}, index={index}.")

    value = f"{document_hash}:{page}:{chunk_type}:{index}"
    return hashlib.sha256(value.encode()).hexdigest()


def chunk_text(page, splitter, section):
    """Chunk page prose using the given splitter."""
    text = clean_text(page["text"])

    if not text:
        return []

    chunks = []

    for idx, piece in enumerate(splitter.split_text(text), start=1):
        piece = piece.strip()

        if not piece:
            continue

        chunks.append({
            "chunk_id": make_chunk_id(page["document_hash"], page["page"], "text", idx),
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


def chunk_document(
    pages,
    method=CHUNKING_METHOD,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    breakpoint_threshold_type: BreakpointThresholdType = SEMANTIC_BREAKPOINT_TYPE,
):
    splitter = build_splitter(
        method=method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        breakpoint_threshold_type=breakpoint_threshold_type,
    )
    chunks = []
    
    # Initialize state variable to track context across page boundaries
    active_section = "Introduction / Unclassified" 

    for page in pages:
        cleaned_page_text = clean_text(page["text"])
        
        # Pass the rolling section state into the detector
        active_section = detect_section(cleaned_page_text, current_active_section=active_section)
        
        chunks.extend(chunk_text(page, splitter, active_section))
        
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