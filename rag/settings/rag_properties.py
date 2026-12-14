"""Loads the tunable RAG pipeline settings from rag_properties.json.

Edit rag_properties.json (next to this file) to change how the pipeline
behaves. This module reads it once at import, checks every value, and exposes
the settings as constants so the rest of the code can import them.

Settings
--------
ingestion (re-ingest with reset_db=True after changing):
    chunking_method          "semantic": split where the topic changes
                             (embeds every sentence, so costs more).
                             "recursive": split by character count.
    chunk_size               Recursive only. Max characters per chunk.
    chunk_overlap            Recursive only. Characters repeated between
                             neighbouring chunks; must be less than chunk_size.
    semantic_breakpoint_type Semantic only. How a topic change is detected:
                             "percentile", "standard_deviation",
                             "interquartile" or "gradient".

retrieval (takes effect on the next question):
    top_k                    Chunks fetched from the vector database per question.
    max_relevant_distance    Cosine distance cut-off, 0 (same meaning) to 2.
                             Chunks further away are dropped. Lower = stricter;
                             raise it if relevant answers come back "not found".

generation (takes effect on the next question):
    temperature              0 = same answer every time; up to 2 = more varied.
    max_tokens               Upper limit on answer length (and cost).

Keys starting with "_" are treated as notes and ignored. Any other unknown key
is an error, so a typo such as "top-k" is caught instead of silently ignored.
"""

import json
from pathlib import Path
from typing import Literal, NoReturn, cast

PROPERTIES_FILE = Path(__file__).with_name("rag_properties.json")

ChunkingMethod = Literal["semantic", "recursive"]
BreakpointType = Literal["percentile", "standard_deviation", "interquartile", "gradient"]

_CHUNKING_METHODS = {"semantic", "recursive"}
_BREAKPOINT_TYPES = {"percentile", "standard_deviation", "interquartile", "gradient"}

# Expected keys per section, with the JSON types each may hold.
_SCHEMA: dict[str, dict[str, tuple[type, ...]]] = {
    "ingestion": {
        "chunking_method": (str,),
        "chunk_size": (int,),
        "chunk_overlap": (int,),
        "semantic_breakpoint_type": (str,),
    },
    "retrieval": {
        "top_k": (int,),
        "max_relevant_distance": (int, float),
    },
    "generation": {
        "temperature": (int, float),
        "max_tokens": (int,),
    },
}


class RagPropertiesError(ValueError):
    """Raised when rag_properties.json is missing, malformed or has bad values."""


def _fail(message: str) -> NoReturn:
    raise RagPropertiesError(f"{PROPERTIES_FILE.name}: {message}")


def _load(path: Path) -> dict:
    """Read the JSON file and check its structure and value types."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _fail(f"file not found at {path}")
    except json.JSONDecodeError as e:
        _fail(f"invalid JSON on line {e.lineno}, column {e.colno}: {e.msg}")

    if not isinstance(data, dict):
        _fail("top level must be a JSON object")

    for section in data:
        if not section.startswith("_") and section not in _SCHEMA:
            _fail(f"unknown section '{section}'. Expected: {', '.join(_SCHEMA)}")

    for section, fields in _SCHEMA.items():
        values = data.get(section)
        if not isinstance(values, dict):
            _fail(f"missing section '{section}'")

        for key in values:
            if not key.startswith("_") and key not in fields:
                _fail(f"unknown setting '{section}.{key}'. Expected: {', '.join(fields)}")

        for key, types in fields.items():
            if key not in values:
                _fail(f"missing setting '{section}.{key}'")
            value = values[key]
            # bool is a subclass of int in Python; reject true/false for numbers.
            if isinstance(value, bool) or not isinstance(value, types):
                expected = " or ".join(t.__name__ for t in types)
                _fail(f"'{section}.{key}' must be {expected}, got {value!r}")

    return data


def _check_range(name: str, value, low, high=None):
    if value < low or (high is not None and value > high):
        bound = f"between {low} and {high}" if high is not None else f"at least {low}"
        _fail(f"'{name}' must be {bound}, got {value}")


_data = _load(PROPERTIES_FILE)
_ingestion = _data["ingestion"]
_retrieval = _data["retrieval"]
_generation = _data["generation"]

if _ingestion["chunking_method"] not in _CHUNKING_METHODS:
    _fail(f"'ingestion.chunking_method' must be one of {sorted(_CHUNKING_METHODS)}")
if _ingestion["semantic_breakpoint_type"] not in _BREAKPOINT_TYPES:
    _fail(f"'ingestion.semantic_breakpoint_type' must be one of {sorted(_BREAKPOINT_TYPES)}")

_check_range("ingestion.chunk_size", _ingestion["chunk_size"], 1)
_check_range("ingestion.chunk_overlap", _ingestion["chunk_overlap"], 0)
if _ingestion["chunk_overlap"] >= _ingestion["chunk_size"]:
    _fail("'ingestion.chunk_overlap' must be less than 'ingestion.chunk_size'")

_check_range("retrieval.top_k", _retrieval["top_k"], 1)
_check_range("retrieval.max_relevant_distance", _retrieval["max_relevant_distance"], 0, 2)
_check_range("generation.temperature", _generation["temperature"], 0, 2)
_check_range("generation.max_tokens", _generation["max_tokens"], 1)


# --- Public settings (imported by the pipeline modules) ---

# Ingestion
CHUNKING_METHOD = cast(ChunkingMethod, _ingestion["chunking_method"])
CHUNK_SIZE: int = _ingestion["chunk_size"]
CHUNK_OVERLAP: int = _ingestion["chunk_overlap"]
SEMANTIC_BREAKPOINT_TYPE = cast(BreakpointType, _ingestion["semantic_breakpoint_type"])

# Retrieval
TOP_K: int = _retrieval["top_k"]
MAX_RELEVANT_DISTANCE = float(_retrieval["max_relevant_distance"])

# Generation
LLM_TEMPERATURE = float(_generation["temperature"])
LLM_MAX_TOKENS: int = _generation["max_tokens"]
