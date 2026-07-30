"""
Embedding module for insurance policy chunks.

Wraps the OpenAI embeddings API with batching, retry handling, and
strict index alignment between input texts and returned vectors.
"""

import time

from openai import OpenAI, APIError, RateLimitError, APIConnectionError

from rag.config import OPENAI_API_KEY, EMBEDDING_MODEL

client = OpenAI(api_key=OPENAI_API_KEY)

# OpenAI's embeddings endpoint caps requests at 2048 inputs per call.
MAX_BATCH_SIZE = 2048

MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 1.0


def _embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Call the OpenAI embeddings API for a single batch, with retry
    on transient errors (rate limits, connection issues).

    Args:
        texts (list[str]): Non-empty, stripped text batch (<= MAX_BATCH_SIZE items).

    Returns:
        list[list[float]]: Embedding vectors, in the same order as `texts`.
    """

    backoff = INITIAL_BACKOFF_SECONDS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts
            )

            embeddings = [item.embedding for item in response.data]

            if len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings but received "
                    f"{len(embeddings)}. Aborting rather than risk "
                    f"misaligning embeddings with chunk metadata."
                )

            return embeddings

        except (RateLimitError, APIConnectionError) as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"Embedding call failed (attempt {attempt}/{MAX_RETRIES}): {e}. "
                  f"Retrying in {backoff:.1f}s...")
            time.sleep(backoff)
            backoff *= 2

        except APIError as e:
            raise


def get_embedding(text: str) -> list[float]:
    """
    Generate an embedding for a single piece of text.

    Args:
        text (str): Text to embed.

    Returns:
        list[float]: Embedding vector.
    """

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    return _embed_batch([text.strip()])[0]


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple texts, batching requests to stay
    under the API's per-call input limit and retrying on transient
    failures.

    Raises ValueError if any input text is empty, rather than silently
    dropping it — callers rely on a 1:1 index correspondence between
    `texts` and the returned vectors to re-associate embeddings with
    chunk metadata.

    Args:
        texts (list[str]): List of text chunks. Must all be non-empty.

    Returns:
        list[list[float]]: Embedding vectors, in the same order as `texts`.
    """

    if not texts:
        return []

    cleaned = []
    for i, text in enumerate(texts):
        if not text or not text.strip():
            raise ValueError(
                f"Text at index {i} is empty. Filter empty chunks before "
                f"calling get_embeddings(), since dropping them here would "
                f"break index alignment with chunk metadata."
            )
        cleaned.append(text.strip())

    embeddings = []

    for start in range(0, len(cleaned), MAX_BATCH_SIZE):
        batch = cleaned[start:start + MAX_BATCH_SIZE]
        embeddings.extend(_embed_batch(batch))

    return embeddings