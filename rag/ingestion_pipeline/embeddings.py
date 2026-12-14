"""Embedding module for insurance policy chunks."""

import time

from openai import OpenAI, APIError, RateLimitError, APIConnectionError

from rag.settings.config import OPENAI_API_KEY, EMBEDDING_MODEL

client = OpenAI(api_key=OPENAI_API_KEY)

MAX_BATCH_SIZE = 2048
MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 1.0


def _validate_and_clean(texts: list[str]) -> list[str]:
    """Strip texts and raise error if any are empty."""
    cleaned = []

    for i, text in enumerate(texts):
        if not text or not text.strip():
            raise ValueError(f"Text at index {i} is empty.")
        cleaned.append(text.strip())

    return cleaned


def _embed_batch(texts: list[str]) -> list[list[float]]:
    """Call the embeddings API for one batch, with retry on transient errors."""
    backoff = INITIAL_BACKOFF_SECONDS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
            embeddings = [item.embedding for item in response.data]

            if len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings but received {len(embeddings)}."
                )

            return embeddings

        except (RateLimitError, APIConnectionError) as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"Embedding call failed (attempt {attempt}/{MAX_RETRIES}): {e}. "
                  f"Retrying in {backoff:.1f}s...")
            time.sleep(backoff)
            backoff *= 2

        except APIError:
            raise

    # Unreachable: the last attempt either returns or raises. Keeps type checkers happy.
    raise RuntimeError("Embedding retries exhausted.")


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for multiple texts, batched and retried."""
    if not texts:
        return []

    cleaned = _validate_and_clean(texts)
    embeddings = []

    for start in range(0, len(cleaned), MAX_BATCH_SIZE):
        batch = cleaned[start:start + MAX_BATCH_SIZE]
        embeddings.extend(_embed_batch(batch))

    return embeddings


def get_embedding(text: str) -> list[float]:
    """Generate an embedding for a single piece of text."""
    return get_embeddings([text])[0]