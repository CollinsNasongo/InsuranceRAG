"""
LLM interaction module for the insurance policy RAG assistant.
"""

import time
from openai import OpenAI, APIError, RateLimitError, APIConnectionError
from rag.settings.config import CHAT_MODEL, OPENAI_API_KEY
from rag.settings.rag_properties import LLM_MAX_TOKENS, LLM_TEMPERATURE

client = OpenAI(api_key=OPENAI_API_KEY)

MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 1.0

SYSTEM_MESSAGE = (
    "You answer insurance questions using only the supplied context. "
    "You are precise, concise, and never speculate beyond what the "
    "context explicitly states."
)

FALLBACK_ANSWER = (
    "I wasn't able to generate an answer for that question. Please try again."
)


def generate_answer(prompt: str) -> str:
    """
    Generate an answer from the chat model for a fully-built prompt.

    Retries on transient API errors (rate limits, connection issues).
    Non-transient errors (auth, bad request) are raised immediately.

    Args:
        prompt (str): The full prompt built by prompt.build_prompt().

    Returns:
        str: The model's answer, or a fallback message if the model
             returned no usable content.
    """

    backoff = INITIAL_BACKOFF_SECONDS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )

            content = response.choices[0].message.content

            if not content or not content.strip():
                print("Warning: model returned empty content.")
                return FALLBACK_ANSWER

            return content.strip()

        except (RateLimitError, APIConnectionError) as e:
            if attempt == MAX_RETRIES:
                print(f"Failed to generate answer after {MAX_RETRIES} attempts: {e}")
                return FALLBACK_ANSWER

            print(f"Chat completion failed (attempt {attempt}/{MAX_RETRIES}): {e}. "
                  f"Retrying in {backoff:.1f}s...")
            time.sleep(backoff)
            backoff *= 2

        except APIError as e:
            # Non-transient errors (auth, bad request, invalid model) --
            # retrying blindly would just hide a real config problem.
            print(f"Non-retryable API error: {e}")
            raise

    return FALLBACK_ANSWER