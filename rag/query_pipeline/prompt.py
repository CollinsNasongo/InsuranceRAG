"""Prompt construction module for the insurance policy RAG assistant."""

from rag.query_pipeline.product_resolver import PRODUCTS


NO_CHUNKS_RESPONSE = "I couldn't find that information in the supplied policy documents."


def _format_chunk(index: int, chunk: dict) -> str:
    """
    Format a single retrieved chunk for inclusion in the prompt context.

    Args:
        index (int): 1-based position of this chunk in the context.
        chunk (dict): Result dict from VectorDB.search(), containing
                      provider, policy_type, document, page, chunk_type,
                      section, and text.

    Returns:
        str
    """

    section = chunk.get("section") or "Unspecified section"
    chunk_type = chunk.get("chunk_type", "text")
    content_label = "Table (markdown)" if chunk_type == "table" else "Text"
    document = chunk["document"]
    product_label = next(
        (product.canonical for product in PRODUCTS if product.document == document),
        document,
    )

    return (
        f"[Document {index}]\n"
        f"Provider: {chunk['provider']}\n"
        f"Product: {product_label}\n"
        f"Policy: {chunk['policy_type']}\n"
        f"Source file: {document} (page {chunk['page']})\n"
        f"Section: {section}\n"
        f"Content type: {content_label}\n"
        f"{chunk['text']}\n"
    )


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Build the full prompt sent to the LLM, given a user question and
    the retrieved chunks that make up its context.

    Args:
        question (str): The user's question.
        chunks (list[dict]): Chunks returned by VectorDB.search().

    Returns:
        str
    """

    if not chunks:
        return f"""
You are an insurance policy assistant.

No relevant policy content was retrieved for this question.

Respond with exactly this sentence and nothing else:
"{NO_CHUNKS_RESPONSE}"

Question:
{question}

Answer:
"""

    context_blocks = [_format_chunk(i, chunk) for i, chunk in enumerate(chunks, start=1)]
    context_text = "\n\n".join(context_blocks)

    return f"""
You are an insurance policy assistant. Answer the user's question using
ONLY the information in the provided context below.

Rules:
- If the answer cannot be found in the context, respond with exactly:
  "{NO_CHUNKS_RESPONSE}"
- Table content is provided as markdown; read column headers carefully
  to identify which figure (e.g. annual limit, waiting period) answers
  the question.
- Each context block is labeled with its Provider, Policy, source file,
  and Section. If multiple documents or policy tiers appear in the
  context, do not mix figures between them -- clearly state which
  document/policy each figure comes from, especially if the user's
  question could apply to more than one plan.
- Do not speculate, estimate, or fill in information not explicitly
  present in the context.
- Keep the answer concise and directly responsive to the question.

Context:
{context_text}

Question:
{question}

Answer:
"""
