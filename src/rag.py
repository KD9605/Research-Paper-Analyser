import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.genai import types

from src.embeddings import _call_with_retry, _get_client
from src.retrieval import hybrid_search

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SYSTEM_INSTRUCTION = """You are a precise research paper assistant.
Answer the user's question using ONLY the provided context chunks.
Rules:
1. Every factual claim must cite its source inline as [source_file | p.page | section_title].
2. If the provided context does not contain enough information to answer the question, state clearly that the answer is not found in the provided papers. Do not guess or use outside knowledge.
3. Keep the answer concise, technical, and well-structured."""


def get_generation_model() -> str:
    return os.getenv("GENERATION_MODEL_NAME", "gemini-2.5-flash")


def format_context(chunks: list[dict[str, Any]]) -> str:
    formatted = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata") or {}
        source_file = meta.get("source_file", "unknown")
        page = meta.get("page", "?")
        section_title = meta.get("section_title", "Body")
        header = (
            f"[Chunk {i}] Source: {source_file} | "
            f"Page: {page} | Section: {section_title}"
        )
        formatted.append(f"{header}\n{chunk.get('text', '')}")
    return "\n\n---\n\n".join(formatted)


def generate_answer(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    model: str | None = None,
) -> str:
    if not retrieved_chunks:
        return "Not found in the provided papers."

    target_model = model or get_generation_model()
    client = _get_client()
    context_block = format_context(retrieved_chunks)
    prompt = f"""Context:
{context_block}

Question: {query}"""

    response = _call_with_retry(
        lambda: client.models.generate_content(
            model=target_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,
            ),
        )
    )
    if not response.text:
        raise RuntimeError("Generation model returned an empty response.")
    return response.text


def ask(
    collection_name: str,
    query: str,
    top_k: int = 5,
    candidate_k: int = 15,
    k_rrf: int = 60,
    output_dimensionality: int = 3072,
) -> dict[str, Any]:
    chunks = hybrid_search(
        collection_name=collection_name,
        query=query,
        top_k=top_k,
        candidate_k=candidate_k,
        k_rrf=k_rrf,
        output_dimensionality=output_dimensionality,
    )
    answer = generate_answer(query, chunks)
    return {
        "query": query,
        "answer": answer,
        "sources": chunks,
    }