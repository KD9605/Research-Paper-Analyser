import os
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

from retrieval import hybrid_search

load_dotenv()

GENERATION_MODEL = "gemini-2.5-flash"
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SYSTEM_INSTRUCTION = """You are a precise research paper assistant.
Answer the user's question using ONLY the provided context chunks.
Rules:
1. Every factual claim must cite its source inline as [source_file | p.page | section_title].
2. If the provided context does not contain enough information to answer the question, state clearly that the answer is not found in the provided papers. Do not guess or use outside knowledge.
3. Keep the answer concise, technical, and well-structured."""


def format_context(chunks: list[dict[str, Any]]) -> str:
    formatted = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        header = (
            f"[Chunk {i}] Source: {meta['source_file']} | "
            f"Page: {meta['page']} | Section: {meta['section_title']}"
        )
        formatted.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(formatted)


def generate_answer(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    model: str = GENERATION_MODEL,
) -> str:
    context_block = format_context(retrieved_chunks)
    prompt = f"""Context:
{context_block}

Question: {query}"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )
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