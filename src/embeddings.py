import os
import random
import time
from pathlib import Path
from typing import Callable, TypeVar

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

_T = TypeVar("_T")
_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in environment or .env")
        _client = genai.Client(api_key=api_key)
    return _client


def get_embedding_model_name() -> str:
    model_name = os.getenv("EMBEDDING_MODEL_NAME")
    if not model_name:
        raise ValueError("EMBEDDING_MODEL_NAME is not set in environment or .env")
    return model_name


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).upper()
    # Daily quota exhaustion won't clear within backoff window — fail fast.
    if "PERDAY" in msg or "PER DAY" in msg or "DAILY" in msg:
        return False
    return any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "500",
            "502",
            "503",
            "504",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "INTERNAL",
        )
    )


def _call_with_retry(
    fn: Callable[[], _T],
    max_retries: int = 5,
    base_delay: float = 5.0,
    max_delay: float = 60.0,
) -> _T:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** attempt))
            delay += random.uniform(0.0, min(2.0, delay * 0.25))
            print(
                f"Transient API error ({type(exc).__name__}). "
                f"Retrying in {delay:.1f}s ({attempt + 1}/{max_retries})..."
            )
            time.sleep(delay)
    raise RuntimeError("Retry loop exited unexpectedly")


def _normalize(vector: list[float]) -> list[float]:
    arr = np.array(vector, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0 and not np.isclose(norm, 1.0, atol=1e-4):
        return (arr / norm).tolist()
    return arr.tolist()


def embed_documents(
    texts: list[str],
    batch_size: int = 20,
    output_dimensionality: int = 3072,
    sleep_seconds: float = 15.0,
) -> list[list[float]]:
    if not texts:
        return []
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if output_dimensionality <= 0:
        raise ValueError("output_dimensionality must be > 0")

    client = _get_client()
    model_name = get_embedding_model_name()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        # Wrap each text in its own Content so multimodal models (e.g.
        # gemini-embedding-2) embed items separately instead of merging them.
        batch_contents = [
            types.Content(parts=[types.Part.from_text(text=txt)])
            for txt in batch
        ]

        result = _call_with_retry(
            lambda: client.models.embed_content(
                model=model_name,
                contents=batch_contents,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=output_dimensionality,
                ),
            )
        )

        if not result.embeddings or len(result.embeddings) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} embeddings, got "
                f"{len(result.embeddings) if result.embeddings else 0}"
            )

        for emb in result.embeddings:
            all_embeddings.append(_normalize(emb.values))

        if sleep_seconds > 0 and i + batch_size < len(texts):
            time.sleep(sleep_seconds)

    return all_embeddings


def embed_query(
    query: str,
    output_dimensionality: int = 3072,
) -> list[float]:
    if output_dimensionality <= 0:
        raise ValueError("output_dimensionality must be > 0")

    client = _get_client()
    model_name = get_embedding_model_name()

    result = _call_with_retry(
        lambda: client.models.embed_content(
            model=model_name,
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=output_dimensionality,
            ),
        )
    )

    if not result.embeddings:
        raise RuntimeError("Embedding API returned no embeddings for query.")

    return _normalize(result.embeddings[0].values)