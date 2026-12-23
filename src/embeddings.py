import os, time
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")  
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY") 
)

def _normalize(vector: list[float]) -> list[float]:
    arr = np.array(vector, dtype=np.float32)
    norm = np.linalg.norm(arr)
    return (arr / norm).tolist() if norm > 0 else arr.tolist()

def embed_documents(
    texts: list[str],
    batch_size: int = 50,
    output_dimensionality: int = 3072,
    sleep_seconds: float = 0.0,
) -> list[list[float]]:
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = client.models.embed_content(
            model=EMBEDDING_MODEL_NAME,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=output_dimensionality,
            ),
        )
        for emb in result.embeddings:
            vec = emb.values
            if output_dimensionality != 3072:
                vec = _normalize(vec)
            all_embeddings.append(vec)

        if sleep_seconds > 0 and i + batch_size < len(texts):
            time.sleep(sleep_seconds)

    return all_embeddings

def embed_query(
    query: str,
    output_dimensionality: int = 3072,
) -> list[float]:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL_NAME,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=output_dimensionality,
        ),
    )
    vec = result.embeddings[0].values
    if output_dimensionality != 3072:
        vec = _normalize(vec)
    return vec