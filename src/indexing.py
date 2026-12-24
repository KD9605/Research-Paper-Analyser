import pickle
import re
import time
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from src.embeddings import embed_documents, get_embedding_model_name

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
BM25_DIR = PROJECT_ROOT / "bm25_indexed"

_INDEX_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}


def tokenize(text: str) -> list[str]:
    text = text.lower()
    # Preserve hyphenated identifiers split across lines (e.g., "gpt-4o-\n2024-05-13")
    text = re.sub(r"([a-z0-9])-\s*\n\s*(\d)", r"\1-\2", text)
    # Rejoin prose words split across lines (e.g., "asso-\nciated")
    text = re.sub(r"([a-z])-\s*\n\s*([a-z])", r"\1\2", text)
    return re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text)


def build_indexes(
    chunks: list[dict[str, Any]],
    collection_name: str,
    output_dimensionality: int = 3072,
    rebuild: bool = True,
    upsert_batch_size: int = 100,
) -> dict[str, Any]:
    if not chunks:
        raise ValueError("Cannot build indexes from an empty chunk list.")
    if upsert_batch_size <= 0:
        raise ValueError("upsert_batch_size must be > 0")

    start = time.perf_counter()

    ids = [c["id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected in chunks.")

    texts = [c["text"] for c in chunks]
    metadatas = [
        {
            "source_file": c["source_file"],
            "section_title": c["section_title"],
            "page": c["page"],
            "chunk_index": c["chunk_index"],
        }
        for c in chunks
    ]
    source_files = sorted({c["source_file"] for c in chunks})

    embeddings = embed_documents(
        texts, output_dimensionality=output_dimensionality
    )
    embedding_dim = len(embeddings[0]) if embeddings else 0

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if rebuild:
        existing_names = [
            c.name if hasattr(c, "name") else c for c in client.list_collections()
        ]
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": get_embedding_model_name(),
            "embedding_dim": embedding_dim,
            "source_files": ",".join(source_files),
        },
    )

    if not rebuild and collection.count() > 0:
        existing_dim = (collection.metadata or {}).get("embedding_dim")
        if existing_dim is not None and int(existing_dim) != embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch for '{collection_name}': "
                f"existing={existing_dim}, new={embedding_dim}. Use rebuild=True."
            )

    for i in range(0, len(chunks), upsert_batch_size):
        collection.upsert(
            ids=ids[i : i + upsert_batch_size],
            documents=texts[i : i + upsert_batch_size],
            embeddings=embeddings[i : i + upsert_batch_size],
            metadatas=metadatas[i : i + upsert_batch_size],
        )

    BM25_DIR.mkdir(parents=True, exist_ok=True)
    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_path = BM25_DIR / f"{collection_name}.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": ids, "chunks": chunks}, f)

    _INDEX_CACHE.pop(collection_name, None)

    elapsed = time.perf_counter() - start
    return {
        "collection_name": collection_name,
        "chunk_count": len(chunks),
        "source_files": source_files,
        "embedding_dim": embedding_dim,
        "build_time_sec": round(elapsed, 2),
    }


def load_indexes(
    collection_name: str,
    use_cache: bool = True,
) -> tuple[Any, dict[str, Any]]:
    if use_cache and collection_name in _INDEX_CACHE:
        return _INDEX_CACHE[collection_name]

    bm25_path = BM25_DIR / f"{collection_name}.pkl"
    if not bm25_path.exists():
        raise FileNotFoundError(
            f"BM25 index file not found for collection '{collection_name}': {bm25_path}"
        )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=collection_name)

    with open(bm25_path, "rb") as f:
        bm25_data = pickle.load(f)

    chroma_count = collection.count()
    bm25_count = len(bm25_data.get("chunks", []))
    if chroma_count != bm25_count:
        raise ValueError(
            f"Index mismatch for '{collection_name}': "
            f"ChromaDB has {chroma_count} chunks, BM25 has {bm25_count} chunks. "
            f"Rebuild the index with rebuild=True."
        )

    _INDEX_CACHE[collection_name] = (collection, bm25_data)
    return collection, bm25_data
