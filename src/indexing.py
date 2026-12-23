import re, time, pickle
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from embeddings import embed_documents

CHROMA_DIR = Path("./chroma_db")    
BM25_DIR = Path("./bm25_indexed")

def tokenize(text: str) -> list[str]:
    text = text.lower()
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text)

def build_indexes(
    chunks: list[dict[str, Any]],
    collection_name: str,
    output_dimensionlaity: int = 3072,
) -> dict[str, Any]:
    start = time.perf_counter()

    ids = [c["id"] for c in chunks]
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

    embeddings = embed_documents(
        texts, output_dimensionality=output_dimensionlaity
    )

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    BM25_DIR.mkdir(parents=True, exist_ok=True)
    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_path = BM25_DIR / f"{collection_name}.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": ids, "chunks": chunks}, f)

    elapsed = time.perf_counter - start
    return {
        "collection_name": collection_name,
        "chunk_count": len(chunks),
        "embedding_dim": len(embeddings[0]) if embeddings else 0,
        "build_time_sec": round(elapsed, 2),
    }

def load_indexes(collection_name: str) -> tuple[Any, dict[str,Any]]:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=collection_name)

    bm25_path = BM25_DIR / f"{collection_name}.pkl" 
    with open(bm25_path, "rb") as f:
        bm25_data = pickle.load(f)

    return collection, bm25_data
