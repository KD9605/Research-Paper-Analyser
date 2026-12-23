from typing import Any
import numpy as np

from embeddings import embed_query
from indexing import load_indexes, tokenize

def dense_search(
        collection: Any,
        query: str,
        k: int = 10,
        output_dimensionlaity: int = 3072,
) -> list[dict[str, Any]]: 
    query_vec = embed_query(query, output_dimensionality=output_dimensionlaity)
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=k,
        include=["documents", "metadata", "distances"],
    )

    hits = []
    for idx in range(len(results["ids"][0])):
        hits.append(
            {
                "id": results["ids"][0][idx],
                "text": results["documents"][0][idx],
                "metadata": results["metadatas"][0][idx],
                "score": 1.0 - results["distances"][0][idx],
            }
        )
    return hits

def bm25_search(
        bm25_data: dict[str, Any],
        query: str,
        k: int = 10, 
) -> list[dict[str, Any]]:
    bm25 = bm25_data["bm25"]
    chunks = bm25_data["chunks"]    

    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]

    hits = [] 
    for i in top_indices:
        c = chunks[i]
        hits.append(
            {
                "id": c["id"],
                "text": c["text"],
                "metadata": {
                    "source_file": c["source_file"],
                    "section_title": c["section_title"],
                    "page": c["page"],
                    "chunk_index": c["chunk_index"],
                },
                "score": float(scores[i]),
            }
        )
    return hits

def reciprocal_rank_fusion(
        ranked_lists: list[list[dict[str, Any]]],
        k_rrf: int = 60,
        top_k: int = 5,
) -> list[dict[str, Any]]:
    rrf_scores: dict[str, float] = {}
    doc_store: dict[str, dict[str, Any]] = {}

    for hits in ranked_lists: 
        for rank, item in enumerate(hits, start=1):
            doc_id = item["id"]
            if doc_id not in doc_store:
                doc_store[doc_id] = item
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (k_rrf + rank)

    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    fused = []
    for doc_id in sorted_ids:
        entry = dict(doc_store[doc_id])
        entry["rrf_score"] = rrf_scores[doc_id]
        fused.append(entry)
    return fused

def hybrid_search(
        collection_name: str,
        query: str,
        top_k: int = 5,
        candidate_k: int = 15,
        k_rrf: int = 60,
        output_dimensionlaity: int = 3072,
) -> list[dict[str, Any]]:
    collection, bm25_data = load_indexes(collection_name)

    dense_hits = dense_search(
        collection,
        query,
        k=candidate_k,
        output_dimensionlaity=output_dimensionlaity,
    )
    sparse_hits = bm25_search(bm25_data, query, k=candidate_k)

    return reciprocal_rank_fusion(
        [dense_hits, sparse_hits],
        k_rrf=k_rrf,
        top_k=top_k,
    )