from typing import Any

import numpy as np

from src.embeddings import embed_query
from src.indexing import load_indexes, tokenize


def dense_search(
    collection: Any,
    query: str,
    k: int = 10,
    output_dimensionality: int = 3072,
    query_vec: list[float] | None = None,
) -> list[dict[str, Any]]:
    if k <= 0:
        return []
    count = collection.count()
    if count == 0:
        return []

    if query_vec is None:
        query_vec = embed_query(query, output_dimensionality=output_dimensionality)

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(k, count),
        include=["documents", "metadatas", "distances"],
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
    if k <= 0:
        return []

    bm25 = bm25_data["bm25"]
    chunks = bm25_data["chunks"]
    if not chunks:
        return []

    tokenized_query = tokenize(query)
    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]

    hits = []
    for i in top_indices:
        score = float(scores[i])
        if score <= 0.0:
            break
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
                "score": score,
            }
        )
    return hits


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k_rrf: int = 60,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if k_rrf <= 0:
        raise ValueError("k_rrf must be > 0")
    if top_k <= 0:
        return []

    rrf_scores: dict[str, float] = {}
    doc_store: dict[str, dict[str, Any]] = {}
    ranks_by_doc: dict[str, dict[int, int]] = {}
    scores_by_doc: dict[str, dict[int, float]] = {}

    for list_idx, hits in enumerate(ranked_lists):
        seen_in_list: set[str] = set()
        for rank, item in enumerate(hits, start=1):
            doc_id = item["id"]
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)

            if doc_id not in doc_store:
                doc_store[doc_id] = item
                rrf_scores[doc_id] = 0.0
                ranks_by_doc[doc_id] = {}
                scores_by_doc[doc_id] = {}

            rrf_scores[doc_id] += 1.0 / (k_rrf + rank)
            ranks_by_doc[doc_id][list_idx] = rank
            scores_by_doc[doc_id][list_idx] = float(item["score"])

    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    fused = []
    for doc_id in sorted_ids:
        entry = dict(doc_store[doc_id])
        entry["rrf_score"] = rrf_scores[doc_id]
        entry["ranks"] = ranks_by_doc[doc_id]
        entry["component_scores"] = scores_by_doc[doc_id]
        fused.append(entry)
    return fused


def hybrid_search(
    collection_name: str,
    query: str,
    top_k: int = 5,
    candidate_k: int = 15,
    k_rrf: int = 60,
    output_dimensionality: int = 3072,
    collection: Any | None = None,
    bm25_data: dict[str, Any] | None = None,
    query_vec: list[float] | None = None,
) -> list[dict[str, Any]]:
    if collection is None or bm25_data is None:
        loaded_col, loaded_bm25 = load_indexes(collection_name)
        collection = collection if collection is not None else loaded_col
        bm25_data = bm25_data if bm25_data is not None else loaded_bm25

    dense_hits = dense_search(
        collection,
        query,
        k=candidate_k,
        output_dimensionality=output_dimensionality,
        query_vec=query_vec,
    )
    sparse_hits = bm25_search(bm25_data, query, k=candidate_k)

    return reciprocal_rank_fusion(
        [dense_hits, sparse_hits],
        k_rrf=k_rrf,
        top_k=top_k,
    )