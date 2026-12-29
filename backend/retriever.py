"""Hybrid retrieval combining vector search and BM25 with Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any

from backend.embeddings import Embedder
from backend.models import RetrievalMode, SourceChunk
from backend.store import SessionStore


def reciprocal_rank_fusion(
    vector_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[SourceChunk]:
    """Merge ranked vector and BM25 candidate lists via Reciprocal Rank Fusion.

    RRF score for chunk d: sum(1 / (rrf_k + rank_i(d))) using 1-indexed ranks.
    """
    merged: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = item["chunk_id"]
        entry = merged.setdefault(
            cid,
            {
                "chunk_id": cid,
                "doc_id": item["doc_id"],
                "filename": item["filename"],
                "page": item["page"],
                "text": item["text"],
                "token_count": item["token_count"],
                "rrf_score": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["vector_rank"] = rank
        entry["vector_score"] = round(float(item["vector_score"]), 4)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        entry = merged.setdefault(
            cid,
            {
                "chunk_id": cid,
                "doc_id": item["doc_id"],
                "filename": item["filename"],
                "page": item["page"],
                "text": item["text"],
                "token_count": item["token_count"],
                "rrf_score": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["bm25_rank"] = rank
        entry["bm25_score"] = round(float(item["bm25_score"]), 4)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    # Sort by descending RRF score, then tie-break by best vector similarity
    ranked = sorted(
        merged.values(),
        key=lambda e: (
            e["rrf_score"],
            e["vector_score"] if e["vector_score"] is not None else -1.0,
            e["bm25_score"] if e["bm25_score"] is not None else -1.0,
        ),
        reverse=True,
    )

    return [
        SourceChunk(
            **{
                **entry,
                "rrf_score": round(entry["rrf_score"], 6),
            }
        )
        for entry in ranked[:top_k]
    ]


class HybridRetriever:
    """Executes vector-only or hybrid (vector + BM25 + RRF) retrieval."""

    def __init__(
        self,
        store: SessionStore,
        embedder: Embedder,
        rrf_k: int = 60,
        candidate_pool_k: int = 20,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidate_pool_k = candidate_pool_k

    def retrieve(
        self,
        session_id: str,
        question: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[SourceChunk]:
        pool_k = max(self.candidate_pool_k, top_k)
        query_vec = self.embedder.embed_query(question)
        vector_hits = self.store.query_vectors(
            session_id, query_vec, top_k=pool_k, doc_ids=doc_ids
        )

        if mode == "vector":
            return [
                SourceChunk(
                    chunk_id=item["chunk_id"],
                    doc_id=item["doc_id"],
                    filename=item["filename"],
                    page=item["page"],
                    text=item["text"],
                    token_count=item["token_count"],
                    rrf_score=round(float(item["vector_score"]), 4),
                    vector_rank=rank,
                    vector_score=round(float(item["vector_score"]), 4),
                    bm25_rank=None,
                    bm25_score=None,
                )
                for rank, item in enumerate(vector_hits[:top_k], start=1)
            ]

        bm25_hits = self.store.query_bm25(
            session_id, question, top_k=pool_k, doc_ids=doc_ids
        )
        return reciprocal_rank_fusion(
            vector_results=vector_hits,
            bm25_results=bm25_hits,
            rrf_k=self.rrf_k,
            top_k=top_k,
        )
