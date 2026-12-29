"""Per-session storage combining Chroma vector store, BM25 index, and PDF files."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from backend.chunker import Chunk
from backend.models import DocumentInfo, SourceChunk
from backend.tokenizer import tokenize_for_bm25

logger = logging.getLogger(__name__)

_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9_\-]")


def sanitize_session_id(session_id: str) -> str:
    """Restrict session_id to safe characters to prevent path traversal."""
    cleaned = _SAFE_SESSION_RE.sub("_", (session_id or "default").strip())
    return (cleaned[:64] or "default")


def _collection_name(session_id: str) -> str:
    """Generate a valid, unique Chroma collection name (3-63 chars) for a session."""
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:24]
    return f"teleng_{digest}"


@dataclass
class IndexedChunk:
    """Chunk record kept in memory for BM25 keyword retrieval."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    token_count: int
    bm25_tokens: list[str]


class BM25SessionIndex:
    """Per-session BM25 index with a Telugu-aware Unicode tokenizer."""

    def __init__(self, chunks: list[IndexedChunk]) -> None:
        self.chunks = chunks
        self.corpus_tokens = [c.bm25_tokens for c in chunks]
        # Avoid BM25Okapi division-by-zero when corpus is empty or all docs empty
        self._has_tokens = any(len(toks) > 0 for toks in self.corpus_tokens)
        self._bm25 = BM25Okapi(self.corpus_tokens) if self._has_tokens else None

    def search(self, query: str, top_k: int = 20) -> list[tuple[IndexedChunk, float]]:
        if not self._bm25 or not self.chunks or top_k <= 0:
            return []
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: float(scores[i]), reverse=True
        )
        results: list[tuple[IndexedChunk, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            results.append((self.chunks[idx], score))
            if len(results) >= top_k:
                break
        return results


class SessionStore:
    """Manages isolated document storage, Chroma collections, and BM25 indexes."""

    def __init__(self, data_dir: Path, chroma_client: Any | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.sessions_dir = self.data_dir / "sessions"
        self.chroma_dir = self.data_dir / "chroma"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self._chroma_client = chroma_client
        self._lock = threading.RLock()
        self._bm25_cache: dict[str, BM25SessionIndex] = {}

    def _get_chroma_client(self):
        if self._chroma_client is None:
            import chromadb

            self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        return self._chroma_client

    def _session_dir(self, session_id: str) -> Path:
        safe_id = sanitize_session_id(session_id)
        path = self.sessions_dir / safe_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def uploads_dir(self, session_id: str) -> Path:
        path = self._session_dir(session_id) / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _meta_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "metadata.json"

    def _load_meta(self, session_id: str) -> dict[str, Any]:
        meta_path = self._meta_path(session_id)
        if not meta_path.exists():
            return {"documents": [], "corpus_version": 0, "questions_used": 0}
        try:
            with meta_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            data.setdefault("documents", [])
            data.setdefault("corpus_version", 0)
            data.setdefault("questions_used", 0)
            return data
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read metadata for session %s: %s", session_id, exc)
            return {"documents": [], "corpus_version": 0, "questions_used": 0}

    def _save_meta(self, session_id: str, data: dict[str, Any]) -> None:
        meta_path = self._meta_path(session_id)
        tmp_path = meta_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        tmp_path.replace(meta_path)

    def _get_collection(self, session_id: str):
        client = self._get_chroma_client()
        name = _collection_name(sanitize_session_id(session_id))
        return client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def get_corpus_version(self, session_id: str) -> int:
        with self._lock:
            return int(self._load_meta(session_id).get("corpus_version", 0))

    def get_questions_used(self, session_id: str) -> int:
        with self._lock:
            return int(self._load_meta(session_id).get("questions_used", 0))

    def increment_questions_used(self, session_id: str) -> int:
        with self._lock:
            meta = self._load_meta(session_id)
            meta["questions_used"] = int(meta.get("questions_used", 0)) + 1
            self._save_meta(session_id, meta)
            return meta["questions_used"]

    def list_documents(self, session_id: str) -> list[DocumentInfo]:
        with self._lock:
            meta = self._load_meta(session_id)
            return [DocumentInfo(**doc) for doc in meta["documents"]]

    def save_uploaded_pdf(self, session_id: str, doc_id: str, content: bytes) -> Path:
        pdf_path = self.uploads_dir(session_id) / f"{doc_id}.pdf"
        pdf_path.write_bytes(content)
        return pdf_path

    def add_document(
        self,
        session_id: str,
        doc_id: str,
        filename: str,
        page_count: int,
        size_bytes: int,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        warnings: list[str],
    ) -> DocumentInfo:
        safe_id = sanitize_session_id(session_id)
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match.")

        with self._lock:
            if chunks:
                collection = self._get_collection(safe_id)
                ids = [c.chunk_id for c in chunks]
                texts = [c.text for c in chunks]
                metadatas = [
                    {
                        "doc_id": c.doc_id,
                        "filename": c.filename,
                        "page": int(c.page),
                        "chunk_index": int(c.chunk_index),
                        "token_count": int(c.token_count),
                    }
                    for c in chunks
                ]
                collection.add(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )

            doc_info = DocumentInfo(
                doc_id=doc_id,
                filename=filename,
                session_id=safe_id,
                page_count=page_count,
                chunk_count=len(chunks),
                size_bytes=size_bytes,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                warnings=warnings,
            )

            meta = self._load_meta(safe_id)
            meta["documents"].append(doc_info.model_dump())
            meta["corpus_version"] = int(meta.get("corpus_version", 0)) + 1
            self._save_meta(safe_id, meta)

            # Invalidate BM25 cache so it rebuilds cleanly on next query
            self._bm25_cache.pop(safe_id, None)
            return doc_info

    def delete_document(self, session_id: str, doc_id: str) -> bool:
        safe_id = sanitize_session_id(session_id)
        with self._lock:
            meta = self._load_meta(safe_id)
            docs = meta["documents"]
            remaining = [d for d in docs if d["doc_id"] != doc_id]
            if len(remaining) == len(docs):
                return False

            collection = self._get_collection(safe_id)
            try:
                collection.delete(where={"doc_id": doc_id})
            except Exception as exc:
                logger.warning("Chroma delete warning for doc %s: %s", doc_id, exc)

            pdf_path = self.uploads_dir(safe_id) / f"{doc_id}.pdf"
            if pdf_path.exists():
                pdf_path.unlink()

            meta["documents"] = remaining
            meta["corpus_version"] = int(meta.get("corpus_version", 0)) + 1
            self._save_meta(safe_id, meta)
            self._bm25_cache.pop(safe_id, None)
            return True

    def get_document_info(self, session_id: str, doc_id: str) -> DocumentInfo | None:
        safe_id = sanitize_session_id(session_id)
        with self._lock:
            meta = self._load_meta(safe_id)
            for doc in meta["documents"]:
                if doc["doc_id"] == doc_id:
                    return DocumentInfo(**doc)
        return None

    def get_pdf_path(self, session_id: str, doc_id: str) -> Path | None:
        safe_id = sanitize_session_id(session_id)
        safe_doc = _SAFE_SESSION_RE.sub("", (doc_id or "").strip())
        if not safe_doc:
            return None
        info = self.get_document_info(safe_id, safe_doc)
        if info is None:
            return None
        pdf_path = self.uploads_dir(safe_id) / f"{safe_doc}.pdf"
        return pdf_path if pdf_path.exists() else None

    def get_chunks(
        self,
        session_id: str,
        doc_ids: list[str] | None = None,
        max_chunks: int = 20,
    ) -> list[SourceChunk]:
        safe_id = sanitize_session_id(session_id)
        allowed = set(doc_ids) if doc_ids else None
        with self._lock:
            collection = self._get_collection(safe_id)
            if collection.count() == 0:
                return []
            where_clause = None
            if allowed:
                id_list = sorted(allowed)
                where_clause = (
                    {"doc_id": id_list[0]} if len(id_list) == 1 else {"doc_id": {"$in": id_list}}
                )
            raw = collection.get(where=where_clause, include=["documents", "metadatas"])

        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        items: list[tuple[tuple[str, int, int], SourceChunk]] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            fname = str(meta.get("filename", ""))
            page = int(meta.get("page", 0))
            cidx = int(meta.get("chunk_index", 0))
            items.append(
                (
                    (fname, page, cidx),
                    SourceChunk(
                        chunk_id=str(chunk_id),
                        doc_id=str(meta.get("doc_id", "")),
                        filename=fname,
                        page=page,
                        text=str(text),
                        token_count=int(meta.get("token_count", 0)),
                    ),
                )
            )
        items.sort(key=lambda pair: pair[0])
        return [pair[1] for pair in items[:max_chunks]]

    def query_vectors(
        self,
        session_id: str,
        query_embedding: list[float],
        top_k: int = 20,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        safe_id = sanitize_session_id(session_id)
        allowed = set(doc_ids) if doc_ids else None
        with self._lock:
            collection = self._get_collection(safe_id)
            count = collection.count()
            if count == 0:
                return []

            where_clause = None
            if allowed:
                id_list = sorted(allowed)
                where_clause = (
                    {"doc_id": id_list[0]} if len(id_list) == 1 else {"doc_id": {"$in": id_list}}
                )

            n_results = min(top_k, count)
            raw = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Chroma cosine space returns cosine distance in [0, 2]; convert to similarity
            sim = max(0.0, 1.0 - float(dist))
            results.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": str(meta.get("doc_id", "")),
                    "filename": str(meta.get("filename", "")),
                    "page": int(meta.get("page", 0)),
                    "text": str(text),
                    "token_count": int(meta.get("token_count", 0)),
                    "vector_score": sim,
                }
            )
        return results

    def _get_bm25_index(self, session_id: str) -> BM25SessionIndex:
        safe_id = sanitize_session_id(session_id)
        if safe_id in self._bm25_cache:
            return self._bm25_cache[safe_id]

        collection = self._get_collection(safe_id)
        count = collection.count()
        if count == 0:
            index = BM25SessionIndex([])
            self._bm25_cache[safe_id] = index
            return index

        all_data = collection.get(include=["documents", "metadatas"])
        ids = all_data.get("ids") or []
        docs = all_data.get("documents") or []
        metas = all_data.get("metadatas") or []

        indexed_chunks: list[IndexedChunk] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            text_str = str(text)
            indexed_chunks.append(
                IndexedChunk(
                    chunk_id=str(chunk_id),
                    doc_id=str(meta.get("doc_id", "")),
                    filename=str(meta.get("filename", "")),
                    page=int(meta.get("page", 0)),
                    text=text_str,
                    token_count=int(meta.get("token_count", 0)),
                    bm25_tokens=tokenize_for_bm25(text_str),
                )
            )

        index = BM25SessionIndex(indexed_chunks)
        self._bm25_cache[safe_id] = index
        return index

    def query_bm25(
        self,
        session_id: str,
        query: str,
        top_k: int = 20,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        safe_id = sanitize_session_id(session_id)
        allowed = set(doc_ids) if doc_ids else None
        with self._lock:
            index = self._get_bm25_index(safe_id)
            # Fetch extra candidates when filtering to a subset of documents
            fetch_k = len(index.chunks) if allowed else top_k
            hits = index.search(query, top_k=fetch_k)

        filtered = [
            (chunk, score)
            for chunk, score in hits
            if (allowed is None or chunk.doc_id in allowed)
        ][:top_k]

        return [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "filename": chunk.filename,
                "page": chunk.page,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "bm25_score": float(score),
            }
            for chunk, score in filtered
        ]
