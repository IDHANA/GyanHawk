"""Thread-safe TTL + LRU response cache to reduce LLM API cost and latency."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any


class ResponseCache:
    """In-memory LRU cache with TTL and corpus-version scoping."""

    def __init__(self, max_size: int = 256, ttl_seconds: int = 3600) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, int, str, str, str, int], tuple[float, dict[str, Any]]] = (
            OrderedDict()
        )

    @staticmethod
    def _normalize_question(question: str) -> str:
        return " ".join((question or "").strip().lower().split())

    def _make_key(
        self,
        session_id: str,
        corpus_version: int,
        retrieval_mode: str,
        answer_language: str,
        question: str,
        top_k: int,
    ) -> tuple[str, int, str, str, str, int]:
        return (
            session_id,
            corpus_version,
            retrieval_mode,
            (answer_language or "auto").strip().lower(),
            self._normalize_question(question),
            top_k,
        )

    def get(
        self,
        session_id: str,
        corpus_version: int,
        retrieval_mode: str,
        question: str,
        top_k: int,
        answer_language: str = "auto",
    ) -> dict[str, Any] | None:
        key = self._make_key(
            session_id, corpus_version, retrieval_mode, answer_language, question, top_k
        )
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, payload = entry
            if expires_at <= now:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return dict(payload)

    def set(
        self,
        session_id: str,
        corpus_version: int,
        retrieval_mode: str,
        question: str,
        top_k: int,
        payload: dict[str, Any],
        answer_language: str = "auto",
    ) -> None:
        if self.max_size <= 0 or self.ttl_seconds <= 0:
            return
        key = self._make_key(
            session_id, corpus_version, retrieval_mode, answer_language, question, top_k
        )
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, dict(payload))
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def invalidate_session(self, session_id: str) -> None:
        with self._lock:
            stale = [k for k in self._store if k[0] == session_id]
            for key in stale:
                del self._store[key]
