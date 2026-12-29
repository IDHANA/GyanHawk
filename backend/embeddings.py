"""Lazy-loaded multilingual embedding service (e5-small / BGE-M3 compatible)."""

from __future__ import annotations

import logging
import threading
from typing import Callable, Protocol

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Minimal protocol implemented by real and test embedders."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _is_e5_model(model_name: str) -> bool:
    """E5 models require 'passage: ' and 'query: ' prefixes for optimal recall."""
    return "e5" in model_name.lower()


class SentenceTransformerEmbedder:
    """Thread-safe lazy wrapper around SentenceTransformers."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._requires_e5_prefix = _is_e5_model(model_name)
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info(
                        "Loading embedding model '%s' on device '%s'...",
                        self.model_name,
                        self.device,
                    )
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name, device=self.device)
                    logger.info("Embedding model '%s' loaded.", self.model_name)
        return self._model

    def warm_up(self) -> None:
        """Eagerly load the embedding model."""
        self._load()

    def make_token_counter(self) -> Callable[[str], int] | None:
        """Return a token counter backed by the loaded model tokenizer if available."""
        if self._model is None:
            return None
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            return None

        def _count(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False, truncation=False))

        return _count

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        inputs = [f"passage: {t}" for t in texts] if self._requires_e5_prefix else list(texts)
        vectors = model.encode(
            inputs,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        query_input = f"query: {text}" if self._requires_e5_prefix else text
        vector = model.encode(
            [query_input],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector[0].tolist()
