"""Page-scoped, token-aware text chunker for Telugu-English PDFs.

Design constraints from the project plan:
- Target 300 to 500 tokens per chunk (configurable; default 400).
- Overlap ~50 tokens between consecutive chunks on the same page.
- Never cross a page boundary so every citation points to one exact page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from backend.pdf_utils import ExtractedPage
from backend.tokenizer import count_telugu_chars

# Splits on paragraph breaks, English sentence endings, Devanagari/Telugu danda,
# or newlines while keeping punctuation attached.
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+|\n+")


@dataclass(frozen=True)
class Chunk:
    """A single chunk belonging strictly to one document page."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int  # 1-indexed
    chunk_index: int  # 0-indexed within page
    text: str
    token_count: int


def estimate_token_count(text: str) -> int:
    """Estimate multilingual subword tokens without requiring a loaded HF tokenizer.

    Telugu words typically tokenize into more subword pieces than English words
    on multilingual SentencePiece models (like multilingual-e5-small), so Telugu
    characters are weighted higher than ASCII characters.
    """
    if not text or not text.strip():
        return 0

    words = text.split()
    te_chars = count_telugu_chars(text)
    if te_chars == 0:
        # English prose is roughly ~1.3 subword tokens per whitespace word
        return max(1, int(round(len(words) * 1.3)))

    non_te_text = re.sub(r"[\u0C00-\u0C7F]+", " ", text)
    en_words = len(non_te_text.split())
    # Roughly 1 token per ~2.2 Telugu code points in multilingual-e5 SentencePiece
    te_tokens = te_chars / 2.2
    en_tokens = en_words * 1.3
    return max(1, int(round(te_tokens + en_tokens)))


def _split_into_segments(text: str, max_tokens: int, count_fn: Callable[[str], int]) -> list[str]:
    """Split a page into natural paragraph/sentence segments no larger than max_tokens."""
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]
    segments: list[str] = []

    for para in paragraphs:
        if count_fn(para) <= max_tokens:
            segments.append(para)
            continue

        # Paragraph exceeds max_tokens; break into sentences/lines
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for sent in sentences:
            if count_fn(sent) <= max_tokens:
                segments.append(sent)
                continue

            # Extremely long sentence with no punctuation: fall back to word slices
            words = sent.split()
            current_words: list[str] = []
            for word in words:
                candidate = " ".join(current_words + [word])
                if current_words and count_fn(candidate) > max_tokens:
                    segments.append(" ".join(current_words))
                    current_words = [word]
                else:
                    current_words.append(word)
            if current_words:
                segments.append(" ".join(current_words))

    return segments


def _take_overlap_tail(
    segments: list[str], overlap_tokens: int, count_fn: Callable[[str], int]
) -> list[str]:
    """Select trailing segments up to overlap_tokens to seed the next chunk."""
    if overlap_tokens <= 0 or not segments:
        return []

    tail: list[str] = []
    running = 0
    for seg in reversed(segments):
        seg_tokens = count_fn(seg)
        if tail and running + seg_tokens > overlap_tokens:
            break
        tail.insert(0, seg)
        running += seg_tokens
        if running >= overlap_tokens:
            break

    # If a single trailing segment is far larger than overlap_tokens, trim to tail words
    if len(tail) == 1 and count_fn(tail[0]) > int(overlap_tokens * 1.6):
        words = tail[0].split()
        trimmed: list[str] = []
        for word in reversed(words):
            candidate = " ".join([word] + trimmed)
            if trimmed and count_fn(candidate) > overlap_tokens:
                break
            trimmed.insert(0, word)
        return [" ".join(trimmed)] if trimmed else []

    return tail


def chunk_page_text(
    text: str,
    page_number: int,
    doc_id: str,
    filename: str,
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 50,
    token_counter: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Split a single page's text into overlapping chunks strictly within that page."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    if chunk_size_tokens < 50:
        raise ValueError("chunk_size_tokens must be at least 50")
    if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be in [0, chunk_size_tokens)")

    count_fn = token_counter or estimate_token_count

    total_tokens = count_fn(cleaned)
    if total_tokens <= chunk_size_tokens:
        return [
            Chunk(
                chunk_id=f"{doc_id}_p{page_number}_c0",
                doc_id=doc_id,
                filename=filename,
                page=page_number,
                chunk_index=0,
                text=cleaned,
                token_count=total_tokens,
            )
        ]

    segments = _split_into_segments(cleaned, chunk_size_tokens, count_fn)
    chunks: list[Chunk] = []
    current_segs: list[str] = []
    current_tokens = 0
    chunk_idx = 0

    for seg in segments:
        seg_tokens = count_fn(seg)
        if current_segs and current_tokens + seg_tokens > chunk_size_tokens:
            chunk_text = "\n\n".join(current_segs).strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_p{page_number}_c{chunk_idx}",
                    doc_id=doc_id,
                    filename=filename,
                    page=page_number,
                    chunk_index=chunk_idx,
                    text=chunk_text,
                    token_count=count_fn(chunk_text),
                )
            )
            chunk_idx += 1

            # Seed next chunk with trailing overlap from the same page
            overlap_segs = _take_overlap_tail(current_segs, chunk_overlap_tokens, count_fn)
            # Prevent infinite loop if overlap already + new seg exceeds limit
            overlap_text = "\n\n".join(overlap_segs)
            if overlap_segs and count_fn(overlap_text) + seg_tokens > chunk_size_tokens:
                current_segs = []
                current_tokens = 0
            else:
                current_segs = overlap_segs
                current_tokens = count_fn(overlap_text) if overlap_segs else 0

        current_segs.append(seg)
        current_tokens += seg_tokens

    if current_segs:
        chunk_text = "\n\n".join(current_segs).strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_p{page_number}_c{chunk_idx}",
                    doc_id=doc_id,
                    filename=filename,
                    page=page_number,
                    chunk_index=chunk_idx,
                    text=chunk_text,
                    token_count=count_fn(chunk_text),
                )
            )

    return chunks


def chunk_pages(
    pages: list[ExtractedPage],
    doc_id: str,
    filename: str,
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 50,
    token_counter: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Chunk every non-empty page independently so citations never span pages."""
    all_chunks: list[Chunk] = []
    for page in pages:
        if page.is_empty_or_scanned and not page.text.strip():
            continue
        page_chunks = chunk_page_text(
            text=page.text,
            page_number=page.page_number,
            doc_id=doc_id,
            filename=filename,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            token_counter=token_counter,
        )
        all_chunks.extend(page_chunks)
    return all_chunks
