"""Unicode-aware tokenizer optimized for Telugu, English, and mixed text.

Standard regex tokenizers using ``\\w+`` split Telugu words at combining vowel
signs (matras), virama (halant), and anusvara because those belong to Unicode
categories ``Mn``/``Mc``. This tokenizer keeps complete Telugu words intact
while also handling English words, acronyms, numbers, and code-switched text.
"""

from __future__ import annotations

import re
import unicodedata

# Matches:
#  1. Telugu script sequences (including digits, matras, virama, ZWJ/ZWNJ)
#  2. ASCII/Latin alphanumeric tokens (preserving internal hyphens/dots in terms
#     like "bge-m3", "http2", "3.14", "c++")
#  3. Any other Unicode letters/numbers (e.g. Hindi/math Greek symbols)
_TOKEN_PATTERN = re.compile(
    r"[\u0C00-\u0C7F][\u0C00-\u0C7F\u200C\u200D]*"
    r"|[A-Za-z0-9]+(?:[._\-/+][A-Za-z0-9]+)*"
    r"|[^\W_]+",
    re.UNICODE,
)

_TELUGU_CHAR_RE = re.compile(r"[\u0C00-\u0C7F]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")

# Lightweight English stopword list so BM25 focuses on content words.
# Telugu stopwords are intentionally kept small to avoid dropping meaningful
# inflected forms or exact study terms.
_ENGLISH_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "to", "from",
        "up", "down", "in", "out", "on", "off", "over", "under", "again",
        "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "shall", "should", "can",
        "could", "may", "might", "must", "of", "as", "this", "that", "these",
        "those", "it", "its", "they", "them", "their", "we", "our", "you",
        "your", "i", "me", "my", "he", "him", "his", "she", "her", "what",
        "which", "who", "whom", "where", "why", "how", "not", "no", "so",
        "than", "too", "very", "just", "also",
    }
)

_TELUGU_STOPWORDS = frozenset(
    {
        "మరియు", "లేదా", "కానీ", "అని", "ఒక", "ఈ", "ఆ", "లో", "కు", "కి",
        "ను", "ని", "తో", "పై", "ద్వారా", "నుండి", "వరకు", "కోసం", "గురించి",
        "ఉంది", "ఉన్నాయి", "ఉంటుంది", "అవుతుంది", "చేస్తుంది", "ఇది", "అది",
        "ఏమిటి", "ఎలా", "ఎందుకు", "ఎక్కడ", "ఎవరు", "ఎప్పుడు", "గారు",
    }
)


def normalize_text(text: str) -> str:
    """Apply Unicode NFC normalization and collapse stray control whitespace."""
    normalized = unicodedata.normalize("NFC", text or "")
    normalized = normalized.replace("\u00A0", " ").replace("\r\n", "\n").replace("\r", "\n")
    return normalized


def tokenize_for_bm25(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize Telugu, English, and mixed-language text for BM25 indexing/search."""
    normalized = normalize_text(text)
    tokens: list[str] = []

    for match in _TOKEN_PATTERN.finditer(normalized):
        tok = match.group(0).strip("\u200C\u200D._-/+")
        if not tok:
            continue

        # Lowercase Latin characters without disturbing Telugu code points
        if _LATIN_CHAR_RE.search(tok):
            tok = tok.lower()

        if remove_stopwords and (tok in _ENGLISH_STOPWORDS or tok in _TELUGU_STOPWORDS):
            continue

        # Drop single ASCII punctuation/chars except single digits or Telugu letters
        if len(tok) == 1 and tok.isascii() and not tok.isdigit():
            continue

        tokens.append(tok)

    return tokens


def count_telugu_chars(text: str) -> int:
    """Return the number of characters in the Telugu Unicode block."""
    return len(_TELUGU_CHAR_RE.findall(text or ""))


def count_latin_chars(text: str) -> int:
    """Return the number of ASCII Latin letters."""
    return len(_LATIN_CHAR_RE.findall(text or ""))


def detect_language(text: str) -> str:
    """Classify a query/text as 'telugu', 'mixed', or 'english'."""
    te_count = count_telugu_chars(text)
    en_count = count_latin_chars(text)
    total = te_count + en_count

    if total == 0:
        return "english"

    te_ratio = te_count / total
    if te_ratio >= 0.70:
        return "telugu"
    if te_ratio >= 0.15:
        return "mixed"

    # Light heuristic for common Romanized Telugu (Tenglish) question markers
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    tenglish_markers = {
        "enti", "emiti", "emit", "emi", "entha", "ela", "enduku", "eppudu",
        "ekkada", "evaru", "gurinchi", "cheppu", "cheppandi", "vivarinchu",
        "vivarinchandi", "ante", "ardham", "udaharana", "teerpu", "unna",
        "undi", "unnayi", "untundi", "avuthundi", "cheyali", "kavali",
        "rayandi", "telugu", "lo", "ni", "ki", "tho", "kosam", "mariyu",
    }
    if len(words & tenglish_markers) >= 2:
        return "mixed"

    return "english"
