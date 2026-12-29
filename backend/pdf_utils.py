"""PDF text extraction using PyMuPDF with Telugu quality diagnostics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from backend.models import PageQualityReport
from backend.tokenizer import count_telugu_chars, normalize_text

# Common signs that a PDF's Telugu font encoding is broken (non-Unicode legacy font
# or missing ToUnicode CMap) rather than clean extractable text.
_REPLACEMENT_CHAR = "\ufffd"
_PUA_RE = re.compile(r"[\uE000-\uF8FF]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Chrome/Word Telugu PDFs occasionally emit duplicate identical vowel matras
# or insert a soft line break right after a Telugu virama (halant U+0C4D).
_DUP_TELUGU_MATRA_RE = re.compile(r"([\u0C02\u0C03\u0C3E-\u0C4C\u0C55\u0C56])\1+")
_TELUGU_VIRAMA_BREAK_RE = re.compile(r"(\u0C4D)\s*\n\s*(?=[\u0C00-\u0C7F])")


@dataclass
class ExtractedPage:
    """Extracted and cleaned text for a single 1-indexed PDF page."""

    page_number: int  # 1-indexed
    text: str
    char_count: int
    telugu_char_count: int
    is_empty_or_scanned: bool
    is_garbled: bool


@dataclass
class ExtractedPDF:
    """Full extraction output plus quality diagnostics."""

    pages: list[ExtractedPage]
    quality: PageQualityReport


def _clean_page_text(raw: str) -> str:
    """Normalize text while preserving paragraph breaks and Telugu script."""
    text = normalize_text(raw)
    text = _CONTROL_RE.sub("", text)
    # Remove soft hyphens that split English words across lines
    text = text.replace("-\n", "")
    # Rejoin Telugu conjuncts split across a line right after virama (halant)
    text = _TELUGU_VIRAMA_BREAK_RE.sub(r"\1", text)
    # Collapse duplicate identical Telugu combining vowel signs from PDF shaping
    text = _DUP_TELUGU_MATRA_RE.sub(r"\1", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def _detect_garbled(raw_text: str, cleaned_text: str) -> bool:
    """Heuristically detect broken font mappings or garbled Telugu extraction."""
    if not cleaned_text:
        return False

    total = len(raw_text)
    if total == 0:
        return False

    replacement_count = raw_text.count(_REPLACEMENT_CHAR)
    pua_count = len(_PUA_RE.findall(raw_text))
    control_count = len(_CONTROL_RE.findall(raw_text))

    # High ratio of replacement characters, Private Use Area glyphs, or control bytes
    bad_ratio = (replacement_count + pua_count + control_count) / total
    if bad_ratio >= 0.03:
        return True

    # Catch broken ToUnicode CMaps where Telugu glyphs get mapped to stray
    # unrelated scripts (e.g., Arabic/Syriac/NKo/Samaritan U+0600..U+08FF)
    te_count = count_telugu_chars(cleaned_text)
    if te_count >= 20:
        stray_script = sum(1 for ch in cleaned_text if 0x0600 <= ord(ch) <= 0x08FF)
        if stray_script >= 10 and (stray_script / (te_count + stray_script)) >= 0.05:
            return True

    # Suspicious isolated gibberish symbol clusters (common in legacy Anu/Gautami maps)
    non_space = [ch for ch in cleaned_text if not ch.isspace()]
    if len(non_space) >= 40:
        weird_chars = sum(
            1
            for ch in non_space
            if (
                ord(ch) in range(0x0080, 0x00BF)
                or ch in {"¤", "¦", "§", "¨", "¬", "¶", "¸", "»", "¼", "½", "¾", "¿"}
            )
        )
        if weird_chars / len(non_space) >= 0.08:
            return True

    return False


def extract_pdf_pages(pdf_path: Path | str) -> ExtractedPDF:
    """Extract text page by page from a PDF and flag empty/garbled pages."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        doc = fitz.open(str(path))
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError(
            "Could not read PDF: the file appears corrupted or invalid."
        ) from exc
    try:
        if doc.is_encrypted:
            raise ValueError("This PDF is password-protected. Please upload an unlocked PDF.")

        pages: list[ExtractedPage] = []
        empty_pages: list[int] = []
        garbled_pages: list[int] = []
        total_telugu_chars = 0

        for idx in range(len(doc)):
            page = doc[idx]
            page_num = idx + 1
            # Do NOT pass sort=True: it disrupts Indic combining marks/matras in Telugu PDFs.
            raw = page.get_text("text") or ""
            cleaned = _clean_page_text(raw)
            char_count = len(cleaned)
            te_count = count_telugu_chars(cleaned)
            total_telugu_chars += te_count

            is_empty = char_count < 20
            is_garbled = _detect_garbled(raw, cleaned)

            if is_empty:
                empty_pages.append(page_num)
            if is_garbled:
                garbled_pages.append(page_num)

            pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=cleaned,
                    char_count=char_count,
                    telugu_char_count=te_count,
                    is_empty_or_scanned=is_empty,
                    is_garbled=is_garbled,
                )
            )
    finally:
        doc.close()

    total_pages = len(pages)
    pages_with_text = total_pages - len(empty_pages)
    warnings: list[str] = []

    if total_pages == 0:
        warnings.append("PDF has 0 pages.")
    elif pages_with_text == 0:
        warnings.append(
            "No extractable text found. This appears to be a scanned or image-only PDF. "
            "OCR (e.g., Tesseract with Telugu data) is planned for a later version."
        )
    elif empty_pages:
        sample = ", ".join(str(p) for p in empty_pages[:8])
        suffix = "..." if len(empty_pages) > 8 else ""
        warnings.append(
            f"{len(empty_pages)} page(s) had little or no text (pages: {sample}{suffix}). "
            "They may be scanned images or diagrams."
        )

    if garbled_pages:
        sample = ", ".join(str(p) for p in garbled_pages[:8])
        suffix = "..." if len(garbled_pages) > 8 else ""
        warnings.append(
            f"Possible garbled font encoding detected on {len(garbled_pages)} page(s) "
            f"(pages: {sample}{suffix}). Legacy Telugu PDF fonts sometimes extract poorly; "
            "please inspect the text or convert with OCR."
        )

    report = PageQualityReport(
        total_pages=total_pages,
        pages_with_text=pages_with_text,
        empty_or_scanned_pages=empty_pages,
        garbled_pages=garbled_pages,
        telugu_char_count=total_telugu_chars,
        warnings=warnings,
    )
    return ExtractedPDF(pages=pages, quality=report)


def render_pdf_page_png(pdf_path: Path | str, page_number: int, dpi: int = 150) -> bytes:
    """Render a single 1-indexed PDF page to crisp PNG bytes for citation preview."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    safe_dpi = max(72, min(int(dpi), 240))
    try:
        doc = fitz.open(str(path))
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError(
            "Could not read PDF: the file appears corrupted or invalid."
        ) from exc
    try:
        total = len(doc)
        if page_number < 1 or page_number > total:
            raise IndexError(f"Page {page_number} out of range (1..{total}).")
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=safe_dpi, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()
