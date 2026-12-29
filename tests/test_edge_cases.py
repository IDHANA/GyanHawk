"""Senior QA edge-case & regression test suite for TelEng Study Assistant."""

from __future__ import annotations

from pathlib import Path

import chromadb
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from backend.chunker import chunk_page_text, chunk_pages
from backend.config import Settings
from backend.llm import (
    NOT_FOUND_EN,
    NOT_FOUND_TE,
    NOT_FOUND_TENGLISH,
    normalize_math_markdown,
    parse_flashcards_response,
    parse_llm_response,
    parse_quiz_response,
)
from backend.main import create_app
from backend.models import ChatTurn, SourceChunk
from backend.pdf_utils import ExtractedPage, extract_pdf_pages
from backend.service import StudyAssistantService
from backend.store import BM25SessionIndex, IndexedChunk, SessionStore
from tests.test_pipeline import FakeEmbedder, FakeLLMClient, _make_pdf_bytes


@pytest.fixture
def edge_env(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path,
        max_file_size_mb=1,
        max_files_per_session=2,
        max_questions_per_session=3,
        llm_provider="gemini",
        gemini_api_key="test-key",
    )
    chroma = chromadb.EphemeralClient()
    store = SessionStore(tmp_path, chroma_client=chroma)
    fake_llm = FakeLLMClient()
    service = StudyAssistantService(
        settings=settings,
        store=store,
        embedder=FakeEmbedder(),
        llm_client=fake_llm,
    )
    client = TestClient(create_app(settings=settings, service=service))
    return client, fake_llm, service


# ---------------------------------------------------------------------------
# 1. PDF Upload & Extraction Edge Cases
# ---------------------------------------------------------------------------
def test_upload_rejects_empty_oversized_and_corrupted_pdfs(edge_env):
    client, _, _ = edge_env

    # Empty file
    r_empty = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert r_empty.status_code == 400

    # Oversized file (> 1 MB configured in fixture)
    big_bytes = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 100))
    r_big = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("big.pdf", big_bytes, "application/pdf")},
    )
    assert r_big.status_code == 400
    assert "limit" in r_big.json()["detail"].lower()

    # Fake PDF header with corrupted body -> must return 400, NOT 500
    r_corrupt = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("corrupt.pdf", b"%PDF-1.4\nnot-actually-valid-xref", "application/pdf")},
    )
    assert r_corrupt.status_code == 400


def test_upload_rejects_encrypted_pdf(edge_env, tmp_path: Path):
    client, _, _ = edge_env
    raw_pdf = _make_pdf_bytes(["Secret study notes."])
    src_doc = fitz.open(stream=raw_pdf, filetype="pdf")
    enc_path = tmp_path / "locked.pdf"
    src_doc.save(
        str(enc_path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    src_doc.close()

    res = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("locked.pdf", enc_path.read_bytes(), "application/pdf")},
    )
    assert res.status_code == 400
    assert "password" in res.json()["detail"].lower()


def test_upload_scanned_image_only_pdf_and_ask_refuses_cleanly(edge_env):
    client, fake_llm, _ = edge_env
    blank_pdf = _make_pdf_bytes(["", "   "])
    up = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("scanned.pdf", blank_pdf, "application/pdf")},
    )
    assert up.status_code == 200
    body = up.json()
    assert body["document"]["chunk_count"] == 0
    assert body["quality"]["pages_with_text"] == 0
    assert len(body["quality"]["warnings"]) >= 1

    # Asking against scanned-only session refuses without calling LLM
    ask = client.post(
        "/ask",
        json={"session_id": "qa", "question": "What is on page 1?", "answer_language": "tenglish"},
    )
    assert ask.status_code == 200
    assert ask.json()["not_found"] is True
    assert NOT_FOUND_TENGLISH in ask.json()["answer"]
    assert len(fake_llm.calls) == 0


def test_upload_enforces_max_files_per_session_and_path_traversal_filename(edge_env):
    client, _, _ = edge_env
    pdf = _make_pdf_bytes(["Valid unit notes about paging."])

    r1 = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("../../evil/notes.pdf", pdf, "application/pdf")},
    )
    assert r1.status_code == 200
    assert r1.json()["document"]["filename"] == "notes.pdf"

    r2 = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("notes.pdf", pdf, "application/pdf")},
    )
    assert r2.status_code == 200

    # 3rd file exceeds max_files_per_session=2 -> 429
    r3 = client.post(
        "/upload",
        data={"session_id": "qa"},
        files={"file": ("third.pdf", pdf, "application/pdf")},
    )
    assert r3.status_code == 429


# ---------------------------------------------------------------------------
# 2. Quota, Validation, & Document Filter Edge Cases
# ---------------------------------------------------------------------------
def test_whitespace_question_and_quota_enforcement(edge_env):
    client, _, _ = edge_env
    pdf = _make_pdf_bytes(["Binary search runs in O(log n) time."])
    client.post("/upload", data={"session_id": "q_sess"}, files={"file": ("algo.pdf", pdf, "application/pdf")})

    # Whitespace-only question -> 400
    bad = client.post("/ask", json={"session_id": "q_sess", "question": "   "})
    assert bad.status_code == 400

    # Use up all 3 questions (unique questions so cache does not bypass quota)
    for i in range(3):
        r = client.post("/ask", json={"session_id": "q_sess", "question": f"Question {i}?"})
        assert r.status_code == 200

    # 4th unique question hits 429 quota limit
    r4 = client.post("/ask", json={"session_id": "q_sess", "question": "Fourth question?"})
    assert r4.status_code == 429

    # Cached repeat of Question 0 still succeeds even at quota
    r_cached = client.post("/ask", json={"session_id": "q_sess", "question": "Question 0?"})
    assert r_cached.status_code == 200
    assert r_cached.json()["cached"] is True


def test_doc_ids_filter_with_nonexistent_doc_id(edge_env):
    client, fake_llm, _ = edge_env
    pdf = _make_pdf_bytes(["Stack is LIFO."])
    client.post("/upload", data={"session_id": "flt"}, files={"file": ("ds.pdf", pdf, "application/pdf")})

    res = client.post(
        "/ask",
        json={"session_id": "flt", "question": "What is Stack?", "doc_ids": ["does_not_exist"]},
    )
    assert res.status_code == 200
    assert res.json()["not_found"] is True
    assert res.json()["sources"] == []
    assert len(fake_llm.calls) == 0


# ---------------------------------------------------------------------------
# 3. Follow-up Rewrite, Study Tools, & Error Handling Edge Cases
# ---------------------------------------------------------------------------
def test_followup_rewrite_failure_falls_back_gracefully(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path,
        max_questions_per_session=10,
        llm_provider="gemini",
        gemini_api_key="test-key",
    )
    store = SessionStore(tmp_path, chroma_client=chromadb.EphemeralClient())

    class FlakyRewriteLLM:
        def __init__(self):
            self.calls = 0

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            self.calls += 1
            if "Standalone query:" in user_prompt:
                raise RuntimeError("Transient rewrite failure")
            return "Stack uses LIFO [ds.pdf, p. 1]."

    service = StudyAssistantService(
        settings=settings,
        store=store,
        embedder=FakeEmbedder(),
        llm_client=FlakyRewriteLLM(),
    )
    pdf = _make_pdf_bytes(["Stack uses LIFO principle."])
    service.upload_pdf("fu", "ds.pdf", pdf)

    res = service.ask(
        session_id="fu",
        question="Explain it simply",
        chat_history=[
            ChatTurn(role="user", content="What is Stack?"),
            ChatTurn(role="assistant", content="Stack uses LIFO."),
        ],
    )
    assert res.rewritten_question is None
    assert res.not_found is False
    assert len(res.citations) == 1


def test_study_endpoint_empty_corpus_and_malformed_json(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path,
        max_questions_per_session=10,
        llm_provider="gemini",
        gemini_api_key="test-key",
    )
    store = SessionStore(tmp_path, chroma_client=chromadb.EphemeralClient())
    service = StudyAssistantService(
        settings=settings,
        store=store,
        embedder=FakeEmbedder(),
        llm_client=FakeLLMClient(reply="Sorry, I cannot output JSON right now."),
    )
    client = TestClient(create_app(settings=settings, service=service))

    # No notes uploaded -> 400
    r_empty = client.post("/study", json={"session_id": "st2", "tool": "summary"})
    assert r_empty.status_code == 400

    # Upload notes, then malformed JSON for quiz -> 502 Bad Gateway (not 500)
    pdf = _make_pdf_bytes(["Queue uses FIFO."])
    client.post("/upload", data={"session_id": "st2"}, files={"file": ("q.pdf", pdf, "application/pdf")})
    r_bad_json = client.post("/study", json={"session_id": "st2", "tool": "quiz"})
    assert r_bad_json.status_code == 502


# ---------------------------------------------------------------------------
# 4. Chunker, BM25, Math & Refusal Parser Edge Cases
# ---------------------------------------------------------------------------
def test_bm25_handles_stopword_only_corpus_and_queries():
    chunks = [
        IndexedChunk("c1", "d1", "f.pdf", 1, "the and or is", 4, []),
    ]
    idx = BM25SessionIndex(chunks)
    assert idx.search("the and", top_k=5) == []


def test_chunker_handles_giant_unpunctuated_word_and_empty_pages():
    giant = "A" * 2000
    chunks = chunk_page_text(giant, page_number=1, doc_id="d1", filename="g.pdf", chunk_size_tokens=100, chunk_overlap_tokens=10)
    assert len(chunks) == 1
    assert chunks[0].page == 1

    pages = [
        ExtractedPage(1, "   ", 0, 0, True, False),
        ExtractedPage(2, "Valid Telugu text: కిరణజన్య సంయోగక్రియ.", 40, 22, False, False),
    ]
    res = chunk_pages(pages, "d1", "t.pdf", chunk_size_tokens=100, chunk_overlap_tokens=10)
    assert len(res) == 1
    assert res[0].page == 2


def test_math_edge_cases_unbalanced_dollar_and_refusals():
    # Unbalanced literal '$' in prose should be escaped safely
    fixed, has_math = normalize_math_markdown("Total cost is $50 only.")
    assert fixed == r"Total cost is \$50 only."
    assert has_math is False

    # Inline math + display math preserved cleanly
    expr, has_math2 = normalize_math_markdown(r"Given \(a^2 + b^2 = c^2\) and \[x = \frac{-b}{2a}\]")
    assert has_math2 is True
    assert "$a^2 + b^2 = c^2$" in expr
    assert "$$" in expr

    # Empty sentinel refusal falls back to exact requested language message
    sources = [
        SourceChunk(chunk_id="c1", doc_id="d1", filename="n.pdf", page=1, text="x", token_count=2)
    ]
    assert parse_llm_response("[[NOT_FOUND]]", sources, "english").answer == NOT_FOUND_EN
    assert parse_llm_response("[[NOT_FOUND]]", sources, "telugu").answer == NOT_FOUND_TE
    assert parse_llm_response("[[NOT_FOUND]]", sources, "tenglish").answer == NOT_FOUND_TENGLISH
    assert parse_llm_response("Mee notes lo deeniki samadhanam dorakaledu.", sources, "tenglish").not_found is True

    # Quiz & flashcard parsers tolerate partial/edge items
    q_list, _ = parse_quiz_response('[{"question": "Q?", "options": ["A", "B"], "correct_index": 99, "explanation": "E"}]')
    assert len(q_list) == 1
    assert len(q_list[0].options) == 4
    assert q_list[0].correct_index == 0  # out-of-range clamped safely

    f_list, _ = parse_flashcards_response('[{"front": "", "back": "skip"}, {"front": "Term", "back": "Def"}]')
    assert len(f_list) == 1


def test_unicode_and_parenthesized_filename_citations():
    sources = [
        SourceChunk(chunk_id="c1", doc_id="d1", filename="తెలుగు_నోట్స్.pdf", page=2, text="t", token_count=3),
        SourceChunk(chunk_id="c2", doc_id="d2", filename="OS (Unit 1).pdf", page=3, text="e", token_count=3),
    ]
    parsed = parse_llm_response(
        "సమాధానం [తెలుగు_నోట్స్.pdf, p. 2; OS (Unit 1).pdf, p. 3].",
        sources,
        "telugu",
    )
    assert [(c.filename, c.page) for c in parsed.citations] == [
        ("తెలుగు_నోట్స్.pdf", 2),
        ("OS (Unit 1).pdf", 3),
    ]

    norm, has_math = normalize_math_markdown(r"\[ E = mc^2 [తెలుగు_నోట్స్.pdf, p. 2] \]")
    assert has_math is True
    assert "[తెలుగు_నోట్స్.pdf, p. 2]" not in norm.split("$$")[1]
    assert "[తెలుగు_నోట్స్.pdf, p. 2]" in norm.split("$$")[2]


def test_quiz_parser_handles_letter_and_null_correct_index_and_empty_array(tmp_path: Path):
    q_letter, _ = parse_quiz_response(
        '[{"question": "Q1", "options": ["A", "B", "C", "D"], "correct_index": "C", "explanation": "ok"}]'
    )
    assert q_letter[0].correct_index == 2

    q_null, _ = parse_quiz_response(
        '[{"question": "Q2", "options": ["A", "B", "C", "D"], "correct_index": null, "explanation": "ok"}]'
    )
    assert q_null[0].correct_index == 0

    # Empty quiz array from LLM -> /study returns 502 instead of empty 200
    settings = Settings(data_dir=tmp_path, llm_provider="gemini", gemini_api_key="test-key")
    store = SessionStore(tmp_path, chroma_client=chromadb.EphemeralClient())
    svc = StudyAssistantService(
        settings=settings,
        store=store,
        embedder=FakeEmbedder(),
        llm_client=FakeLLMClient(reply="[]"),
    )
    client = TestClient(create_app(settings=settings, service=svc))
    pdf = _make_pdf_bytes(["Some notes."])
    client.post("/upload", data={"session_id": "s"}, files={"file": ("n.pdf", pdf, "application/pdf")})
    res = client.post("/study", json={"session_id": "s", "tool": "quiz"})
    assert res.status_code == 502


def test_chunker_rejects_invalid_token_bounds():
    with pytest.raises(ValueError):
        chunk_page_text("hello", 1, "d1", "f.pdf", chunk_size_tokens=20, chunk_overlap_tokens=5)
    with pytest.raises(ValueError):
        chunk_page_text("hello", 1, "d1", "f.pdf", chunk_size_tokens=100, chunk_overlap_tokens=100)
