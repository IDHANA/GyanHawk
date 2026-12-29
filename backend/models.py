"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "vector"]
AnswerLanguage = Literal["auto", "english", "telugu", "tenglish"]
StudyToolType = Literal["summary", "quiz", "flashcards"]


class ChatTurn(BaseModel):
    """Minimal previous conversation turn used for follow-up resolution."""

    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=3000)


class PageQualityReport(BaseModel):
    """Extraction quality summary for an uploaded PDF."""

    total_pages: int
    pages_with_text: int
    empty_or_scanned_pages: list[int] = Field(default_factory=list)
    garbled_pages: list[int] = Field(default_factory=list)
    telugu_char_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    """Metadata describing an indexed document."""

    doc_id: str
    filename: str
    session_id: str
    page_count: int
    chunk_count: int
    size_bytes: int
    uploaded_at: str
    warnings: list[str] = Field(default_factory=list)


class UploadResponse(BaseModel):
    """Response from POST /upload."""

    document: DocumentInfo
    quality: PageQualityReport
    message: str


class DocumentListResponse(BaseModel):
    """Response from GET /documents."""

    session_id: str
    documents: list[DocumentInfo]
    questions_used: int
    questions_remaining: int


class DeleteResponse(BaseModel):
    """Response from DELETE /documents/{doc_id}."""

    doc_id: str
    deleted: bool
    message: str


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=100)
    mode: RetrievalMode = "hybrid"
    answer_language: AnswerLanguage = "auto"
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None
    chat_history: list[ChatTurn] = Field(default_factory=list)


class SourceChunk(BaseModel):
    """A single retrieved chunk returned alongside an answer."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    token_count: int
    rrf_score: float = 0.0
    vector_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


class Citation(BaseModel):
    """Unique file/page reference cited by the answer."""

    filename: str
    page: int


class AskResponse(BaseModel):
    """Response from POST /ask."""

    answer: str
    not_found: bool
    citations: list[Citation] = Field(default_factory=list)
    sources: list[SourceChunk] = Field(default_factory=list)
    retrieval_mode: RetrievalMode
    detected_language: str
    answer_language: str = "english"
    has_math: bool = False
    rewritten_question: str | None = None
    cached: bool = False
    latency_ms: float
    retrieval_ms: float
    llm_ms: float
    questions_used: int
    questions_remaining: int


class StudyRequest(BaseModel):
    """Request body for POST /study (summary, quiz, flashcards)."""

    session_id: str = Field(default="default", min_length=1, max_length=100)
    tool: StudyToolType
    doc_ids: list[str] | None = None
    topic: str | None = Field(default=None, max_length=300)
    answer_language: AnswerLanguage = "auto"
    num_items: int = Field(default=5, ge=3, le=10)


class QuizQuestion(BaseModel):
    """A single multiple-choice question grounded in the student's notes."""

    question: str
    options: list[str]
    correct_index: int = Field(..., ge=0, le=3)
    explanation: str
    citation: str = ""


class Flashcard(BaseModel):
    """A single Q/A study flashcard grounded in the student's notes."""

    front: str
    back: str
    citation: str = ""


class StudyResponse(BaseModel):
    """Response from POST /study."""

    tool: StudyToolType
    answer_language: str
    summary_markdown: str = ""
    quiz: list[QuizQuestion] = Field(default_factory=list)
    flashcards: list[Flashcard] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    has_math: bool = False
    sources_used: int = 0
    latency_ms: float = 0.0
    questions_used: int = 0
    questions_remaining: int = 0


class HealthResponse(BaseModel):
    """Response from GET /health."""

    status: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    llm_configured: bool
    max_file_size_mb: int
    max_questions_per_session: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    top_k: int
