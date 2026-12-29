"""High-level RAG orchestration service used by FastAPI and evaluation scripts."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from backend.cache import ResponseCache
from backend.chunker import chunk_pages
from backend.config import Settings
from backend.embeddings import Embedder, SentenceTransformerEmbedder
from backend.llm import (
    HostedLLMClient,
    LLMClient,
    build_rewrite_prompt,
    build_study_prompt,
    build_user_prompt,
    default_refusal_message,
    get_system_prompt,
    looks_like_followup,
    parse_flashcards_response,
    parse_llm_response,
    parse_quiz_response,
    resolve_answer_language,
)
from backend.models import (
    AnswerLanguage,
    AskResponse,
    ChatTurn,
    Citation,
    DocumentListResponse,
    RetrievalMode,
    StudyRequest,
    StudyResponse,
    UploadResponse,
)
from backend.pdf_utils import extract_pdf_pages, render_pdf_page_png
from backend.retriever import HybridRetriever
from backend.store import SessionStore, sanitize_session_id
from backend.tokenizer import detect_language

logger = logging.getLogger(__name__)


class UsageLimitError(RuntimeError):
    """Raised when a session exceeds upload or question limits."""


class ValidationError(ValueError):
    """Raised for invalid uploaded files or requests."""


class StudyAssistantService:
    """Coordinates PDF indexing, hybrid retrieval, caching, and LLM answering."""

    def __init__(
        self,
        settings: Settings,
        store: SessionStore | None = None,
        embedder: Embedder | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or SessionStore(settings.data_dir)
        self.embedder = embedder or SentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            device=settings.embedding_device,
        )
        self.llm_client = llm_client or HostedLLMClient(settings)
        self.retriever = HybridRetriever(
            store=self.store,
            embedder=self.embedder,
            rrf_k=settings.rrf_k,
            candidate_pool_k=settings.candidate_pool_k,
        )
        self.cache = ResponseCache(
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    def _safe_filename(self, raw_name: str) -> str:
        name = Path(raw_name or "document.pdf").name.strip()
        return name or "document.pdf"

    def upload_pdf(self, session_id: str, filename: str, content: bytes) -> UploadResponse:
        safe_session = sanitize_session_id(session_id)
        safe_name = self._safe_filename(filename)

        if not safe_name.lower().endswith(".pdf"):
            raise ValidationError("Only PDF files (.pdf) are supported.")
        if not content:
            raise ValidationError("Uploaded file is empty.")
        if len(content) > self.settings.max_file_size_bytes:
            raise ValidationError(
                f"File exceeds the {self.settings.max_file_size_mb} MB limit."
            )
        if not content.startswith(b"%PDF"):
            raise ValidationError("Uploaded file does not appear to be a valid PDF.")

        existing_docs = self.store.list_documents(safe_session)
        if len(existing_docs) >= self.settings.max_files_per_session:
            raise UsageLimitError(
                f"Maximum of {self.settings.max_files_per_session} files per session reached. "
                "Delete a document before uploading another."
            )

        doc_id = uuid.uuid4().hex[:12]
        pdf_path = self.store.save_uploaded_pdf(safe_session, doc_id, content)

        try:
            extracted = extract_pdf_pages(pdf_path)
            # If the embedding model is already loaded, use its exact tokenizer for chunk sizing.
            token_counter = (
                self.embedder.make_token_counter()
                if isinstance(self.embedder, SentenceTransformerEmbedder)
                else None
            )
            chunks = chunk_pages(
                pages=extracted.pages,
                doc_id=doc_id,
                filename=safe_name,
                chunk_size_tokens=self.settings.chunk_size_tokens,
                chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
                token_counter=token_counter,
            )

            embeddings = (
                self.embedder.embed_documents([c.text for c in chunks]) if chunks else []
            )

            doc_info = self.store.add_document(
                session_id=safe_session,
                doc_id=doc_id,
                filename=safe_name,
                page_count=extracted.quality.total_pages,
                size_bytes=len(content),
                chunks=chunks,
                embeddings=embeddings,
                warnings=extracted.quality.warnings,
            )
            self.cache.invalidate_session(safe_session)
        except Exception:
            if pdf_path.exists():
                try:
                    pdf_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not immediately remove failed upload %s", pdf_path)
            raise

        if chunks:
            msg = (
                f"Indexed '{safe_name}' ({doc_info.page_count} page(s), "
                f"{doc_info.chunk_count} chunk(s))."
            )
        else:
            msg = (
                f"Uploaded '{safe_name}' ({doc_info.page_count} page(s)), "
                "but no extractable text was found."
            )
        logger.info("Upload complete: session=%s doc=%s %s", safe_session, doc_id, msg)
        return UploadResponse(document=doc_info, quality=extracted.quality, message=msg)

    def list_documents(self, session_id: str) -> DocumentListResponse:
        safe_session = sanitize_session_id(session_id)
        docs = self.store.list_documents(safe_session)
        used = self.store.get_questions_used(safe_session)
        remaining = max(0, self.settings.max_questions_per_session - used)
        return DocumentListResponse(
            session_id=safe_session,
            documents=docs,
            questions_used=used,
            questions_remaining=remaining,
        )

    def delete_document(self, session_id: str, doc_id: str) -> bool:
        safe_session = sanitize_session_id(session_id)
        deleted = self.store.delete_document(safe_session, doc_id)
        if deleted:
            self.cache.invalidate_session(safe_session)
            logger.info("Deleted document: session=%s doc=%s", safe_session, doc_id)
        return deleted

    def render_document_page(
        self, session_id: str, doc_id: str, page_number: int, dpi: int = 150
    ) -> bytes:
        safe_session = sanitize_session_id(session_id)
        pdf_path = self.store.get_pdf_path(safe_session, doc_id)
        if pdf_path is None:
            raise FileNotFoundError(
                f"Document '{doc_id}' not found in session '{safe_session}'."
            )
        return render_pdf_page_png(pdf_path, page_number=page_number, dpi=dpi)

    def _rewrite_followup(self, question: str, chat_history: list[ChatTurn]) -> str:
        """Resolve a follow-up question into a standalone query when needed."""
        if not looks_like_followup(question, chat_history):
            return question
        try:
            rewritten = self.llm_client.generate(
                "Rewrite follow-up study questions into concise standalone search queries.",
                build_rewrite_prompt(question, chat_history),
            ).strip().strip('"').strip("'")
            if rewritten and len(rewritten) <= 400:
                logger.info("Rewrote follow-up '%s' -> '%s'", question, rewritten)
                return rewritten
        except Exception as exc:
            logger.warning("Follow-up rewrite skipped: %s", exc)
        return question

    def ask(
        self,
        session_id: str,
        question: str,
        mode: RetrievalMode = "hybrid",
        answer_language: AnswerLanguage = "auto",
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        chat_history: list[ChatTurn] | None = None,
    ) -> AskResponse:
        total_start = time.perf_counter()
        safe_session = sanitize_session_id(session_id)
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValidationError("Question cannot be empty.")

        clean_doc_ids = sorted({d.strip() for d in (doc_ids or []) if d and d.strip()}) or None
        scope_key = f"{mode}|docs={','.join(clean_doc_ids) if clean_doc_ids else 'all'}"

        effective_k = top_k or self.settings.top_k
        detected_lang = detect_language(clean_q)
        effective_lang = resolve_answer_language(answer_language, detected_lang)
        corpus_version = self.store.get_corpus_version(safe_session)
        used = self.store.get_questions_used(safe_session)

        # Only use cache when there is no follow-up chat history context
        use_cache = not chat_history
        cached_payload = (
            self.cache.get(
                safe_session,
                corpus_version,
                scope_key,
                clean_q,
                effective_k,
                answer_language=answer_language,
            )
            if use_cache
            else None
        )
        if cached_payload is not None:
            total_ms = round((time.perf_counter() - total_start) * 1000, 1)
            cached_payload.update(
                {
                    "cached": True,
                    "latency_ms": total_ms,
                    "questions_used": used,
                    "questions_remaining": max(
                        0, self.settings.max_questions_per_session - used
                    ),
                }
            )
            logger.info(
                "Cache hit: session=%s mode=%s lang=%s latency=%.1fms",
                safe_session,
                mode,
                effective_lang,
                total_ms,
            )
            return AskResponse(**cached_payload)

        if used >= self.settings.max_questions_per_session:
            raise UsageLimitError(
                f"Question limit ({self.settings.max_questions_per_session}) reached for this session."
            )

        # Resolve follow-up pronouns/references into a standalone search query
        history = chat_history or []
        search_query = self._rewrite_followup(clean_q, history)
        rewritten_out = search_query if search_query != clean_q else None

        # Retrieve top chunks (optionally scoped to selected PDFs)
        retrieval_start = time.perf_counter()
        sources = self.retriever.retrieve(
            session_id=safe_session,
            question=search_query,
            mode=mode,
            top_k=effective_k,
            doc_ids=clean_doc_ids,
        )
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 1)

        # No indexed text -> immediate honest refusal without calling LLM
        if not sources:
            new_used = self.store.increment_questions_used(safe_session)
            total_ms = round((time.perf_counter() - total_start) * 1000, 1)
            refusal_msg = default_refusal_message(effective_lang)
            if not self.store.list_documents(safe_session):
                if effective_lang == "telugu":
                    refusal_msg = f"{refusal_msg} (దయచేసి ముందుగా PDF నోట్స్ అప్‌లోడ్ చేయండి.)"
                elif effective_lang == "tenglish":
                    refusal_msg = f"{refusal_msg} (Munduga PDF notes upload cheyandi.)"
                else:
                    refusal_msg = f"{refusal_msg} (Please upload a PDF first.)"
            return AskResponse(
                answer=refusal_msg,
                not_found=True,
                citations=[],
                sources=[],
                retrieval_mode=mode,
                detected_language=detected_lang,
                answer_language=effective_lang,
                has_math=False,
                rewritten_question=rewritten_out,
                cached=False,
                latency_ms=total_ms,
                retrieval_ms=retrieval_ms,
                llm_ms=0.0,
                questions_used=new_used,
                questions_remaining=max(
                    0, self.settings.max_questions_per_session - new_used
                ),
            )

        # Build prompt and call hosted LLM API
        user_prompt = build_user_prompt(
            clean_q,
            sources,
            detected_lang,
            answer_language=answer_language,
            chat_history=history,
        )
        llm_start = time.perf_counter()
        raw_answer = self.llm_client.generate(get_system_prompt(), user_prompt)
        llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)

        parsed = parse_llm_response(raw_answer, sources, effective_lang)
        new_used = self.store.increment_questions_used(safe_session)
        total_ms = round((time.perf_counter() - total_start) * 1000, 1)

        response_data = {
            "answer": parsed.answer,
            "not_found": parsed.not_found,
            "citations": [c.model_dump() for c in parsed.citations],
            "sources": [s.model_dump() for s in sources],
            "retrieval_mode": mode,
            "detected_language": detected_lang,
            "answer_language": effective_lang,
            "has_math": parsed.has_math,
            "rewritten_question": rewritten_out,
            "cached": False,
            "latency_ms": total_ms,
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,
            "questions_used": new_used,
            "questions_remaining": max(
                0, self.settings.max_questions_per_session - new_used
            ),
        }

        if use_cache:
            self.cache.set(
                safe_session,
                corpus_version,
                scope_key,
                clean_q,
                effective_k,
                response_data,
                answer_language=answer_language,
            )
        logger.info(
            "Ask complete: session=%s in=%s out=%s mode=%s math=%s not_found=%s rewritten=%s retrieval=%.1fms llm=%.1fms total=%.1fms",
            safe_session,
            detected_lang,
            effective_lang,
            mode,
            parsed.has_math,
            parsed.not_found,
            bool(rewritten_out),
            retrieval_ms,
            llm_ms,
            total_ms,
        )
        return AskResponse(**response_data)

    def generate_study_material(self, req: StudyRequest) -> StudyResponse:
        t0 = time.perf_counter()
        safe_session = sanitize_session_id(req.session_id)
        used = self.store.get_questions_used(safe_session)
        if used >= self.settings.max_questions_per_session:
            raise UsageLimitError(
                f"Usage limit ({self.settings.max_questions_per_session}) reached for this session."
            )

        clean_doc_ids = (
            sorted({d.strip() for d in (req.doc_ids or []) if d and d.strip()}) or None
        )
        if req.topic and req.topic.strip():
            chunks = self.retriever.retrieve(
                session_id=safe_session,
                question=req.topic.strip(),
                mode="hybrid",
                top_k=min(10, max(6, req.num_items + 2)),
                doc_ids=clean_doc_ids,
            )
        else:
            chunks = self.store.get_chunks(
                session_id=safe_session, doc_ids=clean_doc_ids, max_chunks=14
            )

        if not chunks:
            raise ValidationError(
                "No indexed text found for the selected notes. Please upload a PDF first."
            )

        detected = detect_language(req.topic or "") if req.topic else "english"
        effective_lang = resolve_answer_language(req.answer_language, detected)

        sys_prompt, usr_prompt = build_study_prompt(
            tool=req.tool,
            chunks=chunks,
            effective_lang=effective_lang,
            num_items=req.num_items,
            topic=req.topic,
        )
        raw = self.llm_client.generate(sys_prompt, usr_prompt)
        new_used = self.store.increment_questions_used(safe_session)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        unique_cites: list[Citation] = []
        seen_cites: set[tuple[str, int]] = set()
        for ch in chunks:
            key = (ch.filename, ch.page)
            if key not in seen_cites:
                seen_cites.add(key)
                unique_cites.append(Citation(filename=ch.filename, page=ch.page))

        summary_md = ""
        quiz_items = []
        flashcards = []
        has_math = False

        if req.tool == "summary":
            parsed = parse_llm_response(raw, chunks, effective_lang)
            summary_md = parsed.answer
            has_math = parsed.has_math
            if parsed.citations:
                unique_cites = parsed.citations
        elif req.tool == "quiz":
            quiz_items, has_math = parse_quiz_response(raw)
            if not quiz_items:
                raise ValueError("No valid quiz questions were generated.")
        else:
            flashcards, has_math = parse_flashcards_response(raw)
            if not flashcards:
                raise ValueError("No valid flashcards were generated.")

        return StudyResponse(
            tool=req.tool,
            answer_language=effective_lang,
            summary_markdown=summary_md,
            quiz=quiz_items,
            flashcards=flashcards,
            citations=unique_cites,
            has_math=has_math,
            sources_used=len(chunks),
            latency_ms=latency_ms,
            questions_used=new_used,
            questions_remaining=max(
                0, self.settings.max_questions_per_session - new_used
            ),
        )
