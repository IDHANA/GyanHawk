"""FastAPI entrypoint for the Telugu-English RAG Study Assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.config import Settings, get_settings
from backend.llm import LLMConfigurationError
from backend.models import (
    AskRequest,
    AskResponse,
    DeleteResponse,
    DocumentListResponse,
    HealthResponse,
    StudyRequest,
    StudyResponse,
    UploadResponse,
)
from backend.service import StudyAssistantService, UsageLimitError, ValidationError


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def create_app(
    settings: Settings | None = None,
    service: StudyAssistantService | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)
    logger = logging.getLogger("backend.api")

    assistant = service or StudyAssistantService(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "Starting Telugu-English Study Assistant API (embedding=%s, llm=%s/%s, configured=%s)",
            cfg.embedding_model,
            cfg.llm_provider,
            cfg.llm_model,
            cfg.llm_configured,
        )
        yield
        logger.info("Shutting down Telugu-English Study Assistant API.")

    app = FastAPI(
        title="Telugu-English Study Assistant API",
        description=(
            "Multilingual RAG backend for querying uploaded Telugu/English PDF notes "
            "with page citations and honest refusals."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            embedding_model=cfg.embedding_model,
            llm_provider=cfg.llm_provider,
            llm_model=cfg.llm_model,
            llm_configured=cfg.llm_configured,
            max_file_size_mb=cfg.max_file_size_mb,
            max_questions_per_session=cfg.max_questions_per_session,
            chunk_size_tokens=cfg.chunk_size_tokens,
            chunk_overlap_tokens=cfg.chunk_overlap_tokens,
            top_k=cfg.top_k,
        )

    @app.post("/upload", response_model=UploadResponse, tags=["documents"])
    async def upload_document(
        file: UploadFile = File(...),
        session_id: str = Form(default="default"),
    ) -> UploadResponse:
        content = await file.read()
        try:
            return assistant.upload_pdf(
                session_id=session_id,
                filename=file.filename or "document.pdf",
                content=content,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except UsageLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Upload failed for session=%s file=%s", session_id, file.filename)
            raise HTTPException(status_code=500, detail=f"Failed to index PDF: {exc}") from exc

    @app.get("/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents(
        session_id: str = Query(default="default", min_length=1, max_length=100),
    ) -> DocumentListResponse:
        return assistant.list_documents(session_id)

    @app.delete("/documents/{doc_id}", response_model=DeleteResponse, tags=["documents"])
    def delete_document(
        doc_id: str,
        session_id: str = Query(default="default", min_length=1, max_length=100),
    ) -> DeleteResponse:
        deleted = assistant.delete_document(session_id, doc_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{doc_id}' not found in session '{session_id}'.",
            )
        return DeleteResponse(
            doc_id=doc_id,
            deleted=True,
            message=f"Removed document '{doc_id}' and updated indexes.",
        )

    @app.get("/documents/{doc_id}/page/{page_number}", tags=["documents"])
    def preview_document_page(
        doc_id: str,
        page_number: int,
        session_id: str = Query(default="default", min_length=1, max_length=100),
        dpi: int = Query(default=150, ge=72, le=240),
    ) -> Response:
        try:
            png_bytes = assistant.render_document_page(
                session_id=session_id,
                doc_id=doc_id,
                page_number=page_number,
                dpi=dpi,
            )
            return Response(content=png_bytes, media_type="image/png")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Page preview failed for doc=%s page=%s", doc_id, page_number)
            raise HTTPException(status_code=500, detail=f"Failed to render page: {exc}") from exc

    @app.post("/ask", response_model=AskResponse, tags=["qa"])
    def ask_question(payload: AskRequest) -> AskResponse:
        try:
            return assistant.ask(
                session_id=payload.session_id,
                question=payload.question,
                mode=payload.mode,
                answer_language=payload.answer_language,
                top_k=payload.top_k,
                doc_ids=payload.doc_ids,
                chat_history=payload.chat_history,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except UsageLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Question failed for session=%s", payload.session_id)
            raise HTTPException(
                status_code=500, detail=f"Failed to generate answer: {exc}"
            ) from exc

    @app.post("/study", response_model=StudyResponse, tags=["study"])
    def generate_study(payload: StudyRequest) -> StudyResponse:
        try:
            return assistant.generate_study_material(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except UsageLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=f"Malformed study output: {exc}") from exc
        except Exception as exc:
            logger.exception("Study generation failed for session=%s tool=%s", payload.session_id, payload.tool)
            raise HTTPException(
                status_code=500, detail=f"Failed to generate study material: {exc}"
            ) from exc

    return app


app = create_app()
