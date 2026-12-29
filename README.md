# 🦅 GyanHawk — Telugu-English Study Assistant (తెలుగు-ఇంగ్లీష్ స్టడీ అసిస్టెంట్)

[![Live App](https://img.shields.io/badge/Live%20Demo-gyanhawk.streamlit.app-4F46E5?style=for-the-badge&logo=streamlit&logoColor=white)](https://gyanhawk.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-35%20Passing-10B981?style=for-the-badge)](#testing--evaluation)

**Live Demo:** **[https://gyanhawk.streamlit.app/](https://gyanhawk.streamlit.app/)**

A multilingual Retrieval-Augmented Generation (RAG) study assistant that lets students upload typed PDF notes and ask questions or generate study materials in **English**, **Telugu (`తెలుగు`)**, or **Tenglish** (Telugu written in English letters). It answers **only from the uploaded notes**, cites exact filenames and page numbers, renders **KaTeX math & chemical formulas** cleanly, and refuses honestly when the answer is not present.

---

## Scope

### Included in v1
- Upload typed PDF notes (with file size limits and per-session isolation)
- Ask questions in **Telugu**, **English**, or **Tenglish** (Telugu written in English letters) with an **Auto / English / తెలుగు / Tenglish** answer language selector
- Exact LaTeX/KaTeX **math & chemical formula** formatting (`$...$` / `$$...$$`, delimiter normalizer, citation extraction outside math blocks, copyable raw LaTeX formulas)
- Grounded answers with inline `[filename, p. N]` citations, expandable retrieved source chunks, and **side-by-side PDF page preview** modal (`GET /documents/{doc_id}/page/{page}`)
- **Multi-turn follow-up memory** (resolves follow-ups like *"explain simpler in Tenglish"* into standalone retrieval queries)
- **Study Tools (`POST /study`):** Summary & Formula Cheat Sheet generator, interactive **MCQ Quiz** with scoring, and flip-style **Flashcards**
- **Document scoping filter** (query all notes or specific PDFs) + **Export chat / summary to Markdown**
- **Polished Streamlit UI:** 4 themes (`Light`, `Dark`, `Eagle Sunset`, `Ocean`), toggleable full-page eagle sketch watermark, one-at-a-time chat locking, and **Undo** last turn
- **Streamlit Cloud & Docker ready:** Runs standalone on Streamlit Community Cloud (in-process backend + `st.secrets`) or as FastAPI + Streamlit in Docker (`Dockerfile` + `start.sh`)
- Clear `"Not found in your notes."` / `"మీ నోట్స్‌లో దీనికి సమాధానం దొరకలేదు."` / `"Mee notes lo deeniki samadhanam dorakaledu."` refusal
- Hybrid retrieval (**Vector search + Unicode-aware Telugu BM25 + Reciprocal Rank Fusion**) with live toggle to compare against vector-only search
- Extraction quality check that warns on scanned/image-only or possibly garbled legacy-font Telugu PDFs
- Response cache (scoped by language & doc filter; invalidated on upload/delete)
- Prompt-injection defense (note text wrapped inside `<context>` XML blocks and treated strictly as untrusted data)
- 40-question bilingual evaluation harness (`eval/`) comparing vector-only vs hybrid retrieval
- Single-container Docker setup (`Dockerfile` + `start.sh`) + `.streamlit/config.toml` theme ready for Hugging Face Spaces or Render

### Planned for Later
- OCR for scanned or handwritten notes (Tesseract with Telugu trained data)
- Voice input & audio playback (Telugu/English speech-to-text & TTS)
- Persistent vector storage (Qdrant / Chroma Cloud) and user login

---

## Architecture

```mermaid
flowchart LR
    subgraph INDEXING["Indexing (once per PDF upload)"]
        A["PDF Upload"] --> B["PyMuPDF Extraction\n+ Garbled Text Check"]
        B --> C["Page-Scoped Chunking\n(300-500 tokens, ~50 overlap)"]
        C --> D["Multilingual Embeddings\n(e5-small / BGE-M3)"]
        D --> E["Chroma Vector Store"]
        C --> F["Unicode-Aware BM25 Index"]
    end

    subgraph ANSWERING["Answering (each question)"]
        Q["Student Question\n(Telugu / English / Mixed)"] --> UI["Streamlit UI"]
        UI --> API["FastAPI Backend"]
        API --> RET["Hybrid Retrieval\n(Vector + BM25 + RRF, Top 5)"]
        E -.-> RET
        F -.-> RET
        RET --> LLM["Hosted LLM API\n(Strict Grounding + Prompt Guard)"]
        LLM --> OUT["Answer + Page Citations\n(or Honest Refusal)"]
        OUT --> UI
    end
```

| Component | Choice | Purpose |
| --- | --- | --- |
| Frontend | Streamlit | Upload, session isolation, search mode toggle, and chat UI |
| Backend | FastAPI | REST endpoints (`POST /upload`, `POST /ask`, `DELETE /documents/{id}`, `GET /documents`, `GET /health`) |
| Extraction | PyMuPDF (`fitz`) | Page-numbered text extraction + scanned/garbled Telugu detection |
| Embeddings | `intfloat/multilingual-e5-small` (default) or `BAAI/bge-m3` | Cross-lingual Telugu & English semantic search |
| Vector store | Chroma | Persistent vector + metadata store, isolated per session |
| Keyword search | `rank-bm25` + custom Unicode tokenizer | Exact terms, names, formulas, keeping Telugu combining marks intact |
| LLM | Hosted LLM API (`gemini`, `openai`, or any `openai_compatible` endpoint) | Writes grounded answers with citations in the question's language |
| OCR (later) | Tesseract with Telugu data | Scanned or legacy-encoded PDF pages |

---

## Key Design Details

1. **Page-scoped chunking (`backend/chunker.py`):** Splits text into 300–500 tokens (default `400`) with ~`50` tokens of overlap. Chunks **never cross a page boundary**, so every citation points accurately to one page. Uses a Telugu-weighted token estimator before model load and the embedding model's exact tokenizer once loaded.
2. **Telugu-aware BM25 (`backend/tokenizer.py`):** Python's default `\w` regex breaks Telugu words at combining vowel signs (matras) and virama. Our tokenizer preserves complete `[\u0C00-\u0C7F]` sequences with NFC normalization and ZWJ/ZWNJ handling while lowercasing English and retaining acronyms/numbers.
3. **Hybrid retrieval + RRF (`backend/retriever.py`):** Fetches top 20 candidates from Chroma vector search and top 20 from BM25, merges with Reciprocal Rank Fusion ($\text{score}(d) = \sum \frac{1}{60 + \text{rank}_i(d)}$), and returns the top 5 chunks. Vector search carries cross-lingual Telugu queries over English notes; BM25 boosts exact names, formulas, and Telugu term matches.
4. **Prompt rules & safety (`backend/llm.py`):**
   - Answers strictly from `<context>` excerpts; refuses with `[[NOT_FOUND]]` sentinel if missing.
   - Replies in the question's language (Telugu, English, or mixed).
   - Validates every returned `[filename, p. N]` citation against actually retrieved chunks.
   - Escapes closing tags inside uploaded notes and treats note text strictly as untrusted data, never instructions.
5. **Privacy & limits:** Unique per-student `session_id` isolation (both filesystem and Chroma collections), file size limit (`MAX_FILE_SIZE_MB=15`), per-session file & question caps, API keys exclusively in environment variables, and a visible privacy notice in the UI explaining that retrieved excerpts are sent to the configured LLM provider.

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, embedding model, LLM configuration, and configured limits |
| `POST` | `/upload` | Multipart PDF upload (`file`, `session_id`). Extracts, checks quality, chunks, embeds, indexes |
| `GET` | `/documents?session_id=...` | Lists indexed documents and question quota usage for a session |
| `DELETE` | `/documents/{doc_id}?session_id=...` | Deletes document file, removes chunks from Chroma, invalidates BM25 & response cache |
| `POST` | `/ask` | Accepts `{question, session_id, mode: "hybrid"\|"vector", top_k}`. Returns answer, citations, retrieved sources, latency, and cache hit status |

---

## Quickstart (Local Setup)

### 1. Prerequisites
- Python 3.10+ (tested locally with Python 3.14)
- Git
- An API key for an LLM provider (recommended default: **Google Gemini** `gemini-3.5-flash-lite`, which has strong Telugu support and a free tier)

### 2. Clone & install
```bash
git clone <your-repo-url>
cd TelEng
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment
Copy `.env.example` to `.env` and add your API key (never commit `.env`):
```bash
# Windows PowerShell:
Copy-Item .env.example .env
# macOS / Linux:
# cp .env.example .env
```

Supported providers in `.env`:
- `LLM_PROVIDER=gemini` with `GEMINI_API_KEY=...` and `LLM_MODEL=gemini-3.5-flash-lite`
- `LLM_PROVIDER=openai` with `OPENAI_API_KEY=...` and `LLM_MODEL=gpt-4o-mini`
- `LLM_PROVIDER=openai_compatible` with `OPENAI_API_KEY=...`, `OPENAI_BASE_URL=...`, and `LLM_MODEL=...` (e.g., Groq, OpenRouter, Ollama)

> **Hardware tip:** Default `intfloat/multilingual-e5-small` (~470 MB) runs comfortably on 8 GB RAM laptops and free cloud tiers. On 16 GB+ RAM, you can set `EMBEDDING_MODEL=BAAI/bge-m3` in `.env` for even stronger multilingual retrieval.

### 4. Run the app

**Windows (one command):**
```powershell
.\scripts\run_local.ps1
```

**Manual (two terminals — any OS):**
```bash
# Terminal 1: FastAPI backend
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit UI
streamlit run frontend/app.py --server.port 8501
```
Open `http://localhost:8501` in your browser. FastAPI interactive docs are at `http://127.0.0.1:8000/docs`.

---

## Testing & Evaluation

### Run unit & API tests
```bash
pytest -v
```

### Generate sample bilingual PDFs (English + Telugu)
```bash
python scripts/create_sample_pdfs.py
```
Uses `C:\Windows\Fonts\Nirmala.ttc` on Windows (or pass `--font /path/to/NotoSansTelugu-Regular.ttf` on Linux/macOS) to produce genuine selectable Unicode PDFs in `sample_notes/`.

### Run retrieval & end-to-end evaluation
```bash
# Retrieval-only benchmark (compares Vector-only vs Hybrid across 40 questions; no API key needed):
python -m eval.evaluate

# Full end-to-end benchmark (adds refusal rate, citation check, latency, and review CSV):
python -m eval.evaluate --with-llm
```

### Evaluation Targets vs Measured Results

| Measure | Target | Measured Result |
| --- | --- | --- |
| Correct page in top 5 (Hybrid) | >= 85% | **97.1% (33/34)** — avg 19.0 ms |
| Correct page in top 5 (Vector-only) | Baseline | **94.1% (32/34)** — avg 22.1 ms |
| Answer correct and supported by source | >= 80% | **97.1% (33/34)** *(audited from `eval/llm_review.csv`; Q11 honestly refused when retrieval missed)* |
| Unanswerable questions correctly refused | >= 90% | **100.0% (6/6)** *(refused in matching language: EN / TE / mixed)* |
| Average response time | < 8 s | **3.78 s** (`gemini-3.5-flash-lite`) |

**Breakdown by category (`intfloat/multilingual-e5-small`, Top-5, 9-page bilingual corpus):**

| Category | Vector-only | Hybrid (Vector + BM25 + RRF) |
| --- | ---: | ---: |
| `english` | 100.0% (10/10) | 100.0% (10/10) |
| `telugu` | 100.0% (8/8) | 100.0% (8/8) |
| `mixed` | 100.0% (6/6) | 100.0% (6/6) |
| `cross_lingual_te_on_en` | 80.0% (8/10) | **90.0% (9/10)** |

> *Notes:* Zero hallucinations across all 40 questions. Raw run logged `30/34` parsed citations because Gemini grouped two citations in one bracket (`[a.pdf, p. 3; b.pdf, p. 2]`); the citation parser in `backend/llm.py` has been updated to extract grouped citations (33/34 actual citations present). On larger multi-PDF corpora (>50 pages), expect retrieval Hit@5 to be a harder benchmark — re-run `python -m eval.evaluate --with-llm` whenever you add your own textbook PDFs.

---

## Risks & Mitigations

| Risk | Mitigation in this Repo |
| --- | --- |
| Telugu text extracts as garbled characters from legacy-font PDFs | `backend/pdf_utils.py` detects replacement chars, Private Use Area glyphs, and empty/scanned pages and surfaces clear UI warnings recommending OCR |
| LLM hallucinates facts outside notes | Strict grounding prompt, `[[NOT_FOUND]]` refusal protocol, citation validation against retrieved chunks, and refusal tests in `eval/questions.json` |
| API cost or rate limits | TTL+LRU response cache (`backend/cache.py`), per-session question cap (`MAX_QUESTIONS_PER_SESSION`), spending limit recommendation |
| Free hosting runs out of memory | Lightweight `multilingual-e5-small` default + CPU-only PyTorch wheel in `Dockerfile` |

---

## Deployment Plan (Single Docker Container)

`Dockerfile` and `start.sh` launch **FastAPI** internally on port `8000` and **Streamlit** publicly on `$PORT` (default `7860`).

1. Verify tests pass locally and package versions are recorded in `requirements.txt`.
2. Push this repository to GitHub (verify `.env` and `data/` are excluded via `.gitignore`).
3. Create a service on **Hugging Face Spaces (Docker SDK)** or **Render (Blueprint / `render.yaml`)**.
4. Add your LLM API key (e.g., `GEMINI_API_KEY`) as a secret environment variable — never hardcode it.
5. Deploy, then test PDF upload, English/Telugu/mixed questions, and unanswerable refusals on the live link.
6. Monitor logs for errors and latency, and set a monthly spending cap on your API key.

> **Hosting limits to verify before choosing:** Check current RAM, CPU, pricing, and Docker support on your provider. Free tiers may sleep when idle and erase local container storage on restart (so uploaded PDFs may need to be re-uploaded). For persistent storage, attach a paid disk or switch to a managed vector database.

> **Before sharing your demo link:** Keep file size and per-session question limits enabled, confirm session isolation, and open the live app a few minutes before an interview or demo so it is already awake.

---

## Deliverables & Resume Line

- **Repository:** Code, architecture diagram, `Dockerfile`, unit tests, sample PDFs, and evaluation harness
- **Evaluation report:** Generated in `eval/results.md` and `eval/results.json`
- **Live demo & short demo video:** Record a 60–90 s walkthrough showing upload -> Telugu question on English notes -> citation inspection -> honest refusal -> hybrid vs vector toggle

Resume line (measured on the 34 answerable questions in `eval/questions.json` over the sample bilingual PDFs — update after expanding to your own notes):
> *"Built a Telugu-English RAG study assistant with page citations; retrieved the correct page for **97.1%** of **34** answerable test questions (hybrid RRF vs 94.1% vector-only; cross-lingual Telugu-on-English improved from 80% to 90%)."*

---

## Project Structure

```text
TelEng/
├── backend/
│   ├── config.py        # Environment-backed configuration
│   ├── models.py        # Pydantic request/response schemas
│   ├── tokenizer.py     # Unicode-aware Telugu/English BM25 tokenizer & language detector
│   ├── pdf_utils.py     # PyMuPDF extraction + garbled/scanned Telugu diagnostics
│   ├── chunker.py       # Page-scoped token-aware chunker (300-500 tokens, ~50 overlap)
│   ├── embeddings.py    # Lazy multilingual-e5-small / BGE-M3 embedder
│   ├── store.py         # Per-session Chroma vector store + BM25 index + metadata
│   ├── retriever.py     # Vector-only and Hybrid (RRF) retrieval
│   ├── cache.py         # Thread-safe TTL + LRU response cache
│   ├── llm.py           # Strict prompt builder, injection guard, multi-provider LLM client
│   ├── service.py       # High-level orchestration service
│   └── main.py          # FastAPI app endpoints
├── frontend/
│   └── app.py           # Streamlit UI with privacy notice & citation viewer
├── scripts/
│   ├── create_sample_pdfs.py  # Generates sample English & Telugu Unicode PDFs
│   └── run_local.ps1          # Starts backend + frontend on Windows
├── eval/
│   ├── questions.json   # 40 bilingual test questions (English, Telugu, mixed, unanswerable)
│   └── evaluate.py      # Vector-only vs Hybrid benchmark runner
├── tests/
│   └── test_pipeline.py # Unit & API integration test suite
├── Dockerfile
├── start.sh
├── render.yaml
├── .env.example
└── requirements.txt
```
