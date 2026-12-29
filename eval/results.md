# Evaluation Results

- **Embedding model:** `intfloat/multilingual-e5-small`
- **Chunking:** 400 tokens, 50 overlap (single-page)
- **Top-K:** 5
- **Corpus:** english_cs_bio_notes.pdf, telugu_study_notes.pdf
- **Questions:** 40 total (34 answerable, 6 unanswerable)

## Retrieval Comparison (Hit@5 — Target >= 85%)

| Mode | Overall Hit@5 | Avg Retrieval Latency |
| --- | ---: | ---: |
| Vector | 94.1% (32/34) | 22.1 ms |
| Hybrid | 97.1% (33/34) | 19.0 ms |

### Breakdown by Category

| Category | Vector-only | Hybrid (Vector + BM25 + RRF) |
| --- | ---: | ---: |
| `cross_lingual_te_on_en` | 80.0% (8/10) | 90.0% (9/10) |
| `english` | 100.0% (10/10) | 100.0% (10/10) |
| `mixed` | 100.0% (6/6) | 100.0% (6/6) |
| `telugu` | 100.0% (8/8) | 100.0% (8/8) |

## End-to-End LLM Evaluation

- **Provider / Model:** `gemini / gemini-3.5-flash-lite`
- **Unanswerable Refusal Rate (target >= 90%):** 100.0% (6/6)
- **Answerable Replies with Citations:** 88.2% (30/34)
- **Avg Response Time (target < 8 s):** 3.78 s
- **Manual grading sheet:** `llm_review.csv` (fill `manual_supported_score_0_or_1` for answer accuracy target >= 80%)
