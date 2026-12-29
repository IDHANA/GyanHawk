"""Evaluation harness comparing vector-only vs hybrid (vector + BM25 + RRF).

Usage:
  # Retrieval-only benchmark (no LLM API key required):
  python -m eval.evaluate

  # Full end-to-end benchmark including LLM answers, refusals, and latency:
  python -m eval.evaluate --with-llm
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings
from backend.embeddings import SentenceTransformerEmbedder
from backend.llm import HostedLLMClient
from backend.service import StudyAssistantService
from backend.store import SessionStore


def _is_hit(retrieved_sources: list[dict], expected_sources: list[dict]) -> bool:
    expected_set = {(e["filename"], int(e["page"])) for e in expected_sources}
    retrieved_set = {(s["filename"], int(s["page"])) for s in retrieved_sources}
    return bool(expected_set & retrieved_set)


def _format_pct(hits: int, total: int) -> str:
    return f"{(hits / total * 100):.1f}% ({hits}/{total})" if total else "N/A"


def run_evaluation(
    sample_dir: Path,
    questions_path: Path,
    output_dir: Path,
    top_k: int = 5,
    with_llm: bool = False,
    llm_delay_s: float = 4.5,
) -> dict:
    pdfs = sorted(sample_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs found in {sample_dir}. Run scripts/create_sample_pdfs.py first."
        )

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    answerable_qs = [q for q in questions if q.get("answerable", True)]
    unanswerable_qs = [q for q in questions if not q.get("answerable", True)]

    base_settings = Settings()
    embedder = SentenceTransformerEmbedder(
        model_name=base_settings.embedding_model,
        device=base_settings.embedding_device,
    )
    print(f"Loading embedding model: {base_settings.embedding_model}...")
    embedder.warm_up()

    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "embedding_model": base_settings.embedding_model,
        "chunk_size_tokens": base_settings.chunk_size_tokens,
        "chunk_overlap_tokens": base_settings.chunk_overlap_tokens,
        "top_k": top_k,
        "total_questions": len(questions),
        "answerable_questions": len(answerable_qs),
        "unanswerable_questions": len(unanswerable_qs),
        "pdfs": [p.name for p in pdfs],
        "retrieval": {},
        "llm_eval": None,
    }

    import chromadb

    with tempfile.TemporaryDirectory(prefix="teleng_eval_", ignore_cleanup_errors=True) as tmp_dir:
        eval_settings = Settings(
            data_dir=Path(tmp_dir),
            max_questions_per_session=500,
        )
        store = SessionStore(eval_settings.data_dir, chroma_client=chromadb.EphemeralClient())
        llm_client = HostedLLMClient(eval_settings)
        service = StudyAssistantService(
            settings=eval_settings,
            store=store,
            embedder=embedder,
            llm_client=llm_client,
        )

        session_id = "eval-bench"
        for pdf in pdfs:
            res = service.upload_pdf(session_id, pdf.name, pdf.read_bytes())
            print(f"  Indexed {pdf.name}: {res.document.page_count} pages, {res.document.chunk_count} chunks")

        # --- 1. Retrieval comparison: vector-only vs hybrid ---
        for mode in ("vector", "hybrid"):
            hits = 0
            latencies_ms: list[float] = []
            by_cat: dict[str, list[bool]] = defaultdict(list)
            misses: list[dict] = []

            for q in answerable_qs:
                t0 = time.perf_counter()
                chunks = service.retriever.retrieve(
                    session_id=session_id,
                    question=q["question"],
                    mode=mode,
                    top_k=top_k,
                )
                elapsed = (time.perf_counter() - t0) * 1000
                latencies_ms.append(elapsed)

                src_dicts = [{"filename": c.filename, "page": c.page} for c in chunks]
                hit = _is_hit(src_dicts, q["expected_sources"])
                by_cat[q["category"]].append(hit)
                if hit:
                    hits += 1
                else:
                    misses.append(
                        {
                            "id": q["id"],
                            "category": q["category"],
                            "question": q["question"],
                            "expected": q["expected_sources"],
                            "got": src_dicts,
                        }
                    )

            avg_ms = round(sum(latencies_ms) / len(latencies_ms), 1) if latencies_ms else 0.0
            cat_stats = {
                cat: {
                    "hits": sum(vals),
                    "total": len(vals),
                    "hit_rate": round(sum(vals) / len(vals), 4),
                }
                for cat, vals in sorted(by_cat.items())
            }
            report["retrieval"][mode] = {
                "hits": hits,
                "total": len(answerable_qs),
                "hit_rate": round(hits / len(answerable_qs), 4) if answerable_qs else 0.0,
                "avg_latency_ms": avg_ms,
                "by_category": cat_stats,
                "misses": misses,
            }

        # --- 2. Optional end-to-end LLM evaluation ---
        if with_llm:
            if not eval_settings.llm_configured:
                print("\nSkipping --with-llm: LLM API key is not configured in .env.")
            else:
                print(
                    f"\nRunning end-to-end LLM eval ({eval_settings.llm_provider}/{eval_settings.llm_model})..."
                )
                refusals_correct = 0
                citations_present = 0
                total_latencies: list[float] = []
                review_rows: list[dict] = []

                for idx, q in enumerate(questions, start=1):
                    if idx > 1 and llm_delay_s > 0:
                        time.sleep(llm_delay_s)

                    resp = None
                    for attempt in range(4):
                        try:
                            resp = service.ask(
                                session_id=session_id,
                                question=q["question"],
                                mode="hybrid",
                                top_k=top_k,
                            )
                            break
                        except Exception as exc:
                            err_text = str(exc)
                            if ("429" in err_text or "RESOURCE_EXHAUSTED" in err_text) and attempt < 3:
                                wait_s = 35
                                print(f"  [rate limit] {q['id']} attempt {attempt + 1}, sleeping {wait_s}s...")
                                time.sleep(wait_s)
                                continue
                            raise
                    assert resp is not None
                    total_latencies.append(resp.latency_ms)
                    is_answerable = bool(q.get("answerable", True))
                    retrieved_hit = (
                        _is_hit(
                            [{"filename": s.filename, "page": s.page} for s in resp.sources],
                            q["expected_sources"],
                        )
                        if is_answerable
                        else None
                    )
                    if not is_answerable and resp.not_found:
                        refusals_correct += 1
                    if is_answerable and resp.citations and not resp.not_found:
                        citations_present += 1

                    status = (
                        "REFUSED"
                        if (not is_answerable and resp.not_found)
                        else ("MISS-REFUSE" if not is_answerable else f"cites={len(resp.citations)}")
                    )
                    print(f"  [{idx:02d}/{len(questions)}] {q['id']} ({q['category']}) -> {status} ({resp.latency_ms:.0f} ms)")

                    review_rows.append(
                        {
                            "id": q["id"],
                            "category": q["category"],
                            "answerable": is_answerable,
                            "question": q["question"],
                            "reference_answer": q.get("reference_answer", ""),
                            "model_answer": resp.answer,
                            "not_found": resp.not_found,
                            "citations": "; ".join(f"{c.filename}:p.{c.page}" for c in resp.citations),
                            "top5_hit": retrieved_hit,
                            "latency_ms": resp.latency_ms,
                            "manual_supported_score_0_or_1": "",
                        }
                    )

                csv_path = output_dir / "llm_review.csv"
                with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(review_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(review_rows)

                avg_total_s = round(
                    (sum(total_latencies) / len(total_latencies)) / 1000.0, 2
                )
                report["llm_eval"] = {
                    "provider": eval_settings.llm_provider,
                    "model": eval_settings.llm_model,
                    "refusal_correct": refusals_correct,
                    "refusal_total": len(unanswerable_qs),
                    "refusal_rate": round(refusals_correct / len(unanswerable_qs), 4)
                    if unanswerable_qs
                    else 0.0,
                    "citations_present": citations_present,
                    "answerable_total": len(answerable_qs),
                    "avg_response_time_s": avg_total_s,
                    "review_csv": str(csv_path),
                }

    # Save JSON + Markdown summary
    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Evaluation Results",
        "",
        f"- **Embedding model:** `{report['embedding_model']}`",
        f"- **Chunking:** {report['chunk_size_tokens']} tokens, {report['chunk_overlap_tokens']} overlap (single-page)",
        f"- **Top-K:** {report['top_k']}",
        f"- **Corpus:** {', '.join(report['pdfs'])}",
        f"- **Questions:** {report['total_questions']} total ({report['answerable_questions']} answerable, {report['unanswerable_questions']} unanswerable)",
        "",
        "## Retrieval Comparison (Hit@5 — Target >= 85%)",
        "",
        "| Mode | Overall Hit@5 | Avg Retrieval Latency |",
        "| --- | ---: | ---: |",
    ]
    for mode in ("vector", "hybrid"):
        r = report["retrieval"][mode]
        md_lines.append(
            f"| {mode.capitalize()} | {_format_pct(r['hits'], r['total'])} | {r['avg_latency_ms']:.1f} ms |"
        )

    md_lines.extend(
        [
            "",
            "### Breakdown by Category",
            "",
            "| Category | Vector-only | Hybrid (Vector + BM25 + RRF) |",
            "| --- | ---: | ---: |",
        ]
    )
    cats = sorted(report["retrieval"]["hybrid"]["by_category"].keys())
    for cat in cats:
        v = report["retrieval"]["vector"]["by_category"][cat]
        h = report["retrieval"]["hybrid"]["by_category"][cat]
        md_lines.append(
            f"| `{cat}` | {_format_pct(v['hits'], v['total'])} | {_format_pct(h['hits'], h['total'])} |"
        )

    if report["llm_eval"]:
        le = report["llm_eval"]
        md_lines.extend(
            [
                "",
                "## End-to-End LLM Evaluation",
                "",
                f"- **Provider / Model:** `{le['provider']} / {le['model']}`",
                f"- **Unanswerable Refusal Rate (target >= 90%):** {_format_pct(le['refusal_correct'], le['refusal_total'])}",
                f"- **Answerable Replies with Citations:** {_format_pct(le['citations_present'], le['answerable_total'])}",
                f"- **Avg Response Time (target < 8 s):** {le['avg_response_time_s']:.2f} s",
                f"- **Manual grading sheet:** `{Path(le['review_csv']).name}` (fill `manual_supported_score_0_or_1` for answer accuracy target >= 80%)",
            ]
        )
    else:
        md_lines.extend(
            [
                "",
                "## End-to-End LLM Evaluation",
                "",
                "_Not run yet. Set your API key in `.env` and run `python -m eval.evaluate --with-llm`._",
            ]
        )

    md_text = "\n".join(md_lines) + "\n"
    md_path = output_dir / "results.md"
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"Saved: {json_path} and {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Telugu-English RAG retrieval and answers.")
    parser.add_argument("--sample-dir", type=Path, default=ROOT / "sample_notes")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "eval")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument(
        "--llm-delay",
        type=float,
        default=4.5,
        help="Seconds to pause between LLM calls to respect free-tier RPM limits.",
    )
    args = parser.parse_args()

    run_evaluation(
        sample_dir=args.sample_dir,
        questions_path=args.questions,
        output_dir=args.out_dir,
        top_k=args.top_k,
        with_llm=args.with_llm,
        llm_delay_s=args.llm_delay,
    )


if __name__ == "__main__":
    main()
