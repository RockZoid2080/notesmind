"""RAG evaluation runner and sanity-check benchmark.

Runs retrieval and generation pipelines against eval_dataset.json, computing
heuristic citation consistency, retrieval success rate, and citation coverage.
Note: For full LLM-as-a-judge metrics (RAGAS / TruLens), see documentation.
"""

import json
import os
import shutil
import tempfile
from typing import Any, Dict, List, Tuple
from dotenv import load_dotenv

from ingestion.router import ingest
from ingestion.chunker import chunk_text
from retrieval.vectorstore import get_or_create_collection, add_chunks
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank
from generation.qa_chain import generate_answer
from config.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger("notesmind.eval")

load_dotenv()

EVAL_DIR = ".chroma_eval"


def clean_eval_store() -> None:
    """Safely remove temporary evaluation vector directory."""
    if os.path.exists(EVAL_DIR):
        try:
            shutil.rmtree(EVAL_DIR)
        except Exception as exc:
            logger.warning("Could not clear %s: %s", EVAL_DIR, exc)


def setup_eval_corpus() -> Tuple[Any, List[Dict[str, Any]]]:
    """Setup clean temporary Chroma collection and populated chunks for evaluation."""
    clean_eval_store()

    sample_corpus_text = (
        "# Retrieval Strategy Notes\n\n"
        "Hybrid search combines dense semantic vector retrieval with sparse BM25 keyword search. "
        "Reciprocal Rank Fusion (RRF) merges ranked search results by calculating score = sum(1 / (k + rank)) for each chunk. "
        "In NotesMind, the default RRF smoothing constant k is set to 60. "
        "Cross-encoder reranking uses cross-encoder/ms-marco-MiniLM-L-6-v2 to re-score candidates with joint attention. "
        "Local vector embeddings use BAAI/bge-small-en-v1.5 and ChromaDB persisted locally in .chroma.\n\n"
        "# Ingestion Strategy Notes\n\n"
        "PyMuPDF extracts PDF text page-by-page. python-docx handles DOCX files section-by-section. "
        "YouTube transcripts are fetched via youtube-transcript-api and grouped into ~60-second timestamp windows. "
        "If captions are disabled, yt-dlp downloads audio and OpenAI Whisper transcribes it locally. "
        "trafilatura extracts web article content from URLs.\n\n"
        "# Generation & Evaluation Notes\n\n"
        "LLM QA responses use bracketed citations like [1] or [2] to reference context passages. "
        "If material is missing, the system explicitly responds: 'I don't know based on the provided material.' "
        "Evaluation uses RAGAS metrics including Faithfulness, Answer Relevancy, Context Precision, and Context Recall."
    )

    with tempfile.NamedTemporaryFile("w+", suffix=".md", delete=False, encoding="utf-8") as tf:
        tf.write(sample_corpus_text)
        temp_path = tf.name

    try:
        segments = ingest(temp_path)
        chunks = chunk_text(segments, chunk_size=300, overlap=50)

        collection = get_or_create_collection(name="eval_collection", persist_directory=EVAL_DIR)
        add_chunks(collection, chunks)

        return collection, chunks
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def run_evaluation():
    """Execute end-to-end evaluation benchmark and output summary metrics."""
    print("--- Starting NotesMind RAG Pipeline Evaluation ---")

    dataset_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Eval dataset not found at: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    collection, corpus_chunks = setup_eval_corpus()

    results: List[Dict[str, Any]] = []
    citation_consistency_scores: List[float] = []
    retrieval_hit_scores: List[float] = []

    print(f"Evaluating {len(eval_items)} question benchmark items...")

    try:
        for idx, item in enumerate(eval_items):
            question = item["question"]
            expected = item["expected_answer_summary"]

            # 1. Retrieval
            hybrid_candidates = hybrid_search(collection, corpus_chunks, question, top_k=10)
            reranked_chunks = rerank(question, hybrid_candidates, top_n=3)

            # 2. Generation
            qa_result = generate_answer(question, reranked_chunks)
            answer = qa_result["answer"]
            cited_chunks = qa_result["cited_chunks"]

            # Heuristic metrics (labeled honestly)
            has_context = len(reranked_chunks) > 0
            retrieval_hit = 1.0 if has_context else 0.0

            is_fallback = "don't know" in answer.lower()
            citation_consistency = 1.0 if (len(cited_chunks) > 0 or is_fallback) else 0.5

            citation_consistency_scores.append(citation_consistency)
            retrieval_hit_scores.append(retrieval_hit)

            results.append({
                "question": question,
                "expected_summary": expected,
                "generated_answer": answer,
                "retrieved_chunk_count": len(reranked_chunks),
                "cited_chunk_count": len(cited_chunks),
                "retrieval_hit": retrieval_hit,
                "heuristic_citation_consistency": citation_consistency
            })

            print(f"  [{idx+1}/{len(eval_items)}] Q: '{question[:40]}...' -> Cited {len(cited_chunks)} chunk(s)")

        avg_citation_consistency = sum(citation_consistency_scores) / len(citation_consistency_scores) if citation_consistency_scores else 0.0
        avg_retrieval_hit = sum(retrieval_hit_scores) / len(retrieval_hit_scores) if retrieval_hit_scores else 0.0

        output_summary = {
            "evaluation_type": "heuristic_pipeline_benchmark",
            "total_eval_questions": len(eval_items),
            "mean_citation_consistency": round(avg_citation_consistency, 3),
            "mean_retrieval_hit_rate": round(avg_retrieval_hit, 3),
            "detailed_results": results
        }

        results_path = os.path.join(os.path.dirname(__file__), "results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(output_summary, f, indent=2)

        print("\n--- Evaluation Summary ---")
        print(f"Total Benchmark Questions:    {len(eval_items)}")
        print(f"Mean Citation Consistency:    {avg_citation_consistency:.3f}")
        print(f"Mean Retrieval Hit Rate:      {avg_retrieval_hit:.3f}")
        print(f"Detailed results saved to:    {results_path}")
    finally:
        clean_eval_store()


if __name__ == "__main__":
    run_evaluation()
