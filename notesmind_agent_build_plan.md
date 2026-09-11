# NotesMind — AI Agent Build Plan

This document is written to be handed directly to an AI coding agent (e.g. Claude Code) as an implementation spec. It assumes the agent has read `notesmind_decision_log.md` for the *why* behind each choice — this document is the *what* and *how*, broken into concrete, checkable tasks.

---

## 0. Ground rules for the agent (read first, apply to every task)

1. **Readability over cleverness.** No one-liner tricks, no unnecessary comprehensions-of-comprehensions, no premature abstraction. If a junior developer (or an interviewer skimming the code) can't understand a function in 20 seconds, simplify it.
2. **Every function gets a docstring** stating: what it does, its parameters, and its return value. One or two sentences is enough — no need for exhaustive Sphinx-style docs.
3. **Type hints on all function signatures.** This project is a learning tool as much as a portfolio piece — type hints make intent explicit.
4. **Small functions, single responsibility.** If a function is doing more than one clear thing, split it.
5. **Meaningful names over short names.** `chunk_documents_by_header()` not `chunk_docs()`; `retrieved_chunks` not `res`.
6. **Comments explain *why*, not *what*.** Don't write `# increment i` above `i += 1`. Do write `# overlap prevents context loss at chunk boundaries` where a choice isn't self-evident.
7. **No premature optimization.** Correctness and clarity first; this is a personal-scale project, not a high-throughput service.
8. **Every module should be runnable/testable in isolation** (e.g., `python ingestion/loader.py` should be able to run a small smoke test on a sample file) — this makes debugging and demoing easier.
9. **If a new architectural decision is needed that isn't already covered in the decision log, stop and flag it** rather than silently choosing — decisions should be recorded, not buried in code.
10. **Use `.env` for all API keys and secrets.** Never hardcode a key. Always update `.env.example` when a new key is introduced.

---

## 1. Repository setup

**Task 1.1** — Initialize repo structure:
```
notesmind/
├── app.py
├── ingestion/
│   ├── __init__.py
│   ├── loader.py
│   ├── youtube_loader.py
│   ├── url_loader.py
│   ├── router.py
│   └── chunker.py
├── retrieval/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── hybrid_search.py
│   └── reranker.py
├── generation/
│   ├── __init__.py
│   └── qa_chain.py
├── eval/
│   ├── eval_dataset.json
│   └── run_ragas_eval.py
├── tests/
│   └── (one test file per module, mirroring structure above)
├── requirements.txt
├── .env.example
├── README.md
└── decision_log.md   (copy of the decision log, kept alongside the code)
```

**Task 1.2** — Set up `requirements.txt` with pinned major versions for: `langchain`, `chromadb`, `sentence-transformers`, `rank-bm25`, `openai`, `streamlit`, `pymupdf`, `python-docx`, `youtube-transcript-api`, `yt-dlp`, `trafilatura`, `ragas`, `python-dotenv`.

**Task 1.3** — Create `.env.example` with placeholder `OPENAI_API_KEY=your_key_here`.

**Checkpoint:** `pip install -r requirements.txt` succeeds in a clean virtual environment.

---

## 2. Ingestion layer

**Task 2.1 — `ingestion/loader.py`**
- `load_pdf(path: str) -> list[dict]` — returns list of `{text, page_number}` using PyMuPDF
- `load_docx(path: str) -> list[dict]` — returns list of `{text, section}` using python-docx
- `load_text_or_markdown(path: str) -> list[dict]` — returns `{text}` for TXT/MD

**Task 2.2 — `ingestion/youtube_loader.py`**
- `get_transcript(video_url: str) -> list[dict]` — try `youtube-transcript-api` first, returns `{text, start_seconds}` per caption segment
- `transcribe_with_whisper(video_url: str) -> list[dict]` — fallback: download audio via `yt-dlp`, transcribe via Whisper, return same shape as above
- `load_youtube(video_url: str) -> list[dict]` — tries transcript first, falls back to Whisper, raises a clear error if both fail

**Task 2.3 — `ingestion/url_loader.py`**
- `load_article(url: str) -> dict` — use `trafilatura` to extract clean main text + title; raise a clear error on paywall/empty extraction rather than ingesting garbage

**Task 2.4 — `ingestion/router.py`**
- `detect_source_type(source: str) -> str` — returns `"pdf" | "docx" | "txt_md" | "youtube" | "url"` based on file extension or URL pattern
- `ingest(source: str) -> list[dict]` — routes to the correct loader, attaches unified metadata (see schema in decision log #7), returns raw text segments ready for chunking

**Task 2.5 — `ingestion/chunker.py`**
- `chunk_text(segments: list[dict], chunk_size: int = 600, overlap: int = 100) -> list[dict]` — recursive character-based chunking for notes/articles
- `chunk_by_headers(segments: list[dict]) -> list[dict]` — header-aware chunking for structured notes
- `chunk_by_timestamp(segments: list[dict], window_seconds: int = 60) -> list[dict]` — groups YouTube transcript segments into ~60-second windows, preserving start timestamp per chunk

**Checkpoint:** Write a small script (`ingestion/smoke_test.py`, not part of the main app) that ingests one sample of each source type and prints resulting chunk count + a sample chunk with metadata. All three should produce non-empty, readable chunks.

---

## 3. Retrieval layer

**Task 3.1 — `retrieval/embeddings.py`**
- `get_embedding_model() -> SentenceTransformer` — loads `bge-small-en-v1.5` once (cache/singleton pattern, not reloaded per call)
- `embed_texts(texts: list[str]) -> list[list[float]]` — batch embedding function

**Task 3.2 — `retrieval/vectorstore.py`**
- `get_or_create_collection(name: str) -> chromadb.Collection` — persisted ChromaDB collection
- `add_chunks(collection, chunks: list[dict])` — embeds and stores chunks with metadata
- `dense_search(collection, query: str, top_k: int = 20) -> list[dict]` — returns top-k chunks by embedding similarity

**Task 3.3 — `retrieval/hybrid_search.py`**
- `bm25_search(chunks: list[dict], query: str, top_k: int = 20) -> list[dict]` — keyword search over stored chunk texts
- `reciprocal_rank_fusion(dense_results: list[dict], bm25_results: list[dict], k: int = 60) -> list[dict]` — merges both ranked lists into one, standard RRF formula (`score = sum(1 / (k + rank))` per chunk across lists)
- `hybrid_search(collection, chunks: list[dict], query: str, top_k: int = 20) -> list[dict]` — orchestrates the above

**Task 3.4 — `retrieval/reranker.py`**
- `get_reranker_model()` — loads `cross-encoder/ms-marco-MiniLM-L-6-v2`
- `rerank(query: str, candidates: list[dict], top_n: int = 5) -> list[dict]` — scores each candidate against the query, returns top-n reordered

**Checkpoint:** Given a hardcoded test query with a known relevant chunk, confirm dense-only search sometimes misses it (e.g., an exact acronym match) and hybrid + rerank successfully surfaces it. This proves the pipeline improvement, not just that it runs.

---

## 4. Generation layer

**Task 4.1 — `generation/qa_chain.py`**
- `build_prompt(query: str, context_chunks: list[dict]) -> str` — constructs a prompt that: includes numbered context chunks with their source metadata, instructs the model to answer only from provided context, instructs it to say "I don't know based on the provided material" if the answer isn't present, and instructs it to cite which numbered chunk(s) it used
- `generate_answer(query: str, context_chunks: list[dict], model: str = "gpt-4o-mini") -> dict` — calls OpenAI API, returns `{answer, cited_chunks}`

**Checkpoint:** Ask a question with no relevant chunks in the corpus — confirm the system responds with an explicit "I don't know" rather than fabricating an answer.

---

## 5. UI layer

**Task 5.1 — `app.py`**
- File/link upload widget (accepts PDF/DOCX/TXT/MD upload, or a pasted YouTube/article URL)
- Chat interface using Streamlit session state to persist conversation history
- Below each answer, display cited source chunks with a clickable link back to the source (PDF page reference, YouTube timestamp link, or article URL)
- A sidebar showing what's currently ingested (list of source titles)

**Checkpoint:** Full manual walkthrough — upload a note, paste a YouTube link, paste an article link, ask a question that spans two sources, confirm citations are correct and clickable.

---

## 6. Evaluation layer

**Task 6.1** — Manually author `eval/eval_dataset.json`: 15–20 `{question, expected_answer_summary, source}` entries drawn from real ingested content.

**Task 6.2 — `eval/run_ragas_eval.py`**
- Runs the full pipeline (retrieval + generation) against each eval question
- Computes RAGAS faithfulness, answer relevancy, context precision, context recall
- Outputs a simple results table (printed or saved to `eval/results.json`)

**Checkpoint:** Eval script runs end-to-end and produces real numbers, not placeholders.

---

## 7. Deployment

**Task 7.1** — Ensure `.env` is gitignored; confirm `.env.example` is complete and accurate.

**Task 7.2** — Deploy to Streamlit Community Cloud (or Hugging Face Spaces): connect repo, set `OPENAI_API_KEY` as a secret in the platform's settings, verify the deployed app matches local behavior.

**Checkpoint:** A working public URL, tested fresh (not just "it worked locally").

---

## 8. Documentation

**Task 8.1 — `README.md`** should include: project description, architecture diagram (text-based is fine), setup instructions, a "Design Decisions" section that links to/summarizes `decision_log.md`, and a "Future Work" section explicitly mentioning GraphRAG and Twitter/X ingestion as considered-and-deferred, not forgotten.

**Task 8.2** — Copy `notesmind_decision_log.md` into the repo root as `decision_log.md` so it ships with the code, not just as a personal reference doc.

---

## Suggested execution order for the agent

Tasks 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8, in that order, with the checkpoint at the end of each section treated as a hard gate — do not proceed to the next section until the current checkpoint passes. This mirrors the phased learning plan (`notesmind_build_learning_plan.md`), so building and learning stay in lockstep.
