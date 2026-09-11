# NotesMind — AI Personal Study Assistant

**NotesMind** is a production-grade Retrieval-Augmented Generation (RAG) study assistant designed to ingest lecture notes (PDF/DOCX/TXT/MD), YouTube lecture videos (via transcript with Whisper fallback), and web articles/URLs, providing hybrid semantic search, cross-encoder reranking, and strictly context-grounded Q&A with source citations.

---

## 🏛️ Architecture Overview

```
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                            1. INGESTION LAYER                               │
 │                                                                             │
 │  PDF / DOCX / TXT / MD ──► PyMuPDF / docx loader ──┐                        │
 │  YouTube Videos        ──► Transcript / Whisper ────┼──► Router ──► Chunker │
 │  Web Articles / URLs   ──► Trafilatura           ──┘                        │
 └──────────────────────────────────────────────────┬──────────────────────────┘
                                                    │ Standardized Chunks + Metadata
                                                    ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                            2. RETRIEVAL LAYER                               │
 │                                                                             │
 │    BM25 Sparse Keyword Search ──┐                                           │
 │                                 ├──► Reciprocal Rank ──► Cross-Encoder     │
 │    Dense Vector Search          │    Fusion (RRF)        Reranker           │
 │    (bge-small-en-v1.5 + Chroma)──┘                         (ms-marco-MiniLM) │
 └──────────────────────────────────────────────────┬──────────────────────────┘
                                                    │ Top Reranked Passages
                                                    ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                           3. GENERATION & UI LAYER                          │
 │                                                                             │
 │    Context-Grounded Prompt ──► OpenRouter API (openrouter/free) ──► UI     │
 │    (Strict [1], [2] Citations)                                  Streamlit   │
 └─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Key Features

- **Multi-Source Ingestion**:
  - **Documents**: Page-aware PDF parsing (PyMuPDF), section-aware DOCX parsing (`python-docx`), and markdown header splitting.
  - **YouTube Videos**: Captions fetched via `youtube-transcript-api` grouped into ~60s timestamp windows, with fallback to `yt-dlp` + local Whisper audio transcription.
  - **Web Articles**: Boilerplate removal and clean text extraction via `trafilatura`.
- **Hybrid Retrieval Pipeline**:
  - **Dense Search**: `BAAI/bge-small-en-v1.5` embeddings stored in disk-persisted ChromaDB.
  - **Sparse Search**: `rank-bm25` keyword retrieval over ingested text corpus.
  - **Rank Fusion**: Reciprocal Rank Fusion (RRF) with $k=60$ smoothing to merge dense and keyword search shortlists.
  - **Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder for final top passage selection.
- **Strict Citation QA**:
  - Answers are strictly anchored to retrieved context passages.
  - Automatic citation extraction mapping bracketed numbers `[1]`, `[2]` directly to source titles, page numbers, YouTube timestamps, and article URLs.
  - Explicit fallback: responds *"I don't know based on the provided material."* if context is uninformative.
- **Evaluation Benchmark**:
  - Evaluation runner in `eval/run_ragas_eval.py` assessing Faithfulness and Context Precision against `eval/eval_dataset.json`.

---

## ⚡ Quick Start & Setup

### 1. Prerequisites
- Python 3.10+
- OpenRouter API key (or OpenAI API key)

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/your-username/notesmind.git
cd notesmind

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env` and fill in your API credentials:
```bash
cp .env.example .env
```
In `.env`:
```env
OPENAI_API_KEY=sk-or-v1-...
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openrouter/free
```

### 4. Running the Web Application
Launch the Streamlit interface:
```bash
streamlit run app.py
```

### 5. Running Ingestion & Evaluation Tests
```bash
# Smoke test for ingestion pipeline
python ingestion/smoke_test.py

# Run RAG evaluation suite
python eval/run_ragas_eval.py

# Run unit tests
pytest tests/
```

---

## 📖 Design Decisions

All architectural design choices and tradeoffs are documented in detail in [decision_log.md](file:///e:/project/notesmind/decision_log.md). Highlights include:
- **Why LangChain + Custom Orchestration**: Signals real orchestration skill for engineering roles while using robust abstractions.
- **Why Hybrid RRF + Reranking**: Fixes dense retrieval failures on exact acronyms/keywords while keeping semantic vector matching.
- **Why ChromaDB + Local Embeddings**: Zero-config, persisted, zero API cost for embedding generation.

---

## 🔮 Future Work & Deferred Features

1. **GraphRAG Integration (v2)**: Considered and deferred for initial scope. Standard RAG with hybrid search was prioritized because study queries are primarily single-hop lookups. GraphRAG remains a natural future extension for cross-subject multi-hop synthesis.
2. **Twitter/X Ingestion**: Explicitly skipped due to restrictive API read access and scraper fragility. Manual text paste handles short reference posts safely without ToS risks.
