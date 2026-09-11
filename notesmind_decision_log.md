# NotesMind — Decision Log

Purpose of this document: every non-trivial decision made on this project, the alternatives that were considered, and why the chosen option won. This exists so that (a) you can defend every design choice in an interview without hesitation, and (b) future-you doesn't re-litigate a decision without remembering why it was made the first time.

Format per entry: **Decision → Alternatives considered → Why this one → Tradeoff accepted**

---

## 1. Project domain / use case

**Decision:** A personal study assistant — ingests lecture notes, YouTube lecture videos, and reference articles; lets you ask questions across all of them with citations.

**Alternatives considered:**
- Financial documents/news RAG — rejected as too similar to an existing project on the CV (Financial Intelligence Platform), would look repetitive to a recruiter
- Legal/policy document Q&A — good differentiation, but less personally useful day-to-day, so less motivation to keep building/using it
- Codebase/documentation RAG — strong for ML engineer roles specifically, but less demoable in under 2 minutes to a general interviewer

**Why this one:** Genuinely useful daily (used for actual placement prep), fastest to demo live in an interview (upload something on the spot), and a natural extension of existing NLP project experience without duplicating it.

**Tradeoff accepted:** Less "enterprise-sounding" than a legal/financial RAG system — mitigated by building it with production-grade rigor (hybrid search, reranking, formal eval) rather than relying on the domain to sound impressive.

---

## 2. Framework / stack

**Decision:** Python with LangChain for orchestration.

**Alternatives considered:**
- n8n + Supabase pgvector (no-code/low-code) — already used in a prior project; recruiters for engineering roles want to see code, not workflow automation
- Custom from scratch, no framework — maximum control and understanding, but significantly slower to build and higher risk of reinventing bugs LangChain already solved
- LlamaIndex instead of LangChain — comparable choice; LangChain has broader community adoption and more interview-recognizable name value

**Why this one:** Signals "I can write real orchestration code," widely recognized by recruiters, and fast enough to build a genuinely complete system in the available time.

**Tradeoff accepted:** LangChain abstracts some internals — mitigated by deliberately learning what each abstraction (`Runnable`, chains, retrievers) is doing underneath, not just calling its API blindly, so it can be defended in an interview.

---

## 3. LLM for generation

**Decision:** OpenAI API (`gpt-4o-mini` by default, configurable).

**Alternatives considered:**
- Local via Ollama — free and offline, good "zero-cost" story, but weaker generation quality and adds setup friction for anyone trying the deployed demo
- Claude API — comparable quality; OpenAI chosen for slightly wider tooling/ecosystem familiarity at time of decision
- Support both local + API — most flexible, but more code paths to maintain and test; deferred as a "future work" item rather than core scope

**Why this one:** Reliable, fast, cheap enough at `gpt-4o-mini` pricing for a personal project's query volume, and the most demo-safe option for a live interview.

**Tradeoff accepted:** Ongoing API cost (small) and requires internet access — acceptable since the project is meant to be deployed and shared via a public URL anyway.

---

## 4. Vector store

**Decision:** ChromaDB, persisted to disk.

**Alternatives considered:**
- Qdrant — more "production-grade," but adds operational overhead (running a server/service) that isn't needed to demonstrate retrieval skill
- FAISS — very fast and lightweight, but lower-level (no built-in persistence/metadata filtering out of the box), meaning more custom code for less benefit at this scale

**Why this one:** Zero-config, persists locally, has metadata filtering built in, and is more than sufficient for a personal-scale document collection (hundreds to low thousands of chunks).

**Tradeoff accepted:** Not built for massive scale or distributed deployment — irrelevant at this project's scale, and worth naming explicitly as a "would swap for Qdrant/pgvector at scale" answer in an interview.

---

## 5. Embedding model

**Decision:** `bge-small-en-v1.5` via `sentence-transformers`, run locally.

**Alternatives considered:**
- OpenAI embeddings API — simpler integration, but adds cost and a network dependency purely for embedding, which is unnecessary when strong open models run locally for free
- `all-MiniLM-L6-v2` — also a solid small option; `bge-small` chosen for generally stronger retrieval benchmark performance at a similar size

**Why this one:** Free, runs locally (no API cost or latency for embedding), and "fully local embedding pipeline" is a strong, honest line for a CV/interview.

**Tradeoff accepted:** Slightly lower embedding quality than the largest proprietary models — acceptable given the corpus size and the fact that hybrid search + reranking compensate for weaker raw embedding quality.

---

## 6. Retrieval strategy

**Decision:** Hybrid retrieval — BM25 (sparse/keyword) + dense (embedding) search, merged via Reciprocal Rank Fusion (RRF), followed by cross-encoder reranking.

**Alternatives considered:**
- Dense-only retrieval — simpler to build, but fails on exact keyword/acronym matches (e.g., a specific technical term from lecture notes) that dense embeddings can blur
- Standard RAG vs GraphRAG — GraphRAG considered for multi-hop, cross-document reasoning; rejected because study queries are mostly single-hop lookups, and graph construction adds significant cost/complexity/fragility for a use case that doesn't need it (see full reasoning below)

**Why this one:** Hybrid search directly fixes dense-only's weak point (exact term matches) while keeping semantic matching for paraphrased questions. Reranking on top improves precision on the final shortlist cheaply, since cross-encoders are too slow to run over the full corpus but fine on ~20 candidates.

**Tradeoff accepted:** More moving parts than a single retrieval method — considered worth it because this is the project's main technical differentiator in interviews, and each piece has a concrete, demonstrable "here's a query where this specifically helped" story.

**GraphRAG-specific rationale:** Standard RAG chosen because (a) study queries are mostly single-document/single-hop, (b) graph construction requires an LLM pass over the entire corpus, which is slow and costly for a personal project maintained solo, and (c) a shallow GraphRAG implementation is a worse interview signal than a rigorous standard RAG pipeline with real hybrid search and eval numbers. Noted in the README as a considered-and-deferred "v2" direction for cross-subject synthesis queries.

---

## 7. Source types supported (ingestion scope)

**Decision:** Lecture notes (PDF/DOCX/TXT/MD), YouTube lecture videos (via transcript, with Whisper fallback), and reference articles/URLs.

**Alternatives considered:**
- General-purpose "any URL" tool — more impressive-sounding, but harder to pitch crisply in an interview and scope creeps into open-ended web scraping problems
- Notes-only (original scope) — simpler, but less differentiated from other resume RAG projects
- Twitter/X posts — considered and explicitly rejected (see below)

**Why this one:** All three source types serve one coherent story — "ask questions across everything I'm learning from" — without the project turning into an unscoped universal scraper.

**Tradeoff accepted:** Narrower than a fully general tool — accepted because a tight, coherent pitch demos better than a broad but shallow one.

**Twitter/X decision specifically:** Skipped entirely. X's official API is paid/restrictive for read access, and scraping alternatives (Nitter instances, unofficial scraping) are fragile and carry ToS risk. Manual paste-in was considered as a safer middle ground but was still deprioritized since it doesn't fit the "lecture/article/notes" study narrative as cleanly as the other three sources. This is an explicit, defensible scoping decision, not an oversight.

---

## 8. UI

**Decision:** Streamlit.

**Alternatives considered:**
- Gradio — comparable option for quick ML demo UIs; Streamlit chosen for slightly more flexible layout control for a chat + citation display interface

**Why this one:** Fast to build, free to deploy (Streamlit Community Cloud), and sufficient for a clean chat interface with source citations visible.

**Tradeoff accepted:** Less customizable than a full frontend framework (React, etc.) — irrelevant here since the goal is a functional, demoable interface, not a polished consumer product.

---

## 9. Evaluation

**Decision:** RAGAS framework — faithfulness, answer relevancy, context precision/recall — run against a self-authored 15–20 question eval set.

**Alternatives considered:**
- No formal evaluation, manual spot-checking only — faster, but "I tested it a few times" is a much weaker interview answer than reportable metrics
- Building a fully custom eval harness — more control, but reinvents metrics RAGAS already implements well

**Why this one:** Gives concrete, reportable numbers ("faithfulness score of X, meaning the system rarely hallucinates beyond retrieved context") — this is the single most commonly skipped part of student RAG projects, so it's a strong differentiator.

**Tradeoff accepted:** Eval set of 15–20 questions is small — acceptable for a personal project; worth being upfront in an interview that a production system would need a much larger, continuously updated eval set.

---

## 10. Deployment target

**Decision:** Streamlit Community Cloud or Hugging Face Spaces (free tier) first; AWS considered as a later step.

**Alternatives considered:**
- Local machine only — zero cost, but not shareable via a live link for interviews/recruiters
- AWS (EC2/Lambda) from the start — more "production" sounding, but adds cost and setup overhead before the core product is even proven

**Why this one:** Free, fast to deploy, and gives a shareable public URL — the highest-value outcome for a CV project — before investing time in cloud infrastructure.

**Tradeoff accepted:** Free tiers have resource/uptime limits — acceptable for a demo tool; AWS migration is noted as a natural "next step" to mention in interviews even if not yet built.

---

## 11. Coding style / readability standard

**Decision:** Prioritize simple, human-readable code over cleverness — see full standard in the Agent Build Plan document.

**Rationale:** This project's purpose is partly educational (learning RAG concepts while building) and partly for interview defense (must be able to explain every line). Code that's clever but opaque undermines both goals, even if it's more "impressive" looking.
