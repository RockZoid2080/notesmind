"""NotesMind — AI Personal Study Assistant Application.

Streamlit web UI for document ingestion (PDF, DOCX, TXT, MD, YouTube, Web URLs),
hybrid search RAG query answering, and interactive citation inspection.
"""

import hmac
import html
import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional
import streamlit as st

# Configure structured logging
from config.logging_config import setup_logging, get_logger
setup_logging()
logger = get_logger("notesmind.app")

# Import ingestion, retrieval, and generation modules
from ingestion.router import ingest, detect_source_type
from ingestion.chunker import chunk_text, chunk_by_headers, chunk_by_timestamp
from retrieval.vectorstore import get_or_create_collection, add_chunks
from retrieval.hybrid_search import hybrid_search, clear_bm25_cache
from retrieval.reranker import rerank
from generation.qa_chain import generate_answer

# Page configuration
st.set_page_config(
    page_title="NotesMind — AI Study Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Authentication Gate (Optionally enabled via APP_PASSWORD env var)
def check_password() -> bool:
    """Check password if APP_PASSWORD is set in environment."""
    app_password = os.getenv("APP_PASSWORD")
    if not app_password:
        return True

    def password_entered():
        if hmac.compare_digest(st.session_state.get("password_input", ""), app_password):
            st.session_state["password_correct"] = True
            if "password_input" in st.session_state:
                del st.session_state["password_input"]
        else:
            st.session_state["password_correct"] = False

    if st.session_state.get("password_correct", False):
        return True

    st.markdown("### 🔒 NotesMind Authentication")
    st.text_input(
        "Enter Dashboard Password",
        type="password",
        on_change=password_entered,
        key="password_input"
    )
    if "password_correct" in st.session_state and not st.session_state["password_correct"]:
        st.error("Incorrect password. Access denied.")
    return False

if not check_password():
    st.stop()

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    /* Main container styling */
    .stApp {
        background-color: #0E1117;
        color: #E0E6ED;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header gradient text */
    .main-header {
        background: linear-gradient(135deg, #6EE7B7 0%, #3B82F6 50%, #9333EA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    
    .sub-header {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    
    /* Citation card styling */
    .citation-card {
        background-color: #1E293B;
        border-left: 4px solid #3B82F6;
        border-radius: 6px;
        padding: 12px 16px;
        margin-top: 8px;
        margin-bottom: 8px;
    }
    
    .citation-title {
        color: #60A5FA;
        font-weight: 600;
        font-size: 0.95rem;
    }
    
    .citation-location {
        color: #34D399;
        font-size: 0.85rem;
        font-weight: 500;
    }
    
    .citation-text {
        color: #CBD5E1;
        font-size: 0.9rem;
        margin-top: 6px;
        font-style: italic;
    }
    
    /* Sidebar badge styling */
    .source-badge {
        background: #334155;
        color: #F8FAFC;
        padding: 6px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        margin-bottom: 6px;
        display: block;
    }
</style>
""", unsafe_allow_html=True)


# Source Persistence Management
SOURCES_FILE = os.path.join(".chroma", "sources.json")

def load_persisted_sources() -> List[Dict[str, Any]]:
    """Load list of ingested sources from disk."""
    if os.path.exists(SOURCES_FILE):
        try:
            with open(SOURCES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Failed to load persisted sources: %s", exc)
    return []

def save_persisted_sources(sources: List[Dict[str, Any]]) -> None:
    """Save list of ingested sources to disk."""
    try:
        os.makedirs(".chroma", exist_ok=True)
        with open(SOURCES_FILE, "w", encoding="utf-8") as f:
            json.dump(sources, f, indent=2)
    except Exception as exc:
        logger.warning("Failed to persist sources: %s", exc)


# Persistent Vectorstore Collection
@st.cache_resource
def get_chroma_collection():
    return get_or_create_collection(name="notesmind", persist_directory=".chroma")

collection = get_chroma_collection()


# Initialize Session State
if "chunks" not in st.session_state:
    st.session_state.chunks: List[Dict[str, Any]] = []
    # Hydrate chunks from persistent collection if session state was cleared on page reload
    try:
        total_count = collection.count() if hasattr(collection, "count") else 0
        if total_count > 0:
            logger.info("Restoring %d chunks from vectorstore into session memory", total_count)
            if hasattr(collection, "get"):
                stored = collection.get(include=["documents", "metadatas"])
                if stored and stored.get("documents"):
                    for doc, meta in zip(stored["documents"], stored.get("metadatas") or []):
                        chunk = dict(meta) if meta else {}
                        chunk["text"] = doc
                        st.session_state.chunks.append(chunk)
            elif hasattr(collection, "documents") and hasattr(collection, "metadatas"):
                for doc, meta in zip(collection.documents, collection.metadatas):
                    chunk = dict(meta) if meta else {}
                    chunk["text"] = doc
                    st.session_state.chunks.append(chunk)
    except Exception as exc:
        logger.warning("Failed to restore chunks from vectorstore: %s", exc)

if "ingested_sources" not in st.session_state:
    st.session_state.ingested_sources: List[Dict[str, Any]] = load_persisted_sources()

if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, Any]] = []

if "last_query_time" not in st.session_state:
    st.session_state.last_query_time = 0.0

MAX_FILE_SIZE_MB = 50
MIN_QUERY_INTERVAL = 3.0  # seconds cooldown between queries


def render_citation_cards(cited_chunks: List[Dict[str, Any]]) -> None:
    """Render interactive citation source cards with XSS-safe escaping."""
    for idx, chunk in enumerate(cited_chunks):
        title = html.escape(str(chunk.get("title", "Source")))
        loc = html.escape(str(chunk.get("location_identifier", "")))
        st_type = str(chunk.get("source_type", ""))
        text = html.escape(str(chunk.get("text", "")))
        source_id = str(chunk.get("source_id", ""))

        link_html = ""
        if st_type == "youtube":
            try:
                start_sec = int(float(chunk.get("start_seconds", 0)))
            except (ValueError, TypeError):
                start_sec = 0
            clean_url = source_id.split("&")[0] if "&" in source_id else source_id
            link_url = f"{clean_url}&t={start_sec}s" if "?" in clean_url else f"{clean_url}?t={start_sec}s"
            link_html = f" • <a href='{html.escape(link_url)}' target='_blank' style='color:#60A5FA;'>Jump to Video timestamp</a>"
        elif st_type == "url":
            link_html = f" • <a href='{html.escape(source_id)}' target='_blank' style='color:#60A5FA;'>Open Web Article</a>"

        st.markdown(
            f"""
            <div class='citation-card'>
                <span class='citation-title'>[{idx+1}] {title}</span> 
                <span class='citation-location'>({loc}){link_html}</span>
                <div class='citation-text'>"{text}"</div>
            </div>
            """,
            unsafe_allow_html=True
        )


def process_and_index_source(source_identifier: str, temp_path: Optional[str] = None):
    """Ingest, chunk, embed, and index a new source into session memory and ChromaDB."""
    try:
        target_path = temp_path if temp_path else source_identifier
        source_type = detect_source_type(source_identifier)

        with st.spinner(f"Ingesting & processing {source_type.upper()} source..."):
            raw_segments = ingest(target_path)

            # Apply appropriate chunking strategy based on source type
            if source_type in ["pdf", "docx", "txt_md"]:
                has_headers = any("#" in seg.get("text", "") for seg in raw_segments)
                if has_headers:
                    chunks = chunk_by_headers(raw_segments)
                else:
                    chunks = chunk_text(raw_segments, chunk_size=600, overlap=100)
            elif source_type == "youtube":
                chunks = chunk_by_timestamp(raw_segments, window_seconds=60)
            else:  # URL article
                chunks = chunk_text(raw_segments, chunk_size=600, overlap=100)

            # Fix source_id in chunk metadata for uploaded temp files
            for chunk in chunks:
                if temp_path:
                    chunk["source_id"] = source_identifier

            # Add to vectorstore
            add_chunks(collection, chunks)

            # Store in session state
            st.session_state.chunks.extend(chunks)

            # Record source title and persist metadata
            source_title = chunks[0].get("title", source_identifier) if chunks else source_identifier
            st.session_state.ingested_sources.append({
                "identifier": source_identifier,
                "title": source_title,
                "type": source_type,
                "chunk_count": len(chunks)
            })
            save_persisted_sources(st.session_state.ingested_sources)

            st.sidebar.success(f"✓ Ingested '{source_title}' ({len(chunks)} chunks)")

    except Exception as exc:
        logger.exception("Failed to process source '%s'", source_identifier)
        st.sidebar.error(f"Failed to process source '{source_identifier}': {str(exc)}")


# Sidebar Interface
with st.sidebar:
    st.markdown("<h2 style='color:#6EE7B7;'>🧠 NotesMind</h2>", unsafe_allow_html=True)
    st.markdown("---")

    st.subheader("📥 Add Study Material")
    
    # File Uploader with size limit guard
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files (max 50MB)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            # File size limit check
            if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                st.sidebar.error(f"File '{uploaded_file.name}' exceeds the {MAX_FILE_SIZE_MB}MB size limit.")
                continue

            # Check if already ingested
            already_ingested = any(s["identifier"] == uploaded_file.name for s in st.session_state.ingested_sources)
            if not already_ingested:
                suffix = f".{uploaded_file.name.split('.')[-1]}"
                with tempfile.NamedTemporaryFile("wb", suffix=suffix, delete=False) as tf:
                    tf.write(uploaded_file.getbuffer())
                    temp_path = tf.name

                process_and_index_source(uploaded_file.name, temp_path=temp_path)
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    st.markdown("---")

    # URL Ingestion Form
    with st.form("url_ingest_form", clear_on_submit=True):
        url_input = st.text_input("YouTube or Article URL", placeholder="https://youtube.com/watch?v=... or https://...")
        submit_url = st.form_submit_button("Ingest Link")

        if submit_url and url_input.strip():
            clean_url = url_input.strip()
            already_ingested = any(s["identifier"] == clean_url for s in st.session_state.ingested_sources)
            if not already_ingested:
                process_and_index_source(clean_url)
            else:
                st.info("Source link has already been ingested.")

    st.markdown("---")

    # Ingested Knowledge Base Summary
    st.subheader("📚 Knowledge Base")
    if st.session_state.ingested_sources:
        total_chunks = sum(s["chunk_count"] for s in st.session_state.ingested_sources)
        st.caption(f"Total Sources: {len(st.session_state.ingested_sources)} | Total Chunks: {total_chunks}")

        for s in st.session_state.ingested_sources:
            icon = "📄" if s["type"] in ["pdf", "docx", "txt_md"] else ("🎥" if s["type"] == "youtube" else "🌐")
            safe_title = html.escape(str(s['title']))
            safe_type = html.escape(str(s['type']).upper())
            st.markdown(
                f"<div class='source-badge'>{icon} <b>{safe_title}</b><br/><small>{s['chunk_count']} chunks • {safe_type}</small></div>",
                unsafe_allow_html=True
            )

        # Clear Knowledge Base Button
        st.markdown("---")
        if st.button("🗑️ Clear All Sources", type="secondary", use_container_width=True):
            st.session_state.chunks = []
            st.session_state.ingested_sources = []
            st.session_state.messages = []
            save_persisted_sources([])
            clear_bm25_cache()
            try:
                if hasattr(collection, "delete"):
                    collection.delete(where={})
                elif hasattr(collection, "documents"):
                    collection.documents = []
                    collection.metadatas = []
                    collection.ids = []
                    collection.embeddings = None
                    collection._save()
            except Exception as exc:
                logger.warning("Error clearing vector collection: %s", exc)
            st.success("Knowledge base cleared.")
            st.rerun()
    else:
        st.info("No materials ingested yet. Upload files or paste links above to get started.")


# Main Application Interface
st.markdown("<h1 class='main-header'>NotesMind Assistant</h1>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Hybrid RAG (BM25 + Dense vector search + Cross-Encoder Reranking) across your notes, videos, and articles</div>", unsafe_allow_html=True)

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Render citations if present in message metadata
        if "cited_chunks" in message and message["cited_chunks"]:
            with st.expander("📚 View Cited Sources", expanded=False):
                render_citation_cards(message["cited_chunks"])

# Chat Input Widget with Rate Limiting & Validation
if prompt := st.chat_input("Ask a question about your study materials..."):
    clean_prompt = prompt.strip()
    if not clean_prompt:
        st.warning("Please enter a non-empty question.")
        st.stop()

    # Rate limiting cooldown check
    now = time.time()
    elapsed = now - st.session_state.last_query_time
    if elapsed < MIN_QUERY_INTERVAL:
        wait_seconds = int(MIN_QUERY_INTERVAL - elapsed) + 1
        st.warning(f"Please wait {wait_seconds}s before asking another question.")
        st.stop()
    st.session_state.last_query_time = now

    # Display user prompt
    st.session_state.messages.append({"role": "user", "content": clean_prompt})
    with st.chat_message("user"):
        st.markdown(clean_prompt)

    # Generate assistant answer
    with st.chat_message("assistant"):
        has_chunks = len(st.session_state.chunks) > 0 or (hasattr(collection, "count") and collection.count() > 0)
        if not has_chunks:
            fallback_msg = "Please upload document files or paste YouTube/article links in the sidebar before asking questions!"
            st.warning(fallback_msg)
            st.session_state.messages.append({"role": "assistant", "content": fallback_msg})
        else:
            with st.spinner("Searching knowledge base & generating cited answer..."):
                t_start = time.perf_counter()

                # 1. Hybrid Search (Dense + BM25 with RRF)
                t0 = time.perf_counter()
                hybrid_candidates = hybrid_search(
                    collection=collection,
                    chunks=st.session_state.chunks,
                    query=clean_prompt,
                    top_k=20
                )
                t1 = time.perf_counter()

                # 2. Cross-Encoder Reranking
                top_chunks = rerank(
                    query=clean_prompt,
                    candidates=hybrid_candidates,
                    top_n=5
                )
                t2 = time.perf_counter()

                # 3. LLM QA Generation
                try:
                    result = generate_answer(query=clean_prompt, context_chunks=top_chunks)
                    answer_text = result["answer"]
                    cited_chunks = result["cited_chunks"]
                except Exception as exc:
                    logger.exception("LLM generation failure for query: %s", clean_prompt)
                    answer_text = "I encountered an error generating the answer. Please verify your OpenRouter API key and internet connectivity."
                    cited_chunks = []
                t3 = time.perf_counter()

                logger.info(
                    "Query metrics: retrieval=%.2fs, rerank=%.2fs, llm=%.2fs, total=%.2fs",
                    t1 - t0, t2 - t1, t3 - t2, t3 - t_start
                )

                # Render Answer
                st.markdown(answer_text)

                # Render Interactive Citation Cards
                if cited_chunks:
                    with st.expander("📚 View Cited Sources", expanded=True):
                        render_citation_cards(cited_chunks)

                # Save to session history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "cited_chunks": cited_chunks
                })
