"""NotesMind — AI Personal Study Assistant Application.

Streamlit web UI for document ingestion (PDF, DOCX, TXT, MD, YouTube, Web URLs),
hybrid search RAG query answering, and interactive citation inspection.
"""

import os
import tempfile
from typing import Any, Dict, List
import streamlit as st

# Import ingestion, retrieval, and generation modules
from ingestion.router import ingest, detect_source_type
from ingestion.chunker import chunk_text, chunk_by_headers, chunk_by_timestamp
from retrieval.vectorstore import get_or_create_collection, add_chunks
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank
from generation.qa_chain import generate_answer

# Page configuration
st.set_page_config(
    page_title="NotesMind — AI Study Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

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


# Initialize Session State
if "chunks" not in st.session_state:
    st.session_state.chunks: List[Dict[str, Any]] = []

if "ingested_sources" not in st.session_state:
    st.session_state.ingested_sources: List[Dict[str, str]] = []

if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, Any]] = []

# Persistent Vectorstore Collection
@st.cache_resource
def get_chroma_collection():
    return get_or_create_collection(name="notesmind", persist_directory=".chroma")

collection = get_chroma_collection()


def process_and_index_source(source_identifier: str, temp_path: str = None):
    """Ingest, chunk, embed, and index a new source into session memory and ChromaDB."""
    try:
        target_path = temp_path if temp_path else source_identifier
        source_type = detect_source_type(source_identifier)

        with st.spinner(f"Ingesting & processing {source_type.upper()} source..."):
            raw_segments = ingest(target_path)

            # Apply appropriate chunking strategy based on source type
            if source_type in ["pdf", "docx", "txt_md"]:
                # Check for header chunking vs character chunking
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

            # Record source title
            source_title = chunks[0].get("title", source_identifier) if chunks else source_identifier
            st.session_state.ingested_sources.append({
                "identifier": source_identifier,
                "title": source_title,
                "type": source_type,
                "chunk_count": len(chunks)
            })

            st.sidebar.success(f"✓ Ingested '{source_title}' ({len(chunks)} chunks)")

    except Exception as exc:
        st.sidebar.error(f"Failed to process source '{source_identifier}': {str(exc)}")


# Sidebar Interface
with st.sidebar:
    st.markdown("<h2 style='color:#6EE7B7;'>🧠 NotesMind</h2>", unsafe_allow_html=True)
    st.markdown("---")

    st.subheader("📥 Add Study Material")
    
    # File Uploader
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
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
            already_ingested = any(s["identifier"] == url_input.strip() for s in st.session_state.ingested_sources)
            if not already_ingested:
                process_and_index_source(url_input.strip())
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
            st.markdown(
                f"<div class='source-badge'>{icon} <b>{s['title']}</b><br/><small>{s['chunk_count']} chunks • {s['type'].upper()}</small></div>",
                unsafe_allow_html=True
            )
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
                for idx, chunk in enumerate(message["cited_chunks"]):
                    title = chunk.get("title", "Source")
                    loc = chunk.get("location_identifier", "")
                    st_type = chunk.get("source_type", "")
                    text = chunk.get("text", "")
                    source_id = chunk.get("source_id", "")

                    # Create clickable URL reference if applicable
                    link_html = ""
                    if st_type == "youtube":
                        start_sec = int(float(chunk.get("start_seconds", 0)))
                        clean_url = source_id.split("&")[0] if "&" in source_id else source_id
                        link_url = f"{clean_url}&t={start_sec}s" if "?" in clean_url else f"{clean_url}?t={start_sec}s"
                        link_html = f" • <a href='{link_url}' target='_blank' style='color:#60A5FA;'>Jump to Video timestamp</a>"
                    elif st_type == "url":
                        link_html = f" • <a href='{source_id}' target='_blank' style='color:#60A5FA;'>Open Web Article</a>"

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

# Chat Input Widget
if prompt := st.chat_input("Ask a question about your study materials..."):
    # Display user prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant answer
    with st.chat_message("assistant"):
        if not st.session_state.chunks and collection.count() == 0:
            fallback_msg = "Please upload document files or paste YouTube/article links in the sidebar before asking questions!"
            st.warning(fallback_msg)
            st.session_state.messages.append({"role": "assistant", "content": fallback_msg})
        else:
            with st.spinner("Searching knowledge base & generating cited answer..."):
                # 1. Hybrid Search (Dense + BM25 with RRF)
                hybrid_candidates = hybrid_search(
                    collection=collection,
                    chunks=st.session_state.chunks,
                    query=prompt,
                    top_k=20
                )

                # 2. Cross-Encoder Reranking
                top_chunks = rerank(
                    query=prompt,
                    candidates=hybrid_candidates,
                    top_n=5
                )

                # 3. LLM QA Generation
                result = generate_answer(query=prompt, context_chunks=top_chunks)
                answer_text = result["answer"]
                cited_chunks = result["cited_chunks"]

                # Render Answer
                st.markdown(answer_text)

                # Render Interactive Citation Cards
                if cited_chunks:
                    with st.expander("📚 View Cited Sources", expanded=True):
                        for idx, chunk in enumerate(cited_chunks):
                            title = chunk.get("title", "Source")
                            loc = chunk.get("location_identifier", "")
                            st_type = chunk.get("source_type", "")
                            text = chunk.get("text", "")
                            source_id = chunk.get("source_id", "")

                            link_html = ""
                            if st_type == "youtube":
                                start_sec = int(float(chunk.get("start_seconds", 0)))
                                clean_url = source_id.split("&")[0] if "&" in source_id else source_id
                                link_url = f"{clean_url}&t={start_sec}s" if "?" in clean_url else f"{clean_url}?t={start_sec}s"
                                link_html = f" • <a href='{link_url}' target='_blank' style='color:#60A5FA;'>Jump to Video timestamp</a>"
                            elif st_type == "url":
                                link_html = f" • <a href='{source_id}' target='_blank' style='color:#60A5FA;'>Open Web Article</a>"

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

                # Save to session history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "cited_chunks": cited_chunks
                })
