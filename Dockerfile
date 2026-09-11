# ─────────────────────────────────────────────
#  NotesMind — AI Personal Study Assistant
#  Dockerfile
# ─────────────────────────────────────────────

# Use a slim Python 3.11 base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies needed by:
#   - pymupdf  (libmupdf / libgl)
#   - yt-dlp   (ffmpeg for audio)
#   - chromadb (sqlite3 via libsqlite3-dev)
#   - curl     (healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user for security
RUN useradd --create-home --shell /bin/bash notesmind
WORKDIR /app

# Install Python dependencies first (layer-cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Pre-download sentence-transformers models at build time so the container
# starts instantly without downloading on first run.
# Uses the default model used by chromadb + the cross-encoder reranker.
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Copy application source code
COPY --chown=notesmind:notesmind . .

# Create persistent data directories and set ownership
RUN mkdir -p /app/.chroma /app/downloads \
    && chown -R notesmind:notesmind /app

# Switch to non-root user
USER notesmind

# Expose Streamlit port
EXPOSE 8501

# Health check — pings the Streamlit health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default command: run the Streamlit app
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
