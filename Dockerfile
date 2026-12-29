# =============================================================================
# Single-container deployment: FastAPI (internal :8000) + Streamlit (public)
# Works on Hugging Face Spaces (PORT=7860) and Render (sets PORT automatically).
# =============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data \
    BACKEND_HOST=127.0.0.1 \
    BACKEND_PORT=8000 \
    API_BASE_URL=http://127.0.0.1:8000 \
    HF_HOME=/app/.cache/huggingface \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install minimal runtime tools (curl for health check in start.sh)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image smaller on free tiers
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install Python dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application code
COPY .streamlit/ ./.streamlit/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY start.sh .
RUN chmod +x /app/start.sh

# Create writable data & cache dirs (Hugging Face Spaces runs as UID 1000)
RUN mkdir -p /app/data /app/.cache/huggingface && \
    chmod -R 777 /app/data /app/.cache

EXPOSE 7860

CMD ["/app/start.sh"]
