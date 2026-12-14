# syntax=docker/dockerfile:1

FROM python:3.11-slim AS runtime

# Prevent .pyc creation, enable unbuffered logs, and set predictable Hugging Face cache path.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    MODEL_NAME=distilbert/distilbert-base-uncased-finetuned-sst-2-english \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# Copy dependency manifest first to maximize Docker build layer caching.
COPY requirements.txt .

# Install CPU-only PyTorch and runtime Python dependencies without caching wheels.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Pre-download tokenizer and model weights into HF_HOME during image build for fast, offline-safe startup.
RUN mkdir -p "${HF_HOME}" \
    && python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; import os; m = os.environ['MODEL_NAME']; AutoTokenizer.from_pretrained(m); AutoModelForSequenceClassification.from_pretrained(m)"

# Copy application source after dependencies and model cache layers.
COPY app/ ./app/

# Create and switch to a non-root user owning /app and the model cache directory.
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Run a single Uvicorn worker initially so the model is loaded only once per container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
