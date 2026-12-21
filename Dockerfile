FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    KR_ENV=production \
    KR_AUTH_MODE=api_key \
    KR_ALLOW_BYOK=false \
    KR_HOST=0.0.0.0 \
    KR_PORT=8000 \
    KR_DATA_DIR=/app/data \
    KR_DATABASE_PATH=/app/data/knowledge_radar.db \
    KR_EMBEDDING_CACHE_DIR=/app/models \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra ui --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --extra ui

# Pre-download default FastEmbed ONNX model into the same cache used at runtime for embeddings and tokenizer.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/app/models')"

RUN mkdir -p /app/data /app/models && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Non-loopback bind requires KR_API_KEYS_JSON at runtime; startup fails closed if omitted.
CMD ["uvicorn", "knowledge_radar.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
