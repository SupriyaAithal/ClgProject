# AutoRAG Flask (simple_web_interface) — production image with gunicorn
# Build from repository root: docker build -t autorag .

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    CHROMA_TELEMETRY_ENABLED=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (layer cached when requirements unchanged)
COPY AutoRAG/requirements.txt AutoRAG/requirements-docker.txt /tmp/autorag-reqs/
RUN pip install --upgrade pip && \
    pip install -r /tmp/autorag-reqs/requirements-docker.txt && \
    python -m spacy download en_core_web_sm && \
    rm -rf /tmp/autorag-reqs

COPY . /app/

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /home/appuser/.cache

USER appuser

ENV HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app/AutoRAG

EXPOSE 8888

# Allow time for heavy imports on first request
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8888/ >/dev/null || exit 1

CMD ["gunicorn", \
     "--chdir", "/app/AutoRAG", \
     "--bind", "0.0.0.0:8888", \
     "--workers", "1", \
     "--timeout", "600", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "simple_web_interface:app"]
