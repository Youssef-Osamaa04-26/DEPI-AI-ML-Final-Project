# Cloud/Backend (Kerelos): container image for the FastAPI service.
# Build from the PROJECT ROOT (not from inside docker/):
#   docker build -f docker/Dockerfile -t rag-support-api .
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Run as a normal user instead of root
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
RUN mkdir -p /app/data/monitoring && chown -R appuser:appuser /app

# 1) Dependencies first: Docker re-uses this layer until requirements-api.txt changes
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# 2) Project code (what is skipped is listed in .dockerignore)
COPY --chown=appuser:appuser . .

USER appuser
EXPOSE 8000

# Docker-level health check (Azure App Service uses its own probe, see docs/deployment.md)
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.getenv('PORT', '8000'), timeout=3)"

# ONE worker on purpose: the real pipeline loads the models into RAM, so more workers = more RAM.
# "exec" makes uvicorn the main process so it receives the stop signal and shuts down cleanly.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]