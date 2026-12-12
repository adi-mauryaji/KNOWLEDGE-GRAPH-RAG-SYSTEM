# FastAPI + the ingestion worker. Build context is the repository root:
#   docker compose build backend
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HOME=/home/app/.cache/huggingface

# A non-root user owns the code and the model cache. The image itself is read-only at
# run time; only /app/uploads and $HF_HOME are written, and both are volumes.
RUN useradd --create-home --uid 10001 app

WORKDIR /app

# torch comes from PyTorch's own CPU index. The default PyPI wheel bundles the CUDA
# runtime (about 2.5 GB installed) and nothing in this project uses a GPU; installing
# it first means sentence-transformers finds torch already satisfied and does not pull
# the CUDA build in behind it. Pinned to the version the laptop's venv runs.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1+cpu

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY docker/wait_for_services.py /usr/local/bin/wait_for_services.py
COPY docker/entrypoint-backend.sh /usr/local/bin/entrypoint-backend.sh
RUN chmod +x /usr/local/bin/entrypoint-backend.sh

# The tests ship with the image on purpose: `docker compose exec backend python -m
# pytest tests/unit -q` then runs the suite against the real databases.
COPY --chown=app:app backend/ /app/

RUN mkdir -p /app/uploads && chown app:app /app/uploads

USER app
EXPOSE 8000

# start-period covers the wait for Neo4j (30-60s cold) and the migration.
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=5 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["/usr/local/bin/entrypoint-backend.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
