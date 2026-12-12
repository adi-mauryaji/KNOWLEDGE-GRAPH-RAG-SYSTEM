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

# Both of these are volumes in compose, and a named volume is initialised from the
# image: a path the image does not have arrives owned by root, and the app user
# cannot write to it. That is a PermissionError on the first model download, from
# inside transformers, long after the container looked like it had started.
RUN mkdir -p /app/uploads /home/app/.cache/huggingface \
 && chown -R app:app /app/uploads /home/app/.cache

USER app
EXPOSE 8000

# start-period has to cover the whole cold start, not just the ordinary one: waiting
# for Neo4j (30-60s), the migration, and - the first time, or after the model cache
# volume is cleared - the BGE download, measured at 129 MB and several minutes on this
# connection. A failure inside the start period leaves the container "starting"; past
# it, five failures mark it unhealthy, and the frontend's depends_on then refuses to
# start a UI whose backend is merely still warming up.
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=5 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["/usr/local/bin/entrypoint-backend.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
