# Paper Finder agent: web UI + CLI, ready to run. See README.md ("Run with Docker").
#   docker compose up                       (app + vector index, recommended)
#   docker run --rm -p 8000:8000 -v pf-home:/home/app -v pf-data:/data -v pf-index:/index ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest
# LLM: OpenAI when OPENAI_API_KEY is set, otherwise the Antigravity CLI (sign in once inside the container).
# The vector index (computer science only) is a separate image, paperfinder-index, copied into the pf-index volume.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tini \
 && rm -rf /var/lib/apt/lists/*

# Antigravity CLI (agy), installed system-wide so that the mounted home volume only holds the login.
RUN curl -fsSL https://antigravity.google/cli/install.sh -o /tmp/agy-install.sh \
 && HOME=/tmp/agyhome bash /tmp/agy-install.sh \
 && install -m 0755 /tmp/agyhome/.local/bin/agy /usr/local/bin/agy \
 && rm -rf /tmp/agyhome /tmp/agy-install.sh

WORKDIR /app

# Python dependencies first (better layer caching). CPU-only torch keeps the image small.
COPY pyproject.toml README.md ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0" \
 && pip install "httpx>=0.26" "numpy>=1.24" "scipy>=1.10" "rapidfuzz>=3.0" "fastapi>=0.110" "uvicorn>=0.25" \
                "pydantic>=2" "sentence-transformers>=2.7" "openai>=1.40"

# Code, UI, the measured miss rate shown with "Not found", and the embedding model for the rerank.
COPY paperfinder ./paperfinder
COPY existence_calibration.json ./
COPY hf_models/bge-small-en-v1.5 ./hf_models/bge-small-en-v1.5
COPY docker/entrypoint.sh /usr/local/bin/pf-entrypoint
RUN pip install --no-deps -e . && chmod 0755 /usr/local/bin/pf-entrypoint

RUN useradd -m -u 1000 app && mkdir -p /data /index && chown -R app:app /data /index /app
USER app

ENV PF_LLM=auto \
    PF_SIGNIN_CMD="docker run -it --rm -v pf-home:/home/app ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest agy" \
    PF_RERANK=auto \
    PF_RERANK_MODEL=/app/hf_models/bge-small-en-v1.5 \
    PF_EXISTENCE_CAL=/app/existence_calibration.json \
    PF_DENSE_INDEX=/index \
    PF_CACHE=/data/pf_cache.sqlite \
    PF_RUNS=/data/runs \
    PORT=8000

VOLUME ["/home/app", "/data"]
EXPOSE 8000
ENTRYPOINT ["tini", "--", "pf-entrypoint"]
CMD ["serve"]
