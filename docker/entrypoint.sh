#!/bin/sh
# Container entrypoint.
#   serve (default)     web UI on 0.0.0.0:$PORT
#   agy [args]          run the Antigravity CLI (e.g. `agy` once to sign in, `agy models` to check)
#   search "request"    command-line search (same options as `python -m paperfinder`)
#   anything else       executed as given (e.g. bash, python -m pytest)
set -e
mkdir -p "${PF_RUNS:-/data/runs}"

# The backend the agent will use: PF_LLM if set to agy/openai/offline, otherwise (auto) OpenAI when
# OPENAI_API_KEY is set and the Antigravity CLI when it is not. Same rule as paperfinder/config.py.
backend() {
  case "${PF_LLM:-auto}" in
    agy|openai|offline) echo "$PF_LLM" ;;
    *) if [ -n "$OPENAI_API_KEY" ]; then echo openai; else echo agy; fi ;;
  esac
}

warn_llm() {
  case "$(backend)" in
    agy)
      if ! agy models >/dev/null 2>&1; then
        echo "[paperfinder] No OPENAI_API_KEY, so the Antigravity CLI (agy) is used, but it is not signed in." >&2
        echo "[paperfinder] Either put OPENAI_API_KEY in .env, or sign in once: docker compose run --rm paperfinder agy" >&2
      fi ;;
    openai)
      [ -n "$OPENAI_API_KEY" ] || echo "[paperfinder] PF_LLM=openai but OPENAI_API_KEY is empty." >&2 ;;
  esac
}

cmd="${1:-serve}"
case "$cmd" in
  serve)
    warn_llm
    if [ -f "${PF_DENSE_INDEX:-/index}/VERSION" ]; then
      echo "[paperfinder] Vector index: $(cat "${PF_DENSE_INDEX:-/index}/VERSION") (used for computer-science requests)" >&2
    else
      echo "[paperfinder] No vector index in ${PF_DENSE_INDEX:-/index}: keyword search only (see README, vector index)." >&2
    fi
    echo "[paperfinder] LLM backend: $(backend) (PF_LLM=${PF_LLM:-auto}). Web UI is up (port ${PORT:-8000} in the container)." >&2
    exec uvicorn paperfinder.api:app --host 0.0.0.0 --port "${PORT:-8000}" ;;
  search)
    shift; warn_llm
    exec python -m paperfinder "$@" ;;
  agy)
    shift; exec agy "$@" ;;
  *)
    exec "$@" ;;
esac
