#!/bin/sh
# Container entrypoint.
#   serve (default)     web UI on 0.0.0.0:$PORT
#   agy [args]          run the Antigravity CLI (e.g. `agy` once to sign in, `agy models` to check)
#   search "request"    command-line search (same options as `python -m paperfinder`)
#   anything else       executed as given (e.g. bash, python -m pytest)
set -e
mkdir -p "${PF_RUNS:-/data/runs}"

warn_llm() {
  case "${PF_LLM:-agy}" in
    agy)
      if ! agy models >/dev/null 2>&1; then
        echo "[paperfinder] PF_LLM=agy but the Antigravity CLI is not signed in." >&2
        echo "[paperfinder] Sign in once:  docker run -it --rm -v pf-home:/home/app <image> agy" >&2
        echo "[paperfinder] Or run with -e PF_LLM=openai -e OPENAI_API_KEY=... , or -e PF_LLM=offline for a demo." >&2
      fi ;;
    openai)
      [ -n "$OPENAI_API_KEY" ] || echo "[paperfinder] PF_LLM=openai needs -e OPENAI_API_KEY=..." >&2 ;;
  esac
}

cmd="${1:-serve}"
case "$cmd" in
  serve)
    warn_llm
    echo "[paperfinder] LLM backend: ${PF_LLM:-agy}. Open http://localhost:${PORT:-8000}" >&2
    exec uvicorn paperfinder.api:app --host 0.0.0.0 --port "${PORT:-8000}" ;;
  search)
    shift; warn_llm
    exec python -m paperfinder "$@" ;;
  agy)
    shift; exec agy "$@" ;;
  *)
    exec "$@" ;;
esac
