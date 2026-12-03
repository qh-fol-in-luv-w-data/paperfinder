# Paper Finder

An LLM agent that finds research papers from a plain-language description. Every search also ends with a direct
answer to **"Has anyone already done this?"**: *Exists*, with the papers and a quoted sentence from each, or
*Not found*, with the closest papers and how often that answer has been wrong in our tests.

- **Search.** An LLM splits the request into conditions and search queries. The agent searches OpenAlex and arXiv,
  merges and reranks the candidates, and an LLM judges every candidate against every condition, quoting the
  sentence from the paper that supports each verdict.
- **"Has anyone done this?"** The best matches go through a second, sceptical check before the agent says *Exists*.
- **Interfaces.** A web UI and a command-line tool.

## Contents

1. [Run with Docker](#1-run-with-docker)
2. [Install from source](#2-install-from-source)
3. [Usage](#3-usage)
4. [Configuration](#4-configuration)
5. [How it works](#5-how-it-works)
6. [Output and HTTP API](#6-output-and-http-api)
7. [Troubleshooting](#7-troubleshooting)
8. [Known limitations](#8-known-limitations)

## 1. Run with Docker

The image is published for `linux/amd64` and `linux/arm64`. It contains the agent, the web UI and the embedding
model used for reranking (bge-small-en-v1.5, MIT). It contains no API key and no login.

```bash
docker pull ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest
```

**Choose the LLM.**

| Option | What to do | Notes |
|---|---|---|
| **agy** (default) | Sign in once, see below. | Your own Google account through the Antigravity CLI. This is the setup we evaluated. |
| **OpenAI** | Add `-e PF_LLM=openai -e OPENAI_API_KEY=sk-...` | Uses `gpt-5-mini`, billed to your key. |
| **offline** | Add `-e PF_LLM=offline` | No LLM, keyword heuristics only. For looking at the interface. |

Sign in to `agy` once. The login is kept in the `pf-home` volume, so later runs reuse it.

```bash
docker run -it --rm -v pf-home:/home/app ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest agy          # sign in, then exit
docker run -it --rm -v pf-home:/home/app ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest agy models   # Gemini models should be listed
```

**Web UI** on http://localhost:8000:

```bash
docker run --rm -p 8000:8000 -v pf-home:/home/app -v pf-data:/data ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest
```

**Command line:**

```bash
docker run --rm -v pf-home:/home/app -v pf-data:/data ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest \
  search "LLM-based query expansion for retrieval that does not use reinforcement learning"
```

**docker compose:** `PF_IMAGE=ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest docker compose up`

`/home/app` holds the `agy` login and `/data` holds the API cache and saved searches. Optional variables:
`OPENALEX_API_KEY` (your own OpenAlex budget) and `PORT` (default 8000).

To build the image yourself, first download the embedding model (section 2), then:

```bash
docker build -t paperfinder:local .
```

## 2. Install from source

Requirements: Python 3.10+ (tested with 3.11 on macOS, Apple silicon) and internet access to OpenAlex and the arXiv
export API.

```bash
git clone https://github.com/qh-fol-in-luv-w-data/paperfinder.git
cd paperfinder
python3 -m venv .venv
.venv/bin/pip install -e ".[rerank]"          # or: -e .  (without the embedding rerank)
```

**Embedding model** for the rerank (recommended, about 130 MB). Without it the agent keeps the search engines' order.

```bash
.venv/bin/pip install -U "huggingface_hub[cli]"
.venv/bin/huggingface-cli download BAAI/bge-small-en-v1.5 --local-dir hf_models/bge-small-en-v1.5
```

**LLM backend (`agy`):**

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash   # installs ~/.local/bin/agy
agy            # sign in once with your Google account
agy models     # check that a Gemini family (e.g. gemini-4-hydrogen) is listed
```

**Optional key.** Copy `.env.example` to `.env` and set `OPENALEX_API_KEY` if you have one. Without it OpenAlex
still works on a small shared daily budget. Real environment variables take precedence over `.env`.

Check that it runs (no LLM needed):

```bash
PF_LLM=offline .venv/bin/python -m paperfinder "dense retrieval for scientific papers"
```

## 3. Usage

**Command line**

```bash
.venv/bin/python -m paperfinder "LLM-based query expansion for retrieval that does not use reinforcement learning"
.venv/bin/python -m paperfinder "randomized controlled trials of GLP-1 agonists in adolescents" --mode deep --json out.json
```

| Option | Meaning |
|---|---|
| `--mode standard` | one pass, judges up to 75 candidates (default) |
| `--mode deep` | several rounds: LLM-suggested titles, citation expansion, query expansion |
| `--rounds N` | maximum rounds in deep mode |
| `--json FILE` | write the full result (section 6) |
| `-v` | log every source call |

The CLI prints each step as it runs, then the answer paragraph, the "Has this been done?" verdict with its
evidence, and the top 15 papers with their labels and quotes.

**Web UI**

```bash
.venv/bin/python -m paperfinder --serve --port 8780      # open http://127.0.0.1:8780
```

Outside Docker the service listens on `127.0.0.1` only. Every search is saved as `runs/<id>.json`.

## 4. Configuration

All settings are in `paperfinder/config.py` and can be set as environment variables or in `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `PF_LLM` | `agy` | `agy`, `openai` (needs `OPENAI_API_KEY`) or `offline` |
| `PF_AGY_PLANNER_MODEL` | `gemini-4-hydrogen-medium` | model for request analysis, query writing, title suggestions and the second check |
| `PF_AGY_JUDGE_MODEL` | `gemini-4-hydrogen-low` | model that judges papers condition by condition |
| `PF_AGY_MODEL` | – | sets both of the above |
| `PF_AGY_TIMEOUT` | `300` | timeout per LLM call, seconds |
| `PF_AGY_WORKERS` | `4` | LLM calls in parallel |
| `PF_JUDGE_BATCH` | `20` | papers per judging call |
| `PF_AGY_BIN` | `agy` | path to the CLI |
| `PF_CHANNELS_OFF` | – | comma-separated sources to switch off, e.g. `arxiv` |
| `PF_RERANK` | `auto` | `auto` (on if the model folder exists), `1` (required), `0` (off) |
| `PF_RERANK_MODEL` | `hf_models/bge-small-en-v1.5` | embedding model folder |
| `PF_RERANK_POOL` | `300` | candidates reranked before judging |
| `PF_TODAY` | today | fixes today's date; relative dates such as "last year" are read against it |
| `PF_CACHE` | `.pf_cache.sqlite` | cache of source responses (safe to delete) |
| `PF_RUNS` | `runs/` | one JSON file per search |
| `PF_EXISTENCE_CAL` | `existence_calibration.json` | miss rate shown with a *Not found* answer |

Most of our evaluation used `gemini-4-argon`. To use it, or any family listed by `agy models`:

```bash
export PF_AGY_PLANNER_MODEL=gemini-4-argon-medium PF_AGY_JUDGE_MODEL=gemini-4-argon-low
```

## 5. How it works

```
request
  1. analyse (LLM): conditions, 3 keyword rewrites, years/venues/authors, intent (one paper or a set)
  2. search OpenAlex + arXiv with the request and the rewrites; drop records outside the requested
     years, venues or authors (checked on metadata, not by the LLM)
  3. merge with reciprocal rank fusion, rerank with the embedding model
  4. judge the best 75: each condition gets satisfied / violated / undeterminable with a quote,
     and a quote is kept only if it is found in the paper text
  5. fewer than 5 relevant papers: retry once with broader queries
  6. deep mode: more rounds (suggested titles, citations from OpenAlex, new queries) until nothing new is found
  7. "Has anyone done this?"
       relevant papers found -> second check of up to 8: a paper counts only with a quote found in its abstract
       nothing relevant      -> follow the citations of the 5 closest papers, judge up to 40 more, decide again
  8. answer paragraph built by code from the counts and judged titles
```

| Module | Role |
|---|---|
| `paperfinder/agent.py` | orchestration: modes, rounds, retry, citation search, second check, verdict, answer |
| `paperfinder/brain.py` | prompts and JSON schemas |
| `paperfinder/agy_llm.py`, `openai_llm.py`, `offline.py` | LLM backends |
| `paperfinder/sources/` | OpenAlex and arXiv clients with caching, throttling and retries (arXiv: 1 request / 3 s) |
| `paperfinder/rerank.py` | embedding rerank |
| `paperfinder/judging.py`, `verify.py` | conditions to label; checking that quotes are in the text |
| `paperfinder/api.py`, `static/index.html` | web service and browser UI |
| `existence_calibration.json` | the measured miss rate shown with *Not found* |

## 6. Output and HTTP API

The result JSON (`--json`, `runs/<id>.json`, or `result` from the API) contains `plan` (the analysed request),
`results[]` (ranked papers with `label`, `score`, per-condition `checklist` with quotes, and `found_by`),
`existence` (`verdict`, evidence or closest papers, miss rate), `answer`, `rounds[]`, counts, `cost` and `errors`.

| Method and path | Body / result |
|---|---|
| `POST /api/search` | `{"query": "...", "mode": "standard" \| "deep", "max_rounds": 1-6}` → `{"job_id": "..."}` |
| `GET /api/jobs/{job_id}` | `status`, live `events`, and `result` when done |
| `GET /api/health` | backend, whether `agy` is installed, today's date |
| `GET /api/examples` | example requests shown in the UI |

```bash
curl -s -X POST localhost:8780/api/search -H 'content-type: application/json' \
     -d '{"query": "papers that evaluate LLMs as relevance judges for retrieval"}'
curl -s localhost:8780/api/jobs/<job_id> | python3 -m json.tool | head -40
```

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `agy` not found | Install the CLI (section 2) or set `PF_AGY_BIN`. |
| `model ... is not recognized` | Run `agy models` and set `PF_AGY_PLANNER_MODEL` / `PF_AGY_JUDGE_MODEL` to a listed model. |
| `UNAUTHENTICATED (401)` | The `agy` login expired; run `agy` and sign in again. |
| Docker asks for the `agy` login every time | Mount the same volume each run: `-v pf-home:/home/app`. |
| `QuotaExceeded ... resets in …` | The account's quota is used up; wait for the reset or use another account. |
| `channel arxiv failed ... HTTP 403/429` | arXiv is refusing requests for now; the search continues with OpenAlex. Retry later. |
| `rerank: No module named 'sentence_transformers'` | Install with `pip install -e ".[rerank]"` or set `PF_RERANK=0`. |
| Search is slow or stops while the laptop sleeps | A search makes several rounds of 10–40 s LLM calls; keep the machine awake. |

## 8. Known limitations

- **Speed.** A standard search takes about 1.5 minutes, mostly because each LLM call starts a new `agy` process.
- **Recall.** Both sources are keyword search engines, so papers that use different words from the request can be
  missed. On RealScholarQuery only about 41% of the expert-labelled papers reached the candidate pool.
- **The miss rate behind *Not found*** (5.3%) was measured on a small set of questions that were also used to write
  the second check's instructions, so it is probably optimistic.
- **Model access.** The agent was evaluated with `gemini-4-argon` and `gemini-4-hydrogen` through a personal `agy`
  account. Whether automated use of `agy` is allowed by its terms has not been confirmed.
- **Venue filters** rely on OpenAlex metadata, which is sometimes missing or inconsistent.
