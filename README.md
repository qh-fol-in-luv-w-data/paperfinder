# Paper Finder

An LLM agent that finds research papers from a plain-language description, built for the trial task
"Building a Paper Finder Agent" (Part 2), with one feature that goes beyond Ai2 Asta's *Find Papers* (Part 3):
every search ends with a direct answer to **"Has anyone already done this?"**, backed by quoted evidence and by
the measured rate at which that answer has been wrong.

- **Search**: an LLM turns the request into separate conditions and search queries, the agent searches OpenAlex
  and arXiv, merges and reranks the candidates, and an LLM judges every candidate against every condition, with a
  sentence quoted from the paper as evidence.
- **"Has anyone done this?"**: the best matches go through a second, sceptical check; the answer is *Exists*
  (with the papers and quotes) or *Not found* (with the closest papers and the measured miss rate).
- **Interfaces**: a command-line tool and a small web service with a browser UI modelled on Find Papers.

This repository holds only what is needed to run the agent: the code, the web UI, the measured miss rate it shows
(`existence_calibration.json`) and the Docker files. The evaluation code and benchmark data are not included.

**Fastest way to try it: Docker** (no Python or `agy` install; works on Intel/AMD and Apple-silicon machines):

```bash
docker run --rm -p 8000:8000 -v pf-home:/home/app -v pf-data:/data ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest
# open http://localhost:8000
```

The image needs an LLM: sign in to `agy` once inside the container, or pass `-e PF_LLM=openai -e OPENAI_API_KEY=...`,
or `-e PF_LLM=offline` to look at the interface only. Details in [section 2](#2-installation).

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [Configuration](#4-configuration)
5. [How it works](#5-how-it-works)
6. [Output format and HTTP API](#6-output-format-and-http-api)
7. [Project layout](#7-project-layout)
8. [Troubleshooting](#8-troubleshooting)
9. [Known limitations](#9-known-limitations)

---

## 1. Requirements

| What | Version used | Notes |
|---|---|---|
| Python | 3.11 (3.10+ required) | |
| Antigravity CLI (`agy`) | 1.5.21 | The LLM backend. Uses the CLI's own Google sign-in; no API key in this project. |
| An `agy` account with Gemini models | `gemini-4-hydrogen` (default), `gemini-4-argon` | Run `agy models` to see what your account offers. |
| Internet access | OpenAlex, arXiv export API | Semantic Scholar is used only if you have an `S2_API_KEY`. |
| Optional: `sentence-transformers` + `torch` | 2.7 / 2.11 | Semantic rerank before judging (the evaluated configuration). |
| Optional: ~130 MB disk | | The `BAAI/bge-small-en-v1.5` embedding model for the rerank. |

Tested on macOS (Apple silicon). Nothing is macOS-specific except that the reranker uses the Apple GPU (`mps`)
when it is available and the CPU otherwise.

## 2. Installation

There are two ways: run the published Docker image (option A, nothing to install except Docker), or install from
source (option B).

### Option A: Docker

The image contains the agent, the web UI, the embedding model for the rerank (bge-small-en-v1.5, MIT) and the
measured miss rate shown with "Not found". It does **not** contain any API key, login or benchmark data. It is
published for `linux/amd64` and `linux/arm64`.

```bash
docker pull ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest
```

**Choose the LLM.** The agent needs one:

| Option | What to do | Notes |
|---|---|---|
| **agy** (default, the evaluated setup) | Sign in once (below). | Uses your own Google account through the Antigravity CLI. |
| **OpenAI** | Add `-e PF_LLM=openai -e OPENAI_API_KEY=sk-...` to `docker run`. | Uses `gpt-5-mini`; billed to your key. |
| **offline** | Add `-e PF_LLM=offline`. | No LLM, keyword heuristics only. For trying the interface; not the evaluated system. |

Signing in to `agy` (once; the sign-in is kept in the `pf-home` volume, so later runs reuse it):

```bash
docker run -it --rm -v pf-home:/home/app ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest agy          # follow the sign-in steps, then exit
docker run -it --rm -v pf-home:/home/app ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest agy models   # check that Gemini models are listed
```

**Run.** Web interface on http://localhost:8000:

```bash
docker run --rm -p 8000:8000 -v pf-home:/home/app -v pf-data:/data ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest
```

Command line:

```bash
docker run --rm -v pf-home:/home/app -v pf-data:/data ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest \
  search "LLM-based query expansion for retrieval that does not use reinforcement learning" --mode standard
```

With docker compose (from this folder): `PF_IMAGE=ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest docker compose up`.

Optional variables: `OPENALEX_API_KEY`, `S2_API_KEY` (see the table in option B) and `PORT` (port inside the
container, default 8000). Volumes: `/home/app` keeps the `agy` sign-in, `/data` keeps the API cache
(`pf_cache.sqlite`) and the saved runs.

Building the image yourself (needs `hf_models/bge-small-en-v1.5`, see option B):

```bash
docker build -t paperfinder:local .
docker buildx build --platform linux/amd64,linux/arm64 -t ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest --push .   # maintainers
```

`.env` and local caches are kept out of the image by `.dockerignore`.

### Option B: from source

```bash
cd paperfinder
python3 -m venv .venv
.venv/bin/pip install -e ".[rerank]"      # use -e . if you do not want the semantic rerank
```

**Embedding model for the rerank** (optional but recommended; this is the evaluated configuration):

```bash
.venv/bin/pip install -U "huggingface_hub[cli]"
.venv/bin/huggingface-cli download BAAI/bge-small-en-v1.5 --local-dir hf_models/bge-small-en-v1.5
```

If `hf_models/bge-small-en-v1.5` does not exist, the agent simply skips the rerank and keeps the search engines'
order (`PF_RERANK=auto`, the default).

**LLM backend (`agy`)**:

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash   # installs ~/.local/bin/agy
agy            # run once in a terminal and sign in with your Google account (this project never signs in for you)
agy models     # check that gemini-4-hydrogen-* (or another Gemini family) is listed
```

**API keys (optional)**. Copy `.env.example` to `.env` (git-ignored) and fill in what you have. Real environment
variables take precedence over `.env`.

```bash
cp .env.example .env
```

| Variable | Effect |
|---|---|
| `OPENALEX_API_KEY` | Your own OpenAlex budget. Without it OpenAlex still works on a small shared daily budget. |
| `S2_API_KEY` | Enables Semantic Scholar keyword search, snippet search and citations. Without a key these channels are switched off (unauthenticated traffic is answered with HTTP 429). The evaluated configuration ran **without** it. |

Check the installation:

```bash
PF_LLM=offline .venv/bin/python -m paperfinder "dense retrieval for scientific papers"   # no LLM needed
```

## 3. Quick start

**Command line**

```bash
.venv/bin/python -m paperfinder "LLM-based query expansion for retrieval that does not use reinforcement learning"
.venv/bin/python -m paperfinder "randomized controlled trials of GLP-1 agonists in adolescents" --mode deep --json out.json
```

| Option | Meaning |
|---|---|
| `query` | the request, in plain language (quote it) |
| `--mode standard` | one fast pass, judges up to 75 candidates (default) |
| `--mode deep` | several rounds: LLM-suggested titles, citation expansion, query expansion |
| `--rounds N` | maximum rounds in deep mode |
| `--json FILE` | write the full result (see [section 6](#6-output-format-and-http-api)) |
| `-v` | log every source call |

The CLI prints each step as it happens (`[analyzing]`, `[searching]`, `[judging]`, `[verify]`, …), then the answer
paragraph, the "Has this been done?" verdict with its evidence, and the top 15 papers with their labels and quotes.

**Web interface**

```bash
.venv/bin/python -m paperfinder --serve --port 8780
# open http://127.0.0.1:8780
```

The service binds to `127.0.0.1` only. To try the interface without spending LLM quota:

```bash
PF_LLM=offline .venv/bin/python -m paperfinder --serve --port 8781
```

(`offline` is a keyword-overlap stand-in for trying the UI; its results are not the evaluated system.)

Every search, from either interface, is saved as `runs/<id>.json`.

## 4. Configuration

All settings live in `paperfinder/config.py` and can be changed with environment variables (or `.env`).

**LLM**

| Variable | Default | Meaning |
|---|---|---|
| `PF_LLM` | `agy` | `agy`; `offline` (heuristics, no LLM); `openai` (only used for a speed comparison, needs `OPENAI_API_KEY`) |
| `PF_AGY_PLANNER_MODEL` | `gemini-4-hydrogen-medium` | model for request analysis, query writing, title suggestions and the second "exists" check |
| `PF_AGY_JUDGE_MODEL` | `gemini-4-hydrogen-low` | model that judges papers condition by condition |
| `PF_AGY_MODEL` | – | sets both of the above |
| `PF_AGY_TIMEOUT` | `300` | hard timeout per LLM call, seconds |
| `PF_AGY_WORKERS` | `4` | LLM calls run in parallel |
| `PF_JUDGE_BATCH` | `20` | papers judged per LLM call |
| `PF_AGY_BIN` | `agy` | path to the CLI |
| `PF_AGY_PTY` | `0` | `1` = always run `agy` under a pseudo-terminal (normally automatic) |

Most runs reported in the evaluation used `gemini-4-argon`, which did best in our model comparison. To use it (or
any other Gemini family listed by `agy models`):

```bash
export PF_AGY_PLANNER_MODEL=gemini-4-argon-medium PF_AGY_JUDGE_MODEL=gemini-4-argon-low
```

A slug ending in `-low` / `-medium` / `-high` fixes the reasoning effort; `PF_PLANNER_EFFORT` and
`PF_JUDGE_EFFORT` only apply to slugs without such a suffix.

**Search**

| Variable | Default | Meaning |
|---|---|---|
| `PF_CHANNELS_OFF` | – | comma-separated channels to switch off, e.g. `arxiv` |
| `PF_RERANK` | `auto` | `auto` (on if the model folder exists), `1` (required), `0` (off) |
| `PF_RERANK_MODEL` | `hf_models/bge-small-en-v1.5` | embedding model folder |
| `PF_RERANK_POOL` | `300` | candidates reranked before judging |
| `PF_TODAY` | today | pin today's date (`2026-11-30`) for reproducible runs; relative dates such as "last year" are read against it |

Fixed budgets (edit `Settings` to change): 3 query rewrites, 50 results per query and channel, 75 papers judged in
standard mode, 120 per round in deep mode, a retry with broader queries if fewer than 5 relevant papers are found,
up to 8 papers in the second "exists" check, 5 seeds and 40 extra judgments for the citation search before
*Not found*.

**Storage**

| Variable | Default | Content |
|---|---|---|
| `PF_CACHE` | `.pf_cache.sqlite` | cache of every source response (safe to delete; it grows large) |
| `PF_RUNS` | `runs/` | one JSON file per search |
| `PF_EXISTENCE_CAL` | `existence_calibration.json` | measured miss rate shown with a *Not found* answer |

## 5. How it works

```
request
  │ 1. analyse (LLM, JSON schema): conditions (topic, study design, negation, numeric threshold, role,
  │    contribution), 3 keyword rewrites, years/venues/authors, intent = one specific paper or a set
  │    venues/authors → OpenAlex source and author ids (filters, not judge conditions)
  ├─ intent "specific" ─► title lookup in OpenAlex/arXiv + up to 5 LLM-suggested titles (each verified to exist)
  ▼
  2. search: OpenAlex + arXiv with the request and the rewrites (+ Semantic Scholar if a key is set),
     plus OpenAlex restricted to the requested venues/authors; every record outside the requested years,
     venues or authors is dropped (a year range keeps a paper if any of its versions falls in it)
  3. merge with reciprocal rank fusion; rerank: RRF of the search order and an embedding similarity (bge-small)
  4. judge the best 75 (batches of 20, 4 in parallel): every condition gets satisfied / violated /
     undeterminable plus a verbatim quote; a quote is kept only if it is found in the paper text
     → label: highly relevant (all conditions met) / relevant / partial / not relevant
  5. fewer than 5 relevant papers? retry once with broader, topic-only queries (logged as a strategy change)
  6. deep mode only: further rounds with LLM-suggested titles, citation expansion and query expansion,
     until new rounds stop finding relevant papers
  7. "Has anyone done this?"
       relevant papers found → second check of up to 8 of them (one LLM call): state what a paper must do,
                               accept a paper only with a quote that is found in its abstract → Exists / Not found
       nothing relevant      → follow citations of the 5 closest papers, judge up to 40 more → re-decide
  8. answer paragraph assembled by code from counts and judged titles (no free-form generated claims)
```

The main design choices, and the Find Papers problems they respond to:

- **Condition-by-condition judging with quotes.** Find Papers' "Perfectly Relevant" label held up for only 49% of
  papers in Part 1. Here every condition is judged separately and must be backed by a sentence that the code
  finds in the paper text.
- **No hard-coded year.** Relative dates are resolved against today's date (`PF_TODAY` to pin it).
- **Metadata as filters.** Years, venues and authors are checked on the paper's metadata (OpenAlex ids for venues
  and authors), not left to the LLM judge, so a wrong venue cannot get a "highly relevant" label.
- **Two sources plus fusion.** OpenAlex and arXiv results are merged with reciprocal rank fusion, then reranked
  with a small local embedding model, so the judge sees the most promising candidates first.
- **Logged strategy.** Every retry, every source that failed and every candidate's source are recorded in the run
  file (`rounds`, `errors`, `capture_log`).

Module map:

| Module | Role |
|---|---|
| `paperfinder/agent.py` | orchestration: modes, rounds, retry, citation search, second check, verdict, answer text |
| `paperfinder/brain.py` | all prompts and JSON schemas: analysis, judging, query rewrites, title suggestions, second check |
| `paperfinder/agy_llm.py` | `agy` backend: one `agy -p` process per call, plan mode + sandbox, schema validation, timeouts, quota detection |
| `paperfinder/sources/` | OpenAlex, arXiv and Semantic Scholar clients with caching, throttling and retries (arXiv: 1 request / 3 s, shared across processes) |
| `paperfinder/rerank.py` | local embedding rerank |
| `paperfinder/judging.py`, `verify.py` | condition checklist → label; quote-in-text matching |
| `paperfinder/completeness.py` | completeness estimators (kept for the Part 3 analysis; not shown to users) and the calibration loader |
| `paperfinder/api.py`, `static/index.html` | FastAPI service and the single-page browser UI |
| `paperfinder/offline.py` | heuristic stand-in brain for demos without an LLM |

## 6. Output format and HTTP API

**Result JSON** (`--json`, `runs/<id>.json`, and `result` of the API) – main fields:

| Field | Content |
|---|---|
| `query`, `mode`, `today`, `backend` | the request and how it was run |
| `plan` | the analysed request: `criteria` (id, description, type, weight), `reformulations`, `year_min/max`, `intent` |
| `results[]` | ranked papers: `title`, `year`, `venue`, `authors`, `abstract`, `doi`/`arxiv_id`/`url`, `label`, `score`, `checklist[]` (per condition: verdict, quote, quote_verified), `explanation` (the quote shown on the card), `found_by` (sources) |
| `existence` | `verdict` (`exists`/`not_found`); for `exists`: `evidence[]` (title, year, quote), `verified`, `core_requirement`; for `not_found`: `closest[]`, `n_rejected`, `miss_rate`, `miss_rate_ci`, `n_validation` (or `calibrated: false`) |
| `answer` | the summary paragraph and its sentences, each with its source |
| `rounds[]` | per round: queries, channels, candidates, judged, retries / strategy changes, citation search |
| `n_candidates`, `n_judged`, `n_relevant`, `stop_reason`, `elapsed_s` | counts and timing |
| `capture_log`, `judge_sequence` | which source found each judged paper and in which order it was judged |
| `cost` | source API calls, LLM token usage and per-call timing |
| `errors` | non-fatal problems, e.g. a source that failed (`channel arxiv failed …`) |

**HTTP API** (served by `--serve`):

| Method and path | Body / result |
|---|---|
| `POST /api/search` | `{"query": "...", "mode": "standard" \| "deep", "max_rounds": 1-6}` → `{"job_id": "..."}` |
| `GET /api/jobs/{job_id}` | `{"status": "running" \| "done" \| "error", "events": [...], "result": {...}, "error": ...}`; poll it, `events` is the live step trace |
| `GET /api/health` | backend, whether `agy` is installed, today's date |
| `GET /api/examples` | example requests shown in the UI |

```bash
curl -s -X POST localhost:8780/api/search -H 'content-type: application/json' \
     -d '{"query": "papers that evaluate LLMs as relevance judges for retrieval", "mode": "standard"}'
curl -s localhost:8780/api/jobs/<job_id> | python3 -m json.tool | head -40
```

## 7. Project layout

```
paperfinder/
├── paperfinder/            the agent (see the module map in section 5)
│   ├── sources/            OpenAlex, arXiv and Semantic Scholar clients
│   └── static/             web UI (index.html) and example requests (examples.json)
├── existence_calibration.json   measured miss rate shown with "Not found"
├── docker/entrypoint.sh    container commands (serve, search, agy)
├── Dockerfile, docker-compose.yml, .dockerignore   the published image (section 2, option A)
├── .env.example            template for optional API keys
└── pyproject.toml
```

Created locally and not in version control: `hf_models/` (embedding model), `.env`, `.pf_cache.sqlite`, `runs/`.

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `agy` not found / `/api/health` shows `agy_installed: false` | Install the CLI (section 2, option B) or set `PF_AGY_BIN` to its path. |
| `model ... is not recognized` | Your account does not offer that model. Run `agy models` and set `PF_AGY_PLANNER_MODEL` / `PF_AGY_JUDGE_MODEL`. |
| `UNAUTHENTICATED (401)` | The CLI sign-in expired. Run `agy` in a terminal and sign in again. |
| Docker: `agy` sign-in asked for again on every run | Mount the same home volume every time (`-v pf-home:/home/app`); the sign-in is stored there. |
| `QuotaExceeded ... resets in …` | The account's usage quota is used up (the CLI then returns empty answers; the agent stops instead of returning an empty list). Wait for the reset or sign in with another account. |
| `channel arxiv failed ... HTTP 403` or `429` | The arXiv export API is refusing requests from your address (it allows 1 request / 3 s). The search continues with OpenAlex only and the run records the error; retry later. |
| Semantic Scholar channels never used | No `S2_API_KEY`; this is expected. |
| Search very slow, or stops while the laptop sleeps | A search makes about five sequential rounds of LLM calls of 10–40 s each. Keep the machine awake during long searches. |
| `errors` contains `rerank: No module named 'sentence_transformers'` | The model folder exists but the rerank packages are missing; the search falls back to the search engines' order. Install the extra (`.venv/bin/pip install -e ".[rerank]"`) or set `PF_RERANK=0`. |
| The cache file is very large | `.pf_cache.sqlite` stores every source response; delete it to start fresh (later runs will be slower). |

## 9. Known limitations

- **Speed.** A standard search takes about 1.5 minutes (median 93 s), mostly because every LLM call starts a new
  `agy` process that carries a ~20k-token agent prompt. Find Papers needs about 1 minute.
- **Recall.** Only about 41% of the expert-labelled RealScholarQuery papers ever reach our candidate pool, because
  both sources are keyword search engines; Find Papers also uses a dense index and citing passages.
- **"Has anyone done this?"** The miss rate (5.3%) and the false-alarm count (1 of 6) come from a small set of
  questions, and the second check's instructions were written while looking at these questions, so the figures are
  probably optimistic. A held-out check on fresh questions has not been run yet.
- **Model access.** The evaluated runs used `gemini-4-argon` through a personal `agy` account; the second check
  and some Part 3 runs used `gemini-4-hydrogen` after the argon quota ran out. Whether automated use of `agy` with a
  personal account is allowed by its terms of service has not been confirmed.
- **Venue filters rely on OpenAlex metadata.** A paper known only as a preprint is dropped by a venue filter, and
  OpenAlex venue names are sometimes missing or inconsistent.
