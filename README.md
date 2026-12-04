# Paper Finder

An LLM agent that finds research papers from a plain-language description. Every search also ends with a direct
answer to **"Has anyone already done this?"**: *Exists*, with the papers and a quoted sentence from each, or
*Not found*, with the closest papers and how often that answer has been wrong in our tests.

- **Search.** An LLM splits the request into conditions and search queries. The agent searches OpenAlex and arXiv
  by keyword and, for computer-science requests, a vector index of 1.05 million arXiv papers. It merges and reranks
  the candidates, and an LLM judges each one against every condition, quoting the sentence that supports each verdict.
- **"Has anyone done this?"** The best matches go through a second, sceptical check before the agent says *Exists*.
- **Interfaces.** A web UI that shows each step while the search runs, a command-line tool and an HTTP API.

## Contents

1. [Quick start](#1-quick-start)
2. [Path A: OpenAI](#2-path-a-openai)
3. [Path B: Antigravity CLI (Gemini)](#3-path-b-antigravity-cli-gemini)
4. [The vector index](#4-the-vector-index)
5. [Install from source](#5-install-from-source)
6. [Usage](#6-usage)
7. [Configuration](#7-configuration)
8. [How it works](#8-how-it-works)
9. [Output and HTTP API](#9-output-and-http-api)
10. [Update, stop, remove](#10-update-stop-remove)
11. [Troubleshooting](#11-troubleshooting)
12. [Known limitations](#12-known-limitations)

---

## 1. Quick start

The agent needs a language model and picks it **from your environment**:

| In `.env` | The agent uses | Set up |
|---|---|---|
| `OPENAI_API_KEY=sk-...` | **Path A: OpenAI** (`gpt-5-mini`) | paste the key, done ([section 2](#2-path-a-openai)) |
| no `OPENAI_API_KEY` | **Path B: Antigravity CLI** (Gemini, your Google account) | sign in once ([section 3](#3-path-b-antigravity-cli-gemini)) |

If both are available, the key wins; set `PF_LLM=agy` to use the CLI anyway. If neither is set up, the web page
says so and every search stops with the same message instead of returning empty results.

You need [Docker](https://docs.docker.com/get-docker/) with Compose v2.24 or newer, about 4 GB of disk and 2 GB of
free memory for the container. Two images are published for `linux/amd64` and `linux/arm64`; neither contains an
API key or a login:

| Image | Contents |
|---|---|
| `ghcr.io/qh-fol-in-luv-w-data/paperfinder` | agent, web UI, the Antigravity CLI, embedding model (bge-small-en-v1.5) |
| `ghcr.io/qh-fol-in-luv-w-data/paperfinder-index` | vector index of arXiv computer-science papers (about 340 MB download) |

Common first steps for both paths:

```bash
git clone https://github.com/qh-fol-in-luv-w-data/paperfinder.git
cd paperfinder
cp .env.example .env
docker compose pull
```

Then follow **one** of the two paths below.

---

## 2. Path A: OpenAI

**1. Put your key in `.env`:**

```ini
OPENAI_API_KEY=sk-...
```

**2. Start:**

```bash
docker compose up -d
docker compose logs paperfinder | head
```

The log should show `Vector index: arxiv-cs-2026-10-22 ...` and `LLM backend: openai (PF_LLM=auto)`.
On the first start the `index` service copies the vector index into a volume, which takes about a minute.

**3. Search** at **http://localhost:8000**, or from the command line:

```bash
docker compose run --rm paperfinder search "contrastive learning for code search with hard negative mining"
```

**Change the key:** edit `OPENAI_API_KEY` in `.env`, then `docker compose up -d` (the container is recreated with
the new key). The key is stored only in your `.env` (git-ignored) and the running container.

**Options** (in `.env`):

```ini
PF_OPENAI_MODEL=gpt-5-mini        # any chat model with structured (JSON schema) output
OPENAI_BASE_URL=https://...       # another OpenAI-compatible provider, or a proxy
PF_OPENAI_WORKERS=75              # judge calls in parallel
PF_OPENAI_JUDGE_BATCH=1           # papers per judge call
PF_OPENAI_JUDGE_EFFORT=low        # reasoning effort when judging
PF_OPENAI_TIMEOUT=300             # seconds per request before it is retried
```

Papers are judged one per call, all calls at once (as in Asta Paper Finder), with low reasoning effort. A
standard search took 2.5–3.5 minutes and cost about 0.15–0.16 USD in three test searches (December 2026); most
of the time goes to understanding the request and the final "has this been done?" check. Fewer workers help if
your key hits OpenAI rate limits (HTTP 429).

A wrong key or model name stops the search with `OpenAI rejected the API key (HTTP 401)` or
`model ... is not available to this key`.

---

## 3. Path B: Antigravity CLI (Gemini)

This uses your own Google account through Google's Antigravity CLI (`agy`), which is already in the image.
This is the setup the agent was evaluated with (`gemini-4-hydrogen`).

**1. Leave `OPENAI_API_KEY` empty in `.env`.**

**2. Sign in once.** The login is kept in the `pf-home` volume, so later starts reuse it:

```bash
docker compose run --rm paperfinder agy          # follow the sign-in link, then exit
docker compose run --rm paperfinder agy models   # Gemini models should be listed
```

**3. Start:**

```bash
docker compose up -d
docker compose logs paperfinder | head
```

The log should show `LLM backend: agy (PF_LLM=auto)` and no warning about signing in.

**4. Search** at **http://localhost:8000**, or:

```bash
docker compose run --rm paperfinder search "contrastive learning for code search with hard negative mining"
```

**Options** (in `.env`): `PF_AGY_MODEL` to pick a model listed by `agy models` (default
`gemini-4-hydrogen-medium` for planning and `-low` for judging), `PF_AGY_TIMEOUT` (seconds per call).
If the login expires, run the sign-in command again.

### No LLM at all

`PF_LLM=offline` in `.env` runs keyword heuristics instead of a model. Results are only good for trying the
interface.

### Without Compose (`docker run`)

Install the index into a volume once, then start the app with the volumes mounted and your `.env`:

```bash
docker pull ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest
docker pull ghcr.io/qh-fol-in-luv-w-data/paperfinder-index:latest
docker run --rm -v pf-index:/target ghcr.io/qh-fol-in-luv-w-data/paperfinder-index:latest

# Path B only: sign in once
docker run -it --rm -v pf-home:/home/app ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest agy

# web UI on http://localhost:8000
docker run -d --name paperfinder -p 8000:8000 --env-file .env \
  -v pf-home:/home/app -v pf-data:/data -v pf-index:/index \
  ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest

# command line
docker run --rm --env-file .env -v pf-home:/home/app -v pf-data:/data -v pf-index:/index \
  ghcr.io/qh-fol-in-luv-w-data/paperfinder:latest search "your request" --mode deep
```

| Volume | Holds |
|---|---|
| `/home/app` | the `agy` login (path B) |
| `/data` | the source cache and one JSON file per search (`/data/runs`) |
| `/index` | the vector index; without it the agent uses keyword search only |

Stop with `docker compose down` (or `docker rm -f paperfinder`). Searches, cache, login and index stay in the
volumes for the next start.

---

## 4. The vector index

Keyword search misses papers that describe the same idea in other words. For computer-science requests the agent
also looks up the 300 papers whose embedding is nearest to the request's embedding.

**What it contains** (`paperfinder-index`, tag `arxiv-cs-2026-10` = `latest`):

| File | Content |
|---|---|
| `emb_i8.npy` | 1,049,083 × 384 int8: embeddings of "title. abstract" (bge-small-en-v1.5), each row scaled to ±127 |
| `emb_scale.npy` | per-row factor that turns a row back into the embedding |
| `docs.tsv` | arXiv id, date of the first version, title |
| `VERSION` | `arxiv-cs-2026-10-22 bge-small-en-v1.5 int8 1049083` |

It covers arXiv papers in `cs.*` and `stat.ML` first submitted up to 22 October 2026. Only vectors, ids, dates and
titles are shipped (arXiv metadata); abstracts of the papers that are found are fetched from the arXiv API.
Storing the embeddings as int8 instead of float16 halves the size: on our 50-question benchmark 97.5% of the top
300 stayed the same, and 353 instead of 355 expert-labelled papers were among them.

**When it is used.** The index covers nothing outside computer science, so the agent first runs the keyword
search and uses the index only if at least 10% of the first 50 OpenAlex results are computer-science papers in the
index (`PF_DENSE_GATE`). Other requests, such as medicine or ecology, are searched with OpenAlex and arXiv alone.
The web UI shows the decision as the *Vector search* step.

**Switch it off** with `PF_DENSE=0`. With `PF_DENSE=1` the agent refuses to start without an index.

**Update it** when a new index tag is published: `docker compose pull && docker compose up -d`. The `index`
service copies the new files only if `VERSION` changed.

**Build your own** (from source, see section 5): embed `"title. abstract"[:1200]` of each paper with
bge-small-en-v1.5 (normalised), save `meta.jsonl` (`id`, `title`, `date`, `text` per line) and the embeddings as
`emb_0000.npy`, `emb_0001.npy`, … in one folder, then:

```bash
.venv/bin/python -m paperfinder.dense pack data_ext/arxiv_dense                          # emb.npy + docs.tsv
.venv/bin/python -m paperfinder.dense compact data_ext/arxiv_dense data_ext/arxiv_dense_i8
echo "my-index-2027-01 bge-small-en-v1.5 int8" > data_ext/arxiv_dense_i8/VERSION
docker buildx build -f docker/index.Dockerfile -t <registry>/paperfinder-index:<tag> data_ext/arxiv_dense_i8
```

Point `PF_INDEX_IMAGE` (Compose) or `PF_DENSE_INDEX` (source) at the result.

---

## 5. Install from source

Requirements: Python 3.10+ (tested with 3.11 on macOS, Apple silicon) and internet access to OpenAlex and the arXiv
API.

```bash
git clone https://github.com/qh-fol-in-luv-w-data/paperfinder.git
cd paperfinder
python3 -m venv .venv
.venv/bin/pip install -e ".[rerank,openai]"
```

**Embedding model** (about 130 MB; used for the rerank and the vector search):

```bash
.venv/bin/pip install -U "huggingface_hub[cli]"
.venv/bin/huggingface-cli download BAAI/bge-small-en-v1.5 --local-dir hf_models/bge-small-en-v1.5
```

**Vector index** (optional, about 500 MB on disk), copied out of the published image:

```bash
docker run --rm -v "$PWD/data_ext/arxiv_dense:/target" ghcr.io/qh-fol-in-luv-w-data/paperfinder-index:latest
```

`data_ext/arxiv_dense` is the default `PF_DENSE_INDEX`.

**Language model**, the same two paths as with Docker (`cp .env.example .env` first):

- Path A: put `OPENAI_API_KEY=sk-...` in `.env`.
- Path B: leave it empty, install the CLI and sign in once:
  `curl -fsSL https://antigravity.google/cli/install.sh | bash`, then `agy`, then `agy models` to check.

Real environment variables take precedence over `.env`.

Check that it runs without any LLM:

```bash
PF_LLM=offline .venv/bin/python -m paperfinder "dense retrieval for scientific papers"
```

To build the app image yourself (needs `hf_models/bge-small-en-v1.5`):

```bash
docker compose build          # or: docker build -t paperfinder:local .
```

---

## 6. Usage

### Web UI

http://localhost:8000 with Docker, or `.venv/bin/python -m paperfinder --serve --port 8000` from source (listens on
`127.0.0.1` only).

1. Describe the papers you need in one or two sentences, with any conditions (study type, model size, years,
   venue, "not using ...").
2. Pick **Standard** (one pass, about 1.5 minutes) or **Deep** (several rounds: suggested titles, citations, new
   queries).
3. While it runs, the left column shows each step (reading the request, keyword search, vector search or why it
   was skipped, checking papers, confirming the best matches) and the conditions the agent read from your request.
4. The answer: a box saying whether this has been done (with quoted evidence, or the closest papers and the
   measured miss rate), a short summary, then the ranked papers. Each paper shows its label, the quoted sentence,
   a mark per condition, and links to the abstract, the evidence per condition, a BibTeX entry and citing papers.

### Command line

```bash
python -m paperfinder "randomized controlled trials of GLP-1 agonists in adolescents" --mode deep --json out.json
```

With Docker: `docker compose run --rm paperfinder search "..."`.

| Option | Meaning |
|---|---|
| `--mode standard` | one pass, judges up to 75 candidates (default) |
| `--mode deep` | several rounds: LLM-suggested titles, citation expansion, query expansion |
| `--rounds N` | maximum rounds in deep mode |
| `--json FILE` | write the full result (section 9) |
| `-v` | log every source call |

---

## 7. Configuration

Settings are environment variables (or lines in `.env`); defaults are in `paperfinder/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `PF_LLM` | `auto` | `auto`: OpenAI if `OPENAI_API_KEY` is set, otherwise `agy`; or force `openai`, `agy`, `offline` |
| `OPENAI_API_KEY` | – | OpenAI key (path A); its presence selects OpenAI |
| `PF_OPENAI_MODEL` | `gpt-5-mini` | OpenAI model |
| `OPENAI_BASE_URL` | OpenAI | another OpenAI-compatible endpoint |
| `PF_OPENAI_WORKERS` | `75` | OpenAI calls in parallel |
| `PF_OPENAI_JUDGE_BATCH` | `1` | papers per OpenAI judge call |
| `PF_OPENAI_JUDGE_EFFORT` | `low` | reasoning effort of the OpenAI judge |
| `PF_OPENAI_TIMEOUT` | `300` | seconds per OpenAI request |
| `PF_AGY_MODEL` | – | `agy` model for every step |
| `PF_AGY_PLANNER_MODEL` / `PF_AGY_JUDGE_MODEL` | `gemini-4-hydrogen-medium` / `-low` | `agy` models for planning and judging |
| `PF_AGY_TIMEOUT` | `300` | seconds per `agy` call |
| `PF_SIGNIN_CMD` | set by the image / Compose | sign-in command shown when `agy` is not signed in |
| `PF_AGY_WORKERS` | `4` | `agy` calls in parallel |
| `PF_JUDGE_BATCH` | `20` | papers per judging call |
| `OPENALEX_API_KEY` | – | optional; a free key raises the OpenAlex rate limit |
| `PF_CHANNELS_OFF` | – | sources to switch off, e.g. `arxiv` or `dense` |
| `PF_DENSE` | `auto` | vector search: `auto` (when an index is present), `0` off, `1` required |
| `PF_DENSE_INDEX` | `/index` in Docker, `data_ext/arxiv_dense` from source | index folder |
| `PF_DENSE_K` | `300` | papers taken from the index |
| `PF_DENSE_GATE` | `0.1` | share of arXiv-CS papers among the first 50 OpenAlex results needed to use the index |
| `PF_RERANK` | `auto` | embedding rerank: `auto`, `1` required, `0` off |
| `PF_RERANK_MODEL` | `hf_models/bge-small-en-v1.5` | embedding model folder |
| `PF_RERANK_POOL` | `300` | candidates reranked before judging |
| `PF_TODAY` | today | fixes today's date; "last year" and similar are read against it |
| `PF_CACHE` | `/data/pf_cache.sqlite` in Docker | cache of source responses (safe to delete) |
| `PF_RUNS` | `/data/runs` in Docker | one JSON file per search |
| `PF_EXISTENCE_CAL` | `existence_calibration.json` | miss rate shown with *Not found* |
| `PF_PORT` | `8000` | host port (Compose) |
| `PF_IMAGE`, `PF_INDEX_IMAGE` | published images | images used by Compose |

---

## 8. How it works

```
request
  1. analyse (LLM): conditions, keyword rewrites, years/venues/authors, intent (one paper or a set)
  2. keyword search: OpenAlex + arXiv with the request and the rewrites; drop records outside the requested
     years, venues or authors (checked on metadata, not by the LLM)
  3. vector search, computer science only: if >= 10% of the first 50 OpenAlex results are arXiv-CS papers,
     embed the request and add the 300 nearest papers from the index
  4. merge with reciprocal rank fusion, rerank with the embedding model
  5. judge the best 75: each condition gets satisfied / violated / undeterminable with a quote,
     and a quote is kept only if it is found in the paper text
  6. fewer than 5 relevant papers: retry once with broader queries
  7. deep mode: more rounds (suggested titles, citations from OpenAlex, new queries) until nothing new is found
  8. "Has anyone done this?"
       relevant papers found -> second check of up to 8: a paper counts only with a quote found in its abstract
       nothing relevant      -> follow the citations of the 5 closest papers, judge up to 40 more, decide again
  9. answer paragraph built by code from the counts and judged titles
```

| Module | Role |
|---|---|
| `paperfinder/agent.py` | orchestration: modes, rounds, retry, citation search, vector gate, second check, verdict, answer |
| `paperfinder/brain.py` | prompts and JSON schemas |
| `paperfinder/openai_llm.py`, `agy_llm.py`, `offline.py` | LLM backends |
| `paperfinder/sources/` | OpenAlex and arXiv clients with caching, throttling and retries (arXiv: 1 request / 3 s) |
| `paperfinder/dense.py` | vector index: loading, search, packing |
| `paperfinder/rerank.py` | embeddings for the rerank and the vector search |
| `paperfinder/judging.py`, `verify.py` | conditions to label; checking that quotes are in the text |
| `paperfinder/api.py`, `static/index.html` | web service and browser UI |
| `docker/` | container entrypoint and the index image |
| `existence_calibration.json` | the measured miss rate shown with *Not found* |

---

## 9. Output and HTTP API

The result JSON (`--json`, `/data/runs/<id>.json`, or `result` from the API) contains `plan` (the analysed
request), `results[]` (ranked papers with `label`, `score`, per-condition `checklist` with quotes, and `found_by`,
e.g. `["openalex", "dense"]`), `existence` (`verdict`, evidence or closest papers, miss rate), `answer`, `rounds[]`
(queries, sources and the vector-search decision), counts, `cost` and `errors`.

| Method and path | Body / result |
|---|---|
| `POST /api/search` | `{"query": "...", "mode": "standard" \| "deep", "max_rounds": 1-6}` → `{"job_id": "..."}` |
| `GET /api/jobs/{job_id}` | `status`, live `events`, and `result` when done |
| `GET /api/health` | backend, whether `agy` is installed, today's date |
| `GET /api/examples` | example requests shown in the UI |

```bash
curl -s -X POST localhost:8000/api/search -H 'content-type: application/json' \
     -d '{"query": "papers that evaluate LLMs as relevance judges for retrieval"}'
curl -s localhost:8000/api/jobs/<job_id> | python3 -m json.tool | head -40
```

---

## 10. Update, stop, remove

```bash
git pull                                       # new docker-compose.yml / .env.example, if any
docker compose pull && docker compose up -d    # new images
docker compose down                            # stop; volumes (searches, login, index) are kept
docker compose down -v                         # stop and delete the volumes as well
```

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| Page says `No language model is set up` | Neither path is ready: put `OPENAI_API_KEY` in `.env` (A) or sign in with `agy` (B), then `docker compose up -d`. |
| Log says `No OPENAI_API_KEY, so ... agy is used, but it is not signed in` | Same as the next row: sign in, or add a key. |
| `LLM backend: agy` although you wanted OpenAI | `OPENAI_API_KEY` is empty in `.env`, or `PF_LLM=agy` is set. Fix and `docker compose up -d`. |
| `OpenAI rejected the API key (HTTP 401)` | Wrong or revoked key: replace it in `.env`, then `docker compose up -d`. |
| `model ... is not available to this key` | Set `PF_OPENAI_MODEL` to a model your key can use. |
| `No vector index in /index` in the log | The index volume is empty: run `docker compose up -d` again, or without Compose the `paperfinder-index` command in section 3. |
| `env_file ... path` not understood | Compose is older than v2.24: update Docker, or remove the `env_file` block and pass variables with `-e`. |
| Port 8000 already in use | Set `PF_PORT=8080` in `.env`. |
| `agy` asks for the login every time | Mount the same volume each run: `-v pf-home:/home/app`. |
| Page or search says `agy is not signed in` | Path B: sign in with `docker compose run --rm paperfinder agy`, or switch to path A with a key. The login can also expire; sign in again. |
| `agy error (check the model ...)` | Set `PF_AGY_MODEL` to a model listed by `agy models`. |
| `QuotaExceeded ... resets in …` (`agy`) | The account's quota is used up; wait or switch account. |
| `channel arxiv failed ... HTTP 403/429` | arXiv is refusing requests for now; the search continues with OpenAlex. Retry later. |
| The container stops while loading | Give Docker at least 2 GB of memory; the index alone takes about 0.5 GB. |

---

## 12. Known limitations

- **Speed.** A standard search takes about 1.5 minutes with `agy` (path B), because each LLM call starts a new
  process.
- **Vector search is computer science only.** Other fields rely on keyword search and miss papers that use other
  words than the request.
- **The index is a snapshot** (arXiv up to 22 October 2026). Newer papers still come in through keyword search.
- **The miss rate behind *Not found*** (5.3%) was measured on a small set of questions that were also used to write
  the second check's instructions, so it is probably optimistic.
- **Models.** The agent was evaluated with `gemini-4-hydrogen` through `agy` (path B). Path A uses the same
  prompts, but its quality has not been measured. Whether automated use of `agy` is allowed by its terms has not
  been confirmed.
- **Venue filters** rely on OpenAlex metadata, which is sometimes missing or inconsistent.
