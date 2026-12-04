"""Runtime configuration, read from environment variables (never hard-code keys)."""
from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Load KEY=VALUE lines from a local, git-ignored .env file (never overrides real env vars)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


@dataclass
class Settings:
    # --- LLM -------------------------------------------------------------
    # The only LLM backend is "agy" (Antigravity CLI, uses the CLI's own login; no API keys).
    # "offline" = deterministic heuristics (no LLM; tests/demo only, must be chosen explicitly).
    # auto (default): OpenAI when OPENAI_API_KEY is set, otherwise the Antigravity CLI. Or force agy / openai / offline.
    llm_backend: str = field(default_factory=lambda: _env("PF_LLM", "auto") or "auto")
    planner_effort: str = field(default_factory=lambda: _env("PF_PLANNER_EFFORT", "medium"))
    judge_effort: str = field(default_factory=lambda: _env("PF_JUDGE_EFFORT", "low"))
    # Antigravity CLI backend: uses the CLI's own login.
    agy_bin: str = field(default_factory=lambda: _env("PF_AGY_BIN", "agy"))
    # Gemini models only (agy also offers non-Gemini models). The slug suffix fixes the reasoning effort.
    # Default: gemini-4-hydrogen (available on the current account). Most reported runs used gemini-4-argon, which ranked
    # best in eval/model_bench_2026-11-25.md; set PF_AGY_MODEL=gemini-4-argon-medium (or the two variables) to use it.
    # PF_AGY_MODEL overrides both.
    agy_planner_model: str = field(default_factory=lambda: _env("PF_AGY_MODEL") or _env("PF_AGY_PLANNER_MODEL", "gemini-4-hydrogen-medium"))
    agy_judge_model: str = field(default_factory=lambda: _env("PF_AGY_MODEL") or _env("PF_AGY_JUDGE_MODEL", "gemini-4-hydrogen-low"))
    agy_timeout_s: float = field(default_factory=lambda: float(_env("PF_AGY_TIMEOUT", "300")))
    agy_use_pty: bool = field(default_factory=lambda: _env("PF_AGY_PTY", "0") == "1")   # 1 = always use a pseudo-terminal

    # OpenAI backend (PF_LLM=openai; OPENAI_API_KEY from the environment / .env). gpt-5-mini = Asta's config model.
    openai_model: str = field(default_factory=lambda: _env("PF_OPENAI_MODEL", "gpt-5-mini"))
    # Judge like Asta's relevance_judgement config (openai_concurrency = 75): one paper per call, all calls at once.
    # 20-paper batches took 117-166 s per call (measured 2026-12-03). Effort "low", not Asta's "minimal": at
    # minimal the judge read a negation criterion backwards and a search fell from ~30 relevant papers to 3
    # (2026-12-04); at low the slowest judge call took 23-27 s instead of ~15 s.
    openai_workers: int = field(default_factory=lambda: int(_env("PF_OPENAI_WORKERS", "75")))
    openai_judge_batch: int = field(default_factory=lambda: int(_env("PF_OPENAI_JUDGE_BATCH", "1")))
    openai_judge_effort: str = field(default_factory=lambda: _env("PF_OPENAI_JUDGE_EFFORT", "low"))
    # Seconds per request. A 20-paper judge batch with gpt-5-mini can take over 2 minutes (measured 2026-12-03).
    openai_timeout_s: float = field(default_factory=lambda: float(_env("PF_OPENAI_TIMEOUT", "300")))
    # USD per 1M tokens (input, cached input, output). gpt-5-mini list price checked 2026-11-30 on
    # openai.com/api/pricing; reasoning tokens are billed as output. Override when prices change.
    openai_prices: tuple = field(default_factory=lambda: tuple(float(x) for x in (
        _env("PF_OPENAI_PRICES", "0.25,0.025,2.0") or "").split(",")))

    # Channels to switch off, comma-separated (e.g. "arxiv" to reproduce an OpenAlex-only configuration).
    channels_off: set = field(default_factory=lambda: {c.strip() for c in (_env("PF_CHANNELS_OFF", "") or "").split(",") if c.strip()})

    # --- Scholarly APIs ----------------------------------------------------
    openalex_api_key: str | None = field(default_factory=lambda: _env("OPENALEX_API_KEY"))
    user_agent: str = "paperfinder-research-prototype/0.1"

    # --- Search budget ------------------------------------------------------
    per_channel_limit: int = 50          # results requested per query per channel
    n_reformulations: int = 3            # LLM query rewrites in round 1
    judge_budget_per_round: int = 120    # max papers judged per round
    max_rounds: int = 4
    citation_seeds: int = 8              # relevant papers used to expand citations
    citation_limit: int = 60             # citing/cited papers fetched per seed
    standard_judge_budget: int = 75      # standard mode = one fast pass (Asta "fast" judges up to 75)
    llm_suggest_n: int = 15              # titles the LLM proposes for the llm_suggest channel (deep mode)
    specific_suggest_n: int = 5          # ... for a specific-paper request
    # Part 3 "Has anyone done X?": before answering "not found", follow citations of the closest papers
    existence_escalation: bool = True
    existence_seeds: int = 5             # closest (partial) papers whose citations are followed
    existence_budget: int = 40           # extra judgments for the escalation
    existence_verify: bool = True        # sceptical second LLM check before answering "exists"
    existence_verify_max: int = 8        # short-listed papers sent to that check
    adaptive_retry: bool = True          # broaden retrieval when round 1 finds too few relevant papers
    retry_min_relevant: int = 5          # "too few" threshold K
    n_broaden: int = 4                   # broadened queries in the retry
    # Fewer, larger calls: each agy call carries ~20k tokens of agent prompt and ~4 s of process start-up.
    judge_batch_size: int = field(default_factory=lambda: int(_env("PF_JUDGE_BATCH", "20")))      # papers per judge call
    agy_workers: int = field(default_factory=lambda: int(_env("PF_AGY_WORKERS", "4")))            # parallel agy calls
    # Semantic rerank before judging (local embedding model; "auto" = on when the model folder exists).
    rerank: str = field(default_factory=lambda: _env("PF_RERANK", "auto") or "auto")
    rerank_model: Path = field(default_factory=lambda: Path(_env("PF_RERANK_MODEL", str(PROJECT_ROOT / "hf_models" / "bge-small-en-v1.5"))))
    rerank_pool: int = field(default_factory=lambda: int(_env("PF_RERANK_POOL", "300")))         # candidates reranked
    # Dense search over arXiv cs.* / stat.ML (paperfinder/dense.py). "auto" = on when the index folder and the
    # embedding model exist; it is used only for computer-science requests: when at least `dense_gate` of the first
    # `dense_gate_top` OpenAlex candidates are papers in the index. Otherwise the search runs as before.
    # Threshold check (2026-12-03): 50 RealScholarQuery + 8 CS stress questions all >= 0.20; 3 non-CS stress and
    # 7 other non-CS questions all 0.00.
    dense: str = field(default_factory=lambda: _env("PF_DENSE", "auto") or "auto")
    dense_index: Path = field(default_factory=lambda: Path(_env("PF_DENSE_INDEX", str(PROJECT_ROOT / "data_ext" / "arxiv_dense"))))
    dense_k: int = field(default_factory=lambda: int(_env("PF_DENSE_K", "300")))                 # papers taken from the index
    dense_gate: float = field(default_factory=lambda: float(_env("PF_DENSE_GATE", "0.1")))
    dense_gate_top: int = 50
    # Only for benchmark runs: ignore index papers first posted on or after this date (e.g. "2024-10-01").
    dense_max_date: str | None = field(default_factory=lambda: _env("PF_DENSE_MAX_DATE"))

    # --- Storage (defaults live in the project root, independent of the working directory) --
    cache_path: Path = field(default_factory=lambda: Path(_env("PF_CACHE", str(PROJECT_ROOT / ".pf_cache.sqlite"))))
    runs_dir: Path = field(default_factory=lambda: Path(_env("PF_RUNS", str(PROJECT_ROOT / "runs"))))
    # measured miss rate of the "Has anyone done X?" check (eval/existence_eval.py --write-calibration)
    existence_calibration_path: Path = field(default_factory=lambda: Path(_env("PF_EXISTENCE_CAL", str(PROJECT_ROOT / "existence_calibration.json"))))
    calibration_path: Path = field(default_factory=lambda: Path(_env("PF_CALIBRATION", str(PROJECT_ROOT / "calibration.json"))))

    # Today's date is computed at run time (Part 1 found a hard-coded year in the
    # Paper Finder snapshot and stale temporal reasoning in Asta's planner).
    today: _dt.date = field(default_factory=lambda: _dt.date.fromisoformat(_env("PF_TODAY")) if _env("PF_TODAY") else _dt.date.today())

    def resolved_llm_backend(self) -> str:
        """PF_LLM as given, or for "auto": "openai" when OPENAI_API_KEY is set, otherwise "agy"."""
        if self.llm_backend in ("auto", ""):
            return "openai" if _env("OPENAI_API_KEY") else "agy"
        return self.llm_backend

    def agy_installed(self) -> bool:
        import shutil
        return bool(shutil.which(self.agy_bin)) or Path(self.agy_bin).is_file()
