"""LLM-backed reasoning steps: query analysis, per-criterion judging, title suggestions and query reformulation. All outputs are JSON-schema constrained."""
from __future__ import annotations

import datetime as dt
import json
from typing import Protocol

from .config import Settings
from .models import Criterion, CriterionJudgment, Paper, QueryPlan

NULLABLE_INT = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
CRIT_TYPES = ["topic", "study_design", "negation", "numeric", "role", "contribution"]


class Brain(Protocol):
    def analyze(self, query: str, today: dt.date) -> QueryPlan: ...
    def judge(self, plan: QueryPlan, paper: Paper) -> list[CriterionJudgment]: ...
    def expand_queries(self, plan: QueryPlan, relevant_titles: list[str], n: int) -> list[str]: ...
    def judge_many(self, plan: QueryPlan, papers: list[Paper]) -> list[list[CriterionJudgment]]: ...
    def suggest_papers(self, plan: QueryPlan, n: int) -> list[dict]: ...
    def broaden_queries(self, plan: QueryPlan, n: int) -> list[str]: ...


# ---------------------------------------------------------------------------- prompts
ANALYZE_SYSTEM = """You turn a researcher's natural-language request for papers into a structured search plan.

Return:
- intent: "specific" if the user wants one particular known paper, else "set".
- criteria: every condition a paper must meet, split into atomic criteria. Give each a short id (c1, c2, ...),
  a precise description, a type and a weight (weights of all criteria sum to 1):
    topic         - what the paper must be about
    study_design  - what KIND of study the paper itself must be (e.g. RCT, user study, survey)
    negation      - something the paper must NOT do/use/include
    numeric       - a quantitative threshold on the object of study (e.g. ">7B parameters", ">10,000 patients")
    role          - an entity must play a specific role (e.g. GPT-4 as the model under test, not as a judge)
    contribution  - what the paper must contribute (e.g. releases a new dataset)
  Keep metadata (years, venues, authors) out of criteria; put them in the metadata fields.
- reformulations: diverse keyword-style search queries (different vocabularies/synonyms a domain expert would use;
  include the expert term if the user used lay language). Do not include negated terms as search keywords.
- year_min / year_max: only if the user constrains publication time. Resolve relative expressions
  ("last year", "past six months", "recent") against TODAY given in the request. Use null otherwise.
- authors, venues: only if explicitly requested.
- notes: one sentence on anything ambiguous."""

ANALYZE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["intent", "criteria", "reformulations", "year_min", "year_max", "authors", "venues", "notes"],
    "properties": {
        "intent": {"type": "string", "enum": ["set", "specific"]},
        "criteria": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["id", "description", "type", "weight"],
            "properties": {"id": {"type": "string"}, "description": {"type": "string"},
                           "type": {"type": "string", "enum": CRIT_TYPES}, "weight": {"type": "number"}}}},
        "reformulations": {"type": "array", "items": {"type": "string"}},
        "year_min": NULLABLE_INT, "year_max": NULLABLE_INT,
        "authors": {"type": "array", "items": {"type": "string"}},
        "venues": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
}

JUDGE_SYSTEM = """You check whether ONE paper satisfies each criterion of a literature request, using ONLY the
paper text provided (title, abstract, retrieved passages). For each criterion return a verdict:
  satisfied       - the provided text gives positive evidence the paper itself meets the criterion
  violated        - the provided text shows the paper does not meet it
  undeterminable  - the provided text is insufficient to decide
Rules by criterion type (these are strict):
  study_design: the paper ITSELF must be that kind of study. Reviews, meta-analyses, protocols without results,
    commentaries and position statements that DISCUSS such studies are "violated".
  negation: "satisfied" requires positive evidence that the excluded thing is not used (e.g. the method is
    described and it is clearly something else). Merely not mentioning it is "undeterminable", never "satisfied".
  numeric: compare the threshold strictly (">7B" excludes exactly 7B). The number must describe the object of
    study (the model evaluated, the cohort analysed) - not related work, baselines, or auxiliary components
    such as a model used only to generate data. No number in the text -> "undeterminable".
  role: the entity must play the required role in this paper's own experiments.
  contribution: the paper itself must make the contribution (e.g. release the dataset), not just use one.
quote: copy an exact, verbatim span (max 40 words) from the provided text that supports your verdict; use ""
  when nothing in the text applies. Never paraphrase inside quote.
reason: one short sentence."""


def _judge_schema(criteria: list[Criterion]) -> dict:
    return {
        "type": "object", "additionalProperties": False, "required": ["judgments"],
        "properties": {"judgments": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["criterion_id", "verdict", "quote", "reason"],
            "properties": {"criterion_id": {"type": "string", "enum": [c.id for c in criteria]},
                           "verdict": {"type": "string", "enum": ["satisfied", "violated", "undeterminable"]},
                           "quote": {"type": "string"}, "reason": {"type": "string"}}}}},
    }


EXPAND_SYSTEM = """Given a literature request and titles of papers already confirmed relevant, write new keyword
search queries that would find OTHER relevant papers the current queries may miss: use alternative terminology,
neighbouring communities' vocabulary, and specific method/dataset names seen in the titles. One query per line
item; no duplicates of the existing queries."""

EXPAND_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["queries"],
                 "properties": {"queries": {"type": "array", "items": {"type": "string"}}}}


SUGGEST_SYSTEM = """From your own knowledge of the literature, list real, published research papers that match the
researcher's request. Give each title exactly as published and the publication year if you know it (else null).
Only list papers you are confident exist: every title is checked against a bibliographic database and titles that
cannot be found are discarded and counted against you. Never invent or paraphrase titles. Fewer correct titles are
better than many guesses."""

SUGGEST_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["papers"],
                  "properties": {"papers": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False, "required": ["title", "year"],
                      "properties": {"title": {"type": "string"}, "year": NULLABLE_INT}}}}}

BROADEN_SYSTEM = """A literature search for the request below found too few relevant papers. Write BROADER keyword
search queries (2-6 words each) that cover only the TOPIC of the request: leave out study-design, numeric,
negation, role and contribution conditions (those are still checked later, paper by paper), use more general
terms, synonyms and the vocabulary of neighbouring fields. No duplicates of the existing queries."""


VERIFY_SYSTEM_V1 = """A researcher asks whether anyone has already done what the request below describes. A first-pass
judge has short-listed some candidate papers. Your job is to be the sceptical second check: a wrong "yes, this
exists" is worse than a missed paper, because the user may then drop an idea that is actually new.

Step 1 - core_requirement: in one sentence, state what a paper must ITSELF do to count as an answer. Name the
specific thing that separates this request from its general topic: the particular mechanism, setting, object of
study, kind of study or contribution the user asks about (e.g. "feeds the pretrained weight matrix, not the
activations, into the adapter"; "evaluates how existing retrieval systems cope with multi-constraint queries").
Step 2 - for EACH paper, answer "yes" only if the provided text explicitly shows that the paper itself does the core
requirement AND meets every listed criterion. Answer "no" if the paper only shares the topic, uses a related or more
general technique, does something similar in a different setting or for a different object, studies a different
aspect, or if the text is too thin to tell. When in doubt, answer "no".
quote: for "yes", copy the exact, verbatim span (max 40 words) from that paper's text that shows the core
requirement - never paraphrase; for "no" use "".
reason: one short sentence."""

VERIFY_SYSTEM = """A researcher wants to know whether work like the request below already exists. A first-pass judge
has short-listed some candidate papers. Check each one the way a careful expert in the field would: a wrong "yes"
makes the user drop an idea that may be new, a wrong "no" makes them redo existing work - both are costly.

Step 1 - core_requirement: in one sentence, state what a paper must do to count as an answer, read the way the user
means it. Keep the specific thing the request names (a particular mechanism, setting, object of study, kind of study
or contribution), but do not add conditions the user did not state. Ignore claims of priority such as "first" or
"originally": they cannot be checked from one paper's text (earlier work is the search's job). If the request just
asks for papers on a topic, the core requirement is working on that topic in the way described.
Step 2 - for EACH paper answer "yes" if its provided text shows that the paper does the core requirement and does
not contradict any listed criterion. Differences of wording or emphasis do not matter, and a paper that studies,
evaluates, benchmarks or reviews the thing asked about counts, unless the request asks for a particular kind of
study. Answer "no" if the paper shares only the general topic but not the specific thing the request names, does it
in a clearly different setting or for a different object, or if its text gives no evidence either way (e.g. no
abstract).
quote: for "yes", copy the exact, verbatim span (max 40 words) from that paper's text that shows the core
requirement - never paraphrase; for "no" use "".
reason: one short sentence."""


def _paper_block(p: Paper) -> str:
    meta = f"Title: {p.title}\nYear: {p.year}\nVenue: {p.venue or 'unknown'}"
    body = f"Abstract: {p.abstract or '(not available)'}"
    snips = "\n".join(f"Passage {i+1}: {s}" for i, s in enumerate(p.snippets[:6]))
    return "\n".join(x for x in (meta, body, snips) if x)


def _criteria_block(plan: QueryPlan) -> str:
    return "\n".join(f"- {c.id} [{c.type}]: {c.description}" for c in plan.criteria)


class LLMBrain:
    """Provider-agnostic: `llm` is any object with json_call(system, user, schema, model, effort, max_tokens)."""

    def __init__(self, settings: Settings, llm, planner_model: str, judge_model: str):
        self.s = settings
        self.llm = llm
        self.planner_model, self.judge_model = planner_model, judge_model
        self.verify_model = planner_model          # second check for "Has anyone done X?" (stronger effort than the judge)

    def analyze(self, query: str, today: dt.date) -> QueryPlan:
        out = self.llm.json_call(system=ANALYZE_SYSTEM, user=f"TODAY: {today.isoformat()}\nREQUEST: {query}",
                                 schema=ANALYZE_SCHEMA, model=self.planner_model, effort=self.s.planner_effort)
        crits = [Criterion(c["id"], c["description"], c["type"], float(c["weight"])) for c in out["criteria"]]
        if not crits:
            crits = [Criterion("c1", query, "topic", 1.0)]
        refs = [q for q in out["reformulations"] if q.strip()][: self.s.n_reformulations]
        return QueryPlan(original=query, intent=out["intent"], criteria=crits, reformulations=refs,
                         year_min=out["year_min"], year_max=out["year_max"], authors=out["authors"],
                         venues=out["venues"], notes=out["notes"])

    def judge(self, plan: QueryPlan, paper: Paper) -> list[CriterionJudgment]:
        user = f"REQUEST: {plan.original}\nCRITERIA:\n{_criteria_block(plan)}\n\nPAPER:\n{_paper_block(paper)}"
        out = self.llm.json_call(system=JUDGE_SYSTEM, user=user, schema=_judge_schema(plan.criteria),
                                 model=self.judge_model, effort=self.s.judge_effort, max_tokens=4000)
        return [CriterionJudgment(j["criterion_id"], j["verdict"], j["quote"], j["reason"]) for j in out["judgments"]]

    def expand_queries(self, plan: QueryPlan, relevant_titles: list[str], n: int) -> list[str]:
        user = (f"REQUEST: {plan.original}\nEXISTING QUERIES: {json.dumps(plan.reformulations)}\n"
                f"RELEVANT TITLES:\n" + "\n".join(f"- {t}" for t in relevant_titles[:20]) + f"\nWrite {n} queries.")
        out = self.llm.json_call(system=EXPAND_SYSTEM, user=user, schema=EXPAND_SCHEMA,
                                 model=self.planner_model, effort=self.s.planner_effort, max_tokens=2000)
        return [q for q in out["queries"] if q.strip()][:n]

    def suggest_papers(self, plan: QueryPlan, n: int) -> list[dict]:
        """LLM-proposed candidate titles (unverified; the agent checks each one against OpenAlex)."""
        years = ""
        if plan.year_min or plan.year_max:
            years = f"\nPUBLICATION YEARS: {plan.year_min or 'any'}-{plan.year_max or 'any'}"
        user = (f"REQUEST: {plan.original}\nCRITERIA:\n{_criteria_block(plan)}{years}\n"
                f"List up to {n} papers.")
        out = self.llm.json_call(system=SUGGEST_SYSTEM, user=user, schema=SUGGEST_SCHEMA,
                                 model=self.planner_model, effort=self.s.planner_effort, max_tokens=3000)
        return [{"title": x["title"].strip(), "year": x.get("year")} for x in out["papers"] if x["title"].strip()][:n]

    def broaden_queries(self, plan: QueryPlan, n: int) -> list[str]:
        topics = [c.description for c in plan.criteria if c.type == "topic"] or [plan.original]
        user = (f"REQUEST: {plan.original}\nTOPIC CRITERIA: {json.dumps(topics)}\n"
                f"EXISTING QUERIES: {json.dumps(plan.reformulations)}\nWrite {n} queries.")
        out = self.llm.json_call(system=BROADEN_SYSTEM, user=user, schema=EXPAND_SCHEMA,
                                 model=self.planner_model, effort=self.s.planner_effort, max_tokens=1500)
        return [q for q in out["queries"] if q.strip()][:n]

    def verify_existence(self, plan: QueryPlan, papers: list[Paper], system: str | None = None) -> dict:
        """Part 3 second check: which short-listed papers really do what the request asks (one call for all)."""
        ids = [f"P{i+1}" for i in range(len(papers))]
        blocks = "\n\n".join(f"=== {pid} ===\n{_paper_block(p)}" for pid, p in zip(ids, papers))
        user = (f"REQUEST: {plan.original}\nCRITERIA:\n{_criteria_block(plan)}\n\n"
                f"CANDIDATE PAPERS ({len(papers)}):\n\n{blocks}")
        schema = {"type": "object", "additionalProperties": False, "required": ["core_requirement", "papers"],
                  "properties": {"core_requirement": {"type": "string"},
                                 "papers": {"type": "array", "items": {
                                     "type": "object", "additionalProperties": False,
                                     "required": ["paper_id", "verdict", "quote", "reason"],
                                     "properties": {"paper_id": {"type": "string", "enum": ids},
                                                    "verdict": {"type": "string", "enum": ["yes", "no"]},
                                                    "quote": {"type": "string"}, "reason": {"type": "string"}}}}}}
        out = self.llm.json_call(system=system or VERIFY_SYSTEM, user=user, schema=schema, model=self.verify_model,
                                 effort=self.s.planner_effort, max_tokens=min(16000, 600 * len(papers) + 1000))
        by_id = {x["paper_id"]: x for x in out["papers"]}
        return {"core_requirement": out["core_requirement"],
                "papers": [by_id.get(pid, {"verdict": "no", "quote": "", "reason": "not returned"}) for pid in ids]}

    # ---------------------------------------------------------------- batched variants
    # Several papers per call: ~10x fewer requests (needed for rate-limited keys, cheaper everywhere).
    def judge_many(self, plan: QueryPlan, papers: list[Paper]) -> list[list[CriterionJudgment]]:
        ids = [f"P{i+1}" for i in range(len(papers))]
        blocks = "\n\n".join(f"=== {pid} ===\n{_paper_block(p)}" for pid, p in zip(ids, papers))
        user = (f"REQUEST: {plan.original}\nCRITERIA:\n{_criteria_block(plan)}\n\n"
                f"Judge EACH of the {len(papers)} papers below independently (quotes must come from that paper).\n\n{blocks}")
        schema = {"type": "object", "additionalProperties": False, "required": ["papers"],
                  "properties": {"papers": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False, "required": ["paper_id", "judgments"],
                      "properties": {"paper_id": {"type": "string", "enum": ids},
                                     "judgments": _judge_schema(plan.criteria)["properties"]["judgments"]}}}}}
        out = self.llm.json_call(system=JUDGE_SYSTEM, user=user, schema=schema, model=self.judge_model,
                                 effort=self.s.judge_effort, max_tokens=min(32000, 1500 * len(papers) + 1000))
        by_id = {x["paper_id"]: x["judgments"] for x in out["papers"]}
        return [[CriterionJudgment(j["criterion_id"], j["verdict"], j["quote"], j["reason"]) for j in by_id.get(pid, [])]
                for pid in ids]

def make_brain(settings: Settings, backend: str):
    """Factory: 'agy' -> Antigravity CLI (default), 'openai' -> OpenAI API (speed comparison with Asta's model),
    'offline' -> heuristics (tests/demo)."""
    from .llm import LLMConfigError
    if backend == "agy":
        if not settings.agy_installed():
            raise LLMConfigError("No language model is set up. Either put OPENAI_API_KEY in .env (OpenAI), or install "
                                 "the Antigravity CLI and sign in with `agy` (Gemini). See README, sections 2 and 3.")
        from .agy_llm import AgyJSON
        return LLMBrain(settings, AgyJSON(binary=settings.agy_bin, timeout_s=settings.agy_timeout_s,
                                          use_pty=settings.agy_use_pty),
                        settings.agy_planner_model, settings.agy_judge_model)
    if backend == "openai":
        import os
        if not (os.environ.get("OPENAI_API_KEY") or "").strip():
            raise LLMConfigError("PF_LLM=openai needs OPENAI_API_KEY (in .env or the environment).")
        try:
            from .openai_llm import OpenAIJSON
        except ImportError as e:
            raise LLMConfigError("The openai package is missing: pip install -e \".[openai]\"") from e
        return LLMBrain(settings, OpenAIJSON(default_model=settings.openai_model, prices=settings.openai_prices,
                                           timeout_s=settings.openai_timeout_s),
                        settings.openai_model, settings.openai_model)
    if backend == "offline":
        from .offline import OfflineBrain
        return OfflineBrain()
    raise ValueError(f"unknown LLM backend {backend!r} (use agy, openai or offline)")

