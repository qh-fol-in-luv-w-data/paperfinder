"""Deterministic, LLM-free implementation of the Brain protocol.

Used for unit tests and for running the full pipeline without API credentials. It is
intentionally simple (lexical heuristics) and is NOT the system evaluated in the report."""
from __future__ import annotations

import datetime as dt
import re

from .models import Criterion, CriterionJudgment, Paper, QueryPlan

STOP = set("""a an the of for and or in on to with by from that which who whom whose is are was were be been being
as at into about over under than this these those their its it any some all papers paper studies study research
work works find show me please recent new using use used based approach approaches method methods""".split())

NEG_RE = re.compile(r"\b(?:that|which)?\s*(?:do(?:es)? not|don't|doesn't|without|not using|exclud(?:e|ing))\s+(?:use\s+|using\s+)?([a-z0-9 \-]+?)(?:[,.;]|$)", re.I)
NUM_RE = re.compile(r"\b(more than|over|at least|greater than|>)\s*([\d.,]+)\s*([a-z%]+)?", re.I)
DESIGN_RE = re.compile(r"\b(randomi[sz]ed controlled trials?|randomi[sz]ed (?:trials?|experiments?)|rcts?|user stud(?:y|ies)|meta-analys[ie]s|systematic reviews?|surveys?)\b", re.I)
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", (text or "").lower()) if w not in STOP and len(w) > 2]


def overlap(a: str, b: str) -> float:
    wa, wb = set(content_words(a)), set(content_words(b))
    return len(wa & wb) / max(1, len(wa))


def resolve_years(q: str, today: dt.date) -> tuple[int | None, int | None]:
    ql = q.lower()
    m = re.search(r"\b(?:in|from|published in)\s+((?:19|20)\d{2})\b", ql)
    if m:
        y = int(m.group(1)); return y, y
    m = re.search(r"\b(?:since|after)\s+((?:19|20)\d{2})\b", ql)
    if m:
        return int(m.group(1)), None
    if "last year" in ql:
        return today.year - 1, today.year - 1
    m = re.search(r"\b(?:last|past)\s+(\w+)\s+months?\b", ql)
    if m:
        words = {"one": 1, "two": 2, "three": 3, "six": 6, "twelve": 12}
        n = int(m.group(1)) if m.group(1).isdigit() else words.get(m.group(1), 6)
        start = (today.replace(day=1) - dt.timedelta(days=31 * n))
        return start.year, today.year
    if re.search(r"\brecent\b", ql):
        return today.year - 2, today.year
    return None, None


class OfflineBrain:
    def analyze(self, query: str, today: dt.date) -> QueryPlan:
        crits: list[Criterion] = []
        topic = query
        for m in NEG_RE.finditer(query):
            crits.append(Criterion(f"c{len(crits)+2}", f"does not use {m.group(1).strip()}", "negation"))
            topic = topic.replace(m.group(0), " ")
        for m in NUM_RE.finditer(query):
            crits.append(Criterion(f"c{len(crits)+2}", f"{m.group(1)} {m.group(2)} {m.group(3) or ''}".strip(), "numeric"))
        dm = DESIGN_RE.search(query)
        if dm:
            crits.append(Criterion(f"c{len(crits)+2}", f"the paper is a {dm.group(1)}", "study_design"))
        crits.insert(0, Criterion("c1", topic.strip(), "topic"))
        w = 1.0 / len(crits)
        for c in crits:
            c.weight = w
        y0, y1 = resolve_years(query, today)
        kw = " ".join(content_words(topic)[:8])
        refs = [r for r in {kw, " ".join(content_words(topic)[:4])} if r]
        intent = "specific" if re.match(r"^\s*(which|what) paper\b|^the paper that\b", query, re.I) else "set"
        return QueryPlan(original=query, intent=intent, criteria=crits, reformulations=refs,
                         year_min=y0, year_max=y1, notes="offline heuristic plan")

    @staticmethod
    def _best_sentence(text: str, probe: str) -> tuple[str, float]:
        best, score = "", 0.0
        for s in SENT_RE.split(text or ""):
            sc = overlap(probe, s)
            if sc > score:
                best, score = s.strip(), sc
        return best, score

    def judge(self, plan: QueryPlan, paper: Paper) -> list[CriterionJudgment]:
        text = paper.evidence_text()
        out = []
        for c in plan.criteria:
            sent, sc = self._best_sentence(text, c.description)
            if c.type == "topic":
                v = "satisfied" if sc >= 0.5 else ("undeterminable" if sc >= 0.25 else "violated")
            elif c.type == "negation":
                term = c.description.replace("does not use", "").strip()
                v = "violated" if term and term.lower() in text.lower() else "undeterminable"
                sent = sent if v == "violated" else ""
            elif c.type == "study_design":
                tl = (paper.title + " " + (paper.abstract or "")).lower()
                if re.search(r"meta-analys|systematic review|narrative review|\breview\b|consensus|protocol", tl):
                    v = "violated"
                elif re.search(r"randomi[sz]ed|participants|user study", tl):
                    v = "satisfied"
                else:
                    v = "undeterminable"
            else:
                v = "undeterminable"
            out.append(CriterionJudgment(c.id, v, sent if v != "undeterminable" else "", f"offline lexical score {sc:.2f}"))
        return out

    def expand_queries(self, plan: QueryPlan, relevant_titles: list[str], n: int) -> list[str]:
        qs = []
        for t in relevant_titles[:n]:
            kw = " ".join(content_words(t)[:6])
            if kw and kw not in plan.reformulations:
                qs.append(kw)
        return qs[:n]

    def judge_many(self, plan: QueryPlan, papers: list[Paper]) -> list[list[CriterionJudgment]]:
        return [self.judge(plan, p) for p in papers]

    def suggest_papers(self, plan: QueryPlan, n: int) -> list[dict]:
        return []        # no world knowledge offline: the llm_suggest channel stays empty

    def broaden_queries(self, plan: QueryPlan, n: int) -> list[str]:
        topic = " ".join(c.description for c in plan.criteria if c.type == "topic") or plan.original
        words = content_words(topic)
        qs = [" ".join(words[i:i + 3]) for i in range(0, max(1, len(words) - 1), 2)]
        return [q for q in dict.fromkeys(qs) if q and q not in plan.reformulations][:n]
