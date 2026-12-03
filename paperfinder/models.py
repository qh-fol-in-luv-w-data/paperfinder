"""Core data structures shared across the pipeline."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

Verdict = Literal["satisfied", "violated", "undeterminable"]
CriterionType = Literal["topic", "study_design", "negation", "numeric", "role", "contribution"]


def norm_title(t: str) -> str:
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


@dataclass
class Paper:
    key: str                      # canonical id: "doi:..." | "arxiv:..." | "t:<normalized title>"
    title: str
    year: int | None = None
    venue: str | None = None
    abstract: str | None = None
    authors: list[str] = field(default_factory=list)
    citation_count: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    s2_id: str | None = None
    openalex_id: str | None = None
    url: str | None = None
    snippets: list[str] = field(default_factory=list)   # passages returned by snippet search

    def merge(self, other: "Paper") -> None:
        # The published version wins over a preprint for venue and year (a preprint's venue is just "arXiv").
        if is_preprint_venue(self.venue) and other.venue and not is_preprint_venue(other.venue):
            self.venue, self.year = other.venue, other.year or self.year
        for f in ("year", "venue", "abstract", "citation_count", "doi", "arxiv_id", "s2_id", "openalex_id", "url"):
            if getattr(self, f) in (None, "") and getattr(other, f) not in (None, ""):
                setattr(self, f, getattr(other, f))
        if not self.authors and other.authors:
            self.authors = other.authors
        for s in other.snippets:
            if s not in self.snippets:
                self.snippets.append(s)

    def evidence_text(self) -> str:
        parts = [self.title or ""]
        if self.abstract:
            parts.append(self.abstract)
        parts.extend(self.snippets[:6])
        return "\n\n".join(p for p in parts if p)


def paper_key(doi: str | None = None, arxiv_id: str | None = None, title: str | None = None) -> str:
    if doi:
        d = doi.lower().replace("https://doi.org/", "").strip()
        # arXiv DOIs and arXiv ids refer to the same work.
        m = re.match(r"10\.48550/arxiv\.(.+)", d)
        if m:
            return "arxiv:" + re.sub(r"v\d+$", "", m.group(1))
        return "doi:" + d
    if arxiv_id:
        return "arxiv:" + re.sub(r"v\d+$", "", arxiv_id.lower())
    return "t:" + norm_title(title or "")


@dataclass
class Criterion:
    id: str
    description: str
    type: CriterionType = "topic"
    weight: float = 1.0


@dataclass
class QueryPlan:
    original: str
    intent: Literal["set", "specific"] = "set"
    criteria: list[Criterion] = field(default_factory=list)
    reformulations: list[str] = field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None
    authors: list[str] = field(default_factory=list)
    venues: list[str] = field(default_factory=list)
    notes: str = ""
    # filled by the agent for venue / author requests: OpenAlex ids and names they resolved to
    venue_ids: list[str] = field(default_factory=list)
    venue_names: list[str] = field(default_factory=list)
    author_ids: list[str] = field(default_factory=list)


@dataclass
class CriterionJudgment:
    criterion_id: str
    verdict: Verdict
    quote: str = ""
    reason: str = ""
    quote_verified: bool = False


@dataclass
class Judgment:
    paper_key: str
    judgments: list[CriterionJudgment]
    score: float = 0.0
    relevant: bool = False
    label: Literal["highly_relevant", "relevant", "partial", "not_relevant"] = "not_relevant"


# ---------------------------------------------------------------- metadata matching (venue / author requests)
def _words(s: str | None) -> str:
    import re
    return " " + re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()).strip() + " "


def is_preprint_venue(v: str | None) -> bool:
    w = _words(v)
    return any(x in w for x in (" arxiv ", " biorxiv ", " medrxiv ", " ssrn ", " preprint ", " research square "))


def venue_matches(venue: str | None, wanted: list[str]) -> bool:
    """True if the paper's venue is one of the requested venues. An acronym ("SIGIR") must occur as a word; a full
    name must be contained in the venue string (or the reverse). Preprint servers never match a requested venue."""
    import re as _re
    if not (venue or "").strip() or is_preprint_venue(venue):
        return False
    # drop a trailing "(SIGIR)" / year so that "... Information Retrieval (SIGIR)" ends with the full name
    v = _re.sub(r" (19|20)\d\d ", " ", _words(_re.sub(r"\s*\([^)]*\)\s*$", "", venue)))
    aliases = [_re.sub(r" (19|20)\d\d ", " ", _words(_re.sub(r"\s*\([^)]*\)\s*$", "", a or "")))
               for a in wanted]                                                  # "SIGIR 2024" -> "sigir"
    aliases = [a for a in aliases if a.strip()]
    if any(len(a.split()) > 1 for a in aliases):     # a full name is more precise than an acronym shared by
        aliases = [a for a in aliases if len(a.split()) > 1]     # sister venues (SIGIR Forum, ICTIR, ...)
    for w in aliases:
        if not w.strip():
            continue
        if len(w.split()) == 1:
            if w in v:
                return True
        # a full name must END the venue string: "Proceedings of the 47th <name>" matches, while a sister venue
        # that extends the name ("<name> in the Asia Pacific Region", i.e. SIGIR-AP) does not
        elif v.strip().endswith(w.strip()) or (len(v.strip()) >= 12 and w.strip().endswith(v.strip())):
            return True
    return False


def author_matches(authors: list[str], wanted: str) -> bool:
    """True if one of the paper's authors has the requested surname and the same first initial."""
    ws = _words(wanted).split()
    if not ws:
        return False
    last, first = ws[-1], ws[0][0]
    for a in authors:
        aw = _words(a).split()
        if aw and aw[-1] == last and (len(ws) == 1 or aw[0][0] == first):
            return True
    return False


def venue_acronym(name: str | None) -> str | None:
    """The acronym in a trailing parenthesis of a source name: "... Retrieval (SIGIR)" -> "sigir"."""
    import re as _re
    m = _re.search(r"\(([^()]*)\)\s*$", name or "")
    return m.group(1).strip().lower() if m else None
