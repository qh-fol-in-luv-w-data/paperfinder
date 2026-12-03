"""Turn per-criterion verdicts into a paper-level label (the 'constraint checklist')."""
from __future__ import annotations

from .models import CriterionJudgment, Judgment, Paper, QueryPlan
from .verify import quote_in_text

_VAL = {"satisfied": 1.0, "undeterminable": 0.5, "violated": 0.0}


def aggregate(plan: QueryPlan, paper: Paper, cjs: list[CriterionJudgment]) -> Judgment:
    by_id = {c.criterion_id: c for c in cjs}
    text = paper.evidence_text()
    # Missing verdicts count as undeterminable; quotes are checked against the paper text.
    full: list[CriterionJudgment] = []
    for c in plan.criteria:
        cj = by_id.get(c.id) or CriterionJudgment(c.id, "undeterminable", "", "no verdict returned")
        cj.quote_verified = bool(cj.quote) and quote_in_text(cj.quote, text)
        # A "satisfied" verdict for a typed constraint must be backed by a real quote.
        if cj.verdict == "satisfied" and c.type != "topic" and not cj.quote_verified:
            cj.verdict, cj.reason = "undeterminable", (cj.reason + " [downgraded: quote not found in paper text]").strip()
        full.append(cj)

    crit = {c.id: c for c in plan.criteria}
    topic = [cj for cj in full if crit[cj.criterion_id].type == "topic"]
    other = [cj for cj in full if crit[cj.criterion_id].type != "topic"]
    if any(cj.verdict == "violated" for cj in topic):
        label = "not_relevant"
    elif any(cj.verdict != "satisfied" for cj in topic) or any(cj.verdict == "violated" for cj in other):
        label = "partial"
    elif any(cj.verdict == "undeterminable" for cj in other):
        label = "relevant"
    else:
        label = "highly_relevant"
    wsum = sum(c.weight for c in plan.criteria) or 1.0
    score = sum(crit[cj.criterion_id].weight * _VAL[cj.verdict] for cj in full) / wsum
    return Judgment(paper.key, full, score=round(score, 4), relevant=label in ("highly_relevant", "relevant"), label=label)
