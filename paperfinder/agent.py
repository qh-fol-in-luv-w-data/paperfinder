"""The paper-finder agent: a semi-rigid, logged pipeline (design informed by Part 1).

Modes (parity with Ai2 Asta Find Papers, see research/part1/asta_modes.md):
  standard  one fast pass like Asta "fast": search channels (original + rewrites) -> rerank -> judge <= 75.
  deep      multi-round like Asta "diligent", but automatic: round 1 adds the llm_suggest channel
            (LLM-proposed titles, each verified to exist); rounds 2+ add citation expansion and LLM
            query expansion; stops when nothing new is found, new relevant papers dry up, or max_rounds.
Both modes: adaptive retry (like Asta Deep's worker) - if round 1 finds fewer than K relevant papers,
retrieval is broadened (topic-only queries, looser rewrites, llm_suggest) and the change is logged.
intent == "specific": known-item path (title match + llm_suggest), 1-5 results.

Part 3 feature - "Has anyone done X?": every search ends with an existence verdict. "exists" needs a short-listed
paper that a second, sceptical LLM check accepts with a verbatim quote (checked against the paper text). Before answering "not found", the agent
follows the citations of the closest (partially matching) papers; a "not found" answer reports the miss rate
measured on validation queries with known answers (or says it is not calibrated) instead of a probability
derived from an independence assumption between channels, which Part 3's evaluation showed to be wrong.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Callable

from .brain import Brain, make_brain
from .cache import Cache
from .completeness import Calibration, all_estimates, saturation_stop, scorecap_stop
from .config import Settings
from .judging import aggregate
from .llm import LLMConfigError, LLMFatal
from .models import Criterion, Judgment, Paper, QueryPlan, author_matches, norm_title, venue_acronym, venue_matches
from .offline import OfflineBrain
from .verify import quote_in_text

log = logging.getLogger(__name__)
CHANNELS = ["openalex", "openalex_meta", "arxiv", "dense", "citation", "llm_suggest"]
# openalex_meta = OpenAlex restricted to the requested venues / authors (only for such requests)
SEARCH_CHANNELS = ["openalex", "openalex_meta", "arxiv"]
RRF_K = 60
TITLE_MATCH = 0.9      # minimum title similarity for an LLM-suggested title to count as verified


def title_similarity(a: str, b: str) -> float:
    """Word-level similarity of normalized titles. 1.0 = same title (also modulo spacing/hyphens);
    tolerant of a subtitle; a differing negation word ("not", "no", "without") means a different paper."""
    from difflib import SequenceMatcher
    na, nb = norm_title(a), norm_title(b)
    if not na or not nb:
        return 0.0
    if na == nb or na.replace(" ", "") == nb.replace(" ", ""):
        return 1.0
    short, long_ = sorted((na, nb), key=len)
    if len(short) >= 25 and long_.startswith(short + " "):     # "Title" vs "Title: subtitle"
        return 0.95
    ta, tb = na.split(), nb.split()
    if (set(ta) ^ set(tb)) & {"not", "no", "without", "non"}:
        return 0.0
    return SequenceMatcher(None, ta, tb).ratio()


class Sources:
    """Bundle of retrieval backends; each method returns list[Paper] and may raise."""

    def __init__(self, settings: Settings, cache: Cache):
        from .sources.arxiv import Arxiv
        from .sources.openalex import OpenAlex
        self.oa = OpenAlex(cache, settings.openalex_api_key, settings.user_agent)
        self.ax = Arxiv(cache, settings.user_agent)

    def channel_search(self, channel: str, query: str, limit: int, plan: QueryPlan) -> list[Paper]:
        if channel == "openalex":
            return self.oa.search(query, limit, plan.year_min, plan.year_max)
        if channel == "openalex_meta":
            if not (plan.venue_ids or plan.author_ids):
                return []
            return self.oa.search(query, limit, plan.year_min, plan.year_max,
                                  source_ids=plan.venue_ids, author_ids=plan.author_ids)
        if channel == "arxiv":
            return self.ax.search(query, limit, plan.year_min, plan.year_max)
        raise ValueError(channel)

    def expand(self, paper: Paper, limit: int) -> list[Paper]:
        """Citation channel: citing + cited works via OpenAlex."""
        wid = self.oa.work_id_for(paper)
        if not wid:
            return []
        return self.oa.citing(wid, limit) + self.oa.references(wid, limit)

    def verify_title(self, title: str, year: int | None = None) -> Paper | None:
        """Look a title up in OpenAlex; return the matching record or None."""
        try:
            hits = self.oa.search(title, 5)
        except Exception as e:
            log.info("title verification failed: %s", e)
            return None
        best, best_sim = None, 0.0
        for h in hits:
            sim = title_similarity(title, h.title)
            if sim > best_sim:
                best, best_sim = h, sim
        return best if best_sim >= TITLE_MATCH else None

    def calls(self) -> dict:
        return {"openalex": self.oa.http.calls, "arxiv": self.ax.calls,
                "cache_hits": self.oa.http.cache_hits + self.ax.cache_hits}


class PaperFinder:
    def __init__(self, settings: Settings | None = None, brain: Brain | None = None, sources: Sources | None = None,
                 reranker=None):
        self.s = settings or Settings()
        self.cache = Cache(self.s.cache_path)
        backend = self.s.resolved_llm_backend()
        if backend == "openai" and brain is None:
            self.s = dataclasses.replace(self.s, judge_batch_size=self.s.openai_judge_batch,
                                         judge_effort=self.s.openai_judge_effort)
        self.config_error: str | None = None      # LLM not usable: the service still starts, every search says why
        try:
            self.brain: Brain = brain or make_brain(self.s, backend)
        except LLMConfigError as e:
            self.brain, self.config_error = None, str(e)
        self.backend = "custom" if brain else backend
        self.sources = sources or Sources(self.s, self.cache)
        self.cal = Calibration.load(self.s.calibration_path)
        ec = self.s.existence_calibration_path
        if ec and ec.exists():          # measured miss rate of the existence check, kept apart from estimator calibration
            d = json.loads(ec.read_text())
            self.cal.existence_miss_rate = d.get("existence_miss_rate")
            self.cal.existence_miss_ci = d.get("existence_miss_ci")
            self.cal.existence_n = d.get("existence_n", 0)
        self.workers = {"agy": max(1, self.s.agy_workers), "openai": max(1, self.s.openai_workers)}.get(self.backend, 1)
        if reranker is None and sources is None:      # real retrieval: rerank semantically when the model is present
            from .rerank import make_reranker
            try:
                reranker = make_reranker(self.s)
            except Exception as e:
                log.warning("semantic reranker disabled: %s", e)
        self.reranker = reranker
        self.dense = None
        if sources is None and reranker is not None and self.s.dense != "0":
            from .dense import DenseIndex
            try:
                self.dense = DenseIndex.get(self.s.dense_index)
            except Exception as e:
                log.warning("dense index disabled: %s", e)
            if self.dense is None and self.s.dense == "1":
                raise RuntimeError(f"PF_DENSE=1 but no packed index in {self.s.dense_index}")

    # ------------------------------------------------------------------ helpers
    def _meets_metadata(self, p: Paper, plan: QueryPlan) -> bool:
        """Requested venues and authors are hard filters, checked on the record's metadata (a preprint record never
        matches a venue; its published version, found under the same title, does)."""
        if plan.venues and not venue_matches(p.venue, plan.venues + plan.venue_names):
            return False
        return all(author_matches(p.authors, a) for a in plan.authors)

    def _resolve_metadata(self, plan: QueryPlan, st: dict, say) -> None:
        """Look up OpenAlex ids for requested venues / authors, used by the openalex_meta channel."""
        oa = getattr(self.sources, "oa", None)
        if oa is None or not (plan.venues or plan.authors):
            return
        try:
            for v in plan.venues:
                found = [(sid, name) for sid, name in oa.source_ids(v) if venue_matches(name, plan.venues)]
                # an acronym on its own ("SIGIR") also names sister venues (SIGIR Forum, SIGIR-AP, ICTIR):
                # keep the source that carries exactly this acronym, if there is one
                if len(v.split()) == 1:
                    exact = [(sid, name) for sid, name in found if venue_acronym(name) == v.strip().lower()]
                    found = exact or found
                for sid, name in found:
                    if sid not in plan.venue_ids:
                        plan.venue_ids.append(sid); plan.venue_names.append(name)
            for au in plan.authors:
                plan.author_ids += [aid for aid, _ in oa.author_ids(au)[:1]]
        except Exception as e:                      # string matching on the venue / author names still applies
            st["errors"].append(f"metadata lookup: {str(e)[:160]}")
        say("metadata", {"venues": plan.venues, "venue_sources": plan.venue_names, "authors": plan.authors,
                         "author_ids": plan.author_ids})

    def _in_years(self, p: Paper, plan: QueryPlan) -> bool:
        if p.year is None:
            return True
        return (plan.year_min is None or p.year >= plan.year_min) and (plan.year_max is None or p.year <= plan.year_max)

    def _add(self, st: dict, channel: str, results: list[Paper], plan: QueryPlan) -> int:
        new = 0
        titles = st.setdefault("title_index", {})
        for rank, p in enumerate(results):
            if not self._in_years(p, plan) or not self._meets_metadata(p, plan):
                continue
            nt = norm_title(p.title)
            if p.key not in st["papers"] and nt and titles.get(nt) in st["papers"]:
                p.key = titles[nt]            # same work under another id (e.g. arXiv preprint vs. published DOI)
            elif nt:
                titles.setdefault(nt, p.key)
            if p.key in st["papers"]:
                st["papers"][p.key].merge(p)
            else:
                st["papers"][p.key] = p
                new += 1
            st["captures"][p.key].add(channel)
            st["rrf"][p.key] += 1.0 / (RRF_K + rank + 1)
        return new

    def _search_channels(self, st: dict, plan: QueryPlan, queries: list[str], channels: list[str], rlog: dict,
                         limit: int | None = None) -> None:
        for q in queries:
            for ch in channels:
                if ch in st["dead_channels"]:
                    continue
                try:
                    res = self.sources.channel_search(ch, q, limit or self.s.per_channel_limit, plan)
                    rlog["retrieved"][ch] = rlog["retrieved"].get(ch, 0) + len(res)
                    self._add(st, ch, res, plan)
                except Exception as e:     # one source failing must not kill the search
                    log.warning("channel %s failed for %r: %s", ch, q, e)
                    st["errors"].append(f"{ch}: {e}")
                    st["dead_channels"].add(ch)

    def _dense_channel(self, st: dict, plan: QueryPlan, rlog: dict, say) -> None:
        """Vector search over arXiv CS, only when the keyword candidates show a computer-science request."""
        if self.dense is None or "dense" in st["dead_channels"]:
            return
        # Gate on the OpenAlex candidates only: OpenAlex covers every field, while the arXiv keyword channel returns
        # some arXiv CS papers for almost any request.
        oa = {"openalex", "openalex_meta"}
        top = [k for k, _ in sorted(st["rrf"].items(), key=lambda kv: -kv[1]) if st["captures"][k] & oa]
        share = self.dense.cs_share([st["papers"][k].title for k in top[: self.s.dense_gate_top]])
        info = {"cs_share": round(share, 2), "threshold": self.s.dense_gate, "used": share >= self.s.dense_gate}
        rlog["dense"] = info
        if not info["used"]:
            say("dense", info)
            return
        t0 = time.time()
        try:
            qv = self.reranker.embed_query(plan.original)
            hits = self.dense.search(qv, self.s.dense_k, plan.year_min, plan.year_max, self.s.dense_max_date)
            papers = self.dense.papers([i for i, _ in hits], getattr(self.sources, "ax", None))
            info["added"] = self._add(st, "dense", papers, plan)
            rlog["retrieved"]["dense"] = len(papers)
        except Exception as e:
            log.warning("dense channel failed: %s", e)
            st["errors"].append(f"dense: {str(e)[:160]}"); st["dead_channels"].add("dense")
        info["seconds"] = round(time.time() - t0, 1)
        say("dense", info)

    def _judge_batch(self, st: dict, plan: QueryPlan, rlog: dict, budget: int) -> int:
        """Judge up to `budget` unjudged candidates in RRF order; returns the number of new relevant papers."""
        todo = [k for k, _ in sorted(st["rrf"].items(), key=lambda kv: -kv[1]) if k not in st["judged"]]
        if self.reranker is not None and todo:
            # Semantic rerank (Asta uses Cohere here): the judge budget goes to the closest candidates.
            pool, t0 = todo[: self.s.rerank_pool], time.time()
            try:
                sc = self.reranker.scores(plan.original, [st["papers"][k] for k in pool])
                st.setdefault("sem", {}).update(zip(pool, sc))
                # Fuse retrieval rank and semantic rank (RRF). Offline ablation on RealScholarQuery (2026-11-30):
                # gold papers inside the 75-paper judge budget: retrieval only 199, semantic only 192, fused 219.
                by_sem = {k: n for n, k in enumerate(sorted(pool, key=lambda k: -st["sem"][k]))}
                pool = sorted(pool, key=lambda k: -(1 / (RRF_K + pool.index(k)) + 1 / (RRF_K + by_sem[k])))
                todo = pool + todo[len(pool):]
                rlog.setdefault("rerank", []).append({"pool": len(pool), "seconds": round(time.time() - t0, 1)})
            except Exception as e:
                log.warning("rerank failed, using retrieval order: %s", e)
                st["errors"].append(f"rerank: {str(e)[:160]}")
        todo = todo[:max(0, budget)]

        bs = max(1, self.s.judge_batch_size)
        chunks = [todo[i:i + bs] for i in range(0, len(todo), bs)]

        def run(keys: list[str]) -> list[tuple[str, Judgment | None]]:
            papers = [st["papers"][k] for k in keys]
            try:
                outs = self.brain.judge_many(plan, papers)
            except LLMFatal:
                raise                     # no quota / bad key / unknown model: never a silent gap
            except Exception as e:
                log.warning("judge batch failed (%d papers): %s", len(keys), e)
                st["errors"].append(f"judge: {str(e)[:160]}")
                return [(k, None) for k in keys]
            # A paper the model skipped in a batch gets no judgment (not a silent 'not relevant').
            return [(k, aggregate(plan, p, cjs) if cjs else None) for k, p, cjs in zip(keys, papers, outs)]
        with ThreadPoolExecutor(self.workers) as ex:
            results = [kv for chunk in ex.map(run, chunks) for kv in chunk]
        new_rel = 0
        for k, j in results:          # keep judging order = RRF order (deterministic)
            if j is None:
                continue
            st["judged"][k] = j
            st["judge_sequence"].append(1 if j.relevant else 0)
            new_rel += int(j.relevant)
        rlog["judged"] = rlog.get("judged", 0) + len([1 for _, j in results if j])
        rlog["new_relevant"] = rlog.get("new_relevant", 0) + new_rel
        return new_rel

    def _n_relevant(self, st: dict) -> int:
        return sum(j.relevant for j in st["judged"].values())

    def _llm_suggest(self, st: dict, plan: QueryPlan, rlog: dict, n: int, say) -> None:
        """llm_suggest channel: LLM-proposed titles; only those found in OpenAlex enter the pool."""
        if n <= 0 or "llm_suggest" in st["dead_channels"] or not hasattr(self.brain, "suggest_papers") \
                or not hasattr(self.sources, "verify_title"):
            return
        say("suggesting", {"round": rlog["round"], "n": n})
        try:
            sugg = self.brain.suggest_papers(plan, n)
        except Exception as e:
            st["errors"].append(f"llm_suggest: {str(e)[:160]}")
            return
        verified, dropped = [], []
        for x in sugg:
            try:
                p = self.sources.verify_title(x["title"], x.get("year"))
            except Exception as e:
                st["errors"].append(f"llm_suggest verify: {str(e)[:120]}"); p = None
            (verified.append(p) if p else dropped.append(x["title"]))
        added = self._add(st, "llm_suggest", verified, plan)
        stats = {"proposed": len(sugg), "verified": len(verified), "dropped_unverifiable": len(dropped),
                 "new": added, "dropped_titles": dropped[:10]}
        rlog["llm_suggest"] = stats
        rlog["retrieved"]["llm_suggest"] = rlog["retrieved"].get("llm_suggest", 0) + len(verified)
        for k in ("proposed", "verified", "dropped_unverifiable"):
            st["suggest_stats"][k] += stats[k]
        say("suggested", {"round": rlog["round"], **{k: stats[k] for k in ("proposed", "verified", "dropped_unverifiable")}})

    def _broaden(self, st: dict, plan: QueryPlan, rlog: dict, budget: int, mode: str, say) -> None:
        """Adaptive retry: round 1 found < K relevant papers -> switch to a broader retrieval strategy.
        Only retrieval is loosened; every criterion (incl. non-topic ones) is still enforced when judging."""
        n_rel, k = self._n_relevant(st), self.s.retry_min_relevant
        try:
            loose = self.brain.broaden_queries(plan, self.s.n_broaden)
        except Exception as e:
            loose = []; st["errors"].append(f"broaden_queries: {str(e)[:160]}")
        topic_only = [c.description for c in plan.criteria if c.type == "topic"]
        seen = {q.lower() for q in rlog["queries"]}
        queries = [q for q in dict.fromkeys(topic_only + loose) if q.strip() and q.lower() not in seen]
        use_suggest = "llm_suggest" not in rlog
        reason = (f"only {n_rel} relevant paper(s) after the first pass (threshold {k}); broadening retrieval: "
                  f"{len(queries)} topic-only/looser queries" + (" + LLM-suggested titles" if use_suggest else "") +
                  " - non-topic criteria are still enforced when judging")
        rlog["strategy_change"] = {"reason": reason, "queries": queries, "relevant_before": n_rel}
        say("strategy_change", {"round": rlog["round"], "reason": reason, "queries": queries})
        rlog["queries"] = rlog["queries"] + queries
        self._search_channels(st, plan, queries, SEARCH_CHANNELS, rlog)
        if use_suggest:
            self._llm_suggest(st, plan, rlog, self.s.llm_suggest_n, say)
        say("judging", {"round": rlog["round"], "candidates": len(st["papers"]), "retry": True})
        extra = budget if mode == "deep" else max(25, budget // 2)
        self._judge_batch(st, plan, rlog, extra)
        rlog["strategy_change"]["relevant_after"] = self._n_relevant(st)

    def _escalate_existence(self, st: dict, plan: QueryPlan, rlog: dict, say) -> None:
        """No paper meets every criterion yet. Before answering "not found", follow the citations (both directions)
        of the closest partially matching papers: an existing paper is usually cited by, or cites, its neighbours."""
        near = sorted((k for k, j in st["judged"].items() if j.label == "partial"), key=lambda k: -st["judged"][k].score)
        seeds = [k for k in near if k not in st["expanded"]][: self.s.existence_seeds]
        if not seeds or "citation" in st["dead_channels"] or not hasattr(self.sources, "expand"):
            return
        reason = (f"no paper meets every criterion yet; following the citations of the {len(seeds)} closest papers "
                  "before answering 'not found'")
        say("strategy_change", {"round": rlog["round"], "reason": reason, "queries": []})
        rlog["existence_escalation"] = {"seeds": len(seeds), "reason": reason}
        for k in seeds:
            st["expanded"].add(k)
            try:
                res = self.sources.expand(st["papers"][k], self.s.citation_limit)
                rlog["retrieved"]["citation"] = rlog["retrieved"].get("citation", 0) + len(res)
                self._add(st, "citation", res, plan)
            except Exception as e:
                st["errors"].append(f"citation: {str(e)[:120]}"); st["dead_channels"].add("citation"); break
        say("judging", {"round": rlog["round"], "candidates": len(st["papers"]), "retry": True})
        self._judge_batch(st, plan, rlog, self.s.existence_budget)
        rlog["existence_escalation"]["relevant_after"] = self._n_relevant(st)

    def _estimates(self, st: dict) -> dict:
        judged = st["judged"]
        hist = {k: st["captures"][k] for k in judged}
        rel = {k: j.relevant for k, j in judged.items()}
        active = [c for c in CHANNELS if any(c in h for h in st["captures"].values())]
        est = all_estimates(hist, rel, active, st["judge_sequence"], self.cal, n_boot=150) if active else {}
        est["_channels"] = active
        est["saturation_stop"] = saturation_stop(st["new_rel_per_round"])
        est["scorecap_stop"] = scorecap_stop([j.label for j in judged.values()])
        return est

    # ------------------------------------------------------------------ main entry
    def run(self, query: str, max_rounds: int | None = None, progress: Callable[[str, dict], None] | None = None,
            mode: str = "standard") -> dict:
        """mode: "standard" (one fast pass, like Asta "fast") or "deep" (multi-round; stops when nothing new is found,
        when new relevant papers dry up for two rounds, or at max_rounds)."""
        if self.config_error:
            raise LLMConfigError(self.config_error)
        t0 = time.time()
        say = progress or (lambda msg, data=None: None)
        if mode not in ("standard", "deep"):
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "standard":
            max_rounds, budget = 1, self.s.standard_judge_budget
        else:
            max_rounds, budget = max_rounds or self.s.max_rounds, self.s.judge_budget_per_round
        st = {"papers": {}, "captures": defaultdict(set), "rrf": defaultdict(float), "judged": {},
              "judge_sequence": [], "new_rel_per_round": [], "expanded": set(), "errors": [],
              "dead_channels": set(self.s.channels_off), "suggest_stats": defaultdict(int)}
        say("analyzing", {"mode": mode})
        try:
            plan = self.brain.analyze(query, self.s.today)
        except LLMFatal:
            raise
        except Exception as e:          # degrade instead of failing the whole search
            log.warning("analyze failed, using a minimal plan: %s", e)
            st["errors"].append(f"analyze: {str(e)[:160]} -> minimal plan (query as single topic criterion)")
            plan = QueryPlan(original=query, criteria=[Criterion("c1", query, "topic", 1.0)],
                             notes="fallback plan: query analysis failed")
        say("plan", {"intent": plan.intent, "criteria": [asdict(c) for c in plan.criteria],
                     "reformulations": plan.reformulations, "year_min": plan.year_min,
                     "year_max": plan.year_max, "venues": plan.venues, "authors": plan.authors, "notes": plan.notes})
        self._resolve_metadata(plan, st, say)
        if plan.intent == "specific":
            return self._run_specific(query, plan, st, say, t0)
        queries = [query] + [q for q in plan.reformulations if q.lower() != query.lower()]
        rounds, stop_reason = [], "max_rounds"
        for r in range(1, max_rounds + 1):
            rlog = {"round": r, "queries": [], "retrieved": {}, "judged": 0, "new_relevant": 0}
            if r == 1:
                rlog["queries"] = queries
                say("searching", {"round": r, "queries": queries})
                self._search_channels(st, plan, queries, SEARCH_CHANNELS, rlog)
                self._dense_channel(st, plan, rlog, say)
                if mode == "deep":
                    self._llm_suggest(st, plan, rlog, self.s.llm_suggest_n, say)
            else:
                rel = sorted((k for k, j in st["judged"].items() if j.relevant), key=lambda k: -st["judged"][k].score)
                seeds = [k for k in rel if k not in st["expanded"]][: self.s.citation_seeds]
                say("expanding", {"round": r, "seeds": len(seeds)})
                if "citation" not in st["dead_channels"]:
                    for k in seeds:
                        st["expanded"].add(k)
                        try:
                            res = self.sources.expand(st["papers"][k], self.s.citation_limit)
                            rlog["retrieved"]["citation"] = rlog["retrieved"].get("citation", 0) + len(res)
                            self._add(st, "citation", res, plan)
                        except Exception as e:
                            st["errors"].append(f"citation: {e}"); st["dead_channels"].add("citation"); break
                try:
                    newq = self.brain.expand_queries(plan, [st["papers"][k].title for k in rel], 3)
                except Exception as e:
                    newq = []; st["errors"].append(f"expand_queries: {e}")
                rlog["queries"] = newq
                if newq:
                    say("searching", {"round": r, "queries": newq})
                self._search_channels(st, plan, newq, SEARCH_CHANNELS, rlog)
            say("judging", {"round": r, "candidates": len(st["papers"])})
            before = len(st["judged"])
            self._judge_batch(st, plan, rlog, budget)
            if r == 1 and self.s.adaptive_retry and self._n_relevant(st) < self.s.retry_min_relevant:
                self._broaden(st, plan, rlog, budget, mode, say)
            if r == 1 and self.s.existence_escalation and self._n_relevant(st) == 0:
                self._escalate_existence(st, plan, rlog, say)
            st["new_rel_per_round"].append(rlog["new_relevant"])
            est = self._estimates(st)
            rlog["estimates"] = est
            rounds.append(rlog)
            say("round_done", {"round": r, "judged": len(st["judged"]), "relevant": self._n_relevant(st)})
            if mode == "standard":
                stop_reason = "standard_mode"; break
            if len(st["judged"]) == before:
                stop_reason = "no_new_candidates"; break
            if est.get("saturation_stop"):
                stop_reason = "saturated"; break

        result = self._finalize(query, plan, st, rounds, stop_reason, say, mode)
        result["elapsed_s"] = round(time.time() - t0, 1)
        self._save(result)
        return result

    def _run_specific(self, query: str, plan: QueryPlan, st: dict, say, t0: float) -> dict:
        """Known-item request: title match via OpenAlex/arXiv plus LLM-suggested titles; return 1-5 papers."""
        queries = [query] + [q for q in plan.reformulations if q.lower() != query.lower()][:2]
        rlog = {"round": 1, "queries": queries, "retrieved": {}, "judged": 0, "new_relevant": 0,
                "strategy": "specific_paper"}
        say("searching", {"round": 1, "queries": queries, "strategy": "specific_paper"})
        self._search_channels(st, plan, queries, ["openalex", "arxiv"], rlog, limit=10)
        self._llm_suggest(st, plan, rlog, self.s.specific_suggest_n, say)
        say("judging", {"round": 1, "candidates": len(st["papers"])})
        self._judge_batch(st, plan, rlog, 30)
        st["new_rel_per_round"].append(rlog["new_relevant"])
        active = [c for c in CHANNELS if any(c in h for h in st["captures"].values())]
        rlog["estimates"] = {"_channels": active}     # completeness is not meaningful for one known paper
        say("round_done", {"round": 1, "judged": len(st["judged"]), "relevant": self._n_relevant(st)})
        if self.s.existence_escalation and self._n_relevant(st) == 0:
            self._escalate_existence(st, plan, rlog, say)
        result = self._finalize(query, plan, st, [rlog], "specific_paper", say, "specific", max_results=5)
        result["elapsed_s"] = round(time.time() - t0, 1)
        self._save(result)
        return result

    # ------------------------------------------------------------------ output
    def _finalize(self, query, plan, st, rounds, stop_reason, say, mode="standard", max_results: int | None = None) -> dict:
        judged = st["judged"]
        order = {"highly_relevant": 3, "relevant": 2, "partial": 1, "not_relevant": 0}
        sem = st.get("sem", {})
        ranked = sorted(judged.values(), key=lambda j: (-order[j.label], -j.score, -sem.get(j.paper_key, 0.0),
                                                        -st["rrf"][j.paper_key]))
        shown = [j for j in ranked if j.label != "not_relevant"][:max_results]
        est = rounds[-1]["estimates"] if rounds else {}
        active = est.get("_channels", [])
        n_rel = sum(j.relevant for j in judged.values())
        results = []
        for j in shown:
            p = st["papers"][j.paper_key]
            results.append({
                "key": p.key, "title": p.title, "year": p.year, "venue": p.venue, "authors": p.authors[:6],
                "n_authors": len(p.authors), "abstract": p.abstract, "doi": p.doi, "arxiv_id": p.arxiv_id,
                "openalex_id": p.openalex_id,
                "url": p.url or (f"https://doi.org/{p.doi}" if p.doi else None), "citation_count": p.citation_count,
                "label": j.label, "score": j.score,
                "checklist": [asdict(c) for c in j.judgments],
                "found_by": sorted(st["captures"][p.key]),
                "explanation": _judge_explanation(j, plan),
            })
        verification = None
        if n_rel > 0 and self.s.existence_verify and hasattr(self.brain, "verify_existence"):
            cands = [r for r in results if r["label"] in ("highly_relevant", "relevant")][: self.s.existence_verify_max]
            say("verify", {"message": f"Checking the {len(cands)} best matches against the exact request before "
                                      "answering 'has this been done?'"})
            try:
                verification = verify_candidates(self.brain, plan, [st["papers"][r["key"]] for r in cands])
            except LLMFatal:
                raise
            except Exception as e:                         # fall back to the judge's labels, and say so
                st["errors"].append(f"verify: {str(e)[:200]}")
        existence = existence_verdict(n_rel, results, self.cal, verification)
        answer = answer_summary(mode, results, n_rel, len(judged), len(st["papers"]), active, existence)
        return {
            "id": uuid.uuid4().hex[:12], "query": query, "today": self.s.today.isoformat(),
            "backend": self.backend, "mode": mode, "plan": asdict(plan),
            "stop_reason": stop_reason, "rounds": rounds, "answer": answer, "existence": existence,
            "llm_suggest": dict(st["suggest_stats"]),
            # completeness estimates are kept for analysis (eval/), not shown in the UI
            "completeness": {k: v for k, v in est.items() if not k.startswith("_")},
            "active_channels": active,
            "n_candidates": len(st["papers"]), "n_judged": len(judged), "n_relevant": n_rel,
            "results": results, "errors": st["errors"][:20],
            # Raw capture data, needed to evaluate estimators offline against gold sets.
            "capture_log": {k: {"channels": sorted(st["captures"][k]), "relevant": judged[k].relevant,
                                "label": judged[k].label, "title": st["papers"][k].title}
                            for k in judged},
            "judge_sequence": st["judge_sequence"],
            "cost": {"api_calls": self.sources.calls(),
                     "llm": getattr(getattr(self.brain, "llm", None), "usage", None).as_dict()
                     if getattr(self.brain, "llm", None) else None,
                     "llm_served_by": dict(getattr(getattr(self.brain, "llm", None), "served_by", {}) or {}),
                     # per-call timing (agy backend): wall seconds, agy-reported duration, agent turns
                     "llm_calls": list(getattr(getattr(self.brain, "llm", None), "call_log", []) or []),
                     # USD, OpenAI backend only (agy is a subscription: no per-call price)
                     "llm_cost_usd": round(getattr(getattr(self.brain, "llm", None), "cost_usd", 0.0) or 0.0, 6)
                     if hasattr(getattr(self.brain, "llm", None), "cost_usd") else None},
        }

    def _save(self, result: dict) -> None:
        self.s.runs_dir.mkdir(parents=True, exist_ok=True)
        (self.s.runs_dir / f"{result['id']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))


# ---------------------------------------------------------------------- answer text (no free-form claims)
def _judge_explanation(j: Judgment, plan: QueryPlan) -> dict | None:
    """One-line explanation: the judge's verbatim quote for the heaviest satisfied criterion (checked to exist in the
    paper text)."""
    crit = {c.id: c for c in plan.criteria}
    ok = [c for c in j.judgments if c.verdict == "satisfied" and c.quote and c.quote_verified]
    if not ok:
        return None
    best = max(ok, key=lambda c: crit[c.criterion_id].weight if c.criterion_id in crit else 0)
    return {"text": crit[best.criterion_id].description if best.criterion_id in crit else best.reason,
            "quote": best.quote, "kind": "judge_quote"}


def _short(title: str, n: int = 90) -> str:
    return title if len(title) <= n else title[: n - 1].rstrip() + "…"


def verify_candidates(brain, plan: QueryPlan, papers: list[Paper]) -> dict:
    """Second, sceptical check of the short-listed papers (Part 3). A paper is accepted only if the verifier says
    "yes" AND its quote is found (near-)verbatim in the paper text, so an invented quote cannot produce "exists"."""
    out = brain.verify_existence(plan, papers)
    checked = []
    for p, v in zip(papers, out["papers"]):
        text = "\n".join(x for x in [p.title, p.abstract or "", *p.snippets] if x)
        qv = bool(v.get("quote")) and quote_in_text(v["quote"], text)
        checked.append({"key": p.key, "title": p.title, "year": p.year, "verdict": v.get("verdict", "no"),
                        "quote": v.get("quote") or None, "quote_verified": qv, "reason": v.get("reason", ""),
                        "accepted": v.get("verdict") == "yes" and qv})
    return {"core_requirement": out.get("core_requirement", ""), "checked": checked}


def existence_verdict(n_rel: int, results: list[dict], cal: Calibration, verification: dict | None = None) -> dict:
    """Part 3: answer "Has anyone done X?". With the second check (default), 'exists' needs a short-listed paper that
    the verifier accepts with a verified quote; without it (verifier off or failed), any judged relevant paper.
    Otherwise 'not_found' with the closest papers and the miss rate measured on validation queries (if calibrated)."""
    def ev(r: dict) -> dict:
        return {"key": r["key"], "title": r["title"], "year": r["year"], "label": r["label"],
                "quote": (r.get("explanation") or {}).get("quote")}
    if verification is not None:
        ok = [c for c in verification["checked"] if c["accepted"]]
        if ok:
            label = {r["key"]: r["label"] for r in results}
            return {"verdict": "exists", "n_found": len(ok), "verified": True,
                    "core_requirement": verification["core_requirement"],
                    "evidence": [{"key": c["key"], "title": c["title"], "year": c["year"], "label": label.get(c["key"]),
                                  "quote": c["quote"]} for c in ok[:3]]}
        n_rel = 0                                      # every short-listed paper failed the second check
    else:
        rel = [r for r in results if r["label"] in ("highly_relevant", "relevant")]
        if n_rel > 0:
            return {"verdict": "exists", "n_found": n_rel, "verified": False, "evidence": [ev(r) for r in rel[:3]]}
    out = {"verdict": "not_found", "closest": [ev(r) for r in results[:3]],
           "calibrated": cal.existence_miss_rate is not None}
    if verification is not None:
        out.update(core_requirement=verification["core_requirement"], n_rejected=len(verification["checked"]))
    if cal.existence_miss_rate is not None:
        out.update(miss_rate=cal.existence_miss_rate, miss_rate_ci=cal.existence_miss_ci, n_validation=cal.existence_n)
    return out


def answer_summary(mode: str, results: list[dict], n_rel: int, n_judged: int, n_cand: int,
                   channels: list[str], existence: dict) -> dict:
    """Answer paragraph assembled by code from agent counts, judged titles and the existence verdict.
    No free-form generated claims enter this text."""
    sents: list[dict] = []
    chan = ", ".join(channels) if channels else "no channel"
    rel = [r for r in results if r["label"] in ("highly_relevant", "relevant")]
    if mode == "specific":
        if rel:
            r = rel[0]
            yr = f" ({r['year']})" if r.get("year") else ""
            sents.append({"kind": "count", "text": f"Best match for this specific-paper request: “{_short(r['title'])}”{yr}; "
                          f"{len(results)} candidate(s) shown, judged from {n_cand} retrieved via {chan}.", "source": r["key"]})
    else:
        hi = sum(r["label"] == "highly_relevant" for r in results)
        sents.append({"kind": "count", "text": f"{n_rel} of {n_judged} judged candidates ({n_cand} retrieved via {chan}) "
                      f"satisfy every criterion; {hi} are highly relevant.", "source": None})
        if rel:
            tops = "; ".join(f"“{_short(r['title'], 80)}” ({r['year'] or 'n.d.'})" for r in rel[:3])
            sents.append({"kind": "titles", "text": f"Top matches: {tops}.", "source": None, "keys": [r["key"] for r in rel[:3]]})
    if existence["verdict"] == "not_found":
        txt = f"No paper satisfying every criterion was found among {n_judged} judged candidates."
        if existence.get("calibrated"):
            lo, hi_ = existence.get("miss_rate_ci") or (None, None)
            rng = f" (95% CI {lo:.0%}–{hi_:.0%})" if lo is not None else ""
            txt += (f" In validation, when such a paper existed, this check still missed it in "
                    f"{existence['miss_rate']:.0%} of cases{rng}, n={existence.get('n_validation')}.")
        else:
            txt += " How often this check misses an existing paper has not been measured yet (not calibrated)."
        sents.append({"kind": "existence", "text": txt, "source": None})
    return {"text": " ".join(s["text"] for s in sents), "sentences": sents,
            "policy": "built only from agent counts, judged titles and the existence verdict"}
