"""Semantic Scholar Graph API (https://api.semanticscholar.org/graph/v1).

Endpoints used: /paper/search, /snippet/search, /paper/{id}/citations, /paper/{id}/references.
NOTE: response shapes below follow the public docs; /snippet/search could not be exercised
live during development (HTTP 429 without an API key) - parsing is defensive.
"""
from __future__ import annotations

from ..cache import Cache
from ..models import Paper, paper_key
from .http import JsonClient

FIELDS = "title,year,venue,abstract,authors,citationCount,externalIds,url"


def _to_paper(d: dict) -> Paper | None:
    if not d or not d.get("title"):
        return None
    ext = d.get("externalIds") or {}
    doi, arx = ext.get("DOI"), ext.get("ArXiv")
    return Paper(
        key=paper_key(doi, arx, d.get("title")),
        title=d["title"], year=d.get("year"), venue=d.get("venue") or None,
        abstract=d.get("abstract"), authors=[a.get("name", "") for a in d.get("authors") or []],
        citation_count=d.get("citationCount"), doi=doi, arxiv_id=arx,
        s2_id=d.get("paperId"), url=d.get("url"),
    )


class SemanticScholar:
    def __init__(self, cache: Cache, api_key: str | None = None, user_agent: str = "paperfinder"):
        headers = {"User-Agent": user_agent}
        if api_key:
            headers["x-api-key"] = api_key
        # Keyed accounts start at 1 request/second; unauthenticated traffic shares a pool.
        self.http = JsonClient("https://api.semanticscholar.org/graph/v1", cache,
                               min_interval_s=1.05 if api_key else 1.5, headers=headers,
                               max_retries=5 if api_key else 2)

    def search(self, query: str, limit: int = 50, year: str | None = None) -> list[Paper]:
        data = self.http.get("/paper/search", query=query, limit=min(limit, 100), fields=FIELDS, year=year) or {}
        return [p for p in (_to_paper(d) for d in (data.get("data") or [])) if p]

    def snippet_search(self, query: str, limit: int = 50, year: str | None = None) -> list[Paper]:
        data = self.http.get("/snippet/search", query=query, limit=min(limit, 1000), year=year) or {}
        out: dict[str, Paper] = {}
        for item in (data.get("data") or []):
            pinfo = item.get("paper") or {}
            text = (item.get("snippet") or {}).get("text")
            title = pinfo.get("title")
            if not title:
                continue
            ext = pinfo.get("externalIds") or {}
            p = Paper(key=paper_key(ext.get("DOI"), ext.get("ArXiv"), title), title=title,
                      s2_id=str(pinfo.get("corpusId") or "") or None,
                      authors=[a if isinstance(a, str) else a.get("name", "") for a in pinfo.get("authors") or []])
            if text:
                p.snippets.append(text)
            if p.key in out:
                out[p.key].merge(p)
            else:
                out[p.key] = p
        return list(out.values())

    def _edges(self, paper_id: str, kind: str, limit: int) -> list[Paper]:
        node = "citingPaper" if kind == "citations" else "citedPaper"
        fields = ",".join(f"{node}.{f}" for f in FIELDS.split(","))
        data = self.http.get(f"/paper/{paper_id}/{kind}", fields=fields, limit=min(limit, 1000)) or {}
        return [p for p in (_to_paper(e.get(node) or {}) for e in (data.get("data") or [])) if p]

    def citations(self, paper_id: str, limit: int = 60) -> list[Paper]:
        return self._edges(paper_id, "citations", limit)

    def references(self, paper_id: str, limit: int = 60) -> list[Paper]:
        return self._edges(paper_id, "references", limit)

    @staticmethod
    def id_for(p: Paper) -> str | None:
        if p.s2_id:
            return p.s2_id if not p.s2_id.isdigit() else f"CorpusId:{p.s2_id}"
        if p.doi:
            return f"DOI:{p.doi}"
        if p.arxiv_id:
            return f"ARXIV:{p.arxiv_id}"
        return None
