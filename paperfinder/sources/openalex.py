"""OpenAlex works search (https://api.openalex.org). Works without a key on a small
shared daily budget; set OPENALEX_API_KEY for a personal budget."""
from __future__ import annotations

from ..cache import Cache
from ..models import Paper, author_matches, norm_title, paper_key, venue_matches
from .http import JsonClient

SELECT = "id,doi,title,publication_year,cited_by_count,abstract_inverted_index,authorships,primary_location,ids"


def _abstract(inv: dict | None) -> str | None:
    if not inv:
        return None
    pos: list[tuple[int, str]] = [(i, w) for w, idxs in inv.items() for i in idxs]
    return " ".join(w for _, w in sorted(pos)) or None


def _to_paper(d: dict) -> Paper | None:
    title = d.get("title")
    if not title:
        return None
    doi = (d.get("doi") or "").replace("https://doi.org/", "") or None
    loc = d.get("primary_location") or {}
    venue = ((loc.get("source") or {}) or {}).get("display_name")
    return Paper(
        key=paper_key(doi, None, title), title=title, year=d.get("publication_year"), venue=venue,
        abstract=_abstract(d.get("abstract_inverted_index")),
        authors=[(a.get("author") or {}).get("display_name", "") for a in d.get("authorships") or []][:20],
        citation_count=d.get("cited_by_count"), doi=doi, openalex_id=d.get("id"), url=d.get("doi") or d.get("id"),
    )


class OpenAlex:
    def __init__(self, cache: Cache, api_key: str | None = None, user_agent: str = "paperfinder"):
        self.api_key = api_key
        self.http = JsonClient("https://api.openalex.org", cache, min_interval_s=0.2, headers={"User-Agent": user_agent})

    def search(self, query: str, limit: int = 50, year_min: int | None = None, year_max: int | None = None,
               source_ids: list[str] | None = None, author_ids: list[str] | None = None) -> list[Paper]:
        filt = []
        if source_ids:                                   # venue: any of these sources (OR)
            filt.append("primary_location.source.id:" + "|".join(source_ids))
        for a in author_ids or []:                       # authors: every one of them (AND)
            filt.append(f"authorships.author.id:{a}")
        if year_min:
            filt.append(f"from_publication_date:{year_min}-01-01")
        if year_max:
            filt.append(f"to_publication_date:{year_max}-12-31")
        data = self.http.get("/works", search=query, per_page=min(limit, 100), select=SELECT,
                             filter=",".join(filt) or None, api_key=self.api_key) or {}
        return [p for p in (_to_paper(d) for d in (data.get("results") or [])) if p]

    # ------------------------------------------------------------------ venue / author ids (metadata requests)
    def source_ids(self, name: str, n: int = 4) -> list[tuple[str, str]]:
        """OpenAlex sources (id, display name) whose name matches a requested venue, e.g. "SIGIR"."""
        data = self.http.get("/sources", search=name, per_page=10, select="id,display_name,works_count",
                             api_key=self.api_key) or {}
        out = []
        for d in data.get("results") or []:
            if venue_matches(d.get("display_name"), [name]):
                out.append((d["id"].rsplit("/", 1)[-1], d["display_name"]))
        return out[:n]

    def author_ids(self, name: str, n: int = 2) -> list[tuple[str, str]]:
        """OpenAlex authors (id, display name) matching a requested author name."""
        data = self.http.get("/authors", search=name, per_page=5, select="id,display_name,works_count",
                             api_key=self.api_key) or {}
        return [(d["id"].rsplit("/", 1)[-1], d["display_name"]) for d in data.get("results") or []
                if author_matches([d.get("display_name") or ""], name)][:n]

    # ------------------------------------------------------------------ citation graph (no S2 key needed)
    def work_id_for(self, p: Paper) -> str | None:
        """OpenAlex work id (W...) for a paper: stored id, else DOI lookup, else exact normalized-title search."""
        if p.openalex_id:
            return p.openalex_id.rstrip("/").rsplit("/", 1)[-1]
        if p.doi:
            d = self.http.get(f"/works/doi:{p.doi}", select="id", api_key=self.api_key)
            if d and d.get("id"):
                return d["id"].rsplit("/", 1)[-1]
        for h in self.search(p.title, 3):
            if norm_title(h.title) == norm_title(p.title) and h.openalex_id:
                return h.openalex_id.rsplit("/", 1)[-1]
        return None

    def _filtered(self, filt: str, limit: int) -> list[Paper]:
        data = self.http.get("/works", filter=filt, per_page=min(limit, 100), select=SELECT,
                             sort="cited_by_count:desc", api_key=self.api_key) or {}
        return [p for p in (_to_paper(d) for d in (data.get("results") or [])) if p]

    def citing(self, work_id: str, limit: int = 60) -> list[Paper]:
        """Works that cite `work_id` (forward snowballing), most cited first."""
        return self._filtered(f"cites:{work_id}", limit)

    def references(self, work_id: str, limit: int = 60) -> list[Paper]:
        """Works cited by `work_id` (backward snowballing)."""
        return self._filtered(f"cited_by:{work_id}", limit)
