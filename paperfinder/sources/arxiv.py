"""arXiv search via the public export API (http://export.arxiv.org/api/query, Atom XML, no key).

arXiv asks API clients to make at most one request every three seconds. The pause is enforced ACROSS
processes with a lock file next to the cache, so parallel benchmark workers stay within that limit.
Responses are cached in the shared SQLite cache.
"""
from __future__ import annotations

import fcntl
import logging
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

from ..cache import Cache
from ..models import Paper, paper_key
from .http import HttpError

log = logging.getLogger(__name__)
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
API = "https://export.arxiv.org/api/query"
STOP = set("""a an the of for and or in on to with by from that which who is are was were be been as at into about
than this these those their its it any some all papers paper studies study research work works find show me give
please recent new using use used based approach approaches method methods related search looking want can how what
which do does not without whether such other between""".split())


def query_terms(text: str, n: int = 6) -> list[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", text or "")
    out = []
    for w in words:
        lw = w.lower()
        if lw in STOP or len(lw) < 3 or lw in out:
            continue
        out.append(lw)
    return out[:n]


def build_query(terms: list[str], year_min: int | None = None, year_max: int | None = None) -> str:
    q = " AND ".join(f'all:"{t}"' if "-" in t else f"all:{t}" for t in terms)
    if year_min or year_max:
        q = f"({q}) AND submittedDate:[{year_min or 1990}01010000 TO {year_max or 2100}12312359]"
    return q


def parse_feed(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall(f"{ATOM}entry"):
        title = " ".join((e.findtext(f"{ATOM}title") or "").split())
        if not title or title.lower() == "error":
            continue
        aid = (e.findtext(f"{ATOM}id") or "").rsplit("/abs/", 1)[-1]
        aid = re.sub(r"v\d+$", "", aid)
        pub = e.findtext(f"{ATOM}published") or ""
        out.append({
            "arxiv_id": aid, "title": title,
            "abstract": " ".join((e.findtext(f"{ATOM}summary") or "").split()) or None,
            "year": int(pub[:4]) if pub[:4].isdigit() else None,
            "authors": [a.findtext(f"{ATOM}name") or "" for a in e.findall(f"{ATOM}author")][:20],
            "doi": e.findtext(f"{ARXIV}doi"), "venue": e.findtext(f"{ARXIV}journal_ref") or "arXiv",
        })
    return out


class Arxiv:
    def __init__(self, cache: Cache, user_agent: str = "paperfinder", min_interval_s: float = 3.1,
                 timeout_s: float = 30.0, client: httpx.Client | None = None):
        self.cache = cache
        self.min_interval_s = min_interval_s
        self.client = client or httpx.Client(timeout=timeout_s, headers={"User-Agent": user_agent},
                                             follow_redirects=True)
        self.lock_path = Path(cache.path).with_suffix(".arxiv.lock")
        self.calls = 0
        self.cache_hits = 0

    def _wait_turn(self) -> None:
        """Cross-process throttle: the lock file holds the time of the last request."""
        with open(self.lock_path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                last = float(f.read().strip() or 0)
                wait = self.min_interval_s - (time.time() - last)
                if wait > 0:
                    time.sleep(wait)
                f.seek(0); f.truncate(); f.write(str(time.time())); f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _fetch(self, query: str, limit: int, id_list: str | None = None) -> list[dict]:
        params = {"search_query": query, "start": 0, "max_results": min(limit, 100), "sortBy": "relevance"}
        if id_list:
            params = {"id_list": id_list, "start": 0, "max_results": min(limit, 100)}
        ck = Cache.key("arxiv", params)
        hit = self.cache.get(ck, 7 * 24 * 3600)
        if hit is not None:
            self.cache_hits += 1
            return hit
        delay = 5.0
        for attempt in range(3):
            self._wait_turn()
            self.calls += 1
            try:
                r = self.client.get(API, params=params)
            except httpx.HTTPError as e:
                if attempt == 2:
                    raise HttpError(f"arXiv: {e}") from e
                time.sleep(delay); delay *= 2; continue
            if r.status_code == 200:
                rows = parse_feed(r.text)
                self.cache.set(ck, rows)
                return rows
            if r.status_code in (429, 500, 502, 503) and attempt < 2:
                log.warning("arXiv -> %s, retry in %.0fs", r.status_code, delay)
                time.sleep(delay); delay *= 2; continue
            raise HttpError(f"arXiv -> HTTP {r.status_code}: {r.text[:200]}")
        return []

    def fetch_ids(self, ids: list[str]) -> list[dict]:
        """Records for known arXiv ids (100 per request, cached)."""
        out = []
        for i in range(0, len(ids), 100):
            part = ids[i:i + 100]
            out += self._fetch("", len(part), id_list=",".join(part))
        return out

    def search(self, text: str, limit: int = 50, year_min: int | None = None, year_max: int | None = None) -> list[Paper]:
        terms = query_terms(text)
        if not terms:
            return []
        rows = self._fetch(build_query(terms, year_min, year_max), limit)
        if len(rows) < 5 and len(terms) > 3:          # AND of many terms is strict: retry with the first three
            rows = rows + [r for r in self._fetch(build_query(terms[:3], year_min, year_max), limit)
                           if r["arxiv_id"] not in {x["arxiv_id"] for x in rows}]
        return [Paper(key=paper_key(r["doi"], r["arxiv_id"], r["title"]), title=r["title"], year=r["year"],
                      venue=r["venue"], abstract=r["abstract"], authors=r["authors"], arxiv_id=r["arxiv_id"],
                      doi=r["doi"], url=f"https://arxiv.org/abs/{r['arxiv_id']}") for r in rows[:limit]]
