"""Rate-limited, cached, retrying HTTP JSON client for public scholarly APIs."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from ..cache import Cache

log = logging.getLogger(__name__)


class HttpError(RuntimeError):
    pass


class JsonClient:
    def __init__(self, base_url: str, cache: Cache, *, min_interval_s: float, headers: dict | None = None,
                 max_retries: int = 5, timeout_s: float = 30.0, cache_ttl_s: float = 7 * 24 * 3600):
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        self.min_interval_s = min_interval_s
        self.headers = headers or {}
        self.max_retries = max_retries
        self.cache_ttl_s = cache_ttl_s
        self._client = httpx.Client(timeout=timeout_s, headers=self.headers)
        self._lock = threading.Lock()
        self._last = 0.0
        self.calls = 0          # network calls actually made (for cost accounting)
        self.cache_hits = 0

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def request(self, method: str, path: str, *, params: dict | None = None, json: Any = None) -> Any:
        url = f"{self.base_url}{path}"
        # Credentials are never part of the cache key (headers, or an `api_key` query param).
        ck = Cache.key(method, url, {k: v for k, v in (params or {}).items() if k != "api_key"}, json)
        cached = self.cache.get(ck, self.cache_ttl_s)
        if cached is not None:
            self.cache_hits += 1
            return cached
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.calls += 1
            try:
                r = self._client.request(method, url, params=params, json=json)
            except httpx.HTTPError as e:
                if attempt == self.max_retries:
                    raise HttpError(f"{method} {url}: {e}") from e
                time.sleep(delay); delay = min(delay * 2, 60); continue
            if r.status_code == 200:
                data = r.json()
                self.cache.set(ck, data)
                return data
            if r.status_code == 404:
                self.cache.set(ck, None)
                return None
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                ra = r.headers.get("retry-after")
                sleep = float(ra) if ra and ra.replace(".", "", 1).isdigit() else delay
                log.warning("%s %s -> %s, retry in %.1fs", method, path, r.status_code, sleep)
                time.sleep(sleep); delay = min(delay * 2, 60); continue
            raise HttpError(f"{method} {url} -> HTTP {r.status_code}: {r.text[:200]}")
        raise HttpError(f"{method} {url}: retries exhausted")

    def get(self, path: str, **params: Any) -> Any:
        return self.request("GET", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path: str, json: Any, **params: Any) -> Any:
        return self.request("POST", path, params={k: v for k, v in params.items() if v is not None}, json=json)
