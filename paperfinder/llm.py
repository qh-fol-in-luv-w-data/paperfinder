"""Shared types for the LLM backend (Antigravity CLI, agy_llm.py)."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


class LLMError(RuntimeError):
    pass


class LLMFatal(LLMError):
    """An error that will repeat on every call (no quota, bad key, unknown model): stop the search and say so."""


class LLMConfigError(LLMFatal):
    """The LLM backend rejects the credentials or the model name."""


class QuotaExceeded(LLMFatal):
    """The LLM account's usage quota is exhausted; retrying before the reset only burns time."""

    def __init__(self, msg: str, reset_s: float | None = None):
        super().__init__(msg)
        self.reset_s = reset_s


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, u) -> None:
        with self._lock:
            self.calls += 1
            self.input_tokens += getattr(u, "input_tokens", 0) or 0
            self.output_tokens += getattr(u, "output_tokens", 0) or 0
            self.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cache_read_tokens": self.cache_read_tokens}
