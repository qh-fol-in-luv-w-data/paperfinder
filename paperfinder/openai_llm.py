"""OpenAI backend (PF_LLM=openai) with the same json_call() contract as agy_llm.AgyJSON.

Default model gpt-5-mini: the model in the Asta Paper Finder config snapshot noted in research/part1, so speed and
quality can be compared with the same model family Asta uses. Structured outputs (json_schema, strict) give
schema-valid JSON; the output is still validated. Credentials: OPENAI_API_KEY from the environment / local .env
(never logged).
"""
from __future__ import annotations

import json
import logging
import threading
import time

from .llm import LLMConfigError, LLMError, QuotaExceeded, Usage

log = logging.getLogger(__name__)
_EFFORT = {"minimal": "minimal", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
# max_completion_tokens also counts reasoning tokens; callers size max_tokens for the visible answer only, so a
# reasoning model gets this much on top (only tokens actually used are billed). Without it the 8-paper "has this
# been done?" check was cut off at medium effort (3 of 6 OpenAI runs, 2026-12-03/04).
_REASONING_ALLOWANCE = {"minimal": 1000, "low": 4000, "medium": 12000, "high": 24000}


class OpenAIJSON:
    def __init__(self, client=None, default_model: str = "gpt-5-mini", max_retries: int = 2, timeout_s: float = 300.0,
                 prices: tuple = (0.25, 0.025, 2.0)):
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=max_retries, timeout=timeout_s)   # reads OPENAI_API_KEY
        self.client = client
        self.default_model = default_model
        self.usage = Usage()
        self.served_by: dict[str, int] = {}
        self.call_log: list[dict] = []
        self.prices = prices              # USD per 1M tokens: (input, cached input, output)
        self.cost_usd = 0.0
        self._lock = threading.Lock()

    def json_call(self, *, system: str, user: str, schema: dict, model: str | None, effort: str,
                  max_tokens: int = 16000) -> dict:
        model = model or self.default_model
        t0 = time.monotonic()
        kwargs = dict(model=model,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                      response_format={"type": "json_schema",
                                       "json_schema": {"name": "answer", "schema": schema, "strict": True}},
                      max_completion_tokens=max_tokens)
        if effort and model.startswith(("gpt-5", "o")):
            kwargs["reasoning_effort"] = _EFFORT.get(effort, "low")
            kwargs["max_completion_tokens"] = max_tokens + _REASONING_ALLOWANCE[kwargs["reasoning_effort"]]
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            code = getattr(e, "code", None) or getattr(getattr(e, "body", None) or {}, "get", lambda *_: None)("code")
            status = getattr(e, "status_code", None)
            if status == 429 and code == "insufficient_quota":
                raise QuotaExceeded(f"OpenAI quota exhausted: {str(e)[:160]}") from e
            if status in (401, 403):
                raise LLMConfigError(f"OpenAI rejected the API key (HTTP {status}); check OPENAI_API_KEY. "
                                     f"{str(e)[:160]}") from e
            if status == 404:
                raise LLMConfigError(f"OpenAI model '{model}' is not available to this key (HTTP 404); "
                                     f"set PF_OPENAI_MODEL. {str(e)[:120]}") from e
            raise LLMError(f"OpenAI error {status or ''}: {str(e)[:200]}") from e
        choice = resp.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMError(f"OpenAI refused: {choice.message.refusal[:160]}")
        if choice.finish_reason == "length":
            raise LLMError("OpenAI output truncated at max_completion_tokens")
        try:
            data = json.loads(choice.message.content or "")
        except json.JSONDecodeError as e:
            raise LLMError(f"OpenAI returned invalid JSON: {e}") from e
        from .agy_llm import validate
        validate(data, schema)
        u = resp.usage
        acc = type("U", (), {})()
        acc.input_tokens = getattr(u, "prompt_tokens", 0) or 0
        acc.output_tokens = getattr(u, "completion_tokens", 0) or 0
        acc.cache_read_input_tokens = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        self.usage.add(acc)
        p_in, p_cached, p_out = self.prices
        cost = ((acc.input_tokens - acc.cache_read_input_tokens) * p_in + acc.cache_read_input_tokens * p_cached
                + acc.output_tokens * p_out) / 1e6
        with self._lock:
            self.cost_usd += cost
            self.served_by[model] = self.served_by.get(model, 0) + 1
            self.call_log.append({"model": model, "wall_s": round(time.monotonic() - t0, 1), "agy_s": None, "turns": 1,
                                  "input_tokens": acc.input_tokens, "cached_tokens": acc.cache_read_input_tokens,
                                  "output_tokens": acc.output_tokens, "cost_usd": round(cost, 6)})
        return data
