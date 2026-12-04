"""Antigravity CLI backend (`agy`, headless mode) exposing json_call(system, user, schema, model, effort).

Invocation (per the CLI's headless docs):
    agy -p "<prompt>" --output-format json --json-schema '<schema>' [--model <slug>] [--effort low|medium|high]
        --print-timeout <N>s --mode plan --sandbox --disable-slash-commands
`agy -p` is a full agent that can use tools, so every call runs in plan mode (no edits), with the CLI's terminal
sandbox, in a dedicated EMPTY working directory (never the project), without slash-command/skill expansion, and with
an environment from which API keys and other secrets are removed (agent_env). Verified with agy 1.5.15 (2026-11-24).
The JSON envelope carries `structured_output` (the schema-constrained answer), `status`, `error` and `usage`.
There is no documented system-prompt flag, so the system prompt is prepended to the user prompt.

Known CLI issues handled here:
  * stdout may be EMPTY when stdout is not a TTY (github issue #76)  -> automatic switch to a pseudo-terminal
    (pty). agy 1.5.15 does not show this bug, and a pty adds ~5 s per call, so plain pipes are the default;
  * the process may HANG in non-interactive use (issue #318)        -> hard wall-clock timeout + kill.
Output is validated against the JSON schema before it is returned.

Authentication is the CLI's own interactive login (`agy` once, in a terminal). This module never logs in,
never installs anything and never reads credentials. Whether automated use of `agy` with a personal Google
account is permitted by its terms has NOT been confirmed.
"""
from __future__ import annotations

import json
import logging
import os
import re
import select
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
import time

from .llm import LLMConfigError, LLMError, QuotaExceeded, Usage

log = logging.getLogger(__name__)

_EFFORT = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
_EFFORT_SUFFIXES = ("-low", "-medium", "-high", "-xhigh", "-max")   # e.g. gemini-3.8-flash-low already fixes effort
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text).replace("\r\n", "\n").replace("\r", "\n")


def extract_envelope(text: str) -> dict | None:
    """Find the CLI's JSON envelope in (possibly noisy) terminal output: the last top-level JSON object
    that has `structured_output`, `status` or `error`."""
    text = strip_ansi(text)
    dec = json.JSONDecoder()
    found = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and ({"structured_output", "status", "error"} & obj.keys()):
            found = obj
        i = text.find("{", end)
    return found


_QUOTA = re.compile(r'(Individual quota reached[^\n"]{0,120}|RESOURCE_EXHAUSTED[^\n"]{0,80})')
_RESET = re.compile(r"Resets in\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?")


def quota_message(text: str) -> tuple[str, float | None] | None:
    """(message, seconds until reset) if the text reports an exhausted agy quota."""
    m = _QUOTA.search(text or "")
    if not m:
        return None
    r = _RESET.search(text[m.start():m.start() + 400] if text else "") or _RESET.search(text or "")
    secs = None
    if r and any(r.groups()):
        h, mi, s = (int(x) if x else 0 for x in r.groups())
        secs = h * 3600 + mi * 60 + s
    return m.group(1).strip(), secs


def json_from_text(text) -> dict | None:
    """Last JSON object in a model's text answer (code fences allowed), or None."""
    if not isinstance(text, str) or "{" not in text:
        return None
    dec, found, i = json.JSONDecoder(), None, text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        i = text.find("{", end)
    return found


def validate(instance, schema: dict) -> None:
    """Schema check (jsonschema when installed, else a minimal subset). Raises LLMError."""
    try:
        import jsonschema
    except ImportError:            # pragma: no cover - jsonschema is installed in the dev env
        jsonschema = None
    if jsonschema is not None:
        try:
            jsonschema.validate(instance, schema)
        except jsonschema.ValidationError as e:
            raise LLMError(f"agy output does not match the schema: {e.message}") from e
        return
    _mini_validate(instance, schema, "$")


def _mini_validate(x, s: dict, path: str) -> None:
    if "anyOf" in s:
        errs = []
        for sub in s["anyOf"]:
            try:
                return _mini_validate(x, sub, path)
            except LLMError as e:
                errs.append(str(e))
        raise LLMError(f"{path}: no anyOf branch matched ({errs[0] if errs else ''})")
    t = s.get("type")
    ok = {"object": isinstance(x, dict), "array": isinstance(x, list), "string": isinstance(x, str),
          "integer": isinstance(x, int) and not isinstance(x, bool),
          "number": isinstance(x, (int, float)) and not isinstance(x, bool),
          "boolean": isinstance(x, bool), "null": x is None}.get(t, True)
    if not ok:
        raise LLMError(f"{path}: expected {t}")
    if "enum" in s and x not in s["enum"]:
        raise LLMError(f"{path}: {x!r} not in enum")
    if t == "object":
        for k in s.get("required", []):
            if k not in x:
                raise LLMError(f"{path}: missing {k}")
        for k, v in x.items():
            if k in s.get("properties", {}):
                _mini_validate(v, s["properties"][k], f"{path}.{k}")
    if t == "array" and "items" in s:
        for i, v in enumerate(x):
            _mini_validate(v, s["items"], f"{path}[{i}]")


# The agy agent reads untrusted text (paper titles and abstracts) and has tools, so it must not inherit secrets:
# API keys loaded from .env, cloud credentials, session tokens. agy itself signs in with its own stored login.
_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASS(WORD|WD)?|CREDENTIAL|AUTH|COOKIE|SESSION|PRIVATE)"
                         r"|^(AWS|AZURE|GCP|GOOGLE_APPLICATION|OPENAI|ANTHROPIC|GEMINI|OPENALEX|CLAUDE_CODE)_",
                         re.IGNORECASE)


def agent_env(environ: dict | None = None) -> dict:
    """Environment for an agy call: the current one without anything that looks like a secret."""
    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if not _SECRET_ENV.search(k)}


def run_in_pty(argv: list[str], timeout_s: float, env: dict | None = None, cwd: str | None = None) -> tuple[int | None, str]:
    """Run argv with stdin/stdout/stderr on a pseudo-terminal; kill it after timeout_s.
    Returns (exit_code or None on timeout, decoded output)."""
    import pty
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen(argv, stdin=slave, stdout=slave, stderr=slave, env=env, cwd=cwd,
                                start_new_session=True, close_fds=True)
    except Exception:
        os.close(master); os.close(slave)
        raise
    os.close(slave)
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout_s
    timed_out = False
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            r, _, _ = select.select([master], [], [], min(0.2, left))
            if r:
                try:
                    data = os.read(master, 65536)
                except OSError:            # EIO: child closed the terminal
                    data = b""
                if data:
                    chunks.append(data)
                    continue
                if proc.poll() is not None:
                    break
            elif proc.poll() is not None:
                # drain anything still buffered
                try:
                    while select.select([master], [], [], 0.05)[0]:
                        data = os.read(master, 65536)
                        if not data:
                            break
                        chunks.append(data)
                except OSError:
                    pass
                break
    finally:
        if timed_out or proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
        proc.wait(timeout=5)
        os.close(master)
    return (None if timed_out else proc.returncode), b"".join(chunks).decode("utf-8", "replace")


def run_plain(argv: list[str], timeout_s: float, env: dict | None = None, cwd: str | None = None) -> tuple[int | None, str]:
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=env, cwd=cwd,
                            stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, ""
    return cp.returncode, (cp.stdout or "") + ("\n" + cp.stderr if cp.stderr else "")


def not_signed_in() -> str:
    """How to fix a missing login, for the way the agent was started: PF_SIGNIN_CMD is set by the Docker image
    (`docker run ...`) and overridden by docker-compose.yml; from source it is plain `agy`."""
    cmd = os.environ.get("PF_SIGNIN_CMD") or "agy"
    return f"agy is not signed in: sign in once with `{cmd}`, or put OPENAI_API_KEY in .env."
_login_cache: dict[str, tuple[float, str | None]] = {}


def login_error(binary: str = "agy", max_age_s: float = 600.0) -> str | None:
    """None if `agy models` works (signed in), else a message saying how to fix it.

    Without a terminal an unsigned agy waits about a minute before failing a prompt; `agy models` fails in about
    a second, so this is checked before the first call. A good result is kept for `max_age_s`, a bad one for 5 s
    (so signing in is picked up at once)."""
    now = time.monotonic()
    hit = _login_cache.get(binary)
    if hit and now - hit[0] < (max_age_s if hit[1] is None else 5.0):
        return hit[1]
    exe = shutil.which(binary) or binary
    code, out = run_plain([exe, "models"], 30.0, {**agent_env(), "NO_COLOR": "1", "CI": "1"}, tempfile.gettempdir())
    err = None if code == 0 else not_signed_in() + (f" agy said: {strip_ansi(out).strip()[-200:]}" if out.strip() else "")
    _login_cache[binary] = (now, err)
    return err


class AgyJSON:
    """json_call(system, user, schema, model, effort, max_tokens) -> dict via the `agy` CLI."""

    def __init__(self, binary: str = "agy", timeout_s: float = 300.0, use_pty: bool = False, max_retries: int = 2,
                 default_model: str | None = None):
        self.binary = binary
        self.timeout_s = timeout_s
        self.use_pty = use_pty
        self.max_retries = max_retries
        self.default_model = default_model
        self.usage = Usage()
        self.served_by: dict[str, int] = {}
        self.workdir = tempfile.mkdtemp(prefix="paperfinder-agy-")   # empty: the agent sees no project files
        self.call_log: list[dict] = []     # per call: model, wall seconds, agy duration, turns

    def _argv(self, prompt: str, schema: dict, model: str | None, effort: str, log_file: str | None = None) -> list[str]:
        exe = shutil.which(self.binary) or self.binary
        argv = [exe, "-p", prompt, "--output-format", "json", "--json-schema", json.dumps(schema),
                "--print-timeout", f"{int(max(10, self.timeout_s - 5))}s", "--mode", "plan", "--sandbox",
                "--disable-slash-commands"]      # paper text must never expand into a slash command or skill
        if model:
            argv += ["--model", model]
        if effort and not (model or "").endswith(_EFFORT_SUFFIXES):
            argv += ["--effort", _EFFORT.get(effort, "medium")]
        if log_file:
            argv += ["--log-file", log_file]
        return argv

    def json_call(self, *, system: str, user: str, schema: dict, model: str | None, effort: str,
                  max_tokens: int = 16000) -> dict:
        if not (shutil.which(self.binary) or os.path.isfile(self.binary)):
            raise LLMError(f"agy CLI not found ({self.binary!r}); install it and log in once interactively, "
                           "or set PF_AGY_BIN")
        err = login_error(self.binary)
        if err:
            raise LLMConfigError(err)
        model = model or self.default_model
        # No system-prompt flag is documented: prepend it.
        prompt = (f"{system}\n\n---\n\n{user}\n\nAnswer only with JSON that matches the provided schema.")
        env = {**agent_env(), "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "10000", "CI": "1"}
        last = "unknown error"
        for attempt in range(self.max_retries + 1):
            runner = run_in_pty if self.use_pty else run_plain
            t0 = time.monotonic()
            fd, call_log = tempfile.mkstemp(prefix="agy-call-", suffix=".log", dir=self.workdir)
            os.close(fd)
            try:
                code, out = runner(self._argv(prompt, schema, model, effort, call_log), self.timeout_s, env, self.workdir)
                try:
                    cli_log = Path(call_log).read_text(errors="replace")[-200_000:]
                except OSError:
                    cli_log = ""
            finally:
                Path(call_log).unlink(missing_ok=True)
            if code is None:
                last = f"agy timed out after {self.timeout_s:.0f}s (hang, cf. CLI issue #318)"
                log.warning(last)
                continue
            env_obj = extract_envelope(out)
            if env_obj is None:
                tail = strip_ansi(out).strip()[-200:]
                if not tail and not self.use_pty:
                    # Empty stdout outside a terminal (CLI issue #76): switch to a pseudo-terminal from now on.
                    log.warning("agy printed nothing without a terminal; switching to pty mode")
                    self.use_pty = True
                last = (f"agy returned no JSON envelope (exit {code}; empty output is CLI issue #76 in non-TTY mode)"
                        + (f": {tail}" if tail else ""))
                log.warning(last)
                continue
            if env_obj.get("error") or str(env_obj.get("status", "")).lower() in ("error", "failed", "failure"):
                err = env_obj.get("error") or env_obj.get("status")
                msg = err.get("message") if isinstance(err, dict) else str(err)
                low = msg.lower()
                if "unauthenticated" in low or "authentication" in low or "log in" in low:
                    _login_cache.pop(self.binary, None)
                    raise LLMConfigError(f"{not_signed_in()} agy said: {msg}"[:400])
                if "not recognized" in low:
                    raise LLMConfigError(f"agy error (check the model with `agy models` and PF_AGY_MODEL): {msg}"[:400])
                raise LLMError(f"agy error: {msg}"[:400])
            data = env_obj.get("structured_output")
            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except json.JSONDecodeError:
                    last = "agy structured_output is not valid JSON"
                    continue
            if data is None:
                # Seen under load (agy 1.5.15): status SUCCESS, JSON only in `response`. Recover it from there;
                # it is still validated against the schema below.
                data = json_from_text(env_obj.get("response"))
            if data is None:
                q = quota_message(out) or quota_message(cli_log)
                if q:     # agy 1.5.15 reports SUCCESS with an empty answer when the account quota is exhausted
                    raise QuotaExceeded(f"agy quota exhausted: {q[0]}", q[1])
                last = "agy envelope has no structured_output"
                log.warning("%s (attempt %d); retrying after %ds", last, attempt + 1, 5 * (attempt + 1))
                time.sleep(5 * (attempt + 1))
                continue
            try:
                validate(data, schema)
            except LLMError as e:
                last = str(e)
                continue
            self._account(env_obj.get("usage") or {}, model, time.monotonic() - t0)
            self.call_log.append({"model": model, "wall_s": round(time.monotonic() - t0, 1),
                                  "agy_s": env_obj.get("duration_seconds"), "turns": env_obj.get("num_turns")})
            return data
        raise LLMError(last)

    def _account(self, usage: dict, model: str | None, secs: float) -> None:
        u = type("U", (), {})()
        u.input_tokens = int(usage.get("input_tokens") or usage.get("inputTokens") or usage.get("prompt_tokens") or 0)
        u.output_tokens = int(usage.get("output_tokens") or usage.get("outputTokens") or usage.get("completion_tokens") or 0)
        u.cache_read_input_tokens = int(usage.get("cache_read_tokens") or usage.get("cache_read_input_tokens") or 0)
        self.usage.add(u)
        key = model or "agy-default"
        self.served_by[key] = self.served_by.get(key, 0) + 1
