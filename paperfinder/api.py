"""HTTP service: POST /api/search starts a job; GET /api/jobs/{id} polls progress/result; / serves the UI."""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import PaperFinder
from .config import Settings

app = FastAPI(title="Paper Finder (research prototype)")
_settings = Settings()
_finder: PaperFinder | None = None
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
STATIC = Path(__file__).parent / "static"


def finder() -> PaperFinder:
    global _finder
    if _finder is None:
        _finder = PaperFinder(_settings)
    return _finder


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    mode: Literal["standard", "deep"] = "standard"
    max_rounds: int | None = Field(default=None, ge=1, le=6)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    f = finder()
    llm_error = f.config_error
    if not llm_error and f.backend == "agy":
        from .agy_llm import login_error
        llm_error = login_error(_settings.agy_bin)
    return {"ok": True, "llm_backend": f.backend, "llm_error": llm_error, "calibrated": f.cal.fitted,
            "today": _settings.today.isoformat(),
            "agy_installed": _settings.agy_installed() if f.backend == "agy" else None}


@app.get("/api/examples")
def examples():
    """Example queries for the UI: one per stratum of the Part 1 query set (static snapshot)."""
    import json
    return json.loads((STATIC / "examples.json").read_text(encoding="utf-8"))


@app.post("/api/search")
def search(req: SearchRequest):
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "status": "running", "events": [], "result": None, "error": None, "started": time.time()}
    with _lock:
        _jobs[jid] = job

    def progress(stage: str, data: dict | None = None):
        with _lock:
            job["events"].append({"t": round(time.time() - job["started"], 1), "stage": stage, **(data or {})})

    def work():
        try:
            res = finder().run(req.query, req.max_rounds, progress, mode=req.mode)
            with _lock:
                job["result"], job["status"] = res, "done"
        except Exception as e:  # surfaced to the UI, never silently dropped
            from .llm import LLMFatal
            msg = str(e) if isinstance(e, LLMFatal) else f"{type(e).__name__}: {e}"
            with _lock:
                job["error"], job["status"] = msg, "error"

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    with _lock:
        j = _jobs.get(jid)
        if not j:
            raise HTTPException(404, "unknown job")
        return {k: j[k] for k in ("id", "status", "events", "result", "error")}
