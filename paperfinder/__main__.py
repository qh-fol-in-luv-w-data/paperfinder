"""CLI:  python -m paperfinder "your request" [--mode standard|deep] [--rounds 3] [--json out.json]
       python -m paperfinder --serve [--port 8000]"""
from __future__ import annotations

import argparse
import json
import logging


def main() -> None:
    ap = argparse.ArgumentParser(prog="paperfinder")
    ap.add_argument("query", nargs="?")
    ap.add_argument("--mode", choices=["standard", "deep"], default=None,
                    help="standard = one fast pass (default); deep = multi-round")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--json", default=None, help="write the full result JSON here")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    if a.serve:
        import uvicorn
        uvicorn.run("paperfinder.api:app", host="127.0.0.1", port=a.port)
        return
    if not a.query:
        ap.error("query required (or --serve)")
    from .agent import PaperFinder
    from .llm import LLMFatal
    pf = PaperFinder()
    try:
        res = pf.run(a.query, a.rounds, lambda s, d=None: print(f"[{s}] {json.dumps(d or {}, ensure_ascii=False)}"),
                     mode=a.mode or "standard")
    except LLMFatal as e:
        raise SystemExit(f"\nSearch stopped: {e}")
    print(f"\n{res['answer']['text']}")
    ex = res["existence"]
    if ex["verdict"] == "exists":
        print(f"\nHas this been done? exists - {ex['n_found']} paper(s)"
              + (" passed the second check" if ex.get("verified") else " judged relevant (second check unavailable)"))
        for e in ex["evidence"]:
            print(f"   - ({e['year']}) {e['title']}" + (f"\n     “{e['quote']}”" if e.get("quote") else ""))
    else:
        mr = (f"; in validation this answer missed existing work in {ex['miss_rate']:.0%} of cases"
              f" (n={ex.get('n_validation')})") if ex.get("calibrated") else "; miss rate not calibrated"
        print(f"\nHas this been done? not found{mr}")
        if ex.get("core_requirement"):
            print(f"   checked for: {ex['core_requirement']}")
    print(f"backend={res['backend']} mode={res['mode']} judged={res['n_judged']} relevant={res['n_relevant']} stop={res['stop_reason']}")
    for i, r in enumerate(res["results"][:15], 1):
        print(f"{i:2d}. [{r['label']}] ({r['year']}) {r['title']}")
        if r.get("explanation"):
            print(f"      “{r['explanation']['quote']}”")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=str)
        print(f"\nfull result -> {a.json}")


if __name__ == "__main__":
    main()
