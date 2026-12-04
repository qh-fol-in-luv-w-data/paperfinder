"""Dense (vector) search over arXiv computer-science papers, used only for computer-science requests.

The keyword sources (OpenAlex, arXiv) miss papers that describe the same idea in other words. This channel embeds the
request with the same model as the reranker (bge-small-en-v1.5) and looks up the nearest papers in a local index of
arXiv papers in cs.* and stat.ML. The index covers nothing else, so the channel is switched on only when the keyword
results show that the request is about computer science (see `cs_share`); otherwise the agent searches as before.

Index folder, one of two layouts:
  compact (what the published index image contains; `python -m paperfinder.dense compact <full> <out>`):
    emb_i8.npy       int8 [N, 384]: each row of the embedding divided by its largest absolute value, times 127
    emb_scale.npy    float32 [N]: the factor that turns a row back into the embedding (max abs / 127)
    docs.tsv         one line per row: arxiv_id <TAB> first-version date <TAB> title
  full (built by `python -m paperfinder.dense pack <folder>` from the files written by the embedding step):
    emb.npy          float16 [N, 384], L2-normalised "title. abstract"[:1200] embeddings
    docs.tsv         as above
    meta.jsonl       optional: {"id", "title", "date", "text"} per row; with text_offsets.npy the abstract is read from
    text_offsets.npy here, otherwise it is fetched from the arXiv API (always the case for the compact layout)
Scores are computed block by block, so memory stays at the size of the stored matrix (about 400 MB compact).
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .models import Paper, norm_title, paper_key

log = logging.getLogger(__name__)
_LOADED: dict[str, "DenseIndex"] = {}
_BLOCK = 65536                                   # rows scored at a time
_LOCK = threading.Lock()


class DenseIndex:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        t0 = time.time()
        if (self.folder / "emb_i8.npy").exists():
            self.emb = np.load(self.folder / "emb_i8.npy")
            self.scale = np.load(self.folder / "emb_scale.npy").astype(np.float32)
        else:
            self.emb = np.load(self.folder / "emb.npy")
            self.scale = None
        self.ids, self.dates, self.titles = [], [], []
        with open(self.folder / "docs.tsv", encoding="utf-8") as f:
            for line in f:
                aid, date, title = line.rstrip("\n").split("\t", 2)
                self.ids.append(aid); self.dates.append(date); self.titles.append(title)
        assert len(self.ids) == len(self.emb), (len(self.ids), len(self.emb))
        self.years = np.array([int(d[:4]) if d[:4].isdigit() else 0 for d in self.dates], dtype=np.int16)
        self.dates_np = np.array(self.dates)
        self.title_set = {norm_title(t) for t in self.titles}
        off = self.folder / "text_offsets.npy"
        self.offsets = np.load(off) if off.exists() and (self.folder / "meta.jsonl").exists() else None
        log.info("dense index: %d papers loaded from %s in %.1fs", len(self.ids), self.folder, time.time() - t0)

    @classmethod
    def get(cls, folder: str | Path) -> "DenseIndex | None":
        """The index in `folder`, loaded once per process; None if the folder has no packed index."""
        folder = Path(folder)
        if not (((folder / "emb.npy").exists() or (folder / "emb_i8.npy").exists()) and (folder / "docs.tsv").exists()):
            return None
        with _LOCK:
            key = str(folder.resolve())
            if key not in _LOADED:
                _LOADED[key] = cls(folder)
            return _LOADED[key]

    def cs_share(self, titles: list[str]) -> float:
        """Share of the given titles that are arXiv cs/stat.ML papers in this index (0 for an empty list)."""
        nts = [norm_title(t) for t in titles if t]
        return sum(t in self.title_set for t in nts) / len(nts) if nts else 0.0

    def search(self, qv: np.ndarray, k: int, year_min: int | None = None, year_max: int | None = None,
               max_date: str | None = None) -> list[tuple[int, float]]:
        """Row numbers and cosine scores of the k nearest papers within the year range (and before max_date)."""
        qv = np.asarray(qv, dtype=np.float32).reshape(-1)
        s = np.empty(len(self.emb), dtype=np.float32)
        for a in range(0, len(self.emb), _BLOCK):
            s[a:a + _BLOCK] = self.emb[a:a + _BLOCK].astype(np.float32) @ qv
        if self.scale is not None:
            s *= self.scale
        ok = np.ones(len(s), dtype=bool)
        if year_min:
            ok &= self.years >= year_min
        if year_max:
            ok &= self.years <= year_max
        if max_date:
            ok &= self.dates_np < max_date
        s = np.where(ok, s, -np.inf)
        k = min(k, int(ok.sum()))
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return [(int(i), float(s[i])) for i in top]

    def local_abstracts(self, rows: list[int]) -> dict[int, str]:
        if self.offsets is None:
            return {}
        out = {}
        with open(self.folder / "meta.jsonl", "rb") as f:
            for i in rows:
                f.seek(int(self.offsets[i]))
                d = json.loads(f.readline())
                text, title = d.get("text") or "", d.get("title") or ""
                out[i] = text[len(title) + 2:] if text.startswith(title + ". ") else text
        return out

    def papers(self, rows: list[int], arxiv=None) -> list[Paper]:
        """Paper records for index rows. Abstracts come from the local text file or, without it, from arXiv."""
        abstracts = self.local_abstracts(rows)
        fetched = {}
        missing = [self.ids[i] for i in rows if i not in abstracts]
        if missing and arxiv is not None:
            try:
                fetched = {r["arxiv_id"]: r for r in arxiv.fetch_ids(missing)}
            except Exception as e:
                log.warning("dense: fetching abstracts from arXiv failed: %s", e)
        out = []
        for i in rows:
            aid = self.ids[i]
            r = fetched.get(aid, {})
            abstract = abstracts.get(i) or r.get("abstract")
            if not abstract:
                continue                      # the judge needs text; skip papers we could not get an abstract for
            out.append(Paper(key=paper_key(r.get("doi"), aid, self.titles[i]), title=self.titles[i],
                             year=int(self.dates[i][:4]) if self.dates[i][:4].isdigit() else None,
                             venue=r.get("venue") or "arXiv", abstract=abstract, authors=r.get("authors") or [],
                             arxiv_id=aid, doi=r.get("doi"), url=f"https://arxiv.org/abs/{aid}"))
        return out


def pack(folder: str | Path) -> None:
    """Turn the embedding step's output (meta.jsonl + emb_XXXX.npy) into emb.npy, docs.tsv and text_offsets.npy."""
    folder = Path(folder)
    chunks = sorted(folder.glob("emb_*.npy"))
    emb = np.concatenate([np.load(f) for f in chunks]).astype(np.float16)
    offsets, n = [], 0
    with open(folder / "meta.jsonl", "rb") as f, open(folder / "docs.tsv", "w", encoding="utf-8") as out:
        pos = 0
        for line in f:
            d = json.loads(line)
            title = " ".join((d["title"] or "").split())
            out.write(f"{d['id']}\t{d.get('date') or ''}\t{title}\n")
            offsets.append(pos); pos += len(line); n += 1
    assert n == len(emb), (n, len(emb))
    np.save(folder / "emb.npy", emb)
    np.save(folder / "text_offsets.npy", np.asarray(offsets, dtype=np.int64))
    print(f"packed {n} papers from {len(chunks)} chunks into {folder}")


def compact(src: str | Path, dst: str | Path) -> None:
    """Write the compact layout (int8 rows + per-row scale + docs.tsv) of the full index in `src` to `dst`."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    emb = np.load(src / "emb.npy", mmap_mode="r")
    q = np.empty(emb.shape, dtype=np.int8)
    scale = np.empty(len(emb), dtype=np.float32)
    for a in range(0, len(emb), _BLOCK):
        x = np.asarray(emb[a:a + _BLOCK], dtype=np.float32)
        m = np.maximum(np.abs(x).max(axis=1), 1e-12)
        q[a:a + _BLOCK] = np.rint(x / m[:, None] * 127).astype(np.int8)
        scale[a:a + _BLOCK] = m / 127
    np.save(dst / "emb_i8.npy", q)
    np.save(dst / "emb_scale.npy", scale)
    (dst / "docs.tsv").write_bytes((src / "docs.tsv").read_bytes())
    print(f"compacted {len(q)} papers from {src} into {dst}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "pack":
        pack(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "compact":
        compact(sys.argv[2], sys.argv[3])
    else:
        print("usage: python -m paperfinder.dense pack <index folder>\n"
              "       python -m paperfinder.dense compact <full index folder> <output folder>")
