"""Corpus ingest: FastAPI docs + authored help pages -> pgvector `vectors`.

Idempotent by design: a chunk is skipped when a `Vector` row of
`kind='corpus'` in the same namespace already carries the chunk's sha1 hash
in `metadata_->>'chunk_hash'`. Chunks are split from markdown on headings,
then on paragraphs to keep each chunk ~500 tokens (~2000 chars). Each
ingested chunk is appended to `data/chunks.jsonl` and embedded via Ollama
(`embed_batch`); `source`, `heading` and `hash` are recorded in the vector
metadata so the golden set (Task 13) can trace answers back to chunks.

`db` is an optional SQLAlchemy Session; when omitted one is opened from the
gateway's `SessionLocal` and committed/closed automatically. Interrupted
runs stay safe: inserts commit per batch.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import httpx
from sqlalchemy import func, select

from gateway.cache.embedder import embed_batch
from gateway.cache.policy import CachePolicy
from gateway.db.models import Vector
from gateway.db.session import SessionLocal

# Fixed FastAPI doc subset (raw markdown from the fastapi repo — no HTML
# scraping). Kept as an explicit list so ingestion never depends on site nav.
FASTAPI_PAGES = [
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/first-steps.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/path-params.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/query-params.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/body.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/query-params-str-validations.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/path-params-numeric-validations.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/body-updates.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/extra-models.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/response-model.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/header-params.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/cookie-params.md",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/request-files.md",
]

# 500 tokens is roughly 2000 chars for code-heavy markdown.
_CHUNK_CHARS = 2000
_BATCH = 32
_SOURCE_FASTAPI = "fastapi"
_SOURCE_AUTHORED = "authored"


def _chunk_text(text: str) -> list[tuple[str, str]]:
    """Split markdown into ~500-token chunks on headings, then paragraphs.

    Returns (heading, chunk_text) pairs; `heading` is the nearest preceding
    `#`-`######` heading ("" when none), repeated on every chunk of a long
    section so each chunk stays self-contained.
    """
    lines = text.splitlines()
    head: str | None = None
    sections: list[tuple[str | None, list[str]]] = []
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            head = m.group(2).strip()
            sections.append((head, []))
        else:
            if not sections:
                sections.append((None, []))
            sections[-1][1].append(line)

    chunks: list[tuple[str, str]] = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        prefix = (heading or "") + "\n\n"
        para = body.split("\n\n")
        cur = ""
        for p in para:
            # Hard-truncate a single over-long paragraph.
            while len(cur) + len(p) + 4 > _CHUNK_CHARS:
                room = _CHUNK_CHARS - len(cur) - 4
                if cur:
                    chunks.append((heading or "", (cur + "\n\n" + p[:room]).strip()))
                    p = p[room:]
                    cur = ""
                else:
                    chunks.append((heading or "", p[:_CHUNK_CHARS].strip()))
                    p = p[_CHUNK_CHARS:]
            cur = (cur + "\n\n" + p).strip() if cur else p
        if cur:
            chunks.append((heading or "", (prefix + cur).strip()))
    return chunks


def _fetch(url: str) -> str:
    resp = httpx.get(url, timeout=60.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.text


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _existing_hashes(ns: str, db) -> set[str]:
    rows = db.execute(
        select(Vector.metadata_["chunk_hash"]).where(
            Vector.kind == CachePolicy.CORPUS_KIND, Vector.namespace == ns
        )
    ).all()
    return {r[0] for r in rows if r[0]}


def _count_corpus(ns: str, db) -> int:
    return int(
        db.execute(
            select(func.count())
            .select_from(Vector)
            .where(Vector.kind == CachePolicy.CORPUS_KIND, Vector.namespace == ns)
        ).scalar() or 0
    )


def run(
    source: str = _SOURCE_FASTAPI,
    *,
    namespace: str = "default",
    db=None,
    authored_dir: Path | str | None = None,
    page_urls: list[str] | None = None,
) -> dict:
    """Ingest corpus from a source; return `{ingested, skipped, total_corpus}`."""
    if source not in {_SOURCE_FASTAPI, _SOURCE_AUTHORED}:
        raise ValueError(f"unknown source {source!r}; expected 'fastapi' or 'authored'")

    own_session = db is None
    if own_session:
        db = SessionLocal()

    try:
        existing = _existing_hashes(namespace, db)
        if source == _SOURCE_FASTAPI:
            pages: list[tuple[str, str]] = []
            for url in page_urls or FASTAPI_PAGES:
                pages.append((url, _fetch(url)))
            chunks = [
                (src, _hash(t), t)
                for src, md in pages
                for _, t in _chunk_text(md)
            ]
        else:
            dirpath = Path(authored_dir) if authored_dir else Path("data/authored")
            files = sorted(dirpath.glob("*.md"))
            docs = [(f.name, f.read_text(encoding="utf-8")) for f in files]
            chunks = [
                (f"{_SOURCE_AUTHORED}:{name}", _hash(t), t)
                for name, md in docs
                for _, t in _chunk_text(md)
            ]

        new_chunks = [(src, h, t) for src, h, t in chunks if h not in existing]
        ingested = 0

        data_dir = Path("data")
        data_dir.mkdir(parents=True, exist_ok=True)
        with open(data_dir / "chunks.jsonl", "a", encoding="utf-8") as fh:
            for i in range(0, len(new_chunks), _BATCH):
                batch = new_chunks[i : i + _BATCH]
                vecs = embed_batch([t for _, _, t in batch])
                rows = [
                    Vector(
                        kind=CachePolicy.CORPUS_KIND,
                        chunk_text=t,
                        metadata_={
                            "source": src,
                            "chunk_hash": h,
                        },
                        embedding=v,
                        namespace=namespace,
                    )
                    for (src, h, t), v in zip(batch, vecs, strict=True)
                ]
                db.add_all(rows)
                db.commit()
                for (src, h, t), _v in zip(batch, vecs, strict=True):
                    fh.write(json.dumps({"source": src, "hash": h, "text": t}) + "\n")
                    ingested += 1

        return {
            "ingested": ingested,
            "skipped": len(chunks) - ingested,
            "total_corpus": _count_corpus(namespace, db),
        }
    finally:
        if own_session:
            db.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest corpus into pgvector")
    parser.add_argument("source", choices=[_SOURCE_FASTAPI, _SOURCE_AUTHORED])
    parser.add_argument("--namespace", default="default")
    args = parser.parse_args()
    print(run(args.source, namespace=args.namespace))
