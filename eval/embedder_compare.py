"""Task 1 (fix 1.1): compare embedders on retrieval top_score, in memory.

The corpus (`vectors` rows in the eval namespace) and the 60 golden-set
queries are each embedded twice-once — once per candidate embedder — and
the top-1 cosine similarity of every query against the corpus is computed
in Python. Nothing is written to the DB, and no migration is needed, which
is what makes candidates with any dimensionality (e.g. bge-m3, 1024) fair.

Output (printed + `eval_results/embedder_compare.json`), per embedder, over
the 60 golden queries:

- mean / p50 / p10 of the top-1 corpus cosine similarity,
- count of queries whose best corpus score is below 0.75. That is exactly
  the weak-retrieval fraction the router sees (its `min_retrieval_score`),
  so it is the number that decides the bug 1.1 question: whether the
  low mean top_score is an embedder artifact or a corpus-side property.

Usage:
    python eval/embedder_compare.py            # default: all three models
    python eval/embedder_compare.py --models all-minilm,nomic-embed-text
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from gateway.cache.embedder import embed_batch
from gateway.config import settings
from gateway.db.models import Vector
from gateway.db.session import SessionLocal

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "eval_results"
GOLDEN_FILE = ROOT / "eval" / "golden_set.jsonl"

CANDIDATES = ["all-minilm", "nomic-embed-text", "bge-m3"]
WEAK_THRESHOLD = 0.75  # router min_retrieval_score (verdict threshold)

# Supabase proxy drops idle connections transiently; retry with a fresh session.
MAX_DB_ATTEMPTS = 4
DB_BACKOFF_S = 2.0


def _load_corpus() -> list[str]:
    """The eval-namespace corpus chunk texts, exactly as retrieval sees them."""
    ns = settings.eval_namespace
    for attempt in range(1, MAX_DB_ATTEMPTS + 1):
        db = SessionLocal()
        try:
            rows = db.execute(
                select(Vector.chunk_text)
                .where(Vector.namespace == ns, Vector.kind == "corpus")
                .order_by(Vector.id)
            ).all()
            return [r[0] for r in rows]
        except OperationalError:
            if attempt == MAX_DB_ATTEMPTS:
                raise
            import time

            time.sleep(DB_BACKOFF_S * attempt)
        finally:
            db.close()
    return []  # unreachable; silences a lint path warning


def _load_queries() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_FILE.open(encoding="utf-8")]


def _top1(vec: list[float], corpus: list[list[float]]) -> float:
    """Max cosine similarity of a normalized vector against normalized corpus."""
    best = -1.0
    for c in corpus:
        # dot product == cosine for L2-normalized vectors of equal length
        best = max(best, sum(a * b for a, b in zip(vec, c, strict=True)))
    return best


def _summary(scores: list[float]) -> dict:
    s = sorted(scores)
    def _p(q: float) -> float:
        i = max(0, min(len(s) - 1, math.floor(q * len(s))))
        return s[i]
    return {
        "mean": round(statistics.mean(s), 4),
        "p50": round(_p(0.50), 4),
        "p10": round(_p(0.10), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "below_0.75": sum(1 for v in scores if v < WEAK_THRESHOLD),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(CANDIDATES))
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    assert models, "no models given"

    corpus_texts = _load_corpus()
    queries = _load_queries()
    qids = [q["id"] for q in queries]
    print(f"corpus: {len(corpus_texts)} chunks in ns={settings.eval_namespace}; "
          f"queries: {len(qids)} ({qids[0]}..{qids[-1]})")

    results: dict[str, dict] = {}
    for model in models:
        corpus_vecs = embed_batch(corpus_texts, model=model)
        query_vecs = embed_batch([q["query"] for q in queries], model=model)
        scores = [_top1(v, corpus_vecs) for v in query_vecs]
        summary = _summary(scores)

        def _fmt(x: float) -> str:
            return f"{x:.2f}"

        print(f"\n{model}  (dim {len(corpus_vecs[0])})")
        print(f"  mean {_fmt(summary['mean'])}  p50 {_fmt(summary['p50'])}  "
              f"p10 {_fmt(summary['p10'])}  below 0.75: {summary['below_0.75']}/{len(scores)}")
        weakest = sorted(zip(qids, scores, strict=True), key=lambda t: t[1])[:3]
        print("  weakest top-1:", ", ".join(f"{qid}@{sc:.3f}" for qid, sc in weakest))
        results[model] = {"dim": len(corpus_vecs[0]), "top1": summary,
                          "weakest_queries": [(qid, round(sc, 4)) for qid, sc in weakest]}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"corpus_ns": settings.eval_namespace, "n_corpus": len(corpus_texts),
           "n_queries": len(queries), "weak_threshold": WEAK_THRESHOLD,
           "embedders": results}
    (RESULTS_DIR / "embedder_compare.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS_DIR / 'embedder_compare.json'}")


if __name__ == "__main__":
    main()
