"""Task 15 threshold sweep: pick the semantic-cache similarity threshold.

The golden set has 30 origin questions (q001-q030) and 30 hand-written
paraphrases (q031-q060, each tagged `paraphrase_of`). This sweeps the cache
threshold over embedding similarity and measures, per threshold:

- hit rate:  fraction of paraphrases whose cache lookup returns the matching
             origin entry (the paraphrase is recognized),
- fp rate:   fraction of paraphrases whose cache lookup returns a DIFFERENT
             origin entry (a wrong answer would be served from cache).

A good operating point maximizes hit rate while FP stays 0: the cache should
recognize legitimate paraphrases and never conflate unrelated questions.

The measurements run the real store path: origins are upserted as cache
entries in a dedicated namespace, then each paraphrase is looked up with
`CacheStore.find_similarity` under the candidate threshold (R1 nearest +
Python threshold — the same code the request flow uses). Only embeddings
are needed, so the sweep is fast and never calls an LLM.

Usage:
    python eval/threshold_sweep.py [--thresholds 0.85,0.86,0.98]

Writes `eval_results/sweep.json`, and prints the table.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sqlalchemy.exc import OperationalError

from gateway.cache.embedder import embed_batch
from gateway.cache.policy import CachePolicy
from gateway.cache.store_pgvector import CacheStore
from gateway.config import settings
from gateway.db.session import SessionLocal

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "eval_results"
GOLDEN_FILE = ROOT / "eval" / "golden_set.jsonl"

SWEEP_NAMESPACE = "sweep"  # isolated from the 'eval' namespace the runner uses

# Supabase's proxy drops idle/proxied connections transiently. Retry a lookup
# with a fresh session a few times before giving up (see run_eval's notes).
MAX_DB_ATTEMPTS = 4
DB_BACKOFF_S = 2.0


def _lookup(store: CacheStore, vec: list[float], ns: str, thresh: float):
    """One `find_similarity` on a fresh session, retried across transient drops.

    A fresh session per candidate mirrors the eval runner's per-query session:
    a rolled-back/reaped connection never poisons the next threshold.
    Returns `(hit_query, score)` or None. The hit query is read back while the
    session is still open — `find_similarity`'s rollback expires the ORM
    attributes, so touching it after `db.close()` raises DetachedInstanceError.
    """
    for attempt in range(1, MAX_DB_ATTEMPTS + 1):
        db = SessionLocal()
        try:
            hit = store.find_similarity(vec, ns, db, thresh=thresh)
            return None if hit is None else (hit[0].query, hit[1])
        except OperationalError:
            if attempt == MAX_DB_ATTEMPTS:
                raise
            time.sleep(DB_BACKOFF_S * attempt)
        finally:
            db.close()
    return None  # unreachable; silences a lint path warning


def _purge_and_seed(store: CacheStore, origins: list[dict], origin_vecs: dict) -> None:
    """Reset the sweep cache and upsert the 30 origin rows, session-per-row."""
    db = SessionLocal()
    try:
        store.purge_namespace(CachePolicy.CACHE_KIND, SWEEP_NAMESPACE, db)
    finally:
        db.close()
    for r in origins:
        for attempt in range(1, MAX_DB_ATTEMPTS + 1):
            db = SessionLocal()
            try:
                store.upsert_from_generation(
                    query=r["query"],
                    answer=r["reference_answer"],
                    ns=SWEEP_NAMESPACE,
                    db=db,
                    query_vec=origin_vecs[r["id"]],
                )
                break
            except OperationalError:
                if attempt == MAX_DB_ATTEMPTS:
                    raise
                time.sleep(DB_BACKOFF_S * attempt)
            finally:
                db.close()


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_FILE.open(encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--thresholds",
        default=",".join(f"{t:.2f}" for t in (i / 100 for i in range(85, 99))),
        help="comma-separated thresholds to sweep (default 0.85..0.98)",
    )
    args = ap.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    rows = load_golden()
    origins = [r for r in rows if r["paraphrase_of"] is None]
    paraphrases = [r for r in rows if r["paraphrase_of"] is not None]
    assert len(origins) == 30 and len(paraphrases) == 30  # golden set shape

    origin_by_id = {r["id"]: r for r in origins}
    para_by_origin = {r["paraphrase_of"]: r for r in paraphrases}
    assert set(para_by_origin) == set(origin_by_id)  # every origin has one paraphrase

    # Embed everything in two batch calls (origins + paraphrases).
    vectors = embed_batch([r["query"] for r in origins] + [r["query"] for r in paraphrases])
    origin_vecs = {r["id"]: v for r, v in zip(origins, vectors[: len(origins)], strict=True)}
    para_vecs = {r["id"]: v for r, v in zip(paraphrases, vectors[len(origins):], strict=True)}

    # Seed the cache namespace with the 30 origin rows (one cache entry each).
    store = CacheStore()
    _purge_and_seed(store, origins, origin_vecs)

    sweeps: list[dict] = []
    for t in thresholds:
        true_pos, false_pos, misses = 0, 0, 0
        fp_details: list[str] = []
        for p in paraphrases:
            hit = _lookup(store, para_vecs[p["id"]], SWEEP_NAMESPACE, t)
            if hit is None:
                misses += 1
                continue
            hit_query, score = hit
            expected_origin = origin_by_id[p["paraphrase_of"]]["query"]
            if hit_query == expected_origin:
                true_pos += 1
            else:
                false_pos += 1
                fp_details.append(f"{p['id']} hit {hit_query[:40]!r}@{score:.3f}")
        n = len(paraphrases)
        sweeps.append(
            {
                "threshold": t,
                "hit_rate": true_pos / n,
                "fp_rate": false_pos / n,
                "true_pos": true_pos,
                "false_pos": false_pos,
                "misses": misses,
                "fp_details": fp_details,
            }
        )

    def _row(s: dict) -> str:
        return (
            f"  {s['threshold']:.2f}  hit {s['true_pos']:2d}/30 "
            f"({s['hit_rate']:.0%})  fp {s['false_pos']:2d}/30 "
            f"({s['fp_rate']:.0%})  miss {s['misses']:2d}"
        )

    print(f"threshold sweep over {SWEEP_NAMESPACE} namespace, {settings.embed_model}")
    print(f"{'thresh':7} {'hit':9} {'fp':8} {'miss'}")
    for r in sweeps:
        print(_row(r))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "embed_model": settings.embed_model,
        "namespace": SWEEP_NAMESPACE,
        "n_origins": len(origins),
        "n_paraphrases": len(paraphrases),
        "operating_threshold": settings.cache_sim_threshold,
        "sweep": sweeps,
    }
    (RESULTS_DIR / "sweep.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS_DIR / 'sweep.json'}")


if __name__ == "__main__":
    main()
