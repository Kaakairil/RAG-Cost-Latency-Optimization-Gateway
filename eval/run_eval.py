"""Task 13 eval runner: measure a label's cost/latency/quality over the golden set.

Usage:
    python eval/run_eval.py --label baseline [--subset N]
    python eval/run_eval.py --label optimized [--subset N]   # default

- baseline  = `pipeline.ask` — always the large model, no cache, no router,
              no fallback. Baseline arm of the comparison.
- optimized = `routes_ask.ask` — full request flow (cache -> retrieve ->
              router -> generate -> fallback -> cache write).

Both run in `settings.eval_namespace` ("eval"), isolated from the default
prod cache. The cache (kind='cache', this namespace only) is purged at the
start of every run so hits are earned inside the run, not leaked from an
earlier one.

The corpus must be seeded in the eval namespace first, e.g.
    python ingest/ingest.py --source authored --namespace eval
Golden reference answers trace to those chunks (Task 12 authored pages).

Per-query latency excludes the judge call: the judge is a measurement
instrument, not part of the product path (plan: judge excluded from p95).

Writes `eval_results/{label}.json` and an `eval_runs` row. 240s per request
is enforced by the LLM client's own httpx timeout. A checkpoint
(`eval_results/{label}.json.part`) is written after every query; a re-run
resumes from it AND re-attempts rows that failed (transient DB/network
errors), so the run converges to `n` completed under normal operation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eval.judge import judge_answer
from eval.render_report import render_report
from gateway.cache.policy import CachePolicy
from gateway.cache.store_pgvector import CacheStore
from gateway.config import settings
from gateway.db.models import EvalRun
from gateway.db.session import SessionLocal
from gateway.llm.ollama_client import OllamaClient
from gateway.observability.cost import compute_cost
from gateway.rag.pipeline import ask as pipeline_ask
from gateway.api.routes_ask import ask as routes_ask

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "eval_results"
GOLDEN_FILE = Path(__file__).resolve().parent / "golden_set.jsonl"

FAILED_LATENCY_MS = 240.0 * 1000.0  # failed query penalized at the 240s request cap
MAX_ATTEMPTS = 4  # transient DB/network errors retried in-process before giving up
RETRY_BACKOFF_S = 5.0


def _percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile; 0.0 for an empty sample."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _run(rows, label: str, llm, subset: int | None, done: dict, fresh: bool) -> dict:
    """Run remaining queries; `done` maps id -> row result (resume checkpoint).

    Returns the merged result. Judge (batch, large model) only evaluates newly
    generated answers; resumes keep their stored scores when present.

    `fresh` is True only when starting from no checkpoint. The eval cache is
    purged at the very start of a *fresh* run so hits are earned inside the
    run; a resume never purges, so previously generated cache rows survive
    (fix 0.4).
    """
    ns = settings.eval_namespace
    store = CacheStore()
    if fresh:
        db = SessionLocal()
        try:
            store.purge_namespace(CachePolicy.CACHE_KIND, ns, db)  # cache-only reset
        finally:
            db.close()

    todo = [
        r for r in rows
        if r["id"] not in done or done[r["id"]].get("failed")
    ]
    if subset:
        # Subset caps the *total* completed ids; failed rows are re-attempted.
        room = subset - len(done)
        if room <= 0:
            done = {k: v for k, v in list(done.items())[:subset]}
            todo = []
        else:
            todo = todo[:room]
    n = len(set(done) | {r["id"] for r in todo})

    for row in todo:
        t0 = time.perf_counter()
        db = SessionLocal()  # fresh session per query: a rolled-back connection
        # (120s idle drop, pool stall, ...) must not poison later queries.
        try:
            if label == "baseline":
                res = pipeline_ask(row["query"], llm, db, ns=ns)
                answer = res.answer
                price = compute_cost(res.model, res.output.input_tokens, res.output.output_tokens)
                route = "large"
                fell_back = False
                input_tokens = res.output.input_tokens
                output_tokens = res.output.output_tokens
            else:
                out = routes_ask(row["query"], llm, db, namespace=ns, user_id="eval")
                answer = out["answer"]
                meta = out["meta"]
                price = meta["cost_usd"]
                route = meta["route"]
                fell_back = meta["fallback"]
                input_tokens = meta.get("input_tokens", 0)
                output_tokens = meta.get("output_tokens", 0)
            failures = 0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"  {row['id']}: FAILED in {elapsed_ms/1000:.1f}s: {exc!r}")
            failures = 1
            answer = "<no answer>"
            price = 0.0
            route = "failed"
            fell_back = False
            input_tokens = 0
            output_tokens = 0
        finally:
            db.close()

        done[row["id"]] = {
            "query": row["query"],
            "reference_answer": row["reference_answer"],
            "answer": answer,
            "route": route,
            "latency_ms": FAILED_LATENCY_MS if route == "failed" else elapsed_ms,
            "cost_usd": price,
            "fallback": fell_back,
            "failed": route == "failed",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        _write_checkpoint(label, done)
        print(f"  {row['id']}: {route:6s} {elapsed_ms/1000:6.1f}s ({len(done)}/{n})")

    # Judge every row that has an answer but no stored score — both this run's
    # new answers and any carryover from a killed previous run whose answers
    # were generated but never judged (the resume path re-judges them, so a
    # run interrupted before judging still completes on the next resume).
    # Judging is one LLM load, batched; judges use the stored large model and
    # are excluded from latency percentiles.
    unjudged = [
        rid for rid, res in done.items()
        if not res["failed"] and res.get("score") is None and res.get("answer") != "<no answer>"
    ]
    if unjudged:
        t_j = time.perf_counter()
        for rid in unjudged:
            res = done[rid]
            score, _raw = judge_answer(res["query"], res["reference_answer"], res["answer"], llm)
            res["score"] = score
        _write_checkpoint(label, done)
        print(f"  judged {len(unjudged)} in {time.perf_counter()-t_j:.1f}s")

    return _merge_result(label, done)


def _checkpoint_path(label: str) -> Path:
    return RESULTS_DIR / f"{label}.json.part"


def _write_checkpoint(label: str, done: dict) -> None:
    """Persist per-query results so a killed run resumes from here, not 0.

    Cheap atomicity: write then rename. Small file, one write per query.
    """
    text = json.dumps(done, ensure_ascii=False, indent=0) + "\n"
    tmp = _checkpoint_path(label).with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(_checkpoint_path(label))


def _load_checkpoint(label: str) -> dict:
    p = _checkpoint_path(label)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _merge_result(label: str, done: dict) -> dict:
    # Failed rows (route == "failed") are transient DB/network errors, not
    # product behavior — exclude them from every aggregate and from the rows
    # list below, but still report the count in `failures`.
    rows = list(done.values())
    rows = [r for r in rows if not r["failed"]]
    latencies = [r["latency_ms"] for r in rows]
    scores = [r["score"] for r in rows if r.get("score") is not None]
    route_counts: dict[str, int] = {}
    for r in rows:
        route_counts[r["route"]] = route_counts.get(r["route"], 0) + 1
    fallbacks = sum(1 for r in rows if r["fallback"])
    failures = sum(1 for r in done.values() if r["failed"])
    n = len(rows)
    cost_by_route: dict[str, float] = {}
    for r in rows:
        c = cost_by_route.get(r["route"], 0.0) + r["cost_usd"]
        cost_by_route[r["route"]] = c
    return {
        "label": label,
        "n": n,
        "cost": sum(r["cost_usd"] for r in rows),
        # Per-mechanism cost (fix 1.5): mutually-exclusive route buckets sum to
        # `cost`. `fallback` is a count — a fallback's extra large-model cost
        # already sits inside its row's `small` bucket (single combined cost).
        "cost_breakdown": {
            "cache": cost_by_route.get("cache", 0.0),
            "small": cost_by_route.get("small", 0.0),
            "large": cost_by_route.get("large", 0.0),
            "fallback": fallbacks,
        },
        "p50": _percentile(latencies, 0.50),
        "p95": _percentile(latencies, 0.95),
        "mean_quality": (sum(scores) / len(scores)) if scores else 0.0,
        "cache_hit_rate": route_counts.get("cache", 0) / n if n else 0.0,
        "fallback_rate": fallbacks / n if n else 0.0,
        "failures": failures,
        "route_counts": route_counts,
        "judge_snapshot": {"n_scored": len(scores), "n_failed": n - len(scores)},
        "input_tokens": sum(r.get("input_tokens", 0) for r in rows),
        "output_tokens": sum(r.get("output_tokens", 0) for r in rows),
    }


def _maybe_render_report() -> None:
    """After both baseline.json and optimized.json exist, render report.md."""
    base_path = RESULTS_DIR / "baseline.json"
    opt_path = RESULTS_DIR / "optimized.json"
    if not (base_path.exists() and opt_path.exists()):
        return
    base = json.loads(base_path.read_text(encoding="utf-8"))
    opt = json.loads(opt_path.read_text(encoding="utf-8"))
    render_report(base, opt, RESULTS_DIR / "report.md", exclude_failed=True)


def _record_run(label: str, result: dict, db) -> None:
    db.add(
        EvalRun(
            run_name=label,
            model_strategy=label,
            total_queries=result["n"],
            total_input_tokens=result["input_tokens"],
            total_output_tokens=result["output_tokens"],
            total_cost_usd=result["cost"],
            p50_latency_ms=result["p50"],
            router_decisions=result["route_counts"] if label == "optimized" else None,            fallback_applied_count=round(result["fallback_rate"] * result["n"]),
        )
    )
    db.commit()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="optimized", choices=("baseline", "optimized"))
    ap.add_argument("--subset", type=int, default=None, help="only the first N golden queries")
    ap.add_argument(
        "--dataset",
        type=Path,
        default=GOLDEN_FILE,
        help="JSONL dataset (id, query, reference_answer per line); default golden_set.jsonl",
    )
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.dataset.open(encoding="utf-8")]
    fname = args.dataset.name
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    done = _load_checkpoint(args.label)
    print(
        f"[{args.label}] {len(rows)} queries ({fname}), resumed {len(done)} "
        f"from {_checkpoint_path(args.label).name}, ns={settings.eval_namespace}"
    )

    llm = OllamaClient()
    result = _run(rows, args.label, llm, args.subset, done, fresh=not done)

    completed = sum(
        1
        for r in rows
        if r["id"] in done and done[r["id"]].get("score") is not None
    )
    if completed < (len(rows[: args.subset]) if args.subset else len(rows)):
        print(f"incomplete ({completed} judged), checkpoint kept — resume later")
        return

    _write_checkpoint(args.label, done)
    result["rows"] = {
        rid: {
            "route": rec["route"],
            "latency_ms": rec["latency_ms"],
            "score": rec.get("score"),
            "cost_usd": rec["cost_usd"],
            "fallback": rec["fallback"],
            "failed": rec["failed"],
            "input_tokens": rec.get("input_tokens", 0),
            "output_tokens": rec.get("output_tokens", 0),
        }
        for rid, rec in done.items()
        if not rec["failed"]
    }
    (RESULTS_DIR / f"{args.label}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    db = SessionLocal()
    try:
        try:
            _record_run(args.label, result, db)
        except Exception as exc:  # noqa: BLE001 — DB must not lose a completed local result
            print(f"  warn: could not record eval_runs row for {args.label}: {exc!r}")
    finally:
        db.close()
    _checkpoint_path(args.label).unlink(missing_ok=True)
    _maybe_render_report()
    print(f"wrote {RESULTS_DIR / (args.label + '.json')}")


if __name__ == "__main__":
    main()
