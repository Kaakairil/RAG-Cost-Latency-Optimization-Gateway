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
is enforced by the LLM client's own httpx timeout.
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


def _run(rows, label: str, llm, subset: int | None) -> dict:
    ns = settings.eval_namespace
    store = CacheStore()
    db = SessionLocal()
    try:
        store.purge_namespace(CachePolicy.CACHE_KIND, ns, db)  # cache-only reset
    finally:
        db.close()

    samples = rows[:subset] if subset else rows
    latencies: list[float] = []
    costs: list[float] = []
    route_counts: dict[str, int] = {}
    answers: list[str] = []
    takeaways = []
    fallbacks = 0
    failures = 0
    input_tok = 0
    output_tok = 0

    for row in samples:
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
                input_tok += res.output.input_tokens
                output_tok += res.output.output_tokens
            else:
                out = routes_ask(row["query"], llm, db, namespace=ns, user_id="eval")
                answer = out["answer"]
                meta = out["meta"]
                price = meta["cost_usd"]
                route = meta["route"]
                fell_back = meta["fallback"]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"  {row['id']}: FAILED in {elapsed_ms/1000:.1f}s: {exc!r}")
            failures += 1
            answer = "<no answer>"
            price = 0.0
            route = "failed"
            fell_back = False
        finally:
            db.close()

        latencies.append(FAILED_LATENCY_MS if route == "failed" else elapsed_ms)
        costs.append(price)
        fallbacks += 1 if fell_back else 0
        route_counts[route] = route_counts.get(route, 0) + 1
        answers.append(answer)
        takeaways.append((row["query"], row["reference_answer"]))

    # Judge in batch, one LLM load for the whole run, so model-load for the
    # judge (always the large model) does not thrash against the query models
    # on every row. Judge is a measurement instrument — excluded from p95.
    t_j = time.perf_counter()
    qualities = [s for s, _ in (judge_answer(q, r, a, llm) for (q, r), a in zip(takeaways, answers)) if s is not None]
    print(f"  judged {len(answers)} in {time.perf_counter()-t_j:.1f}s")

    n = len(samples)
    return {
        "label": label,
        "n": n,
        "cost": sum(costs),
        "p50": _percentile(latencies, 0.50),
        "p95": _percentile(latencies, 0.95),
        "mean_quality": (sum(qualities) / len(qualities)) if qualities else 0.0,
        "cache_hit_rate": route_counts.get("cache", 0) / n if n else 0.0,
        "fallback_rate": fallbacks / n if n else 0.0,
        "failures": failures,
        "route_counts": route_counts,
        "judge_snapshot": {"n_scored": len(qualities), "n_failed": n - len(qualities)},
        "input_tokens": input_tok,
        "output_tokens": output_tok,
    }


def _maybe_render_report() -> None:
    """After both baseline.json and optimized.json exist, render report.md."""
    base_path = RESULTS_DIR / "baseline.json"
    opt_path = RESULTS_DIR / "optimized.json"
    if not (base_path.exists() and opt_path.exists()):
        return
    base = json.loads(base_path.read_text(encoding="utf-8"))
    opt = json.loads(opt_path.read_text(encoding="utf-8"))
    render_report(base, opt, RESULTS_DIR / "report.md")


def _record_run(label: str, result: dict, db) -> None:
    db.add(
        EvalRun(
            run_name=label,
            model_strategy=label,
            total_queries=result["n"],
            total_input_tokens=result["input_tokens"],
            total_output_tokens=result["output_tokens"],
            total_cost_usd=result["cost"],
            avg_latency_ms=result["p50"],
            router_decisions=result["route_counts"] if label == "optimized" else None,
            fallback_applied_count=round(result["fallback_rate"] * result["n"]),
        )
    )
    db.commit()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="optimized", choices=("baseline", "optimized"))
    ap.add_argument("--subset", type=int, default=None, help="only the first N golden queries")
    args = ap.parse_args()

    rows = [json.loads(line) for line in GOLDEN_FILE.open(encoding="utf-8")]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    n = len(rows[: args.subset] if args.subset else rows)
    print(f"[{args.label}] {n} queries, ns={settings.eval_namespace}")

    llm = OllamaClient()
    result = _run(rows, args.label, llm, args.subset)

    (RESULTS_DIR / f"{args.label}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    db = SessionLocal()
    try:
        _record_run(args.label, result, db)
    finally:
        db.close()
    _maybe_render_report()
    print(f"wrote {RESULTS_DIR / (args.label + '.json')}")


if __name__ == "__main__":
    main()
