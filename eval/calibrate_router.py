"""Offline router calibration: pick ROUTER_MIN_RETRIEVAL_SCORE from measured data.

One small-model pass + one judge call per golden query, joined with the
baseline arm's per-query large-model results, then every candidate threshold
is *replayed* through the real `decide` / `confidence` / `should_fallback`.

Why offline instead of `router_sweep.py`: the sweep re-runs the full pipeline
per threshold (~6 full evals, each dominated by the CPU large model). Every
input that decides a route — retrieval top_score, query length, complex hints,
the small answer's fallback confidence — is deterministic (temperature 0,
fixed seed), so one pass per model replays any threshold exactly. What the
replay does NOT model is the semantic cache (threshold-independent; measured
by the real optimized arm afterwards).

Replay per query, for threshold T:
- `decide(...) == "large"`        -> baseline row's score / latency / cost
- small, confidence >= floor      -> small pass score / latency / cost
- small, confidence <  floor      -> fallback: large score, small + large
                                     latency, small + large cost

Prerequisite: `eval_results/baseline.json` produced by the *current* code
(`python -m eval.run_eval --label baseline`), so large-model answers use the
same prompt as the small pass.

Usage:
    python -m eval.calibrate_router [--thresholds 0.4,0.45,...] [--max-quality-drop 0.1]

Writes `eval_results/router_calibration.json` (checkpoint: `.json.part`, resumable).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from eval.judge import judge_answer

from gateway.cache.embedder import embed
from gateway.config import settings
from gateway.db.session import SessionLocal
from gateway.llm.ollama_client import OllamaClient
from gateway.observability.cost import compute_cost
from gateway.rag.generator import generate
from gateway.rag.retriever import retrieve
from gateway.router.fallback import confidence, should_fallback
from gateway.router.heuristic import decide

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "eval_results"
GOLDEN_FILE = Path(__file__).resolve().parent / "golden_set.jsonl"
OUT = RESULTS_DIR / "router_calibration.json"
PART = RESULTS_DIR / "router_calibration.json.part"

DEFAULT_THRESHOLDS = [0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 1.01]


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _small_pass(rows: list[dict], done: dict, llm) -> None:
    """Generate + judge the small model on every golden query (resumable)."""
    model = settings.llm_small_model
    for row in rows:
        rec = done.get(row["id"])
        if rec is None:
            t0 = time.perf_counter()
            db = SessionLocal()
            try:
                vec = embed(row["query"])
                chunks, top = retrieve(
                    vec, db, k=settings.retrieval_top_k, ns=settings.eval_namespace
                )
            finally:
                db.close()
            out = generate(llm, row["query"], "\n\n".join(chunks), model)
            rec = {
                "top_score": top,
                "answer": out.text,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "cost_usd": compute_cost(model, out.input_tokens, out.output_tokens),
                "output_tokens": out.output_tokens,
                "score": None,
            }
            done[row["id"]] = rec
            PART.write_text(json.dumps(done, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  {row['id']}: top={top:.3f} {rec['latency_ms'] / 1000:5.1f}s "
                  f"out={out.output_tokens}")
    for row in rows:  # judge after generating, so one model swap instead of 60
        rec = done[row["id"]]
        if rec["score"] is None:
            rec["score"], _raw = judge_answer(
                row["query"], row["reference_answer"], rec["answer"], llm
            )
            PART.write_text(json.dumps(done, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  {row['id']}: small score={rec['score']}")


def _replay(rows: list[dict], small: dict, large: dict, threshold: float) -> dict:
    scores, lats, cost = [], [], 0.0
    n_small = n_fallback = 0
    for row in rows:
        s, b = small[row["id"]], large[row["id"]]
        route = decide(
            row["query"],
            s["top_score"],
            len(row["query"].split()),
            min_retrieval_score=threshold,
            max_tokens_small=settings.router_max_tokens_small,
        )
        if route == "large":
            scores.append(b["score"])
            lats.append(b["latency_ms"])
            cost += b["cost_usd"]
            continue
        n_small += 1
        conf = confidence(s["answer"], s["top_score"])
        if should_fallback(conf, settings.fallback_confidence_threshold):
            n_fallback += 1
            scores.append(b["score"])
            lats.append(s["latency_ms"] + b["latency_ms"])
            cost += s["cost_usd"] + b["cost_usd"]
        else:
            scores.append(s["score"])
            lats.append(s["latency_ms"])
            cost += s["cost_usd"]
    return {
        "threshold": threshold,
        "n": len(rows),
        "routed_small": n_small,
        "fallbacks": n_fallback,
        "mean_quality": statistics.mean(scores),
        "cost": cost,
        "p50": _percentile(lats, 0.5),
        "p95": _percentile(lats, 0.95),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    ap.add_argument(
        "--max-quality-drop",
        type=float,
        default=0.1,
        help="largest acceptable mean-quality drop vs all-large (0-5 judge scale)",
    )
    args = ap.parse_args()

    base_path = RESULTS_DIR / "baseline.json"
    if not base_path.exists():
        raise SystemExit("eval_results/baseline.json missing — run the baseline arm first")
    large = json.loads(base_path.read_text(encoding="utf-8"))["rows"]

    rows = [json.loads(line) for line in GOLDEN_FILE.open(encoding="utf-8")]
    rows = [r for r in rows if r["id"] in large]  # baseline failures can't be replayed
    done = json.loads(PART.read_text(encoding="utf-8")) if PART.exists() else {}
    print(f"[calibrate] {len(rows)} queries, small={settings.llm_small_model}, "
          f"resumed {len(done)}")

    _small_pass(rows, done, OllamaClient())

    thresholds = [float(t) for t in args.thresholds.split(",")]
    table = [_replay(rows, done, large, t) for t in thresholds]
    all_large = statistics.mean(large[r["id"]]["score"] for r in rows)
    floor = all_large - args.max_quality_drop
    ok = [t for t in table if t["mean_quality"] >= floor]
    best = min(ok, key=lambda t: t["cost"]) if ok else None

    print(f"\nall-large quality {all_large:.3f}; floor {floor:.3f}")
    print(f"{'T':>5} {'small':>5} {'fb':>3} {'quality':>7} {'cost':>9} {'p50 s':>6} {'p95 s':>6}")
    for t in table:
        mark = " <-" if best is t else ""
        print(f"{t['threshold']:5.2f} {t['routed_small']:5d} {t['fallbacks']:3d} "
              f"{t['mean_quality']:7.3f} {t['cost']:9.6f} {t['p50'] / 1000:6.1f} "
              f"{t['p95'] / 1000:6.1f}{mark}")

    OUT.write_text(
        json.dumps(
            {
                "small_model": settings.llm_small_model,
                "large_model": settings.llm_large_model,
                "all_large_quality": all_large,
                "max_quality_drop": args.max_quality_drop,
                "recommended_threshold": best["threshold"] if best else None,
                "table": table,
                "small_pass": done,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
