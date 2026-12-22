"""Task 7 (fix 1.3): sweep `router_min_retrieval_score`, evidence-gated.

Do NOT run this until retrieval top_score can actually clear a threshold.
Task 1's embedder verdict (docs/cache.md) measured all-minilm / nomic /
bge-m3 over the golden set and found 57-59 of 60 queries below the 0.75
floor under every embedder — low top_score is a corpus-space property,
not an embedder artifact. So the Task 7 fix is *accept 0.75*, not a lower
default (lowering reproduces the pre-fix 70% fallback / +69% cost).

That makes this script the tool for the recorded upgrade path, not a
thing to run now: migrate `vectors.embedding` to `vector(768)`, re-embed
the corpus with `nomic-embed-text`, then run this sweep and pick the
threshold that minimizes cost while holding fallback rate at or below the
pre-fix baseline. Only that measurement may move `ROUTER_MIN_RETRIEVAL_SCORE`
in `config.py` / `.env.example`.

Each threshold runs the golden set through the real pipeline (retrieve ->
set the threshold override -> `run_eval._run`, i.e. decide + generate).
That is ~6 × one full eval run, so this needs Ollama up and is slow.

Usage:
    python -m eval.router_sweep --thresholds 0.55,0.6,0.65,0.7,0.75,0.8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run_eval  # sibling; eval package has no __init__, use -m

from gateway.config import settings
from gateway.llm.ollama_client import OllamaClient

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "eval_results"
GOLDEN_FILE = ROOT / "eval" / "golden_set.jsonl"

DEFAULT_THRESHOLDS = [0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
PRE_FIX_FALLBACK_BASELINE = 0.70  # pre-fix run: 70% fallback rate (tradeoffs.md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--thresholds",
        default=",".join(str(t) for t in DEFAULT_THRESHOLDS),
        help="comma-separated router_min_retrieval_score values to sweep",
    )
    args = ap.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    assert thresholds, "no thresholds given"

    rows = [json.loads(line) for line in GOLDEN_FILE.open(encoding="utf-8")]
    llm = OllamaClient()
    results = []
    for thresh in thresholds:
        # override the runtime setting; decide() reads it per call (fix 0.2)
        settings.router_min_retrieval_score = thresh
        # fresh=True: cache purged each threshold so hits are earned inside it
        res = run_eval._run(rows, f"sweep-{thresh}", llm, None, {}, fresh=True)
        small = res["route_counts"].get("small", 0)
        large = res["route_counts"].get("large", 0)
        results.append({
            "threshold": thresh,
            "n": res["n"],
            "small_frac": round(small / res["n"], 3) if res["n"] else 0.0,
            "large_frac": round(large / res["n"], 3) if res["n"] else 0.0,
            "fallback_rate": res["fallback_rate"],
            "cost_usd": res["cost"],
            "p95_ms": res["p95"],
            "cache_hits": res["route_counts"].get("cache", 0),
        })
        print(
            f"thresh={thresh:.2f}  small={results[-1]['small_frac']:.0%} "
            f"large={results[-1]['large_frac']:.0%}  fallback="
            f"{results[-1]['fallback_rate']:.0%}  cost=${results[-1]['cost_usd']:.4f} "
            f"p95={results[-1]['p95_ms']:.0f}ms"
        )

    # Keep 0.75 unless a measured value beats it on cost with fallback rate
    # at/below the pre-fix baseline.
    best = min(results, key=lambda r: (r["cost_usd"], r["fallback_rate"]))
    chosen = 0.75 if best["fallback_rate"] > PRE_FIX_FALLBACK_BASELINE else best["threshold"]
    print(f"\nlowest-cost point {best['threshold']:.2f}; keeping {chosen:.2f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"pre_fix_fallback_baseline": PRE_FIX_FALLBACK_BASELINE,
           "chosen_threshold": chosen, "rows": results}
    (RESULTS_DIR / "router_sweep.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS_DIR / 'router_sweep.json'}")


if __name__ == "__main__":
    main()
