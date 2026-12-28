# Evaluation

The gateway ships with an evaluation harness that measures cost, latency and
answer quality over a fixed golden set of questions, so every optimization can
be checked against a baseline instead of trusted.

## Baseline and optimized arms

The evaluation runs the same golden questions through two arms. The baseline
arm is the plain pipeline: retrieval plus generation with the router disabled,
so every question goes to the large model, the cache disabled, so nothing is
served from cache, and no fallback. The optimized arm is the full production
path: semantic cache lookup first, then the router choosing the small or the
large model, then the fallback that re-runs a weak small-model answer on the
large model. Because the questions, corpus and models are identical in both
arms, comparing them isolates what the optimization layer (cache, router and
fallback) is worth in cost, latency and quality.

## Reproducing the numbers

To reproduce the evaluation from a clean checkout: copy the example environment
file and fill in the database connection and model names, apply the database
migrations, seed the authored corpus into the eval namespace with the ingest
script, and start the local models. Then run the baseline arm and the optimized
arm with the eval runner. Each arm clears the eval cache at the start of a fresh
run, so cache hits are earned inside the run. When both result files exist, the
harness renders a report comparing them. Generation and judging run at
temperature zero with a fixed seed, so a rerun on the same models gives the same
answers and scores; latency still varies with the machine.

## How the judge scores answers

A judge model scores every generated answer from 0 to 5 against a reference
answer. A simple question asks for one fact that lives in a single corpus chunk,
so a model that retrieved that chunk reproduces the fact faithfully and scores
4 to 5. A low score on a simple question therefore points at a broken chain
rather than a weak model: retrieval or the cache served the wrong chunk, the
router or fallback picked the wrong model, or the reference answer is not
anchored in the corpus, so the judge cannot credit a correct grounded answer.

## Why the judge is excluded from latency

Latency, and especially the p95 tail, measures what a user waits for. The judge
runs after the answer is produced, only to score it for the evaluation. It is a
measurement instrument, not part of the answer path, so including its time in
p50 or p95 would report a delay no user ever feels and would hide the real tail
of the gateway.

## Paraphrased repeat questions

About a third of the golden set are paraphrases of earlier questions, placed
after the question they rephrase. On the optimized arm they are the repeats that
can be answered from the semantic cache, which is what makes the measured cache
hit rate meaningful. Because they use different wording rather than identical
text, a hit on a paraphrase shows the cache matches on meaning (embeddings), not
on exact strings.
