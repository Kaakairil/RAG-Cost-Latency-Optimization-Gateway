# Example Questions

This page collects the kinds of questions the gateway is meant to answer well.
The golden evaluation uses questions of this shape to measure answer quality.

## Cache-friendly repeats

The easiest questions are repeats. What is the semantic cache, plus What does
the semantic cache do, plus Can you tell me about the semantic cache are three
wordings of one question. The first is answered by a model and cached, the
other two should be served from the cache as near-duplicates. These repeats make
up about a third of the golden set and they exist to prove the hit rate.

## Simple lookups

A simple question asks for one fact that lives in one chunk of the corpus. What
embedding model does the gateway use, or what dimension are the vectors, or what
is the small model called. A small model should answer each one in a sentence
or two, and the answer must be traceable to a specific corpus chunk.

## Complex synthesis

A complex question requires joining facts from several pages. How does the
router decide between models and why does that cut cost, or what happens on a
weak cache match and how is that recorded. These questions need the retrieved
chunks from multiple sources, so the large model is the right tier and the judge
scores them for coverage as well as correctness.

## How answers are judged

Each golden answer is scored by a judge model on correctness and completeness.
The judge works from the question, the retrieved context, and the generated
answer, and emits a numeric score. The evaluation summarizes all scores into a
mean quality figure so the whole gateway, cache, router, and models together,
can be measured and tuned.
