# The Router

The router decides, for every question that misses the cache, which model should
answer it. Its goal is to spend tokens only where they are needed.

## Two tiers

There are two local models available: a small one for simple questions and a
large one for complex questions. Simple questions, like a factual lookup or a
short procedural step, get the small model. Complex questions, which need
reasoning or synthesis across several pieces of context, get the large model.
The small model is cheaper and faster; the large model is slower and smarter.

## The complexity heuristic

The router does not use a paid classifier to judge complexity. It uses a small
weighted heuristic over the question: length, the presence of question words, the
number of numeric constraints, and a few other cheap signals. Each signal adds a
small weight and the total is compared to a threshold. The output is binary:
simple or complex.

## Route selection

When the heuristic judges a question simple, the router assigns the small model.
When it judges it complex, the router assigns the large model. In both cases the
chosen model is added to the latency budget and the cost ledger, so the metrics
endpoint can report how often each tier was used.

## The confidence floor

The router also exposes a confidence value for cache matches. If a nearest cache
match is close but not close enough to be trusted as a hit, the answer is
recorded as weak and the request is passed to a model anyway. If the match is
far away, the request goes straight to the model without pretending the cache
helped. The confidence floor decides the boundary between those cases.
