# Fallback and the Confidence Floor

Every decision in the gateway carries a confidence. The confidence floor is the
rule that decides when a decision is too weak to act on.

## When the cache is too weak

A similarity search always returns a nearest match, even when the question has
nothing to do with anything cached. The confidence floor stops the gateway from
serving a useless match. If the nearest match's confidence is below the floor,
the match is ignored and the question is answered from scratch by a model.

## Terse answers

When the router chooses the small model or when context is thin, the answer is
generated in a terse style: short, direct, and without padding. The style is
recorded on the answer so the quality judge can tell a deliberately short
answer from a bad one.

## Weak matches

A match that clears the floor but does not clear the full hit threshold is
marked weak. Weak matches are still answered by a model, but the system records
that the retrieved context was only partially relevant, which feeds the quality
metrics.

## Strictness

The strictness of the floor is configurable. A strict floor answers more things
from a model but avoids wrong cached answers. A lenient floor serves the cache
more often but risks lower quality. The golden set evaluation measures quality
at several floors so the best setting can be chosen with data instead of
guessing.
