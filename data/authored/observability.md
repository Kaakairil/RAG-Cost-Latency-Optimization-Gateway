# Observability and Metrics

The gateway logs every request so cost and latency can be measured, compared,
and improved. Without this bookkeeping, none of the optimizations would be
provable.

## What is logged

Every ask request writes one row to the metrics table. The row records which
path the request took: cache hit, small model, or large model. It records the
model that generated the answer, the number of prompt and completion tokens, and
the total latency in milliseconds. It also records the namespace so traffic can
be separated.

## The metrics endpoint

The metrics endpoint rolls up the recent window. For each path it reports the
count, the p50, p95, and mean latency, and the total tokens spent. The p50 is
the median latency, the p95 is the latency that ninety five percent of requests
finish under, and the mean is the arithmetic average. Reporting all three shows
both typical behavior and tail behavior.

## Model distribution

The same endpoint reports how often each model was chosen, so you can see at a
glance whether the router is sending most traffic to the cheap tier. A healthy
gateway serves the majority of requests from the cache, most of the rest from
the small model, and only the hardest questions from the large model.

## The window

Metrics are computed over a moving window of recent requests, not over all time.
A short window reacts quickly to changes; a longer window smooths out noise. The
window length is configurable and defaults to a few minutes.
