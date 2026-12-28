# The Semantic Cache

The semantic cache is the first and biggest lever for cutting cost and latency.
Its idea is simple: most support questions are repeats, phrased slightly
differently. If the gateway can recognize a repeat, it never pays for a model
generation at all.

## How a cache hit works

When a question arrives, the embedder turns it into a vector. The cache store
searches cached answers for the nearest vector using cosine distance. If the
closest distance is below the similarity threshold, the question is considered a
cache hit. The stored answer is returned, almost instantly and at almost zero
cost.

## The similarity threshold

The threshold is a number between zero and one that decides how similar two
questions must be before a hit is accepted. A high threshold means only near
duplicates are served from cache. A low threshold means looser paraphrases are
also served. The gateway keeps the threshold configurable so it can be tuned by
measuring answer quality on the golden set.

## The cache key

The cache keys on the embedding of the question, not on the exact question text.
That is what makes it semantic rather than lexical. Two questions that use none
of the same words can still hit the same cache entry if their embeddings are
close enough.

## What gets stored

After a model answers a question, the gateway stores the question, the answer,
the embedding, the model name, and a timestamp in one cache row. The row is
idempotent: the same question embedding does not create a second entry.

## Choosing the threshold

Pick the threshold by measurement, not by feel. A threshold sweep seeds the
golden questions into a scratch namespace and, for each candidate value, counts
how many paraphrases hit their own original (useful hits) and how many hit a
different question (false positives). A false positive is the worst outcome:
a wrong answer served confidently at zero cost. Keep the threshold inside the
range where false positives stay at zero, and only lower it while the extra
hits are worth the risk. The default of 0.92 sits deep inside the false-positive
free range, so it trades some missed paraphrases for never serving a wrong match.
