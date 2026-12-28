# Admin and Cache Invalidation

Sometimes the gateway must forget what it knows. The admin surface provides that
control.

## The invalidate endpoint

The admin endpoint accepts a cache invalidation request for a namespace. It
deletes every semantic cache entry in that namespace from Postgres. Clearing the
cache forces the next identical questions to be answered by a model and re-learned,
which is useful after a data change, a model change, or when bad answers have
been stored.

## How deletion works

Deletion is scoped by both the kind and the namespace, never by the phrase in the
question. The operation is a single delete statement followed by a commit, and it
returns the number of rows removed so a caller can confirm the scope of what was
cleared.

## When to invalidate

Invalidate after publishing new knowledge that contradicts the cache, after
switching embedding models, or during testing when a clean start is needed. The
semantic cache rebuilds itself automatically as new questions arrive, so
invalidating never requires manual re-seeding of answers.

## Admin safety

The admin surface performs destructive work, so it is kept separate from the
ask and metrics surfaces and its operation is explicit. A full namespace
invalidation is intentional and auditable through the recorded row count.

## Admin token

The invalidate endpoint requires a shared secret. The caller sends it in the
X-Admin-Token header, and it must match the ADMIN_TOKEN setting. A missing or
wrong token is rejected with 401, and if no token is configured at all the
endpoint refuses with 503 rather than running unprotected.
