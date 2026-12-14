# Deployment

The gateway ships as a set of services that run together with a single command.
Everything is free and local.

## The stack

The deployment has four parts: the FastAPI gateway, Postgres with pgvector,
Ollama serving the models, and a Streamlit dashboard for watching metrics. The
gateway, the database, and Ollama are wired together with environment
configuration, and they all come up through Docker Compose.

## Configuration

All configuration lives in environment variables. The gateway reads its
settings from a dotenv file that is never committed to version control: the
database URL, the Supabase project URL and keys, the embedding model name, and
the cache similarity threshold. The settings module fails fast at startup if a
required variable is missing, instead of failing later with a confusing error.

## Health check

The gateway exposes a health endpoint that reports whether the application, the
database connection, and the vector extension are all healthy. A deployment is
only considered ready when all three respond, so the health endpoint is the
first thing to check when something seems wrong.

## Running

Starting the stack is one command: Compose brings up the services, a script
runs the ingest to build the corpus, and a script runs the golden evaluation.
Everything is reproducible because the same commands, same corpus, and same
models are used every time.
