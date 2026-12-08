-- 0001_init: initial schema for RAG Cost & Latency Optimization Gateway
-- Tables: public.requests (PRD §8.1), public.cache_entries (PRD §8.2, without embedding_ref),
-- public.vectors (single table with kind discriminator; cache rows FK to cache_entries).
-- RLS intentionally left OFF (service-role access only, MVP).

create extension if not exists vector;

create table public.requests (
  id                uuid primary key default gen_random_uuid(),
  query             text        not null,
  query_embedding_id text,
  route             text        not null check (route in ('cache','small','large')),
  fallback          boolean     not null default false,
  cache_hit         boolean     not null default false,
  cache_similarity  real,
  model             text        not null,
  input_tokens      integer     not null default 0,
  output_tokens     integer     not null default 0,
  cost_usd          numeric(10,6) not null default 0,
  latency_ms        integer     not null,
  retrieval_ms      integer,
  generation_ms     integer,
  answer            text,
  user_id           text,
  namespace         text        not null default 'default',
  created_at        timestamptz not null default now()
);

create index idx_requests_created_at on public.requests (created_at desc);
create index idx_requests_route      on public.requests (route);
create index idx_requests_namespace  on public.requests (namespace, created_at desc);

create table public.cache_entries (
  id             uuid primary key default gen_random_uuid(),
  query          text        not null,
  answer         text        not null,
  namespace      text        not null default 'default',
  created_at     timestamptz not null default now(),
  expires_at     timestamptz not null,
  hit_count      integer     not null default 0
);

create index idx_cache_ns_expires on public.cache_entries (namespace, expires_at);

create table public.vectors (
  id         uuid primary key default gen_random_uuid(),
  kind       text not null check (kind in ('corpus','cache')),
  chunk_text text not null,
  metadata   jsonb not null default '{}',
  embedding  vector(384) not null,
  entry_id   uuid references public.cache_entries(id) on delete cascade,
  namespace  text not null default 'default',
  created_at timestamptz not null default now()
);

create index idx_vectors_embedding on public.vectors using ivfflat (embedding vector_cosine_ops) with (lists = 100);
create index idx_vectors_kind on public.vectors (kind);
