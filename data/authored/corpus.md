# The Corpus and Ingestion

Answers come from somewhere. The corpus is the source of knowledge the gateway
can retrieve from and it is built in advance by the ingest script.

## Two corpora

There are two corpus sources. The first is a fixed subset of the FastAPI
official documentation, fetched as raw markdown and chunked. The second is a set
of authored help-center pages written specifically for this gateway, stored as
markdown files in the data folder. Both are cut into chunks of roughly five
hundred tokens, which is about two thousand characters.

## How chunking works

The ingest script splits each markdown page on its headings, then splits long
sections into paragraphs. Every chunk keeps the text of its nearest heading as a
prefix, so each chunk is self-contained even when a long section is cut into
several pieces. A chunk is a heading plus body text, and nothing is lost between
boundaries.

## Embedding and storing

Each chunk is turned into a vector by the embedding model and stored as a row in
the corpus table with its source and its content hash. The gateway later
retrieves the nearest corpus chunks to a question and passes them to the
answering model as context.

## Idempotency

Ingestion can be run again and again. Every chunk carries a hash of its text,
and the ingest script skips any chunk whose hash already exists in the corpus.
A repeated run ingests nothing new and reports how many chunks were skipped.
