"""Unit tests for the Task 12 ingest chunker (no DB, no Ollama, no network)."""

from ingest.ingest import _CHUNK_CHARS, _chunk_text


def test_heading_and_body_pairs():
    out = _chunk_text("# Hello\n\nWorld is a place.\n\n## More\n\nDetails here.")
    assert out and len(out) >= 2
    assert all(isinstance(h, str) and isinstance(t, str) for h, t in out)


def test_long_paragraph_truncated_under_cap():
    long = "# H\n\n" + "x" * 5000
    out = _chunk_text(long)
    assert len(out) >= 3
    assert all(len(t) <= _CHUNK_CHARS + 5 for _, t in out)


def test_heading_prefix_repeated_on_each_chunk():
    long = "# H\n\n" + "y" * 5000
    out = _chunk_text(long)
    assert all(h == "H" for h, _ in out)


def test_no_heading_yields_empty_string():
    out = _chunk_text("plain body text only")
    assert out == [("", "plain body text only")]


def test_heading_only_chunk():
    assert _chunk_text("# Just a heading\n\nbody")[0][0] == "Just a heading"
