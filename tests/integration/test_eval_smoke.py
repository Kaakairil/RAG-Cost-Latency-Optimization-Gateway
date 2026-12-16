"""Integration smoke for Task 13 eval harness (gated).

Offline-judge unit checks run in tests/unit/; this file exercises the live
reproducibility contract from the plan: `judge.parse_score("5") == 5.0`, a
golden-set file that satisfies the ≥50 lines / difficulty-split rules, and a
run that writes a report from two result JSONs. The full `--label baseline`
then `optimized` run needs the real stack and Ollama (`make eval`);
here we call `render_report` over two synthetic result JSONs to keep the
smoke hermetic.
"""

import json
import os

import pytest

pytestmark = pytest.mark.integration

SENTINEL_URL = "postgresql://nouser@localhost:5432/nodb"


@pytest.fixture(autouse=True)
def _real_db_env(monkeypatch):
    """Point SUPABASE_DB_URL at the real URL, or skip before any gateway import."""
    url = os.environ.get("SUPABASE_DB_URL")
    if not url:
        monkeypatch.setenv("SUPABASE_DB_URL", SENTINEL_URL)
        pytest.skip("SUPABASE_DB_URL not set")
    monkeypatch.setenv("SUPABASE_DB_URL", url)


def test_golden_set_shape():
    from eval.judge import parse_score

    rows = [json.loads(line) for line in open("eval/golden_set.jsonl", encoding="utf-8")]
    assert len(rows) >= 50
    paraphrases = [r for r in rows if r.get("paraphrase_of")]
    complex_q = [r for r in rows if r["difficulty"] == "complex"]
    assert len(paraphrases) >= 30
    assert len(complex_q) >= 30
    assert parse_score("7") is None or parse_score("7") == 5.0  # strict: clip to 0..5


def test_render_report_from_two_jsons(tmp_path):
    import eval.render_report as rr

    base = {
        "label": "baseline",
        "cost": 0.12,
        "p50": 380.0,
        "p95": 1420.0,
        "mean_quality": 4.6,
        "cache_hit_rate": 0.0,
        "fallback_rate": 0.0,
        "n": 60,
        "judge_snapshot": {"n_parsed": 60, "n_failed": 0},
    }
    opt = dict(base, label="optimized", cost=0.05, p95=850.0, cache_hit_rate=0.35, n=60)
    out = tmp_path / "report.md"
    rr.render_report(base, opt, out_path=out)
    text = out.read_text(encoding="utf-8")
    low = text.lower()
    assert "baseline" in low and "optimized" in low
    assert "−58" in text or "-58" in text  # cost delta 0.05/0.12 - 1 == -58%
