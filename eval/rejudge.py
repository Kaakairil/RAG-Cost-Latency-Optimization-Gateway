"""One-shot: re-judge stored answers in a checkpoint, write scores back.

Salvage path after a lost-score resume: answers in the .part are valid but
scores were wiped. Re-scores from stored answers only, no regeneration.

ponytail: this exists because `run_eval._run` only re-judges rows with
`failed:True`; a row that is `failed:False` but `score:None` is never
re-queued, so a run killed mid-batch-judge stays stuck at the completeness
gate. If resume ever re-judges unscored rows with stored answers, delete
this script and remove the ponytail note.

Usage: python eval/rejudge.py <label>
"""
import json
import sys

from eval.judge import judge_answer
from eval.run_eval import RESULTS_DIR, _checkpoint_path, _write_checkpoint
from gateway.config import settings
from gateway.llm.ollama_client import OllamaClient


def main() -> None:
    label = sys.argv[1]
    path = _checkpoint_path(label)
    done = json.loads(path.read_text(encoding="utf-8"))
    llm = OllamaClient()
    todo = [rid for rid, rec in done.items() if rec.get("score") is None]
    print(f"[rejudge {label}] {len(todo)} unscored of {len(done)}")
    for rid in todo:
        rec = done[rid]
        score, raw = judge_answer(
            rec["query"], rec["reference_answer"], rec["answer"], llm
        )
        rec["score"] = score
        _write_checkpoint(label, done)
        print(f"  {rid}: score={score}")
    print(f"done; scored now {sum(1 for v in done.values() if v.get('score') is not None)}")


if __name__ == "__main__":
    main()
