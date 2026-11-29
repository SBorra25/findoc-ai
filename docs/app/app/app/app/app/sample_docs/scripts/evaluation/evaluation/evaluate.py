"""
Evaluation — FinDoc AI

Runs the golden set: a fixed list of questions with known-correct
answers, taken from the sample annual report. Every case must pass.
If a case that passed before fails after a code change, that is a
regression — the change broke something that was working.

One case is a question whose answer is NOT in the document; the
system must refuse it rather than hallucinate an answer.

Run from the project root:
    python evaluation/evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingest import ingest_file
from app.vector_store import VectorStore
from app.rag import answer

REFUSAL = "I don't have that in the documents provided."


def main():
    root = Path(__file__).resolve().parent.parent
    cases = json.loads(
        (root / "evaluation" / "eval_questions.json").read_text()
    )

    store = VectorStore()
    store.add(ingest_file(
        root / "sample_docs" / "annual_report_excerpt.md",
        owner="public", doc_date="2026",
    ))

    passed = 0
    for case in cases:
        result = answer(store, case["question"])
        text = result["answer"]
        if case["must_refuse"]:
            ok = text.strip() == REFUSAL
        else:
            ok = all(term in text for term in case["must_contain"]) \
                and bool(result["citations"])
        print(("PASS" if ok else "FAIL"), "-", case["question"])
        if ok:
            passed += 1
    print(f"\n{passed}/{len(cases)} cases passed")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
