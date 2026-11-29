"""
Demo — FinDoc AI

Runs the full system end to end on the sample annual report:
ingestion -> chunking -> embedding -> vector storage -> retrieval
-> answer with citations. It also asks one question that is NOT in
the document, to show the hallucination guard working.

Run from the project root:
    python scripts/run_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingest import ingest_file
from app.vector_store import VectorStore
from app.rag import answer

QUESTIONS = [
    "How much did total revenue grow compared with the prior year?",
    "What was the Common Equity Tier 1 capital ratio?",
    "What percentage of loans were non-performing?",
    "What unemployment rate was used in the severe stress test?",
    "What percentage of active customers use digital services?",
    "What is the chief executive's salary?",  # not in the document
]


def main():
    root = Path(__file__).resolve().parent.parent
    document = root / "sample_docs" / "annual_report_excerpt.md"

    store = VectorStore()
    chunks = ingest_file(document, owner="public", doc_date="2026")
    store.add(chunks)
    print(f"Ingested {len(chunks)} chunks from {document.name}\n")

    for question in QUESTIONS:
        result = answer(store, question)
        print(f"Q: {question}")
        print(f"A: {result['answer'][:300]}")
        if result["citations"]:
            print(f"Sources: {result['citations']}")
        print()


if __name__ == "__main__":
    main()
