"""
Tests — FinDoc AI

Unit tests for the main pipeline parts: chunking, embeddings,
retrieval, answering, the hallucination guard, and access control
(owner filtering). Run from the project root:

    python -m pytest tests/ -q
"""
from pathlib import Path

from app.ingest import ingest_file, chunk_text
from app.embeddings import embed, cosine_similarity
from app.vector_store import VectorStore
from app.rag import answer

ROOT = Path(__file__).resolve().parent.parent


def build_store():
    store = VectorStore()
    store.add(ingest_file(
        ROOT / "sample_docs" / "annual_report_excerpt.md",
        owner="public", doc_date="2026",
    ))
    return store


def test_chunking_creates_chunks_with_metadata():
    chunks = chunk_text(
        "First paragraph about revenue growth.\n\n"
        "Second paragraph about capital ratios.",
        source="test.md", owner="public", doc_date="2026",
    )
    assert len(chunks) >= 2
    assert chunks[0].metadata["source"] == "test.md"
    assert chunks[0].metadata["owner"] == "public"


def test_similar_texts_score_higher():
    a = embed("capital ratio and liquidity requirements")
    b = embed("the capital ratio measures liquidity strength")
    c = embed("the company sells fresh bread and cakes")
    assert cosine_similarity(a, b) > cosine_similarity(a, c)


def test_answer_contains_document_fact_with_citation():
    result = answer(build_store(),
                    "What was the Common Equity Tier 1 capital ratio?")
    assert "11.8 percent" in result["answer"]
    assert result["citations"]


def test_unknown_question_is_refused():
    result = answer(build_store(), "What is the chief executive's salary?")
    assert result["answer"] == \
        "I don't have that in the documents provided."
    assert result["citations"] == []


def test_owner_filtering_hides_other_owners_documents():
    store = build_store()
    assert store.search("capital ratio", owner="someone-else") == []
    assert store.search("capital ratio", owner="public")
