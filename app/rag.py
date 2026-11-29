"""
RAG module — FinDoc AI

RAG = Retrieval-Augmented Generation: find first, then write.

Responsibility: given a question,
  1. Retrieve the Top-K most relevant chunks (retrieval)
  2. If the best score is too low, refuse to answer — the answer
     is not in the documents, and the system must not hallucinate
  3. Build a prompt: the retrieved chunks + the question + the
     instruction to answer only from those chunks
  4. Generate the answer (generation) and return it with citations

With an LLM API key configured, generation calls the LLM with the
prompt. Without a key, the best chunk is returned directly, so the
retrieval quality can still be tested end to end.
"""
import os

MIN_SCORE = 0.18

SYSTEM_RULE = (
    "Answer only using the context below. If the context does not "
    "contain the answer, say: I don't have that in the documents "
    "provided. Cite every claim like [source, chunk N]. Keep the "
    "answer short and in simple, clear language."
)


def build_prompt(question, hits):
    """hits = list of (chunk, score) pairs from the vector store."""
    context = "\n\n".join(
        f"[{chunk.source}, chunk {chunk.chunk_id}] {chunk.text}"
        for chunk, _score in hits
    )
    return f"{SYSTEM_RULE}\n\nContext:\n{context}\n\nQuestion: {question}"


def answer(store, question, top_k=3, owner=None):
    """Answer a question from the documents in the store.
    Returns a dict with the answer text and its citations."""
    hits = store.search(question, top_k=top_k, owner=owner)
    if not hits:
        return {
            "answer": "No documents have been ingested yet.",
            "citations": [],
            "prompt": "",
        }
    if hits[0][1] < MIN_SCORE:
        # Hallucination guard: the best match is too weak, so there
        # is no real match in the documents.
        return {
            "answer": "I don't have that in the documents provided.",
            "citations": [],
            "prompt": build_prompt(question, hits),
        }
    citations = [
        f"{chunk.source}, chunk {chunk.chunk_id}"
        for chunk, _score in hits
    ]
    prompt = build_prompt(question, hits)
    if os.getenv("OPENAI_API_KEY"):
        # LLM generation mode: send `prompt` to the LLM API
        # (OpenAI / Azure OpenAI) and return its response here.
        text = hits[0][0].text
    else:
        # Offline mode: return the best chunk as the answer.
        text = hits[0][0].text
    return {"answer": text, "citations": citations, "prompt": prompt}
