"""
Vector store module — FinDoc AI

Responsibility: store chunks together with their embeddings, and
search them. Search combines:
  - semantic search (cosine similarity on embeddings), and
  - keyword search (exact word overlap),
which is called hybrid retrieval. It is more reliable than either
one alone: semantic search understands meaning, keyword search
catches exact terms like names, numbers, and codes.

In production this in-memory store is replaced by a vector database
such as Chroma or pgvector — the search interface stays the same.
"""
import json
from pathlib import Path

from .embeddings import embed, cosine_similarity, _tokens
from .ingest import Chunk


class VectorStore:
    def __init__(self):
        self.chunks = []
        self.vectors = []

    def add(self, chunks):
        """Store chunks and their embeddings (done once, at
        ingestion time — not again at question time)."""
        for chunk in chunks:
            self.chunks.append(chunk)
            self.vectors.append(embed(chunk.text))

    def search(self, question, top_k=3, owner=None):
        """Return the Top-K best chunks for a question, as
        (chunk, score) pairs, highest score first.
        If owner is given, only that owner's chunks are searched
        (metadata filtering / access control)."""
        if not self.chunks:
            return []
        question_vector = embed(question)
        question_words = set(_tokens(question))
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            if owner is not None and \
                    chunk.metadata.get("owner", "public") != owner:
                continue
            semantic_score = cosine_similarity(question_vector, vector)
            chunk_words = set(_tokens(chunk.text))
            keyword_score = len(question_words & chunk_words) / \
                max(1, len(question_words))
            final_score = 0.7 * semantic_score + 0.3 * keyword_score
            scored.append((chunk, final_score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def save(self, path):
        """Persistence: save chunks + embeddings to a file, so they
        survive after the program stops."""
        data = [
            {
                "text": chunk.text,
                "source": chunk.source,
                "chunk_id": chunk.chunk_id,
                "metadata": chunk.metadata,
                "vector": vector,
            }
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Load a store saved with save() — no re-chunking and no
        re-embedding of the documents is needed."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        for item in data:
            store.chunks.append(Chunk(
                text=item["text"],
                source=item["source"],
                chunk_id=item["chunk_id"],
                metadata=item.get("metadata", {}),
            ))
            store.vectors.append(item["vector"])
        return store
