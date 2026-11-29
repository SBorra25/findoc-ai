"""
Embeddings module — FinDoc AI

Responsibility: convert text into a list of numbers (an embedding)
that captures its meaning, and measure how close two embeddings are
(cosine similarity — the score used to rank chunks for a question).

This module provides a simple, offline embedding so the project runs
with no API key. In production, embed() is replaced by an embedding
model API (for example OpenAI or Azure OpenAI) — the rest of the
system does not change, because embeddings sit behind this one
function.
"""
import hashlib
import math
import re

DIM = 256

STOPWORDS = {
    "what", "is", "the", "a", "an", "do", "i", "have", "to", "how",
    "long", "if", "my", "me", "of", "in", "on", "for", "and", "or",
    "it", "this",
}


def _tokens(text):
    """Split text into meaningful words, removing common stopwords.
    Stopwords carry little meaning and would otherwise dominate the
    comparison."""
    return [
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def embed(text):
    """Convert text into a normalised embedding vector."""
    vector = [0.0] * DIM
    for token in _tokens(text):
        digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
        vector[digest % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def cosine_similarity(a, b):
    """Cosine similarity: close to 1 = very similar meaning,
    close to 0 = unrelated."""
    return sum(x * y for x, y in zip(a, b))
