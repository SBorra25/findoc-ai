"""
Ingestion module — FinDoc AI

Responsibility: read a document and split it into small, focused
chunks. Each chunk carries metadata (source, owner, date) so the
system can cite sources, filter by owner (access control), and
prefer the newest document version.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    metadata: dict = field(default_factory=dict)


def load_text(path):
    """Read a .txt / .md file, or a .pdf if pypdf is installed."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(
            (page.extract_text() or "")
            for page in PdfReader(str(path)).pages
        )
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text, source, owner="public", doc_date="",
               chunk_size=120, overlap=20):
    """
    Split text into chunks. Paragraph breaks are respected first,
    so a chunk does not mix two different topics. chunk_size and
    overlap are measured in words.
    """
    chunks = []
    chunk_id = 0
    step = max(1, chunk_size - overlap)
    for paragraph in text.split("\n\n"):
        words = paragraph.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            piece = " ".join(words[start:start + chunk_size])
            if piece.strip():
                chunks.append(Chunk(
                    text=piece,
                    source=source,
                    chunk_id=chunk_id,
                    metadata={
                        "source": source,
                        "owner": owner,
                        "date": doc_date,
                        "chunk_id": chunk_id,
                    },
                ))
                chunk_id += 1
            start += step
    return chunks


def ingest_file(path, owner="public", doc_date=""):
    """Full ingestion for one file: load it, then chunk it."""
    text = load_text(path)
    return chunk_text(text, source=Path(path).name,
                      owner=owner, doc_date=doc_date)
