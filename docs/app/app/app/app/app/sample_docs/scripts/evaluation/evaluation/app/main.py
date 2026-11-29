"""
API module — FinDoc AI

Exposes the RAG system as a web API using FastAPI, so any client
(a chat UI, another service, a test script) can ask questions over
HTTP instead of importing Python code.

Endpoints:
  GET  /health  -> service status and number of chunks loaded
  POST /ask     -> {"question": "...", "owner": "public"}
                   returns the answer and its citations

Run from the project root:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for the interactive API page.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from .ingest import ingest_file
from .vector_store import VectorStore
from .rag import answer

ROOT = Path(__file__).resolve().parent.parent
store = VectorStore()


@asynccontextmanager
async def lifespan(app):
    """On startup, ingest the sample document so the API is ready
    to answer immediately."""
    chunks = ingest_file(
        ROOT / "sample_docs" / "annual_report_excerpt.md",
        owner="public", doc_date="2026",
    )
    store.add(chunks)
    yield


app = FastAPI(title="FinDoc AI", lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str
    owner: str = "public"


class AnswerResponse(BaseModel):
    answer: str
    citations: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "chunks_loaded": len(store.chunks)}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    result = answer(store, request.question, owner=request.owner)
    return AnswerResponse(
        answer=result["answer"], citations=result["citations"]
    )
