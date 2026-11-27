# FinDoc AI — Financial Document Intelligence Platform

An enterprise Retrieval-Augmented Generation (RAG) platform that lets
financial services teams ask questions over long financial documents
and receive short, cited, and evaluated answers — instead of manually
searching hundreds of pages.

Built by Snehitha Borra, AI Software Engineer with experience in
financial services data and AI engineering at Ally Financial.

## The Problem
Financial teams work with long annual reports, policy documents, and
regulatory filings. Finding one specific answer takes hours, and a
general AI chatbot can invent answers, which is not acceptable in
finance.

## The Solution
FinDoc AI grounds every answer in the actual document:
1. Documents are ingested and split into focused chunks
2. Chunks are converted to embeddings and stored in a vector database
3. A question retrieves the most relevant chunks using semantic search
   (cosine similarity, Top-K retrieval)
4. A Large Language Model (LLM) generates a concise answer only from
   the retrieved chunks, with citations to the source
5. If the answer is not in the document, the system says so — it does
   not hallucinate
6. A golden evaluation set measures retrieval and answer quality

## Tech Stack
Python | FastAPI | Vector Database (Chroma) | LLM APIs
Semantic Search | Docker | GitHub Actions

## Key Features
- Document ingestion and chunking with metadata (owner, date, source)
- Semantic (meaning-based) search, not just keyword matching
- Cited answers with source traceability
- Hallucination guard: no answer when no relevant chunk is found
- Access control by metadata: users only search their own documents
- Evaluation with a golden dataset (retrieval hit-rate)

## Status
In active development. Modules are added step by step:
ingestion and chunking, embeddings and vector storage, retrieval,
answer generation, evaluation, API and user interface.

## Author
Snehitha Borra — AI Software Engineer
LinkedIn: https://www.linkedin.com/in/b-snehitha-391750295
GitHub: https://github.com/SBorra25
