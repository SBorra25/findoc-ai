# System Architecture — FinDoc AI

Document Upload
  -> Ingestion: read the document (PDF / text)
  -> Chunking: split it into small, focused pieces, each tagged with
     metadata (source, owner, date)
  -> Embedding: convert each piece into numbers that capture meaning
  -> Vector Database (Chroma): store pieces + numbers + metadata

User Question
  -> The question is converted into numbers (embedding)
  -> Semantic Search: cosine similarity compares the question numbers
     with stored piece numbers; Top-K best pieces are retrieved
  -> If the best score is too low, the system replies that the answer
     is not in the documents (hallucination guard)
  -> Prompt: the retrieved pieces + question + instruction are sent
     to the Large Language Model (LLM)
  -> Answer: a short, clear answer with citations to the source pieces

Evaluation
  -> A golden dataset of questions with known correct answers is run
     after every change to measure retrieval hit-rate and catch
     regressions

## Components
| Component | Responsibility |
|---|---|
| Ingestion | Read documents and split them into chunks with metadata |
| Embeddings | Convert text into meaning-based numeric vectors |
| Vector Store | Persist chunks and vectors; support semantic search |
| Retrieval | Score chunks with cosine similarity and return Top-K |
| Generation | Produce a cited answer from retrieved chunks only |
| Evaluation | Measure quality with a golden dataset |
| API (FastAPI) | Connect the user interface to the backend |
| UI (Streamlit) | Upload documents, ask questions, view cited answers |

## Design Principles
- Grounding: answers come only from retrieved document content
- Traceability: every answer cites its source
- Access control: metadata filtering ensures users search only
  their own documents
- Measurability: every change is checked against the golden dataset
