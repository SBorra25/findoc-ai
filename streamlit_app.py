"""
Chat UI — FinDoc AI

A simple browser chat screen over the RAG system, built with
Streamlit. The user types a question and receives the answer with
its source citations. This is the human-facing layer; all logic
lives in the app/ package.

Run from the project root:
    streamlit run streamlit_app.py
"""
from pathlib import Path

import streamlit as st

from app.ingest import ingest_file
from app.vector_store import VectorStore
from app.rag import answer

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_store():
    """Ingest the sample document once and keep the store in
    memory for the session."""
    store = VectorStore()
    store.add(ingest_file(
        ROOT / "sample_docs" / "annual_report_excerpt.md",
        owner="public", doc_date="2026",
    ))
    return store


st.set_page_config(page_title="FinDoc AI", page_icon="📄")
st.title("FinDoc AI — Financial Document Intelligence")
st.write(
    "**Try asking:**\n"
    "- What was the Common Equity Tier 1 capital ratio?\n"
    "- How much did total revenue grow compared with the prior year?\n"
    "- What unemployment rate was used in the severe stress test?\n"
    "- What is the chief executive's salary? "
    "*(not in the document — watch it refuse)*"
)

store = load_store()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask a question about the document...")
if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )
    result = answer(store, question)
    reply = result["answer"]
    if result["citations"]:
        reply += "\n\n**Sources:** " + "; ".join(result["citations"])
    st.session_state.messages.append(
        {"role": "assistant", "content": reply}
    )
    st.rerun()
