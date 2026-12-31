import os
import tempfile
from pathlib import Path

import streamlit as st

from src.ingest import extract_pages, chunk_pages
from src.retriever import load_embedding_model, build_index
from src.generator import answer_question
from eval.evaluate import estimate_cost

# Sync API keys from Streamlit Cloud Secrets into environment variables (if deployed)
try:
    for key_name in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        if key_name in st.secrets and not os.getenv(key_name):
            os.environ[key_name] = st.secrets[key_name]
except Exception:
    # Running locally without secrets.toml — .env keys are loaded by src/generator.py
    pass

# Page setup (must be the first Streamlit command after imports/secrets)
st.set_page_config(page_title="Document Q&A with Citations", page_icon="📄", layout="wide")
st.title("📄 Document Q&A with Citations")
st.caption("Upload PDFs and ask questions. Answers are strictly grounded with source file & page citations.")


@st.cache_resource(show_spinner="Loading local embedding model...")
def get_embedding_model():
    """Load the sentence-transformer model once and share it across reruns."""
    return load_embedding_model()


def index_uploaded_pdfs(uploaded_files, chunk_size: int, overlap: int, embed_model):
    """Extract, chunk, and index one or more uploaded PDF files."""
    all_chunks = []

    for uploaded_file in uploaded_files:
        # PyMuPDF expects a file path, so save the uploaded bytes to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = Path(tmp.name)

        try:
            pages = extract_pages(tmp_path)
            # Replace the random temp filename with the user's real PDF name for citations
            for page in pages:
                page["source"] = uploaded_file.name
            all_chunks.extend(chunk_pages(pages, chunk_size=chunk_size, overlap=overlap))
        finally:
            tmp_path.unlink(missing_ok=True)

    index = build_index(all_chunks, embed_model)
    return index, all_chunks


# --- Sidebar Controls ---
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    st.header("2. RAG Settings")
    chunk_preset = st.selectbox(
        "Chunk size / overlap (words)",
        options=["150 / 30 (Recommended)", "300 / 50", "500 / 80"],
        index=0,
    )
    chunk_size, overlap = map(int, chunk_preset.split(" (")[0].split(" / "))

    top_k = st.slider("Top-k chunks retrieved", min_value=2, max_value=8, value=4)
    score_threshold = st.slider(
        "Refusal score threshold",
        min_value=0.0,
        max_value=0.60,
        value=0.20,
        step=0.01,
        help="Questions whose best chunk scores below this are refused immediately.",
    )

    process_clicked = st.button("Build / Rebuild Index", type="primary", use_container_width=True)
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Session State Setup ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# Build the FAISS index when the user clicks the button
if process_clicked:
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF first.")
    else:
        with st.spinner("Reading PDFs and building FAISS index..."):
            embed_model = get_embedding_model()
            index, chunks = index_uploaded_pdfs(uploaded_files, chunk_size, overlap, embed_model)
            st.session_state.index = index
            st.session_state.chunks = chunks
            st.session_state.indexed_files = [f.name for f in uploaded_files]
        st.sidebar.success(
            f"Indexed {len(st.session_state.indexed_files)} file(s) -> {len(chunks)} chunks."
        )

if st.session_state.indexed_files:
    st.sidebar.caption("Active PDFs: " + ", ".join(st.session_state.indexed_files))
    with st.sidebar:
            st.divider()
            st.header("3. Suggested Questions")
            st.caption("Click a prompt below to test the app quickly:")

            suggested_prompts = [
                "Summarize the main results, findings, or conclusions in this document.",
                "What technologies, algorithms, or methodologies are used?",
                "What is the capital of France? (tests refusal)",
            ]

            for prompt_text in suggested_prompts:
                if st.button(prompt_text, key=f"suggested_{prompt_text}", use_container_width=True):
                    # Strip the helper label before sending the question to the LLM
                    clean_question = prompt_text.replace(" (tests refusal)", "")
                    st.session_state.pending_query = clean_question


# --- Render Previous Chat Messages ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            st.caption(msg["meta"])
            with st.expander("View retrieved sources"):
                for rank, hit in enumerate(msg["hits"], start=1):
                    st.markdown(
                        f"**[{rank}] {hit['source']}, p. {hit['page']}** "
                        f"— similarity score: `{hit['score']:.3f}`"
                    )
                    st.write(hit["text"])


# --- Chat Input Box ---
typed_query = st.chat_input("Ask a question about your uploaded PDFs...")
query = typed_query or st.session_state.pending_query

if query:
    st.session_state.pending_query = None
    if st.session_state.index is None:
        st.warning("Upload your PDF(s) in the sidebar and click **Build / Rebuild Index** first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            embed_model = get_embedding_model()
            result = answer_question(
                query=query,
                model=embed_model,
                index=st.session_state.index,
                chunks=st.session_state.chunks,
                k=top_k,
                score_threshold=score_threshold,
            )
            est_cost = estimate_cost(
                result["provider"],
                result["input_tokens"],
                result["output_tokens"],
            )
            meta_line = (
                f"Provider: `{result['provider']}` | "
                f"Top score: `{result['top_score']:.3f}` | "
                f"Latency: `{result['latency_sec']}s` | "
                f"Est. cost: `${est_cost:.6f}`"
            )

        st.markdown(result["answer"])
        st.caption(meta_line)

        with st.expander("View retrieved sources"):
            for rank, hit in enumerate(result["hits"], start=1):
                st.markdown(
                    f"**[{rank}] {hit['source']}, p. {hit['page']}** "
                    f"— similarity score: `{hit['score']:.3f}`"
                )
                st.write(hit["text"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "meta": meta_line,
            "hits": result["hits"],
        }
    )