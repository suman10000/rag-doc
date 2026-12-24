<div align="center">

# 📄 Document Q&A with Citations
[![Try it live](https://img.shields.io/badge/Try_it_live-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://rag-docbot1.streamlit.app/)

**A grounded, production-minded RAG (Retrieval-Augmented Generation) web app built from scratch in plain Python.**

Ask questions across multiple PDFs and get strictly grounded answers with inline `[filename, p. X]` citations, expandable source evidence, automatic LLM fallback, and a two-layer refusal guardrail to prevent hallucinations.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0467DF?style=for-the-badge)
![Groq](https://img.shields.io/badge/Primary%20LLM-Groq-F55036?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Fallback%20LLM-Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)

[Live Demo](#-live-demo) • [Features](#-key-features) • [Architecture](#-architecture) • [Evaluation Results](#-evaluation-results) • [Run Locally](#-run-locally)

</div>

---

## 🌐 Live Demo

> 🔗 **App Link:** https://rag-docbot1.streamlit.app/

> *(Note: Free Streamlit Community Cloud apps sleep after inactivity and wake up in a few seconds on visit.)*

---

## ✨ Key Features

- **Plain Python RAG Pipeline (No Framework Magic):** Built directly with `PyMuPDF`, `sentence-transformers`, and `FAISS` — zero LangChain/LlamaIndex abstractions, keeping the pipeline transparent, lightweight, and easy to debug.
- **Multi-PDF Upload & Metadata-Preserving Chunking:** Extracts text page-by-page while attaching exact `{source, page, chunk_id}` metadata to every overlapping chunk.
- **Local Semantic Search (Free & Fast):** Uses `all-MiniLM-L6-v2` with L2-normalized vectors in `FAISS IndexFlatIP` for exact cosine similarity search right on CPU.
- **Two-Layer Refusal Guardrail (Anti-Hallucination):**
  1. **Layer 1 (Score Threshold):** Blocks low-similarity queries before calling any LLM API, saving both latency and quota.
  2. **Layer 2 (Strict System Prompt):** Instructs the LLM to answer *only* from retrieved context and reply `"I don't know based on the provided documents."` when evidence is missing.
- **Automatic LLM Failover:** Calls **Groq** (`openai/gpt-oss-120b`) as the primary LLM and automatically falls back to **Gemini** (`gemini-3.1-flash-lite`) if rate limits or outages occur.
- **Verifiable Citations & Source Drawer:** Every factual claim includes inline `[filename, p. X]` citations, paired with a collapsible **View retrieved sources** panel showing exact chunk text and similarity scores.
- **Real-Time Observability:** Logs provider used, top similarity score, response latency, and estimated token cost per query directly beneath each answer.
- **Live Tuning Controls:** Sidebar controls to switch chunk sizes (`150/30`, `300/50`, `500/80`), adjust `top-k`, and tune the refusal threshold interactively.

---

## 🏗 Architecture

```text
  [ Uploaded PDF(s) ]
          │
          ▼
   src/ingest.py  ──► PyMuPDF extracts text per page + overlapping word chunks
          │            preserving {chunk_id, source, page, text}
          ▼
  src/retriever.py ──► sentence-transformers (all-MiniLM-L6-v2)
          │            L2-normalized embeddings ──► FAISS IndexFlatIP
          ▼
   [ User Query ]  ──► Retrieve top-k chunks + cosine similarity scores
          │
          ▼
  ┌─────────────────────────────────────────────────────────┐
  │ Layer 1 Refusal: top_score < threshold?                 │
  │   YES ──► Return "I don't know..." (0 tokens, ~0.01s)   │
  │   NO  ──► Build labeled [filename, p. X] prompt context │
  └───────────────────────┬─────────────────────────────────┘
                          ▼
  src/generator.py ──► Primary: Groq (openai/gpt-oss-120b)
          │            Fallback on error: Gemini (gemini-3.1-flash-lite)
          ▼
      app.py       ──► Streamlit Chat UI + Inline Citations
                       + Expandable Sources + Latency & Est. Cost
```

---

## 📊 Evaluation Results

Evaluated using `eval/evaluate.py` across **3 chunk configurations** on a **6-page academic research paper** with **20 curated test questions** (15 answerable across all 6 pages + 5 unanswerable out-of-scope questions).

### Chunk Size Comparison (`Hit Rate@4`, threshold = `0.17`)

| Chunk / Overlap (words) | Total Chunks | Hit Rate@4 | Refusal Acc (@0.17) | Avg Ans Score | Avg Unans Score | Retrieval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **150 / 30 (Winner)** | **37** | **86.7%** | 40.0% | **0.541** | 0.282 | 8.7 ms |
| 300 / 50 | 18 | 86.7% | 40.0% | 0.518 | 0.258 | 7.4 ms |
| 500 / 80 | 13 | 73.3% | 40.0% | 0.462 | 0.222 | 9.8 ms |

### End-to-End LLM Spot Check (`150 / 30` config, 5 queries)

| Metric | Value |
| :--- | :--- |
| **Primary Model** | `groq (openai/gpt-oss-120b)` |
| **Average Latency** | `0.817 s` |
| **Avg Est. Cost / Query** | `$0.000402` *(paid reference rate; free tier at runtime)* |

### Key Takeaways
1. **Smaller chunks (`150 / 30`) performed best:** They tied `300 / 50` on **Hit Rate@4 (86.7%)**, beat `500 / 80` (**73.3%**), and achieved the highest average answerable similarity score (**0.541**) because less unrelated text diluted each vector.
2. **Domain-aware refusal threshold matters:** Unanswerable questions *about the same topic* averaged a similarity score of `0.282` (much higher than completely off-topic queries at `~0.13`). Based on this gap, the Streamlit UI defaults the refusal slider to **`0.30`**.

---

## 📂 Project Structure

```text
doc-qa-rag/
├── app.py               # Streamlit web app UI (chat, uploads, sliders, source drawer)
├── src/
│   ├── __init__.py
│   ├── ingest.py        # PDF page extraction (PyMuPDF) & overlapping word chunking
│   ├── retriever.py     # Local embeddings (all-MiniLM-L6-v2) & FAISS search
│   └── generator.py     # Prompting, Groq/Gemini fallback, refusal logic & metrics
├── eval/
│   ├── evaluate.py      # Chunk-size benchmarking & cost/latency evaluation script
│   └── questions.json   # 20-question test dataset (15 answerable, 5 unanswerable)
├── data/                # Place sample PDFs here for local CLI testing
├── requirements.txt     # Python dependencies
├── .gitignore           # Keeps .env, .venv/, and __pycache__/ out of Git
└── README.md
```

---

## 🚀 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR-USERNAME/doc-qa-rag.git
cd doc-qa-rag
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\activate
# Mac / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API keys
Create a `.env` file in the root folder:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Launch the web app
```bash
streamlit run app.py
```

### 6. (Optional) Re-run the evaluation benchmark
Place your PDF at `data/sample.pdf` and run:
```bash
python -m eval.evaluate
```

---

## 🛠 Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python |
| **PDF Parsing** | PyMuPDF (`pymupdf`) |
| **Embeddings** | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| **Vector Store** | FAISS (`faiss-cpu`) |
| **Primary LLM** | Groq API (`openai/gpt-oss-120b`) |
| **Fallback LLM** | Google GenAI SDK (`gemini-3.1-flash-lite`) |
| **Frontend & Hosting** | Streamlit & Streamlit Community Cloud |

---

## 🔮 Future Improvements

- **Hybrid Retrieval:** Combine BM25 keyword search with FAISS dense vectors to improve exact-match accuracy for names, codes, and numbers.
- **Persistent Disk Caching:** Save built FAISS indexes per file hash so previously uploaded PDFs load instantly without re-embedding.
- **Document Summarization Mode:** Add a dedicated summarize action for broad meta-questions like *"What is this PDF about?"*.
- **Automated Faithfulness Eval:** Integrate LLM-as-a-judge scoring for faithfulness and answer relevance alongside Hit Rate@k.