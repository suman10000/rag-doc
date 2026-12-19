import os
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from google import genai
from google.genai import types

from src.ingest import extract_pages, chunk_pages
from src.retriever import load_embedding_model, build_index, retrieve

# Load secret API keys from the .env file
load_dotenv()

# Current free-tier friendly models (verify in Groq Console / AI Studio if needed)
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.1-flash-lite"

# Starting threshold from Phase 2 tests (we will tune this in Phase 4)
DEFAULT_SCORE_THRESHOLD = 0.17

SYSTEM_PROMPT = (
    "You are a careful document Q&A assistant. "
    "Answer the user's question ONLY using the provided context excerpts. "
    "Every factual claim must include an inline citation like [filename, p. X]. "
    "If the provided context does not contain enough information to answer the question, "
    "reply strictly with: I don't know based on the provided documents."
)


def build_context(hits: list[dict]) -> str:
    """Format retrieved chunks into a labeled text block for the prompt."""
    formatted_chunks = []
    for hit in hits:
        label = f"[{hit['source']}, p. {hit['page']}]"
        formatted_chunks.append(f"{label}\n{hit['text']}")
    return "\n\n---\n\n".join(formatted_chunks)


def call_groq(prompt: str) -> tuple[str, int, int]:
    """Call Groq API as the primary LLM. Returns (answer, input_tokens, output_tokens)."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing in your .env file.")

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )

    answer = response.choices[0].message.content.strip()
    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    return answer, input_tokens, output_tokens


def call_gemini(prompt: str) -> tuple[str, int, int]:
    """Call Gemini API as the backup LLM. Returns (answer, input_tokens, output_tokens)."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in your .env file.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
        ),
    )

    answer = response.text.strip()
    usage = response.usage_metadata
    input_tokens = usage.prompt_token_count if usage else 0
    output_tokens = usage.candidates_token_count if usage else 0
    return answer, input_tokens, output_tokens


def answer_question(
    query: str,
    model,
    index,
    chunks: list[dict],
    k: int = 4,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> dict:
    """Retrieve chunks, apply refusal rules, generate a cited answer, and log metrics."""
    start_time = time.perf_counter()

    hits = retrieve(query, model, index, chunks, k=k)

    # Layer 1 refusal: stop early if nothing is close enough in meaning
    if not hits or hits[0]["score"] < score_threshold:
        elapsed = time.perf_counter() - start_time
        return {
            "answer": "I don't know based on the provided documents.",
            "provider": "none (refused by score threshold)",
            "top_score": hits[0]["score"] if hits else 0.0,
            "latency_sec": round(elapsed, 3),
            "input_tokens": 0,
            "output_tokens": 0,
            "hits": hits,
            "refused": True,
        }

    context = build_context(hits)
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

    # Try Groq first; automatically fall back to Gemini if Groq fails
    try:
        answer, in_tok, out_tok = call_groq(user_prompt)
        provider = f"groq ({GROQ_MODEL})"
    except Exception as groq_error:
        print(f"[Fallback] Groq failed ({groq_error}). Switching to Gemini...")
        answer, in_tok, out_tok = call_gemini(user_prompt)
        provider = f"gemini ({GEMINI_MODEL})"

    elapsed = time.perf_counter() - start_time
    refused = answer.lower().startswith("i don't know")

    return {
        "answer": answer,
        "provider": provider,
        "top_score": hits[0]["score"],
        "latency_sec": round(elapsed, 3),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "hits": hits,
        "refused": refused,
    }


if __name__ == "__main__":
    sample_pdf = Path("data/sample.pdf")
    if not sample_pdf.exists():
        print("Place a sample PDF at data/sample.pdf and re-run.")
    else:
        pages = extract_pages(sample_pdf)
        chunks = chunk_pages(pages, chunk_size=300, overlap=50)
        print(f"Loaded {len(chunks)} chunks. Building FAISS index...")

        embed_model = load_embedding_model()
        index = build_index(chunks, embed_model)

        while True:
            query = input("\nAsk a question (or type 'quit' to exit): ").strip()
            if query.lower() == "quit":
                break
            if not query:
                continue

            result = answer_question(query, embed_model, index, chunks, k=4)
            print("\nAnswer:")
            print(result["answer"])
            print(
                f"\n[Metrics] Provider: {result['provider']} | "
                f"Top score: {result['top_score']:.3f} | "
                f"Latency: {result['latency_sec']}s | "
                f"Tokens (in/out): {result['input_tokens']}/{result['output_tokens']}"
            )