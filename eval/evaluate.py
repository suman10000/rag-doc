import json
import time
from pathlib import Path

from src.ingest import extract_pages, chunk_pages
from src.retriever import load_embedding_model, build_index, retrieve
from src.generator import (
    DEFAULT_SCORE_THRESHOLD,
    answer_question,
)

# 3 chunking setups to compare: (chunk_size_words, overlap_words)
CHUNK_CONFIGS = [
    (150, 30),
    (300, 50),
    (500, 80),
]

TOP_K = 4

# Paid-tier reference prices (USD per 1M tokens) for cost logging
PRICING_PER_1M = {
    "groq": {"input": 0.33, "output": 0.71},
    "gemini": {"input": 0.25, "output": 1.50},
}


def estimate_cost(provider: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost of a single LLM call from token counts."""
    key = "groq" if "groq" in provider.lower() else "gemini" if "gemini" in provider.lower() else None
    if key is None:
        return 0.0

    rates = PRICING_PER_1M[key]
    in_cost = (input_tokens / 1_000_000) * rates["input"]
    out_cost = (output_tokens / 1_000_000) * rates["output"]
    return in_cost + out_cost


def evaluate_retrieval(
    pages: list[dict],
    questions: list[dict],
    embed_model,
    chunk_size: int,
    overlap: int,
    k: int = TOP_K,
    threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> dict:
    """Benchmark one chunk size across all test questions without spending API quota."""
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    index = build_index(chunks, embed_model)

    answerable_hits = 0
    answerable_total = 0
    answerable_scores = []

    refusal_correct = 0
    unanswerable_total = 0
    unanswerable_scores = []

    total_latency = 0.0

    for item in questions:
        query = item["question"]
        expected_page = item["expected_page"]
        is_answerable = item["answerable"]

        start = time.perf_counter()
        hits = retrieve(query, embed_model, index, chunks, k=k)
        total_latency += time.perf_counter() - start

        top_score = hits[0]["score"] if hits else 0.0
        retrieved_pages = [hit["page"] for hit in hits]

        if is_answerable:
            answerable_total += 1
            answerable_scores.append(top_score)
            if expected_page in retrieved_pages:
                answerable_hits += 1
        else:
            unanswerable_total += 1
            unanswerable_scores.append(top_score)
            if top_score < threshold:
                refusal_correct += 1

    hit_rate = (answerable_hits / answerable_total) if answerable_total else 0.0
    refusal_acc = (refusal_correct / unanswerable_total) if unanswerable_total else 0.0
    avg_ans_score = (sum(answerable_scores) / len(answerable_scores)) if answerable_scores else 0.0
    avg_unans_score = (sum(unanswerable_scores) / len(unanswerable_scores)) if unanswerable_scores else 0.0
    avg_latency_ms = (total_latency / len(questions) * 1000) if questions else 0.0

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_chunks": len(chunks),
        "hit_rate": hit_rate,
        "refusal_acc": refusal_acc,
        "avg_ans_score": avg_ans_score,
        "avg_unans_score": avg_unans_score,
        "avg_latency_ms": avg_latency_ms,
    }


def run_llm_spot_check(
    pages: list[dict],
    questions: list[dict],
    embed_model,
    chunk_size: int,
    overlap: int,
    limit: int = 5,
):
    """Run a small end-to-end LLM check to log latency and estimated cost per query."""
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    index = build_index(chunks, embed_model)

    print(f"\n--- End-to-End LLM Check (first {limit} questions, chunk={chunk_size}) ---")
    total_cost = 0.0
    total_latency = 0.0

    for item in questions[:limit]:
        result = answer_question(item["question"], embed_model, index, chunks, k=TOP_K)
        cost = estimate_cost(result["provider"], result["input_tokens"], result["output_tokens"])
        total_cost += cost
        total_latency += result["latency_sec"]

        print(
            f"Q: {item['question'][:50]}... | "
            f"Refused: {result['refused']} | "
            f"Latency: {result['latency_sec']}s | "
            f"Est. Cost: ${cost:.6f} | "
            f"Provider: {result['provider']}"
        )

    count = min(limit, len(questions))
    if count:
        print(
            f"\nAvg LLM latency: {total_latency / count:.3f}s | "
            f"Avg est. cost/query: ${total_cost / count:.6f}"
        )


if __name__ == "__main__":
    pdf_path = Path("data/sample.pdf")
    questions_path = Path("eval/questions.json")

    if not pdf_path.exists() or not questions_path.exists():
        print("Make sure both data/sample.pdf and eval/questions.json exist.")
        raise SystemExit(1)

    pages = extract_pages(pdf_path)
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print(f"Loaded {len(pages)} pages and {len(questions)} test questions.")
    embed_model = load_embedding_model()

    results = []
    for chunk_size, overlap in CHUNK_CONFIGS:
        metrics = evaluate_retrieval(pages, questions, embed_model, chunk_size, overlap)
        results.append(metrics)

    # Print a clean comparison table ready for your GitHub README
    print("\n| Chunk / Overlap | Chunks | Hit Rate@4 | Refusal Acc | Avg Ans Score | Avg Unans Score | Retrieval ms |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['chunk_size']} / {r['overlap']} | "
            f"{r['num_chunks']} | "
            f"{r['hit_rate'] * 100:.1f}% | "
            f"{r['refusal_acc'] * 100:.1f}% | "
            f"{r['avg_ans_score']:.3f} | "
            f"{r['avg_unans_score']:.3f} | "
            f"{r['avg_latency_ms']:.1f} |"
        )

    # Pick the winner by highest hit rate, breaking ties with higher refusal accuracy
    best = max(results, key=lambda r: (r["hit_rate"], r["refusal_acc"]))
    print(f"\nBest chunk config: {best['chunk_size']} words (overlap {best['overlap']})")

    # Run a quick 5-question LLM check on the winning chunk size (saves free-tier quota)
    run_llm_spot_check(pages, questions, embed_model, best["chunk_size"], best["overlap"], limit=5)