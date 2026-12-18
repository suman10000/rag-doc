import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

from src.ingest import extract_pages, chunk_pages


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the local sentence-transformer embedding model."""
    return SentenceTransformer(model_name)


def build_index(chunks: list[dict], model: SentenceTransformer):
    """Convert text chunks into vectors and store them in a FAISS index."""
    if not chunks:
        raise ValueError("Cannot build an index from an empty list of chunks.")

    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    # Normalize vectors so inner product equals cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


def retrieve(
    query: str,
    model: SentenceTransformer,
    index,
    chunks: list[dict],
    k: int = 4,
) -> list[dict]:
    """Find the top-k most relevant chunks for a user question."""
    query_embedding = model.encode([query], convert_to_numpy=True)
    query_embedding = np.asarray(query_embedding, dtype="float32")
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        chunk = chunks[idx]
        results.append(
            {
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
            }
        )

    return results


if __name__ == "__main__":
    sample_pdf = Path("data/sample.pdf")
    if not sample_pdf.exists():
        print("Place a sample PDF at data/sample.pdf and re-run.")
    else:
        pages = extract_pages(sample_pdf)
        chunks = chunk_pages(pages, chunk_size=300, overlap=50)
        print(f"Loaded {len(chunks)} chunks. Building FAISS index...")

        model = load_embedding_model()
        index = build_index(chunks, model)

        while True:
            query = input("\nAsk a question (or type 'quit' to exit): ").strip()
            if query.lower() == "quit":
                break
            if not query:
                continue

            hits = retrieve(query, model, index, chunks, k=3)
            for rank, hit in enumerate(hits, start=1):
                print(
                    f"\n[{rank}] Score: {hit['score']:.3f} | "
                    f"Source: {hit['source']} (Page {hit['page']})"
                )
                print(hit["text"][:250] + "...")