import pymupdf  # PyMuPDF
from pathlib import Path


def extract_pages(pdf_path: str | Path) -> list[dict]:
    """Extract text from each page of a PDF with source metadata."""
    path = Path(pdf_path)
    doc = pymupdf.open(path)
    pages = []

    for page_index, page in enumerate(doc):
        text = page.get_text("text").strip()
        if not text:
            continue
        pages.append(
            {
                "source": path.name,
                "page": page_index + 1,  # 1-indexed for human-readable citations
                "text": text,
            }
        )

    doc.close()
    return pages


def chunk_pages(
    pages: list[dict], chunk_size: int = 300, overlap: int = 50
) -> list[dict]:
    """Split page texts into overlapping word chunks while keeping metadata."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap

    for page_data in pages:
        words = page_data["text"].split()
        for start in range(0, len(words), step):
            chunk_words = words[start : start + chunk_size]
            if not chunk_words:
                break

            chunk_text = " ".join(chunk_words)
            chunks.append(
                {
                    "chunk_id": f"{page_data['source']}_p{page_data['page']}_c{start}",
                    "source": page_data["source"],
                    "page": page_data["page"],
                    "text": chunk_text,
                }
            )

            # Stop if we've reached the end of the page
            if start + chunk_size >= len(words):
                break

    return chunks


if __name__ == "__main__":
    sample_pdf = Path("data/sample.pdf")
    if not sample_pdf.exists():
        print("Place a sample PDF at data/sample.pdf and re-run.")
    else:
        pages = extract_pages(sample_pdf)
        chunks = chunk_pages(pages, chunk_size=300, overlap=50)
        print(f"Extracted {len(pages)} pages -> {len(chunks)} chunks")
        print("\nSample chunk:")
        print(chunks[0])