
import pymupdf
from pathlib import Path


PDF_PATH = Path("data/raw/SRM_CSE_Data_Science_AI_Curriculum.pdf")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def extract_text(pdf_path=PDF_PATH):
    """Extract text from every page of the PDF."""
    doc = pymupdf.open(pdf_path)
    pages = []

    try:
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })
    finally:
        doc.close()

    return pages


def create_chunks(pages):
    """Split page text into overlapping chunks."""
    chunks = []

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


if __name__ == "__main__":
    pages = extract_text()
    chunks = create_chunks(pages)

    print("Total pages with text:", len(pages))
    print("Total chunks:", len(chunks))

    if chunks:
        print("\nFirst chunk:")
        print(chunks[0]["text"][:500])
        print("\nSource page:", chunks[0]["page"])
