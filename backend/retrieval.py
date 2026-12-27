
import chromadb
import ollama

from backend.ingestion import extract_text, create_chunks


CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "academic_documents"
EMBEDDING_MODEL = "nomic-embed-text"


client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def get_embedding(text):
    """Generate embeddings using local Ollama."""
    response = ollama.embeddings(
        model=EMBEDDING_MODEL,
        prompt=text
    )

    return response["embedding"]


def index_documents():
    """Extract, chunk, embed and store curriculum data."""

    pages = extract_text()
    chunks = create_chunks(pages)

    if not chunks:
        print("No chunks found.")
        return

    source = "SRM_CSE_Data_Science_AI_Curriculum.pdf"

    # Remove previous copies of this source.
    existing = collection.get(
        where={"source": source}
    )

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    batch_size = 20

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        ids = [
            f"srm_chunk_{start + i}"
            for i in range(len(batch))
        ]

        documents = [
            chunk["text"] for chunk in batch
        ]

        embeddings = [
            get_embedding(document)
            for document in documents
        ]

        metadatas = [
            {
                "source": source,
                "page": chunk["page"]
            }
            for chunk in batch
        ]

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"Indexed {min(start + batch_size, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    print("\nIndexing completed!")
    print("Total stored chunks:", collection.count())


if __name__ == "__main__":
    index_documents()
