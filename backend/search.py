
import re
from rank_bm25 import BM25Okapi

from backend.retrieval import collection, get_embedding


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def semantic_search(query, top_k=10):
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    matches = []

    for i in range(len(results["documents"][0])):
        matches.append({
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"],
            "source": results["metadatas"][0][i]["source"],
            "distance": results["distances"][0][i]
        })

    return matches


def keyword_search(query, top_k=10):
    stored = collection.get(
        include=["documents", "metadatas"]
    )

    documents = stored["documents"]
    metadatas = stored["metadatas"]

    if not documents:
        return []

    tokenized_documents = [tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_documents)

    scores = bm25.get_scores(tokenize(query))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    matches = []

    for index in ranked_indices[:top_k]:
        if scores[index] <= 0:
            continue

        matches.append({
            "text": documents[index],
            "page": metadatas[index]["page"],
            "source": metadatas[index]["source"]
        })

    return matches


def search_documents(query, top_k=5):
    """Combine semantic, keyword and semester-heading search."""

    semantic_results = semantic_search(query, top_k=20)
    keyword_results = keyword_search(query, top_k=20)

    scores = {}
    documents = {}
    k = 60

    for results in [semantic_results, keyword_results]:
        for rank, result in enumerate(results, start=1):
            key = (result["source"], result["page"], result["text"])
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
            documents[key] = result

    match = re.search(r"\bsemester\s+([ivxlcdm]+)\b", query, re.IGNORECASE)

    if match:
        semester = match.group(1).upper()
        section_results = keyword_search(f"SEMESTER {semester}", top_k=5)

        for rank, result in enumerate(section_results, start=1):
            key = (result["source"], result["page"], result["text"])
            scores[key] = scores.get(key, 0) + 0.05 / rank
            documents[key] = result

    ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)

    final_results = []

    for key in ranked_keys[:top_k]:
        result = documents[key].copy()
        result["rrf_score"] = round(scores[key], 6)
        final_results.append(result)

    return final_results


if __name__ == "__main__":
    question = "List all courses offered in Semester VI with their course codes and credits."

    results = search_documents(question)

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Page:", result["page"])
        print("RRF Score:", result["rrf_score"])
        print(result["text"][:500])
