from typing import Dict, List


def chunk_documents(documents: List[Dict], chunk_size: int = 40, overlap: int = 8) -> List[Dict]:
    """Split documents into overlapping word chunks while keeping metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap
    for doc in documents:
        words = doc["text"].split()
        if not words:
            continue
        start = 0
        idx = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunks.append({
                "chunk_id": f"{doc['doc_id']}::c{idx}",
                "doc_id": doc["doc_id"],
                "category": doc.get("category", "General"),
                "title": doc["title"],
                "text": " ".join(words[start:end]),
            })
            if end == len(words):
                break
            start += step
            idx += 1
    return chunks
