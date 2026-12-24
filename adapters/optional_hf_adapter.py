"""
Optional FREE Hugging Face dense embedding adapter for EvalRAG-Pro.
Core app runs 100% offline with zero paid API keys.
To enable local Hugging Face dense retrieval (e.g. all-mpnet-base-v2):
    pip install sentence-transformers torch
"""
from typing import List


def encode_texts_hf(texts: List[str], model_name: str = "sentence-transformers/all-mpnet-base-v2"):
    """Encode documents/queries with a local open-source Hugging Face model (free)."""
    from sentence_transformers import SentenceTransformer  # optional dependency
    model = SentenceTransformer(model_name)
    return model.encode(texts, normalize_embeddings=True)
