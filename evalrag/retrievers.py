import math
import re
from collections import Counter
from typing import Dict, List, Tuple
import numpy as np


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "in", "for", "on", "and", "or",
    "by", "with", "as", "at", "from", "be", "that", "this", "what", "how",
    "when", "which", "do", "does", "can", "must", "under", "into", "than",
    "official", "policy", "regarding", "rule", "limit", "applies", "handling",
}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    """Okapi BM25 lexical retriever."""

    def __init__(self, chunks: List[Dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c["title"] + " " + c["text"]) for c in chunks]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.tf = [Counter(toks) for toks in self.doc_tokens]
        df = Counter()
        for toks in self.doc_tokens:
            for tok in set(toks):
                df[tok] += 1
        n_docs = len(chunks)
        self.idf = {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        q_tokens = tokenize(query)
        scores = []
        for i, counts in enumerate(self.tf):
            score = 0.0
            dl = self.doc_lens[i]
            for tok in q_tokens:
                if tok not in counts:
                    continue
                freq = counts[tok]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                score += self.idf.get(tok, 0.0) * (freq * (self.k1 + 1)) / max(denom, 1e-9)
            scores.append((self.chunks[i], score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class TFIDFCosineRetriever:
    """Sublinear TF-IDF cosine vector retriever built with NumPy."""

    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        doc_tokens = [tokenize(c["title"] + " " + c["text"]) for c in chunks]
        vocab_set = sorted({t for toks in doc_tokens for t in toks})
        self.vocab = {t: i for i, t in enumerate(vocab_set)}
        n_docs = len(chunks)
        df = np.zeros(len(self.vocab), dtype=np.float32)
        mat = np.zeros((n_docs, len(self.vocab)), dtype=np.float32)

        for d_idx, toks in enumerate(doc_tokens):
            counts = Counter(toks)
            for tok, c in counts.items():
                col = self.vocab[tok]
                mat[d_idx, col] = 1.0 + math.log(c)
                df[col] += 1.0

        self.idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        weighted = mat * self.idf
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        self.doc_matrix = weighted / np.maximum(norms, 1e-9)

    def _encode_query(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        counts = Counter(tokenize(query))
        for tok, c in counts.items():
            if tok in self.vocab:
                vec[self.vocab[tok]] = (1.0 + math.log(c)) * self.idf[self.vocab[tok]]
        norm = np.linalg.norm(vec)
        return vec / max(norm, 1e-9)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        q_vec = self._encode_query(query)
        sims = self.doc_matrix @ q_vec
        order = np.argsort(-sims)[:top_k]
        return [(self.chunks[int(i)], float(sims[int(i)])) for i in order]


class HybridRRFRetriever:
    """Reciprocal Rank Fusion combining BM25 and TF-IDF cosine vector ranking."""

    def __init__(self, chunks: List[Dict], rrf_k: int = 40):
        self.bm25 = BM25Retriever(chunks)
        self.dense = TFIDFCosineRetriever(chunks)
        self.rrf_k = rrf_k
        self.chunk_by_id = {c["chunk_id"]: c for c in chunks}

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        pool_k = max(top_k * 4, 12)
        bm25_hits = self.bm25.search(query, top_k=pool_k)
        dense_hits = self.dense.search(query, top_k=pool_k)
        fused: Dict[str, float] = {}

        for rank, (chunk, score) in enumerate(bm25_hits, start=1):
            if score <= 0:
                continue
            cid = chunk["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, (chunk, score) in enumerate(dense_hits, start=1):
            if score <= 0:
                continue
            cid = chunk["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        if not fused:
            return bm25_hits[:top_k]

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.chunk_by_id[cid], score) for cid, score in ranked]
