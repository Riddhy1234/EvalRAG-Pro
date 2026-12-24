from typing import Dict, List, Set
import numpy as np
from .retrievers import tokenize


def recall_at_k(retrieved_doc_ids: List[str], gold_doc_ids: List[str]) -> float:
    gold: Set[str] = set(gold_doc_ids)
    if not gold:
        return 0.0
    return len(gold.intersection(retrieved_doc_ids)) / len(gold)


def reciprocal_rank(retrieved_doc_ids: List[str], gold_doc_ids: List[str]) -> float:
    gold: Set[str] = set(gold_doc_ids)
    for rank, did in enumerate(retrieved_doc_ids, start=1):
        if did in gold:
            return 1.0 / rank
    return 0.0


def keyword_relevance(answer: str, gold_keywords: List[str]) -> float:
    if not gold_keywords:
        return 0.0
    ans_low = answer.lower()
    hits = sum(1 for kw in gold_keywords if kw.lower() in ans_low)
    return hits / len(gold_keywords)


def faithfulness_overlap(answer: str, retrieved_contexts: List[str]) -> float:
    ans_tokens = set(tokenize(answer))
    if not ans_tokens:
        return 0.0
    ctx_tokens = set()
    for ctx in retrieved_contexts:
        ctx_tokens.update(tokenize(ctx))
    return len(ans_tokens.intersection(ctx_tokens)) / len(ans_tokens)


def estimate_token_cost_usd(prompt_text: str, output_text: str,
                            in_cost_per_1k: float = 0.00015,
                            out_cost_per_1k: float = 0.00060) -> float:
    in_tokens = len(prompt_text.split()) * 1.3
    out_tokens = len(output_text.split()) * 1.3
    return (in_tokens / 1000.0) * in_cost_per_1k + (out_tokens / 1000.0) * out_cost_per_1k


def p95_latency_ms(latencies_ms: List[float]) -> float:
    if not latencies_ms:
        return 0.0
    return float(np.percentile(np.array(latencies_ms, dtype=np.float64), 95))


def synthesize_grounded_answer(query: str, chunks: List[Dict]) -> str:
    """Return the most relevant grounded policy sentences from retrieved chunks."""
    if not chunks:
        return "No matching policy found in the knowledge base."
    q_toks = set(tokenize(query))
    scored_sents = []
    for chunk in chunks[:2]:
        for raw_sent in chunk["text"].split("."):
            sent = raw_sent.strip()
            if len(sent) < 12:
                continue
            s_toks = set(tokenize(sent))
            overlap = len(q_toks.intersection(s_toks))
            scored_sents.append((overlap, chunk["doc_id"], sent))
    scored_sents.sort(key=lambda x: x[0], reverse=True)
    if not scored_sents:
        return chunks[0]["text"]
    top = scored_sents[:2]
    # Avoid duplicate sentences
    seen = set()
    out = []
    for _, did, s in top:
        if s not in seen:
            seen.add(s)
            out.append(f"{s}. [{did}]")
    return " ".join(out)
